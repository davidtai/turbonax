#!/usr/bin/env python3
"""Lossless, deterministic HINT v1 -> HINT v2 (`hint-packed-streaming-v2`) repacker and validator.

Supports the entire HINT family:
  - HINT8      (`I8-H<h>-B<b>F`: I8 codes + F32 block scales)
  - HINT8-RF   (`I8-H<h>-RF`: I8 codes + F32 row scales)
  - HINT4M     (`L4G32-H256-B256F`: U8 codes + U32 mscales + F32 block scales)
  - HINT4L     (`L4G16-H256-B256F`: U8 codes + U64 mscales + F32 block scales, plus L4G8 and L4G16B w/ .mbiases)
  - HINT4XL    (`L4G16M8-H<b>-B<b>F`: U8 codes + U8 mscales + F32 block scales)
  - Mixed-format packs (HINT8 trunk + HINT4 experts, per-layer mixed formats, rate-grouped layers)

Usage:
    repack_hint_v2.py --in <v1_pack> --out <v2_pack> [--record-align 16384] [--trunk-per-layer] [--verify]
    repack_hint_v2.py --check --in <v2_pack> [--src <v1_pack>]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
TESTS_DIR = HERE / "tests"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import hint_spec as spec  # noqa: E402
from v2_check import SafetensorsPack, check_v2  # noqa: E402

# 3-D stacked routed expert tensor pattern (with optional `.g<N>` rate group).
_STACKED_ROUTED_RE = re.compile(
    r"^(?P<layer_prefix>(?:.*?\.)?layers\.(?P<layer>\d+))\."
    r"(?P<moe_ns>mlp\.(?:switch_mlp|experts)|block_sparse_moe\.experts)\."
    r"(?P<proj>[^.]+)(?:\.g(?P<group>\d+))?\."
    r"(?P<comp>weight|codes|scales|mscales|mbiases)$"
)

# 2-D per-expert routed tensor pattern (e.g. `...block_sparse_moe.experts.0.w1.weight`).
_PER_EXPERT_ROUTED_RE = re.compile(
    r"^(?P<layer_prefix>(?:.*?\.)?layers\.(?P<layer>\d+))\."
    r"(?P<moe_ns>mlp\.experts|block_sparse_moe\.experts)\."
    r"(?P<expert>\d+)\.(?P<proj>[^.]+)\."
    r"(?P<comp>weight|codes|scales|mscales|mbiases)$"
)

_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def _is_mtp_prefix(prefix: str) -> bool:
    return prefix.startswith("mtp.") or ".mtp." in prefix


def _layer_tag(layer: int) -> str:
    return f"{layer:02d}" if layer < 100 else str(layer)


def _format_hint8_hadamard(cfg: Dict[str, Any], base: str) -> Optional[int]:
    """Resolve explicit hadamard h from `hint8_quant` (including `hadamard_by_suffix`), if present."""
    h8 = cfg.get("hint8_quant")
    if not isinstance(h8, dict):
        return None
    default_h = h8.get("hadamard")
    h = int(default_h) if isinstance(default_h, int) else None
    by_sfx = h8.get("hadamard_by_suffix")
    if isinstance(by_sfx, dict):
        best_len = 0
        for sfx, val in by_sfx.items():
            if not isinstance(sfx, str) or not isinstance(val, int):
                continue
            if base == sfx or (base.endswith(sfx) and len(base) > len(sfx) and base[-len(sfx) - 1] == "."):
                if len(sfx) > best_len:
                    best_len = len(sfx)
                    h = val
    return h


def _find_v1_marker(cfg: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Find the single HINT marker in a v1 config.json (refusing already-v2 packs)."""
    candidates: List[Tuple[str, Dict[str, Any]]] = []
    qc = cfg.get("quantization_config")
    if isinstance(qc, dict) and qc.get("quant_method") == spec.QUANT_METHOD:
        candidates.append(("quantization_config", qc))
    for key in ("hint8_quant", "hint4l_quant"):
        val = cfg.get(key)
        if isinstance(val, dict):
            candidates.append((key, val))
    if len(candidates) != 1:
        names = [c[0] for c in candidates]
        raise spec.SpecError(f"v1 config.json must have exactly 1 HINT marker block, found {len(candidates)} ({names})")
    mk_name, mk = candidates[0]
    if mk.get("version") == spec.BLOCK_VERSION_V2 or "streaming" in mk:
        raise spec.SpecError(f"source config.json {mk_name} is already HINT v2")
    return mk_name, mk


@dataclass
class _BankGroupData:
    layer_prefix: str
    layer: int
    is_mtp: bool
    group: Optional[int]
    num_experts: int
    projections: List[spec.ProjectionSpec]
    component_bytes: Dict[Tuple[str, str], bytes]
    scale_entries: List[Tuple[str, str, List[int], bytes]]
    consumed_v1_keys: List[str]


def _collect_routed_banks(
    src: SafetensorsPack,
    cfg: Dict[str, Any],
) -> Tuple[List[_BankGroupData], set[str]]:
    """Discover and group all HINT-quantized routed expert banks (3-D stacked and 2-D per-expert)."""
    # 1. Group 3-D stacked candidate tensors by (layer_prefix, layer, moe_ns, group, proj).
    stacked_raw: Dict[Tuple[str, int, str, Optional[int], str], Dict[str, str]] = {}
    # 2. Group 2-D per-expert candidate tensors by (layer_prefix, layer, moe_ns, proj, expert).
    per_exp_raw: Dict[Tuple[str, int, str, str], Dict[int, Dict[str, str]]] = {}

    for key in sorted(src.meta):
        if spec.is_pad_key(key):
            continue
        m3 = _STACKED_ROUTED_RE.match(key)
        if m3:
            g_str = m3.group("group")
            g = int(g_str) if g_str is not None else None
            ident = (m3.group("layer_prefix"), int(m3.group("layer")), m3.group("moe_ns"), g, m3.group("proj"))
            stacked_raw.setdefault(ident, {})[m3.group("comp")] = key
            continue
        m2 = _PER_EXPERT_ROUTED_RE.match(key)
        if m2:
            ident2 = (m2.group("layer_prefix"), int(m2.group("layer")), m2.group("moe_ns"), m2.group("proj"))
            per_exp_raw.setdefault(ident2, {}).setdefault(int(m2.group("expert")), {})[m2.group("comp")] = key

    consumed: set[str] = set()
    # Bucket into (is_mtp, layer_prefix, layer, moe_ns, group) -> list of projection dicts.
    buckets: Dict[Tuple[bool, str, int, str, Optional[int]], List[Tuple[spec.ProjectionSpec, Dict[Tuple[str, str], bytes], Tuple[str, str, List[int], bytes], List[str]]]] = {}

    # Process 3-D stacked banks.
    for (layer_prefix, layer, moe_ns, group, proj), comps in sorted(stacked_raw.items()):
        codes_key = comps.get("weight") or comps.get("codes")
        scales_key = comps.get("scales")
        if codes_key is None or scales_key is None:
            continue
        codes_dt = src.dtype(codes_key)
        codes_sh = src.shape(codes_key)
        if codes_dt not in ("I8", "U8") or len(codes_sh) != 3:
            continue
        if src.dtype(scales_key) != "F32":
            raise spec.SpecError(f"{scales_key}: scales must be F32, got {src.dtype(scales_key)}")
        scales_sh = src.shape(scales_key)
        ms_key = comps.get("mscales")
        mb_key = comps.get("mbiases")
        ms_dt = src.dtype(ms_key) if ms_key else None
        ms_sh = tuple(src.shape(ms_key)) if ms_key else None
        mb_dt = src.dtype(mb_key) if mb_key else None
        mb_sh = tuple(src.shape(mb_key)) if mb_key else None

        base_for_h = codes_key.rsplit(".", 1)[0]
        h_override = _format_hint8_hadamard(cfg, base_for_h) if codes_dt == "I8" else None
        hint_fmt, canon_fmt = spec.infer_bank_format(
            codes_dt,
            codes_sh,
            scales_sh,
            mscales_dtype=ms_dt,
            mscales_shape=ms_sh,
            mbiases_dtype=mb_dt,
            mbiases_shape=mb_sh,
            hadamard=h_override,
        )

        g_sfx = f".g{group}" if group is not None else ""
        scales_v2_name = f"{layer_prefix}.mlp.switch_mlp.{proj}{g_sfx}.scales"
        pspec = spec.ProjectionSpec(
            projection=proj,
            hint_format=hint_fmt,
            canonical_format=canon_fmt,
            codes_dtype=codes_dt,
            codes_shape=(codes_sh[0], codes_sh[1], codes_sh[2]),
            scales_tensor=scales_v2_name,
            scales_shape=tuple(scales_sh),
            codes_source_key=codes_key,
            scales_source_key=scales_key,
            mscales_dtype=ms_dt,
            mscales_shape=(ms_sh[0], ms_sh[1], ms_sh[2]) if ms_sh else None,
            mscales_source_key=ms_key,
            mbiases_dtype=mb_dt,
            mbiases_shape=(mb_sh[0], mb_sh[1], mb_sh[2]) if mb_sh else None,
            mbiases_source_key=mb_key,
        )
        cbytes: Dict[Tuple[str, str], bytes] = {(proj, "codes"): src.raw(codes_key)}
        used_keys = [codes_key, scales_key]
        if ms_key is not None:
            cbytes[(proj, "mscales")] = src.raw(ms_key)
            used_keys.append(ms_key)
        if mb_key is not None:
            cbytes[(proj, "mbiases")] = src.raw(mb_key)
            used_keys.append(mb_key)
        sc_entry = (scales_v2_name, "F32", list(scales_sh), src.raw(scales_key))
        consumed.update(used_keys)
        bkey = (_is_mtp_prefix(layer_prefix), layer_prefix, layer, moe_ns, group)
        buckets.setdefault(bkey, []).append((pspec, cbytes, sc_entry, used_keys))

    # Process 2-D per-expert banks (e.g. Mixtral `experts.{e}.{w1,w2,w3}.weight`).
    for (layer_prefix, layer, moe_ns, proj), by_exp in sorted(per_exp_raw.items()):
        exp_ids = sorted(by_exp)
        E = len(exp_ids)
        if E == 0 or exp_ids != list(range(E)):
            continue
        first_comps = by_exp[0]
        c_kind = "weight" if "weight" in first_comps else ("codes" if "codes" in first_comps else None)
        if c_kind is None or "scales" not in first_comps:
            continue
        codes_dt = src.dtype(first_comps[c_kind])
        codes_sh2 = src.shape(first_comps[c_kind])
        if codes_dt not in ("I8", "U8") or len(codes_sh2) != 2:
            continue
        N, K_stored = codes_sh2
        K = K_stored * (2 if codes_dt == "U8" else 1)

        has_ms = "mscales" in first_comps
        has_mb = "mbiases" in first_comps
        ms_dt = src.dtype(first_comps["mscales"]) if has_ms else None
        mb_dt = src.dtype(first_comps["mbiases"]) if has_mb else None

        # Stack per-expert arrays; normalize 2-D block-major scales/mscales ([nb, N] -> [N, nb]) into 3-D bank layout.
        c_list: List[np.ndarray] = []
        s_list: List[np.ndarray] = []
        m_list: List[np.ndarray] = []
        b_list: List[np.ndarray] = []
        used_keys = []
        can_use_template = True
        for e in range(E):
            ec = by_exp[e]
            ck = ec[c_kind]
            sk = ec["scales"]
            if src.dtype(ck) != codes_dt or src.shape(ck) != codes_sh2:
                raise spec.SpecError(f"{ck}: inconsistent shape/dtype across experts")
            if src.dtype(sk) != "F32":
                raise spec.SpecError(f"{sk}: scales must be F32")
            c_list.append(src.array(ck))
            sc_arr = src.array(sk)
            if sc_arr.ndim == 1 and sc_arr.shape == (N,):
                s_list.append(sc_arr)
            elif sc_arr.ndim == 2 and sc_arr.shape[1] == N and sc_arr.shape[0] != N:
                s_list.append(np.ascontiguousarray(sc_arr.T))
                can_use_template = False
            elif sc_arr.ndim == 2 and sc_arr.shape[0] == N:
                s_list.append(sc_arr)
            elif sc_arr.ndim == 2 and sc_arr.shape[1] == N:
                s_list.append(np.ascontiguousarray(sc_arr.T))
                can_use_template = False
            else:
                raise spec.SpecError(f"{sk}: unsupported 2-D expert scales shape {list(sc_arr.shape)} for N={N}")
            used_keys.extend([ck, sk])
            if has_ms:
                mk_ = ec["mscales"]
                ms_arr = src.array(mk_)
                if ms_arr.ndim == 2 and ms_arr.shape[1] == N and ms_arr.shape[0] != N:
                    m_list.append(np.ascontiguousarray(ms_arr.T))
                    can_use_template = False
                elif ms_arr.ndim == 2 and ms_arr.shape[0] == N:
                    m_list.append(ms_arr)
                elif ms_arr.ndim == 2 and ms_arr.shape[1] == N:
                    m_list.append(np.ascontiguousarray(ms_arr.T))
                    can_use_template = False
                else:
                    raise spec.SpecError(f"{mk_}: unsupported 2-D expert mscales shape {list(ms_arr.shape)} for N={N}")
                used_keys.append(mk_)
            if has_mb:
                bk_ = ec["mbiases"]
                mb_arr = src.array(bk_)
                if mb_arr.ndim == 2 and mb_arr.shape[1] == N and mb_arr.shape[0] != N:
                    b_list.append(np.ascontiguousarray(mb_arr.T))
                    can_use_template = False
                else:
                    b_list.append(mb_arr)
                used_keys.append(bk_)

        c_stack = np.ascontiguousarray(np.stack(c_list, axis=0))
        s_stack = np.ascontiguousarray(np.stack(s_list, axis=0))
        m_stack = np.ascontiguousarray(np.stack(m_list, axis=0)) if has_ms else None
        b_stack = np.ascontiguousarray(np.stack(b_list, axis=0)) if has_mb else None

        h_override = _format_hint8_hadamard(cfg, f"{layer_prefix}.{moe_ns}.0.{proj}") if codes_dt == "I8" else None
        hint_fmt, canon_fmt = spec.infer_bank_format(
            codes_dt,
            c_stack.shape,
            s_stack.shape,
            mscales_dtype=ms_dt,
            mscales_shape=m_stack.shape if m_stack is not None else None,
            mbiases_dtype=mb_dt,
            mbiases_shape=b_stack.shape if b_stack is not None else None,
            hadamard=h_override,
        )
        # Disambiguate if both 3-D `mlp.experts` and 2-D `block_sparse_moe.experts` exist in the same layer.
        ns_tag = "" if moe_ns == "mlp.experts" else f".{moe_ns.split('.')[0]}"
        scales_v2_name = f"{layer_prefix}.mlp.switch_mlp.{proj}{ns_tag}.scales"
        tpl_base = f"{layer_prefix}.{moe_ns}.{{e}}.{proj}"
        pspec = spec.ProjectionSpec(
            projection=proj,
            hint_format=hint_fmt,
            canonical_format=canon_fmt,
            codes_dtype=codes_dt,
            codes_shape=(E, N, K_stored),
            scales_tensor=scales_v2_name,
            scales_shape=tuple(int(x) for x in s_stack.shape),
            codes_source_key=f"{tpl_base}.{c_kind}",
            scales_source_key=f"{tpl_base}.scales",
            mscales_dtype=ms_dt,
            mscales_shape=tuple(int(x) for x in m_stack.shape) if m_stack is not None else None,
            mscales_source_key=f"{tpl_base}.mscales" if has_ms else None,
            mbiases_dtype=mb_dt,
            mbiases_shape=tuple(int(x) for x in b_stack.shape) if b_stack is not None else None,
            mbiases_source_key=f"{tpl_base}.mbiases" if has_mb else None,
        )
        cbytes = {(proj, "codes"): c_stack.tobytes()}
        if m_stack is not None:
            cbytes[(proj, "mscales")] = m_stack.tobytes()
        if b_stack is not None:
            cbytes[(proj, "mbiases")] = b_stack.tobytes()
        sc_entry = (scales_v2_name, "F32", [int(x) for x in s_stack.shape], s_stack.tobytes())
        consumed.update(used_keys)
        bkey = (_is_mtp_prefix(layer_prefix), layer_prefix, layer, moe_ns, None)
        buckets.setdefault(bkey, []).append((pspec, cbytes, sc_entry, used_keys))

    # Merge buckets per (is_mtp, layer_prefix, layer): if a layer has >1 (moe_ns, group) bucket, assign group indices.
    by_layer: Dict[Tuple[bool, str, int], List[Tuple[str, Optional[int], List[Any]]]] = {}
    for (is_mtp, layer_prefix, layer, moe_ns, group), items in sorted(buckets.items()):
        by_layer.setdefault((is_mtp, layer_prefix, layer), []).append((moe_ns, group, items))

    result: List[_BankGroupData] = []
    for (is_mtp, layer_prefix, layer), grp_list in sorted(by_layer.items()):
        multi = len(grp_list) > 1
        for idx, (_moe_ns, explicit_group, items) in enumerate(grp_list):
            g_id = explicit_group if explicit_group is not None else (idx if multi else None)
            projs = [it[0] for it in items]
            E_set = {p.codes_shape[0] for p in projs}
            if len(E_set) != 1:
                raise spec.SpecError(f"layer {layer} projections have mismatched expert counts {sorted(E_set)}")
            E = next(iter(E_set))
            merged_cbytes: Dict[Tuple[str, str], bytes] = {}
            merged_scales: List[Tuple[str, str, List[int], bytes]] = []
            merged_consumed: List[str] = []
            # Sort scales in canonical projection order.
            items_sorted = sorted(items, key=lambda it: spec.canonical_proj_order_key(it[0].projection))
            for p, cb, sc_ent, ukeys in items_sorted:
                merged_cbytes.update(cb)
                merged_scales.append(sc_ent)
                merged_consumed.extend(ukeys)
            result.append(
                _BankGroupData(
                    layer_prefix=layer_prefix,
                    layer=layer,
                    is_mtp=is_mtp,
                    group=g_id,
                    num_experts=E,
                    projections=[it[0] for it in items_sorted],
                    component_bytes=merged_cbytes,
                    scale_entries=merged_scales,
                    consumed_v1_keys=merged_consumed,
                )
            )
    return result, consumed


def _classify_resident_shard(key: str, trunk_per_layer: bool) -> str:
    """Assign a non-routed tensor to `model-globals.safetensors` or `model-trunk[-LL].safetensors`."""
    if ".visual." in key or key.startswith("visual.") or ".vision" in key:
        return "model-globals.safetensors"
    m = _LAYER_RE.search(key)
    if m is None:
        return "model-globals.safetensors"
    layer = int(m.group(1))
    if trunk_per_layer:
        pfx = "model-mtp-trunk" if _is_mtp_prefix(key) else "model-trunk"
        return f"{pfx}-{_layer_tag(layer)}.safetensors"
    return "model-trunk.safetensors"


def _copy_aux_files(src_dir: Path, out_dir: Path) -> None:
    """Copy non-safetensors auxiliary files (tokenizer, generation config, etc.) deterministically."""
    skip = {"config.json", "model.safetensors.index.json"}
    for item in sorted(src_dir.iterdir(), key=lambda p: p.name):
        name = item.name
        if name in skip or name.endswith(".safetensors") or name.startswith("."):
            continue
        dst = out_dir / name
        if item.is_symlink():
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            shutil.copy2(item, dst, follow_symlinks=False)
        elif item.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(item, dst)
        elif item.is_file():
            shutil.copy2(item, dst)


def _preserve_shard_untouched(src_path: Path, dst_path: Path) -> str:
    """Preserve a pure non-expert shard byte-for-byte without rewriting it.

    Hard-links when source and destination share a filesystem (zero extra disk space, identical inode),
    falling back to an exact byte-for-byte copy across filesystems.
    """
    if dst_path.exists() or dst_path.is_symlink():
        dst_path.unlink()
    real_src = src_path.resolve()
    try:
        os.link(real_src, dst_path)
        return "hardlink"
    except OSError:
        shutil.copyfile(real_src, dst_path)
        return "copy"


def _unique_resident_name(preferred: str, reserved: set[str]) -> str:
    """Ensure a newly emitted resident shard name never collides with a preserved or routed shard."""
    if preferred not in reserved:
        return preferred
    stem = preferred[:-len(".safetensors")] if preferred.endswith(".safetensors") else preferred
    idx = 0
    while True:
        suffix = "-resident" if idx == 0 else f"-resident-{idx}"
        cand = f"{stem}{suffix}.safetensors"
        if cand not in reserved:
            return cand
        idx += 1


def repack_v1_to_v2(
    src_dir: Path,
    out_dir: Path,
    record_align: int = spec.PAGE_BYTES,
    trunk_per_layer: bool = False,
    verify: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Losslessly repack a HINT v1 pack into HINT v2 (`hint-packed-streaming-v2`).

    Experts-only repack rule (#122):
      - Any source shard with ZERO routed expert tensors (e.g. dedicated embed, vision, trunk, or engram
        shards) is preserved untouched via hard-link (same filesystem) or byte-for-byte copy with its
        exact original filename, tensor names, and bytes.
      - Only shards that contain routed experts are split/repacked: routed experts move into 16 KiB-aligned
        per-layer `model-[mtp-]layer-LL.safetensors` shards, while any non-routed tensors mixed into those
        routed shards move into resident shard(s) (`model-globals.safetensors` / `model-trunk[-LL].safetensors`)
        with their exact original tensor names and bytes.
    """
    spec.validate_record_align(record_align)
    src_root = Path(src_dir).resolve()
    out_root = Path(out_dir).resolve()
    if out_root == src_root or src_root in out_root.parents:
        raise spec.SpecError(f"output directory {out_root} cannot be the source or inside it ({src_root})")
    if (out_root / "config.json").exists():
        raise spec.SpecError(f"output directory {out_root} already contains config.json")

    cfg_path = src_root / "config.json"
    if not cfg_path.exists():
        raise spec.SpecError(f"{src_root}: missing config.json")
    cfg = json.loads(cfg_path.read_text())
    if not isinstance(cfg, dict):
        raise spec.SpecError(f"{cfg_path}: root must be a JSON object")
    mk_name, mk = _find_v1_marker(cfg)

    src = SafetensorsPack(src_root)
    bank_groups, consumed_routed = _collect_routed_banks(src, cfg)

    out_root.mkdir(parents=True, exist_ok=True)
    _copy_aux_files(src_root, out_root)

    # Plan routed layer shard names first so we can guard against any filename collision.
    by_shard: Dict[str, List[_BankGroupData]] = {}
    for bg in bank_groups:
        pfx = "model-mtp-layer" if bg.is_mtp else "model-layer"
        shard_name = f"{pfx}-{_layer_tag(bg.layer)}.safetensors"
        by_shard.setdefault(shard_name, []).append(bg)
    routed_shard_names = set(by_shard.keys())

    # Partition source shards into pure non-expert shards (preserved untouched) vs shards containing routed experts.
    keys_by_src_shard: Dict[str, List[str]] = {fname: [] for fname in src.files}
    for key in sorted(src.meta):
        fname = src.meta[key][0]
        keys_by_src_shard.setdefault(fname, []).append(key)

    weight_map: Dict[str, str] = {}
    total_logical_bytes = 0
    written_shards: List[str] = []
    preserved_shards: List[str] = []
    preserved_keys: set[str] = set()
    preserved_modes: Dict[str, str] = {}

    # 1. Preserve pure non-expert shards byte-for-byte (hard-link when possible, else copy).
    for fname in sorted(src.files):
        shard_keys = keys_by_src_shard.get(fname, [])
        if any(k in consumed_routed for k in shard_keys):
            continue
        if fname in routed_shard_names:
            raise spec.SpecError(f"preserved non-expert shard {fname} collides with emitted routed layer shard")
        src_shard_path = src_root / fname
        if not src_shard_path.exists():
            raise spec.SpecError(f"source shard {src_shard_path} missing on disk")
        mode = _preserve_shard_untouched(src_shard_path, out_root / fname)
        preserved_shards.append(fname)
        preserved_modes[fname] = mode
        written_shards.append(fname)
        for k in shard_keys:
            weight_map[k] = fname
            preserved_keys.add(k)
            if not spec.is_pad_key(k):
                _fn, _off, nbytes = src.file_offset(k)
                total_logical_bytes += nbytes

    reserved_names = set(preserved_shards) | routed_shard_names

    # 2. Write resident shards ONLY for non-routed tensors that were mixed inside routed source shards.
    resident_by_shard: Dict[str, List[str]] = {}
    for key in sorted(src.meta):
        if key in consumed_routed or key in preserved_keys or spec.is_pad_key(key):
            continue
        preferred = _classify_resident_shard(key, trunk_per_layer=trunk_per_layer)
        resident_by_shard.setdefault(preferred, []).append(key)

    resident_meta = {
        "hint_version": str(spec.BLOCK_VERSION_V2),
        "hint_layout": "resident",
        "page_bytes": str(spec.PAGE_BYTES),
    }
    emitted_resident_shards: List[str] = []
    for preferred_name in sorted(resident_by_shard):
        shard_name = _unique_resident_name(preferred_name, reserved_names)
        reserved_names.add(shard_name)
        keys = sorted(resident_by_shard[preferred_name])
        entries = [(k, src.dtype(k), src.shape(k), src.raw(k)) for k in keys]
        _ds, all_names, logical_sz = spec.write_aligned_safetensors(
            out_root / shard_name,
            entries,
            metadata=resident_meta,
            page_bytes=spec.PAGE_BYTES,
            align_keys=set(),  # 16 KiB header data_start; dense resident payload
            shard_stem=Path(shard_name).stem,
        )
        for k in all_names:
            weight_map[k] = shard_name
        total_logical_bytes += logical_sz
        written_shards.append(shard_name)
        emitted_resident_shards.append(shard_name)

    # 3. Write per-layer routed expert streaming shards (`model-[mtp-]layer-LL.safetensors`).

    all_layer_layouts: List[Tuple[int, spec.PackedRecordLayout]] = []
    for shard_name in sorted(by_shard):
        groups = sorted(by_shard[shard_name], key=lambda g: (g.group if g.group is not None else -1))
        packed_entries: List[Tuple[str, str, List[int], bytes]] = []
        scale_entries: List[Tuple[str, str, List[int], bytes]] = []
        layouts: List[spec.PackedRecordLayout] = []

        for bg in groups:
            g_sfx = f".g{bg.group}" if bg.group is not None else ""
            packed_name = f"{bg.layer_prefix}.mlp.switch_mlp{g_sfx}.packed_experts"
            layout = spec.build_packed_record_layout(
                bg.projections,
                num_experts=bg.num_experts,
                tensor_name=packed_name,
                record_align=record_align,
                segment_align=spec.SEGMENT_ALIGN,
                layer=bg.layer,
                group=bg.group,
            )
            packed_bytes = spec.pack_expert_bank_v2(bg.component_bytes, layout)
            packed_entries.append((packed_name, "U8", [layout.num_experts, layout.record_bytes], packed_bytes))
            scale_entries.extend(bg.scale_entries)
            layouts.append(layout)
            all_layer_layouts.append((bg.layer, layout))

        if len(layouts) == 1:
            schema_doc: Dict[str, Any] = layouts[0].to_schema_dict(include_source=True)
        else:
            schema_doc = {
                "version": spec.BLOCK_VERSION_V2,
                "format": spec.STREAMING_FORMAT_V2,
                "layer": groups[0].layer,
                "record_align": record_align,
                "segment_align": spec.SEGMENT_ALIGN,
                "scales_separate": True,
                "groups": [lay.to_schema_dict(include_source=True) for lay in layouts],
            }

        routed_meta = {
            "hint_version": str(spec.BLOCK_VERSION_V2),
            "hint_layout": "packed_streaming",
            "page_bytes": str(spec.PAGE_BYTES),
            "record_align": str(record_align),
            "packed_record_schema": json.dumps(schema_doc, separators=(",", ":")),
        }

        # Packed experts first, then separate resident .scales; EVERY tensor in routed shard is 16 KiB-aligned.
        shard_entries = packed_entries + scale_entries
        _ds, all_names, logical_sz = spec.write_aligned_safetensors(
            out_root / shard_name,
            shard_entries,
            metadata=routed_meta,
            page_bytes=spec.PAGE_BYTES,
            align_keys=None,  # align every packed_experts and .scales tensor to 16 KiB
            shard_stem=Path(shard_name).stem,
        )
        for k in all_names:
            weight_map[k] = shard_name
        total_logical_bytes += logical_sz
        written_shards.append(shard_name)

    # 3. Write deterministic `model.safetensors.index.json` (total_size excludes __pad__.).
    sorted_wm = {k: weight_map[k] for k in sorted(weight_map)}
    index_doc = {
        "metadata": {
            "total_size": total_logical_bytes,
            "format": spec.STREAMING_FORMAT_V2,
            "hint_version": spec.BLOCK_VERSION_V2,
        },
        "weight_map": sorted_wm,
    }
    (out_root / "model.safetensors.index.json").write_text(json.dumps(index_doc, indent=2) + "\n")

    # 4. Write updated `config.json` LAST (so a pack is only complete once config.json exists).
    out_cfg = json.loads(json.dumps(cfg))
    out_mk = out_cfg[mk_name]
    out_mk["version"] = spec.BLOCK_VERSION_V2
    out_mk["streaming"] = spec.streaming_config_block(
        page_bytes=spec.PAGE_BYTES,
        record_align=record_align,
        shard_layout="per_layer",
        scales_separate=True,
        pad_prefix=spec.PAD_PREFIX,
        layer_layouts=all_layer_layouts,
    )
    (out_root / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n")

    if verbose:
        print(
            f"[repack_hint_v2] {src_root} -> {out_root}: {len(written_shards)} shards "
            f"({len(preserved_shards)} preserved, {len(emitted_resident_shards)} resident, "
            f"{len(by_shard)} routed layers), record_align={record_align}, total_size={total_logical_bytes}"
        )

    if verify:
        fails = check_v2(out_root, src_v1_dir=src_root, verbose=verbose)
        if fails:
            raise spec.SpecError("v2 repack verification failed:\n  " + "\n  ".join(fails))

    return {
        "shards": sorted(written_shards),
        "preserved_shards": sorted(preserved_shards),
        "preserved_modes": preserved_modes,
        "resident_shards": sorted(emitted_resident_shards),
        "routed_layers": len(by_shard),
        "total_size": total_logical_bytes,
        "record_align": record_align,
        "marker": mk_name,
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Repack a HINT v1 pack to HINT v2 packed streaming format, or validate one.")
    ap.add_argument("--in", dest="src_in", type=Path, default=None, help="Input v1 pack (or v2 pack with --check)")
    ap.add_argument("--out", dest="out_dir", type=Path, default=None, help="Output v2 pack directory")
    ap.add_argument(
        "--record-align",
        type=int,
        default=spec.PAGE_BYTES,
        help="Per-expert record alignment in bytes (default 16384; minimum 4096, multiple of 4096)",
    )
    ap.add_argument(
        "--trunk-per-layer",
        action="store_true",
        help="Emit per-layer resident trunk shards (model-trunk-LL.safetensors) instead of one model-trunk.safetensors",
    )
    ap.add_argument(
        "--verify",
        action="store_true",
        help="Read back every packed expert record and verify bit-exact equality vs v1 and 100%% 16 KiB alignment",
    )
    ap.add_argument(
        "--check",
        action="store_true",
        help="Read-only validator on an existing v2 pack (--out if given else --in; --in acts as v1 ref when both set)",
    )
    ap.add_argument("--quiet", action="store_true", help="Suppress progress output")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.check:
        target = a.out_dir if a.out_dir is not None else a.src_in
        src_ref = a.src_in if (a.out_dir is not None and a.src_in is not None) else None
        if target is None:
            ap.error("--check requires --in <v2_pack> or --out <v2_pack>")
        fails = check_v2(target, src_v1_dir=src_ref, verbose=not a.quiet)
        for f in fails:
            print(f"FAIL {f}")
        return 0 if not fails else 1

    if a.src_in is None or a.out_dir is None:
        ap.error("--in and --out are required unless --check is set")
    repack_v1_to_v2(
        a.src_in,
        a.out_dir,
        record_align=a.record_align,
        trunk_per_layer=a.trunk_per_layer,
        verify=a.verify,
        verbose=not a.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
