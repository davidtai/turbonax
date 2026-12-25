#!/usr/bin/env python3
"""Check a schema v2 packed streaming HINT pack (`hint-packed-streaming-v2`) across the entire HINT family
(HINT8, HINT8-RF, HINT4M, HINT4L, HINT4-G8, HINT4-G16B, HINT4XL, and mixed-format packs), numpy only.

    v2_check.py <v2_pack>                        # config v2 marker, shard stamps, 16 KiB alignment, zero gaps,
                                                 # __pad__. zero bytes & total_size exclusion, packed_record_schema,
                                                 # expert offsets, zero intra-record padding, scale floors
    v2_check.py <v2_pack> --src <v1_pack>        # also bit-exact roundtrip verification of EVERY resident tensor
                                                 # and EVERY unpacked expert's codes/mscales/mbiases/scales vs v1

Exit 0 when the pack passes; every failure is printed by name.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
QDIR = HERE.parent
if str(QDIR) not in sys.path:
    sys.path.insert(0, str(QDIR))

import hint_spec as spec  # noqa: E402

_ROUTED_KEY_RE = re.compile(
    r"(?:\.mlp\.(?:switch_mlp|experts)\.|"
    r"\.block_sparse_moe\.experts\.|"
    r"\.packed_experts$)"
)
_ROUTED_SHARD_RE = re.compile(r"^model-(?:mtp-)?layer-\d+\.safetensors$")


class SafetensorsPack:
    """Lightweight numpy-only safetensors pack reader (single-shard or indexed)."""

    def __init__(self, root: Path):
        self.root = Path(root)
        idx = self.root / "model.safetensors.index.json"
        if idx.exists():
            doc = json.loads(idx.read_text())
            wm = doc.get("weight_map")
            if not isinstance(wm, dict):
                raise ValueError(f"{idx}: missing weight_map")
            self.index_doc: Optional[Dict[str, Any]] = doc
            self.weight_map: Dict[str, str] = {str(k): str(v) for k, v in wm.items()}
            self.files: List[str] = sorted(set(self.weight_map.values()))
        else:
            self.index_doc = None
            self.weight_map = {}
            self.files = ["model.safetensors"]
        self.shard_headers: Dict[str, Tuple[Dict[str, Any], int, bytes]] = {}
        self.meta: Dict[str, Tuple[str, Dict[str, Any], int]] = {}
        for fname in self.files:
            p = self.root / fname
            if not p.exists():
                continue
            with p.open("rb") as fp:
                raw_len = fp.read(8)
                if len(raw_len) != 8:
                    raise ValueError(f"{p}: truncated safetensors header length")
                hdr_len = struct.unpack("<Q", raw_len)[0]
                hdr_raw = fp.read(hdr_len)
                if len(hdr_raw) != hdr_len:
                    raise ValueError(f"{p}: truncated safetensors header")
            hdr = json.loads(hdr_raw.decode("utf-8"))
            data_start = 8 + hdr_len
            self.shard_headers[fname] = (hdr, data_start, hdr_raw)
            for key, info in hdr.items():
                if key != "__metadata__":
                    self.meta[key] = (fname, info, data_start)

    def dtype(self, key: str) -> str:
        return self.meta[key][1]["dtype"]

    def shape(self, key: str) -> List[int]:
        return [int(x) for x in self.meta[key][1]["shape"]]

    def file_offset(self, key: str) -> Tuple[str, int, int]:
        fname, info, data_start = self.meta[key]
        o0, o1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        return fname, data_start + o0, o1 - o0

    def raw(self, key: str) -> bytes:
        fname, off, nbytes = self.file_offset(key)
        with (self.root / fname).open("rb") as fp:
            fp.seek(off)
            data = fp.read(nbytes)
        if len(data) != nbytes:
            raise EOFError(f"{self.root / fname}: short read for {key}")
        return data

    def array(self, key: str) -> np.ndarray:
        dt = self.dtype(key)
        if dt not in spec.HINT_DTYPE_NP:
            raise ValueError(f"{key}: unsupported dtype {dt}")
        return np.frombuffer(self.raw(key), dtype=spec.HINT_DTYPE_NP[dt]).reshape(self.shape(key))


def parse_shard_schemas(schema_json: str) -> List[spec.PackedRecordLayout]:
    """Parse a routed shard's `__metadata__['packed_record_schema']` (single group or multi-group)."""
    doc = json.loads(schema_json)
    if not isinstance(doc, dict):
        raise spec.SpecError("packed_record_schema JSON must be an object")
    if "groups" in doc:
        groups = doc["groups"]
        if not isinstance(groups, list) or not groups:
            raise spec.SpecError("packed_record_schema.groups must be a non-empty list")
        return [spec.PackedRecordLayout.from_schema_dict(g) for g in groups]
    return [spec.PackedRecordLayout.from_schema_dict(doc)]


def _extract_v2_marker(cfg: Dict[str, Any], fails: List[str]) -> Optional[Tuple[str, Dict[str, Any]]]:
    candidates: List[Tuple[str, Dict[str, Any]]] = []
    qc = cfg.get("quantization_config")
    if isinstance(qc, dict) and qc.get("quant_method") == spec.QUANT_METHOD:
        candidates.append(("quantization_config", qc))
    for k in ("hint8_quant", "hint4l_quant"):
        v = cfg.get(k)
        if isinstance(v, dict):
            candidates.append((k, v))
    if len(candidates) != 1:
        names = [c[0] for c in candidates]
        fails.append(f"config.json: expected exactly 1 HINT marker block, found {len(candidates)} ({names})")
        return None
    return candidates[0]


def _check_streaming_block(mk_name: str, mk: Dict[str, Any], fails: List[str]) -> Optional[Dict[str, Any]]:
    ver = mk.get("version")
    if ver != spec.BLOCK_VERSION_V2 or isinstance(ver, bool):
        fails.append(f"config.json {mk_name}.version = {ver!r}, expected {spec.BLOCK_VERSION_V2}")
        return None
    st = mk.get("streaming")
    if not isinstance(st, dict):
        fails.append(f"config.json {mk_name}.streaming is missing or not an object")
        return None
    if st.get("format") != spec.STREAMING_FORMAT_V2:
        fails.append(f"config.json {mk_name}.streaming.format = {st.get('format')!r}, expected {spec.STREAMING_FORMAT_V2!r}")
    if st.get("page_bytes") != spec.PAGE_BYTES or isinstance(st.get("page_bytes"), bool):
        fails.append(f"config.json {mk_name}.streaming.page_bytes = {st.get('page_bytes')!r}, expected {spec.PAGE_BYTES}")
    ra = st.get("record_align")
    try:
        spec.validate_record_align(ra)
    except spec.SpecError as exc:
        fails.append(f"config.json {mk_name}.streaming.record_align: {exc}")
    if st.get("shard_layout") != "per_layer":
        fails.append(f"config.json {mk_name}.streaming.shard_layout = {st.get('shard_layout')!r}, expected 'per_layer'")
    if st.get("scales_separate") is not True:
        fails.append(f"config.json {mk_name}.streaming.scales_separate = {st.get('scales_separate')!r}, expected True")
    if st.get("pad_prefix") != spec.PAD_PREFIX:
        fails.append(f"config.json {mk_name}.streaming.pad_prefix = {st.get('pad_prefix')!r}, expected {spec.PAD_PREFIX!r}")
    seg_align = st.get("segment_align", spec.SEGMENT_ALIGN)
    if not isinstance(seg_align, int) or isinstance(seg_align, bool) or seg_align <= 0 or (seg_align & (seg_align - 1)) != 0:
        fails.append(f"config.json {mk_name}.streaming.segment_align = {seg_align!r}, must be a power of 2")
    return st if not fails else None


def _reconstruct_v1_expert_component(
    src: SafetensorsPack,
    source_key: str,
    E: int,
    per_expert_shape: Sequence[int],
    dtype: str,
) -> Optional[np.ndarray]:
    """Read a v1 source component (either stacked 3-D key or `...experts.{e}...` 2-D template)."""
    if "{e}" in source_key:
        parts = []
        want_sh = list(per_expert_shape)
        want_t = [want_sh[1], want_sh[0]] if len(want_sh) == 2 else None
        for e in range(E):
            ekey = source_key.replace("{e}", str(e))
            if ekey not in src.meta or src.dtype(ekey) != dtype:
                return None
            sh = src.shape(ekey)
            if sh == want_sh:
                parts.append(src.array(ekey))
            elif want_t is not None and sh == want_t:
                parts.append(np.ascontiguousarray(src.array(ekey).T))
            else:
                return None
        return np.stack(parts, axis=0)
    if source_key not in src.meta:
        return None
    if src.dtype(source_key) != dtype or src.shape(source_key) != [E, *per_expert_shape]:
        return None
    return src.array(source_key)


def check_v2(
    pack_dir: Path,
    src_v1_dir: Optional[Path] = None,
    verbose: bool = True,
) -> List[str]:
    """Validate a v2 packed streaming HINT pack. Returns a list of failure descriptions (empty = PASS)."""
    fails: List[str] = []
    root = Path(pack_dir)

    cfg_path = root / "config.json"
    if not cfg_path.exists():
        return [f"{cfg_path}: missing config.json"]
    try:
        cfg = json.loads(cfg_path.read_text())
    except Exception as exc:  # noqa: BLE001
        return [f"{cfg_path}: invalid JSON: {exc}"]
    if not isinstance(cfg, dict):
        return [f"{cfg_path}: root must be a JSON object"]

    mk_pair = _extract_v2_marker(cfg, fails)
    if mk_pair is None:
        return fails
    mk_name, mk = mk_pair
    st = _check_streaming_block(mk_name, mk, fails)
    if st is None:
        return fails

    page_bytes = int(st["page_bytes"])
    record_align = int(st["record_align"])
    pad_prefix = str(st["pad_prefix"])

    idx_path = root / "model.safetensors.index.json"
    if not idx_path.exists():
        return [f"{idx_path}: missing model.safetensors.index.json"]
    try:
        pk = SafetensorsPack(root)
    except Exception as exc:  # noqa: BLE001
        return [f"{root}: failed to read safetensors pack: {exc}"]

    assert pk.index_doc is not None
    idx_meta = pk.index_doc.get("metadata")
    if not isinstance(idx_meta, dict) or not isinstance(idx_meta.get("total_size"), int) or isinstance(idx_meta.get("total_size"), bool):
        fails.append("model.safetensors.index.json: metadata.total_size must be an integer")
        want_total_size = -1
    else:
        want_total_size = int(idx_meta["total_size"])

    # Check missing or orphan shard files.
    disk_shards = sorted(p.name for p in root.glob("*.safetensors"))
    indexed_shards = sorted(set(pk.weight_map.values()))
    for fname in indexed_shards:
        if not (root / fname).exists():
            fails.append(f"{fname}: listed in index weight_map but missing on disk")
    for fname in disk_shards:
        if fname not in indexed_shards:
            fails.append(f"{fname}: orphan .safetensors shard on disk not listed in index")
    if fails:
        return fails

    # Check every shard header, stamps, alignment, zero gaps, pads, and layout separation.
    computed_logical_total = 0
    observed_keys: Dict[str, str] = {}
    routed_layouts_by_layer: List[Tuple[int, spec.PackedRecordLayout, str]] = []
    resident_keys: List[str] = []
    preserved_shards = 0

    for fname in indexed_shards:
        p = root / fname
        file_size = os.path.getsize(p)
        hdr, data_start, hdr_raw = pk.shard_headers[fname]

        # 1. Entries: zero gaps, valid sizes, pad byte verification (required for ALL shards).
        tensor_entries: List[Tuple[int, int, str, Dict[str, Any]]] = []
        for key, info in hdr.items():
            if key == "__metadata__":
                continue
            o0, o1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            dt = info["dtype"]
            sh = [int(x) for x in info["shape"]]
            try:
                expected_nbytes = spec.tensor_nbytes(dt, sh)
            except spec.SpecError as exc:
                fails.append(f"{fname}:{key}: {exc}")
                continue
            if o1 - o0 != expected_nbytes:
                fails.append(f"{fname}:{key}: data_offsets span {o1 - o0} != {dt}{sh} ({expected_nbytes})")
            if key in observed_keys:
                fails.append(f"{key}: appears in both {observed_keys[key]} and {fname}")
            observed_keys[key] = fname
            if pk.weight_map.get(key) != fname:
                fails.append(f"{fname}:{key}: weight_map maps to {pk.weight_map.get(key)!r}")
            tensor_entries.append((o0, o1, key, info))

        tensor_entries.sort(key=lambda item: item[0])
        cursor = 0
        has_routed_key = False
        for o0, o1, key, info in tensor_entries:
            if o0 != cursor:
                fails.append(f"{fname}:{key}: data gap or overlap (starts at {o0}, previous ended at {cursor})")
            cursor = o1
            if key.startswith(pad_prefix):
                if info["dtype"] != "U8" or len(info["shape"]) != 1:
                    fails.append(f"{fname}:{key}: pad tensor must be 1-D U8, got {info['dtype']} {info['shape']}")
                pad_len = o1 - o0
                if pad_len <= 0 or pad_len >= page_bytes:
                    fails.append(f"{fname}:{key}: pad length {pad_len} out of range (0, {page_bytes})")
                raw_pad = pk.raw(key)
                if any(b != 0 for b in raw_pad):
                    fails.append(f"{fname}:{key}: corrupted pad tensor contains non-zero bytes")
            else:
                computed_logical_total += (o1 - o0)
                if _ROUTED_KEY_RE.search(key):
                    has_routed_key = True
        if data_start + cursor != file_size:
            fails.append(f"{fname}: data section ends at {data_start + cursor}, file size is {file_size}")

        # 2. Classify shard:
        #    - Preserved untouched non-expert shard (no hint_version / hint_layout, non-routed name, zero routed keys)
        #    - Emitted v2 resident shard (hint_version='2', hint_layout='resident', 16 KiB aligned, zero routed keys)
        #    - Routed streaming shard (hint_version='2', hint_layout='packed_streaming', 16 KiB aligned, packed_record_schema)
        meta = hdr.get("__metadata__")
        meta_dict = meta if isinstance(meta, dict) else None
        hv = meta_dict.get("hint_version") if meta_dict is not None else None
        layout_kind = meta_dict.get("hint_layout") if meta_dict is not None else None
        is_routed_name = bool(_ROUTED_SHARD_RE.match(fname))

        if hv is not None and hv != "2":
            fails.append(f"{fname}: __metadata__.hint_version={hv!r}, expected '2' (mixed v1/v2 shard)")
            continue
        if layout_kind is not None and hv != "2":
            fails.append(f"{fname}: __metadata__.hint_layout={layout_kind!r} without hint_version='2' (mixed v1/v2 shard)")
            continue

        # Preserved untouched non-expert shard (experts-only repack rule #122): no hint_version stamp required.
        if hv is None and layout_kind is None:
            if is_routed_name:
                fails.append(f"{fname}: routed shard missing __metadata__.hint_version='2' (mixed v1/v2 shard)")
                continue
            if has_routed_key:
                fails.append(f"{fname}: routed expert tensor in unstamped v1 shard (mixed v1/v2 shard)")
                continue
            preserved_shards += 1
            for _o0, _o1, key, _info in tensor_entries:
                if not key.startswith(pad_prefix):
                    resident_keys.append(key)
            continue

        # From here on, shard is explicitly v2 (`hv == '2'`), so 16 KiB header alignment and stamps are mandatory.
        assert meta_dict is not None
        if data_start % page_bytes != 0:
            fails.append(f"{fname}: data_start={data_start} is not a multiple of page_bytes={page_bytes}")
        stripped = hdr_raw.rstrip(b" ")
        trailing = hdr_raw[len(stripped) :]
        if any(b != 0x20 for b in trailing):
            fails.append(f"{fname}: non-space bytes in header padding")
        if meta_dict.get("page_bytes") != str(page_bytes):
            fails.append(f"{fname}: __metadata__.page_bytes={meta_dict.get('page_bytes')!r}, expected '{page_bytes}'")
        if layout_kind not in ("resident", "packed_streaming"):
            fails.append(f"{fname}: __metadata__.hint_layout={layout_kind!r}, expected 'resident' or 'packed_streaming'")
            continue

        # 3. Resident vs packed_streaming checks.
        if layout_kind == "resident":
            if is_routed_name:
                fails.append(f"{fname}: routed shard filename stamped hint_layout='resident'")
            for _o0, _o1, key, _info in tensor_entries:
                if key.startswith(pad_prefix):
                    continue
                if _ROUTED_KEY_RE.search(key):
                    fails.append(f"{fname}:{key}: routed expert tensor leaked into resident shard")
                resident_keys.append(key)
            continue

        # layout_kind == "packed_streaming"
        if not is_routed_name:
            fails.append(f"{fname}: packed_streaming shard has unexpected filename (expected model-[mtp-]layer-LL.safetensors)")
        if meta_dict.get("record_align") != str(record_align):
            fails.append(f"{fname}: __metadata__.record_align={meta_dict.get('record_align')!r}, expected '{record_align}'")
        raw_schema = meta_dict.get("packed_record_schema")
        if not isinstance(raw_schema, str) or not raw_schema.strip():
            fails.append(f"{fname}: missing __metadata__.packed_record_schema")
            continue
        try:
            layouts = parse_shard_schemas(raw_schema)
        except Exception as exc:  # noqa: BLE001
            fails.append(f"{fname}: invalid packed_record_schema: {exc}")
            continue

        expected_packed_keys = {lay.tensor for lay in layouts}
        expected_scale_keys = {sc.tensor for lay in layouts for sc in lay.scales}
        expected_non_pad = expected_packed_keys | expected_scale_keys
        actual_non_pad = {key for _o0, _o1, key, _info in tensor_entries if not key.startswith(pad_prefix)}
        if actual_non_pad != expected_non_pad:
            extra = sorted(actual_non_pad - expected_non_pad)
            missing = sorted(expected_non_pad - actual_non_pad)
            fails.append(f"{fname}: tensors mismatch packed_record_schema (missing={missing}, extra={extra})")
            continue

        max_packed_end = 0
        for lay in layouts:
            if lay.record_align != record_align:
                fails.append(f"{fname}:{lay.tensor}: schema record_align={lay.record_align} != config {record_align}")
            if lay.layer is None:
                fails.append(f"{fname}:{lay.tensor}: packed_record_schema missing layer index")
            else:
                routed_layouts_by_layer.append((lay.layer, lay, fname))

            info = hdr[lay.tensor]
            o0, o1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            max_packed_end = max(max_packed_end, o1)
            if info["dtype"] != "U8" or [int(x) for x in info["shape"]] != [lay.num_experts, lay.record_bytes]:
                fails.append(
                    f"{fname}:{lay.tensor}: got {info['dtype']} {info['shape']}, expected U8 [{lay.num_experts}, {lay.record_bytes}]"
                )
                continue
            tensor_file_off = data_start + o0
            if tensor_file_off % page_bytes != 0:
                fails.append(f"{fname}:{lay.tensor}: file offset {tensor_file_off} is not {page_bytes}-byte aligned")
            for e in range(lay.num_experts):
                exp_off = tensor_file_off + e * lay.record_bytes
                if exp_off % record_align != 0 or exp_off % spec.MIN_RECORD_ALIGN != 0:
                    fails.append(
                        f"{fname}:{lay.tensor} expert {e}: file offset {exp_off} is not aligned to record_align={record_align}"
                    )
                    break

            # Verify zero intra-record padding and I8 clamp [-127, 127].
            packed_raw = pk.raw(lay.tensor)
            try:
                unpacked = spec.unpack_expert_bank_v2(packed_raw, lay, check_zero_pad=True)
            except spec.SpecError as exc:
                fails.append(f"{fname}:{lay.tensor}: {exc}")
                continue
            for seg in lay.segments:
                if seg.component == "codes" and seg.dtype == "I8":
                    arr = unpacked[(seg.projection, seg.component)]
                    if arr.size and int(np.max(np.abs(arr.astype(np.int16)))) > 127:
                        fails.append(f"{fname}:{lay.tensor} {seg.projection}.codes: contains -128 (outside [-127, 127])")

        # Verify separate resident .scales tensors sit AFTER packed_experts and are 16 KiB-aligned, finite, >= floor.
        for lay in layouts:
            for sc in lay.scales:
                info = hdr[sc.tensor]
                o0 = int(info["data_offsets"][0])
                if o0 < max_packed_end:
                    fails.append(f"{fname}:{sc.tensor}: scales offset {o0} precedes packed_experts end {max_packed_end}")
                sc_file_off = data_start + o0
                if sc_file_off % page_bytes != 0:
                    fails.append(f"{fname}:{sc.tensor}: file offset {sc_file_off} is not {page_bytes}-byte aligned")
                if info["dtype"] != "F32" or [int(x) for x in info["shape"]] != list(sc.shape):
                    fails.append(f"{fname}:{sc.tensor}: got {info['dtype']} {info['shape']}, expected F32 {list(sc.shape)}")
                    continue
                arr = pk.array(sc.tensor)
                if not np.all(np.isfinite(arr)) or np.any(arr < spec.SCALE_FLOOR):
                    fails.append(f"{fname}:{sc.tensor}: scale is non-finite or below floor {spec.SCALE_FLOOR}")

    # Check index weight_map completeness and total_size (strictly excluding __pad__.).
    for key in pk.weight_map:
        if key not in observed_keys:
            fails.append(f"model.safetensors.index.json: weight_map names missing tensor {key}")
    if want_total_size != -1 and computed_logical_total != want_total_size:
        fails.append(
            f"model.safetensors.index.json: metadata.total_size={want_total_size} != non-pad tensor bytes {computed_logical_total}"
        )

    # Cross-check config.json streaming.packed_record_schema if present.
    cfg_schema = st.get("packed_record_schema")
    if cfg_schema is not None and routed_layouts_by_layer:
        want_block = spec.streaming_config_block(
            page_bytes=page_bytes,
            record_align=record_align,
            shard_layout="per_layer",
            scales_separate=True,
            pad_prefix=pad_prefix,
            layer_layouts=[(layer_idx, lay) for layer_idx, lay, _fn in routed_layouts_by_layer],
        )["packed_record_schema"]
        if cfg_schema != want_block:
            fails.append("config.json: streaming.packed_record_schema disagrees with routed shards' schemas")

    # Optional bit-exact comparison against v1 source pack.
    if src_v1_dir is not None and not fails:
        src = SafetensorsPack(src_v1_dir)
        accounted_v1: set[str] = set()

        for key in resident_keys:
            if key not in src.meta:
                fails.append(f"verify: resident tensor {key} not found in v1 source {src_v1_dir}")
                continue
            accounted_v1.add(key)
            if pk.dtype(key) != src.dtype(key) or pk.shape(key) != src.shape(key):
                fails.append(f"verify: resident tensor {key} metadata mismatch vs v1")
                continue
            if pk.raw(key) != src.raw(key):
                fails.append(f"verify: resident tensor {key} bytes differ from v1")

        for _layer_idx, lay, fname in routed_layouts_by_layer:
            packed_raw = pk.raw(lay.tensor)
            unpacked = spec.unpack_expert_bank_v2(packed_raw, lay, check_zero_pad=True)
            for seg in lay.segments:
                skey = seg.source_key
                if skey is None:
                    fails.append(f"verify: {fname}:{lay.tensor} {seg.projection}.{seg.component} has no source_key")
                    continue
                if "{e}" in skey:
                    for e in range(lay.num_experts):
                        accounted_v1.add(skey.replace("{e}", str(e)))
                else:
                    accounted_v1.add(skey)
                ref_arr = _reconstruct_v1_expert_component(src, skey, lay.num_experts, seg.shape, seg.dtype)
                if ref_arr is None:
                    fails.append(f"verify: missing or shape-mismatched v1 source tensor {skey}")
                    continue
                got_arr = unpacked[(seg.projection, seg.component)]
                if not np.array_equal(got_arr, ref_arr):
                    fails.append(f"verify: {fname}:{lay.tensor} {seg.projection}.{seg.component} differs from v1 {skey}")

            for sc in lay.scales:
                skey = sc.source_key
                if skey is None:
                    fails.append(f"verify: {fname}:{sc.tensor} has no source_key")
                    continue
                if "{e}" in skey:
                    for e in range(lay.num_experts):
                        accounted_v1.add(skey.replace("{e}", str(e)))
                else:
                    accounted_v1.add(skey)
                ref_sc = _reconstruct_v1_expert_component(src, skey, lay.num_experts, sc.shape[1:], sc.dtype)
                if ref_sc is None:
                    fails.append(f"verify: missing or shape-mismatched v1 source scale {skey}")
                    continue
                got_sc = pk.array(sc.tensor)
                if not np.array_equal(got_sc.view(np.uint32), ref_sc.view(np.uint32)):
                    fails.append(f"verify: {fname}:{sc.tensor} scales differ bit-for-bit from v1 {skey}")

        missing_v1 = sorted(k for k in src.meta if k not in accounted_v1 and not spec.is_pad_key(k))
        if missing_v1:
            fails.append(f"verify: {len(missing_v1)} v1 source tensors not present in v2 pack (e.g. {missing_v1[:4]})")

    if verbose:
        n_layers = len({lay_idx for lay_idx, _lay, _fn in routed_layouts_by_layer})
        status = "PASS" if not fails else f"FAIL ({len(fails)} errors)"
        print(
            f"[v2_check] {root}: {status} | marker={mk_name} v2 | shards={len(indexed_shards)} "
            f"(preserved={preserved_shards}) | routed_layers={n_layers} | "
            f"resident_tensors={len(resident_keys)} | total_size={computed_logical_total}"
        )
    return fails


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Validate a HINT v2 packed streaming pack.")
    ap.add_argument("pack", type=Path, help="Path to the HINT v2 pack directory")
    ap.add_argument("--src", type=Path, default=None, help="Optional v1 source pack directory for bit-exact verification")
    ap.add_argument("--quiet", action="store_true", help="Suppress summary line")
    a = ap.parse_args(argv)
    fails = check_v2(a.pack, src_v1_dir=a.src, verbose=not a.quiet)
    for f in fails:
        print(f"FAIL {f}")
    if not a.quiet:
        print("PASS" if not fails else f"{len(fails)} failures")
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
