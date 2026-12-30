#!/usr/bin/env python3
"""Width-parameterized HINT3–HINT6 v2 quantizer (turbonax #268, #292): 16s x 16d half-bits formula, zero LUT.

    hint_v2.py probe  --src <16-bit source> --hessians <dir> --out <probe.json>
                      [--bits 3|4|5|6] [--scope experts|trunk|all] [--layers 5,20,35] [--experts 32] [--tables ...]
    hint_v2.py build  --src <16-bit source> --hessians <dir> --base <pack> --dst <pack>
                      [--bits 3|4|5|6] [--trunk-bits 3|4|5|6] [--down-bits 3|4|5|6]
                      [--scope experts|trunk|all] [--emit-as-hint8]
    hint_v2.py expand --pack <v2 or HINT4L pack> --dst <int8 pack>
                      [--bits 3|4|5|6] [--trunk-bits 3|4|5|6] [--down-bits 3|4|5|6]
                      [--scope experts|trunk|all]
    hint_v2.py check  --base <base pack> --pack <v2 pack> [--expanded <int8 pack>]
                      [--bits 3|4|5|6] [--trunk-bits 3|4|5|6] [--down-bits 3|4|5|6]
                      [--scope experts|trunk|all]

probe:  rounds routed expert banks and/or dense trunk linears with GPTQ on the collected Hessians for the selected
        width table (or explicit --tables) against HINT4L and writes relative Hessian-weighted errors.
build:  rounds the targeted scope (experts, trunk, or all) with the standard recipe's settings using the canonical
        HINT{3,4,5,6} v2 table (16s x 16d, 8-bit U8 selectors, b256-plane single-tensor packing); every other tensor
        keeps the base pack's bytes (untouched shards are hard links). Mirrors `hint4_v2` on 4-bit expert packs.
expand: decodes packed 3D routed experts ([E, N, K]) and/or 2D dense trunk/shared-expert linears ([N, K], row-major
        mscales [N, (K/256)*M_B] and reshaping scales to 1-D [N] when K == 256) losslessly to HINT8 (I8-H256-B256F)
        for offline parity/KLD checks against the reference HINT8 path.
check:  verifies a v2 pack against its base (only targeted scope tensors differ; untouched tensors are byte-identical),
        and an expanded pack against its packed source.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import quantize_hint4l as qh  # noqa: E402
import quantize_ple_ngram as qn  # noqa: E402
import splice_trunk as st  # noqa: E402
from formats.block_lut import (  # noqa: E402
    HINT4_LUT_G16,
    b256_plane_block_bytes,
    pack_mscales_g8_m5,
    unpack_codes_b256_plane,
    unpack_mscales_g8_m5,
)
from formats.formula_lut import (  # noqa: E402
    HINT_V2_CONSTANTS_HEX,
    HINT_V2_TABLES,
    HalfBitsShiftLut,
    parse,
)
from formats.gpu_lut import RoundForm, round_tensor  # noqa: E402
from formats.job_memory import after_tensor, read_range  # noqa: E402

VALID_BITS = (2, 3, 4, 5, 6)
VALID_SCOPES = ("experts", "trunk", "all")
_LEVELS_TO_BITS = {4: 2, 8: 3, 16: 4, 32: 5, 64: 6}


def group_size_for_bits(bits: int) -> int:
    if bits not in HINT_V2_TABLES:
        raise ValueError(f"unsupported bits={bits}; expected one of {VALID_BITS}")
    return HINT_V2_TABLES[bits].group_size


def mscales_block_bytes(bits: int) -> int:
    if bits not in HINT_V2_TABLES:
        raise ValueError(f"unsupported bits={bits}; expected one of {VALID_BITS}")
    return 20 if bits == 2 else 16


def format_id(bits: int) -> str:
    if bits not in HINT_V2_TABLES:
        raise ValueError(f"unsupported bits={bits}; expected one of {VALID_BITS}")
    return "hint2v2-g8-m5" if bits == 2 else f"hint{bits}v2-g16-m8"


def layout_id(bits: int) -> str:
    if bits not in HINT_V2_TABLES:
        raise ValueError(f"unsupported bits={bits}; expected one of {VALID_BITS}")
    return "L2G8M5-H256-B256F-V2" if bits == 2 else f"L{bits}G16M8-H256-B256F-V2"


def trunk_layout_id(bits: int) -> str:
    """Layout ID for 2-D trunk linears with row-major mscales [N, (K/256)*M_B] and block-major scales [K/256, N]."""
    if bits not in HINT_V2_TABLES:
        raise ValueError(f"unsupported bits={bits}; expected one of {VALID_BITS}")
    return "L2G8M5-H256-B256F-RM-V2" if bits == 2 else f"L{bits}G16M8-H256-B256F-RM-V2"


def expert_format_id(bits: int, down_bits: Optional[int] = None) -> str:
    if down_bits is None or down_bits == bits:
        return format_id(bits)
    if bits not in HINT_V2_TABLES or down_bits not in HINT_V2_TABLES:
        raise ValueError(f"unsupported bits={bits}, down_bits={down_bits}; expected one of {VALID_BITS}")
    if (bits == 2) != (down_bits == 2):
        raise ValueError("cannot mix 2-bit (G8M5) with 3..6-bit (G16M8) in --down-bits")
    return f"hint{bits}+down{down_bits}v2-g16-m8"


def expert_layout_id(bits: int, down_bits: Optional[int] = None) -> str:
    if down_bits is None or down_bits == bits:
        return layout_id(bits)
    if bits not in HINT_V2_TABLES or down_bits not in HINT_V2_TABLES:
        raise ValueError(f"unsupported bits={bits}, down_bits={down_bits}; expected one of {VALID_BITS}")
    if (bits == 2) != (down_bits == 2):
        raise ValueError("cannot mix 2-bit (G8M5) with 3..6-bit (G16M8) in --down-bits")
    return f"L{bits}+D{down_bits}G16M8-H256-B256F-V2"


def is_down_expert_bank(base: str) -> bool:
    return base.endswith(".down_proj")


def scope_parts(scope: str) -> Tuple[str, ...]:
    if scope == "experts":
        return ("experts",)
    if scope == "trunk":
        return ("trunk",)
    if scope == "all":
        return ("experts", "trunk")
    raise ValueError(f"unsupported scope={scope!r}; expected one of {VALID_SCOPES}")


def recipe_form(lut: np.ndarray, bits: Optional[int] = None, stacked: bool = True) -> RoundForm:
    """The standard recipe's rounding of a tensor or expert bank (tools/quantize/README.md), with this table."""
    if bits is None:
        if lut.ndim != 2 or int(lut.shape[1]) not in _LEVELS_TO_BITS:
            raise ValueError(f"LUT shape {list(lut.shape)} is not [N_LUT, 2**bits] for bits in {VALID_BITS}")
        bits = _LEVELS_TO_BITS[int(lut.shape[1])]
    if int(lut.shape[1]) != (1 << bits):
        raise ValueError(f"bits={bits} requires LUT with {1 << bits} columns, got {list(lut.shape)}")
    s = qh.convert_settings(qh.with_parser_defaults(argparse.Namespace(src=Path("."), dst=Path("."), no_hessians=True)))
    alphas = qn.M8_ALPHAS if lut.shape[0] > 16 else s["alphas"]
    return RoundForm(
        f"hint{bits}",
        stacked=stacked,
        group_size=group_size_for_bits(bits),
        lut=lut,
        passes=s["passes"],
        alphas=alphas,
        bf16_outer=s["bf16_scales"],
        damp=s["gptq_damp"],
        cd_iters=s["cd_iters"],
    )


def _src_shape(src: st.Source, key: str) -> List[int]:
    f = src.root / src.wm[key]
    if f.name not in src.hdrs:
        src.hdrs[f.name] = qh.read_safetensors_header(f)
    return list(src.hdrs[f.name][0][key]["shape"])


def src_trunk_bases(src: st.Source, layers: Optional[set[int]] = None) -> List[str]:
    """2D dense trunk / shared-expert linear base names in a 16-bit source (excluding mtp.*)."""
    out: List[str] = []
    for k in sorted(src.wm):
        if k.startswith("mtp.") or not k.endswith(".weight"):
            continue
        sh = _src_shape(src, k)
        if qh.classify_tensor(k, sh) != "trunk_2d":
            continue
        if layers is not None:
            li = qh._layer_idx_of(k)
            if li is None or li not in layers:
                continue
        out.append(k[: -len(".weight")])
    return out


def pack_scope_targets(
    pack_dir: Path,
    scopes: Sequence[str],
    src: Optional[st.Source] = None,
    require_mscales: bool = False,
) -> Tuple[Dict[str, str], Dict[str, Any], Dict[str, List[Tuple[str, str]]]]:
    """Discover per-shard `(base_name, kind)` targets (`kind` in `{'experts', 'trunk'}`) in a pack.

    For `experts`: routed expert banks (`st.donor_bases`, excluding `mtp.*`).
    For `trunk`: 2D quantized linears (`b.weight` + `b.scales`, excluding `mtp.*`, and requiring `b.mscales` when
    `require_mscales=True` e.g. during expand). Targets are always taken from the pack itself (never silently filtered
    by `src`).
    """
    _ = src
    wm = json.loads((pack_dir / "model.safetensors.index.json").read_text())["weight_map"]
    cfg = json.loads((pack_dir / "config.json").read_text())
    shards = sorted(set(wm.values()))
    by_shard: Dict[str, List[Tuple[str, str]]] = {s: [] for s in shards}

    want_experts = "experts" in scopes
    want_trunk = "trunk" in scopes

    expert_set = set(st.donor_bases(wm, set(range(1000)))) if want_experts else set()
    if want_experts:
        for b in sorted(expert_set):
            by_shard[wm[f"{b}.weight"]].append((b, "experts"))

    if want_trunk:
        for s in shards:
            hdr, _ = qh.read_safetensors_header(pack_dir / s)
            for k in sorted(hdr):
                if k == "__metadata__" or not k.endswith(".weight"):
                    continue
                b = k[: -len(".weight")]
                if b.startswith("mtp.") or b in expert_set:
                    continue
                if f"{b}.scales" not in hdr:
                    continue
                if require_mscales and f"{b}.mscales" not in hdr:
                    continue
                meta = hdr[k]
                if len(meta["shape"]) != 2 or meta["dtype"] not in ("I8", "U8"):
                    continue
                by_shard[s].append((b, "trunk"))

    return wm, cfg, by_shard


def _is_finite_raw(dt: str, raw: bytes) -> bool:
    """Fast raw-buffer finiteness check (rejects NaN and +/-Inf) without float64 expansion."""
    if dt == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2")
        return bool(np.all((u16 & np.uint16(0x7F80)) != np.uint16(0x7F80)))
    if dt == "F16":
        u16 = np.frombuffer(raw, dtype="<u2")
        return bool(np.all((u16 & np.uint16(0x7C00)) != np.uint16(0x7C00)))
    if dt == "F32":
        return bool(np.all(np.isfinite(np.frombuffer(raw, dtype="<f4"))))
    if dt == "F64":
        return bool(np.all(np.isfinite(np.frombuffer(raw, dtype="<f8"))))
    raise SystemExit(f"unsupported source tensor dtype {dt!r}")


_FMT_MIX_RE = re.compile(r"^hint([2-6])\+down([2-6])v2-")
_FMT_UNI_RE = re.compile(r"^hint([2-6])v2-")


def _base_target_bits(base_cfg: Dict[str, Any], b: str, kind: str) -> Optional[int]:
    """Decode packed bit-width for a U8 target in a base pack from its config.json."""
    v2_all = base_cfg.get("hint_v2")
    if isinstance(v2_all, dict) and isinstance(v2_all.get(kind), dict):
        rec = v2_all[kind]
        if kind == "experts" and isinstance(rec.get("down_proj"), dict):
            d_rec = rec["down_proj"]
            d_tens = d_rec.get("tensors")
            if (isinstance(d_tens, list) and b in d_tens) or is_down_expert_bank(b):
                if isinstance(d_rec.get("bits"), int) and d_rec["bits"] in VALID_BITS:
                    return int(d_rec["bits"])
        if isinstance(rec.get("bits"), int) and rec["bits"] in VALID_BITS:
            return int(rec["bits"])
    h4q = base_cfg.get("hint4l_quant") if isinstance(base_cfg.get("hint4l_quant"), dict) else {}
    fmt = h4q.get("expert_format" if kind == "experts" else "trunk_format")
    if fmt == "hint4l-g16":
        return 4
    if isinstance(fmt, str):
        m = _FMT_MIX_RE.match(fmt)
        if m:
            return int(m.group(2) if is_down_expert_bank(b) else m.group(1))
        m = _FMT_UNI_RE.match(fmt)
        if m:
            return int(m.group(1))
    if kind == "experts" and "hint4_v2" in base_cfg:
        return 4
    return None


def _base_logical_shape(
    hdr: Dict[str, Any], b: str, kind: str, base_cfg: Dict[str, Any]
) -> Tuple[Optional[List[int]], Optional[str]]:
    """Decode the logical weight shape (`[E, N, K]` or `[N, K]`) of a base pack target."""
    w_key, s_key = f"{b}.weight", f"{b}.scales"
    if w_key not in hdr or s_key not in hdr:
        return None, f"{b}: missing {w_key} or {s_key} in base pack header"
    w_dt = hdr[w_key]["dtype"]
    w_sh = list(hdr[w_key]["shape"])
    s_sh = list(hdr[s_key]["shape"])
    stacked = kind == "experts"
    want_rank = 3 if stacked else 2
    if len(w_sh) != want_rank:
        return None, f"{b}: base weight rank {len(w_sh)} != {want_rank} ({w_sh})"
    if w_dt == "I8":
        K = w_sh[-1]
        if K <= 0 or K % 256 != 0:
            return None, f"{b}: base I8 K={K} not a positive multiple of 256"
        want_s = [w_sh[0], w_sh[1], K // 256] if stacked else ([w_sh[0]] if K == 256 else [K // 256, w_sh[0]])
        if s_sh != want_s:
            return None, f"{b}: base scales shape {s_sh} != expected {want_s} for I8 {w_sh}"
        return w_sh, None
    if w_dt == "U8":
        b_bits = _base_target_bits(base_cfg, b, kind)
        if b_bits is None:
            return None, f"{b}: cannot determine packed bit-width for U8 base tensor from base config.json"
        if (w_sh[-1] * 8) % b_bits != 0:
            return None, f"{b}: base packed U8 width {w_sh[-1]} not divisible by {b_bits}/8"
        K = (w_sh[-1] * 8) // b_bits
        if K <= 0 or K % 256 != 0:
            return None, f"{b}: decoded base K={K} not a positive multiple of 256"
        want_s = [w_sh[0], w_sh[1], K // 256] if stacked else [K // 256, w_sh[0]]
        if s_sh != want_s:
            return None, f"{b}: base scales shape {s_sh} != expected {want_s} for {b_bits}-bit packed {w_sh}"
        return w_sh[:-1] + [K], None
    return None, f"{b}: unsupported base weight dtype {w_dt!r}"


def _validate_build_targets(
    base_dir: Path,
    base_cfg: Dict[str, Any],
    by_shard: Dict[str, List[Tuple[str, str]]],
    src: st.Source,
) -> None:
    """Fail-closed upfront check before begin(): every base target in scope exists in src, has the base's logical
    shape (with trunk_2d and K % 256 == 0), and has finite (no NaN/Inf) weights. Refuses naming every bad tensor."""
    problems: List[str] = []
    for shard, items in by_shard.items():
        if not items:
            continue
        base_hdr, _ = qh.read_safetensors_header(base_dir / shard)
        for b, kind in items:
            stacked = kind == "experts"
            base_sh, base_err = _base_logical_shape(base_hdr, b, kind, base_cfg)
            if base_err is not None:
                problems.append(base_err)
                continue
            src_key = (b if b in src.wm else f"{b}.weight") if stacked else f"{b}.weight"
            if src_key not in src.wm:
                problems.append(f"{b}: missing from 16-bit source (looked for {src_key})")
                continue
            src_sh = _src_shape(src, src_key)
            if not stacked and qh.classify_tensor(src_key, src_sh) != "trunk_2d":
                problems.append(f"{b}: source tensor {src_key} shape {src_sh} is not a K%256 trunk_2d linear")
                continue
            if src_sh[-1] % 256 != 0:
                problems.append(f"{b}: source tensor {src_key} K={src_sh[-1]} is not divisible by 256")
                continue
            if src_sh != base_sh:
                problems.append(f"{b}: source shape {src_sh} != base logical shape {base_sh}")
                continue
            dt, _, raw = src.read(src_key)
            if not _is_finite_raw(dt, raw):
                problems.append(f"{b}: non-finite (NaN/Inf) weight in source tensor {src_key}")
    if problems:
        summary = "\n  ".join(problems)
        raise SystemExit(f"build: refused before writing ({len(problems)} invalid target(s)):\n  {summary}")


def bank_input(src: st.Source, hess: Path, b: str):
    dt, sh, raw = src.read(b if b in src.wm else f"{b}.weight")
    h, rec = qh.tensor_hessian(
        hess, None, b, "expert_3d", list(sh),
        shared_bank_hessian=False, min_expert_tokens=None, expert_h_shrink=False,
    )
    if h is None or h.ndim != 4:
        raise SystemExit(f"{b}: want per-expert Hessian blocks, got {None if h is None else h.shape}")
    return qh.rotated_f32(raw, dt, sh), h, rec


def trunk_input(src: st.Source, hess: Path, b: str):
    name = f"{b}.weight"
    dt, sh, raw = src.read(name)
    if qh.classify_tensor(name, list(sh)) != "trunk_2d" or sh[-1] % 256 != 0:
        raise SystemExit(f"{name}: shape {sh} is not a valid K%256==0 H256 trunk_2d linear")
    h, rec = qh.tensor_hessian(
        hess, None, name, "trunk_2d", list(sh),
        shared_bank_hessian=False, min_expert_tokens=None, expert_h_shrink=False,
        rtn_without_hessian="mtp",
    )
    return qh.rotated_f32(raw, dt, sh), h, rec


def _h_error_2d(rot2d: np.ndarray, q2d: np.ndarray, sc_row: np.ndarray, h: Optional[np.ndarray]) -> Tuple[float, float]:
    """Return `(sum d^T H d, sum w^T H w)` for a 2D slice `[N, K]` with row-major scales `[N, K//256]`."""
    import mlx.core as mx

    N, K = rot2d.shape
    n_blk = K // 256
    chunk = max(1, min(N, 4096))
    num = den = 0.0
    if h is None:
        for r0 in range(0, N, chunk):
            r1 = min(N, r0 + chunk)
            w = mx.array(rot2d[r0:r1].astype(np.float32)).reshape(r1 - r0, n_blk, 256)
            d = w - mx.array(q2d[r0:r1].astype(np.float32)).reshape(r1 - r0, n_blk, 256) * mx.array(sc_row[r0:r1])[:, :, None]
            a, z = mx.sum(d * d), mx.sum(w * w)
            mx.eval(a, z)
            num += float(a.item())
            den += float(z.item())
        return num, den
    if h.ndim == 3:
        H = mx.array(np.asarray(h, dtype=np.float32))  # [n_blk, 256, 256]
        for r0 in range(0, N, chunk):
            r1 = min(N, r0 + chunk)
            w = mx.array(rot2d[r0:r1].astype(np.float32)).reshape(r1 - r0, n_blk, 256).transpose(1, 0, 2)
            d = w - (
                mx.array(q2d[r0:r1].astype(np.float32)).reshape(r1 - r0, n_blk, 256)
                * mx.array(sc_row[r0:r1])[:, :, None]
            ).transpose(1, 0, 2)
            a, z = mx.sum((d @ H) * d), mx.sum((w @ H) * w)
            mx.eval(a, z)
            num += float(a.item())
            den += float(z.item())
        return num, den
    if h.ndim == 2:
        H = mx.array(np.asarray(h, dtype=np.float32))  # [K, K]
        for r0 in range(0, N, chunk):
            r1 = min(N, r0 + chunk)
            w = mx.array(rot2d[r0:r1].astype(np.float32))
            q_deq = (
                mx.array(q2d[r0:r1].astype(np.float32)).reshape(r1 - r0, n_blk, 256)
                * mx.array(sc_row[r0:r1])[:, :, None]
            ).reshape(r1 - r0, K)
            d = w - q_deq
            a, z = mx.sum((d @ H) * d), mx.sum((w @ H) * w)
            mx.eval(a, z)
            num += float(a.item())
            den += float(z.item())
        return num, den
    raise ValueError(f"unsupported Hessian shape {list(h.shape)} for 2D tensor {[N, K]}")


def h_error(rot: np.ndarray, q: np.ndarray, sc: np.ndarray, h: Optional[np.ndarray]) -> float:
    """sum d^T H d / sum w^T H w over a 3D bank or 2D linear (supports 256-block and full K x K Hessians)."""
    num = den = 0.0
    if rot.ndim == 3:
        E, N, K = rot.shape
        per_e = h is not None and (h.ndim == 4 or (h.ndim == 3 and h.shape == (E, K, K)))
        for e in range(E):
            he = h[e] if per_e else h
            a, z = _h_error_2d(rot[e], q[e], sc[e], he)
            num += a
            den += z
    elif rot.ndim == 2:
        sc_row = sc[:, None] if sc.ndim == 1 else np.ascontiguousarray(sc.T)
        num, den = _h_error_2d(rot, q, sc_row, h)
    else:
        raise ValueError(f"h_error: expected 2D or 3D rot, got shape {list(rot.shape)}")
    after_tensor()
    return num / max(den, 1e-30)


def decode_packed(
    codes: np.ndarray,
    ms: np.ndarray,
    lut: np.ndarray,
    bits: int,
    stacked: bool,
) -> np.ndarray:
    """Bit-exact decode of packed HINT2–HINT6 v2 (or legacy 16-row HINT4L) weights to `int8`.

    - `stacked=True`: `codes [E, N, (K*bits)//8]`, `ms [E, N, (K//256)*M_B]` (u8) or `[E, N, K//256]` (u64) -> `int8 [E, N, K]`
    - `stacked=False`: `codes [N, (K*bits)//8]`, `ms [N, (K//256)*M_B]` (u8, row-major) or `[K//256, N]` (u64) -> `int8 [N, K]`
    """
    if bits not in VALID_BITS:
        raise ValueError(f"decode_packed: unsupported bits={bits}")
    if lut.ndim != 2 or int(lut.shape[1]) != (1 << bits):
        raise ValueError(f"decode_packed: bits={bits} requires lut width {1 << bits}, got {list(lut.shape)}")
    blk_bytes = b256_plane_block_bytes(bits)
    if codes.shape[-1] % blk_bytes != 0:
        raise ValueError(f"decode_packed(bits={bits}): codes shape {list(codes.shape)} last axis not divisible by {blk_bytes}")
    idx = unpack_codes_b256_plane(codes, bits)  # [..., K] u8
    K = idx.shape[-1]
    gs = group_size_for_bits(bits)
    n_grp = K // gs
    n_blk = K // 256

    if stacked:
        E, N, _ = codes.shape
        if bits == 2 and lut.shape[0] == 32:
            if ms.shape != (E, N, n_blk * 20) or ms.dtype != np.uint8:
                raise ValueError(f"decode_packed(stacked=True, HINT2 g8-m5): bad mscales {ms.dtype} {list(ms.shape)}")
            sel = unpack_mscales_g8_m5(ms).astype(np.intp)
        elif lut.shape[0] > 16:
            if ms.shape != (E, N, n_grp) or ms.dtype != np.uint8:
                raise ValueError(f"decode_packed(stacked=True, 256-row): bad mscales {ms.dtype} {list(ms.shape)}")
            sel = ms.astype(np.intp)
        else:
            sel = (
                (ms[..., None] >> (np.arange(16, dtype=np.uint64) * np.uint64(4))) & np.uint64(15)
            ).astype(np.intp).reshape(E, N, n_grp)
        return np.ascontiguousarray(lut[sel[:, :, :, None], idx.reshape(E, N, n_grp, gs)].reshape(E, N, K), dtype=np.int8)

    N, _ = codes.shape
    if bits == 2 and lut.shape[0] == 32:
        if ms.shape != (N, n_blk * 20) or ms.dtype != np.uint8:
            raise ValueError(f"decode_packed(stacked=False, HINT2 g8-m5): expected row-major mscales u8 [{N}, {n_blk * 20}], got {ms.dtype} {list(ms.shape)}")
        sel = unpack_mscales_g8_m5(ms).astype(np.intp)
    elif lut.shape[0] > 16:
        if ms.shape != (N, n_grp) or ms.dtype != np.uint8:
            raise ValueError(f"decode_packed(stacked=False, 256-row): expected row-major mscales u8 [{N}, {n_grp}], got {ms.dtype} {list(ms.shape)}")
        sel = ms.astype(np.intp)
    else:
        sel = (
            (ms.T.astype(np.uint64)[..., None] >> (np.arange(16, dtype=np.uint64) * np.uint64(4))) & np.uint64(15)
        ).astype(np.intp).reshape(N, n_grp)
    return np.ascontiguousarray(lut[sel[:, :, None], idx.reshape(N, n_grp, gs)].reshape(N, K), dtype=np.int8)


def _table_record_validate(
    rec: Dict[str, Any],
    expect_bits: Optional[int] = None,
    strict_v2: bool = False,
    scope: str = "experts",
) -> Tuple[int, HalfBitsShiftLut, np.ndarray]:
    """Fail-closed validation of a `config.json` v2 scope record."""
    name = rec.get("table")
    if not isinstance(name, str):
        raise SystemExit(f"config.json: missing canonical table name in {rec!r}")
    try:
        f = parse(name)
    except ValueError as exc:
        raise SystemExit(f"config.json: invalid table name {name!r}: {exc}") from exc
    if f != HINT_V2_TABLES.get(f.bits):
        raise SystemExit(f"config.json: table {name!r} is not the registered HINT{f.bits} v2 table {HINT_V2_TABLES[f.bits].name!r}")
    if "bits" in rec and int(rec["bits"]) != f.bits:
        raise SystemExit(f"config.json: recorded bits={rec['bits']} disagrees with table {name!r} (bits={f.bits})")
    if expect_bits is not None and f.bits != expect_bits:
        raise SystemExit(f"config.json: pack scope is {f.bits}-bit ({name}), requested --bits {expect_bits}")
    want_fmt = format_id(f.bits)
    want_lay = trunk_layout_id(f.bits) if scope == "trunk" else layout_id(f.bits)
    if strict_v2 or "format" in rec:
        if rec.get("format") != want_fmt:
            raise SystemExit(f"config.json: format is {rec.get('format')!r}, want {want_fmt!r}")
    if strict_v2 or "layout" in rec:
        if rec.get("layout") != want_lay:
            raise SystemExit(f"config.json: {scope} layout is {rec.get('layout')!r}, want {want_lay!r}")
    if strict_v2 or "packing" in rec:
        if rec.get("packing") != "b256-plane":
            raise SystemExit(f"config.json: packing is {rec.get('packing')!r}, want 'b256-plane'")
    if strict_v2:
        tensors = rec.get("tensors")
        if not isinstance(tensors, list) or not tensors or not all(isinstance(x, str) and x for x in tensors):
            raise SystemExit(f"config.json: hint_v2 scope record missing non-empty 'tensors' list")
    t = f.table()
    if "levels" not in rec or t.tolist() != rec["levels"]:
        raise SystemExit(f"config.json: recorded levels do not match canonical table {name!r}")
    return f.bits, f, t


def resolve_pack_specs(
    cfg: Dict[str, Any],
    req_scopes: Sequence[str],
    expect_bits: Optional[int] = None,
    expect_trunk_bits: Optional[int] = None,
    expect_down_bits: Optional[int] = None,
) -> Dict[str, Tuple[int, np.ndarray, Optional[HalfBitsShiftLut]]]:
    """Resolve `{scope: (bits, lut, formula_or_None)}` from `config.json`, failing closed on mismatches."""
    out: Dict[str, Tuple[int, np.ndarray, Optional[HalfBitsShiftLut]]] = {}
    h4q = cfg.get("hint4l_quant")
    if not isinstance(h4q, dict):
        raise SystemExit("config.json: missing 'hint4l_quant' metadata object")
    v2_all = cfg.get("hint_v2")
    if isinstance(v2_all, dict):
        for sc in req_scopes:
            rec = v2_all.get(sc)
            if rec is None:
                continue
            if not isinstance(rec, dict):
                raise SystemExit(f"config.json: hint_v2.{sc} must be an object")
            want_sc_bits = expect_trunk_bits if (sc == "trunk" and expect_trunk_bits is not None) else expect_bits
            bits, f, t = _table_record_validate(rec, expect_bits=want_sc_bits, strict_v2=True, scope=sc)
            is_i8 = bool(rec.get("emit_as_hint8"))
            fmt_key = "expert_format" if sc == "experts" else "trunk_format"
            down_bits_val: Optional[int] = None
            if sc == "experts" and "down_proj" in rec:
                down_rec = rec["down_proj"]
                if not isinstance(down_rec, dict):
                    raise SystemExit("config.json: hint_v2.experts.down_proj must be an object")
                d_bits, _, _ = _table_record_validate(down_rec, expect_bits=expect_down_bits, strict_v2=True)
                if d_bits == bits:
                    raise SystemExit(f"config.json: hint_v2.experts.down_proj bits={d_bits} duplicates experts bits={bits}")
                if (bits == 2) != (d_bits == 2):
                    raise SystemExit("config.json: hint_v2.experts cannot mix 2-bit (G8M5) with 3..6-bit (G16M8) in down_proj")
                all_t = set(rec["tensors"])
                d_t = set(down_rec["tensors"])
                want_d = {x for x in all_t if is_down_expert_bank(x)}
                if not d_t or d_t != want_d or not (all_t - d_t):
                    raise SystemExit(
                        "config.json: hint_v2.experts.down_proj tensors must match all and only *.down_proj expert banks"
                    )
                down_bits_val = d_bits
            elif sc == "experts" and expect_down_bits is not None and expect_down_bits != bits:
                raise SystemExit(
                    f"config.json: hint_v2.experts is uniform {bits}-bit, requested --down-bits {expect_down_bits}"
                )
            elif sc != "experts" and "down_proj" in rec:
                raise SystemExit(f"config.json: unexpected down_proj record in hint_v2.{sc}")
            want_marker = "hint8" if is_i8 else (
                expert_format_id(bits, down_bits_val) if sc == "experts" else format_id(bits)
            )
            if h4q.get(fmt_key) != want_marker:
                raise SystemExit(
                    f"config.json: hint4l_quant.{fmt_key} is {h4q.get(fmt_key)!r}, want {want_marker!r} for scope={sc}"
                )
            if sc == "trunk":
                want_lay = "I8-H256-B256F" if is_i8 else trunk_layout_id(bits)
                if "trunk_layout" in h4q and h4q.get("trunk_layout") != want_lay:
                    raise SystemExit(
                        f"config.json: hint4l_quant.trunk_layout is {h4q.get('trunk_layout')!r}, want {want_lay!r}"
                    )
            out[sc] = (bits, t, f)

    # Fall through to legacy hint4_v2 or HINT4L experts when hint_v2 did not provide an experts record.
    if "experts" in req_scopes and "experts" not in out:
        if "hint4_v2" in cfg:
            bits, f, t = _table_record_validate(cfg["hint4_v2"], expect_bits=expect_bits, strict_v2=False)
            if expect_down_bits is not None and expect_down_bits != bits:
                raise SystemExit(f"config.json: hint4_v2 pack is uniform {bits}-bit, requested --down-bits {expect_down_bits}")
            want_ef = "hint8" if cfg["hint4_v2"].get("emit_as_hint8") or cfg["hint4_v2"].get("expanded_from") else format_id(bits)
            if h4q.get("expert_format") != want_ef:
                raise SystemExit(
                    f"config.json: hint4l_quant.expert_format is {h4q.get('expert_format')!r}, want {want_ef!r}"
                )
            out["experts"] = (bits, t, f)
        elif h4q.get("expert_format") == "hint4l-g16":
            if expect_bits is not None and expect_bits != 4:
                raise SystemExit(f"config.json: legacy hint4l-g16 pack is 4-bit, requested --bits {expect_bits}")
            if expect_down_bits is not None and expect_down_bits != 4:
                raise SystemExit(f"config.json: legacy hint4l-g16 pack is 4-bit, requested --down-bits {expect_down_bits}")
            out["experts"] = (4, HINT4_LUT_G16, None)
    if not out:
        raise SystemExit(f"config.json: no HINT v2 or HINT4L metadata found for scopes {list(req_scopes)}")
    return out


def resolve_expert_down_spec(
    cfg: Dict[str, Any],
) -> Optional[Tuple[int, np.ndarray, HalfBitsShiftLut, set[str]]]:
    """Return `(down_bits, down_lut, down_formula, down_tensors)` if `hint_v2.experts.down_proj` is present."""
    v2_all = cfg.get("hint_v2")
    if not isinstance(v2_all, dict):
        return None
    exp = v2_all.get("experts")
    if not isinstance(exp, dict) or "down_proj" not in exp:
        return None
    down_rec = exp["down_proj"]
    if not isinstance(down_rec, dict):
        raise SystemExit("config.json: hint_v2.experts.down_proj must be an object")
    d_bits, d_f, d_t = _table_record_validate(down_rec, strict_v2=True)
    return d_bits, d_t, d_f, set(down_rec["tensors"])


def _spec_for_target(
    specs: Dict[str, Tuple[int, np.ndarray, Optional[HalfBitsShiftLut]]],
    down_spec: Optional[Tuple[int, np.ndarray, HalfBitsShiftLut, set[str]]],
    kind: str,
    base: str,
) -> Tuple[int, np.ndarray, Optional[HalfBitsShiftLut]]:
    if kind == "experts" and down_spec is not None and base in down_spec[3]:
        return down_spec[0], down_spec[1], down_spec[2]
    return specs[kind]


def new_shard(base: Path, name: str, part: Path, repl: Dict[str, List[Any]]) -> None:
    """The base's shard with the targets in repl (base_name -> tensor entries) replaced; hard link when empty."""
    hdr, off = qh.read_safetensors_header(base / name)
    meta = hdr.pop("__metadata__", None)
    if not repl:
        os.link(base / name, part / name)
        return
    drop = {k for b in repl for k in st.bank_names(hdr, b)}
    keep = sorted((k for k in hdr if k not in drop), key=lambda k: hdr[k]["data_offsets"][0])
    ent = [
        (
            k,
            hdr[k]["dtype"],
            hdr[k]["shape"],
            read_range(base / name, off + hdr[k]["data_offsets"][0], hdr[k]["data_offsets"][1] - hdr[k]["data_offsets"][0]),
        )
        for k in keep
    ]
    st.write_shard(part / name, meta, ent + [e for b in sorted(repl) for e in repl[b]])


def begin(dst: Path) -> Path:
    part = dst.with_name(dst.name + ".partial")
    if dst.exists() or part.exists():
        raise SystemExit(f"{dst} or its .partial exists: never overwritten")
    part.mkdir(parents=True)
    return part


def finish(
    base: Path,
    part: Path,
    dst: Path,
    marker: Dict[str, Any],
    hint_v2_update: Optional[Dict[str, Any]],
    wm: Dict[str, str],
    mirror_hint4_v2: Optional[Dict[str, Any]] = None,
    drop_hint4_v2: bool = False,
) -> None:
    idx = json.loads((base / "model.safetensors.index.json").read_text())
    idx["weight_map"] = dict(sorted(wm.items()))
    (part / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2) + "\n")
    cfg = json.loads((base / "config.json").read_text())
    if not isinstance(cfg.get("hint4l_quant"), dict):
        raise SystemExit(f"{base}/config.json: missing 'hint4l_quant' metadata object")
    cfg["hint4l_quant"].update(marker)
    if hint_v2_update:
        cur_v2 = dict(cfg.get("hint_v2") or {})
        cur_v2.update(hint_v2_update)
        cfg["hint_v2"] = cur_v2
    if drop_hint4_v2:
        cfg.pop("hint4_v2", None)
    elif mirror_hint4_v2 is not None:
        cfg["hint4_v2"] = mirror_hint4_v2
    (part / "config.json").write_text(json.dumps(cfg, indent=2, allow_nan=False) + "\n")
    for p in sorted(base.iterdir()):
        if p.name in ("config.json", "model.safetensors.index.json") or p.suffix == ".safetensors":
            continue
        if p.is_symlink():
            os.symlink(os.readlink(p), part / p.name)
        elif p.is_dir():
            shutil.copytree(p, part / p.name)
        elif p.is_file():
            (part / p.name).write_bytes(p.read_bytes())
    part.rename(dst)
    print(f"wrote {dst}", flush=True)


def probe(a: argparse.Namespace) -> int:
    src = st.Source(a.src)
    scopes = scope_parts(a.scope)
    tables: Dict[str, Tuple[int, np.ndarray]] = {"hint4l": (4, HINT4_LUT_G16)}
    if a.tables:
        names = [x.strip() for x in a.tables.split(",") if x.strip()]
    else:
        names = [HINT_V2_TABLES[a.bits].name]
        if a.bits == 4:
            names.append("hint4xl")
    for name in names:
        if name == "hint4l":
            continue
        elif name == "hint4xl":
            tables["hint4xl"] = (4, qn.load_hint4xl_lut())
        else:
            f = parse(name)
            tables[name] = (f.bits, f.table())

    layers = {int(x) for x in a.layers.split(",") if x.strip()}
    targets: List[Tuple[str, str]] = []
    if "experts" in scopes:
        targets.extend((b, "experts") for b in st.donor_bases(src.wm, layers))
    if "trunk" in scopes:
        targets.extend((b, "trunk") for b in src_trunk_bases(src, layers))
    if not targets:
        raise SystemExit(f"probe: no targets found for scope={a.scope!r} layers={a.layers!r}")

    rel: Dict[str, List[float]] = {k: [] for k in tables}
    names_done: List[str] = []
    for b, kind in targets:
        stacked = kind == "experts"
        if stacked:
            rot, h, _ = bank_input(src, a.hessians, b)
            rot, h = rot[: a.experts], h[: a.experts]
        else:
            rot, h, _ = trunk_input(src, a.hessians, b)
        names_done.append(b)
        for k, (tb, lut) in tables.items():
            _c, _m, sc, q = round_tensor(rot, h, recipe_form(lut, bits=tb, stacked=stacked))
            rel[k].append(h_error(rot, q, sc, h))
        print(b, " ".join(f"{k}={v[-1] / rel['hint4l'][-1]:.4f}" for k, v in rel.items()), flush=True)

    ratio = {k: float(np.exp(np.mean(np.log(np.array(v) / np.array(rel["hint4l"]))))) for k, v in rel.items()}
    a.out.write_text(json.dumps({
        "bits": a.bits,
        "scope": a.scope,
        "targets": names_done,
        "experts": a.experts,
        "relative_error": rel,
        "geomean_vs_hint4l": ratio,
    }, indent=1, allow_nan=False) + "\n")
    for k in sorted(ratio, key=ratio.get):
        print(f"PROBE {k:46s} {ratio[k]:.4f}")
    return 0


def build(a: argparse.Namespace) -> int:
    bits = int(a.bits)
    scopes = scope_parts(a.scope)
    trunk_bits_arg = getattr(a, "trunk_bits", None)
    down_bits_arg = getattr(a, "down_bits", None)
    if trunk_bits_arg is not None and "trunk" not in scopes:
        raise SystemExit("build: --trunk-bits requires --scope trunk or --scope all")
    if down_bits_arg is not None and "experts" not in scopes:
        raise SystemExit("build: --down-bits requires --scope experts or --scope all")

    expert_bits = bits
    down_bits = int(down_bits_arg) if down_bits_arg is not None else expert_bits
    trunk_bits = int(trunk_bits_arg) if trunk_bits_arg is not None else bits
    split_experts = ("experts" in scopes) and (down_bits != expert_bits)
    if split_experts and ((expert_bits == 2) != (down_bits == 2)):
        raise SystemExit("build: cannot mix 2-bit (G8M5) with 3..6-bit (G16M8) in --down-bits")

    tables_by_bits = {
        b: (HINT_V2_TABLES[b], HINT_V2_TABLES[b].table(), HINT_V2_CONSTANTS_HEX[b])
        for b in {expert_bits, down_bits, trunk_bits}
    }
    src = st.Source(a.src)
    wm, base_cfg, by_shard = pack_scope_targets(a.base, scopes, src=src, require_mscales=False)
    h4q_base = base_cfg.get("hint4l_quant")
    if not isinstance(h4q_base, dict):
        raise SystemExit(f"{a.base}/config.json: missing 'hint4l_quant' metadata object")
    valid_base_fmts = {
        "hint4l-g16",
        "hint8",
        *(format_id(b) for b in VALID_BITS),
        *(
            expert_format_id(b1, b2)
            for b1 in VALID_BITS
            for b2 in VALID_BITS
            if b1 != b2 and (b1 == 2) == (b2 == 2)
        ),
    }
    if "experts" in scopes and h4q_base.get("expert_format") not in valid_base_fmts:
        raise SystemExit(f"{a.base}/config.json: unsupported base expert_format {h4q_base.get('expert_format')!r}")
    if "trunk" in scopes and "trunk_format" in h4q_base and h4q_base.get("trunk_format") not in valid_base_fmts:
        raise SystemExit(f"{a.base}/config.json: unsupported base trunk_format {h4q_base.get('trunk_format')!r}")
    total_targets = sum(len(v) for v in by_shard.values())
    if total_targets == 0:
        raise SystemExit(f"build: no targets found in {a.base} for scope={a.scope!r}")
    if split_experts:
        exp_targets = [b for items in by_shard.values() for b, kind in items if kind == "experts"]
        has_down = any(is_down_expert_bank(b) for b in exp_targets)
        has_other = any(not is_down_expert_bank(b) for b in exp_targets)
        if not (has_down and has_other):
            raise SystemExit("build: --down-bits requires both *.down_proj and non-down_proj routed expert banks")
    hess_src = qh.hessian_source(a.hessians)
    _validate_build_targets(a.base, base_cfg, by_shard, src)

    emit_i8 = bool(getattr(a, "emit_as_hint8", False))
    part = begin(a.dst)
    errs: Dict[str, Dict[str, float]] = {sc: {} for sc in scopes}
    built_tensors: Dict[str, List[str]] = {sc: [] for sc in scopes}
    for shard, items in by_shard.items():
        t0 = time.time()
        repl: Dict[str, List[Any]] = {}
        for b, kind in items:
            stacked = kind == "experts"
            t_bits = (down_bits if is_down_expert_bank(b) else expert_bits) if stacked else trunk_bits
            _, t_lut, _ = tables_by_bits[t_bits]
            rot, h, _ = bank_input(src, a.hessians, b) if stacked else trunk_input(src, a.hessians, b)
            codes, ms, sc, q = round_tensor(rot, h, recipe_form(t_lut, bits=t_bits, stacked=stacked))
            if ms.dtype != np.uint8:
                raise SystemExit(f"{b}: expected mscales dtype uint8, got {ms.dtype}")
            if not np.all(np.isfinite(sc)):
                raise SystemExit(f"{b}: non-finite scale produced")
            # 2-D trunk mscales are stored row-major [N, (K/256)*M_B] (matching 3-D experts' [E, N, ...]).
            ms_store = np.ascontiguousarray(ms.T) if not stacked else ms
            if not np.array_equal(decode_packed(codes, ms_store, t_lut, t_bits, stacked=stacked), q):
                raise SystemExit(f"{b}: the packed codes do not decode to the rounder's int8 values")
            err_val = h_error(rot, q, sc, h)
            if not math.isfinite(err_val):
                raise SystemExit(f"{b}: non-finite relative_h_error ({err_val})")
            errs[kind][b] = err_val
            built_tensors[kind].append(b)
            if emit_i8:
                sc_out = sc
                if not stacked:
                    n_rows, k_dim = q.shape
                    sc_out = np.ascontiguousarray(
                        sc.reshape(n_rows) if k_dim == 256 else sc.reshape(k_dim // 256, n_rows),
                        dtype=np.float32,
                    )
                entries = [
                    (f"{b}.weight", "I8", list(q.shape), q.tobytes()),
                    (f"{b}.scales", "F32", list(sc_out.shape), sc_out.tobytes()),
                ]
                wm.pop(f"{b}.mscales", None)
            else:
                entries = [
                    (f"{b}.weight", "U8", list(codes.shape), codes.tobytes()),
                    (f"{b}.mscales", "U8", list(ms_store.shape), ms_store.tobytes()),
                    (f"{b}.scales", "F32", list(sc.shape), sc.tobytes()),
                ]
            repl[b] = entries
            for k_ent, _, _, _ in entries:
                wm[k_ent] = shard
        new_shard(a.base, shard, part, repl)
        print(f"{shard}: {len(items)} targets, {time.time() - t0:.1f} s", flush=True)

    marker: Dict[str, Any] = {"emit_as_hint8": True} if emit_i8 else {}
    if "experts" in scopes:
        marker["expert_format"] = "hint8" if emit_i8 else expert_format_id(expert_bits, down_bits)
        marker["expert_layout"] = "I8-H256-B256F" if emit_i8 else expert_layout_id(expert_bits, down_bits)
    if "trunk" in scopes:
        marker["trunk_format"] = "hint8" if emit_i8 else format_id(trunk_bits)
        marker["trunk_layout"] = "I8-H256-B256F" if emit_i8 else trunk_layout_id(trunk_bits)

    tool_commit = qh._tool_commit()
    hint_v2_update: Dict[str, Any] = {}
    for sc in scopes:
        sc_bits = expert_bits if sc == "experts" else trunk_bits
        sc_f, sc_lut, (ks_hex, kd_hex) = tables_by_bits[sc_bits]
        rec: Dict[str, Any] = {
            "bits": sc_bits,
            "format": format_id(sc_bits),
            "layout": trunk_layout_id(sc_bits) if sc == "trunk" else layout_id(sc_bits),
            "packing": "b256-plane",
            "emit_as_hint8": emit_i8,
            "table": sc_f.name,
            "k_scale_hex": ks_hex,
            "k_shift_hex": kd_hex,
            "levels": sc_lut.tolist(),
            "tensors": sorted(built_tensors[sc]),
            "tool_commit": tool_commit,
            "rounding": "gptq, the standard recipe's settings",
            "hessians": hess_src,
            "relative_h_error": errs[sc],
            "kept": f"every tensor outside scope={a.scope} is the base's bytes",
        }
        if sc == "experts" and split_experts:
            d_f, d_lut, (d_ks_hex, d_kd_hex) = tables_by_bits[down_bits]
            rec["down_proj"] = {
                "bits": down_bits,
                "format": format_id(down_bits),
                "layout": layout_id(down_bits),
                "packing": "b256-plane",
                "table": d_f.name,
                "k_scale_hex": d_ks_hex,
                "k_shift_hex": d_kd_hex,
                "levels": d_lut.tolist(),
                "tensors": sorted(b for b in built_tensors["experts"] if is_down_expert_bank(b)),
            }
        hint_v2_update[sc] = rec

    mirror_hint4_v2 = None
    drop_hint4_v2 = "experts" in scopes and (expert_bits != 4 or down_bits != 4)
    if expert_bits == 4 and down_bits == 4 and "experts" in scopes:
        f4, lut4, _ = tables_by_bits[4]
        mirror_hint4_v2 = {
            "table": f4.name,
            "levels": lut4.tolist(),
            "tool_commit": tool_commit,
            "rounding": "gptq, the standard recipe's settings",
            "hessians": hess_src,
            "relative_h_error": errs["experts"],
            "kept": "every tensor outside the routed expert banks is the base's bytes",
        }
        if emit_i8:
            mirror_hint4_v2["emit_as_hint8"] = True

    finish(a.base, part, a.dst, marker, hint_v2_update, wm, mirror_hint4_v2=mirror_hint4_v2, drop_hint4_v2=drop_hint4_v2)
    return 0


def expand(a: argparse.Namespace) -> int:
    req_scopes = scope_parts(a.scope)
    trunk_bits_arg = getattr(a, "trunk_bits", None)
    down_bits_arg = getattr(a, "down_bits", None)
    if trunk_bits_arg is not None and "trunk" not in req_scopes:
        raise SystemExit("expand: --trunk-bits requires --scope trunk or --scope all")
    if down_bits_arg is not None and "experts" not in req_scopes:
        raise SystemExit("expand: --down-bits requires --scope experts or --scope all")
    wm = json.loads((a.pack / "model.safetensors.index.json").read_text())["weight_map"]
    cfg = json.loads((a.pack / "config.json").read_text())
    specs = resolve_pack_specs(
        cfg,
        req_scopes,
        expect_bits=a.bits,
        expect_trunk_bits=trunk_bits_arg,
        expect_down_bits=down_bits_arg,
    )
    active_scopes = tuple(sc for sc in req_scopes if sc in specs)
    down_spec = resolve_expert_down_spec(cfg) if "experts" in active_scopes else None
    wm, cfg, by_shard = pack_scope_targets(a.pack, active_scopes, src=None, require_mscales=True)

    # If config explicitly recorded tensor lists for a scope, verify no tensor is silently missing,
    # and refuse expanding any scope already marked emit_as_hint8 BEFORE creating .partial.
    v2_cfg = cfg.get("hint_v2") if isinstance(cfg.get("hint_v2"), dict) else {}
    for sc in active_scopes:
        rec = v2_cfg.get(sc) if isinstance(v2_cfg.get(sc), dict) else None
        if rec and rec.get("emit_as_hint8"):
            raise SystemExit(f"expand: scope={sc} is already expanded / emit_as_hint8")
    found_by_scope: Dict[str, set[str]] = {sc: set() for sc in active_scopes}
    for items in by_shard.values():
        for b, kind in items:
            found_by_scope[kind].add(b)
    for sc in active_scopes:
        rec = v2_cfg.get(sc) if isinstance(v2_cfg.get(sc), dict) else None
        if rec is not None:
            want = set(rec["tensors"])
            if found_by_scope[sc] != want:
                raise SystemExit(
                    f"expand: scope={sc} tensors mismatch: pack has {sorted(found_by_scope[sc])}, "
                    f"config.json records {sorted(want)}"
                )
        elif not found_by_scope[sc]:
            raise SystemExit(f"expand: no packed targets found in {a.pack} for scope={sc}")

    # Fail-closed header validation of every target tensor BEFORE begin() so a refused pack leaves no .partial.
    for shard, items in by_shard.items():
        if not items:
            continue
        hdr, _ = qh.read_safetensors_header(a.pack / shard)
        for b, kind in items:
            stacked = kind == "experts"
            bits, lut, _ = _spec_for_target(specs, down_spec, kind, b)
            want_ms_str = "U8" if lut.shape[0] > 16 else "U64"
            for suf in ("weight", "mscales", "scales"):
                if f"{b}.{suf}" not in hdr:
                    raise SystemExit(f"expand: {b}.{suf} missing from shard {shard}")
            w_meta, m_meta, s_meta = hdr[f"{b}.weight"], hdr[f"{b}.mscales"], hdr[f"{b}.scales"]
            if w_meta["dtype"] != "U8":
                raise SystemExit(f"{b}.weight: expected U8, got {w_meta['dtype']}")
            if m_meta["dtype"] != want_ms_str:
                raise SystemExit(f"{b}.mscales: expected {want_ms_str}, got {m_meta['dtype']}")
            if s_meta["dtype"] != "F32":
                raise SystemExit(f"{b}.scales: expected F32, got {s_meta['dtype']}")
            w_sh, m_sh, s_sh = list(w_meta["shape"]), list(m_meta["shape"]), list(s_meta["shape"])
            blk_bytes = b256_plane_block_bytes(bits)
            if (stacked and len(w_sh) != 3) or (not stacked and len(w_sh) != 2) or w_sh[-1] % blk_bytes != 0:
                raise SystemExit(f"{b}.weight: invalid packed shape {w_sh} for bits={bits}")
            K = (w_sh[-1] // blk_bytes) * 256
            ms_blk = mscales_block_bytes(bits)
            if stacked:
                want_m = [w_sh[0], w_sh[1], (K // 256) * ms_blk] if lut.shape[0] > 16 else [w_sh[0], w_sh[1], K // 256]
                want_s = [w_sh[0], w_sh[1], K // 256]
            else:
                want_m = [w_sh[0], (K // 256) * ms_blk] if lut.shape[0] > 16 else [K // 256, w_sh[0]]
                want_s = [K // 256, w_sh[0]]
            if m_sh != want_m or s_sh != want_s:
                raise SystemExit(f"{b}: bad shapes mscales={m_sh} (want {want_m}), scales={s_sh} (want {want_s})")

    src = st.Source(a.pack)
    part = begin(a.dst)
    for shard, items in by_shard.items():
        repl: Dict[str, List[Any]] = {}
        for b, kind in items:
            stacked = kind == "experts"
            bits, lut, _ = _spec_for_target(specs, down_spec, kind, b)
            arr = {x: src.read(f"{b}.{x}") for x in ("weight", "mscales", "scales")}
            if arr["weight"][0] != "U8":
                raise SystemExit(f"{b}.weight: expected U8, got {arr['weight'][0]}")
            codes = np.frombuffer(arr["weight"][2], np.uint8).reshape(arr["weight"][1])
            ms_dt = np.uint8 if lut.shape[0] > 16 else np.uint64
            want_ms_str = "U8" if lut.shape[0] > 16 else "U64"
            if arr["mscales"][0] != want_ms_str:
                raise SystemExit(f"{b}.mscales: expected {want_ms_str}, got {arr['mscales'][0]}")
            ms = np.frombuffer(arr["mscales"][2], ms_dt).reshape(arr["mscales"][1])
            q = decode_packed(codes, ms, lut, bits, stacked=stacked)

            sc_shape = list(arr["scales"][1])
            sc_bytes = arr["scales"][2]
            if not stacked:
                # 2D HINT8 convention: [N] 1-D when K == 256, else [K // 256, N].
                n_rows, k_dim = q.shape
                sc_arr = np.frombuffer(sc_bytes, np.float32).reshape(sc_shape)
                if k_dim == 256:
                    sc_out = np.ascontiguousarray(sc_arr.reshape(n_rows), dtype=np.float32)
                else:
                    sc_out = np.ascontiguousarray(sc_arr.reshape(k_dim // 256, n_rows), dtype=np.float32)
                sc_shape = list(sc_out.shape)
                sc_bytes = sc_out.tobytes()

            repl[b] = [
                (f"{b}.weight", "I8", list(q.shape), q.tobytes()),
                (f"{b}.scales", "F32", sc_shape, sc_bytes),
            ]
            del wm[f"{b}.mscales"]
        new_shard(a.pack, shard, part, repl)

    marker: Dict[str, Any] = {"emit_as_hint8": True}
    if "experts" in active_scopes:
        marker["expert_format"] = "hint8"
        marker["expert_layout"] = "I8-H256-B256F"
    if "trunk" in active_scopes:
        marker["trunk_format"] = "hint8"
        marker["trunk_layout"] = "I8-H256-B256F"

    v2_update: Dict[str, Any] = {
        "expanded_from": a.pack.name,
        "expanded_scopes": list(active_scopes),
    }
    for sc in active_scopes:
        rec = v2_cfg.get(sc) if isinstance(v2_cfg.get(sc), dict) else None
        if rec is not None:
            v2_update[sc] = {**rec, "emit_as_hint8": True, "expanded_from": a.pack.name}
    mirror_h4 = None
    if "hint4_v2" in cfg and "experts" in active_scopes:
        mirror_h4 = {**cfg["hint4_v2"], "expanded_from": a.pack.name}

    finish(a.pack, part, a.dst, marker, v2_update, wm, mirror_hint4_v2=mirror_h4)
    return 0


def groups_off_table(q: np.ndarray, lut: np.ndarray, group_size: int = 16) -> int:
    """How many `group_size`-weight groups of int8 `q` hold a set of levels that no single row of `lut` has."""
    n_rows = int(lut.shape[0])
    n_words = (n_rows + 63) // 64
    rows = np.zeros((256, n_words), dtype=np.uint64)  # level (as u8) -> bitmask of rows that have it
    for r in range(n_rows):
        rows[lut[r].view(np.uint8), r // 64] |= np.uint64(1 << (r % 64))
    groups = q.view(np.uint8).reshape(-1, group_size)
    off = 0
    for i in range(0, len(groups), 1 << 18):
        g = groups[i : i + (1 << 18)]
        hit = rows[g[:, 0]].copy()
        for j in range(1, group_size):
            hit &= rows[g[:, j]]
        off += int(np.sum(~hit.any(axis=1)))
    return off


def check(a: argparse.Namespace) -> int:
    bad: List[str] = []
    req_scopes = scope_parts(a.scope)
    trunk_bits_arg = getattr(a, "trunk_bits", None)
    down_bits_arg = getattr(a, "down_bits", None)
    if trunk_bits_arg is not None and "trunk" not in req_scopes:
        raise SystemExit("check: --trunk-bits requires --scope trunk or --scope all")
    if down_bits_arg is not None and "experts" not in req_scopes:
        raise SystemExit("check: --down-bits requires --scope experts or --scope all")
    wb = json.loads((a.base / "model.safetensors.index.json").read_text())["weight_map"]
    wp = json.loads((a.pack / "model.safetensors.index.json").read_text())["weight_map"]

    def _reject_nonfinite_json(tok: str) -> Any:
        raise SystemExit(f"{a.pack}/config.json: non-strict JSON constant {tok!r}")

    cfg_p = json.loads((a.pack / "config.json").read_text(), parse_constant=_reject_nonfinite_json)
    specs = resolve_pack_specs(
        cfg_p,
        req_scopes,
        expect_bits=a.bits,
        expect_trunk_bits=trunk_bits_arg,
        expect_down_bits=down_bits_arg,
    )
    active_scopes = tuple(sc for sc in req_scopes if sc in specs)
    down_spec = resolve_expert_down_spec(cfg_p) if "experts" in active_scopes else None

    v2_cfg = cfg_p.get("hint_v2") if isinstance(cfg_p.get("hint_v2"), dict) else {}
    emit_i8_scopes = {
        sc for sc in active_scopes
        if isinstance(v2_cfg.get(sc), dict) and bool(v2_cfg[sc].get("emit_as_hint8"))
    }
    if emit_i8_scopes and len(emit_i8_scopes) != len(active_scopes):
        raise SystemExit(f"check: mixed emit_as_hint8 scopes {sorted(emit_i8_scopes)} vs {list(active_scopes)}")
    is_emitted_i8 = bool(emit_i8_scopes)
    if is_emitted_i8 and a.expanded:
        raise SystemExit("check: --expanded cannot be passed when --pack was built with --emit-as-hint8")

    _, cfg_b, by_b = pack_scope_targets(a.base, active_scopes, require_mscales=False)
    base_by_scope: Dict[str, set[str]] = {sc: set() for sc in active_scopes}
    for items in by_b.values():
        for b, kind in items:
            base_by_scope[kind].add(b)

    _, _, by_p = pack_scope_targets(a.pack, active_scopes, require_mscales=not is_emitted_i8)
    targets: Dict[str, str] = {b: kind for items in by_p.values() for b, kind in items}
    found_by_scope: Dict[str, set[str]] = {sc: set() for sc in active_scopes}
    for b, kind in targets.items():
        found_by_scope[kind].add(b)
    for sc in active_scopes:
        rec = v2_cfg.get(sc) if isinstance(v2_cfg.get(sc), dict) else None
        if rec and "tensors" in rec:
            want = set(rec["tensors"])
            skipped_from_base = sorted(base_by_scope[sc] - want)
            if skipped_from_base:
                bad.append(f"scope={sc}: base targets missing from recorded tensors: {skipped_from_base[:5]}")
            if is_emitted_i8:
                missing = sorted(want - found_by_scope[sc])
                if missing:
                    bad.append(f"scope={sc}: recorded tensors missing from pack: {missing[:5]}")
                # Restrict check to the recorded tensors for this scope.
                for b in list(targets):
                    if targets[b] == sc and b not in want:
                        del targets[b]
            elif found_by_scope[sc] != want:
                bad.append(
                    f"scope={sc}: pack tensors {sorted(found_by_scope[sc])[:5]} != recorded {sorted(want)[:5]}"
                )
        elif found_by_scope[sc] != base_by_scope[sc]:
            bad.append(
                f"scope={sc}: pack tensors {sorted(found_by_scope[sc])[:5]} != base targets {sorted(base_by_scope[sc])[:5]}"
            )
    if not targets:
        bad.append(f"no targets found in {a.pack} for scopes {list(active_scopes)}")

    # Verify weight_map only changed by expected target tensors (e.g., added/removed .mscales).
    mine_b = {k for b in targets for k in st.bank_names(wb, b)}
    mine_p = {k for b in targets for k in st.bank_names(wp, b)}
    outside_b = set(wb) - mine_b
    outside_p = set(wp) - mine_p
    if outside_b != outside_p:
        bad.append(f"non-target weight_map keys differ: -{sorted(outside_b - outside_p)[:5]} +{sorted(outside_p - outside_b)[:5]}")
    req_suffixes = ("weight", "scales") if is_emitted_i8 else ("weight", "mscales", "scales")
    for b in sorted(targets):
        for suffix in req_suffixes:
            if f"{b}.{suffix}" not in wp:
                bad.append(f"{b}.{suffix}: missing from pack")
        if is_emitted_i8 and f"{b}.mscales" in wp:
            bad.append(f"{b}.mscales: unexpected in emit-as-hint8 pack")

    B, P = st.Source(a.base), st.Source(a.pack)
    n_cmp = 0
    for k in sorted(outside_b & outside_p):
        if wb[k] != wp[k] or not os.path.samefile(a.base / wb[k], a.pack / wp[k]):
            n_cmp += 1
            if B.read(k) != P.read(k):
                bad.append(f"{k}: differs from the base")

    # Verify target dtypes & shapes in pack (and in emit-as-hint8 mode, verify listed targets were actually rewritten).
    base_hdrs: Dict[str, Dict[str, Any]] = {}
    for b, kind in sorted(targets.items()):
        stacked = kind == "experts"
        bits, lut, _ = _spec_for_target(specs, down_spec, kind, b)
        b_shard = wb.get(f"{b}.weight")
        base_logical: Optional[List[int]] = None
        if b_shard is not None:
            if b_shard not in base_hdrs:
                base_hdrs[b_shard] = qh.read_safetensors_header(a.base / b_shard)[0]
            base_logical, b_err = _base_logical_shape(base_hdrs[b_shard], b, kind, cfg_b)
            if b_err is not None:
                bad.append(b_err)
        w_dt, w_sh, w_raw = P.read(f"{b}.weight")
        s_dt, s_sh, _ = P.read(f"{b}.scales")
        if is_emitted_i8:
            if w_dt != "I8" or s_dt != "F32":
                bad.append(f"{b}: bad emit-as-hint8 dtypes weight={w_dt} scales={s_dt}")
                continue
            K = w_sh[-1]
            if K % 256 != 0:
                bad.append(f"{b}.weight: I8 width {K} not divisible by 256")
                continue
            if base_logical is not None and list(w_sh) != base_logical:
                bad.append(f"{b}.weight: shape {list(w_sh)} != base logical shape {base_logical}")
            if stacked:
                want_s = [w_sh[0], w_sh[1], K // 256]
            else:
                want_s = [w_sh[0]] if K == 256 else [K // 256, w_sh[0]]
            if s_sh != want_s:
                bad.append(f"{b}: bad emit-as-hint8 scales shape {s_sh} (want {want_s})")
            gs = group_size_for_bits(bits)
            off = groups_off_table(np.frombuffer(w_raw, np.int8), lut, group_size=gs)
            if off:
                bad.append(f"{b}.weight: {off} of {len(w_raw) // gs} groups are not levels of the {bits}-bit table")
            continue
        m_dt, m_sh, _ = P.read(f"{b}.mscales")
        want_m_dt = "U8" if lut.shape[0] > 16 else "U64"
        if w_dt != "U8" or m_dt != want_m_dt or s_dt != "F32":
            bad.append(f"{b}: bad dtypes weight={w_dt} mscales={m_dt} scales={s_dt}")
            continue
        blk_bytes = b256_plane_block_bytes(bits)
        if w_sh[-1] % blk_bytes != 0:
            bad.append(f"{b}.weight: packed width {w_sh[-1]} not divisible by {blk_bytes}")
            continue
        K = (w_sh[-1] // blk_bytes) * 256
        if base_logical is not None and (list(w_sh[:-1]) + [K]) != base_logical:
            bad.append(f"{b}.weight: logical shape {list(w_sh[:-1]) + [K]} != base logical shape {base_logical}")
        ms_blk = mscales_block_bytes(bits)
        if stacked:
            E, N = w_sh[0], w_sh[1]
            want_m = [E, N, (K // 256) * ms_blk] if lut.shape[0] > 16 else [E, N, K // 256]
            want_s = [E, N, K // 256]
        else:
            N = w_sh[0]
            want_m = [N, (K // 256) * ms_blk] if lut.shape[0] > 16 else [K // 256, N]
            want_s = [K // 256, N]
        if m_sh != want_m or s_sh != want_s:
            bad.append(f"{b}: bad shapes mscales={m_sh} (want {want_m}), scales={s_sh} (want {want_s})")

    print(f"check: {len(targets)} targets ({', '.join(active_scopes)}), {n_cmp} other tensors in rewritten shards compared")

    if a.expanded:
        wx = json.loads((a.expanded / "model.safetensors.index.json").read_text())["weight_map"]
        X = st.Source(a.expanded)
        for b, kind in sorted(targets.items()):
            stacked = kind == "experts"
            bits, lut, _ = _spec_for_target(specs, down_spec, kind, b)
            if f"{b}.mscales" in wx:
                bad.append(f"{b}.mscales: still present in expanded pack")
            c_dt, c_sh, c_raw = P.read(f"{b}.weight")
            m_dt, m_sh, m_raw = P.read(f"{b}.mscales")
            s_dt, s_sh, s_raw = P.read(f"{b}.scales")
            ms_np = np.uint8 if lut.shape[0] > 16 else np.uint64
            q = decode_packed(
                np.frombuffer(c_raw, np.uint8).reshape(c_sh),
                np.frombuffer(m_raw, ms_np).reshape(m_sh),
                lut,
                bits,
                stacked=stacked,
            )
            xw_dt, xw_sh, xw_raw = X.read(f"{b}.weight")
            xs_dt, xs_sh, xs_raw = X.read(f"{b}.scales")
            if xw_dt != "I8" or xw_sh != list(q.shape) or xw_raw != q.tobytes():
                bad.append(f"{b}: expanded weight does not match decoded int8 values")
            if stacked:
                if (xs_dt, xs_sh, xs_raw) != (s_dt, s_sh, s_raw):
                    bad.append(f"{b}: expanded scales differ from pack")
            else:
                n_rows, k_dim = q.shape
                want_sc_sh = [n_rows] if k_dim == 256 else [k_dim // 256, n_rows]
                if xs_dt != "F32" or xs_sh != want_sc_sh or xs_raw != s_raw:
                    bad.append(f"{b}: expanded 2D scales {xs_dt} {xs_sh} != F32 {want_sc_sh} or bytes differ")
        for k in sorted(outside_p):
            if k not in wx:
                bad.append(f"{k}: missing from expanded pack")
            elif wp[k] != wx[k] or not os.path.samefile(a.pack / wp[k], a.expanded / wx[k]):
                if P.read(k) != X.read(k):
                    bad.append(f"{k}: non-target tensor differs in expanded pack")

    print("\n".join(f"FAIL {x}" for x in bad[:20]) or "PASS")
    return 1 if bad else 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("probe")
    p.set_defaults(fn=probe)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--hessians", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bits", type=int, choices=VALID_BITS, default=4)
    p.add_argument("--scope", choices=VALID_SCOPES, default="experts")
    p.add_argument("--layers", default="5,20,35")
    p.add_argument("--experts", type=int, default=32)
    p.add_argument("--tables", default=None, help="comma-separated table names to probe (plus hint4l baseline)")

    p = sub.add_parser("build")
    p.set_defaults(fn=build)
    for x in ("src", "hessians", "base", "dst"):
        p.add_argument(f"--{x}", type=Path, required=True)
    p.add_argument("--bits", type=int, choices=VALID_BITS, default=4)
    p.add_argument("--trunk-bits", type=int, choices=VALID_BITS, default=None,
                   help="Override width for 2D trunk linears when --scope is trunk or all (e.g. --bits 3 --trunk-bits 5)")
    p.add_argument("--down-bits", type=int, choices=VALID_BITS, default=None,
                   help="Override width for routed expert *.down_proj banks when --scope includes experts (e.g. --bits 3 --down-bits 5)")
    p.add_argument("--scope", choices=VALID_SCOPES, default="experts")
    p.add_argument("--emit-as-hint8", action="store_true",
                   help="Verify b256-plane pack/unpack round-trip in RAM and write decoded HINT8 I8+F32 directly")

    p = sub.add_parser("expand")
    p.set_defaults(fn=expand)
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--dst", type=Path, required=True)
    p.add_argument("--bits", type=int, choices=VALID_BITS, default=None)
    p.add_argument("--trunk-bits", type=int, choices=VALID_BITS, default=None)
    p.add_argument("--down-bits", type=int, choices=VALID_BITS, default=None)
    p.add_argument("--scope", choices=VALID_SCOPES, default="all")

    p = sub.add_parser("check")
    p.set_defaults(fn=check)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--expanded", type=Path)
    p.add_argument("--bits", type=int, choices=VALID_BITS, default=None)
    p.add_argument("--trunk-bits", type=int, choices=VALID_BITS, default=None)
    p.add_argument("--down-bits", type=int, choices=VALID_BITS, default=None)
    p.add_argument("--scope", choices=VALID_SCOPES, default="all")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
