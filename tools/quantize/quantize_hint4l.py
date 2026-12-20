#!/usr/bin/env python3
"""Streaming safetensors quantizer for hybrid HINT8-trunk + HINT4-expert checkpoints.

Defaults (the standard HINT4L recipe, README.md "Standard recipe"; convert_settings is the one owner):
  - Trunk linears (attention, dense MLP, shared_expert, hc, ple, lm_head): HINT8 (I8-H256-B256F / RF)
  - MoE experts (3D stacked or 2D per-expert): HINT4L (L4G16-H256-B256F, 4.375 bpw)
  - --hessians is required: GPTQ on collect_h1.py's Hessians, 3 start-scale alphas, 2 passes, 2 rounds of coordinate
    descent. A run without it is refused unless --no-hessians (experimental: RTN, or --fast for 1-pass RTN).
  - --gpu (MLX Metal) and --verify (the unpack round trip) are on; --no-gpu and --no-verify turn them off.
  - --rtn-without-hessian mtp: the MTP head's tensors (no H1: the collector's forward has no MTP head) round RTN.
  - Expert banks with --hessians: each expert is rounded on its own H by default (resolve_bank_hessian: the collector's
    per-expert files, with the bank H for experts below --min-expert-tokens, every fallback counted in
    hint4l_report.json); a shared bank H is refused unless --shared-bank-hessian (warned, recorded in the report);
    shrinkage toward the bank H is off unless --expert-h-shrink. README.md, "GPTQ Hessians for expert banks".
  - Rounding: --rounding gptq (default: GPTQ/LDLQ with --hessians, RTN with --no-hessians) or --rounding yaqa --sketch <dir>
    (YAQA, formats/yaqa.py: two-sided LDLQ on a Kronecker-factored Hessian sketched by yaqa_sketch.py).
    --rounding gptq --sketch <dir> is GPTQ with the sketch's own H1 (sum x^T x on the same tokens, per expert).
    A sketch rounds the expert tensors only; the HINT8 trunk is the F quantizer (docs/formats/hint8.md). With --gpu the
    expert rounding runs on MLX Metal (formats/yaqa_gpu.py) and the HINT8 scale is a / 127, as on the CPU.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
import re
import shutil
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from formats.block_lut import (
    HINT4_G16B_BIASES,
    HINT4_LUT_G8,
    HINT4_LUT_G16,
    HINT4_LUT_G16B,
    HINT4_LUT_G32,
    default_lut_for_group,
    gptq_hint8_moe,
    gptq_hint8_rows,
    hint8_scales,
    pack_lut_b256f,
    pack_lut_g16b_b256f,
    pack_lut_gptq_b256f,
    pack_lut_gptq_full_k,
    pack_lut_gptq_g16b_b256f,
    pack_lut_moe,
    pack_lut_moe_g16b,
    rotate_h256_f32,
    unpack_lut_g16b_to_int8,
    unpack_lut_moe,
    unpack_lut_moe_g16b,
    unpack_lut_to_int8,
)
from formats.common import eval_metrics, rotate_h256
from formats.yaqa import SketchStore, pack_lut_moe_yaqa, pack_lut_yaqa
from formats.yaqa_gpu import pack_lut_moe_yaqa_gpu
import hint_spec
from formats.gpu_lut import (
    is_gpu_available,
    pack_lut_b256f_gpu,
    pack_lut_g16b_b256f_gpu,
    pack_lut_gptq_b256f_gpu,
    pack_lut_gptq_g16b_b256f_gpu,
    gptq_hint8_rows_gpu,
    pack_lut_moe_g16b_gpu,
    pack_lut_moe_gpu,
    quantize_hint8_from_rot_gpu,
    rotate_h256_gpu,
)

MAX_I8 = np.float32(127.0)
SCALE_FLOOR = np.float32(1e-20)

EXPERT_3D_SUFFIXES = (
    ".mlp.experts.gate_up_proj",
    ".mlp.experts.down_proj",
)

TRUNK_2D_SUFFIXES = (
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".self_attn.q_a_proj.weight",
    ".self_attn.q_b_proj.weight",
    ".self_attn.kv_a_proj_with_mqa.weight",
    ".self_attn.kv_b_proj.weight",
    ".self_attn.qkv_proj.weight",
    ".self_attn.indexer.index_qk_proj.weight",
    ".self_attn.indexer.wk.weight",
    ".linear_attn.in_proj_qkv.weight",
    ".linear_attn.in_proj_z.weight",
    ".linear_attn.out_proj.weight",
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
    ".mlp.down_proj.weight",
    ".mlp.gate_up_proj.weight",
    ".mlp.shared_expert.gate_proj.weight",
    ".mlp.shared_expert.up_proj.weight",
    ".mlp.shared_expert.down_proj.weight",
    ".mlp.shared_experts.gate_proj.weight",
    ".mlp.shared_experts.up_proj.weight",
    ".mlp.shared_experts.down_proj.weight",
    ".attn_hyper_connection.input_mix_weight_down.weight",
    ".attn_hyper_connection.input_mix_weight_up.weight",
    ".mlp_hyper_connection.input_mix_weight_down.weight",
    ".mlp_hyper_connection.input_mix_weight_up.weight",
    ".hyper_connection_mixer.input_mix_weight_down.weight",
    ".hyper_connection_mixer.input_mix_weight_up.weight",
    ".ple.key_proj.weight",
    ".ple.value_proj.weight",
    ".fc_embedding.weight",
    ".fc_hidden.weight",
    "lm_head.weight",
)

_EXPERT_2D_RE = re.compile(r"\.(?:experts\.\d+|block_sparse_moe\.experts\.\d+)\.[^.]+\.weight$")
_EXPERT_3D_RE = re.compile(r"\.(?:experts|switch_mlp)\.[^.]+(?:\.weight)?$")
_SKIP_RE = re.compile(
    r"(?:norm\.weight|bias$|inv_freq|embed_tokens|ngram_embedding|\.mlp\.gate\.weight|\.block_sparse_moe\.gate\.weight|\.scales$|\.mscales$)"
)

# Expert formats YAQA rounds (the 16-row tables and HINT4XL); L4G16B's bias search and the non-standard m6 are refused.
YAQA_FORMATS = ("hint4l-g8", "hint4l-g16", "hint4l-g32", "hint4l-g16-m8")


def load_m8_lut(path: Path) -> np.ndarray:
    """The HINT4XL table from a file, refused unless it is g16-m8-v1 (the sha256 of its 4,096 bytes, docs/formats/hint4.md)."""
    import hashlib

    lut = np.load(path)
    if lut.dtype != np.int8 or lut.shape != (256, 16):
        raise ValueError(f"{path}: the HINT4XL table must be int8 [256, 16], got {lut.dtype} {lut.shape}")
    h = hashlib.sha256(np.ascontiguousarray(lut).tobytes()).hexdigest()
    if h != hint_spec.LUT_TABLE_SHA256:
        raise ValueError(f"{path}: table sha256 {h} is not {hint_spec.LUT_ID}'s ({hint_spec.LUT_TABLE_SHA256})")
    return lut


AUX_COPY_ITEMS = (
    "generation_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "chat_template.jinja",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
    "configuration.json",
    "tiktoken.model",
    "tokenizer-compat",
)


def base_name_of(tensor_name: str) -> str:
    return tensor_name[: -len(".weight")] if tensor_name.endswith(".weight") else tensor_name


def classify_tensor(
    name: str,
    shape: List[int],
    include_vision: bool = False,
    includes: Optional[List[re.Pattern[str]]] = None,
    excludes: Optional[List[re.Pattern[str]]] = None,
) -> Optional[str]:
    """Classify tensor as 'expert_3d', 'expert_2d', 'trunk_2d', or None (skip)."""
    if excludes and any(p.search(name) for p in excludes):
        return None
    if not include_vision and (".visual." in name or name.startswith("visual.") or ".vision" in name):
        return None
    ndim = len(shape)
    if ndim not in (2, 3):
        return None
    if shape[-1] % 256 != 0:
        return None

    force_inc = bool(includes and any(p.search(name) for p in includes))
    if not force_inc and _SKIP_RE.search(name):
        return None

    if ndim == 3:
        if any(name.endswith(s) for s in EXPERT_3D_SUFFIXES) or _EXPERT_3D_RE.search(name) or ".experts." in name:
            return "expert_3d"
        if force_inc:
            return "expert_3d"
        return None

    # ndim == 2
    if _EXPERT_2D_RE.search(name) or ".experts." in name:
        return "expert_2d"
    if any(name == s or name.endswith(s) for s in TRUNK_2D_SUFFIXES):
        return "trunk_2d"
    if force_inc:
        return "trunk_2d"
    return None


def read_safetensors_header(path: Path) -> Tuple[Dict[str, Any], int]:
    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
    return hdr, 8 + hlen


def write_safetensors(path: Path, entries: List[Tuple[str, str, List[int], bytes | memoryview]]) -> None:
    hdr: Dict[str, Any] = {}
    offset = 0
    for name, dtype, shape, buf in entries:
        nbytes = len(buf)
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for _, _, _, buf in entries:
            f.write(buf)


def raw_to_f32(raw: bytes | memoryview, dtype: str, shape: List[int]) -> np.ndarray:
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
        return (u16.astype(np.uint32) << 16).view(np.float32)
    if dtype == "F16":
        return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
    if dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
    raise RuntimeError(f"Unsupported floating dtype {dtype}")


def quantize_hint8_2d_from_rot(rot_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact HINT8 quantizer on already-H256-rotated 2D weights [N, K]."""
    n, k = rot_f32.shape
    rot = rot_f32.reshape(n, k // 256, 256)
    s, inv = hint8_scales(rot_f32)
    q = np.clip(np.rint(rot * inv[..., None]), -MAX_I8, MAX_I8).astype(np.int8).reshape(n, k)
    if k == 256:
        return q, np.ascontiguousarray(s.reshape(n), dtype=np.float32)
    return q, np.ascontiguousarray(s.T, dtype=np.float32)


def quantize_hint8_moe_from_rot(rot_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact HINT8 quantizer on already-H256-rotated 3D MoE weights [E, N, K]."""
    e, n, k = rot_f32.shape
    rot = rot_f32.reshape(e, n, k // 256, 256)
    s, inv = hint8_scales(rot_f32)
    q = np.clip(np.rint(rot * inv[..., None]), -MAX_I8, MAX_I8).astype(np.int8).reshape(e, n, k)
    return q, np.ascontiguousarray(s, dtype=np.float32)


def quantize_hint8_gptq_from_rot(rot_f32: np.ndarray, h: np.ndarray, is_3d: bool, damp: float,
                                 actorder: bool, use_gpu: bool = False,
                                 plan: Optional[list] = None) -> Tuple[np.ndarray, np.ndarray]:
    """HINT8 by GPTQ (formats/block_lut.py gptq_hint8_rows / gptq_hint8_moe) in the RTN quantizers' output layout:
    2D scales [K // 256, N] (or [N] when K = 256), 3D [E, N, K // 256]. The codes stay plain int8 under the RTN scales.
    use_gpu: a 2D tensor runs on MLX Metal in float32 (formats/gpu_lut.py gptq_hint8_rows_gpu: the same scales,
    damping, act-order and lazy batch; the factor and the sweep on the GPU), full K x K or 256-block H alike; stacked
    experts stay on the CPU. plan: a hint8_gptq_plan_gpu result for h, reused across tensors that read the same H."""
    if is_3d:
        return gptq_hint8_moe(rot_f32, h, damp=damp, actorder=actorder)
    if use_gpu:
        q, s = gptq_hint8_rows_gpu(rot_f32, h, damp=damp, actorder=actorder, plan=plan)
    else:
        q, s = gptq_hint8_rows(rot_f32, h, damp=damp, actorder=actorder)
    if rot_f32.shape[-1] == 256:
        return q, np.ascontiguousarray(s.reshape(-1), dtype=np.float32)
    return q, np.ascontiguousarray(s.T, dtype=np.float32)


def dequantize_hint8(q: np.ndarray, sc: np.ndarray) -> np.ndarray:
    if q.ndim == 2:
        n, k = q.shape
        if k == 256:
            return q.astype(np.float64) * sc.astype(np.float64)[:, None]
        return (q.astype(np.float64).reshape(n, k // 256, 256) * sc.T.astype(np.float64)[:, :, None]).reshape(n, k)
    e, n, k = q.shape
    return (q.astype(np.float64).reshape(e, n, k // 256, 256) * sc.astype(np.float64)[:, :, :, None]).reshape(e, n, k)


def _verify_and_eval_hint4l(
    rot_f32: np.ndarray,
    codes: np.ndarray,
    msc: np.ndarray,
    sc: np.ndarray,
    q_enc: Optional[np.ndarray],
    group_size: int,
    lut: np.ndarray,
    is_3d: bool,
    verify: bool,
    chunk_rows: int,
    tensor_name: str,
    mbi: Optional[np.ndarray] = None,
    biases: Optional[np.ndarray] = None,
) -> Tuple[float, float, float]:
    """Chunked unpack round-trip verification and float64 SQNR evaluation to keep worker RAM bounded."""
    import math

    k = rot_f32.shape[-1]
    rot_2d = rot_f32.reshape(-1, k)
    total_rows = rot_2d.shape[0]
    n_blk = k // 256
    n_ms = msc.shape[-1] if is_3d else msc.shape[0]
    codes_2d = codes.reshape(total_rows, k // 2)
    q_enc_2d = q_enc.reshape(total_rows, k) if q_enc is not None else None
    msc_2d_row = msc.reshape(total_rows, n_ms) if is_3d else None
    mbi_2d_row = mbi.reshape(total_rows, n_blk) if (is_3d and mbi is not None) else None
    sc_2d_row = sc.reshape(total_rows, n_blk) if is_3d else None
    step = max(int(chunk_rows), 2048)

    ref_sq_sum = 0.0
    err_sq_sum = 0.0
    worst_row = 0.0
    for r0 in range(0, total_rows, step):
        r1 = min(total_rows, r0 + step)
        c_sl = codes_2d[r0:r1]
        if is_3d:
            m_sl = np.ascontiguousarray(msc_2d_row[r0:r1].T)
            s_sl = np.ascontiguousarray(sc_2d_row[r0:r1].T)
            b_sl = np.ascontiguousarray(mbi_2d_row[r0:r1].T) if mbi_2d_row is not None else None
        else:
            m_sl = msc[:, r0:r1]
            s_sl = sc[:, r0:r1]
            b_sl = mbi[:, r0:r1] if mbi is not None else None
        if b_sl is not None:
            q_dec, deq_sl = unpack_lut_g16b_to_int8(c_sl, m_sl, b_sl, s_sl, lut=lut, biases=biases)
        else:
            q_dec, deq_sl = unpack_lut_to_int8(c_sl, m_sl, s_sl, group_size=group_size, lut=lut)
        if verify and q_enc_2d is not None:
            assert np.array_equal(q_enc_2d[r0:r1], q_dec), f"Round-trip int8 mismatch on {tensor_name}"
        ref_sl = rot_2d[r0:r1].astype(np.float64)
        err_sl = ref_sl - deq_sl
        row_ref_sq = np.sum(ref_sl * ref_sl, axis=1)
        row_err_sq = np.sum(err_sl * err_sl, axis=1)
        ref_sq_sum += float(np.sum(row_ref_sq))
        err_sq_sum += float(np.sum(row_err_sq))
        row_rel = np.sqrt(row_err_sq) / np.maximum(np.sqrt(row_ref_sq), 1e-12)
        worst_row = max(worst_row, float(np.max(row_rel)))

    rel = math.sqrt(err_sq_sum) / max(math.sqrt(ref_sq_sum), 1e-12)
    sqnr = -20.0 * math.log10(max(rel, 1e-12))
    return sqnr, rel, worst_row


def _eval_hint8_chunked(
    rot_f32: np.ndarray,
    q: np.ndarray,
    sc: np.ndarray,
    chunk_rows: int,
) -> Tuple[float, float, float]:
    """Chunked float64 SQNR evaluation for HINT8 weights to keep worker RAM bounded."""
    import math

    k = rot_f32.shape[-1]
    rot_2d = rot_f32.reshape(-1, k)
    total_rows = rot_2d.shape[0]
    n_blk = k // 256
    q_2d = q.reshape(total_rows, k)
    is_3d = q.ndim == 3
    sc_3d_row = sc.reshape(total_rows, n_blk) if is_3d else None
    step = max(int(chunk_rows), 2048)

    ref_sq_sum = 0.0
    err_sq_sum = 0.0
    worst_row = 0.0
    for r0 in range(0, total_rows, step):
        r1 = min(total_rows, r0 + step)
        if is_3d:
            s_sl = sc_3d_row[r0:r1].astype(np.float64)[:, :, None]
        elif k == 256:
            s_sl = sc[r0:r1].astype(np.float64)[:, None, None]
        else:
            s_sl = sc[:, r0:r1].T.astype(np.float64)[:, :, None]
        deq_sl = (q_2d[r0:r1].astype(np.float64).reshape(r1 - r0, n_blk, 256) * s_sl).reshape(r1 - r0, k)
        ref_sl = rot_2d[r0:r1].astype(np.float64)
        err_sl = ref_sl - deq_sl
        row_ref_sq = np.sum(ref_sl * ref_sl, axis=1)
        row_err_sq = np.sum(err_sl * err_sl, axis=1)
        ref_sq_sum += float(np.sum(row_ref_sq))
        err_sq_sum += float(np.sum(row_err_sq))
        row_rel = np.sqrt(row_err_sq) / np.maximum(np.sqrt(row_ref_sq), 1e-12)
        worst_row = max(worst_row, float(np.max(row_rel)))

    rel = math.sqrt(err_sq_sum) / max(math.sqrt(ref_sq_sum), 1e-12)
    sqnr = -20.0 * math.log10(max(rel, 1e-12))
    return sqnr, rel, worst_row


def _parse_layer_set(spec: str) -> set[int]:
    out: set[int] = set()
    spec = (spec or "").strip()
    if not spec:
        return out
    for part in spec.split(","):
        p = part.strip()
        if not p:
            continue
        if "-" in p:
            lo_s, hi_s = p.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            out.update(range(lo, hi + 1))
        else:
            out.add(int(p))
    return out


def _layer_idx_of(name: str) -> Optional[int]:
    m = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def _hessian_keys(tensor_name: str) -> List[str]:
    """The file stems a tensor's Hessian may be stored under (the collector writes layers.N.mlp.experts.<proj>)."""
    base = base_name_of(tensor_name)
    is_mtp = "mtp." in tensor_name or "mtp." in base
    stripped = base
    for pfx in ("model.language_model.", "language_model.", "model."):
        if stripped.startswith(pfx):
            stripped = stripped[len(pfx) :]
    layers_pos = base.find("layers.")
    from_layers = base[layers_pos:] if (layers_pos >= 0 and not is_mtp) else stripped

    candidates: List[str] = []
    raw_list = (tensor_name, base, stripped) if is_mtp else (tensor_name, base, stripped, from_layers)
    for raw_c in raw_list:
        for cand in (raw_c, raw_c.replace(".", "_")):
            if cand not in candidates:
                candidates.append(cand)
    return candidates


def _lookup_hessian_file(
    hessians_path: Path, npz_cache: Optional[Dict[str, np.ndarray]], tensor_name: str, suffix: str = ""
) -> Optional[np.ndarray]:
    """The array stored for tensor_name + suffix ("" the H, ".bank" the bank H, ".tokens" the per-expert token counts)."""
    for key in _hessian_keys(tensor_name):
        if npz_cache is not None:
            if key + suffix in npz_cache:
                return npz_cache[key + suffix]
            continue
        if hessians_path.is_dir():
            for ext in (".npy", ".npz"):
                p = hessians_path / f"{key}{suffix}{ext}"
                if p.exists():
                    loaded = np.load(p)
                    if isinstance(loaded, np.lib.npyio.NpzFile):
                        return loaded["H"] if "H" in loaded else loaded[list(loaded.keys())[0]]
                    return loaded
    return None


def load_hessian_for(
    hessians_path: Optional[Path],
    npz_cache: Optional[Dict[str, np.ndarray]],
    tensor_name: str,
    k: int,
    expected_e: Optional[int] = None,
    suffix: str = "",
) -> Optional[np.ndarray]:
    """Look up [K//256, 256, 256] or [E, K//256, 256, 256] rotated Hessians by tensor/base name."""
    if hessians_path is None:
        return None
    arr = _lookup_hessian_file(hessians_path, npz_cache, tensor_name, suffix)
    if arr is None:
        return None
    arr = np.asarray(arr, dtype=np.float64)
    exp3 = (k // 256, 256, 256)
    exp4 = (expected_e, k // 256, 256, 256) if expected_e is not None else None
    exp_full2 = (k, k)
    exp_full3 = (expected_e, k, k) if expected_e is not None else None
    valid_shapes = [exp3, exp_full2]
    if exp4 is not None:
        valid_shapes.append(exp4)
    if exp_full3 is not None:
        valid_shapes.append(exp_full3)
    if arr.shape not in valid_shapes:
        raise ValueError(f"Hessian for {tensor_name} has shape {arr.shape}, expected one of {valid_shapes}")
    return arr


def resolve_bank_hessian(
    h: Optional[np.ndarray],
    bank_h: Optional[np.ndarray],
    tokens: Optional[np.ndarray],
    *,
    bank: str,
    n_experts: int,
    k: int,
    shared_bank_hessian: bool = False,
    min_expert_tokens: Optional[int] = None,
    expert_h_shrink: bool = False,
    log=print,
) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """The expert-bank Hessian policy, the one owner (convert calls it for every stacked [E, N, K] bank).

    - Per-expert H [E, ...] is the default. Each expert is rounded on its own H, collected over the tokens routed to
      it. The counts (`<bank>.tokens`) are required: an expert with fewer than `min_expert_tokens` tokens (default K,
      the projection's input width) falls back to the bank H (`<bank>.bank`; GPTQ then damps it as it damps every H,
      --gptq-damp). Every fallback is counted and named in the returned record.
    - A shared bank H [K//256, 256, 256] or [K, K] is refused unless `shared_bank_hessian` (--shared-bank-hessian):
      then it is used for all experts, with a warning, and the record says so.
    - `expert_h_shrink` (--expert-h-shrink, off by default): an expert above the threshold takes
      a H_e + (1 - a) H_bank with a = n / (n + d), d the H's block width (the shrinkage the collector used to apply).
    Returns (the H to round with, the record for hint4l_report.json)."""
    if h is None:
        return None, {"source": "none"}
    per_expert = h.ndim == 4 or (h.shape == (n_experts, k, k) and h.shape != (k // 256, 256, 256))
    if not per_expert:
        if not shared_bank_hessian:
            raise ValueError(
                f"{bank}: the Hessian on disk is one shared bank H {tuple(h.shape)} for all {n_experts} experts. "
                "Each expert's own H is the default (collect with per-expert Hessians, the collector's default); "
                "pass --shared-bank-hessian to round every expert on the bank H")
        log(f"  WARNING [hessian] {bank}: one shared bank H {tuple(h.shape)} for all {n_experts} experts "
            "(--shared-bank-hessian); each expert's own H is the default")
        return h, {"source": "shared-bank", "opt_in": "--shared-bank-hessian", "experts": int(n_experts)}
    if tokens is None:
        raise ValueError(
            f"{bank}: per-expert Hessians without token counts ({bank}.tokens.npy): the fallback rule needs each "
            "expert's routed-token count (re-collect with the current collector)")
    tokens = np.asarray(tokens).reshape(-1).astype(np.int64)
    if tokens.shape != (n_experts,):
        raise ValueError(f"{bank}: token counts shape {tokens.shape}, want ({n_experts},)")
    thr = int(k if min_expert_tokens is None else min_expert_tokens)
    low = np.flatnonzero(tokens < thr)
    if (len(low) or expert_h_shrink) and bank_h is None:
        raise ValueError(
            f"{bank}: {len(low)} expert(s) below {thr} tokens{' and --expert-h-shrink' if expert_h_shrink else ''} "
            f"need the bank H ({bank}.bank.npy), which is not there")
    if bank_h is not None and bank_h.shape != h.shape[1:]:
        raise ValueError(f"{bank}: bank H shape {tuple(bank_h.shape)} is not one expert's H shape {tuple(h.shape[1:])}")
    if len(low) or expert_h_shrink:
        h = np.array(h, dtype=np.float64, copy=True)  # never write into a caller's (or an .npz cache's) array
    if expert_h_shrink:
        d = float(h.shape[-1])
        for e in range(n_experts):
            if tokens[e] >= thr:
                a = float(tokens[e]) / (float(tokens[e]) + d)
                h[e] = a * h[e] + (1.0 - a) * bank_h
    for e in low:
        h[e] = bank_h
    rec = {
        "source": "per-expert",
        "experts": int(n_experts),
        "tokens_min": int(tokens.min()),
        "tokens_median": float(np.median(tokens)),
        "tokens_max": int(tokens.max()),
        "min_expert_tokens": thr,
        "fallback": int(len(low)),
        "fallback_experts": [int(e) for e in low],
        "fallback_to": "the bank H, damped as every H (--gptq-damp)",
        "shrink": bool(expert_h_shrink),
    }
    if len(low):
        log(f"  [hessian] {bank}: {len(low)} of {n_experts} experts below {thr} routed tokens take the bank H: "
            f"{rec['fallback_experts']}")
    return h, rec


RTN_WITHOUT_HESSIAN = ("none", "mtp", "any")


def is_mtp_tensor(name: str) -> bool:
    """True for a tensor of the MTP head (the names _hessian_keys keeps apart from the trunk's layers.N)."""
    return "mtp." in name


def tensor_hessian(
    hessians_path: Optional[Path], npz_cache: Optional[Dict[str, np.ndarray]], k: str, kind: str, sh: List[int], *,
    shared_bank_hessian: bool, min_expert_tokens: Optional[int], expert_h_shrink: bool,
    rtn_without_hessian: str = "none",
) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """A tensor's GPTQ Hessian and its report record, for HINT8 and HINT4L alike: the tensor's own H, and for a
    stacked expert bank the expert-bank policy (resolve_bank_hessian). The one owner of "no Hessian": with
    `hessians_path` given, a tensor whose H is not there is refused by name unless `rtn_without_hessian`
    (--rtn-without-hessian) allows it: "mtp" the MTP head's tensors only (the collector's forward has no MTP head),
    "any" every tensor (tests and experiments). An allowed tensor is rounded RTN, logged and recorded. Without
    `hessians_path` (an RTN build) it returns None."""
    if rtn_without_hessian not in RTN_WITHOUT_HESSIAN:
        raise ValueError(f"--rtn-without-hessian {rtn_without_hessian!r}: one of {RTN_WITHOUT_HESSIAN}")
    expected_e = sh[0] if kind == "expert_3d" else None
    h = load_hessian_for(hessians_path, npz_cache, k, sh[-1], expected_e=expected_e)
    if h is None and hessians_path is not None:
        allowed = rtn_without_hessian == "any" or (rtn_without_hessian == "mtp" and is_mtp_tensor(k))
        if not allowed:
            raise ValueError(
                f"{k}: no Hessian in {hessians_path} (looked up as {_hessian_keys(k)[:3]}). Refused: the tensor would "
                "round without GPTQ" + (" (an MTP head tensor: --rtn-without-hessian mtp rounds the head RTN, recorded)"
                                        if is_mtp_tensor(k) else ""))
        print(f"  [hessian] {k}: no Hessian in {hessians_path}; RTN (--rtn-without-hessian {rtn_without_hessian})",
              flush=True)
        return None, {"source": "none", "rtn": f"no Hessian (--rtn-without-hessian {rtn_without_hessian})"}
    rec: Dict[str, Any] = {"source": "none" if h is None else "tensor"}
    if kind == "expert_3d" and h is not None:
        h, rec = resolve_bank_hessian(
            h,
            load_hessian_for(hessians_path, npz_cache, k, sh[-1], suffix=".bank"),
            _lookup_hessian_file(hessians_path, npz_cache, k, ".tokens"),
            bank=k, n_experts=sh[0], k=sh[-1], shared_bank_hessian=shared_bank_hessian,
            min_expert_tokens=min_expert_tokens, expert_h_shrink=expert_h_shrink,
            log=lambda m_: print(m_, flush=True),
        )
    return h, rec


def _quantize_2d_hint4l_chunked(
    rot_f32: np.ndarray,
    group_size: int,
    passes: int,
    alphas: Tuple[float, ...],
    bf16_scales: bool,
    chunk_rows: int,
    h_blocks: Optional[np.ndarray],
    gptq_damp: float = 0.01,
    actorder: bool = True,
    cd_iters: int = 2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows, k = rot_f32.shape
    n_blk = k // 256
    n_ms = k // 128 if group_size == 8 else n_blk
    lut = default_lut_for_group(group_size)
    m_dtype = np.uint32 if group_size == 32 else np.uint64

    gptq_alphas = alphas if len(alphas) > 1 else (0.82, 0.88, 0.94, 1.00, 1.06, 1.12)
    if h_blocks is not None and h_blocks.shape == (k, k):
        return pack_lut_gptq_full_k(
            rot_f32,
            h_blocks,
            group_size=group_size,
            lut=lut,
            damp=gptq_damp,
            bf16_outer=bf16_scales,
            actorder=actorder,
            alphas=gptq_alphas,
            cd_iters=cd_iters,
            chunk_rows=max(chunk_rows, 4096),
        )

    codes_all = np.empty((rows, k // 2), dtype=np.uint8)
    mscales_all = np.empty((n_ms, rows), dtype=m_dtype)
    scales_all = np.empty((n_blk, rows), dtype=np.float32)
    q_all = np.empty((rows, k), dtype=np.int8)

    step = max(chunk_rows, 4096) if h_blocks is not None else chunk_rows
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        sub = rot_f32[r0:r1]
        if h_blocks is not None:
            c, m, s, q = pack_lut_gptq_b256f(
                sub,
                h_blocks,
                group_size=group_size,
                lut=lut,
                damp=gptq_damp,
                bf16_outer=bf16_scales,
                actorder=actorder,
                alphas=gptq_alphas,
                cd_iters=cd_iters,
            )
        else:
            c, m, s, q = pack_lut_b256f(
                sub, group_size=group_size, lut=lut, passes=passes, bf16_outer=bf16_scales, alphas=alphas
            )
        codes_all[r0:r1] = c
        mscales_all[:, r0:r1] = m
        scales_all[:, r0:r1] = s
        q_all[r0:r1] = q
    return codes_all, mscales_all, scales_all, q_all


def _quantize_2d_hint4l_g16b_chunked(
    rot_f32: np.ndarray,
    passes: int,
    alphas: Tuple[float, ...],
    bf16_scales: bool,
    chunk_rows: int,
    h_blocks: Optional[np.ndarray],
    gptq_damp: float = 0.01,
    actorder: bool = True,
    cd_iters: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows, k = rot_f32.shape
    n_blk = k // 256
    gptq_alphas = alphas if len(alphas) > 1 else (0.82, 0.88, 0.94, 1.00, 1.06, 1.12)

    codes_all = np.empty((rows, k // 2), dtype=np.uint8)
    mscales_all = np.empty((n_blk, rows), dtype=np.uint64)
    mbiases_all = np.empty((n_blk, rows), dtype=np.uint32)
    scales_all = np.empty((n_blk, rows), dtype=np.float32)
    q_all = np.empty((rows, k), dtype=np.int8)

    step = max(chunk_rows, 4096) if h_blocks is not None else chunk_rows
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        sub = rot_f32[r0:r1]
        if h_blocks is not None:
            c, m, b, s, q = pack_lut_gptq_g16b_b256f(
                sub,
                h_blocks,
                lut=HINT4_LUT_G16B,
                biases=HINT4_G16B_BIASES,
                damp=gptq_damp,
                bf16_outer=bf16_scales,
                actorder=actorder,
                alphas=gptq_alphas,
                cd_iters=cd_iters,
            )
        else:
            c, m, b, s, q = pack_lut_g16b_b256f(
                sub,
                lut=HINT4_LUT_G16B,
                biases=HINT4_G16B_BIASES,
                passes=passes,
                bf16_outer=bf16_scales,
                alphas=alphas,
            )
        codes_all[r0:r1] = c
        mscales_all[:, r0:r1] = m
        mbiases_all[:, r0:r1] = b
        scales_all[:, r0:r1] = s
        q_all[r0:r1] = q
    return codes_all, mscales_all, mbiases_all, scales_all, q_all


def discover_shards(src: Path) -> Tuple[Path, List[str], Dict[str, str], bool]:
    """Return (root_dir, shard_filenames, weight_map, is_sharded)."""
    if src.is_file():
        hdr, _ = read_safetensors_header(src)
        wm = {k: src.name for k in hdr.keys() if k != "__metadata__"}
        return src.parent, [src.name], wm, False

    idx_path = src / "model.safetensors.index.json"
    if idx_path.exists():
        idx = json.loads(idx_path.read_text())
        wm = idx["weight_map"]
        shards = sorted(set(wm.values()))
        return src, shards, wm, True

    single = src / "model.safetensors"
    if single.exists():
        hdr, _ = read_safetensors_header(single)
        wm = {k: "model.safetensors" for k in hdr.keys() if k != "__metadata__"}
        return src, ["model.safetensors"], wm, False

    raise FileNotFoundError(f"No model.safetensors.index.json or model.safetensors found in {src}")


def target_bpw(fmt: str, k: int) -> float:
    if fmt == "hint4l-g8":
        return 4.625
    if fmt in ("hint4l-g16b", "hint4l-g16-m6"):
        return 4.500
    if fmt == "hint4l-g16-m8":
        return 4.625
    if fmt == "hint4l-g16":
        return 4.375
    if fmt == "hint4l-g32":
        return 4.250
    if fmt == "hint8":
        return 8.0 + (32.0 / k)
    return 16.0


def _convert_one_shard(
    s_idx: int,
    total_shards: int,
    fname: str,
    src_file: Path,
    dst_file: Path,
    keys: List[str],
    expert_format: str,
    trunk_format: str,
    include_vision: bool,
    include_pats: Optional[List[str]],
    exclude_pats: Optional[List[str]],
    passes: int,
    alphas: Tuple[float, ...],
    bf16_scales: bool,
    hessians_path: Optional[Path],
    chunk_rows: int,
    verify: bool,
    gptq_damp: float = 0.01,
    actorder: bool = True,
    mixed_hint8_layers: Optional[set[int]] = None,
    cd_iters: int = 2,
    emit_as_hint8: bool = False,
    use_gpu: bool = False,
    lut_npy: Optional[Path] = None,
    rounding: str = "gptq",
    sketch_path: Optional[Path] = None,
    yaqa_row_block: int = 64,
    yaqa_damp_out: Optional[float] = None,
    sketch_use: Optional[str] = None,
    sketch_damp_out: float = 0.01,
    sketch_truncated_ok: bool = False,
    sketch_obj: Optional[SketchStore] = None,
    shared_bank_hessian: bool = False,
    min_expert_tokens: Optional[int] = None,
    expert_h_shrink: bool = False,
    yaqa_paper: Optional[Dict[str, Any]] = None,
    hint8_rounding: str = "gptq",
    rtn_without_hessian: str = "none",
) -> Tuple[int, str, int, int, Dict[str, str], Dict[str, int], List[Dict[str, Any]], str]:
    includes = [re.compile(p) for p in include_pats] if include_pats else None
    if sketch_obj is not None:
        sketch = sketch_obj  # the in-memory store (yaqa_sketch.py run), passed in-process
    else:
        sketch = (SketchStore(sketch_path, use=sketch_use, damp_out=sketch_damp_out, allow_truncated=sketch_truncated_ok)
                  if sketch_use else None)
    excludes = [re.compile(p) for p in exclude_pats] if exclude_pats else None
    npz_cache: Optional[Dict[str, np.ndarray]] = None
    if hessians_path is not None and hessians_path.is_file() and hessians_path.suffix == ".npz":
        loaded = np.load(hessians_path)
        npz_cache = {k: loaded[k] for k in loaded.files}

    out_fname = dst_file.name
    shard_wm: Dict[str, str] = {}
    shard_counts = {"expert_hint4l": 0, "trunk_hint8": 0, "trunk_hint4l": 0, "skipped": 0}
    shard_report_tensors: List[Dict[str, Any]] = []

    is_pure_ple = bool(keys) and all(".ngram_embedding.shard_" in k for k in keys)
    if is_pure_ple:
        if dst_file.exists():
            dst_file.unlink()
        os.link(src_file, dst_file)
        for k in keys:
            shard_wm[k] = out_fname
        sz = src_file.stat().st_size
        msg = f"[{s_idx}/{total_shards}] hardlinked pure-PLE shard {fname} ({sz / 1e9:.2f} GB)"
        return s_idx, fname, sz, sz, shard_wm, shard_counts, shard_report_tensors, msg

    hdr, base = read_safetensors_header(src_file)
    src_bytes = src_file.stat().st_size
    out_entries: List[Tuple[str, str, List[int], bytes | memoryview]] = []
    consumed_scales: set[str] = set()

    with src_file.open("rb") as fp:
        mm = np.memmap(fp, dtype=np.uint8, mode="r")
        for k in keys:
            if k in consumed_scales:
                continue
            meta = hdr[k]
            dt, sh = meta["dtype"], meta["shape"]
            o0, o1 = meta["data_offsets"]
            raw = memoryview(mm)[base + o0 : base + o1]
            kind = classify_tensor(k, sh, include_vision, includes, excludes)

            if kind is None:
                out_entries.append((k, dt, sh, raw))
                shard_wm[k] = out_fname
                shard_counts["skipped"] += 1
                continue

            fmt = expert_format if kind.startswith("expert") else trunk_format
            if kind.startswith("expert") and mixed_hint8_layers:
                li_val = _layer_idx_of(k)
                if li_val is not None and li_val in mixed_hint8_layers:
                    fmt = "hint8"
            if fmt == "raw":
                out_entries.append((k, dt, sh, raw))
                shard_wm[k] = out_fname
                shard_counts["skipped"] += 1
                continue

            bname = base_name_of(k)
            scale_key = f"{bname}.scales"
            if dt not in ("BF16", "F16", "F32"):
                # Every arm is made from the 16-bit checkpoint: an already-quantized
                # input (HINT8 I8 + scales, or any other integer form) is refused by name, never re-quantized.
                raise RuntimeError(f"{k} is {dt}: the source is already quantized; quantize from the 16-bit checkpoint")
            else:
                rot_f32 = rotated_f32(raw, dt, sh, kind, use_gpu)

            if fmt == "hint8":
                h_blocks, h_rec = None, None
                if hessians_path is not None and hint8_rounding == "gptq":
                    h_blocks, h_rec = tensor_hessian(
                        hessians_path, npz_cache, k, kind, sh, shared_bank_hessian=shared_bank_hessian,
                        min_expert_tokens=min_expert_tokens, expert_h_shrink=expert_h_shrink,
                        rtn_without_hessian=rtn_without_hessian)
                if h_blocks is not None:
                    q, sc = quantize_hint8_gptq_from_rot(rot_f32, h_blocks, kind == "expert_3d", gptq_damp, actorder,
                                                         use_gpu=use_gpu)
                elif use_gpu:
                    q, sc = quantize_hint8_from_rot_gpu(rot_f32, kind == "expert_3d")
                elif kind == "expert_3d":
                    q, sc = quantize_hint8_moe_from_rot(rot_f32)
                else:
                    q, sc = quantize_hint8_2d_from_rot(rot_f32)
                w_key = hint_spec.stored_weight_key(k)
                s_key = w_key[: -len(".weight")] + ".scales"
                out_entries.append((w_key, "I8", list(q.shape), q.tobytes()))
                out_entries.append((s_key, "F32", list(sc.shape), sc.tobytes()))
                shard_wm[w_key] = out_fname
                shard_wm[s_key] = out_fname
                sqnr, rel_l2, worst_row = _eval_hint8_chunked(rot_f32, q, sc, chunk_rows)
                shard_counts["trunk_hint8"] += 1
                out_bytes = q.nbytes + sc.nbytes
                use_yaqa = False
            else:
                # the expert-bank policy: each expert's own H by default (resolve_bank_hessian, in tensor_hessian)
                h_blocks, h_rec = tensor_hessian(
                    hessians_path, npz_cache, k, kind, sh, shared_bank_hessian=shared_bank_hessian,
                    min_expert_tokens=min_expert_tokens, expert_h_shrink=expert_h_shrink,
                    rtn_without_hessian=rtn_without_hessian)
                mbi = None
                biases = None
                if fmt == "hint4l-g16b":
                    group_size = 16
                    lut = HINT4_LUT_G16B
                    biases = HINT4_G16B_BIASES
                    m_dtype_str = "U64"
                    if kind == "expert_3d":
                        if use_gpu:
                            codes, msc, mbi, sc, q_enc = pack_lut_moe_g16b_gpu(
                                rot_f32,
                                lut=lut,
                                biases=biases,
                                passes=passes,
                                alphas=alphas,
                                bf16_outer=bf16_scales,
                                H_blocks=h_blocks,
                                damp=gptq_damp,
                                actorder=actorder,
                                cd_iters=cd_iters,
                            )
                        else:
                            codes, msc, mbi, sc, q_enc = pack_lut_moe_g16b(
                                rot_f32,
                                lut=lut,
                                biases=biases,
                                passes=passes,
                                alphas=alphas,
                                bf16_outer=bf16_scales,
                                chunk_rows=chunk_rows,
                                H_blocks=h_blocks,
                                damp=gptq_damp,
                                actorder=actorder,
                                cd_iters=cd_iters,
                            )
                    else:
                        if use_gpu:
                            gptq_alphas = alphas if len(alphas) > 1 else (0.82, 0.88, 0.94, 1.00, 1.06, 1.12)
                            if h_blocks is not None:
                                codes, msc, mbi, sc, q_enc = pack_lut_gptq_g16b_b256f_gpu(
                                    rot_f32,
                                    h_blocks,
                                    lut=lut,
                                    biases=biases,
                                    damp=gptq_damp,
                                    bf16_outer=bf16_scales,
                                    actorder=actorder,
                                    alphas=gptq_alphas,
                                    cd_iters=cd_iters,
                                )
                            else:
                                codes, msc, mbi, sc, q_enc = pack_lut_g16b_b256f_gpu(
                                    rot_f32,
                                    lut=lut,
                                    biases=biases,
                                    passes=passes,
                                    bf16_outer=bf16_scales,
                                    alphas=alphas,
                                )
                        else:
                            codes, msc, mbi, sc, q_enc = _quantize_2d_hint4l_g16b_chunked(
                                rot_f32,
                                passes=passes,
                                alphas=alphas,
                                bf16_scales=bf16_scales,
                                chunk_rows=chunk_rows,
                                h_blocks=h_blocks,
                                gptq_damp=gptq_damp,
                                actorder=actorder,
                                cd_iters=cd_iters,
                            )
                else:
                    group_size, lut, m_dtype_str = hint4l_group_lut(fmt, lut_npy)
                    is_full_k_h = h_blocks is not None and (
                        h_blocks.shape == (sh[-1], sh[-1]) or (kind == "expert_3d" and h_blocks.shape == (sh[0], sh[-1], sh[-1]))
                    )
                    bank = (k if kind == "expert_3d" else bname) if kind.startswith("expert") else None
                    use_yaqa = sketch is not None
                    if use_yaqa and "mtp." in k and not sketch.has(bank):
                        # The sketch covers the model's layers, not the MTP head; GPTQ gives the head no Hessian
                        # either (load_hessian_for's mtp guard), so it takes the same no-Hessian path here.
                        use_yaqa = False
                        print(f"  [yaqa] {k}: the MTP head has no sketch factors; rounded as with GPTQ and no Hessian", flush=True)
                    if use_yaqa:
                        if not kind.startswith("expert"):
                            raise ValueError(f"{k}: YAQA sketches cover the expert tensors only (trunk {fmt} refused)")
                        sketch.check_bank(bank, sh[0] if kind == "expert_3d" else None, sh[-2], sh[-1])
                        if getattr(sketch, "precomputed", None) is not None:
                            # the grouped chain's saved codes (yaqa_sketch.py group rounded this bank with
                            # yaqa_round_bank and checked its unpack round trip there): no q_enc to re-check here
                            codes, msc, sc = sketch.precomputed(bank)
                            q_enc = None
                            print(f"  [yaqa] {k} {sh}: the saved codes of {sketch.root} ({sketch.use})", flush=True)
                        else:
                            codes, msc, sc, q_enc = yaqa_round_bank(
                                rot_f32, sketch, bank, k, kind, use_gpu, group_size, lut, gptq_damp, yaqa_damp_out,
                                bf16_scales, actorder, alphas, cd_iters, yaqa_row_block, paper=yaqa_paper)
                    elif kind == "expert_3d":
                        if use_gpu and not is_full_k_h:
                            codes, msc, sc, q_enc = pack_lut_moe_gpu(
                                rot_f32,
                                group_size=group_size,
                                lut=lut,
                                passes=passes,
                                alphas=alphas,
                                bf16_outer=bf16_scales,
                                H_blocks=h_blocks,
                                damp=gptq_damp,
                                actorder=actorder,
                                cd_iters=cd_iters,
                            )
                        else:
                            codes, msc, sc, q_enc = pack_lut_moe(
                                rot_f32,
                                group_size=group_size,
                                lut=lut,
                                passes=passes,
                                alphas=alphas,
                                bf16_outer=bf16_scales,
                                chunk_rows=chunk_rows,
                                H_blocks=h_blocks,
                                damp=gptq_damp,
                                actorder=actorder,
                                cd_iters=cd_iters,
                            )
                    else:
                        if use_gpu and not is_full_k_h:
                            gptq_alphas = alphas if len(alphas) > 1 else (0.82, 0.88, 0.94, 1.00, 1.06, 1.12)
                            if h_blocks is not None:
                                codes, msc, sc, q_enc = pack_lut_gptq_b256f_gpu(
                                    rot_f32,
                                    h_blocks,
                                    group_size=group_size,
                                    lut=lut,
                                    damp=gptq_damp,
                                    bf16_outer=bf16_scales,
                                    actorder=actorder,
                                    alphas=gptq_alphas,
                                    cd_iters=cd_iters,
                                )
                            else:
                                codes, msc, sc, q_enc = pack_lut_b256f_gpu(
                                    rot_f32,
                                    group_size=group_size,
                                    lut=lut,
                                    passes=passes,
                                    bf16_outer=bf16_scales,
                                    alphas=alphas,
                                )
                        else:
                            codes, msc, sc, q_enc = _quantize_2d_hint4l_chunked(
                                rot_f32,
                                group_size=group_size,
                                passes=passes,
                                alphas=alphas,
                                bf16_scales=bf16_scales,
                                chunk_rows=chunk_rows,
                                h_blocks=h_blocks,
                                gptq_damp=gptq_damp,
                                actorder=actorder,
                                cd_iters=cd_iters,
                            )

                sqnr, rel_l2, worst_row = _verify_and_eval_hint4l(
                    rot_f32,
                    codes,
                    msc,
                    sc,
                    q_enc,
                    group_size,
                    lut,
                    kind == "expert_3d",
                    verify,
                    chunk_rows,
                    k,
                    mbi=mbi,
                    biases=biases,
                )

                w_key = hint_spec.stored_weight_key(k)
                stem = w_key[: -len(".weight")]
                s_key = f"{stem}.scales"
                if emit_as_hint8:
                    q_emit = np.ascontiguousarray(q_enc, dtype=np.int8)
                    sc_emit = (
                        np.ascontiguousarray(sc.reshape(-1), dtype=np.float32)
                        if (kind != "expert_3d" and sh[-1] == 256)
                        else np.ascontiguousarray(sc, dtype=np.float32)
                    )
                    out_entries.append((w_key, "I8", list(q_emit.shape), q_emit.tobytes()))
                    out_entries.append((s_key, "F32", list(sc_emit.shape), sc_emit.tobytes()))
                    shard_wm[w_key] = out_fname
                    shard_wm[s_key] = out_fname
                    shard_counts["trunk_hint8"] += 1
                    out_bytes = q_emit.nbytes + sc_emit.nbytes
                else:
                    m_key = f"{stem}.mscales"
                    out_entries.append((w_key, "U8", list(codes.shape), codes.tobytes()))
                    out_entries.append((m_key, m_dtype_str, list(msc.shape), msc.tobytes()))
                    shard_wm[w_key] = out_fname
                    shard_wm[m_key] = out_fname
                    out_bytes = codes.nbytes + msc.nbytes + sc.nbytes
                    if mbi is not None:
                        b_key = f"{stem}.mbiases"
                        out_entries.append((b_key, "U32", list(mbi.shape), mbi.tobytes()))
                        shard_wm[b_key] = out_fname
                        out_bytes += mbi.nbytes
                    out_entries.append((s_key, "F32", list(sc.shape), sc.tobytes()))
                    shard_wm[s_key] = out_fname
                    shard_counts["expert_hint4l" if kind.startswith("expert") else "trunk_hint4l"] += 1

            shard_report_tensors.append(
                {
                    "name": k,
                    "kind": kind,
                    "format": fmt,
                    "shape": sh,
                    "src_bytes": o1 - o0,
                    "dst_bytes": out_bytes,
                    "sqnr_db": round(sqnr, 3),
                    "rel_l2": round(rel_l2, 6),
                    "worst_row_rel_l2": round(worst_row, 6),
                    "gptq": bool(h_blocks is not None and not use_yaqa),
                    "hessian": h_rec if not use_yaqa else None,
                    "rounding": (
                        ("yaqa" if sketch.use == "yaqa" else "gptq") if (fmt.startswith("hint4l") and use_yaqa)
                        else ("gptq" if h_blocks is not None else "rtn")
                    ),
                }
            )
        del mm

    write_safetensors(dst_file, out_entries)
    dsz = dst_file.stat().st_size
    msg = f"[{s_idx}/{total_shards}] converted {fname} -> {dsz / 1e9:.2f} GB ({dsz / 1e6:.2f} MB)"
    return s_idx, fname, src_bytes, dsz, shard_wm, shard_counts, shard_report_tensors, msg


def hessian_policy_summary(tensors: List[Dict[str, Any]], hessians: Optional[Path], shared_bank_hessian: bool,
                           min_expert_tokens: Optional[int], expert_h_shrink: bool,
                           rtn_without_hessian: str = "none") -> Dict[str, Any]:
    """hint4l_report.json's Hessian section: the settings and, over the expert banks, which H each took and the
    fallbacks (each bank's own record is in its tensor entry). rtn_without_hessian_rule is recorded on a --hessians
    build only, where it decides which tensors may round without a Hessian; an RTN build (--no-hessians) or a sketch
    build never applies it."""
    banks = [t for t in tensors if t.get("kind") == "expert_3d" and t.get("hessian")]
    out: Dict[str, Any] = {
        "hessians": str(hessians) if hessians is not None else None,
        "hessian_source": hessian_source(hessians),
        "default": "per-expert",
        "shared_bank_hessian": shared_bank_hessian,
        "min_expert_tokens": "K (the projection's input width)" if min_expert_tokens is None else int(min_expert_tokens),
        "expert_h_shrink": expert_h_shrink,
    }
    if hessians is not None:
        out["rtn_without_hessian_rule"] = rtn_without_hessian
    out.update({
        "rtn_without_hessian": [t["name"] for t in tensors if (t.get("hessian") or {}).get("rtn")],
        "banks": {src: sum(1 for t in banks if t["hessian"]["source"] == src)
                  for src in sorted({t["hessian"]["source"] for t in banks})},
        "fallback_total": sum(int(t["hessian"].get("fallback", 0)) for t in banks),
    })
    return out


def hessian_source(hessians: Optional[Path]) -> Optional[Dict[str, Any]]:
    """Where the H1 came from, from the collector's meta.json beside --hessians (collect_h1.py writes <dir>/meta.json
    and <dir>/h1/): its sha256, the forward, the calibration data and the collector's commit. None without
    --hessians; a --hessians dir without a meta.json is refused (a pack must name its Hessians' source)."""
    if hessians is None:
        return None
    hp = Path(hessians)
    meta = next((m for m in ((hp.parent / "meta.json", hp / "meta.json") if hp.is_dir() else (hp.parent / "meta.json",))
                 if m.is_file()), None)
    if meta is None:
        raise ValueError(f"{hessians}: no collector meta.json beside or in it. Refused: the pack could not name the "
                         "Hessians' source (forward, calibration, collector commit)")
    import hashlib
    raw = meta.read_bytes()
    m = json.loads(raw)
    return {"meta": str(meta), "meta_sha256": hashlib.sha256(raw).hexdigest(),
            "forward": m.get("forward", "e2e"), "calib": m.get("calib"), "tokens_sha256": m.get("tokens_sha256"),
            "sequences": m.get("sequences"), "ctx": m.get("ctx"), "collector_commit": m.get("tool_commit"),
            "model_config_sha256": m.get("model_config_sha256"), "sequence_range": m.get("sequence_range"),
            "split": m.get("split"), "files_hashed": "files" in m}


def hint8_rounding_summary(tensors: List[Dict[str, Any]], hessians: Optional[Path], mode: str,
                           gpu: bool = False) -> Dict[str, Any]:
    """The pack marker's record of how the HINT8 tensors were rounded: "gptq" when every HINT8 tensor took GPTQ,
    "rtn" when none did, "gptq+rtn" otherwise; the tensors left at RTN (no Hessian) are named by their source names
    (a stacked bank without `.weight`; hint_spec.stored_weight_key gives the stored key)."""
    h8 = [t for t in tensors if t.get("format") == "hint8"]
    g = [t["name"] for t in h8 if t.get("rounding") == "gptq"]
    r = [t["name"] for t in h8 if t.get("rounding") != "gptq"]
    return {
        "rounding": ("gptq" if g and not r else ("rtn" if not g else "gptq+rtn")),
        "mode": mode,
        "hessians": str(hessians) if hessians is not None else None,
        "hessian_source": hessian_source(hessians),
        "gptq": len(g),
        "rtn": len(r),
        "rtn_tensors": r,
        "grid": "symmetric int8 -127..127 under the F scales (s = max(a / 127, 1e-20)); GPTQ act-order one column at a time "
                "(descending H diagonal) with lazy batches of 16 columns",
        "gptq_sweep": HINT8_GPTQ_SWEEP_GPU if gpu else HINT8_GPTQ_SWEEP_CPU,
    }


# Where HINT8 GPTQ ran (hint8_rounding_summary's gptq_sweep): before quantize/hint8-gptq-gpu every HINT8 GPTQ sweep ran
# on the CPU in float64, with --gpu or not, and the marker had no such field.
HINT8_GPTQ_SWEEP_CPU = "cpu: float64 sweep (block_lut.gptq_hint8_rows)"
HINT8_GPTQ_SWEEP_GPU = ("gpu: float32 sweep on MLX Metal (gpu_lut.gptq_hint8_rows_gpu; stacked experts on the cpu), "
                        "the factor of H^-1 on the gpu in float32 (gpu_lut.hint8_gptq_plan_gpu)")


def _tool_commit() -> str:
    """This tree's commit (+ "-dirty" if tools/quantize has changes), for the pack marker; else TOOL_COMMIT."""
    import subprocess

    here = str(Path(__file__).resolve().parent)
    try:
        sha = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", here, "status", "--porcelain", "--untracked-files=no", "--", "."],
                               capture_output=True, text=True, check=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        # an installed copy without .git (a box folder rsynced from a commit) carries the commit in TOOL_COMMIT
        p = Path(here) / "TOOL_COMMIT"
        return p.read_text().strip() if p.exists() else "unknown"


# The HINT8 scale rule this tool writes on the CPU and the GPU alike (docs/formats/hint8.md, "Quantization (F)"). Older
# --gpu packs recorded "gpu": true with a x f32(1/127) scales and no such field; this one tells the two apart.
HINT8_SCALE_RULE = "s = max(a / 127, f32(1e-20)), correctly rounded f32 division (standard 2.2 rule 4)"

# The standard layout name of each --trunk-format / --expert-format value (README.md, the format table); the marker
# records it beside the format. A format without a standard name (g16b, g16-m6) and raw record None.
FORMAT_LAYOUTS = {
    "hint8": "I8-H256-B256F",
    "hint4l-g16": "L4G16-H256-B256F",
    "hint4l-g32": "L4G32-H256-B256F",
    "hint4l-g16-m8": "L4G16M8-H256-B256F",
    "hint4l-g8": "L4G8-H256-B256F",
}


def rotated_f32(raw: bytes | memoryview, dt: str, sh: List[int], kind: str, use_gpu: bool) -> np.ndarray:
    """A 16-bit source tensor as f32, H256-rotated per row: the one owner, for convert and yaqa_sketch.py group."""
    w_f32 = raw_to_f32(raw, dt, sh)
    if use_gpu:
        return rotate_h256_gpu(w_f32)
    return rotate_h256_f32(w_f32.reshape(-1, sh[-1])).reshape(sh) if kind == "expert_3d" else rotate_h256_f32(w_f32)


def read_rotated(src_root: Path, wm: Dict[str, str], k: str, kind: str, use_gpu: bool) -> np.ndarray:
    """Tensor k of a (sharded) source, rotated as convert rotates it."""
    hdr, base = read_safetensors_header(src_root / wm[k])
    meta = hdr[k]
    o0, o1 = meta["data_offsets"]
    if meta["dtype"] not in ("BF16", "F16", "F32"):
        raise RuntimeError(f"{k} is {meta['dtype']}: quantize from the 16-bit checkpoint")
    with (src_root / wm[k]).open("rb") as fp:
        mm = np.memmap(fp, dtype=np.uint8, mode="r")
        out = rotated_f32(memoryview(mm)[base + o0 : base + o1], meta["dtype"], meta["shape"], kind, use_gpu)
        del mm
    return out


def with_parser_defaults(args: argparse.Namespace) -> argparse.Namespace:
    """args over build_parser()'s defaults. The parser is the one owner of every default: a caller's Namespace that
    leaves a field out (the oracle, yaqa_sketch.py, a test) takes the command line's default for it, never a second
    fallback written here. A field the caller gives, None included, is kept as given."""
    return argparse.Namespace(**{**vars(build_parser().parse_args([])), **vars(args)})


def round_settings(args: argparse.Namespace, in_memory_sketch: bool = False
                   ) -> Tuple[int, Tuple[float, ...], float, bool, Optional[int]]:
    """(passes, alphas, gptq_damp, actorder, cd_iters) from convert's arguments: the one owner, for convert and for
    yaqa_sketch.py group (the grouped chain rounds banks ahead of convert with the same settings). cd_iters is None
    under --sweep-only (GPTAQ's switch: the GPTQ sweep's own codes and scales, no coordinate descent and no scale
    refit after it). --sweep-only is refused with an explicit --cd-iters, and with any sketch rounding (--rounding
    yaqa, --sketch <dir>, or convert's in-memory sketch store: in_memory_sketch): the sketch rounder,
    yaqa_round_bank, has no sweep-only form. A field args leaves out takes build_parser()'s default."""
    a = with_parser_defaults(args)
    passes = 1 if a.fast else 2
    alphas: Tuple[float, ...] = (1.0,) if a.fast else (0.90, 1.0, 1.10)
    if bool(a.sweep_only):
        if a.cd_iters is not None:
            raise ValueError("--sweep-only and --cd-iters together: the sweep-only switch runs no coordinate descent")
        if a.rounding == "yaqa":
            raise ValueError("--sweep-only with --rounding yaqa: the switch is GPTQ's (GPTAQ mode); refused")
        if a.sketch is not None or in_memory_sketch:
            raise ValueError("--sweep-only with a sketch (--sketch or an in-memory sketch store): the sketch rounder "
                             "(yaqa_round_bank) has no sweep-only form; refused")
        cd_iters: Optional[int] = None
    else:
        cd_iters = 2 if a.cd_iters is None else int(a.cd_iters)
    return passes, alphas, float(a.gptq_damp), not bool(a.no_actorder), cd_iters


def post_sweep_record(cd_iters: Optional[int]) -> str:
    """The marker's and the report's words for what runs after the GPTQ sweep."""
    if cd_iters is None:
        return "none: the sweep's own codes and scales (--sweep-only)"
    if cd_iters == 0:
        return "the H-weighted outer-scale refit"
    return f"{cd_iters} rounds of coordinate descent, each followed by the H-weighted outer-scale refit"


def convert_settings(args: argparse.Namespace, in_memory_sketch: bool = False) -> Dict[str, Any]:
    """convert's settings from its arguments: the one owner. convert reads every setting from here, and
    tests/standard_recipe_test.py checks a bare command line against the standard recipe through it. It reads no file.

    A rounding run needs one Hessian source: --hessians <dir> (the standard recipe), a sketch (--sketch <dir>,
    --rounding yaqa, or convert's in-memory sketch store: in_memory_sketch), or the explicit RTN opt-in --no-hessians
    (experimental). With none of them the run is refused by name; --no-hessians with a Hessian source is refused too.
    --dry-run rounds nothing and needs no source.

    A field args leaves out takes build_parser()'s default (with_parser_defaults), so a Namespace with only --src,
    --dst and --hessians resolves exactly as the bare command line does."""
    a = with_parser_defaults(args)
    passes, alphas, gptq_damp, actorder, cd_iters = round_settings(a, in_memory_sketch=in_memory_sketch)
    rounding = a.rounding
    hint8_rounding = a.hint8_rounding
    if hint8_rounding not in ("gptq", "rtn"):
        raise ValueError(f"--hint8-rounding {hint8_rounding!r}: gptq or rtn")
    if rounding not in ("gptq", "yaqa"):
        raise ValueError(f"--rounding {rounding!r}: gptq or yaqa")
    hessians = a.hessians
    no_hessians = bool(a.no_hessians)
    sketch_path = a.sketch
    sketch_use = "yaqa" if rounding == "yaqa" else ("h1" if (sketch_path is not None or in_memory_sketch) else None)
    if no_hessians and (hessians is not None or sketch_use is not None):
        raise ValueError("--no-hessians (RTN, experimental) with a Hessian source (--hessians, --sketch or --rounding "
                         "yaqa). Refused: give one")
    if hessians is None and sketch_use is None and not no_hessians and not bool(a.dry_run):
        raise ValueError("no Hessian source. Refused: the standard recipe rounds by GPTQ on collect_h1.py's Hessians: "
                         "give --hessians <collect_h1.py --out>/h1, or --no-hessians to round RTN (experimental)")
    workers = max(1, int(a.workers))
    if bool(a.gpu) and workers > 1:
        raise ValueError(f"--workers {workers} with --gpu: the GPU rounds the shards one at a time in one process. "
                         f"Refused: give --no-gpu to run {workers} CPU shard workers, or leave --workers at 1")
    return {
        "src": a.src,
        "dst": a.dst,
        "dry_run": bool(a.dry_run),
        "pack_name": a.pack_name,
        "trunk_format": a.trunk_format,
        "expert_format": a.expert_format,
        "include_vision": bool(a.include_vision),
        "include": a.include,
        "exclude": a.exclude,
        "chunk_rows": int(a.chunk_rows),
        "passes": passes,
        "alphas": alphas,
        "gptq_damp": gptq_damp,
        "actorder": actorder,
        "cd_iters": cd_iters,
        "post_sweep": post_sweep_record(cd_iters),
        "workers": workers,
        "mixed_hint8_layers": _parse_layer_set(a.mixed_hint8_layers),
        "emit_as_hint8": bool(a.emit_as_hint8),
        "bf16_scales": bool(a.bf16_scales),
        "gpu": bool(a.gpu),
        "verify": bool(a.verify),
        "lut_npy": a.lut_npy,
        "rounding": rounding,
        "hint8_rounding": hint8_rounding,
        "hessians": hessians,
        "no_hessians": no_hessians,
        # the marker's and the report's "rounding": RTN when no Hessian source rounds anything
        "rounding_record": rounding if (sketch_use is not None or hessians is not None) else "rtn",
        "sketch_path": sketch_path,
        "sketch_use": sketch_use,
        "sketch_truncated_ok": bool(a.sketch_truncated_ok),
        "yaqa_row_block": int(a.yaqa_row_block),
        "yaqa_damp_out": a.yaqa_damp_out,
        "yaqa_paper": yaqa_paper_of(a),
        "shared_bank_hessian": bool(a.shared_bank_hessian),
        "min_expert_tokens": a.min_expert_tokens,
        "expert_h_shrink": bool(a.expert_h_shrink),
        "rtn_without_hessian": a.rtn_without_hessian,
    }


def hint4l_group_lut(fmt: str, lut_npy: Optional[Path]) -> Tuple[int, np.ndarray, str]:
    """(group size, LUT, selector dtype) of a HINT4 format: the one owner, for convert and yaqa_sketch.py group."""
    if fmt in ("hint4l-g16-m6", "hint4l-g16-m8"):
        if lut_npy is None:
            raise ValueError(f"--lut-npy is required for {fmt}")
        lut = load_m8_lut(lut_npy) if fmt == "hint4l-g16-m8" else np.load(lut_npy).astype(np.int8)
        return 16, lut, "U8"
    group_size = 8 if fmt == "hint4l-g8" else (16 if fmt == "hint4l-g16" else 32)
    return group_size, default_lut_for_group(group_size), ("U32" if group_size == 32 else "U64")


def yaqa_round_bank(rot_f32: np.ndarray, sketch: Any, bank: str, k: str, kind: str, use_gpu: bool, group_size: int,
                    lut: np.ndarray, gptq_damp: float, yaqa_damp_out: Optional[float], bf16_scales: bool,
                    actorder: bool, alphas: Tuple[float, ...], cd_iters: int, yaqa_row_block: int,
                    paper: Optional[Dict[str, Any]] = None):
    """One expert bank rounded from a sketch store (use "yaqa": YAQA; "h1": GPTQ on the sketch's H1): (codes, msc, sc,
    q_enc). The one owner of this call, for convert's sketch branch and for yaqa_sketch.py group.

    paper: None (turbonax mode, the default) or {"input_block": 16 or 1} (--yaqa-mode paper: formats/yaqa_paper.py,
    YAQA as the official code runs it; use "yaqa" only, the h1 arm stays GPTQ). A split store (yaqa.GATE_UP_HALVES)
    rounds a gate_up bank as its two halves, each with its own factors, and stacks their rows; paper mode needs it."""
    halves = sketch.halves(bank) if hasattr(sketch, "halves") else None
    if halves is not None:
        if kind != "expert_3d":
            raise ValueError(f"{k}: a split gate_up store covers stacked banks only")
        I_ = rot_f32.shape[-2] // 2
        outs = [yaqa_round_bank(np.ascontiguousarray(rot_f32[:, j * I_:(j + 1) * I_, :]), sketch, hb, f"{k}#{hb.rsplit('#', 1)[1]}",
                                kind, use_gpu, group_size, lut, gptq_damp, yaqa_damp_out, bf16_scales, actorder, alphas,
                                cd_iters, yaqa_row_block, paper=paper) for j, hb in enumerate(halves)]
        return tuple(np.ascontiguousarray(np.concatenate([o[i] for o in outs], axis=1)) for i in range(4))
    if paper is not None and sketch.use == "yaqa":
        if bank.endswith("gate_up_proj"):
            raise ValueError(f"{k}: --yaqa-mode paper rounds gate and up as two linears (the official code's form): it "
                             "needs a split gate_up sketch (yaqa_sketch.py --gate-up split)")
        if kind != "expert_3d":
            raise ValueError(f"{k}: a 2-D expert tensor under a sketch (the sketches cover stacked banks)")
        from formats.yaqa_paper import PAPER_DAMP, round_paper_bank  # checked present by yaqa_paper_of
        print(f"  [yaqa] {k} {list(rot_f32.shape)} paper mode: input block {paper['input_block']}, output block 1, "
              f"natural order, damping {PAPER_DAMP} x mean diagonal (added until the Cholesky factor exists), scales "
              f"fixed before the sweep, no refinement, rht input; cpu float64", flush=True)
        return round_paper_bank(
            rot_f32, lambda e, _b=bank: sketch.factors(_b, e), group_size=group_size, lut=lut,
            input_block=int(paper["input_block"]), damp=PAPER_DAMP, bf16_outer=bf16_scales, alphas=alphas,
            log=lambda m_, _k=k: print(f"  [yaqa] {_k}{m_}", flush=True),
        )
    yaqa_kw = dict(
        group_size=group_size, lut=lut, damp=gptq_damp, damp_out=yaqa_damp_out,
        bf16_outer=bf16_scales, actorder=actorder,
        alphas=alphas if len(alphas) > 1 else (0.82, 0.88, 0.94, 1.00, 1.06, 1.12),
        cd_iters=cd_iters, row_block=yaqa_row_block,
    )
    sh = list(rot_f32.shape)
    # a full K x K input factor rounds on the CPU in float64: the GPU kernels take 256-blocks, as for GPTQ's full-H path
    full_in = getattr(sketch, "input_factor", "blocks256") == "full"
    on_gpu = use_gpu and not full_in
    print(f"  [yaqa] {k} {sh} sketch {sketch.meta.get('kind')} ({sketch.use}), input factor "
          f"{getattr(sketch, 'input_factor', 'blocks256')}, row block {yaqa_row_block}"
          f"{' gpu' if on_gpu else (' cpu (full K x K: the GPU kernels take 256-blocks)' if use_gpu else ' cpu')}", flush=True)
    if kind == "expert_3d" and on_gpu:
        hin_b, out_kw = sketch.bank_factors(bank)
        out_kw = out_kw or {}
        out = pack_lut_moe_yaqa_gpu(
            rot_f32, hin_b, out_kw.get("H_out"), H_out_lowrank=out_kw.get("H_out_lowrank"),
            log=lambda m_, _k=k: print(f"  [yaqa] {_k}{m_}", flush=True), **yaqa_kw,
        )
        del hin_b, out_kw
        return out
    if kind == "expert_3d":
        return pack_lut_moe_yaqa(
            rot_f32, lambda e, _b=bank: sketch.factors(_b, e),
            log=lambda m_, _k=k: print(f"  [yaqa] {_k}{m_}", flush=True), **yaqa_kw,
        )
    # a 2-D expert tensor: the sketches hold stacked [E, N, K] banks only (check_bank wants E = 1 here and refuses
    # them first; this states it rather than reading expert 0's factors)
    raise ValueError(f"{k}: a 2-D expert tensor under a sketch (the sketches cover stacked banks)")


def chain_args(src: Path, dst: Path, use: str, gpu: bool = True, row_block: int = 64,
               paper: Optional[Dict[str, Any]] = None) -> argparse.Namespace:
    """The YAQA chain's quantize settings for its two arms (use "yaqa": YAQA-B; "h1": GPTQ on the per-expert H1): the
    one owner, for yaqa_sketch.py run, group (the banks rounded ahead and saved) and pack (convert with the saved
    codes). row_block: YAQA's output-side block (64 the default; 1 the paper's g_x = 1, an option until measured).
    paper: None (turbonax mode) or {"input_block": ...} (--yaqa-mode paper)."""
    return build_parser().parse_args(
        ["--src", str(src), "--dst", str(dst), "--trunk-format", "hint8", "--expert-format", "hint4l-g16",
         "--rounding", "yaqa" if use == "yaqa" else "gptq", "--gptq-damp", "0.01", "--cd-iters", "2", "--verify",
         "--yaqa-row-block", str(int(row_block))]
        + (["--yaqa-mode", "paper", "--yaqa-input-block", str(int(paper["input_block"]))] if paper is not None else [])
        + (["--gpu"] if gpu else ["--no-gpu"]))  # --gpu is on by default: the CPU arm names --no-gpu


YAQA_MODES = ("turbonax", "paper")


def yaqa_paper_of(args: argparse.Namespace) -> Optional[Dict[str, Any]]:
    """--yaqa-mode, --yaqa-input-block and --yaqa-rht as the rounder's paper settings (None: turbonax mode), the one
    owner. --yaqa-rht both is offline only (formats/yaqa_paper.round_paper): a pack has no output rotation. A field
    args leaves out takes build_parser()'s default."""
    a = with_parser_defaults(args)
    mode, ib, rht = a.yaqa_mode, a.yaqa_input_block, a.yaqa_rht
    if mode not in YAQA_MODES:
        raise ValueError(f"--yaqa-mode {mode!r}: one of {YAQA_MODES}")
    if rht == "both":
        raise ValueError("--yaqa-rht both is offline only (formats/yaqa_paper.round_paper): a HINT4 pack has no "
                         "output rotation and its input rotation is H256, so no pack can hold it")
    if mode == "turbonax":
        if ib is not None:
            raise ValueError("--yaqa-input-block is a paper-mode setting (--yaqa-mode paper)")
        return None
    try:
        import formats.yaqa_paper  # noqa: F401
    except ImportError:
        raise ValueError("--yaqa-mode paper needs formats/yaqa_paper.py, which this repository does not include")
    return {"input_block": 16 if ib is None else int(ib), "rht": "input"}


def save_group_codes(src: Path, store: Any, shapes: Dict[str, Tuple[int, int, int]], dst: Path, gname: str,
                     layers: List[int], gpu: bool = True, log=print, row_block: int = 64,
                     paper: Optional[Dict[str, Any]] = None) -> Dict[str, Dict[str, Any]]:
    """The grouped chain's rounding of one group's banks for one arm (store.use), ahead of convert: each bank read and
    rotated as convert does (read_rotated), rounded by yaqa_round_bank with chain_args' settings, its unpack round trip
    checked (_verify_and_eval_hint4l, verify on), and saved as dst/<bank>.npz (codes, msc, sc; .partial, renamed);
    then dst/meta-<gname>.json. formats.yaqa.CodesStore reads them back for convert. shapes: the pack's (fused) banks;
    a split store's halves are found by store.halves."""
    qa = chain_args(src, dst, store.use, gpu=gpu, row_block=row_block, paper=paper)
    paper = yaqa_paper_of(qa)
    _passes, alphas, gptq_damp, actorder, cd_iters = round_settings(qa)
    group_size, lut, _ = hint4l_group_lut(qa.expert_format, qa.lut_npy)
    src_root, _shards, wm, _ = discover_shards(src)
    dst.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, Dict[str, Any]] = {}
    for b, (E_, N_, K_) in shapes.items():
        if (dst / f"{b}.npz").exists():
            raise FileExistsError(f"{dst / (b + '.npz')}: never overwritten")
        t1 = time.perf_counter()
        store.check_bank(b, E_, N_, K_)
        rot = read_rotated(src_root, wm, b, "expert_3d", qa.gpu)
        codes, msc, sc, q_enc = yaqa_round_bank(rot, store, b, b, "expert_3d", qa.gpu, group_size, lut, gptq_damp,
                                                qa.yaqa_damp_out, qa.bf16_scales, actorder, alphas, cd_iters, qa.yaqa_row_block,
                                                paper=paper)
        sqnr, rel, worst = _verify_and_eval_hint4l(rot, codes, msc, sc, q_enc, group_size, lut, True, True, qa.chunk_rows, b)
        part = dst / f"{b}.partial.npz"
        np.savez(part, codes=codes, msc=msc, sc=sc)
        part.rename(dst / f"{b}.npz")
        saved[b] = {"E": E_, "N": N_, "K": K_, "sqnr_db": round(sqnr, 3), "rel_l2": round(rel, 6),
                    "worst_row_rel_l2": round(worst, 6), "seconds": round(time.perf_counter() - t1, 1)}
        log(f"  {store.use} {b}: saved (round trip ok, SQNR {sqnr:.2f} dB, rel L2 {rel:.4f}, {saved[b]['seconds']} s)")
        del rot, codes, msc, sc, q_enc
    sk = store.describe()
    (dst / f"meta-{gname}.json").write_text(json.dumps({
        "use": store.use, "kind": sk.get("kind"), "group": gname, "layers": layers, "banks": saved, "sketch": sk,
        "model_config_sha256": store.meta.get("model_config_sha256"), "model_index_sha256": store.meta.get("model_index_sha256"),
        "settings": {"rounding": qa.rounding, "expert_format": qa.expert_format, "gptq_damp": gptq_damp, "cd_iters": cd_iters,
                     "actorder": actorder, "alphas": list(alphas), "row_block": qa.yaqa_row_block,
                     "input_factor": getattr(store, "input_factor", "blocks256"),
                     "gate_up": store.gate_up_form() if hasattr(store, "gate_up_form") else "fused",
                     "yaqa_mode": "paper" if (paper is not None and store.use == "yaqa") else "turbonax",
                     "paper": paper if (paper is not None and store.use == "yaqa") else None,
                     "gpu": bool(qa.gpu and getattr(store, "input_factor", "blocks256") != "full"
                                 and not (paper is not None and store.use == "yaqa"))}},
        indent=1, default=str) + "\n")
    return saved


def convert(args: argparse.Namespace, sketch_store: Optional[SketchStore] = None) -> Dict[str, Any]:
    """sketch_store: an in-memory SketchStore (yaqa_sketch.py run) instead of --sketch <dir>; its use must match
    --rounding (yaqa: "yaqa", gptq: "h1"), and the shards then run in this process."""
    t0 = time.perf_counter()
    # every setting from its one owner, before any file is read (a run with no Hessian source stops here); below this
    # line convert reads its settings from st only, never from args
    st = convert_settings(args, in_memory_sketch=sketch_store is not None)
    del args
    src, dst, hessians = st["src"], st["dst"], st["hessians"]
    expert_format, trunk_format = st["expert_format"], st["trunk_format"]
    include_vision, include_pats, exclude_pats = st["include_vision"], st["include"], st["exclude"]
    bf16_scales, chunk_rows, verify = st["bf16_scales"], st["chunk_rows"], st["verify"]
    src_root, shards, wm, is_sharded = discover_shards(src)
    by_file: Dict[str, List[str]] = {f: [] for f in shards}
    for k, fname in wm.items():
        by_file.setdefault(fname, []).append(k)

    includes = [re.compile(p) for p in include_pats] if include_pats else None
    excludes = [re.compile(p) for p in exclude_pats] if exclude_pats else None
    passes, alphas, gptq_damp, actorder, cd_iters = st["passes"], st["alphas"], st["gptq_damp"], st["actorder"], st["cd_iters"]
    workers = st["workers"]
    mixed_hint8_layers = st["mixed_hint8_layers"]
    emit_as_hint8 = st["emit_as_hint8"]
    use_gpu = st["gpu"]
    lut_npy = st["lut_npy"]
    rounding = st["rounding"]
    sketch_path = st["sketch_path"]
    yaqa_row_block = st["yaqa_row_block"]
    yaqa_damp_out = st["yaqa_damp_out"]
    yaqa_paper = st["yaqa_paper"]
    yaqa_info: Optional[Dict[str, Any]] = None
    shared_bank_hessian = st["shared_bank_hessian"]
    min_expert_tokens = st["min_expert_tokens"]
    expert_h_shrink = st["expert_h_shrink"]
    hint8_rounding = st["hint8_rounding"]
    rtn_without_hessian = st["rtn_without_hessian"]
    hessian_source(hessians)  # refuses a Hessian dir that cannot name its source, before any rounding
    sketch_use = st["sketch_use"]
    sketch_truncated_ok = st["sketch_truncated_ok"]
    if sketch_store is not None:
        if sketch_path is not None:
            raise ValueError("an in-memory sketch and --sketch <dir> are two Hessian sources; give one")
        if sketch_store.use != sketch_use:
            raise ValueError(f"the in-memory sketch is use={sketch_store.use!r}, --rounding {rounding} needs {sketch_use!r}")
        workers = 1
    # the rounder's H_O damping: the store's eps bound is checked at it (SketchStore rescales the stored eps)
    sketch_damp_out = float(gptq_damp if yaqa_damp_out is None else yaqa_damp_out)
    if sketch_use is not None:
        # A sketch-rounded pack holds conforming schema v1 tensors only: every option that breaks a rule is refused.
        refusals = []
        if sketch_path is None and sketch_store is None:
            refusals.append("--rounding yaqa needs --sketch <dir> (yaqa_sketch.py's output)")
        if hessians is not None:
            refusals.append("--hessians and --sketch are two Hessian sources; give one")
        if emit_as_hint8:
            refusals.append("--emit-as-hint8 (rule 14)")
        if mixed_hint8_layers:
            refusals.append("--mixed-hint8-layers (rule 13: the marker does not record the layers)")
        if expert_format not in YAQA_FORMATS:
            refusals.append(f"--expert-format {expert_format} (a sketch rounds {', '.join(YAQA_FORMATS)})")
        if trunk_format not in ("hint8", "raw"):
            refusals.append(f"--trunk-format {trunk_format} (the sketches cover the expert tensors only)")
        if refusals:
            raise ValueError("refused: " + "; ".join(refusals))
        yaqa_info = {
            "sketch": (sketch_store if sketch_store is not None else SketchStore(
                sketch_path, use=sketch_use, damp_out=sketch_damp_out, src=src_root, allow_truncated=sketch_truncated_ok)).describe(),
            "row_block": (1 if yaqa_paper is not None else yaqa_row_block) if sketch_use == "yaqa" else None,
            "yaqa_mode": ("paper" if yaqa_paper is not None else "turbonax") if sketch_use == "yaqa" else None,
            "paper": yaqa_paper if sketch_use == "yaqa" else None,
            "damp_in": gptq_damp,
            "damp_out": (gptq_damp if yaqa_damp_out is None else float(yaqa_damp_out)) if sketch_use == "yaqa" else None,
            "cd_iters": cd_iters,
            "actorder": actorder,
            "gpu": use_gpu,
        }
        sk_ = yaqa_info["sketch"]
        if yaqa_paper is not None and sketch_use == "yaqa" and "settings" not in sk_ and sk_.get("gate_up") != "split":
            raise ValueError("refused: --yaqa-mode paper rounds gate and up as two linears; the sketch is "
                             f"{sk_.get('gate_up')} (yaqa_sketch.py --gate-up split)")
    npz_cache: Optional[Dict[str, np.ndarray]] = None
    if hessians is not None and hessians.is_file() and hessians.suffix == ".npz":
        loaded = np.load(hessians)
        npz_cache = {k: loaded[k] for k in loaded.files}

    if st["dry_run"]:
        proj_src_bytes = 0
        proj_dst_bytes = 0
        counts: Dict[str, int] = {"expert_hint4l": 0, "trunk_hint8": 0, "trunk_hint4l": 0, "skip": 0}
        for fname in shards:
            hdr, _ = read_safetensors_header(src_root / fname)
            for k in sorted(by_file[fname]):
                meta = hdr[k]
                dt, sh = meta["dtype"], meta["shape"]
                o0, o1 = meta["data_offsets"]
                nbytes = o1 - o0
                proj_src_bytes += nbytes
                kind = classify_tensor(k, sh, include_vision, includes, excludes)
                if kind is None:
                    proj_dst_bytes += nbytes
                    counts["skip"] += 1
                    continue
                fmt = expert_format if kind.startswith("expert") else trunk_format
                if kind.startswith("expert") and mixed_hint8_layers:
                    li_val = _layer_idx_of(k)
                    if li_val is not None and li_val in mixed_hint8_layers:
                        fmt = "hint8"
                if fmt == "raw":
                    proj_dst_bytes += nbytes
                    counts["skip"] += 1
                    continue
                if kind.startswith("expert"):
                    counts["expert_hint4l" if fmt.startswith("hint4l") else "trunk_hint8"] += 1
                else:
                    counts["trunk_hint8" if fmt == "hint8" else "trunk_hint4l"] += 1
                elems = int(np.prod(sh))
                est_bytes = int(elems * target_bpw(fmt, sh[-1]) / 8.0)
                proj_dst_bytes += est_bytes
                print(f"[dry-run] {k:<65} {kind:<9} {str(sh):<18} {dt} -> {fmt} (~{est_bytes / 1e6:.2f} MB)")
        print(
            f"\n[dry-run] counts={counts} | src={proj_src_bytes / 1e9:.3f} GB -> est_dst={proj_dst_bytes / 1e9:.3f} GB"
        )
        return {"counts": counts, "src_bytes": proj_src_bytes, "dst_bytes": proj_dst_bytes}

    if dst is None:
        raise ValueError("--dst is required unless --dry-run or --oracle is set")
    dst.mkdir(parents=True, exist_ok=True)

    new_wm: Dict[str, str] = {}
    report_tensors: List[Dict[str, Any]] = []
    counts = {"expert_hint4l": 0, "trunk_hint8": 0, "trunk_hint4l": 0, "skipped": 0}
    total_src_bytes = 0
    total_dst_bytes = 0

    tasks = [
        (
            s_idx,
            len(shards),
            fname,
            src_root / fname,
            dst / (fname if not src.is_file() else "model.safetensors"),
            sorted(by_file[fname]),
            expert_format,
            trunk_format,
            include_vision,
            include_pats,
            exclude_pats,
            passes,
            alphas,
            bf16_scales,
            hessians,
            chunk_rows,
            verify,
            gptq_damp,
            actorder,
            mixed_hint8_layers,
            cd_iters,
            emit_as_hint8,
            use_gpu,
            lut_npy,
            rounding,
            sketch_path,
            yaqa_row_block,
            yaqa_damp_out,
            sketch_use,
            sketch_damp_out,
            sketch_truncated_ok,
            sketch_store,
            shared_bank_hessian,
            min_expert_tokens,
            expert_h_shrink,
            yaqa_paper,
            hint8_rounding,
            rtn_without_hessian,
        )
        for s_idx, fname in enumerate(shards, 1)
    ]

    shard_results: List[Tuple[int, str, int, int, Dict[str, str], Dict[str, int], List[Dict[str, Any]], str]] = []
    if workers > 1 and len(tasks) > 1:
        ordered_tasks = sorted(tasks, key=lambda t: t[3].stat().st_size, reverse=True)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_convert_one_shard, *t) for t in ordered_tasks]
            for fut in as_completed(futs):
                res = fut.result()
                shard_results.append(res)
                print(res[7], flush=True)
        shard_results.sort(key=lambda r: r[0])
    else:
        for t in tasks:
            res = _convert_one_shard(*t)
            shard_results.append(res)
            print(res[7], flush=True)

    for _s_idx, _fname, s_bytes, d_bytes, shard_wm, shard_counts, shard_rep, _msg in shard_results:
        total_src_bytes += s_bytes
        total_dst_bytes += d_bytes
        new_wm.update(shard_wm)
        for ck, cv in shard_counts.items():
            counts[ck] += cv
        report_tensors.extend(shard_rep)







    if is_sharded:
        (dst / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {
                        "format": "hint8" if emit_as_hint8 else "hint4l",
                        "trunk_format": trunk_format,
                        "expert_format": expert_format,
                        "emit_as_hint8": emit_as_hint8,
                    },
                    "weight_map": new_wm,
                },
                indent=2,
            )
            + "\n"
        )

    cfg_path = src_root / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
        cfg["hint4l_quant"] = {
            "trunk_format": trunk_format,
            "expert_format": expert_format,
            "trunk_layout": FORMAT_LAYOUTS.get(trunk_format),
            "expert_layout": FORMAT_LAYOUTS.get(expert_format),
            "emit_as_hint8": emit_as_hint8,
            "hadamard": 256,
            "block_size": 256,
            "passes": passes,
            "alphas": list(alphas),
            "post_sweep": st["post_sweep"],
            "bf16_scales": bf16_scales,
            "gpu": use_gpu,
            "hint8_scale": HINT8_SCALE_RULE,
            "tool_commit": _tool_commit(),
            "counts": counts,
            "rounding": st["rounding_record"],
            "hint8_rounding": hint8_rounding_summary(report_tensors, hessians, hint8_rounding, gpu=use_gpu),
        }
        if st["pack_name"]:
            cfg["hint4l_quant"]["pack_name"] = st["pack_name"]
        if yaqa_info is not None:
            cfg["hint4l_quant"]["sketch_rounding"] = yaqa_info
        (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    for name in AUX_COPY_ITEMS:
        sp = src_root / name
        dp = dst / name
        if sp.is_symlink():
            if dp.exists() or dp.is_symlink():
                dp.unlink()
            shutil.copy2(sp, dp, follow_symlinks=False)
        elif sp.is_dir():
            if dp.exists():
                shutil.rmtree(dp)
            shutil.copytree(sp, dp)
        elif sp.exists():
            shutil.copy2(sp, dp)

    report = {
        "trunk_format": trunk_format,
        "expert_format": expert_format,
        "passes": passes,
        "alphas": list(alphas),
        "post_sweep": st["post_sweep"],
        "bf16_scales": bf16_scales,
        "gpu": use_gpu,
        "hint8_scale": HINT8_SCALE_RULE,
        "tool_commit": _tool_commit(),
        "counts": counts,
        "rounding": st["rounding_record"],
        "hint8_rounding": hint8_rounding_summary(report_tensors, hessians, hint8_rounding, gpu=use_gpu),
        "sketch_rounding": yaqa_info,
        "hessian_policy": hessian_policy_summary(
            report_tensors, hessians, shared_bank_hessian, min_expert_tokens, expert_h_shrink, rtn_without_hessian),
        "src_bytes": total_src_bytes,
        "dst_bytes": total_dst_bytes,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "tensors": report_tensors,
    }
    (dst / "hint4l_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def _f32_to_bf16_bytes(arr_f32: np.ndarray) -> bytes:
    u32 = np.asarray(arr_f32, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    u16 = ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)
    return u16.tobytes()


ORACLE_SHARDS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")


def oracle_checkpoint(src_dir: Path, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    """The oracle's synthetic 16-bit checkpoint, written into src_dir (which must exist): two BF16 shards
    (ORACLE_SHARDS), the index and a config.json. Shard 1: a trunk q_proj [64, 512], a K = 300 tensor (skipped), a norm
    and lm_head [128, 512]; shard 2: a stacked expert bank gate_up_proj [4, 32, 512] and a 2-D expert w1 [32, 512].
    Draws from rng in a fixed order; returns the f32 weights by tensor name (before the BF16 rounding). The one
    builder, for run_oracle and tests/standard_recipe_test.py."""
    w_q = rng.normal(0.0, 0.25, (64, 512)).astype(np.float32)
    w_lm = rng.normal(0.0, 0.20, (128, 512)).astype(np.float32)
    w_skip_k = rng.normal(0.0, 0.20, (32, 300)).astype(np.float32)  # K % 256 != 0 -> must skip
    w_norm = rng.normal(1.0, 0.05, (512,)).astype(np.float32)
    w_exp3d = rng.normal(0.0, 0.25, (4, 32, 512)).astype(np.float32)
    w_exp2d = rng.normal(0.0, 0.25, (32, 512)).astype(np.float32)
    shard1, shard2 = ORACLE_SHARDS
    by_shard = {
        shard1: [
            ("model.layers.0.self_attn.q_proj.weight", w_q),
            ("model.layers.0.mlp.bad_k_proj.weight", w_skip_k),
            ("model.layers.0.input_layernorm.weight", w_norm),
            ("lm_head.weight", w_lm),
        ],
        shard2: [
            ("model.layers.0.mlp.experts.gate_up_proj", w_exp3d),
            ("model.layers.0.block_sparse_moe.experts.0.w1.weight", w_exp2d),
        ],
    }
    for shard, tensors in by_shard.items():
        write_safetensors(src_dir / shard, [(n, "BF16", list(w.shape), _f32_to_bf16_bytes(w)) for n, w in tensors])
    wm = {n: shard for shard, tensors in by_shard.items() for n, _w in tensors}
    (src_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}, indent=2))
    (src_dir / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}, indent=2))
    return {n: w for tensors in by_shard.values() for n, w in tensors}


def run_oracle() -> int:
    """Self-contained 5-case safetensors end-to-end oracle test suite."""
    rng = np.random.default_rng(2026)

    with tempfile.TemporaryDirectory(prefix="hint4l_oracle_") as tmp:
        root = Path(tmp)
        src_dir = root / "src_bf16"
        src_dir.mkdir(parents=True)

        # Build synthetic sharded HF checkpoint across 2 shards
        ws = oracle_checkpoint(src_dir, rng)
        w_q = ws["model.layers.0.self_attn.q_proj.weight"]
        w_exp3d = ws["model.layers.0.mlp.experts.gate_up_proj"]
        shard1, shard2 = ORACLE_SHARDS

        def _read_tensor(sfile: Path, key: str) -> Tuple[str, List[int], bytes]:
            hdr, base = read_safetensors_header(sfile)
            m = hdr[key]
            o0, o1 = m["data_offsets"]
            with sfile.open("rb") as f:
                f.seek(base + o0)
                return m["dtype"], m["shape"], f.read(o1 - o0)

        # Cases 1-12 check the CPU rounders: each convert names gpu=False, since a field a Namespace leaves out takes
        # the command line's default (with_parser_defaults) and --gpu is on by default. Case 13 checks the GPU.
        # Case 1: Default hybrid (HINT8 trunk + HINT4L experts, 3-alpha + 2-pass)
        dst1 = root / "dst_hybrid"
        rep1 = convert(
            argparse.Namespace(
                src=src_dir, dst=dst1, trunk_format="hint8", expert_format="hint4l-g16",
                fast=False, bf16_scales=False, hessians=None, no_hessians=True, include_vision=False,
                include=None, exclude=None, chunk_rows=16, dry_run=False, verify=True, gpu=False,
            )
        )
        assert rep1["counts"] == {"expert_hint4l": 2, "trunk_hint8": 2, "trunk_hint4l": 0, "skipped": 2}, rep1["counts"]
        dt_q, sh_q, buf_q = _read_tensor(dst1 / shard1, "model.layers.0.self_attn.q_proj.weight")
        dt_qs, sh_qs, buf_qs = _read_tensor(dst1 / shard1, "model.layers.0.self_attn.q_proj.scales")
        assert dt_q == "I8" and dt_qs == "F32" and sh_qs == [2, 64]
        dt_skip, sh_skip, _ = _read_tensor(dst1 / shard1, "model.layers.0.mlp.bad_k_proj.weight")
        assert dt_skip == "BF16" and sh_skip == [32, 300]
        dt_e, sh_e, buf_e = _read_tensor(dst1 / shard2, "model.layers.0.mlp.experts.gate_up_proj.weight")
        dt_em, sh_em, buf_em = _read_tensor(dst1 / shard2, "model.layers.0.mlp.experts.gate_up_proj.mscales")
        dt_es, sh_es, buf_es = _read_tensor(dst1 / shard2, "model.layers.0.mlp.experts.gate_up_proj.scales")
        assert (dt_e, sh_e, dt_em, sh_em, dt_es, sh_es) == ("U8", [4, 32, 256], "U64", [4, 32, 2], "F32", [4, 32, 2])
        _, deq_e3d = unpack_lut_moe(
            np.frombuffer(buf_e, dtype=np.uint8).reshape(sh_e),
            np.frombuffer(buf_em, dtype=np.uint64).reshape(sh_em),
            np.frombuffer(buf_es, dtype=np.float32).reshape(sh_es),
            group_size=16,
        )
        rot_exp3d = rotate_h256_f32(raw_to_f32(_f32_to_bf16_bytes(w_exp3d), "BF16", [4, 32, 512]).reshape(-1, 512))
        sq_e3d, _, _ = eval_metrics(rot_exp3d.astype(np.float64), deq_e3d.reshape(-1, 512))
        sq_tr, _, _ = eval_metrics(
            rotate_h256_f32(raw_to_f32(_f32_to_bf16_bytes(w_q), "BF16", [64, 512])).astype(np.float64),
            dequantize_hint8(np.frombuffer(buf_q, dtype=np.int8).reshape(64, 512), np.frombuffer(buf_qs, dtype=np.float32).reshape(2, 64)),
        )
        assert sq_e3d > 23.0 and sq_tr > 42.5, f"Unexpected SQNR: e3d={sq_e3d}, trunk={sq_tr}"
        print(f"[oracle 1/5] Default Hybrid OK: trunk HINT8={sq_tr:.2f} dB, experts3d HINT4L={sq_e3d:.2f} dB")

        # Case 2: Experts-only (--trunk-format raw --expert-format hint4l-g32 --fast)
        dst2 = root / "dst_exp_only_g32"
        rep2 = convert(
            argparse.Namespace(
                src=src_dir, dst=dst2, trunk_format="raw", expert_format="hint4l-g32",
                fast=True, bf16_scales=False, hessians=None, no_hessians=True, include_vision=False,
                include=None, exclude=None, chunk_rows=1024, dry_run=False, verify=True, gpu=False,
            )
        )
        assert rep2["counts"] == {"expert_hint4l": 2, "trunk_hint8": 0, "trunk_hint4l": 0, "skipped": 4}
        dt_q2, _, _ = _read_tensor(dst2 / shard1, "model.layers.0.self_attn.q_proj.weight")
        dt_em2, sh_em2, _ = _read_tensor(dst2 / shard2, "model.layers.0.mlp.experts.gate_up_proj.mscales")
        assert dt_q2 == "BF16" and dt_em2 == "U32" and sh_em2 == [4, 32, 2]
        sq_g32 = [t["sqnr_db"] for t in rep2["tensors"] if t["name"].endswith("gate_up_proj")][0]
        assert sq_g32 > 22.0, sq_g32
        print(f"[oracle 2/5] Experts-only HINT4M OK: trunk=BF16, experts3d={sq_g32:.2f} dB")

        # Case 3: All-HINT4L (--trunk-format hint4l-g16 --expert-format hint4l-g16 --fast)
        dst3 = root / "dst_all_hint4l"
        rep3 = convert(
            argparse.Namespace(
                src=src_dir, dst=dst3, trunk_format="hint4l-g16", expert_format="hint4l-g16",
                fast=True, bf16_scales=False, hessians=None, no_hessians=True, include_vision=False,
                include=None, exclude=None, chunk_rows=1024, dry_run=False, verify=True, gpu=False,
            )
        )
        assert rep3["counts"] == {"expert_hint4l": 2, "trunk_hint8": 0, "trunk_hint4l": 2, "skipped": 2}
        print("[oracle 3/5] All-HINT4L OK")

        # Case 4: an already-quantized source (dst1's HINT8 trunk) is refused by name, never re-quantized.
        dst4 = root / "dst_from_hint8"
        try:
            convert(
                argparse.Namespace(
                    src=dst1, dst=dst4, trunk_format="hint4l-g16", expert_format="raw",
                    fast=True, bf16_scales=False, hessians=None, no_hessians=True, include_vision=False,
                    include=None, exclude=None, chunk_rows=1024, dry_run=False, verify=True, gpu=False,
                )
            )
            raise AssertionError("re-quantizing a HINT8 source was not refused")
        except RuntimeError as e:
            assert "already quantized" in str(e), e
        rot_orig_q = rotate_h256_f32(raw_to_f32(_f32_to_bf16_bytes(w_q), "BF16", [64, 512])).astype(np.float64)
        print("[oracle 4/5] A HINT8 source is refused (16-bit sources only)")

        # Case 5: Option 1 GPTQ (--hessians) improves output SQNR by > +1.5 dB and unpacks cleanly from disk
        U_mix, _ = np.linalg.qr(rng.standard_normal((256, 256)))
        sv = 1.0 / np.sqrt(1.0 + np.arange(256) / 6.0)
        Z = rng.standard_normal((512, 512))
        X_corr = np.hstack([(Z[:, i * 256 : (i + 1) * 256] * sv[None, :]) @ U_mix.T for i in range(2)]).astype(np.float32)
        Xh = rotate_h256_f32(X_corr).astype(np.float64)
        H_blks = np.stack([(Xh[:, g * 256 : (g + 1) * 256].T @ Xh[:, g * 256 : (g + 1) * 256]) / Xh.shape[0] for g in range(2)])
        hess_path = root / "hessians.npz"
        np.savez(hess_path, **{"model.layers.0.self_attn.q_proj": H_blks})
        # every planted Hessian here sits in root or a folder of it: one planted collector record names their source
        (root / "meta.json").write_text(json.dumps({"forward": "planted (oracle)", "tool_commit": "oracle"}))

        dst_rtn = root / "dst_rtn_cmp"
        convert(
            argparse.Namespace(
                src=src_dir, dst=dst_rtn, trunk_format="hint4l-g16", expert_format="raw",
                fast=True, bf16_scales=False, hessians=None, no_hessians=True, include_vision=False,
                include=None, exclude=None, chunk_rows=1024, dry_run=False, verify=True, gpu=False,
            )
        )
        dst_gptq = root / "dst_gptq_cmp"
        rep5 = convert(
            argparse.Namespace(
                src=src_dir, dst=dst_gptq, trunk_format="hint4l-g16", expert_format="raw",
                fast=True, bf16_scales=False, hessians=hess_path, rtn_without_hessian="any", include_vision=False,
                include=None, exclude=None, chunk_rows=1024, dry_run=False, verify=True, gpu=False,
            )
        )
        assert any(t["gptq"] for t in rep5["tensors"])

        def _load_deq(dpath: Path) -> np.ndarray:
            _, s_w, bw = _read_tensor(dpath / shard1, "model.layers.0.self_attn.q_proj.weight")
            _, s_m, bm = _read_tensor(dpath / shard1, "model.layers.0.self_attn.q_proj.mscales")
            _, s_s, bs = _read_tensor(dpath / shard1, "model.layers.0.self_attn.q_proj.scales")
            return unpack_lut_to_int8(
                np.frombuffer(bw, dtype=np.uint8).reshape(s_w),
                np.frombuffer(bm, dtype=np.uint64).reshape(s_m),
                np.frombuffer(bs, dtype=np.float32).reshape(s_s),
                group_size=16,
            )[1]

        Y_ref = Xh @ rot_orig_q.T
        sq_rtn_out, _, _ = eval_metrics(Y_ref, Xh @ _load_deq(dst_rtn).T)
        sq_gptq_out, _, _ = eval_metrics(Y_ref, Xh @ _load_deq(dst_gptq).T)
        gain = sq_gptq_out - sq_rtn_out
        assert gain > 1.5, f"GPTQ gain too small: {gain:.2f} dB"
        print(f"[oracle 5/5] Option 1 GPTQ OK: Output SQNR RTN={sq_rtn_out:.2f} -> GPTQ={sq_gptq_out:.2f} dB (+{gain:.2f} dB)")

        # Case 6: Per-expert 4D [E, K//256, 256, 256] pack_lut_moe GPTQ parity & gain > 1.5 dB
        e_cnt = 4
        w3d_bf = _f32_to_bf16_bytes(rng.standard_normal((e_cnt, 64, 512), dtype=np.float32) * 0.02)
        w3d_rot = rotate_h256_f32(raw_to_f32(w3d_bf, "BF16", [e_cnt * 64, 512])).reshape(e_cnt, 64, 512)
        H_4d = np.stack([H_blks * (1.0 + 0.5 * ex) for ex in range(e_cnt)], axis=0)
        c_rtn3, m_rtn3, s_rtn3, q_rtn3 = pack_lut_moe(w3d_rot, group_size=16, passes=2)
        c_gp3, m_gp3, s_gp3, q_gp3 = pack_lut_moe(w3d_rot, group_size=16, H_blocks=H_4d, damp=0.01, actorder=True)
        for ex in range(e_cnt):
            q_u, deq_gp = unpack_lut_to_int8(c_gp3[ex], m_gp3[ex].T, s_gp3[ex].T, group_size=16)
            assert np.array_equal(q_u, q_gp3[ex])
            _, deq_rtn = unpack_lut_to_int8(c_rtn3[ex], m_rtn3[ex].T, s_rtn3[ex].T, group_size=16)
            sq_r, _, _ = eval_metrics(Xh @ w3d_rot[ex].T, Xh @ deq_rtn.T)
            sq_g, _, _ = eval_metrics(Xh @ w3d_rot[ex].T, Xh @ deq_gp.T)
            assert sq_g - sq_r > 1.5, f"4D MoE GPTQ gain too small on expert {ex}: {sq_g - sq_r:.2f} dB"
        print("[oracle 6/6] Per-expert 4D MoE GPTQ OK (> +1.5 dB SQNR gain on all experts)")

        # Case 7: V2 Full-K GPTQ + CD refinement strictly beats RTN and block-diag GPTQ on correlated activations
        U_full, _ = np.linalg.qr(rng.standard_normal((512, 512)))
        sv_full = 1.0 / np.sqrt(1.0 + np.arange(512) / 5.0)
        X_fcorr = (rng.standard_normal((1024, 512)) * sv_full[None, :] @ U_full.T).astype(np.float32)
        Xh_full = rotate_h256_f32(X_fcorr).astype(np.float64)
        H_full = (Xh_full.T @ Xh_full) / Xh_full.shape[0]
        H_diag_blks = np.stack([H_full[g * 256 : (g + 1) * 256, g * 256 : (g + 1) * 256] for g in range(2)])
        w_test7 = rotate_h256_f32(rng.normal(0.0, 0.25, (64, 512)).astype(np.float32))
        c_b, m_b, s_b, q_b = pack_lut_gptq_b256f(w_test7, H_diag_blks, group_size=16, damp=0.01, cd_iters=0)
        _, deq_b = unpack_lut_to_int8(c_b, m_b, s_b, group_size=16)
        c_fk, m_fk, s_fk, q_fk = pack_lut_gptq_full_k(w_test7, H_full, group_size=16, damp=0.01, cd_iters=2)
        q_u7, deq_fk = unpack_lut_to_int8(c_fk, m_fk, s_fk, group_size=16)
        assert np.array_equal(q_u7, q_fk), "Full-K GPTQ round-trip mismatch"
        y_gt7 = Xh_full @ w_test7.T
        sq_b7, _, _ = eval_metrics(y_gt7, Xh_full @ deq_b.T)
        sq_fk7, _, _ = eval_metrics(y_gt7, Xh_full @ deq_fk.T)
        assert sq_fk7 > sq_b7, f"Full-K GPTQ+CD ({sq_fk7:.2f} dB) did not beat block-diag ({sq_b7:.2f} dB)"
        print(f"[oracle 7/7] V2 Full-K GPTQ+CD OK: block-diag={sq_b7:.2f} -> full-K+CD={sq_fk7:.2f} dB (+{sq_fk7 - sq_b7:.2f} dB)")

        # 8. MTP Hessian lookup must not falsely match Trunk Layer 0's Hessian.
        mtp_dir = Path(tmp) / "hess_mtp_test"
        mtp_dir.mkdir(parents=True, exist_ok=True)
        h_l0 = np.eye(4, dtype=np.float32) * 3.0
        np.save(mtp_dir / "layers.0.mlp.experts.down_proj.npy", h_l0)
        got_trunk = load_hessian_for(mtp_dir, None, "model.language_model.layers.0.mlp.experts.down_proj.weight", 4)
        got_mtp = load_hessian_for(mtp_dir, None, "mtp.layers.0.mlp.experts.down_proj.weight", 4)
        assert got_trunk is not None and np.allclose(got_trunk, h_l0), "Trunk Layer 0 Hessian lookup failed"
        assert got_mtp is None, "MTP Layer 0 falsely matched Trunk Layer 0 Hessian"
        print("[oracle 8/11] MTP Hessian prefix guard OK: trunk matched, mtp returned None")

        # 9. Option 3 L4G8 (group_size=8, 4.625 bpw) 3D MoE GPTQ unpack + > +0.5 dB over HINT4L
        c_g16_ref, m_g16_ref, s_g16_ref, _ = pack_lut_moe(w3d_rot, group_size=16, H_blocks=H_4d, damp=0.01, cd_iters=0)
        _, deq_g16_ref = unpack_lut_moe(c_g16_ref, m_g16_ref, s_g16_ref, group_size=16)
        c_g8, m_g8, s_g8, q_g8 = pack_lut_moe(w3d_rot, group_size=8, H_blocks=H_4d, damp=0.01, cd_iters=0)
        assert m_g8.shape == (e_cnt, 64, 4) and m_g8.dtype == np.uint64, (m_g8.shape, m_g8.dtype)
        qu_g8, deq_g8 = unpack_lut_moe(c_g8, m_g8, s_g8, group_size=8)
        assert np.array_equal(qu_g8, q_g8), "L4G8 unpack int8 mismatch"
        sq_g16_9 = float(np.mean([eval_metrics(Xh @ w3d_rot[ex].T, Xh @ deq_g16_ref[ex].T)[0] for ex in range(e_cnt)]))
        sq_g8_9 = float(np.mean([eval_metrics(Xh @ w3d_rot[ex].T, Xh @ deq_g8[ex].T)[0] for ex in range(e_cnt)]))
        assert sq_g8_9 - sq_g16_9 > 0.5, f"L4G8 gain over HINT4L too small: {sq_g8_9 - sq_g16_9:.2f} dB"
        print(f"[oracle 9/11] Option 3 L4G8 OK: HINT4L={sq_g16_9:.2f} -> L4G8={sq_g8_9:.2f} dB (+{sq_g8_9 - sq_g16_9:.2f} dB)")

        # 10. Option 2 L4G16B (group_size=16 + 2-bit bias, 4.500 bpw) 3D MoE GPTQ unpack + > +0.5 dB over HINT4L
        c_b16, m_b16, b_b16, s_b16, q_b16 = pack_lut_moe_g16b(w3d_rot, H_blocks=H_4d, damp=0.01, cd_iters=0)
        assert b_b16.shape == (e_cnt, 64, 2) and b_b16.dtype == np.uint32, (b_b16.shape, b_b16.dtype)
        assert int(np.max(np.abs(q_b16))) <= 127
        qu_b16, deq_b16 = unpack_lut_moe_g16b(c_b16, m_b16, b_b16, s_b16)
        assert np.array_equal(qu_b16, q_b16), "L4G16B unpack int8 mismatch"
        sq_b16_10 = float(np.mean([eval_metrics(Xh @ w3d_rot[ex].T, Xh @ deq_b16[ex].T)[0] for ex in range(e_cnt)]))
        assert sq_b16_10 - sq_g16_9 > 0.5, f"L4G16B gain over HINT4L too small: {sq_b16_10 - sq_g16_9:.2f} dB"
        print(f"[oracle 10/11] Option 2 L4G16B OK: HINT4L={sq_g16_9:.2f} -> L4G16B={sq_b16_10:.2f} dB (+{sq_b16_10 - sq_g16_9:.2f} dB)")

        # 11. --emit-as-hint8 proxy emits bit-exact I8 + F32 tensors matching HINT8 schema and unpack_lut_moe*
        dst_proxy_g8 = root / "dst_proxy_g8"
        convert(
            argparse.Namespace(
                src=src_dir, dst=dst_proxy_g8, trunk_format="hint8", expert_format="hint4l-g8",
                fast=False, bf16_scales=False, hessians=hess_path, rtn_without_hessian="any", gptq_damp=0.01, cd_iters=0,
                no_actorder=False, include_vision=False, include=None, exclude=None, chunk_rows=16,
                dry_run=False, verify=True, emit_as_hint8=True, gpu=False,
            )
        )
        hdr_p, _ = read_safetensors_header(dst_proxy_g8 / shard2)
        assert "model.layers.0.mlp.experts.gate_up_proj.mscales" not in hdr_p
        dt_pw, sh_pw, buf_pw = _read_tensor(dst_proxy_g8 / shard2, "model.layers.0.mlp.experts.gate_up_proj.weight")
        dt_ps, sh_ps, buf_ps = _read_tensor(dst_proxy_g8 / shard2, "model.layers.0.mlp.experts.gate_up_proj.scales")
        assert (dt_pw, sh_pw, dt_ps, sh_ps) == ("I8", [4, 32, 512], "F32", [4, 32, 2])
        deq_proxy = dequantize_hint8(
            np.frombuffer(buf_pw, dtype=np.int8).reshape(sh_pw),
            np.frombuffer(buf_ps, dtype=np.float32).reshape(sh_ps),
        )
        dst_raw_g8 = root / "dst_raw_g8"
        convert(
            argparse.Namespace(
                src=src_dir, dst=dst_raw_g8, trunk_format="hint8", expert_format="hint4l-g8",
                fast=False, bf16_scales=False, hessians=hess_path, rtn_without_hessian="any", gptq_damp=0.01, cd_iters=0,
                no_actorder=False, include_vision=False, include=None, exclude=None, chunk_rows=16,
                dry_run=False, verify=True, emit_as_hint8=False, gpu=False,
            )
        )
        _, s_rc, bc = _read_tensor(dst_raw_g8 / shard2, "model.layers.0.mlp.experts.gate_up_proj.weight")
        _, s_rm, bm = _read_tensor(dst_raw_g8 / shard2, "model.layers.0.mlp.experts.gate_up_proj.mscales")
        _, s_rs, bs = _read_tensor(dst_raw_g8 / shard2, "model.layers.0.mlp.experts.gate_up_proj.scales")
        _, deq_raw = unpack_lut_moe(
            np.frombuffer(bc, dtype=np.uint8).reshape(s_rc),
            np.frombuffer(bm, dtype=np.uint64).reshape(s_rm),
            np.frombuffer(bs, dtype=np.float32).reshape(s_rs),
            group_size=8,
        )
        assert np.allclose(deq_proxy, deq_raw, atol=0.0, rtol=0.0), "--emit-as-hint8 mismatch vs unpack_lut_moe"
        print("[oracle 11/11] --emit-as-hint8 proxy OK (bit-identical I8+F32 dequant vs L4G8)")

        # 12. HINT8 GPTQ with an identity Hessian gives exactly the RTN codes and scales (full K x K, 256-blocks, per
        # expert, act-order on and off, and through convert); on a correlated H it lowers the output error.
        rot8 = rotate_h256_f32(w_q.astype(np.float32))
        q_rtn8, s_rtn8 = quantize_hint8_2d_from_rot(rot8)
        rot8_3d = rotate_h256_f32(w_exp3d.reshape(-1, 512)).reshape(4, 32, 512)
        q_rtn8_3d, s_rtn8_3d = quantize_hint8_moe_from_rot(rot8_3d)
        for ao in (True, False):
            for h_id in (np.eye(512), np.stack([np.eye(256)] * 2)):
                q_g8, s_g8 = quantize_hint8_gptq_from_rot(rot8, h_id, False, 0.01, ao)
                assert np.array_equal(q_g8, q_rtn8) and np.array_equal(s_g8, s_rtn8), f"HINT8 GPTQ H=I != RTN ({h_id.shape}, actorder={ao})"
            q_g8e, s_g8e = quantize_hint8_gptq_from_rot(rot8_3d, np.stack([np.stack([np.eye(256)] * 2)] * 4), True, 0.01, ao)
            assert np.array_equal(q_g8e, q_rtn8_3d) and np.array_equal(s_g8e, s_rtn8_3d), f"HINT8 GPTQ per-expert H=I != RTN (actorder={ao})"
        hess_id = root / "hessians_identity"
        hess_id.mkdir()
        np.save(hess_id / "model.layers.0.self_attn.q_proj.npy", np.eye(512))
        dst_rtn8, dst_id8 = root / "dst_h8_rtn", root / "dst_h8_gptq_identity"
        for dst_, hp_ in ((dst_rtn8, None), (dst_id8, hess_id)):
            convert(argparse.Namespace(
                src=src_dir, dst=dst_, trunk_format="hint8", expert_format="raw", fast=True, bf16_scales=False,
                hessians=hp_, no_hessians=hp_ is None, rtn_without_hessian="any", include_vision=False, include=None, exclude=None, chunk_rows=16, dry_run=False,
                verify=True, gptq_damp=0.01, cd_iters=0, no_actorder=False, gpu=False))
        for key_ in ("model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.q_proj.scales",
                     "lm_head.weight", "lm_head.scales"):
            assert _read_tensor(dst_rtn8 / shard1, key_) == _read_tensor(dst_id8 / shard1, key_), f"convert H=I != RTN: {key_}"
        rep_id8 = json.loads((dst_id8 / "hint4l_report.json").read_text())
        hr8 = rep_id8["hint8_rounding"]
        assert hr8["gptq"] == 1 and hr8["rtn_tensors"] == ["lm_head.weight"] and hr8["rounding"] == "gptq+rtn", hr8
        Xc = rng.normal(0.0, 1.0, (2048, 512)) @ rng.normal(0.0, 1.0, (512, 512)) * 0.05
        Xc_rot = rotate_h256(Xc)
        H_c = Xc_rot.T @ Xc_rot / Xc_rot.shape[0]
        q_c8, s_c8 = quantize_hint8_gptq_from_rot(rot8, H_c, False, 0.01, True)
        assert np.array_equal(s_c8, s_rtn8), "HINT8 GPTQ must keep the RTN scales"
        y_ref8 = Xc_rot @ rot8.astype(np.float64).T
        err_rtn8 = float(np.sum((y_ref8 - Xc_rot @ dequantize_hint8(q_rtn8, s_rtn8).T) ** 2))
        err_g8 = float(np.sum((y_ref8 - Xc_rot @ dequantize_hint8(q_c8, s_c8).T) ** 2))
        assert err_g8 < 0.9 * err_rtn8, f"HINT8 GPTQ output error {err_g8:.4e} not below RTN {err_rtn8:.4e}"
        # The record names source tensors; both pack checks must read an expert bank left at RTN (no H; its source name
        # has no ".weight", its stored key has) as RTN, through hint_spec.stored_weight_key (ticket 861's C1 stop).
        import splice_trunk as splice_mod
        sys.path.insert(0, str(Path(__file__).resolve().parent / "tests"))
        import v1_check as v1_mod
        hess_c = root / "hessians_corr"
        hess_c.mkdir()
        np.save(hess_c / "model.layers.0.self_attn.q_proj.npy", H_c)
        dst_rtn8e, dst_c8e = root / "dst_h8e_rtn", root / "dst_h8e_gptq"
        for dst_, hp_ in ((dst_rtn8e, None), (dst_c8e, hess_c)):
            convert(argparse.Namespace(
                src=src_dir, dst=dst_, trunk_format="hint8", expert_format="hint8", fast=True, bf16_scales=False,
                hessians=hp_, no_hessians=hp_ is None, rtn_without_hessian="any", include_vision=False, include=None, exclude=None, chunk_rows=16, dry_run=False,
                verify=True, gptq_damp=0.01, cd_iters=0, no_actorder=False, gpu=False))
        hr_e = json.loads((dst_c8e / "config.json").read_text())["hint4l_quant"]["hint8_rounding"]
        assert hr_e["gptq"] == 1 and "model.layers.0.mlp.experts.gate_up_proj" in hr_e["rtn_tensors"], hr_e
        assert splice_mod.check(argparse.Namespace(base=dst_rtn8e, dst=dst_c8e)) == 0, "splice_trunk check: an RTN bank read as GPTQ"
        v1_fails = v1_mod.check(dst_c8e, src_dir, 0, verbose=False, hint4l_sqnr=False)
        assert not v1_fails, v1_fails
        # The donor splice (a layer set's routed expert banks from another pack) on case 1's pack (HINT8 trunk,
        # HINT4L experts): from the HINT8 pack and from the BF16 release.
        dst_dn8, dst_dnbf = root / "dst_h4_donor_h8", root / "dst_h4_donor_bf16"
        for dst_, donor_ in ((dst_dn8, dst_rtn8e), (dst_dnbf, src_dir)):
            assert splice_mod.donor(argparse.Namespace(base=dst1, donor=donor_, dst=dst_, layers="0", workers=1)) == 0
            assert splice_mod.donor_check(argparse.Namespace(base=dst1, donor=donor_, dst=dst_)) == 0, str(donor_)
        wm_dn8 = json.loads((dst_dn8 / "model.safetensors.index.json").read_text())["weight_map"]
        assert "model.layers.0.mlp.experts.gate_up_proj.mscales" not in wm_dn8
        assert _read_tensor(dst_dn8 / wm_dn8["model.layers.0.mlp.experts.gate_up_proj.weight"], "model.layers.0.mlp.experts.gate_up_proj.weight") == \
            _read_tensor(dst_rtn8e / shard2, "model.layers.0.mlp.experts.gate_up_proj.weight"), "donor: not the HINT8 pack's bank"
        assert _read_tensor(dst_dnbf / shard2, "model.layers.0.mlp.experts.gate_up_proj.weight")[2] == \
            _read_tensor(src_dir / shard2, "model.layers.0.mlp.experts.gate_up_proj")[2], "donor: not the BF16 release's bank"
        # A bank decoded from a pack (splice_trunk.decode_bank, for alloc_sens.py score): a HINT4L bank is case 1's
        # decode, a HINT8 bank its dequantized codes.
        dec4, f4 = splice_mod.decode_bank(splice_mod.Source(dst1), "model.layers.0.mlp.experts.gate_up_proj", None)
        assert f4 == "hint4l-g16" and np.array_equal(dec4, deq_e3d), "decode_bank: HINT4L"
        dec8, f8 = splice_mod.decode_bank(splice_mod.Source(dst_rtn8e), "model.layers.0.mlp.experts.gate_up_proj", None)
        want8 = dequantize_hint8(np.frombuffer(_read_tensor(dst_rtn8e / shard2, "model.layers.0.mlp.experts.gate_up_proj.weight")[2], dtype=np.int8).reshape(4, 32, 512),
                                 np.frombuffer(_read_tensor(dst_rtn8e / shard2, "model.layers.0.mlp.experts.gate_up_proj.scales")[2], dtype=np.float32).reshape(4, 32, 2))
        assert f8 == "hint8" and np.array_equal(dec8, want8), "decode_bank: HINT8"
        # M8 banks (U8 selectors, one per 16 values, into a 256-row table) decode by a direct table lookup.
        rng_m8 = np.random.default_rng(8)
        lut_m8 = np.sort(rng_m8.integers(-127, 128, (256, 16)), axis=1).astype(np.int8)
        codes_m8 = rng_m8.integers(0, 256, (3, 4, 256)).astype(np.uint8)
        ms_m8 = rng_m8.integers(0, 256, (3, 4, 32)).astype(np.uint8)
        sc_m8 = rng_m8.uniform(0.5, 2.0, (3, 4, 2)).astype(np.float32)
        nib = np.empty((3, 4, 512), dtype=np.int64)
        nib[..., 0::2], nib[..., 1::2] = codes_m8 & 15, codes_m8 >> 4
        want_m8 = lut_m8[np.repeat(ms_m8.astype(np.int64), 16, axis=2), nib].astype(np.float64) * np.repeat(sc_m8, 256, axis=2)
        assert np.array_equal(splice_mod.decode_hint4l_bank(codes_m8, ms_m8, sc_m8, "U8", lut_m8), want_m8), "M8 bank decode"
        # layers: a per-layer plan; layer 0 in HINT8 takes the HINT8 pack's banks, in HINT4L keeps the base's bytes; a
        # plan that leaves a layer out or names a pack of the wrong format is refused
        for plan_, packs_, want_ in (({"0": "H8"}, [f"H8={dst_rtn8e}"], "h8"), ({"0": "L"}, [], "base")):
            pl_ = root / f"plan_layers_{want_}.json"
            pl_.write_text(json.dumps({"layers": plan_}))
            dl_ = root / f"dst_h4_layers_{want_}"
            assert splice_mod.layers_splice(argparse.Namespace(base=dst1, plan=pl_, pack=packs_, dst=dl_, workers=1,
                                                               pack_name=f"LAYERS_{want_}")) == 0
            assert splice_mod.layers_check(argparse.Namespace(base=dst1, dst=dl_)) == 0, want_
            assert json.loads((dl_ / "config.json").read_text())["hint4l_quant"]["pack_name"] == f"LAYERS_{want_}", want_
            wm_l = json.loads((dl_ / "model.safetensors.index.json").read_text())["weight_map"]
            got_l = _read_tensor(dl_ / wm_l["model.layers.0.mlp.experts.gate_up_proj.weight"], "model.layers.0.mlp.experts.gate_up_proj.weight")
            src_l = dst_rtn8e if want_ == "h8" else dst1
            assert got_l == _read_tensor(src_l / shard2, "model.layers.0.mlp.experts.gate_up_proj.weight"), want_
            assert ("model.layers.0.mlp.experts.gate_up_proj.mscales" in wm_l) == (want_ == "base"), want_
        for plan_, packs_ in (({}, [f"H8={dst_rtn8e}"]), ({"0": "XL"}, [f"XL={dst_rtn8e}"])):
            pl_ = root / "plan_layers_bad.json"
            pl_.write_text(json.dumps({"layers": plan_}))
            try:
                splice_mod.layers_splice(argparse.Namespace(base=dst1, plan=pl_, pack=packs_, dst=root / "dst_h4_layers_bad",
                                                            workers=1, pack_name="LAYERS_bad"))
                raise AssertionError(f"layers accepted the plan {plan_} with {packs_}")
            except SystemExit:
                pass
            assert not (root / "dst_h4_layers_bad").exists() and not (root / "dst_h4_layers_bad.partial").exists()
        bad_ = root / "dst_h4_donor_bad"
        try:
            splice_mod.donor(argparse.Namespace(base=dst1, donor=src_dir, dst=bad_, layers="0,7", workers=1))
            raise AssertionError("donor accepted a layer with no expert bank")
        except SystemExit:
            pass
        print(f"[oracle 12/13] HINT8 GPTQ OK: H=I gives the RTN codes and scales exactly (full, 256-blocks, per expert, "
              f"convert); correlated H output error {err_g8 / err_rtn8:.3f} x RTN; an RTN bank reads as RTN in both pack checks; "
              f"donor and per-layer splices, bank decode (HINT4L, HINT8, M8) check")

        # 13. MLX Metal GPU kernels match CPU float64 (< 0.05 dB output SQNR diff) and unpack bit-identically
        if is_gpu_available():
            rot_cpu = rotate_h256_f32(w_exp3d.reshape(-1, 512)).reshape(4, 32, 512)
            rot_gpu = rotate_h256_gpu(w_exp3d)
            max_rot_diff = float(np.max(np.abs(rot_cpu - rot_gpu)))
            assert max_rot_diff <= 1e-6, f"GPU FWHT drift too large: {max_rot_diff}"

            q_h8_c, s_h8_c = quantize_hint8_moe_from_rot(rot_cpu)
            q_h8_g, s_h8_g = quantize_hint8_from_rot_gpu(rot_gpu, is_3d=True)
            assert int(np.max(np.abs(q_h8_c.astype(np.int16) - q_h8_g.astype(np.int16)))) <= 1
            assert float(np.max(np.abs(s_h8_c - s_h8_g))) <= 1e-6

            for gs_t, cd_t in ((16, 0), (16, 2), (8, 0), (8, 2)):
                for tag_h, hb in (("shared", H_blks), ("per_exp", H_4d)):
                    c_c, m_c, s_c, q_c = pack_lut_moe(w3d_rot, group_size=gs_t, H_blocks=hb, damp=0.01, cd_iters=cd_t)
                    c_g, m_g, s_g, q_g = pack_lut_moe_gpu(w3d_rot, group_size=gs_t, H_blocks=hb, damp=0.01, cd_iters=cd_t)
                    assert np.array_equal(unpack_lut_moe(c_g, m_g, s_g, group_size=gs_t)[0], q_g), f"GPU G{gs_t} unpack mismatch"
                    _, deq_c12 = unpack_lut_moe(c_c, m_c, s_c, group_size=gs_t)
                    _, deq_g12 = unpack_lut_moe(c_g, m_g, s_g, group_size=gs_t)
                    sq_c12 = float(np.mean([eval_metrics(Xh @ w3d_rot[ex].T, Xh @ deq_c12[ex].T)[0] for ex in range(e_cnt)]))
                    sq_g12 = float(np.mean([eval_metrics(Xh @ w3d_rot[ex].T, Xh @ deq_g12[ex].T)[0] for ex in range(e_cnt)]))
                    assert abs(sq_c12 - sq_g12) < 0.05, f"GPU G{gs_t} {tag_h} cd={cd_t} SQNR diff: cpu={sq_c12:.3f} vs gpu={sq_g12:.3f}"

            cb_c, mb_c, bb_c, sb_c, _ = pack_lut_moe_g16b(w3d_rot, H_blocks=H_4d, damp=0.01, cd_iters=0)
            cb_g, mb_g, bb_g, sb_g, qb_g = pack_lut_moe_g16b_gpu(w3d_rot, H_blocks=H_4d, damp=0.01, cd_iters=0)
            assert np.array_equal(unpack_lut_moe_g16b(cb_g, mb_g, bb_g, sb_g)[0], qb_g), "GPU L4G16B unpack mismatch"
            _, deq_bc = unpack_lut_moe_g16b(cb_c, mb_c, bb_c, sb_c)
            _, deq_bg = unpack_lut_moe_g16b(cb_g, mb_g, bb_g, sb_g)
            sq_bc = float(np.mean([eval_metrics(Xh @ w3d_rot[ex].T, Xh @ deq_bc[ex].T)[0] for ex in range(e_cnt)]))
            sq_bg = float(np.mean([eval_metrics(Xh @ w3d_rot[ex].T, Xh @ deq_bg[ex].T)[0] for ex in range(e_cnt)]))
            assert abs(sq_bc - sq_bg) < 0.05, f"GPU L4G16B SQNR diff: cpu={sq_bc:.3f} vs gpu={sq_bg:.3f}"

            dst_gpu_proxy = root / "dst_gpu_proxy"
            convert(
                argparse.Namespace(
                    src=src_dir, dst=dst_gpu_proxy, trunk_format="hint8", expert_format="hint4l-g8",
                    fast=False, bf16_scales=False, hessians=hess_path, rtn_without_hessian="any", gptq_damp=0.01, cd_iters=2,
                    no_actorder=False, include_vision=False, include=None, exclude=None, chunk_rows=16,
                    dry_run=False, verify=True, emit_as_hint8=True, gpu=True,
                )
            )
            hdr_gp, _ = read_safetensors_header(dst_gpu_proxy / shard2)
            assert "model.layers.0.mlp.experts.gate_up_proj.weight" in hdr_gp
            print(f"[oracle 13/13] Metal GPU parity OK (rot_diff={max_rot_diff:.1e}, HINT4L/L4G8/L4G16B cd=0/2 <0.05 dB, full convert OK)")
        else:
            print("[oracle 13/13] SKIPPED GPU parity (MLX Metal GPU unavailable)")

    print("\nALL 13 QUANTIZER ORACLE TESTS PASSED.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Quantize safetensors weights to hybrid HINT8 trunk + HINT4 experts.")
    ap.add_argument("--src", type=Path, help="Source HF safetensors directory or .safetensors file")
    ap.add_argument("--dst", type=Path, help="Destination output directory")
    ap.add_argument(
        "--expert-format",
        choices=("hint4l-g8", "hint4l-g16b", "hint4l-g16-m6", "hint4l-g16-m8", "hint4l-g16", "hint4l-g32", "hint8", "raw"),
        default="hint4l-g16",
        help="Format for MoE expert weights (default: hint4l-g16)",
    )
    ap.add_argument(
        "--trunk-format",
        choices=("hint8", "hint4l-g8", "hint4l-g16b", "hint4l-g16", "hint4l-g32", "raw"),
        default="hint8",
        help="Format for trunk linear weights (default: hint8)",
    )
    ap.add_argument("--emit-as-hint8", action="store_true", help="Emit decoded int8 + f32 HINT8 tensors for zero-kernel proxy eval")
    ap.add_argument("--fast", action="store_true", help="Use 1-pass RTN instead of 3-alpha + 2-pass quality RTN")
    ap.add_argument("--bf16-scales", action="store_true", help="Round HINT4 outer scales to RNE BF16")
    ap.add_argument("--hessians", type=Path, default=None,
                    help="Required (the standard recipe: collect_h1.py's <out>/h1) unless --no-hessians or a sketch: "
                         ".npz or directory of rotated Hessians for GPTQ: per expert bank [E,K//256,256,256] "
                         "with <name>.tokens and <name>.bank (the collector's default), or [K//256,256,256] / [K,K]")
    ap.add_argument("--no-hessians", action="store_true",
                    help="experimental: round every tensor RTN, with no Hessians; without it a run with no Hessian "
                         "source is refused")
    ap.add_argument("--shared-bank-hessian", action="store_true",
                    help="round every expert of a bank on one shared bank H (warned and recorded); by default each "
                         "expert takes its own H and a shared one is refused")
    ap.add_argument("--min-expert-tokens", type=int, default=None,
                    help="an expert with fewer routed calibration tokens takes the bank H, counted in the report "
                         "(default: K, the projection's input width)")
    ap.add_argument("--expert-h-shrink", action="store_true",
                    help="shrink each expert's H toward the bank H, a = n / (n + 256) (off by default; recorded)")
    ap.add_argument("--rtn-without-hessian", choices=RTN_WITHOUT_HESSIAN, default="mtp",
                    help="with --hessians: mtp (the default, the standard recipe) rounds the MTP head's tensors RTN (the "
                         "collector's forward has no MTP head) and refuses any other tensor without a Hessian by name; "
                         "none refuses every tensor without a Hessian; any rounds every such tensor RTN (tests). Each RTN "
                         "tensor is logged and recorded in hessian_policy")
    ap.add_argument("--pack-name", type=str, default=None,
                    help="the pack's name, recorded in the marker (hint4l_quant.pack_name), e.g. HINT4XL")
    ap.add_argument("--hint8-rounding", choices=("gptq", "rtn"), default="gptq",
                    help="HINT8 tensors: gptq (the default) rounds each one that has a Hessian in --hessians by GPTQ onto "
                         "int8 under the F scales, the rest RTN with a logged line; rtn rounds them all RTN")
    ap.add_argument("--gptq-damp", type=float, default=0.01, help="Diagonal damping fraction for GPTQ (default: 0.01)")
    ap.add_argument("--cd-iters", type=int, default=None, help="Coordinate descent refinement iterations after GPTQ (default: 2)")
    ap.add_argument("--sweep-only", action="store_true",
                    help="GPTAQ's switch: keep the GPTQ sweep's own codes and scales (no coordinate descent, no scale "
                         "refit after it); recorded in the marker's post_sweep. Refused with --cd-iters, with "
                         "--rounding yaqa, with --sketch and with L4G16B (hint4l-g16b)")
    ap.add_argument("--no-actorder", action="store_true", help="Disable descending Hessian sub-block ordering in GPTQ")
    ap.add_argument("--mixed-hint8-layers", type=str, default="", help="Layer indices/ranges (e.g. '0-3,38-39') to keep MoE experts at HINT8")
    ap.add_argument("--include-vision", action="store_true", help="Also quantize vision tower matrices")
    ap.add_argument("--include", action="append", default=None, help="Regex of extra tensor names to quantize")
    ap.add_argument("--exclude", action="append", default=None, help="Regex of tensor names to skip")
    ap.add_argument("--chunk-rows", type=int, default=1024, help="Row chunk size to bound memory")
    ap.add_argument("--workers", type=int, default=1,
                    help="Number of parallel shard worker processes (CPU only: more than 1 with --gpu is refused; "
                         "give --no-gpu)")
    ap.add_argument("--dry-run", action="store_true", help="Inspect headers and print conversion plan only")
    ap.add_argument("--verify", action=argparse.BooleanOptionalAction, default=True,
                    help="Verify the bit-exact unpack round trip of every quantized tensor (on by default; --no-verify "
                         "skips it)")
    ap.add_argument("--lut-npy", type=Path, default=None, help="Path to custom int8 LUT .npy for hint4l-g16-m6 or hint4l-g16-m8 (HINT4XL)")
    ap.add_argument("--gpu", action=argparse.BooleanOptionalAction, default=True,
                    help="Run the H256 rotation, HINT8 and HINT4/GPTQ rounding on the Metal GPU through MLX (on by "
                         "default, the standard recipe; --no-gpu runs them on the CPU)")
    ap.add_argument("--rounding", choices=("gptq", "yaqa"), default="gptq",
                    help="gptq: GPTQ/LDLQ with --hessians (the default, the standard recipe), RTN with --no-hessians; "
                         "yaqa: two-sided LDLQ from --sketch "
                         "(opt-in research option: it lost to GPTQ on the held-out Fisher gate, see README)")
    ap.add_argument("--sketch", type=Path, default=None,
                    help="sketch directory (yaqa_sketch.py collect's --out): with --rounding yaqa its H_I and H_O, "
                         "with --rounding gptq its H1 (GPTQ on the sketch's own tokens)")
    ap.add_argument("--yaqa-row-block", type=int, default=64,
                    help="YAQA output-side block: rows swept together, no feedback inside a block (default 64; 1 is the "
                         "paper's g_x = 1, exact Kronecker LDLQ, an option until measured)")
    ap.add_argument("--yaqa-damp-out", type=float, default=None,
                    help="YAQA H_O damping fraction (default: --gptq-damp)")
    ap.add_argument("--yaqa-mode", choices=YAQA_MODES, default="turbonax",
                    help="turbonax (the default): formats/yaqa.py's YAQA (row blocks, act-order, CD and refit); paper: "
                         "formats/yaqa_paper.py, YAQA as the official code runs it (output block 1, natural order, "
                         "damping 0.01 added until the factor exists, scales fixed before the sweep, no refinement), "
                         "the HINT4 table as the codebook; needs a split gate_up sketch; rounds on the CPU")
    ap.add_argument("--yaqa-input-block", type=int, choices=(16, 1), default=None,
                    help="paper mode's input-side block: 16 (the default; one 16-weight HINT4 group per block, as the official "
                         "td_y = 16) or 1 (column mode)")
    ap.add_argument("--yaqa-rht", choices=("input", "both"), default="input",
                    help="paper mode's incoherence: input (the default: HINT4's H256 on the input side, the pack's "
                         "basis); both (the official random Hadamard on both sides) is offline only and refused here")
    ap.add_argument("--sketch-truncated-ok", action="store_true",
                    help="accept a TRUNCATED sketch store (yaqa_sketch.py run's crash fallback: down H_O at rank 256): "
                         "only to restart a quantize; the pack's marker records it")
    ap.add_argument("--oracle", action="store_true", help="Run self-contained end-to-end safetensors + GPTQ oracle")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    if args.oracle:
        return run_oracle()
    if not args.src:
        ap.error("--src is required unless --oracle is passed")
    convert(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
