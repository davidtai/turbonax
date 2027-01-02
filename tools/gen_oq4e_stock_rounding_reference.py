#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Record bit-exact stock Qwen4-oQ4e reference outputs and `inv` values from oMLX
(commit 5c302a1f) on Stock MLX 0.33.0 for `qwen4#146` stock-rounding parity tests.

    python -B tools/gen_oq4e_stock_rounding_reference.py <oMLX source tree> tests/data \
        --omlx-commit <sha>

Writes `tests/data/oq4e_stock_rounding.bin` covering all 8 row counts
`(1, 2, 8, 16, 17, 64, 65, 512)` for:
  1. Exhaustive 65,536-entry GPU BF16 sigmoid tables:
       - `sigtab_f32_once`:  `bfloat(1.0f / (1.0f + metal::exp(-float(x))))`
         (stock HC prefill `hc_fused.py` / `hc_prefill_nax.py`)
       - `sigtab_f32_mlx`:   `mx.sigmoid(x.astype(mx.float32)).astype(mx.bfloat16)`
       - `sigtab_bf16_steps`: `mx.sigmoid(x)` (stock MLX `Sigmoid<bfloat>`)
  2. PLE gate with its 3 norms (`Qwen4ExpPLELayer`, `HC=4, H=2048`):
       stock `inv` for key/query/conv norms + `gv`, `gvn` SHA-256 & samples.
  3. Q and K norm + MRoPE + gate sigmoid (`AttnOq4ePrepQk`, `HQ=16, KH=2, D=256, ROT=64`):
       positions starting at `65`, odd chunk `18431`, and near `2^20` (`1048568`..`1049079`).
  4. Index Q (`QsaPrepIdxQ`, `4 x 128`, `ROT=64`) and Index K (`QsaPoolKPrepWithTail` /
       `QsaPoolKPrep` / `QsaScoreDecode` extra blocks, `1 x 128`, `RATIO=4`, `ROT=64`):
       stock `inv`, pre-RoPE normed outputs, and post-RoPE outputs (`offset=0`, `offset=2048`).
  5. HC prefill norm (`HcAffineQ8G64PrefillNorm`, `HC=4, H=2048`, `no_write` & `write`):
       stock `inv` and `xn`/`h_next` from both `Qwen4ExpRMSNorm` (512x4) and
       `hc_fused._kernel_norm(..., precise=True)` (256x8).
  6. GDN output gate (`GdnNormGateUnified` BF16, `HV=32, DV=128`):
       stock `inv` and `Qwen4ExpRMSNormGated(activation="sigmoid")` outputs.

All inputs are generated from deterministic SplitMix64 streams mirrored identically in
`tests/oq4e_stock_rounding_fixture.zig`, verified by the trailing u64 checksum.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

if len(sys.argv) < 3:
    raise SystemExit(
        "usage: gen_oq4e_stock_rounding_reference.py <oMLX source tree> <out_dir> --omlx-commit <sha>"
    )

sys.path.insert(0, sys.argv[1])
import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch  # noqa: E402

apply_mlx_vlm_qwen4_exp_compat_patch()
from mlx_vlm.models.qwen4_exp import attn_fused, hc_fused, language as L, qsa_fast  # noqa: E402
from mlx_vlm.models.qwen4_exp.config import TextConfig  # noqa: E402
from omlx.patches import qwen35_gdn_prework as gdn_pw  # noqa: E402

_omlx_root = Path(sys.argv[1]).resolve()
for _mod in (L, attn_fused, hc_fused, qsa_fast, gdn_pw):
    _mod_path = Path(_mod.__file__).resolve()
    if not _mod_path.is_relative_to(_omlx_root):
        raise SystemExit(f"FAIL-CLOSED: {_mod.__name__} loaded from {_mod_path}, outside {_omlx_root}")

ROW_COUNTS = (1, 2, 8, 16, 17, 64, 65, 512)
ROWS = 512
SAMPLE_ROWS = (0, 1, 16, 64, 511)

EPS = 1e-6
ROPE_THETA = 10_000_000.0

# PLE & HC geometry
HC = 4
H = 2048
K = HC * H  # 8192

# Full attention geometry
ATTN_HQ = 16
ATTN_HKV = 2
ATTN_HD = 256
ATTN_ROT = 64
POS_STARTS = (65, 18431, (1 << 20) - 8)  # 65, odd 18431, near 2^20 (crosses 1048576)

# Indexer geometry
IDX_NH = 4
IDX_KVH = 1
IDX_HD = 128
IDX_C = (IDX_NH + IDX_KVH) * IDX_HD  # 640
IDX_ROT = 64
IDX_RATIO = 4
IDX_TAIL_LEN = 3
IDX_TAIL_BLOCKS = (IDX_TAIL_LEN + ROWS) // IDX_RATIO  # 128
IDX_BLK_COUNT = 512  # 512 complete blocks = 2048 raw rows

# GDN geometry
GDN_HV = 32
GDN_DV = 128

# Seeds (mirrored identically in tests/oq4e_stock_rounding_fixture.zig)
SEED_PLE_KEY = 1001
SEED_PLE_VALUE = 1002
SEED_PLE_STREAM = 1003
SEED_PLE_NK = 1004
SEED_PLE_NQ = 1005
SEED_PLE_NC = 1006

SEED_ATTN_Q = 2001
SEED_ATTN_K = 2002
SEED_ATTN_V = 2003
SEED_ATTN_QN = 2004
SEED_ATTN_KN = 2005

SEED_IDX_QK = 3001
SEED_IDX_QN = 3002
SEED_IDX_K_TAIL = 3010
SEED_IDX_K_RAW = 3011
SEED_IDX_KN = 3012
SEED_IDX_K_BLKS = 3013

SEED_HC_HIN = 4001
SEED_HC_NW = 4002
SEED_HC_PREV_OUT = 4003
SEED_HC_PREV_INJ = 4004

SEED_GDN_Y = 5001
SEED_GDN_Z = 5002
SEED_GDN_NW = 5003


def rand(seed: int, n: int) -> np.ndarray:
    z = np.arange(seed << 32, (seed << 32) + n, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def bf16(values: np.ndarray, *shape: int) -> mx.array:
    return mx.array(values.astype(np.float32)).astype(mx.bfloat16).reshape(*shape)


def signed(seed: int, span: int, unit: float, *shape: int, bias: float = 0.0) -> mx.array:
    n = int(np.prod(shape))
    vals = (((rand(seed, n) % np.uint64(span)).astype(np.int64) - span // 2) * unit + bias).astype(
        np.float32
    )
    return bf16(vals, *shape)


def raw(x: mx.array) -> np.ndarray:
    return np.ascontiguousarray(np.array(x.astype(mx.bfloat16).view(mx.uint16)), dtype="<u2")


def raw_f32(x: mx.array) -> np.ndarray:
    return np.ascontiguousarray(np.array(x.astype(mx.float32)), dtype="<f4")


def diff_count_bf16(a: mx.array, b: mx.array) -> int:
    return int((raw(a) != raw(b)).sum())


def diff_count_f32(a: mx.array, b: mx.array) -> int:
    return int((raw_f32(a).view(np.uint32) != raw_f32(b).view(np.uint32)).sum())


def sha256_bytes(arr: np.ndarray) -> bytes:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).digest()


def checksum(*arrays: mx.array) -> bytes:
    s = np.uint64(0)
    for a in arrays:
        if a.dtype == mx.uint32:
            v = np.array(a, dtype=np.uint32).ravel().astype(np.uint64)
        elif a.dtype == mx.float32:
            v = np.array(a, dtype="<f4").view(np.uint32).ravel().astype(np.uint64)
        else:
            v = raw(a).ravel().astype(np.uint64)
        idx = np.arange(1, v.size + 1, dtype=np.uint64)
        with np.errstate(over="ignore"):
            s = np.uint64(s + np.sum(v * idx, dtype=np.uint64))
    return struct.pack("<Q", int(s))


_RMS_INV_KERNELS: dict[int, object] = {}


def mlx_rms_inv(x_bf16: mx.array, eps: float = EPS) -> mx.array:
    """Compute MLX 0.33.0's `rms_single_row` F32 `inv` for axis D in {128, 256, 2048},
    and log any F32 bit differences against `mx.fast.rms_norm(x.astype(f32), None, eps)`."""
    d = int(x_bf16.shape[-1])
    if d not in (128, 256, 2048):
        raise ValueError(f"unsupported rms_norm axis {d}")
    lead_shape = x_bf16.shape[:-1]
    rows = int(np.prod(lead_shape))
    flat = mx.contiguous(x_bf16.reshape(rows, d))

    k = _RMS_INV_KERNELS.get(d)
    if k is None:
        tg = d // 4  # 32 for D=128, 64 for D=256, 512 for D=2048
        k = mx.fast.metal_kernel(
            name=f"mlx_rms_inv_d{d}",
            input_names=["x", "eps"],
            output_names=["inv"],
            source=r"""
                constexpr uint SIMD_SIZE = 32;
                constexpr uint N_READS = 4;
                const uint lid = thread_position_in_threadgroup.x;
                const uint lane = thread_index_in_simdgroup;
                const uint sg = simdgroup_index_in_threadgroup;
                const uint row = threadgroup_position_in_grid.y;
                threadgroup float local_sums[SIMD_SIZE];

                const device bfloat* xp = x + (size_t)row * D + lid * N_READS;
                float acc = 0.0f;
                for (uint i = 0; i < N_READS; ++i) {
                    float v = float(xp[i]);
                    acc += v * v;
                }
                acc = simd_sum(acc);
                if (D > 128) {
                    if (sg == 0) local_sums[lane] = 0.0f;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (lane == 0) local_sums[sg] = acc;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg == 0) {
                        acc = simd_sum(local_sums[lane]);
                        if (lane == 0) inv[row] = metal::precise::rsqrt(acc / float(D) + eps[0]);
                    }
                } else {
                    if (lane == 0) inv[row] = metal::precise::rsqrt(acc / float(D) + eps[0]);
                }
            """,
        )
        _RMS_INV_KERNELS[d] = k

    tg = d // 4
    inv = k(
        inputs=[flat, mx.array([eps], dtype=mx.float32)],
        template=[("D", d)],
        grid=(tg, rows, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(rows,)],
        output_dtypes=[mx.float32],
    )[0]
    ref_normed = mx.fast.rms_norm(flat.astype(mx.float32), None, eps)
    got_normed = flat.astype(mx.float32) * inv[:, None]
    mx.eval(inv, ref_normed, got_normed)
    diffs = diff_count_f32(got_normed, ref_normed)
    if diffs != 0:
        print(
            f"[WARN mlx_rms_inv D={d}] vs mx.fast.rms_norm F32 diffs={diffs}/{rows * d}"
        )
    return inv.reshape(*lead_shape)


_HC_PREFILL_INV_KERNEL: object | None = None


def hc_fused_prefill_inv(x_bf16: mx.array, eps: float = EPS) -> mx.array:
    """Compute oMLX `hc_fused._NP_SOURCE` exact F32 `inv` (256 threads x 8 strided,
    `metal::precise::rsqrt`)."""
    global _HC_PREFILL_INV_KERNEL
    rows = int(x_bf16.shape[0])
    if _HC_PREFILL_INV_KERNEL is None:
        _HC_PREFILL_INV_KERNEL = mx.fast.metal_kernel(
            name="omlx_hc_prefill_inv",
            input_names=["x", "eps"],
            output_names=["inv"],
            source=r"""
                const uint row = threadgroup_position_in_grid.z;
                const uint s = threadgroup_position_in_grid.y;
                const uint t = thread_index_in_threadgroup;
                const uint sg = simdgroup_index_in_threadgroup;
                const uint lane = thread_index_in_simdgroup;
                threadgroup float part[8];
                constexpr int PER = (H + 255) / 256;
                const device bfloat* xp = x + (size_t)row * K + (size_t)s * H;
                float ss = 0.0f;
                for (int i = 0; i < PER; ++i) {
                    const int k = t + i * 256;
                    float v = (k < H) ? float(xp[k]) : 0.0f;
                    ss += v * v;
                }
                ss = simd_sum(ss);
                if (lane == 0) part[sg] = ss;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (t == 0) {
                    float tot = 0.0f;
                    for (int i = 0; i < 8; ++i) tot += part[i];
                    inv[(size_t)row * 4 + s] = metal::precise::rsqrt(tot / float(H) + eps[0]);
                }
            """,
        )
    inv = _HC_PREFILL_INV_KERNEL(
        inputs=[mx.contiguous(x_bf16.reshape(rows, K)), mx.array([eps], dtype=mx.float32)],
        template=[("K", K), ("H", H)],
        grid=(256, HC, rows),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, HC)],
        output_dtypes=[mx.float32],
    )[0]
    mx.eval(inv)
    return inv


def gen_sigtab() -> tuple[bytes, dict]:
    """Record all 65,536 GPU BF16 sigmoid entries for stock HC prefill, F32 MLX, and BF16 MLX."""
    encs = mx.arange(65536, dtype=mx.uint32).astype(mx.uint16)
    xs = encs.view(mx.bfloat16)

    sig_steps = mx.sigmoid(xs)
    sig_f32_mlx = mx.sigmoid(xs.astype(mx.float32)).astype(mx.bfloat16)

    # Exact formula from oMLX hc_fused.py:545,582 and hc_prefill_nax.py:692,737:
    #   bfloat(1.0f / (1.0f + metal::exp(-float(x))))
    hc_sig_kernel = mx.fast.metal_kernel(
        name="stock_hc_sigmoid_f32_once",
        input_names=["x"],
        output_names=["y"],
        source=r"""
            uint i = thread_position_in_grid.x;
            float xf = float(x[i]);
            y[i] = bfloat(1.0f / (1.0f + metal::exp(-xf)));
        """,
    )
    sig_f32_once = hc_sig_kernel(
        inputs=[xs],
        grid=(65536, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(65536,)],
        output_dtypes=[mx.bfloat16],
    )[0]
    mx.eval(sig_steps, sig_f32_mlx, sig_f32_once)

    r_once = raw(sig_f32_once)
    r_f32 = raw(sig_f32_mlx)
    r_steps = raw(sig_steps)

    # Compare non-NaN entries across all three GPU tables and host float32 exp.
    enc_np = np.arange(65536, dtype=np.uint16)
    is_nan = (enc_np & 0x7FFF) > 0x7F80
    non_nan = ~is_nan
    diff_once_vs_steps = int(((r_once != r_steps) & non_nan).sum())
    diff_once_vs_f32mlx = int(((r_once != r_f32) & non_nan).sum())
    diff_f32mlx_vs_steps = int(((r_f32 != r_steps) & non_nan).sum())

    x_f32_host = (enc_np.astype(np.uint32) << np.uint32(16)).view(np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        host_val = (np.float32(1.0) / (np.float32(1.0) + np.exp(-x_f32_host))).astype(np.float32)
    # Round-to-nearest-even f32 -> bf16 on host
    u32 = host_val.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    host_bf16 = ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16)
    diff_once_vs_host = int(((r_once != host_bf16) & non_nan).sum())
    diff_f32mlx_vs_host = int(((r_f32 != host_bf16) & non_nan).sum())
    host_diff_idx = np.flatnonzero((r_once != host_bf16) & non_nan)
    host_diff_detail = [
        f"0x{int(i):04x}(gpu=0x{int(r_once[i]):04x},host=0x{int(host_bf16[i]):04x})"
        for i in host_diff_idx[:16]
    ]

    print(
        f"[Sigtab 65536 GPU] once_vs_steps={diff_once_vs_steps}, "
        f"once_vs_f32mlx={diff_once_vs_f32mlx}, f32mlx_vs_steps={diff_f32mlx_vs_steps}, "
        f"once_vs_host={diff_once_vs_host}, f32mlx_vs_host={diff_f32mlx_vs_host}"
        + (f", host_diffs=[{', '.join(host_diff_detail)}]" if host_diff_detail else "")
    )
    payload = r_once.tobytes() + r_f32.tobytes() + r_steps.tobytes()
    return payload, {
        "once_vs_steps": diff_once_vs_steps,
        "once_vs_f32mlx": diff_once_vs_f32mlx,
        "once_vs_host": diff_once_vs_host,
    }


def make_ple_inputs():
    key = signed(SEED_PLE_KEY, 4096, 2.0**-10, ROWS, K)
    value = signed(SEED_PLE_VALUE, 4096, 2.0**-10, ROWS, H)
    stream_in = signed(SEED_PLE_STREAM, 4096, 2.0**-10, ROWS, K)
    nk_w = signed(SEED_PLE_NK, 1024, 2.0**-11, K)
    nq_w = signed(SEED_PLE_NQ, 1024, 2.0**-11, K)
    nc_w = signed(SEED_PLE_NC, 1024, 2.0**-11, K)
    mx.eval(key, value, stream_in, nk_w, nq_w, nc_w)
    return key, value, stream_in, nk_w, nq_w, nc_w


def run_stock_ple(
    key: mx.array,
    value: mx.array,
    stream_in: mx.array,
    norm_key: L.Qwen4ExpRMSNorm,
    norm_query: L.Qwen4ExpRMSNorm,
    norm_conv: L.Qwen4ExpRMSNorm,
) -> tuple[mx.array, mx.array, mx.array]:
    """Exact stock `Qwen4ExpPLELayer.__call__` lines 6344-6365."""
    m = int(key.shape[0])
    keys = norm_key(key.reshape(1, m, K)).reshape(1, m, HC, H)
    queries = norm_query(stream_in.reshape(1, m, K)).reshape(1, m, HC, H)
    gate_pre = mx.sum(keys * queries, axis=-1, keepdims=True) / math.sqrt(H)
    gate = mx.sign(gate_pre) * mx.sqrt(mx.maximum(mx.abs(gate_pre), 1e-6))
    gv = (mx.sigmoid(gate) * value.reshape(1, m, H)[..., None, :]).reshape(m, K)
    gvn = norm_conv(gv.reshape(1, m, K)).reshape(m, K)
    return gv, gvn, gate_pre.reshape(m, HC)


def gen_ple() -> tuple[bytes, list[mx.array]]:
    key, value, stream_in, nk_w, nq_w, nc_w = make_ple_inputs()
    norm_key = L.Qwen4ExpRMSNorm(K, group_size=H, eps=EPS)
    norm_query = L.Qwen4ExpRMSNorm(K, group_size=H, eps=EPS)
    norm_conv = L.Qwen4ExpRMSNorm(K, group_size=H, eps=EPS)
    norm_key.weight = nk_w
    norm_query.weight = nq_w
    norm_conv.weight = nc_w

    gv_all, gvn_all, gate_pre_all = run_stock_ple(
        key, value, stream_in, norm_key, norm_query, norm_conv
    )
    mx.eval(gv_all, gvn_all, gate_pre_all)

    inv_k = mlx_rms_inv(key.reshape(ROWS, HC, H))
    inv_q = mlx_rms_inv(stream_in.reshape(ROWS, HC, H))
    inv_c = mlx_rms_inv(gv_all.reshape(ROWS, HC, H))

    chunks = [
        raw_f32(inv_k).tobytes(),
        raw_f32(inv_q).tobytes(),
        raw_f32(inv_c).tobytes(),
    ]
    gv_raw = raw(gv_all)
    gvn_raw = raw(gvn_all)
    gv_row_diffs = 0
    gvn_row_diffs = 0
    for m in ROW_COUNTS:
        if m == ROWS:
            chunks.append(sha256_bytes(gv_raw))
            chunks.append(sha256_bytes(gvn_raw))
        else:
            gv_m, gvn_m, _ = run_stock_ple(
                key[:m], value[:m], stream_in[:m], norm_key, norm_query, norm_conv
            )
            mx.eval(gv_m, gvn_m)
            gv_m_raw = raw(gv_m)
            gvn_m_raw = raw(gvn_m)
            gv_row_diffs += int((gv_m_raw != gv_raw[:m]).sum())
            gvn_row_diffs += int((gvn_m_raw != gvn_raw[:m]).sum())
            chunks.append(sha256_bytes(gv_m_raw))
            chunks.append(sha256_bytes(gvn_m_raw))

    gp = raw_f32(gate_pre_all)
    n_pos = int((gp > 0).sum())
    n_neg = int((gp < 0).sum())
    print(
        f"[PLE] M=1..512 row_inv_diffs=(gv={gv_row_diffs}, gvn={gvn_row_diffs}); "
        f"gate_pre pos={n_pos} neg={n_neg} min={float(gp.min()):.4f} max={float(gp.max()):.4f}"
    )

    for r in SAMPLE_ROWS:
        chunks.append(gv_raw[r].tobytes())
        chunks.append(gvn_raw[r].tobytes())
    return b"".join(chunks), [key, value, stream_in, nk_w, nq_w, nc_w]


def build_stock_attn() -> L.Qwen4ExpAttention:
    """Instantiate real `L.Qwen4ExpAttention` with compact hidden_size=64 (unused linears < 2 MB)
    and exact Qwen4-oQ4e attention & indexer dimensions."""
    cfg = TextConfig(
        model_type="qwen4_exp",
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=ATTN_HQ,
        num_key_value_heads=ATTN_HKV,
        head_dim=ATTN_HD,
        linear_num_value_heads=GDN_HV,
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_value_head_dim=GDN_DV,
        linear_conv_kernel_dim=4,
        num_experts=1,
        num_experts_per_tok=1,
        shared_expert_intermediate_size=64,
        moe_intermediate_size=64,
        rms_norm_eps=EPS,
        vocab_size=64,
        max_position_embeddings=262144,
        hc_count=HC,
        hc_lowrank=64,
        indexer_n_heads=IDX_NH,
        indexer_kv_heads=IDX_KVH,
        indexer_head_dim=IDX_HD,
        indexer_budget=2048,
        indexer_compress_ratio=IDX_RATIO,
        rope_parameters={
            "type": "default",
            "mrope_section": [11, 11, 10],
            "rope_theta": int(ROPE_THETA),
            "partial_rotary_factor": 0.25,
        },
    )
    attn = L.Qwen4ExpAttention(cfg)
    if attn.rotary_emb.dim != ATTN_ROT:
        raise ValueError(f"unexpected rotary_emb.dim={attn.rotary_emb.dim}, want {ATTN_ROT}")
    return attn


def gen_attn(attn: L.Qwen4ExpAttention) -> tuple[bytes, list[mx.array]]:
    q_proj = signed(SEED_ATTN_Q, 4096, 2.0**-10, ROWS, ATTN_HQ * 2 * ATTN_HD)
    k_proj = signed(SEED_ATTN_K, 4096, 2.0**-10, ROWS, ATTN_HKV * ATTN_HD)
    v_proj = signed(SEED_ATTN_V, 4096, 2.0**-10, ROWS, ATTN_HKV * ATTN_HD)
    q_norm_delta = signed(SEED_ATTN_QN, 1024, 2.0**-11, ATTN_HD)
    k_norm_delta = signed(SEED_ATTN_KN, 1024, 2.0**-11, ATTN_HD)
    q_scale_f32 = 1.0 + q_norm_delta.astype(mx.float32)
    k_scale_f32 = 1.0 + k_norm_delta.astype(mx.float32)
    mx.eval(q_proj, k_proj, v_proj, q_norm_delta, k_norm_delta, q_scale_f32, k_scale_f32)

    attn.q_norm.weight = q_norm_delta
    attn.k_norm.weight = k_norm_delta

    inv_freq = attn.rotary_emb.inv_freq
    inv_freq_f64 = mx.array(
        [1.0 / (ROPE_THETA ** (2.0 * i / ATTN_ROT)) for i in range(ATTN_ROT // 2)],
        dtype=mx.float32,
    )
    pos_selector = attn.rotary_emb.position_selector
    mx.eval(inv_freq, inv_freq_f64, pos_selector)

    inv_freq_raw = raw_f32(inv_freq)
    if inv_freq_raw.shape != (ATTN_ROT // 2,):
        raise ValueError(f"unexpected inv_freq shape {inv_freq_raw.shape}")
    stock_u32 = inv_freq_raw.view(np.uint32)
    f64_u32 = raw_f32(inv_freq_f64).view(np.uint32)
    inv_freq_diff_idx = np.flatnonzero(stock_u32 != f64_u32)
    inv_freq_detail = [
        f"[{int(i)}]:stock=0x{int(stock_u32[i]):08x},f64=0x{int(f64_u32[i]):08x}"
        for i in inv_freq_diff_idx[:8]
    ]
    print(
        f"[Attn inv_freq] stock_vs_f64_diffs={len(inv_freq_diff_idx)}/{ATTN_ROT // 2}"
        + (f" ({', '.join(inv_freq_detail)})" if inv_freq_detail else "")
        + f"; pos_selector={np.array(pos_selector).tolist()}"
    )

    q_part = q_proj.reshape(ROWS, ATTN_HQ, 2, ATTN_HD)[:, :, 0, :]
    g_part = q_proj.reshape(ROWS, ATTN_HQ, 2, ATTN_HD)[:, :, 1, :]
    gate_sig = mx.sigmoid(g_part).reshape(ROWS, ATTN_HQ * ATTN_HD)
    mx.eval(gate_sig)

    inv_q = mlx_rms_inv(q_part)  # [ROWS, ATTN_HQ]
    inv_k = mlx_rms_inv(k_proj.reshape(ROWS, ATTN_HKV, ATTN_HD))  # [ROWS, ATTN_HKV]

    # Pre-check eager Q/K norms once for diagnostic comparison against attn_fused.prep_qk.
    q_norm_eager = attn.q_norm(q_part.reshape(1, ROWS, ATTN_HQ, ATTN_HD)).transpose(0, 2, 1, 3)
    k_norm_eager = attn.k_norm(k_proj.reshape(1, ROWS, ATTN_HKV, ATTN_HD)).transpose(0, 2, 1, 3)
    mx.eval(q_norm_eager, k_norm_eager)

    chunks = [inv_freq_raw.tobytes(), raw_f32(inv_q).tobytes(), raw_f32(inv_k).tobytes()]
    gate_raw = raw(gate_sig)
    for m in ROW_COUNTS:
        chunks.append(sha256_bytes(gate_raw[:m]))

    sample_chunks: list[bytes] = []
    for pos0 in POS_STARTS:
        pos_full = mx.contiguous(
            mx.tile(mx.arange(pos0, pos0 + ROWS, dtype=mx.int32)[None, None, :], (3, 1, 1))
        )
        q_rot, k_rot = attn_fused.prep_qk(
            q_proj,
            k_proj,
            q_scale_f32,
            k_scale_f32,
            EPS,
            pos_full,
            inv_freq,
            pos_selector,
            heads=ATTN_HQ,
            kv_heads=ATTN_HKV,
            rotary_dim=ATTN_ROT,
            rope_scale=1.0,
        )
        q_eager, k_eager = attn.rotary_emb.apply_rotary(
            q_norm_eager, k_norm_eager, pos_full, unsqueeze_dim=1
        )
        mx.eval(q_rot, k_rot, q_eager, k_eager)
        q_eager_diffs = diff_count_bf16(q_rot, q_eager)
        k_eager_diffs = diff_count_bf16(k_rot, k_eager)

        q_raw = raw(q_rot)  # [1, HQ, ROWS, D]
        k_raw = raw(k_rot)  # [1, KH, ROWS, D]
        q_row_diffs = 0
        k_row_diffs = 0
        for m in ROW_COUNTS:
            if m == ROWS:
                chunks.append(sha256_bytes(q_raw))
                chunks.append(sha256_bytes(k_raw))
            else:
                pos_m = mx.contiguous(
                    mx.tile(mx.arange(pos0, pos0 + m, dtype=mx.int32)[None, None, :], (3, 1, 1))
                )
                qm, km = attn_fused.prep_qk(
                    mx.contiguous(q_proj[:m]),
                    mx.contiguous(k_proj[:m]),
                    q_scale_f32,
                    k_scale_f32,
                    EPS,
                    pos_m,
                    inv_freq,
                    pos_selector,
                    heads=ATTN_HQ,
                    kv_heads=ATTN_HKV,
                    rotary_dim=ATTN_ROT,
                    rope_scale=1.0,
                )
                mx.eval(qm, km)
                qm_raw = raw(qm)
                km_raw = raw(km)
                q_row_diffs += int((qm_raw != q_raw[:, :, :m, :]).sum())
                k_row_diffs += int((km_raw != k_raw[:, :, :m, :]).sum())
                chunks.append(sha256_bytes(qm_raw))
                chunks.append(sha256_bytes(km_raw))

        for r in (0, 16):
            sample_chunks.append(np.ascontiguousarray(q_raw[0, :, r, :]).tobytes())
            sample_chunks.append(np.ascontiguousarray(k_raw[0, :, r, :]).tobytes())
        print(
            f"[Attn Q/K] pos0={pos0} (end={pos0 + ROWS - 1}): "
            f"prep_qk_vs_eager=(Q={q_eager_diffs}, K={k_eager_diffs}), "
            f"row_inv_diffs=(Q={q_row_diffs}, K={k_row_diffs})"
        )

    chunks.extend(sample_chunks)
    return b"".join(chunks), [q_proj, k_proj, v_proj, q_norm_delta, k_norm_delta]


def gen_indexer(attn: L.Qwen4ExpAttention) -> tuple[bytes, list[mx.array]]:
    idx = attn.indexer

    # ── Index Q (`QsaPrepIdxQ`) ──────────────────────────────────────────────
    qk = signed(SEED_IDX_QK, 4096, 2.0**-10, 1, ROWS, IDX_C)
    idx_qn_delta = signed(SEED_IDX_QN, 1024, 2.0**-11, IDX_HD)
    mx.eval(qk, idx_qn_delta)
    idx.q_layernorm.weight = idx_qn_delta

    q_raw = qk[:, :, : IDX_NH * IDX_HD].reshape(1, ROWS, IDX_NH, IDX_HD)
    inv_iq = mlx_rms_inv(q_raw.reshape(ROWS, IDX_NH, IDX_HD))  # [ROWS, 4]

    iq_normed = idx.q_layernorm(q_raw).transpose(0, 2, 1, 3)  # [1, 4, ROWS, 128]
    pos_off0 = mx.arange(0, ROWS, dtype=mx.int32)[None, :]
    pos_off2048 = mx.arange(2048, 2048 + ROWS, dtype=mx.int32)[None, :]
    iq_rot0 = idx._apply_rope(iq_normed, pos_off0)
    iq_rot2048 = idx._apply_rope(iq_normed, pos_off2048)
    mx.eval(iq_normed, iq_rot0, iq_rot2048)

    iq_n_raw = raw(iq_normed)  # [1, 4, ROWS, 128]
    iq_r0_raw = raw(iq_rot0)
    iq_r2048_raw = raw(iq_rot2048)

    chunks = [raw_f32(inv_iq).tobytes()]
    iq_n_row_diffs = 0
    iq_r0_row_diffs = 0
    iq_r2048_row_diffs = 0
    for m in ROW_COUNTS:
        if m == ROWS:
            chunks.append(sha256_bytes(iq_n_raw))
            chunks.append(sha256_bytes(iq_r0_raw))
            chunks.append(sha256_bytes(iq_r2048_raw))
        else:
            qm = idx.q_layernorm(q_raw[:, :m]).transpose(0, 2, 1, 3)
            qrm0 = idx._apply_rope(qm, pos_off0[:, :m])
            qrm2048 = idx._apply_rope(qm, pos_off2048[:, :m])
            mx.eval(qm, qrm0, qrm2048)
            qm_raw = raw(qm)
            qrm0_raw = raw(qrm0)
            qrm2048_raw = raw(qrm2048)
            iq_n_row_diffs += int((qm_raw != iq_n_raw[:, :, :m, :]).sum())
            iq_r0_row_diffs += int((qrm0_raw != iq_r0_raw[:, :, :m, :]).sum())
            iq_r2048_row_diffs += int((qrm2048_raw != iq_r2048_raw[:, :, :m, :]).sum())
            chunks.append(sha256_bytes(qm_raw))
            chunks.append(sha256_bytes(qrm0_raw))
            chunks.append(sha256_bytes(qrm2048_raw))
    # Diagnostic sample: first 17 rows of normed and rot0
    chunks.append(np.ascontiguousarray(iq_n_raw[:, :, :17, :]).tobytes())
    chunks.append(np.ascontiguousarray(iq_r0_raw[:, :, :17, :]).tobytes())
    print(
        f"[Index Q] M=1..512 row_inv_diffs="
        f"(normed={iq_n_row_diffs}, rot0={iq_r0_row_diffs}, rot2048={iq_r2048_row_diffs})"
    )

    # ── Index K (`QsaPoolKPrepWithTail`, `QsaPoolKPrep`, `QsaScoreDecode`) ───
    raw_tail = signed(SEED_IDX_K_TAIL, 4096, 2.0**-10, IDX_TAIL_LEN, IDX_HD)
    k_raw = signed(SEED_IDX_K_RAW, 4096, 2.0**-10, ROWS, IDX_HD)
    idx_kn_delta = signed(SEED_IDX_KN, 1024, 2.0**-11, IDX_HD)
    k_blks_raw = signed(SEED_IDX_K_BLKS, 4096, 2.0**-10, IDX_BLK_COUNT * IDX_RATIO, IDX_HD)
    mx.eval(raw_tail, k_raw, idx_kn_delta, k_blks_raw)
    idx.k_layernorm.weight = idx_kn_delta

    # Part 1: tail(3) + k_raw(512) -> 515 rows -> 128 complete blocks
    cat_tail = mx.concatenate([raw_tail, k_raw], axis=0)[None, :, :]  # [1, 515, 128]
    mean_tail = (
        mx.mean(
            cat_tail[:, : IDX_TAIL_BLOCKS * IDX_RATIO]
            .reshape(1, IDX_TAIL_BLOCKS, IDX_RATIO, IDX_HD)
            .astype(mx.float32),
            axis=-2,
        )
        .astype(mx.bfloat16)
    )
    inv_ik_tail = mlx_rms_inv(mean_tail.reshape(IDX_TAIL_BLOCKS, IDX_HD))
    ik_tail_normed = idx.k_layernorm(mean_tail)[0]  # [128, 128]

    pos_tail0 = mx.arange(0, IDX_TAIL_LEN + ROWS, dtype=mx.int32)[None, :]
    pos_tail2048 = mx.arange(2048, 2048 + IDX_TAIL_LEN + ROWS, dtype=mx.int32)[None, :]
    ik_tail_rot0 = qsa_fast.pool_completed_index_keys(
        cat_tail,
        pos_tail0,
        compress_ratio=IDX_RATIO,
        index_key_norm=idx.k_layernorm,
        apply_index_rope=idx._apply_rope,
    )[0]
    ik_tail_rot2048 = qsa_fast.pool_completed_index_keys(
        cat_tail,
        pos_tail2048,
        compress_ratio=IDX_RATIO,
        index_key_norm=idx.k_layernorm,
        apply_index_rope=idx._apply_rope,
    )[0]
    mx.eval(ik_tail_normed, ik_tail_rot0, ik_tail_rot2048)

    # Diagnostic cross-check: norm-then-rope identity
    ik_tail_rot0_check = idx._apply_rope(
        ik_tail_normed[None, None, :, :],
        mx.arange(0, IDX_TAIL_BLOCKS * IDX_RATIO, IDX_RATIO, dtype=mx.int32)[None, :],
    )[0, 0]
    mx.eval(ik_tail_rot0_check)
    ik_tail_check_diffs = diff_count_bf16(ik_tail_rot0, ik_tail_rot0_check)

    # Part 2: 512 complete blocks (t_len=0, 2048 raw rows) for M_blocks in ROW_COUNTS
    cat_blks = k_blks_raw[None, :, :]  # [1, 2048, 128]
    mean_blks = (
        mx.mean(
            cat_blks.reshape(1, IDX_BLK_COUNT, IDX_RATIO, IDX_HD).astype(mx.float32),
            axis=-2,
        )
        .astype(mx.bfloat16)
    )
    inv_ik_blks = mlx_rms_inv(mean_blks.reshape(IDX_BLK_COUNT, IDX_HD))
    ik_blks_normed = idx.k_layernorm(mean_blks)[0]  # [512, 128]
    pos_blks0 = mx.arange(0, IDX_BLK_COUNT * IDX_RATIO, dtype=mx.int32)[None, :]
    ik_blks_rot0 = qsa_fast.pool_completed_index_keys(
        cat_blks,
        pos_blks0,
        compress_ratio=IDX_RATIO,
        index_key_norm=idx.k_layernorm,
        apply_index_rope=idx._apply_rope,
    )[0]
    mx.eval(ik_blks_normed, ik_blks_rot0)

    ik_blks_n_raw = raw(ik_blks_normed)
    ik_blks_r0_raw = raw(ik_blks_rot0)

    chunks.extend(
        [
            raw_f32(inv_ik_tail).tobytes(),
            raw(ik_tail_normed).tobytes(),
            raw(ik_tail_rot0).tobytes(),
            raw(ik_tail_rot2048).tobytes(),
            raw_f32(inv_ik_blks).tobytes(),
        ]
    )
    ik_blk_n_row_diffs = 0
    ik_blk_r0_row_diffs = 0
    for nb in ROW_COUNTS:
        if nb == IDX_BLK_COUNT:
            chunks.append(sha256_bytes(ik_blks_n_raw))
            chunks.append(sha256_bytes(ik_blks_r0_raw))
        else:
            cat_nb = cat_blks[:, : nb * IDX_RATIO]
            mean_nb = (
                mx.mean(
                    cat_nb.reshape(1, nb, IDX_RATIO, IDX_HD).astype(mx.float32),
                    axis=-2,
                )
                .astype(mx.bfloat16)
            )
            ik_nb_n = idx.k_layernorm(mean_nb)[0]
            ik_nb_r0 = qsa_fast.pool_completed_index_keys(
                cat_nb,
                pos_blks0[:, : nb * IDX_RATIO],
                compress_ratio=IDX_RATIO,
                index_key_norm=idx.k_layernorm,
                apply_index_rope=idx._apply_rope,
            )[0]
            mx.eval(ik_nb_n, ik_nb_r0)
            nb_n_raw = raw(ik_nb_n)
            nb_r0_raw = raw(ik_nb_r0)
            ik_blk_n_row_diffs += int((nb_n_raw != ik_blks_n_raw[:nb]).sum())
            ik_blk_r0_row_diffs += int((nb_r0_raw != ik_blks_r0_raw[:nb]).sum())
            chunks.append(sha256_bytes(nb_n_raw))
            chunks.append(sha256_bytes(nb_r0_raw))
    chunks.append(ik_blks_n_raw[:17].tobytes())
    print(
        f"[Index K] tail(3)+512 ({IDX_TAIL_BLOCKS} blks) check_diffs={ik_tail_check_diffs}; "
        f"512-blk row_inv_diffs=(normed={ik_blk_n_row_diffs}, rot0={ik_blk_r0_row_diffs})"
    )

    return b"".join(chunks), [qk, idx_qn_delta, raw_tail, k_raw, idx_kn_delta, k_blks_raw]


def gen_hc_prefill_norm() -> tuple[bytes, list[mx.array]]:
    h_in = signed(SEED_HC_HIN, 4096, 2.0**-10, ROWS, K)
    nw_delta = signed(SEED_HC_NW, 1024, 2.0**-11, K)
    prev_out = signed(SEED_HC_PREV_OUT, 4096, 2.0**-10, ROWS, H)
    prev_inj = signed(SEED_HC_PREV_INJ, 2048, 2.0**-10, ROWS, HC)
    mx.eval(h_in, nw_delta, prev_out, prev_inj)

    hc_norm = L.Qwen4ExpRMSNorm(K, group_size=H, eps=EPS)
    hc_norm.weight = nw_delta
    stub_mod = SimpleNamespace(hc_norm=hc_norm)

    # 1. Canonical Qwen4ExpRMSNorm (512x4 MLX rms_norm) — no_write & with_write
    h_next_canon = L._hc_write(h_in.reshape(1, ROWS, K), prev_out.reshape(1, ROWS, H), prev_inj.reshape(1, ROWS, HC)).reshape(ROWS, K)
    xn_canon_nw = hc_norm(h_in.reshape(1, ROWS, K)).reshape(ROWS, K)
    xn_canon_w = hc_norm(h_next_canon.reshape(1, ROWS, K)).reshape(ROWS, K)
    mx.eval(h_next_canon, xn_canon_nw, xn_canon_w)

    inv_canon_nw = mlx_rms_inv(h_in.reshape(ROWS, HC, H))
    inv_canon_w = mlx_rms_inv(h_next_canon.reshape(ROWS, HC, H))

    # 2. oMLX hc_fused._kernel_norm(..., precise=True) & _kernel_write_norm(..., precise=True) (256x8 strided)
    xn_fused_nw = hc_fused._kernel_norm(stub_mod, h_in, ROWS, HC, H, mx.bfloat16, precise=True)
    h_next_fused, xn_fused_w = hc_fused._kernel_write_norm(
        stub_mod, h_in, prev_out, prev_inj, ROWS, HC, H, mx.bfloat16, precise=True
    )
    mx.eval(xn_fused_nw, h_next_fused, xn_fused_w)
    h_next_fused_vs_canon = diff_count_bf16(h_next_fused, h_next_canon)

    inv_fused_nw = hc_fused_prefill_inv(h_in)
    inv_fused_w = hc_fused_prefill_inv(h_next_fused)
    scale_f32 = (1.0 + nw_delta.astype(mx.float32)).reshape(1, HC, H)
    check_nw = (
        h_in.reshape(ROWS, HC, H).astype(mx.float32) * inv_fused_nw[:, :, None] * scale_f32
    ).astype(mx.bfloat16).reshape(ROWS, K)
    check_w = (
        h_next_fused.reshape(ROWS, HC, H).astype(mx.float32) * inv_fused_w[:, :, None] * scale_f32
    ).astype(mx.bfloat16).reshape(ROWS, K)
    mx.eval(check_nw, check_w)
    inv_check_nw_diffs = diff_count_bf16(check_nw, xn_fused_nw)
    inv_check_w_diffs = diff_count_bf16(check_w, xn_fused_w)

    hnext_raw = raw(h_next_canon)
    cnw_raw = raw(xn_canon_nw)
    cw_raw = raw(xn_canon_w)
    fnw_raw = raw(xn_fused_nw)
    fw_raw = raw(xn_fused_w)

    chunks = [
        raw_f32(inv_canon_nw).tobytes(),
        raw_f32(inv_canon_w).tobytes(),
        raw_f32(inv_fused_nw).tobytes(),
        raw_f32(inv_fused_w).tobytes(),
    ]
    hc_row_diffs = [0, 0, 0, 0, 0]
    for m in ROW_COUNTS:
        if m == ROWS:
            chunks.append(sha256_bytes(hnext_raw))
            chunks.append(sha256_bytes(cnw_raw))
            chunks.append(sha256_bytes(cw_raw))
            chunks.append(sha256_bytes(fnw_raw))
            chunks.append(sha256_bytes(fw_raw))
        else:
            hi_m = mx.contiguous(h_in[:m])
            po_m = mx.contiguous(prev_out[:m])
            pi_m = mx.contiguous(prev_inj[:m])
            hn_m = L._hc_write(hi_m.reshape(1, m, K), po_m.reshape(1, m, H), pi_m.reshape(1, m, HC)).reshape(m, K)
            cnw_m = hc_norm(hi_m.reshape(1, m, K)).reshape(m, K)
            cw_m = hc_norm(hn_m.reshape(1, m, K)).reshape(m, K)
            fnw_m = hc_fused._kernel_norm(stub_mod, hi_m, m, HC, H, mx.bfloat16, precise=True)
            _, fw_m = hc_fused._kernel_write_norm(
                stub_mod, hi_m, po_m, pi_m, m, HC, H, mx.bfloat16, precise=True
            )
            mx.eval(hn_m, cnw_m, cw_m, fnw_m, fw_m)
            for idx_k, (arr_m, full_r) in enumerate(
                ((hn_m, hnext_raw), (cnw_m, cnw_raw), (cw_m, cw_raw), (fnw_m, fnw_raw), (fw_m, fw_raw))
            ):
                r_m = raw(arr_m)
                hc_row_diffs[idx_k] += int((r_m != full_r[:m]).sum())
                chunks.append(sha256_bytes(r_m))

    sum_order_diffs = int((cnw_raw != fnw_raw).sum())
    print(
        f"[HC Prefill Norm] M=1..512 row_inv_diffs={tuple(hc_row_diffs)}; "
        f"h_next_fused_vs_canon={h_next_fused_vs_canon}, "
        f"inv_check_diffs=(nw={inv_check_nw_diffs}, w={inv_check_w_diffs}); "
        f"canon(512x4)_vs_hc_fused(256x8)={sum_order_diffs}/{ROWS * K} ({sum_order_diffs / (ROWS * K):.3e})"
    )
    for r in SAMPLE_ROWS:
        chunks.append(cnw_raw[r].tobytes())
        chunks.append(fnw_raw[r].tobytes())
    return b"".join(chunks), [h_in, nw_delta, prev_out, prev_inj]


def gen_gdn_norm_gate() -> tuple[bytes, list[mx.array]]:
    y_in = signed(SEED_GDN_Y, 4096, 2.0**-10, ROWS, GDN_HV, GDN_DV)
    # Wider z range [-8, +8) so BF16-rounded sigmoid differs visibly from F32 sigmoid.
    z_in = signed(SEED_GDN_Z, 4096, 2.0**-8, ROWS, GDN_HV, GDN_DV)
    norm_w = signed(SEED_GDN_NW, 1024, 2.0**-10, GDN_DV, bias=1.0)
    mx.eval(y_in, z_in, norm_w)

    mod = L.Qwen4ExpRMSNormGated(GDN_DV, eps=EPS, activation="sigmoid")
    mod.weight = norm_w

    out_all = mod(y_in, z_in)
    mx.eval(out_all)

    # Cross-check against oMLX fused prefill norm-gate kernel and decode norm-gate kernel!
    _, prefill_ng = gdn_pw._qwen4_prefill_kernels()
    eps_arr = mx.array(EPS, dtype=mx.float32)
    out_omlx = prefill_ng(
        inputs=[y_in[None], z_in.reshape(1, ROWS, GDN_HV * GDN_DV), norm_w, eps_arr],
        template=[("T", mx.bfloat16), ("HV", GDN_HV), ("DV", GDN_DV)],
        grid=(32, ROWS, GDN_HV),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, ROWS, GDN_HV * GDN_DV)],
        output_dtypes=[mx.bfloat16],
    )[0].reshape(ROWS, GDN_HV, GDN_DV)
    out_dec0 = gdn_pw._qwen4_norm_gate(
        mx.contiguous(y_in[:1])[None],
        mx.contiguous(z_in[:1]).reshape(1, 1, GDN_HV * GDN_DV),
        norm_w,
        eps_arr,
        GDN_HV,
        GDN_DV,
    ).reshape(1, GDN_HV, GDN_DV)
    mx.eval(out_omlx, out_dec0)
    omlx_prefill_diffs = diff_count_bf16(out_omlx, out_all)
    omlx_decode_diffs = diff_count_bf16(out_dec0, out_all[:1])

    inv_gdn = mlx_rms_inv(y_in)  # [ROWS, GDN_HV]

    # Diagnostic: how many outputs would differ if sigmoid were rounded to BF16 (today's bug).
    y_norm_bf = mx.fast.rms_norm(y_in, norm_w, EPS)
    wrong_out = (y_norm_bf * mx.sigmoid(z_in)).astype(mx.bfloat16)
    mx.eval(wrong_out)
    bf16_sig_diffs = diff_count_bf16(wrong_out, out_all)

    out_raw = raw(out_all)
    chunks = [raw_f32(inv_gdn).tobytes()]
    gdn_row_diffs = 0
    for m in ROW_COUNTS:
        if m == ROWS:
            chunks.append(sha256_bytes(out_raw))
        else:
            om = mod(y_in[:m], z_in[:m])
            mx.eval(om)
            om_raw = raw(om)
            gdn_row_diffs += int((om_raw != out_raw[:m]).sum())
            chunks.append(sha256_bytes(om_raw))
    for r in SAMPLE_ROWS:
        chunks.append(out_raw[r].tobytes())
    print(
        f"[GDN NormGate] M=1..512 row_inv_diffs={gdn_row_diffs}, "
        f"omlx_prefill_vs_eager={omlx_prefill_diffs}, omlx_decode_vs_eager={omlx_decode_diffs}, "
        f"bf16_sig_bug_diffs={bf16_sig_diffs}/{ROWS * GDN_HV * GDN_DV}"
    )
    return b"".join(chunks), [y_in, z_in, norm_w]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--omlx-commit", required=True)
    args = parser.parse_args(sys.argv[3:])

    arch = str(mx.device_info().get("architecture", "unknown"))
    print(f"MLX {mx.__version__} on {arch}, oMLX commit {args.omlx_commit}")
    if mx.__version__ != "0.33.0":
        raise SystemExit(f"expected MLX 0.33.0, got {mx.__version__}")

    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)

    sig_bytes, _ = gen_sigtab()
    ple_bytes, ple_inputs = gen_ple()
    attn = build_stock_attn()
    attn_bytes, attn_inputs = gen_attn(attn)
    idx_bytes, idx_inputs = gen_indexer(attn)
    hc_bytes, hc_inputs = gen_hc_prefill_norm()
    gdn_bytes, gdn_inputs = gen_gdn_norm_gate()

    all_inputs = ple_inputs + attn_inputs + idx_inputs + hc_inputs + gdn_inputs
    csum = checksum(*all_inputs)

    blob = b"".join([sig_bytes, ple_bytes, attn_bytes, idx_bytes, hc_bytes, gdn_bytes, csum])
    out_path = out_dir / "oq4e_stock_rounding.bin"
    out_path.write_bytes(blob)
    print(
        f"Wrote {out_path} ({len(blob):,} bytes, inputs_checksum=0x{struct.unpack('<Q', csum)[0]:016x})"
    )


if __name__ == "__main__":
    main()
