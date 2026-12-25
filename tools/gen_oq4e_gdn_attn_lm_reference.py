#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reference values for the oQ4e GDN, full attention, and LM head decode kernels,
from oMLX's Qwen4 on stock MLX 0.33.0.

    python -B tools/gen_oq4e_gdn_attn_lm_reference.py <oMLX source tree> tests/data [--attn-only]

Writes:
  - oq4e_decode_gdn.bin     (30-layer GDN block geometry, 1..16 rows, Q8-G64 + F32 state)
  - oq4e_decode_attn.bin    (10-layer dense full-attn geometry, 1..16 rows:
                             short context past=5 [<32 keys], Plan 1 past=65,
                             1024-key straddle past=1020 [M=8], Plan 2 past=1040;
                             SDPA reference is oMLX attn_fused.dense_sdpa_gate on stock MLX 0.33.0)
  - oq4e_decode_lm_head.bin (Q6-G64 LM head, 1..16 rows)

Weights and inputs are invented (SplitMix64 PRNG); tests/oq4e_gdn_attn_lm_fixture.zig
builds the exact same inputs and verifies the trailing u64 checksum.
"""

import hashlib
import math
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, sys.argv[1])
import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
import numpy as np  # noqa: E402

from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch  # noqa: E402

apply_mlx_vlm_qwen4_exp_compat_patch()
from mlx_vlm.models.qwen4_exp import attn_fused, language as L  # noqa: E402
from omlx.patches import qwen35_gdn_prework as gdn_pw  # noqa: E402
from omlx.patches import row_exact_qmv  # noqa: E402

ROWS = 16
H = 2048
# GDN geometry (exact Qwen4-35B-A3B-oQ4e)
GDN_HK, GDN_HV, GDN_DK, GDN_DV = 16, 32, 128, 128
GDN_C = (2 * GDN_HK + GDN_HV) * GDN_DK  # 8192
# Full attention geometry (exact Qwen4-35B-A3B-oQ4e)
ATTN_HQ, ATTN_HKV, ATTN_HD, ATTN_ROT = 16, 2, 256, 64
IDX_NH, IDX_KVH, IDX_HD = 4, 1, 128
ATTN_PAST_SHORT = 5
ATTN_PAST_P1 = 65
ATTN_PAST_STRADDLE = 1020
ATTN_STRADDLE_ROWS = 8
ATTN_PAST_P2 = 1040
ROPE_THETA = 10_000_000.0
EPS = 1e-6
# LM head geometry (real K=2048 Q6-G64, compact vocab=1024 for fixture size)
LM_VOCAB = 1024


def rand(seed, n):
    z = np.arange(seed << 32, (seed << 32) + n, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def bf16(values, *shape):
    return mx.array(values.astype(np.float32)).astype(mx.bfloat16).reshape(*shape)


def signed(seed, span, unit, *shape):
    """Multiples of `unit` in [-span / 2, span / 2) * unit."""
    n = int(np.prod(shape))
    return bf16(((rand(seed, n) % np.uint64(span)).astype(np.int64) - span // 2) * unit, *shape)


def signed_f32(seed, span, unit, *shape):
    n = int(np.prod(shape))
    vals = (((rand(seed, n) % np.uint64(span)).astype(np.int64) - span // 2) * unit).astype(np.float32)
    return mx.array(vals).reshape(*shape)


def affine(seed, bits, group, unit, *shape):
    *lead, k = shape
    n = int(np.prod(lead))
    words = mx.array((rand(seed, n * k * bits // 32) & np.uint64(0xFFFFFFFF)).astype(np.uint32))
    groups = n * k // group
    scales = (1024 + (rand(seed + 1, groups) % np.uint64(1024)).astype(np.int64)) * (unit / 1024)
    r = (rand(seed + 2, groups) % np.uint64(64)).astype(np.int64)
    if bits == 8:
        biases = -(160 + r) * unit
    elif bits == 6:
        biases = -(40 + r) * (unit / 4)
    else:
        biases = -(148 + r) * (unit / 16)
    return words.reshape(*lead, k * bits // 32), bf16(scales, *lead, k // group), bf16(biases, *lead, k // group)


def linear(seed, bits, group, unit, n, k):
    m = nn.QuantizedLinear(k, n, bias=False, group_size=group, bits=bits)
    m.weight, m.scales, m.biases = affine(seed, bits, group, unit, n, k)
    return m


def raw(x):
    return np.array(x.astype(mx.bfloat16).view(mx.uint16))


def raw_f32(x):
    return np.array(x.astype(mx.float32), dtype="<f4")


def same(a, b):
    return bool((raw(a) == raw(b)).all())


def same_f32(a, b):
    aa = np.array(a.astype(mx.float32)).view(np.uint32)
    bb = np.array(b.astype(mx.float32)).view(np.uint32)
    return bool((aa == bb).all())


def sha256_bytes(arr):
    return hashlib.sha256(arr.tobytes()).digest()


def checksum(*arrays):
    total = np.uint64(0)
    for a in arrays:
        if a.dtype == mx.uint32:
            v = np.array(a).reshape(-1).astype(np.uint64)
        elif a.dtype == mx.float32:
            v = np.array(a).view(np.uint32).reshape(-1).astype(np.uint64)
        else:
            v = raw(a).reshape(-1).astype(np.uint64)
        total += (v * np.arange(1, v.size + 1, dtype=np.uint64)).sum(dtype=np.uint64)
    return np.array([total], dtype="<u8").tobytes()


def parts_of(q):
    return q.weight, q.scales, q.biases


def check_bf16_sigmoid_exact():
    """Verify MLX's BF16 sigmoid formula across all 65,536 bit encodings."""
    encs = mx.arange(65536, dtype=mx.uint32).astype(mx.uint16)
    xs = encs.view(mx.bfloat16)
    want = mx.sigmoid(xs)
    probe = mx.fast.metal_kernel(
        name="probe_bf16_sigmoid_formula",
        input_names=["x"],
        output_names=["y_prec", "y_fast"],
        source="""
            uint i = thread_position_in_grid.x;
            bfloat xv = x[i];
            float xf = float(xv);
            float yp = 1.0f / (1.0f + metal::precise::exp(metal::abs(xf)));
            y_prec[i] = bfloat(xv < bfloat(0.0f) ? yp : 1.0f - yp);
            float yf = 1.0f / (1.0f + metal::exp(metal::abs(xf)));
            y_fast[i] = bfloat(xv < bfloat(0.0f) ? yf : 1.0f - yf);
        """,
    )
    y_prec, y_fast = probe(
        inputs=[xs],
        grid=(65536, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(65536,), (65536,)],
        output_dtypes=[mx.bfloat16, mx.bfloat16],
    )
    mx.eval(want, y_prec, y_fast)
    w = raw(want)
    p = raw(y_prec)
    f = raw(y_fast)
    is_nan = (w & 0x7FFF) > 0x7F80
    diff_prec = int(((w != p) & ~is_nan).sum())
    diff_fast = int(((w != f) & ~is_nan).sum())
    print(f"BF16 mx.sigmoid audit (65536 encodings): precise::exp diffs={diff_prec}, metal::exp diffs={diff_fast}")


def gen_gdn(out_dir: Path):
    in_qkv = linear(200, 8, 64, 2.0**-10, GDN_C, H)
    in_z = linear(210, 8, 64, 2.0**-10, GDN_HV * GDN_DV, H)
    in_b = linear(220, 8, 64, 2.0**-10, GDN_HV, H)
    in_a = linear(230, 8, 64, 2.0**-10, GDN_HV, H)
    out_proj = linear(240, 8, 64, 2.0**-10, H, GDN_HV * GDN_DV)
    conv_w = signed(250, 2048, 2.0**-10, GDN_C, 4, 1)
    a_log = signed(251, 1024, 2.0**-9, GDN_HV)
    dt_bias = signed(252, 1024, 2.0**-9, GDN_HV)
    norm_w = signed(253, 1024, 2.0**-10, GDN_DV) + mx.array(1.0, mx.bfloat16)
    conv_state0 = signed(254, 4096, 2.0**-10, 1, 3, GDN_C)
    state0 = signed_f32(255, 4096, 2.0**-11, 1, GDN_HV, GDN_DV, GDN_DK)
    x = signed(256, 4096, 2.0**-10, ROWS, H)
    mx.eval(in_qkv, in_z, in_b, in_a, out_proj, conv_w, a_log, dt_bias, norm_w, conv_state0, state0, x)

    # 1. Exact 1-row stock quantized_matmul for each projection across all 16 rows
    qkv_ref = mx.concatenate([in_qkv(x[r : r + 1]) for r in range(ROWS)], axis=0)
    z_ref = mx.concatenate([in_z(x[r : r + 1]) for r in range(ROWS)], axis=0)
    b_ref = mx.concatenate([in_b(x[r : r + 1]) for r in range(ROWS)], axis=0)
    a_ref = mx.concatenate([in_a(x[r : r + 1]) for r in range(ROWS)], axis=0)
    mx.eval(qkv_ref, z_ref, b_ref, a_ref)

    # Check oMLX grouped row_exact_qmv matches 1-row stock bit-for-bit
    g4 = row_exact_qmv.quantized_linears_tiled((in_qkv, in_z, in_b, in_a), x, 2, 4, False)
    mx.eval(g4)
    assert all(same(a, b) for a, b in zip(g4, (qkv_ref, z_ref, b_ref, a_ref))), "GDN group4 row_exact_qmv mismatch"

    # 2. Chained 1-token stock GDN steps (qwen4_decode_prework_fused -> gated_delta_kernel -> _qwen4_norm_gate)
    q_scale = mx.array(GDN_DK**-0.5, dtype=mx.bfloat16)
    eps_arr = mx.array(EPS, dtype=mx.float32)

    cs = conv_state0
    st = state0
    gated_rows = []
    conv_after = {}
    state_after = {}
    for r in range(ROWS):
        # Reference 3-launch stock path
        q, k, v, cs_ref, g, beta = gdn_pw.qwen4_decode_prework_fused(
            qkv_ref[r : r + 1][None],
            cs,
            conv_w,
            q_scale,
            b_ref[r : r + 1][None],
            a_ref[r : r + 1][None],
            a_log,
            dt_bias,
            GDN_HK,
            GDN_HV,
            GDN_DK,
            GDN_DV,
        )
        y_rec, st_ref = gdn_pw._qwen4_decode_recurrence(q, k, v, g, beta, st)
        gated_ref = gdn_pw._qwen4_norm_gate(y_rec, z_ref[r : r + 1][None], norm_w, eps_arr, GDN_HV, GDN_DV)

        # Fused 1-dispatch decode step must match 3-launch stock bit-for-bit
        cs_f, st_f, gated_f = gdn_pw.qwen4_decode_step_fused(
            qkv_ref[r : r + 1][None],
            z_ref[r : r + 1][None],
            b_ref[r : r + 1][None],
            a_ref[r : r + 1][None],
            cs,
            conv_w,
            q_scale,
            a_log,
            dt_bias,
            st,
            norm_w,
            eps_arr,
            GDN_HK,
            GDN_HV,
            GDN_DK,
            GDN_DV,
        )
        mx.eval(cs_ref, st_ref, gated_ref, cs_f, st_f, gated_f)
        assert same(cs_ref, cs_f), f"GDN step {r}: conv_out mismatch"
        assert same_f32(st_ref, st_f), f"GDN step {r}: state_out mismatch"
        assert same(gated_ref, gated_f), f"GDN step {r}: gated mismatch"

        cs, st = cs_ref, st_ref
        gated_rows.append(gated_ref.reshape(1, GDN_HV * GDN_DV))
        step_cnt = r + 1
        if step_cnt in (1, 2, 3, 4, 8, 15, 16):
            conv_after[step_cnt] = cs
            state_after[step_cnt] = st

    gated_all = mx.concatenate(gated_rows, axis=0)
    mx.eval(gated_all)

    # Verify multi-row fused verify step matches chained 1-token stock bit-for-bit for every row count
    ba_ref = mx.concatenate([b_ref, a_ref], axis=-1)
    for m in (1, 2, 3, 4, 8, 15, 16):
        cs_v, _, _, st_v, gated_v = gdn_pw.qwen4_verify_step_fused(
            (qkv_ref[:m][None], z_ref[:m][None], ba_ref[:m][None]),
            conv_state0,
            conv_w,
            q_scale,
            a_log,
            dt_bias,
            state0,
            norm_w,
            eps_arr,
            GDN_HK,
            GDN_HV,
            GDN_DK,
            GDN_DV,
            history=False,
        )
        mx.eval(cs_v, st_v, gated_v)
        assert same(cs_v, conv_after[m]), f"GDN verify m={m}: conv_out mismatch"
        assert same_f32(st_v, state_after[m]), f"GDN verify m={m}: state_out mismatch"
        assert same(gated_v.reshape(m, -1), gated_all[:m]), f"GDN verify m={m}: gated mismatch"

    # 3. Exact 1-row out_proj
    out_all = mx.concatenate([out_proj(gated_all[r : r + 1]) for r in range(ROWS)], axis=0)
    mx.eval(out_all)
    print(f"GDN reference verified 0-ULP (1..16 rows): out std={float(mx.std(out_all.astype(mx.float32))):.4f}")

    # Binary layout:
    # - qkv_ref [16, 8192] bf16
    # - z_ref   [16, 4096] bf16
    # - b_ref   [16, 32]   bf16
    # - a_ref   [16, 32]   bf16
    # - gated   [16, 4096] bf16
    # - out_all [16, 2048] bf16
    # - for m in (1, 2, 3, 4, 8, 15, 16):
    #     sha256(conv_after[m] u16 LE) [32 B]
    #     sha256(state_after[m] f32 LE) [32 B]
    # - trailing u64 inputs checksum
    chunks = [
        raw(qkv_ref).tobytes(),
        raw(z_ref).tobytes(),
        raw(b_ref).tobytes(),
        raw(a_ref).tobytes(),
        raw(gated_all).tobytes(),
        raw(out_all).tobytes(),
    ]
    for m in (1, 2, 3, 4, 8, 15, 16):
        chunks.append(sha256_bytes(raw(conv_after[m])))
        chunks.append(sha256_bytes(raw_f32(state_after[m])))
    chunks.append(
        checksum(
            *parts_of(in_qkv),
            *parts_of(in_z),
            *parts_of(in_b),
            *parts_of(in_a),
            *parts_of(out_proj),
            conv_w,
            a_log,
            dt_bias,
            norm_w,
            conv_state0,
            state0,
            x,
        )
    )
    (out_dir / "oq4e_decode_gdn.bin").write_bytes(b"".join(chunks))


def gen_attn(out_dir: Path):
    q_proj = linear(300, 8, 64, 2.0**-10, ATTN_HQ * 2 * ATTN_HD, H)
    k_proj = linear(310, 8, 64, 2.0**-10, ATTN_HKV * ATTN_HD, H)
    v_proj = linear(320, 8, 64, 2.0**-10, ATTN_HKV * ATTN_HD, H)
    idx_qk = linear(330, 8, 64, 2.0**-10, (IDX_NH + IDX_KVH) * IDX_HD, H)
    o_proj = linear(340, 8, 64, 2.0**-10, H, ATTN_HQ * ATTN_HD)
    q_norm_delta = signed(350, 1024, 2.0**-11, ATTN_HD)
    k_norm_delta = signed(351, 1024, 2.0**-11, ATTN_HD)
    q_scale_f32 = 1.0 + q_norm_delta.astype(mx.float32)
    k_scale_f32 = 1.0 + k_norm_delta.astype(mx.float32)
    x = signed(352, 4096, 2.0**-10, ROWS, H)
    # Past KV cache of max length ATTN_PAST_P2 (Plan 1 uses first ATTN_PAST_P1 entries)
    past_k = signed(353, 4096, 2.0**-10, 1, ATTN_HKV, ATTN_PAST_P2, ATTN_HD)
    past_v = signed(354, 4096, 2.0**-10, 1, ATTN_HKV, ATTN_PAST_P2, ATTN_HD)
    mx.eval(q_proj, k_proj, v_proj, idx_qk, o_proj, q_norm_delta, k_norm_delta, q_scale_f32, k_scale_f32, x, past_k, past_v)

    # 1. Exact 1-row stock quantized_matmul for all 4 projections
    q_out = mx.concatenate([q_proj(x[r : r + 1]) for r in range(ROWS)], axis=0)
    k_out = mx.concatenate([k_proj(x[r : r + 1]) for r in range(ROWS)], axis=0)
    v_out = mx.concatenate([v_proj(x[r : r + 1]) for r in range(ROWS)], axis=0)
    idx_out = mx.concatenate([idx_qk(x[r : r + 1]) for r in range(ROWS)], axis=0)
    mx.eval(q_out, k_out, v_out, idx_out)

    # Exact inv_freq matching mlx-vlm Qwen4 MRoPE (1.0 / (theta ** (arange(0, ROT, 2) / ROT)))
    inv_freq = mx.array(
        [1.0 / (ROPE_THETA ** (2.0 * i / ATTN_ROT)) for i in range(ATTN_ROT // 2)],
        dtype=mx.float32,
    )
    pos_selector = mx.zeros((ATTN_ROT // 2,), dtype=mx.int32)
    scale = ATTN_HD**-0.5

    # Gate sigmoid: exact MLX mx.sigmoid(q_out[:, h, 1, :])
    gate_sig = mx.sigmoid(q_out.reshape(ROWS, ATTN_HQ, 2, ATTN_HD)[:, :, 1, :]).reshape(ROWS, ATTN_HQ * ATTN_HD)
    mx.eval(inv_freq, pos_selector, gate_sig)

    results = {}
    for key_id, plan_id, past in (
        ("short_p1", 1, ATTN_PAST_SHORT),
        ("plan1", 1, ATTN_PAST_P1),
        ("plan2", 2, ATTN_PAST_P2),
    ):
        positions = mx.tile(mx.arange(past, past + ROWS, dtype=mx.int32)[None, None, :], (3, 1, 1))
        queries, new_keys = attn_fused.prep_qk(
            q_out,
            k_out,
            q_scale_f32,
            k_scale_f32,
            EPS,
            positions,
            inv_freq,
            pos_selector,
            heads=ATTN_HQ,
            kv_heads=ATTN_HKV,
            rotary_dim=ATTN_ROT,
            rope_scale=1.0,
        )
        new_values = v_out.reshape(1, ROWS, ATTN_HKV, ATTN_HD).transpose(0, 2, 1, 3)
        full_k = mx.concatenate([past_k[:, :, :past, :], new_keys], axis=2)
        full_v = mx.concatenate([past_v[:, :, :past, :], new_values], axis=2)
        mx.eval(queries, new_keys, full_k, full_v)

        # Verify attn_fused.dense_sdpa_gate against stock MLX 1-row scaled_dot_product_attention
        gated_fused = attn_fused.dense_sdpa_gate(queries, full_k, full_v, gate_sig, scale, plan_id)
        stock_rows = []
        for r in range(ROWS):
            q_r = mx.contiguous(queries[:, :, r : r + 1, :])
            k_r = full_k[:, :, : past + r + 1, :]
            v_r = full_v[:, :, : past + r + 1, :]
            sdpa_r = mx.fast.scaled_dot_product_attention(q_r, k_r, v_r, scale=scale, mask=None)
            sdpa_r = sdpa_r.transpose(0, 2, 1, 3).reshape(1, ATTN_HQ * ATTN_HD)
            stock_rows.append(sdpa_r * gate_sig[r : r + 1])
        gated_stock = mx.concatenate(stock_rows, axis=0)
        mx.eval(gated_fused, gated_stock)
        # Note: on 's' vs 'd' GPUs, MLX 0.33.0's own 2-pass partition count can differ from
        # attn_fused's 128-partition 'd' plan; report comparison and keep attn_fused (oMLX's served kernel on M5 Ultra).
        eq_stock = same(gated_fused, gated_stock)
        diff_cnt = int((raw(gated_fused) != raw(gated_stock)).sum())
        print(f"Attn {key_id} (past={past}): attn_fused vs stock 1-row on this GPU: equal={eq_stock}, diff={diff_cnt}/{ROWS * ATTN_HQ * ATTN_HD}")
        assert eq_stock, f"Attn {key_id} (past={past}): attn_fused != stock MLX 0.33.0 ({diff_cnt} diffs)"
        # Check row invariance of attn_fused across M=1,2,3,4,8,15,16
        for m in (1, 2, 3, 4, 8, 15, 16):
            gm = attn_fused.dense_sdpa_gate(
                mx.contiguous(queries[:, :, :m, :]),
                full_k[:, :, : past + m, :],
                full_v[:, :, : past + m, :],
                gate_sig[:m],
                scale,
                plan_id,
            )
            mx.eval(gm)
            assert same(gm, gated_fused[:m]), f"Attn {key_id} m={m} not row-invariant"

        out_rows = mx.concatenate([o_proj(gated_fused[r : r + 1]) for r in range(ROWS)], axis=0)
        mx.eval(out_rows)
        results[key_id] = (queries, new_keys, gated_fused, out_rows)

    # 1024-key straddle case (past=1020, M=8): rows 0..2 see 1021..1023 keys (Plan 1),
    # rows 3..7 see 1024..1028 keys (Plan 2). Reference is exact 1-row-at-a-time attn_fused.
    st_past = ATTN_PAST_STRADDLE
    st_m = ATTN_STRADDLE_ROWS
    st_pos = mx.tile(mx.arange(st_past, st_past + st_m, dtype=mx.int32)[None, None, :], (3, 1, 1))
    st_q, st_new_k = attn_fused.prep_qk(
        q_out[:st_m],
        k_out[:st_m],
        q_scale_f32,
        k_scale_f32,
        EPS,
        st_pos,
        inv_freq,
        pos_selector,
        heads=ATTN_HQ,
        kv_heads=ATTN_HKV,
        rotary_dim=ATTN_ROT,
        rope_scale=1.0,
    )
    st_new_v = v_out[:st_m].reshape(1, st_m, ATTN_HKV, ATTN_HD).transpose(0, 2, 1, 3)
    st_full_k = mx.concatenate([past_k[:, :, :st_past, :], st_new_k], axis=2)
    st_full_v = mx.concatenate([past_v[:, :, :st_past, :], st_new_v], axis=2)
    st_gated_rows = []
    for r in range(st_m):
        nk = st_past + r + 1
        rp = attn_fused.row_plan(nk, nk)
        assert rp in (1, 2)
        gr = attn_fused.dense_sdpa_gate(
            mx.contiguous(st_q[:, :, r : r + 1, :]),
            st_full_k[:, :, :nk, :],
            st_full_v[:, :, :nk, :],
            gate_sig[r : r + 1],
            scale,
            rp,
        )
        st_gated_rows.append(gr)
    st_gated = mx.concatenate(st_gated_rows, axis=0)
    st_out = mx.concatenate([o_proj(st_gated[r : r + 1]) for r in range(st_m)], axis=0)
    mx.eval(st_q, st_new_k, st_gated, st_out)
    print(f"Attn straddle (past={st_past}, M={st_m}, keys={st_past + 1}..{st_past + st_m}): generated 1-row Plan1/Plan2 ref")

    chunks = [
        raw(q_out).tobytes(),
        raw(k_out).tobytes(),
        raw(v_out).tobytes(),
        raw(idx_out).tobytes(),
        raw(gate_sig).tobytes(),
    ]
    for key_id in ("plan1", "plan2", "short_p1"):
        queries, new_keys, gated_fused, out_rows = results[key_id]
        chunks += [
            raw(queries).tobytes(),
            raw(new_keys).tobytes(),
            raw(gated_fused).tobytes(),
            raw(out_rows).tobytes(),
        ]
    chunks += [
        raw(st_q).tobytes(),
        raw(st_new_k).tobytes(),
        raw(st_gated).tobytes(),
        raw(st_out).tobytes(),
    ]
    chunks.append(
        checksum(
            *parts_of(q_proj),
            *parts_of(k_proj),
            *parts_of(v_proj),
            *parts_of(idx_qk),
            *parts_of(o_proj),
            q_norm_delta,
            k_norm_delta,
            x,
            past_k,
            past_v,
        )
    )
    (out_dir / "oq4e_decode_attn.bin").write_bytes(b"".join(chunks))


def gen_lm_head(out_dir: Path):
    lm = linear(400, 6, 64, 2.0**-10, LM_VOCAB, H)
    x = signed(401, 4096, 2.0**-10, ROWS, H)
    mx.eval(lm, x)

    logits_ref = mx.concatenate([lm(x[r : r + 1]) for r in range(ROWS)], axis=0)
    mx.eval(logits_ref)
    for m in (1, 2, 3, 4, 8, 15, 16):
        got = row_exact_qmv.quantized_linear(lm, x[:m])
        mx.eval(got)
        assert same(got, logits_ref[:m]), f"LM head row_exact_qmv mismatch at m={m}"
    print(f"LM head reference verified 0-ULP (Q6-G64, 1..16 rows): std={float(mx.std(logits_ref.astype(mx.float32))):.4f}")

    (out_dir / "oq4e_decode_lm_head.bin").write_bytes(
        raw(logits_ref).tobytes() + checksum(*parts_of(lm), x)
    )


if __name__ == "__main__":
    print("MLX", mx.__version__, mx.device_info().get("architecture"))
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    attn_only = "--attn-only" in sys.argv[3:]
    if not attn_only:
        check_bf16_sigmoid_exact()
        gen_gdn(out_dir)
    gen_attn(out_dir)
    if not attn_only:
        gen_lm_head(out_dir)
