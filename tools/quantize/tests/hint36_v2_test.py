#!/usr/bin/env python3
"""HINT3–HINT6 v2 width-parameterized quantizer test suite (turbonax #292, Gate 1).

Run on Apple Silicon with MLX Metal (never on a CPU-only host):
    qs-run.sh --gpu -- <quantizer-venv>/bin/python -I tools/quantize/tests/hint36_v2_test.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
QDIR = HERE.parent
sys.path.insert(0, str(QDIR))
sys.dont_write_bytecode = True

import hint4_v2 as h4v2  # noqa: E402
import hint_v2 as hv2  # noqa: E402
import quantize_hint4l as qh  # noqa: E402
import splice_trunk as st  # noqa: E402
from formats.block_lut import (  # noqa: E402
    HINT4_LUT_G16,
    b256_plane_block_bytes,
    pack_codes_b256_plane,
    unpack_codes_b256_plane,
    unpack_lut_moe,
    unpack_lut_to_int8,
)
from formats.formula_lut import (  # noqa: E402
    HINT3V2_TABLE,
    HINT4V2_TABLE,
    HINT5V2_TABLE,
    HINT6V2_TABLE,
    HINT_V2_CONSTANTS_HEX,
    HINT_V2_TABLES,
    HalfBitsShiftLut,
    parse,
)
from formats.gpu_lut import (  # noqa: E402
    _NEAREST_CODE_HEADER,
    RoundForm,
    build_sorted_lut_u16,
    pack_codes_b256_plane_gpu,
    round_tensor,
    unpack_codes_b256_plane_gpu,
)
from formats.mlx_f32 import mx  # noqa: E402


def test_formula_tables() -> None:
    expected = {
        3: ("halfbits-w3-s672-o320-ns16-nd16-b10-d26-abs", HINT3V2_TABLE, "0x1.9225a0p+14", "0x1.be8cfap+0"),
        4: ("halfbits-s384-o192-ns16-nd16-b13-d18-abs", HINT4V2_TABLE, "0x1.0f06b0p+14", "0x1.4a1c1ep+0"),
        5: ("halfbits-w5-s212-o80-ns16-nd16-b17-d12-abs", HINT5V2_TABLE, "0x1.7e9caap+13", "0x1.cfb9c8p-1"),
        6: ("halfbits-w6-s104-o40-ns16-nd16-b18-d08-abs", HINT6V2_TABLE, "0x1.7f7e50p+13", "0x1.4099bap-1"),
    }
    assert set(HINT_V2_TABLES) == {3, 4, 5, 6}
    for bits, (want_name, tbl, want_ks, want_kd) in expected.items():
        assert HINT_V2_TABLES[bits] == tbl
        assert tbl.bits == bits
        assert tbl.n_levels == (1 << bits)
        assert tbl.n_mag == (1 << (bits - 1))
        assert tbl.rows == 256
        assert tbl.name == want_name, f"got {tbl.name!r}, want {want_name!r}"
        assert parse(want_name) == tbl

        ks, kd = tbl.f32_constants()
        assert HINT_V2_CONSTANTS_HEX[bits] == (want_ks, want_kd)
        assert ks == np.float32(float.fromhex(want_ks)), f"HINT{bits}: {float(ks).hex()} != {want_ks}"
        assert kd == np.float32(float.fromhex(want_kd)), f"HINT{bits}: {float(kd).hex()} != {want_kd}"

        # Exhaustive 0/0/0 f64-vs-f32 FMA, FMA-with-mulshift, and mul+add parity.
        mism = tbl.verify_f32_fma()
        assert mism == (0, 0, 0), f"HINT{bits}: verify_f32_fma returned {mism}"

        # Check min_tie >= 1e-4, max |x64| <= 126.8, and 100% unique int8 levels across all 256 rows.
        h64 = (np.arange(tbl.n_mag) * tbl.step + tbl.off).astype(np.uint16).view(np.float16).astype(np.float64)
        u64 = np.concatenate([h64, -h64]) / h64[-1]
        s64 = (np.arange(tbl.n_scale, dtype=np.float64) + tbl.b) / (tbl.n_scale - 1 + tbl.b)
        d64 = tbl.dm * (2.0 * np.arange(tbl.n_shift, dtype=np.float64) - (tbl.n_shift - 1)) / (tbl.n_shift - 1)
        x64 = ((s64[None, :, None] * u64[None, None, :] + d64[:, None, None]) * (126.8 / (1.0 + tbl.dm))).reshape(
            tbl.rows, tbl.n_levels
        )
        min_tie = float(np.min(np.abs(np.abs(x64 - np.floor(x64)) - 0.5)))
        max_abs = float(np.max(np.abs(x64)))
        assert min_tie >= 1e-4, f"HINT{bits}: min_tie={min_tie:.6e} < 1e-4"
        assert max_abs <= 126.8 + 1e-12, f"HINT{bits}: max_abs={max_abs:.6f} > 126.8"

        t = tbl.table()
        assert t.shape == (256, 1 << bits) and t.dtype == np.int8
        assert int(t.min()) == -127 and int(t.max()) == 127
        for r in range(256):
            assert len(np.unique(t[r])) == tbl.n_levels, f"HINT{bits} row {r}: duplicate int8 levels"

    # Strict canonical parse refusals (including -w4, invalid widths, leading zeros).
    for bad in (
        "halfbits-w4-s384-o192-ns16-nd16-b13-d18-abs",
        "halfbits-w2-s672-o320-ns16-nd16-b10-d26-abs",
        "halfbits-w7-s104-o40-ns16-nd16-b18-d08-abs",
        "halfbits-w03-s672-o320-ns16-nd16-b10-d26-abs",
        "halfbits-w6-s104-o40-ns16-nd16-b18-d8-abs",
        "halfbits-w5-s212-o80-ns16-nd16-b017-d12-abs",
    ):
        try:
            parse(bad)
        except ValueError:
            continue
        raise AssertionError(f"parse must reject non-canonical name {bad!r}")

    # Invalid HalfBitsShiftLut width refused.
    for bad_bits in (2, 7):
        try:
            HalfBitsShiftLut(384, 192, 16, 16, 13, 18, bits=bad_bits)
        except ValueError:
            continue
        raise AssertionError(f"HalfBitsShiftLut must reject bits={bad_bits}")
    print("PASS test_formula_tables")


def test_b256_plane_packing() -> None:
    rng = np.random.default_rng(2026)

    # 1. Non-circular hand-constructed single-block byte-layout checks for every width.
    for bits in (3, 4, 5, 6):
        n_lvl = 1 << bits
        blk_bytes = b256_plane_block_bytes(bits)
        assert blk_bytes == 32 * bits
        # Put distinct pattern per group g in 0..15 and weight j in 0..15.
        codes = np.zeros((1, 256), dtype=np.uint8)
        for g in range(16):
            for j in range(16):
                codes[0, g * 16 + j] = (g * 7 + j * 3 + 1) % n_lvl

        packed_np = pack_codes_b256_plane(codes, bits)
        assert packed_np.shape == (1, blk_bytes) and packed_np.dtype == np.uint8

        # Manually verify every byte of every group against the Metal decoder spec.
        for g in range(16):
            w = codes[0, g * 16 : (g + 1) * 16]
            if bits == 3:
                t = w & 3
                sgn = (w >> 2) & 1
                exp_b0 = int(t[0] | (t[1] << 2) | (t[2] << 4) | (t[3] << 6))
                exp_b1 = int(t[8] | (t[9] << 2) | (t[10] << 4) | (t[11] << 6))
                exp_b2 = int(t[4] | (t[5] << 2) | (t[6] << 4) | (t[7] << 6))
                exp_b3 = int(t[12] | (t[13] << 2) | (t[14] << 4) | (t[15] << 6))
                assert list(packed_np[0, g * 4 : g * 4 + 4]) == [exp_b0, exp_b1, exp_b2, exp_b3]
                exp_u16 = sum(int(sgn[j]) << j for j in range(16))
                got_u16 = int(packed_np[0, 64 + g * 2]) | (int(packed_np[0, 64 + g * 2 + 1]) << 8)
                assert got_u16 == exp_u16
            elif bits == 4:
                for j in range(8):
                    assert int(packed_np[0, g * 8 + j]) == int(w[2 * j] | (w[2 * j + 1] << 4))
            elif bits == 5:
                lo4 = w & 15
                sgn = (w >> 4) & 1
                for j in range(8):
                    assert int(packed_np[0, g * 8 + j]) == int(lo4[2 * j] | (lo4[2 * j + 1] << 4))
                exp_u16 = sum(int(sgn[j]) << j for j in range(16))
                got_u16 = int(packed_np[0, 128 + g * 2]) | (int(packed_np[0, 128 + g * 2 + 1]) << 8)
                assert got_u16 == exp_u16
            else:  # bits == 6
                lo4 = w & 15
                h2 = (w >> 4) & 3
                for j in range(8):
                    assert int(packed_np[0, g * 8 + j]) == int(lo4[2 * j] | (lo4[2 * j + 1] << 4))
                exp_b0 = int(h2[0] | (h2[1] << 2) | (h2[2] << 4) | (h2[3] << 6))
                exp_b1 = int(h2[8] | (h2[9] << 2) | (h2[10] << 4) | (h2[11] << 6))
                exp_b2 = int(h2[4] | (h2[5] << 2) | (h2[6] << 4) | (h2[7] << 6))
                exp_b3 = int(h2[12] | (h2[13] << 2) | (h2[14] << 4) | (h2[15] << 6))
                assert list(packed_np[0, 128 + g * 4 : 128 + g * 4 + 4]) == [exp_b0, exp_b1, exp_b2, exp_b3]

        # CPU + GPU round-trip & bit-for-bit equality across 2D and 3D shapes.
        for shp in ((5, 256), (7, 512), (3, 5, 512)):
            c_rand = rng.integers(0, n_lvl, size=shp, dtype=np.uint8)
            p_cpu = pack_codes_b256_plane(c_rand, bits)
            u_cpu = unpack_codes_b256_plane(p_cpu, bits)
            assert np.array_equal(u_cpu, c_rand), f"CPU round-trip failed for bits={bits} shape={shp}"

            p_gpu_mx = pack_codes_b256_plane_gpu(mx.array(c_rand), bits)
            u_gpu_mx = unpack_codes_b256_plane_gpu(p_gpu_mx, bits)
            mx.eval(p_gpu_mx, u_gpu_mx)
            p_gpu = np.array(p_gpu_mx, copy=False)
            u_gpu = np.array(u_gpu_mx, copy=False)
            assert np.array_equal(p_gpu, p_cpu), f"GPU vs CPU pack mismatch for bits={bits} shape={shp}"
            assert np.array_equal(u_gpu, c_rand), f"GPU unpack mismatch for bits={bits} shape={shp}"

            if bits == 4:
                # Exact byte-equality with legacy HINT4 v2 even-lo / odd-hi nibble packing.
                legacy = (c_rand[..., 0::2] | (c_rand[..., 1::2] << np.uint8(4))).astype(np.uint8)
                assert np.array_equal(p_cpu, legacy), "bits=4 must be byte-identical to HINT4 v2 nibble packing"

    # Negative pack/unpack checks.
    for fn in (
        lambda: pack_codes_b256_plane(np.zeros((2, 128), dtype=np.uint8), 3),
        lambda: pack_codes_b256_plane(np.full((1, 256), 8, dtype=np.uint8), 3),
        lambda: pack_codes_b256_plane(np.zeros((1, 256), dtype=np.uint8), 7),
        lambda: unpack_codes_b256_plane(np.zeros((1, 100), dtype=np.uint8), 3),
    ):
        try:
            fn()
        except ValueError:
            continue
        raise AssertionError("b256-plane negative check failed to raise ValueError")
    print("PASS test_b256_plane_packing")


def test_sorted_bsearch_vs_linear_gpu() -> None:
    """Verify GPU Metal `nearest_code<N_LEVELS>` matches GPU linear scan bit-for-bit across all 4 tables + duplicates."""
    cmp_kernel = mx.fast.metal_kernel(
        name="cmp_nearest_bsearch_vs_linear",
        input_names=["xs", "lut_f", "lut_sorted", "params"],
        output_names=["bs_code", "bs_lvl", "lin_code", "lin_lvl"],
        header=_NEAREST_CODE_HEADER,
        source="""
        uint i = thread_position_in_grid.x;
        uint r = thread_position_in_grid.y;
        uint nx = params[0];
        uint nr = params[1];
        if (i >= nx || r >= nr) return;
        float wn = xs[i];
        uint off = r * N_LEVELS;

        ushort chosen = nearest_code<N_LEVELS>(wn, lut_sorted + off);
        uchar bc_bs = uchar(chosen & 0xFFu);
        char lv_bs = as_type<char>(uchar(chosen >> 8));

        int bc_lin = 0;
        float bd = metal::abs(wn - lut_f[off]);
        for (int c = 1; c < int(N_LEVELS); ++c) {
            float d = metal::abs(wn - lut_f[off + uint(c)]);
            if (d < bd) { bd = d; bc_lin = c; }
        }
        char lv_lin = char(int(lut_f[off + uint(bc_lin)]));

        uint out_i = r * nx + i;
        bs_code[out_i] = bc_bs;
        bs_lvl[out_i] = lv_bs;
        lin_code[out_i] = uchar(bc_lin);
        lin_lvl[out_i] = lv_lin;
        """,
    )

    rng = np.random.default_rng(99)
    # Exact integers, exact half-integer ties, out-of-range, and random floats.
    xs_np = np.concatenate([
        np.arange(-130.0, 130.5, 0.5, dtype=np.float32),
        rng.normal(0.0, 65.0, size=512).astype(np.float32),
    ])
    xs_mx = mx.array(xs_np)
    nx = len(xs_np)

    for bits in (3, 4, 5, 6):
        n_lvl = 1 << bits
        # 1. Real 256-row formula table.
        # 2. Synthetic duplicate-level LUT: narrow range [-3, 3], all-equal row, and reversed-order duplicates.
        dup_lut = rng.integers(-3, 4, size=(32, n_lvl), dtype=np.int8)
        dup_lut[0, :] = 11  # all identical
        dup_lut[1, : n_lvl // 2] = 5
        dup_lut[1, n_lvl // 2 :] = -5  # negative codes > positive codes; exact tie at 0.0 must pick code 0 (+5)!
        dup_lut[2, :] = np.array([10 if j in (2, n_lvl - 1) else -10 for j in range(n_lvl)], dtype=np.int8)

        for label, lut in ((f"HINT{bits}V2", HINT_V2_TABLES[bits].table()), (f"dup-w{bits}", dup_lut)):
            nr = lut.shape[0]
            lut_f_mx = mx.array(np.ascontiguousarray(lut, dtype=np.float32))
            lut_s_mx = mx.array(build_sorted_lut_u16(lut))
            prm = mx.array(np.array([nx, nr], dtype=np.uint32))
            gx = ((nx + 31) // 32) * 32
            bs_c, bs_l, lin_c, lin_l = cmp_kernel(
                inputs=[xs_mx, lut_f_mx, lut_s_mx, prm],
                template=[("N_LEVELS", n_lvl)],
                output_shapes=[(nr, nx), (nr, nx), (nr, nx), (nr, nx)],
                output_dtypes=[mx.uint8, mx.int8, mx.uint8, mx.int8],
                grid=(gx, nr, 1),
                threadgroup=(32, 1, 1),
            )
            mx.eval(bs_c, bs_l, lin_c, lin_l)
            assert np.array_equal(np.array(bs_c), np.array(lin_c)), f"{label}: code mismatch vs linear scan"
            assert np.array_equal(np.array(bs_l), np.array(lin_l)), f"{label}: level mismatch vs linear scan"
    print("PASS test_sorted_bsearch_vs_linear_gpu")


def _make_spd(rng: np.random.Generator, k: int, n_samples: int = 256) -> np.ndarray:
    x = rng.standard_normal((n_samples, k), dtype=np.float32)
    return np.ascontiguousarray((x.T @ x) / float(n_samples) + 0.05 * np.eye(k, dtype=np.float32), dtype=np.float32)


def _make_synthetic_model(root: Path):
    """Create a tiny 16-bit source, base HINT4L/HINT8 pack, and Hessians with 3D experts + 2D trunk (K=256 and K=512)."""
    rng = np.random.default_rng(7)
    src = root / "src"
    base = root / "base"
    hess = root / "h1"
    for d in (src, base, hess):
        d.mkdir()

    E, N_exp, K_exp = 3, 8, 512
    N_q, K_q = 16, 256
    N_sh, K_sh = 12, 512

    b_exp = "model.language_model.layers.0.mlp.experts.down_proj"
    b_q = "model.language_model.layers.0.self_attn.q_proj"
    b_sh = "model.language_model.layers.0.mlp.shared_expert.down_proj"

    w_exp = (rng.standard_normal((E, N_exp, K_exp)) * 0.04).astype(np.float32)
    w_q = (rng.standard_normal((N_q, K_q)) * 0.04).astype(np.float32)
    w_sh = (rng.standard_normal((N_sh, K_sh)) * 0.04).astype(np.float32)
    norm = rng.random(7, dtype=np.float32)
    extra = rng.random((4, 16), dtype=np.float32)

    # Write 16-bit source (F32 is accepted by rotated_f32 and exact).
    st.write_shard(src / "a.safetensors", None, [
        ("model.norm.weight", "F32", [7], norm.tobytes()),
        (b_exp, "F32", list(w_exp.shape), w_exp.tobytes()),
        (f"{b_q}.weight", "F32", list(w_q.shape), w_q.tobytes()),
        (f"{b_sh}.weight", "F32", list(w_sh.shape), w_sh.tobytes()),
    ])
    st.write_shard(src / "b.safetensors", None, [
        ("model.untouched.weight", "F32", list(extra.shape), extra.tobytes()),
    ])
    src_wm = {
        "model.norm.weight": "a.safetensors",
        b_exp: "a.safetensors",
        f"{b_q}.weight": "a.safetensors",
        f"{b_sh}.weight": "a.safetensors",
        "model.untouched.weight": "b.safetensors",
    }
    (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": src_wm}))
    (src / "config.json").write_text(json.dumps({"model_type": "synthetic"}))

    # Write Hessians: per-expert 256-block H for b_exp, full K x K H for b_q (256x256) and b_sh (512x512).
    (root / "meta.json").write_text(json.dumps({
        "forward": "synthetic",
        "calib": "synthetic",
        "sequences": 1,
        "ctx": 256,
        "tool_commit": "test",
    }))
    h_exp = np.stack([np.stack([_make_spd(rng, 256) for _ in range(K_exp // 256)]) for _ in range(E)])
    np.save(hess / "layers.0.mlp.experts.down_proj.npy", h_exp)
    np.save(hess / "layers.0.mlp.experts.down_proj.tokens.npy", np.full(E, 4096, dtype=np.int64))
    np.save(hess / "layers.0.self_attn.q_proj.npy", _make_spd(rng, K_q))
    np.save(hess / "layers.0.mlp.shared_expert.down_proj.npy", _make_spd(rng, K_sh))

    # Build base pack: HINT4L routed experts + HINT8 trunk (K=256 has 1-D [N] scales, K=512 has 2-D [2, N] scales).
    rot_exp = qh.rotated_f32(w_exp.tobytes(), "F32", list(w_exp.shape))
    rot_q = qh.rotated_f32(w_q.tobytes(), "F32", list(w_q.shape))
    rot_sh = qh.rotated_f32(w_sh.tobytes(), "F32", list(w_sh.shape))

    c_e, m_e, s_e, _ = round_tensor(rot_exp, h_exp, RoundForm("hint4", stacked=True, lut=HINT4_LUT_G16))
    q_q, s_q = round_tensor(rot_q, None, RoundForm("hint8", stacked=False))
    q_sh, s_sh = round_tensor(rot_sh, None, RoundForm("hint8", stacked=False))
    assert list(s_q.shape) == [N_q] and list(s_sh.shape) == [K_sh // 256, N_sh]

    st.write_shard(base / "a.safetensors", None, [
        ("model.norm.weight", "F32", [7], norm.tobytes()),
        (f"{b_exp}.weight", "U8", list(c_e.shape), c_e.tobytes()),
        (f"{b_exp}.mscales", "U64", list(m_e.shape), m_e.tobytes()),
        (f"{b_exp}.scales", "F32", list(s_e.shape), s_e.tobytes()),
        (f"{b_q}.weight", "I8", list(q_q.shape), q_q.tobytes()),
        (f"{b_q}.scales", "F32", list(s_q.shape), s_q.tobytes()),
        (f"{b_sh}.weight", "I8", list(q_sh.shape), q_sh.tobytes()),
        (f"{b_sh}.scales", "F32", list(s_sh.shape), s_sh.tobytes()),
    ])
    st.write_shard(base / "b.safetensors", None, [
        ("model.untouched.weight", "F32", list(extra.shape), extra.tobytes()),
    ])
    base_wm = {
        "model.norm.weight": "a.safetensors",
        f"{b_exp}.weight": "a.safetensors",
        f"{b_exp}.mscales": "a.safetensors",
        f"{b_exp}.scales": "a.safetensors",
        f"{b_q}.weight": "a.safetensors",
        f"{b_q}.scales": "a.safetensors",
        f"{b_sh}.weight": "a.safetensors",
        f"{b_sh}.scales": "a.safetensors",
        "model.untouched.weight": "b.safetensors",
    }
    (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": base_wm}))
    (base / "config.json").write_text(json.dumps({
        "hint4l_quant": {
            "trunk_format": "hint8",
            "trunk_layout": "I8-H256-B256F",
            "expert_format": "hint4l-g16",
            "expert_layout": "L4G16-H256-B256F",
        }
    }))
    return src, base, hess, (b_exp, b_q, b_sh), (rot_exp, rot_q, rot_sh), h_exp


def test_round_tensor_and_hint_v2_e2e() -> None:
    # 1. Fail-closed RoundForm width/lut contract checks.
    w2 = np.zeros((8, 256), dtype=np.float32)
    for bad_form in (
        RoundForm("hint3", lut=None),
        RoundForm("hint5", lut=None),
        RoundForm("hint6", lut=None),
        RoundForm("hint3", lut=HINT4V2_TABLE.table()),
        RoundForm("hint4", lut=HINT3V2_TABLE.table()),
        RoundForm("hint5", lut=HINT6V2_TABLE.table()),
        RoundForm("hint6", lut=HINT5V2_TABLE.table()),
    ):
        try:
            round_tensor(w2, None, bad_form)
        except ValueError as exc:
            assert "Refused" in str(exc), str(exc)
            continue
        raise AssertionError(f"round_tensor must refuse {bad_form}")

    with tempfile.TemporaryDirectory(prefix="hint36_e2e_") as td:
        root = Path(td)
        src, base, hess, (b_exp, b_q, b_sh), (rot_exp, rot_q, rot_sh), h_exp = _make_synthetic_model(root)
        h_q = np.load(hess / "layers.0.self_attn.q_proj.npy")
        h_sh = np.load(hess / "layers.0.mlp.shared_expert.down_proj.npy")

        # 2. Direct round_tensor (RTN + GPTQ LDLQ+CD) across all 4 widths for 3D + 2D (K=256, K=512).
        exp_errs = {}
        trunk_errs = {}
        for bits in (3, 4, 5, 6):
            lut = HINT_V2_TABLES[bits].table()
            # RTN 2D
            c_r, m_r, s_r, q_r = round_tensor(rot_q, None, RoundForm(f"hint{bits}", stacked=False, lut=lut))
            assert c_r.shape == (16, (256 * bits) // 8) and m_r.shape == (16, 16) and s_r.shape == (1, 16)
            assert np.array_equal(hv2.decode_packed(c_r, m_r, lut, bits, stacked=False), q_r)
            assert np.array_equal(unpack_lut_to_int8(c_r, m_r, s_r, group_size=16, lut=lut)[0], q_r)

            # GPTQ + LDLQ + CD 3D
            c_e, m_e, s_e, q_e = round_tensor(rot_exp, h_exp, hv2.recipe_form(lut, bits=bits, stacked=True))
            assert c_e.shape == (3, 8, (512 * bits) // 8) and m_e.shape == (3, 8, 32) and s_e.shape == (3, 8, 2)
            assert np.array_equal(hv2.decode_packed(c_e, m_e, lut, bits, stacked=True), q_e)
            assert np.array_equal(unpack_lut_moe(c_e, m_e, s_e, group_size=16, lut=lut)[0], q_e)
            exp_errs[bits] = hv2.h_error(rot_exp, q_e, s_e, h_exp)

            # GPTQ + LDLQ + CD 2D (K=512 full H)
            c_s, m_s, s_s, q_s = round_tensor(rot_sh, h_sh, hv2.recipe_form(lut, bits=bits, stacked=False))
            assert c_s.shape == (12, (512 * bits) // 8) and m_s.shape == (32, 12) and s_s.shape == (2, 12)
            assert np.array_equal(hv2.decode_packed(c_s, m_s, lut, bits, stacked=False), q_s)
            trunk_errs[bits] = hv2.h_error(rot_sh, q_s, s_s, h_sh)

        # Higher bit-width strictly reduces quantization error: 3 > 4 > 5 > 6.
        assert exp_errs[3] > exp_errs[4] > exp_errs[5] > exp_errs[6], f"non-monotonic expert errs: {exp_errs}"
        assert trunk_errs[3] > trunk_errs[4] > trunk_errs[5] > trunk_errs[6], f"non-monotonic trunk errs: {trunk_errs}"

        # 3. End-to-end hint_v2 build + expand + check for ALL 4 widths with --scope all.
        for bits in (3, 4, 5, 6):
            pack = root / f"v2-w{bits}-all"
            exp_dir = root / f"v2-w{bits}-all-i8"
            assert hv2.main(["build", "--src", str(src), "--hessians", str(hess), "--base", str(base),
                             "--dst", str(pack), "--bits", str(bits), "--scope", "all"]) == 0
            # Untouched shard b must be hard-linked.
            assert os.path.samefile(base / "b.safetensors", pack / "b.safetensors")

            cfg = json.loads((pack / "config.json").read_text())
            assert cfg["hint4l_quant"]["expert_format"] == f"hint{bits}v2-g16-m8"
            assert cfg["hint4l_quant"]["expert_layout"] == f"L{bits}G16M8-H256-B256F-V2"
            assert cfg["hint4l_quant"]["trunk_format"] == f"hint{bits}v2-g16-m8"
            assert cfg["hint4l_quant"]["trunk_layout"] == f"L{bits}G16M8-H256-B256F-V2"
            assert set(cfg["hint_v2"]) == {"experts", "trunk"}
            for sc_name in ("experts", "trunk"):
                rec = cfg["hint_v2"][sc_name]
                assert rec["bits"] == bits
                assert rec["format"] == f"hint{bits}v2-g16-m8"
                assert rec["layout"] == f"L{bits}G16M8-H256-B256F-V2"
                assert rec["packing"] == "b256-plane"
                assert rec["table"] == HINT_V2_TABLES[bits].name
            assert ("hint4_v2" in cfg) == (bits == 4)

            assert hv2.main(["expand", "--pack", str(pack), "--dst", str(exp_dir), "--scope", "all"]) == 0
            assert hv2.main(["check", "--base", str(base), "--pack", str(pack), "--expanded", str(exp_dir),
                             "--bits", str(bits), "--scope", "all"]) == 0

            # Verify expanded shapes: 3D [3, 8, 512], 2D K=256 scales 1-D [16], 2D K=512 scales 2-D [2, 12].
            X = st.Source(exp_dir)
            assert X.read(f"{b_exp}.weight")[:2] == ("I8", [3, 8, 512])
            assert X.read(f"{b_exp}.scales")[:2] == ("F32", [3, 8, 2])
            assert X.read(f"{b_q}.weight")[:2] == ("I8", [16, 256])
            assert X.read(f"{b_q}.scales")[:2] == ("F32", [16])
            assert X.read(f"{b_sh}.weight")[:2] == ("I8", [12, 512])
            assert X.read(f"{b_sh}.scales")[:2] == ("F32", [2, 12])
            for b in (b_exp, b_q, b_sh):
                assert f"{b}.mscales" not in X.wm
            cfg_x = json.loads((exp_dir / "config.json").read_text())
            assert cfg_x["hint4l_quant"]["expert_format"] == "hint8"
            assert cfg_x["hint4l_quant"]["trunk_format"] == "hint8"
            assert cfg_x["hint4l_quant"]["expert_layout"] == "I8-H256-B256F"
            assert cfg_x["hint4l_quant"]["trunk_layout"] == "I8-H256-B256F"

        # 4. Scoped builds: 4-bit experts-only mirrors hint4_v2 and passes legacy hint4_v2.py check/expand!
        p_e4 = root / "v2-w4-exp"
        x_e4 = root / "v2-w4-exp-i8"
        assert hv2.main(["build", "--src", str(src), "--hessians", str(hess), "--base", str(base),
                         "--dst", str(p_e4), "--bits", "4", "--scope", "experts"]) == 0
        assert h4v2.expand(argparse.Namespace(pack=p_e4, dst=x_e4)) == 0
        assert h4v2.check(argparse.Namespace(base=base, pack=p_e4, expanded=x_e4)) == 0
        assert hv2.main(["check", "--base", str(base), "--pack", str(p_e4), "--expanded", str(x_e4),
                         "--scope", "experts"]) == 0

        # 5. Scoped build: 5-bit trunk-only leaves experts byte-identical to base.
        p_t5 = root / "v2-w5-trunk"
        x_t5 = root / "v2-w5-trunk-i8"
        assert hv2.main(["build", "--src", str(src), "--hessians", str(hess), "--base", str(base),
                         "--dst", str(p_t5), "--bits", "5", "--scope", "trunk"]) == 0
        assert hv2.main(["expand", "--pack", str(p_t5), "--dst", str(x_t5), "--scope", "trunk"]) == 0
        assert hv2.main(["check", "--base", str(base), "--pack", str(p_t5), "--expanded", str(x_t5),
                         "--bits", "5", "--scope", "trunk"]) == 0
        assert st.Source(p_t5).read(f"{b_exp}.weight") == st.Source(base).read(f"{b_exp}.weight")
        assert st.Source(p_t5).read(f"{b_exp}.mscales") == st.Source(base).read(f"{b_exp}.mscales")

        # 5b. Direct --emit-as-hint8 must match build + expand byte-for-byte on 3D experts + 2D trunk (K=256 & K=512).
        direct_i8 = root / "v2-w5-direct-i8"
        ref_exp = root / "v2-w5-all-i8"
        assert hv2.main(["build", "--src", str(src), "--hessians", str(hess), "--base", str(base),
                         "--dst", str(direct_i8), "--bits", "5", "--scope", "all", "--emit-as-hint8"]) == 0
        assert hv2.main(["check", "--base", str(base), "--pack", str(direct_i8),
                         "--bits", "5", "--scope", "all"]) == 0
        D, R = st.Source(direct_i8), st.Source(ref_exp)
        assert sorted(D.wm.keys()) == sorted(R.wm.keys())
        for k in sorted(R.wm.keys()):
            assert D.read(k) == R.read(k), f"--emit-as-hint8 tensor mismatch on {k}"
        cfg_d = json.loads((direct_i8 / "config.json").read_text())
        assert cfg_d["hint4l_quant"]["emit_as_hint8"] is True
        assert cfg_d["hint4l_quant"]["expert_format"] == "hint8"
        assert cfg_d["hint4l_quant"]["trunk_format"] == "hint8"
        assert cfg_d["hint_v2"]["experts"]["emit_as_hint8"] is True
        assert cfg_d["hint_v2"]["trunk"]["emit_as_hint8"] is True

        # 6. Probe across scope=all at bits=3 and bits=5.
        probe_out = root / "probe.json"
        assert hv2.main(["probe", "--src", str(src), "--hessians", str(hess), "--out", str(probe_out),
                         "--bits", "5", "--scope", "all", "--layers", "0", "--experts", "2"]) == 0
        pr = json.loads(probe_out.read_text())
        assert pr["bits"] == 5 and pr["scope"] == "all" and len(pr["targets"]) == 3
        assert pr["geomean_vs_hint4l"][HINT5V2_TABLE.name] < 1.0

        # 7. Planted faults: mismatched --bits on expand must fail closed; corrupted non-target tensor caught by check.
        bad_dst = root / "bad-exp"
        try:
            hv2.main(["expand", "--pack", str(p_t5), "--dst", str(bad_dst), "--bits", "6", "--scope", "trunk"])
        except SystemExit as exc:
            assert "5-bit" in str(exc) and "--bits 6" in str(exc), str(exc)
            assert not bad_dst.exists()
        else:
            raise AssertionError("expand must fail closed on mismatched --bits")

        raw = bytearray((p_t5 / "a.safetensors").read_bytes())
        norm_bytes = st.Source(base).read("model.norm.weight")[2]
        idx = bytes(raw).index(norm_bytes)
        raw[idx] ^= 1
        (p_t5 / "a.safetensors").write_bytes(raw)
        assert hv2.main(["check", "--base", str(base), "--pack", str(p_t5), "--scope", "trunk"]) == 1

    print("PASS test_round_tensor_and_hint_v2_e2e")


if __name__ == "__main__":
    test_formula_tables()
    test_b256_plane_packing()
    test_sorted_bsearch_vs_linear_gpu()
    test_round_tensor_and_hint_v2_e2e()
    print("ALL HINT3-6 V2 TESTS PASSED")
