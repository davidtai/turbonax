"""HINT4 v2 without a GPU: locked 16s x 16d formula table, hex-float parity, and expand/check (python3 -I hint4_v2_test.py)."""
import argparse, json, sys, tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hint4_v2 as v2  # noqa: E402
import hint_v2 as hv2  # noqa: E402
import quantize_ple_ngram as qn  # noqa: E402
import splice_trunk as st  # noqa: E402
from formats.block_lut import HINT4_LUT_G16, unpack_lut_moe  # noqa: E402
from formats.formula_lut import HINT4V2_K_SCALE_HEX, HINT4V2_K_SHIFT_HEX, HINT4V2_TABLE, parse  # noqa: E402


def tables():
    f = HINT4V2_TABLE
    t = f.table()
    assert f.name == "halfbits-s384-o192-ns16-nd16-b13-d18-abs"
    assert parse(f.name) == f and t.shape == (256, 16) and t.max() == 127 and t.min() == -127
    # PLE n-gram registry uses the exact same locked table and 76-byte row format.
    ple = qn.fmt_of("hint4v2")
    assert ple.name == "L4G16M8-B128F-V2" and ple.row_bytes == 76 and ple.lut_name == f.name
    assert np.array_equal(ple.lut, t)
    assert qn.FORMAT_KEYS == ("hint4l", "hint4xl", "hint4v2")
    # Verify both exact single-rounded f32 FMA (matching Metal's fma(h, s, d) and fma(k, 2*k_shift, -15*k_shift))
    # and two-rounding mul+add using the literal f64-rounded-once hex float constants match f64 table() across all
    # 4,096 (row, code) pairs, and pin the doc's tie-margin (2.59e-4) and negative-zero-interval (16 pairs) claims.
    code = np.arange(16)
    bits = ((code & 7) * f.step + f.off) | ((code & 8) << 12)
    h = bits.astype(np.uint16).view(np.float16).astype(np.float32)
    m = np.arange(f.n_scale, dtype=np.float32)
    k = np.arange(f.n_shift, dtype=np.float32)
    scale_all = 126.8 / (1.0 + f.dm)
    k_scale = np.float32(scale_all / ((f.n_scale - 1 + f.b) * float(h[7])))
    k_shift = np.float32(scale_all * f.dm / (f.n_shift - 1))
    assert k_scale == np.float32(float.fromhex(HINT4V2_K_SCALE_HEX)), f"{float(k_scale).hex()} != {HINT4V2_K_SCALE_HEX}"
    assert k_shift == np.float32(float.fromhex(HINT4V2_K_SHIFT_HEX)), f"{float(k_shift).hex()} != {HINT4V2_K_SHIFT_HEX}"
    s32 = (m + np.float32(f.b)) * k_scale
    # f64-emulated f32 FMA (rounds to f64 then f32; identical int8 levels given the >= 1e-4 tie margin).
    d_fma = (k.astype(np.float64) * np.float64(np.float32(2.0) * k_shift)
             + np.float64(np.float32(-15.0) * k_shift)).astype(np.float32)
    got_fma = (h[None, None, :].astype(np.float64) * s32[None, :, None].astype(np.float64)
               + d_fma[:, None, None].astype(np.float64)).astype(np.float32).reshape(f.rows, 16)
    assert (np.rint(got_fma).astype(int) == t).all(), f"{f.name} fma mismatch"
    sh32 = (np.float32(2.0) * k - np.float32(f.n_shift - 1)) * k_shift
    got_muladd = (s32[None, :, None] * h[None, None, :] + sh32[:, None, None]).reshape(f.rows, 16)
    assert (np.rint(got_muladd).astype(int) == t).all(), f"{f.name} mul+add mismatch"
    # Pin spec claims: min tie distance (~2.59e-4) and exact count of pairs in (-0.5, 0.0) (16 pairs).
    h64 = (np.arange(8) * f.step + f.off).astype(np.uint16).view(np.float16).astype(np.float64)
    u64 = np.concatenate([h64, -h64]) / h64[-1]
    s64 = (np.arange(f.n_scale, dtype=np.float64) + f.b) / (f.n_scale - 1 + f.b)
    d64 = f.dm * (2.0 * np.arange(f.n_shift, dtype=np.float64) - (f.n_shift - 1)) / (f.n_shift - 1)
    x64 = ((s64[None, :, None] * u64[None, None, :] + d64[:, None, None]) * scale_all).reshape(f.rows, 16)
    min_tie = float(np.min(np.abs(np.abs(x64 - np.floor(x64)) - 0.5)))
    assert abs(min_tie - 2.59e-4) < 5e-6, f"unexpected min_tie={min_tie:.6e}"
    assert int(np.sum((got_fma > -0.5) & (got_fma < 0.0))) == 16, "expected 16 pairs in (-0.5, 0.0)"
    for bad in (
        "cubic-c0.008-b11",
        "affine-b9",
        "halfbits-s384-o192-b11",
        "halfbits-s384-o192-ns3-nd3-b3-d08-abs",
        "halfbits-s384-o192-ns16-nd16-b013-d18-abs",
        "halfbits-s384-o192-ns16-nd16-b13-d8-abs",
        "x",
    ):
        try:
            parse(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def packs():
    rng = np.random.default_rng(3)
    with tempfile.TemporaryDirectory() as d:
        base = Path(d) / "base"
        base.mkdir()
        E, N, K = 3, 8, 512
        b = "model.language_model.layers.0.mlp.experts.down_proj"
        codes = rng.integers(0, 256, (E, N, K // 2), dtype=np.uint8)
        ms = rng.integers(0, 2**63, (E, N, K // 256), dtype=np.uint64)
        sc = rng.random((E, N, K // 256), dtype=np.float32)
        norm = rng.random(7, dtype=np.float32)
        st.write_shard(base / "a.safetensors", None, [
            ("model.norm.weight", "F32", [7], norm.tobytes()), (f"{b}.weight", "U8", list(codes.shape), codes.tobytes()),
            (f"{b}.mscales", "U64", list(ms.shape), ms.tobytes()), (f"{b}.scales", "F32", list(sc.shape), sc.tobytes())])
        st.write_shard(base / "b.safetensors", None, [("lm_head.weight", "F32", [7], norm.tobytes())])
        wm = {"model.norm.weight": "a.safetensors", f"{b}.weight": "a.safetensors", f"{b}.mscales": "a.safetensors",
              f"{b}.scales": "a.safetensors", "lm_head.weight": "b.safetensors"}
        (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))
        (base / "config.json").write_text(json.dumps({"hint4l_quant": {"expert_format": "hint4l-g16"}}))
        # Baseline HINT4L expand + check still matches unpack_lut_moe.
        xb = Path(d) / "base-i8"
        assert v2.expand(argparse.Namespace(pack=base, dst=xb)) == 0
        got_b = np.frombuffer(st.Source(xb).read(f"{b}.weight")[2], np.int8).reshape(E, N, K)
        assert (got_b == unpack_lut_moe(codes, ms, sc, group_size=16, lut=HINT4_LUT_G16)[0]).all()
        assert v2.check(argparse.Namespace(base=base, pack=base, expanded=xb)) == 0
        # Verify locked 8-bit selector (256-row, 4.625 bpw) 16s x 16d round-trip through expand & check
        # using a non-circular hand-built single-selector bank (distinct m and k nibbles + known even/odd code nibbles).
        f8 = HINT4V2_TABLE
        lut8 = f8.table()
        pack8 = Path(d) / "v2-m8"
        part8 = v2.begin(pack8)
        e_hit, n_hit, blk_hit, grp_hit = 1, 5, 1, 7
        m_hit, k_hit = 3, 12  # distinct low (m) and high (k) nibbles
        ms8 = np.zeros((E, N, K // 16), dtype=np.uint8)
        ms8[e_hit, n_hit, blk_hit * 16 + grp_hit] = (k_hit << 4) | m_hit
        # Fill codes with deterministic asymmetric even/odd pairs; place codes 0..15 in order in the target group.
        c8 = np.full(codes.shape, 0xA2, dtype=np.uint8)  # even=2, odd=10
        g_byte0 = (blk_hit * 256 + grp_hit * 16) // 2
        for j in range(8):
            c8[e_hit, n_hit, g_byte0 + j] = (2 * j) | ((2 * j + 1) << 4)
        for s, r in (("a.safetensors", {b: [(f"{b}.weight", "U8", list(c8.shape), c8.tobytes()), (f"{b}.mscales", "U8", list(ms8.shape), ms8.tobytes()),
                                            (f"{b}.scales", "F32", list(sc.shape), sc.tobytes())]}), ("b.safetensors", {})):
            v2.new_shard(base, s, part8, r)
        hv2.publish_pack(base, part8, pack8, wm, json.loads((base / "config.json").read_text()), {"experts": {"format": v2.V2_M8_FORMAT, "record": hv2.table_record(4, "experts", [b])}})
        cfg8 = json.loads((pack8 / "config.json").read_text())
        assert cfg8["hint4_v2"] == {"table": f8.name, "levels": lut8.tolist()}
        del cfg8["hint_v2"]  # the published HINT4 v2 packs have hint4_v2 only
        (pack8 / "config.json").write_text(json.dumps(cfg8))
        assert cfg8["hint4l_quant"]["expert_format"] == "hint4v2-g16-m8" and np.array_equal(v2.table_of(cfg8), lut8)
        x8 = Path(d) / "v2-m8-i8"
        assert v2.expand(argparse.Namespace(pack=pack8, dst=x8)) == 0
        got8 = np.frombuffer(st.Source(x8).read(f"{b}.weight")[2], np.int8).reshape(E, N, K)
        # Hand-constructed expected int8 array (does not call st_decode):
        exp8 = np.empty((E, N, K), dtype=np.int8)
        exp8[..., 0::2] = lut8[0, 2]
        exp8[..., 1::2] = lut8[0, 10]
        c0 = blk_hit * 256 + grp_hit * 16
        exp8[e_hit, n_hit, c0:c0 + 16] = lut8[k_hit * 16 + m_hit, np.arange(16)]
        assert np.array_equal(got8, exp8), "m8 hand-built single-selector decode mismatch"
        assert not np.array_equal(lut8[k_hit * 16 + m_hit], lut8[m_hit * 16 + k_hit])  # low=m, high=k is distinguishable
        assert json.loads((x8 / "config.json").read_text())["hint4l_quant"]["expert_format"] == "hint8"
        assert v2.check(argparse.Namespace(base=base, pack=pack8, expanded=x8)) == 0
        # Planted faults: another pack's expansion, another canonical table name (must fail closed), and a changed tensor.
        assert v2.check(argparse.Namespace(base=base, pack=pack8, expanded=xb)) == 1
        bad_pack = Path(d) / "v2-bad-table"
        bad_pack.mkdir()
        for p in pack8.iterdir():
            (bad_pack / p.name).write_bytes(p.read_bytes())
        bad_cfg = json.loads((bad_pack / "config.json").read_text())
        other_name = "halfbits-s384-o192-ns16-nd16-b11-d16-abs"
        bad_cfg["hint4_v2"]["table"] = other_name
        bad_cfg["hint4_v2"]["levels"] = parse(other_name).table().tolist()
        (bad_pack / "config.json").write_text(json.dumps(bad_cfg))
        bad_dst = Path(d) / "v2-bad-i8"
        try:
            v2.expand(argparse.Namespace(pack=bad_pack, dst=bad_dst))
        except SystemExit as exc:
            assert other_name in str(exc) and f8.name in str(exc), str(exc)
            assert not bad_dst.exists() and not bad_dst.with_name(bad_dst.name + ".partial").exists()
        else:
            raise AssertionError("expand must refuse a non-locked canonical table name")
        raw = bytearray((pack8 / "a.safetensors").read_bytes())
        i = bytes(raw).index(norm.tobytes()); raw[i] ^= 1
        (pack8 / "a.safetensors").write_bytes(raw)
        assert v2.check(argparse.Namespace(base=base, pack=pack8, expanded=None)) == 1


if __name__ == "__main__":
    tables(); packs(); print("ok")
