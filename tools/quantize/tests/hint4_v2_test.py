"""HINT4 v2 without a GPU: the formula tables, and expand / check on a small synthetic pack (python3 -I hint4_v2_test.py)."""
import argparse, json, sys, tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hint4_v2 as v2  # noqa: E402
import quantize_ple_ngram as qn  # noqa: E402
import splice_trunk as st  # noqa: E402
from formats.block_lut import HINT4_LUT_G16, unpack_lut_moe  # noqa: E402
from formats.formula_lut import HalfBitsLut, HalfBitsShiftLut, parse  # noqa: E402


def tables():
    for f in v2.GRID:
        t = f.table()
        assert parse(f.name) == f and t.max() == 127 and t.min() == -127
        assert (np.sort(t, 1) == -np.sort(t, 1)[:, ::-1]).all() and (np.diff(np.sort(t.astype(int), 1), axis=1) > 0).all(), f.name
        # the decoder's f32 arithmetic gives the same int8 values as the f64 table
        code, row = np.arange(16), np.arange(16, dtype=np.float32) + np.float32(f.b)
        if isinstance(f, HalfBitsLut):
            bits = ((code & 7) * f.step + f.off) | ((code & 8) << 12)
            h = bits.astype(np.uint16).view(np.float16).astype(np.float32)
            got = (row * np.float32(126.8 / (15 + f.b) / float(h[7])))[:, None] * h
        else:
            u = code.astype(np.float32) - np.float32(7.5)
            got = (np.float32(f.amp) * row)[:, None] * (u * (np.float32(f.c) * (u * u) + np.float32(1)))
        assert (np.rint(got).astype(int) == t).all(), f.name
    shift_cands = [HalfBitsShiftLut(*params) for params in qn._V2_SHIFT_KEYS.values()]
    for f in shift_cands:
        t = f.table()
        assert parse(f.name) == f and t.shape == (f.rows, 16) and t.max() == 127 and t.min() == -127
        # Verify the GPU f32 FMA/mul+add expression matches f64 table() for every (row, code) pair.
        code = np.arange(16)
        bits = ((code & 7) * f.step + f.off) | ((code & 8) << 12)
        h = bits.astype(np.uint16).view(np.float16).astype(np.float32)
        m = np.arange(f.n_scale, dtype=np.float32)
        k = np.arange(f.n_shift, dtype=np.float32)
        scale_all = 126.8 / (1.0 + f.dm)
        k_scale = np.float32(scale_all / ((f.n_scale - 1 + f.b) * float(h[7])))
        s32 = (m + np.float32(f.b)) * k_scale
        if f.rel:
            k_shift = np.float32(scale_all * f.dm / ((f.n_scale - 1 + f.b) * (f.n_shift - 1)))
            sh32 = (m[None, :] + np.float32(f.b)) * (np.float32(2.0) * k[:, None] - np.float32(f.n_shift - 1)) * k_shift
            got = (s32[None, :, None] * h[None, None, :] + sh32[:, :, None]).reshape(f.rows, 16)
        else:
            k_shift = np.float32(scale_all * f.dm / (f.n_shift - 1))
            sh32 = (np.float32(2.0) * k - np.float32(f.n_shift - 1)) * k_shift
            got = (s32[None, :, None] * h[None, None, :] + sh32[:, None, None]).reshape(f.rows, 16)
        assert (np.rint(got).astype(int) == t).all(), f.name
    for bad in (
        "cubic-b3",
        "affine-c1-b2",
        "halfbits-s384-o192-ns3-nd3-b3-d08-abs",
        "halfbits-s384-o192-ns4-nd4-b03-d08-rel",
        "halfbits-s384-o192-ns4-nd4-b3-d8-rel",
        "halfbits-s384-o192-b011",
        "cubic-c0.0080-b11",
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
        wm, b = {}, "model.language_model.layers.0.mlp.experts.down_proj"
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
        f = HalfBitsLut(384, 192, 11)
        pack = Path(d) / "v2"
        part = v2.begin(pack)
        c2 = rng.integers(0, 256, codes.shape, dtype=np.uint8)
        for s, r in (("a.safetensors", {b: [(f"{b}.weight", "U8", list(c2.shape), c2.tobytes()), (f"{b}.mscales", "U64", list(ms.shape), ms.tobytes()),
                                            (f"{b}.scales", "F32", list(sc.shape), sc.tobytes())]}), ("b.safetensors", {})):
            v2.new_shard(base, s, part, r)
        v2.finish(base, part, pack, {"expert_format": v2.V2_FORMAT}, {"table": f.name, "levels": f.table().tolist()}, wm)
        for src, lut, cc in ((base, HINT4_LUT_G16, codes), (pack, f.table(), c2)):
            x = Path(d) / (src.name + "-i8")
            assert v2.expand(argparse.Namespace(pack=src, dst=x)) == 0
            got = np.frombuffer(st.Source(x).read(f"{b}.weight")[2], np.int8).reshape(E, N, K)
            assert (got == unpack_lut_moe(cc, ms, sc, group_size=16, lut=lut)[0]).all()  # the repository's own decoder
            assert json.loads((x / "config.json").read_text())["hint4l_quant"]["expert_format"] == "hint8"
            assert v2.check(argparse.Namespace(base=base, pack=src, expanded=x)) == 0
        cfg = json.loads((pack / "config.json").read_text())
        assert cfg["hint4l_quant"]["expert_format"] == "hint4v2-g16" and (v2.table_of(cfg) == f.table()).all()
        # Also verify 8-bit selector (256-row, 4.625 bpw) HalfBitsShiftLut round-trip through expand & check
        # using a non-circular hand-built single-selector bank (distinct m and k nibbles + known even/odd code nibbles).
        f8 = HalfBitsShiftLut(384, 192, 16, 16, 13, 18, rel=False)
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
        v2.finish(base, part8, pack8, {"expert_format": v2.V2_M8_FORMAT}, {"table": f8.name, "levels": lut8.tolist()}, wm)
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
        # planted faults: another table's expansion, and a changed tensor outside the banks
        assert v2.check(argparse.Namespace(base=base, pack=pack, expanded=Path(d) / "base-i8")) == 1
        raw = bytearray((pack / "a.safetensors").read_bytes())
        i = bytes(raw).index(norm.tobytes()); raw[i] ^= 1
        (pack / "a.safetensors").write_bytes(raw)
        assert v2.check(argparse.Namespace(base=base, pack=pack, expanded=None)) == 1


if __name__ == "__main__":
    tables(); packs(); print("ok")
