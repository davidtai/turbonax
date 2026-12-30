"""HINT3-HINT6 v2 formats without a GPU, against docs/formats/hint-v2.md (python3 -I hint36_format_test.py).

The expected names, constants, levels and bit positions are written out here from the format page. Nothing expected is
computed with the code under test."""
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hint4_v2 as h4v2  # noqa: E402
import hint_v2 as hv2  # noqa: E402
import splice_trunk as st  # noqa: E402
from formats.block_lut import (  # noqa: E402
    b256_plane_block_bytes,
    pack_codes_b256_plane,
    pack_mscales_g8_m5,
    unpack_codes_b256_plane,
    unpack_mscales_g8_m5,
)
from formats.formula_lut import HINT_V2_CONSTANTS_HEX, HINT_V2_TABLES, parse  # noqa: E402

# bits: name, step, off, ns, nd, b, k_scale, k_shift, distance of the closest level from a rounding tie, pairs that
# round to -0.0, sha256 of the int8 level table [ns*nd, 2^bits]
SPEC = {
    2: ("halfbits-w2-s1792-o1536-ns4-nd8-b3-d44-abs", 1792, 1536, 4, 8, 3, "0x1.77b426p+15", "0x1.623c24p+2",
        7.14e-3, 0, "e69cecb6748a8ff712b2b0082796c9d27fe0e279f5e1baf8e787066a50cac90f"),
    3: ("halfbits-w3-s672-o320-ns16-nd16-b10-d26-abs", 672, 320, 16, 16, 10, "0x1.9225a0p+14", "0x1.be8cfap+0",
        7.30e-4, 9, "3f50b2d71d453c717425d89ba359994a26c35f06d37eb0a9af24d373fd011cd5"),
    4: ("halfbits-s384-o192-ns16-nd16-b13-d18-abs", 384, 192, 16, 16, 13, "0x1.0f06b0p+14", "0x1.4a1c1ep+0",
        2.59e-4, 16, "0e7a84528fea7ce9a4a66a2f9001367d61b5b54fcf74aed8bb216321232f629e"),
    5: ("halfbits-w5-s212-o80-ns16-nd16-b17-d12-abs", 212, 80, 16, 16, 17, "0x1.7e9caap+13", "0x1.cfb9c8p-1",
        3.52e-4, 36, "a50643c4eff5a3370f5ec71e71a6bb5d84c75056feb6d39565285c9edb389c49"),
    6: ("halfbits-w6-s104-o40-ns16-nd16-b18-d08-abs", 104, 40, 16, 16, 18, "0x1.7f7e50p+13", "0x1.4099bap-1",
        2.47e-4, 75, "f1d4fe8d38b5f297f87ab8d6604bcb7e40060e5a5776946ec65fb16e0a86b8b5"),
}


def spec_values(bits):
    """fma(h, (m + b) * k_scale, fma(k, 2 * k_shift, -(nd - 1) * k_shift)) as f32 [ns*nd, 2^bits], from hex constants."""
    _, step, off, ns, nd, b, ks, kd = SPEC[bits][:8]
    ks, kd = np.float32(float.fromhex(ks)), np.float32(float.fromhex(kd))
    c = np.arange(1 << bits)
    half = ((c & ((1 << (bits - 1)) - 1)) * step + off) | ((c >> (bits - 1)) << 15)
    h = half.astype(np.uint16).view(np.float16).astype(np.float64)
    m = np.arange(ns, dtype=np.float32)
    k = np.arange(nd, dtype=np.float32)
    s = ((m + np.float32(b)) * ks).astype(np.float64)
    d = (k.astype(np.float64) * np.float64(np.float32(2) * kd) + np.float64(np.float32(-(nd - 1)) * kd)).astype(np.float32)
    return (h * s[None, :, None] + d[:, None, None].astype(np.float64)).astype(np.float32).reshape(ns * nd, 1 << bits)


def bit_position(bits, w, bit):
    """(byte, bit) of one bit of weight w's code in its 256-weight block."""
    g, j = divmod(w, 16)
    lo_bits = 2 if bits in (2, 3) else 4
    if bit < lo_bits:
        base, field, pos = 0, lo_bits, bit
    else:
        base, field, pos = 32 * lo_bits, bits - lo_bits, bit - lo_bits
    if field == 4:
        return base + w // 2, 4 * (w % 2) + pos
    if field == 2:
        return base + 4 * g + (0, 2, 1, 3)[j // 4], 2 * (j % 4) + pos
    return base + 2 * g + j // 8, j % 8


def spec_pack(codes, bits):
    out = np.zeros((codes.shape[0], 32 * bits), dtype=np.uint8)
    for w in range(256):
        for bit in range(bits):
            byte, sh = bit_position(bits, w, bit)
            out[:, byte] |= ((codes[:, w] >> bit) & 1).astype(np.uint8) << np.uint8(sh)
    return out


def levels():
    assert set(HINT_V2_TABLES) == set(HINT_V2_CONSTANTS_HEX) == set(SPEC)
    failed = []
    for bits, (name, _, _, _, _, _, ks, kd, tie, neg_zero, sha) in SPEC.items():
        f = HINT_V2_TABLES[bits]
        assert f.name == name and parse(name) == f and HINT_V2_CONSTANTS_HEX[bits] == (ks, kd), name
        assert f.verify_f32_fma() == (0, 0, 0), f"HINT{bits}: f32 FMA/muladd mismatch"
        v = spec_values(bits)
        q = np.rint(v)
        t = f.table()
        assert t.dtype == np.int8 and np.array_equal(t, q), f"HINT{bits}: table() differs from the formula"
        assert np.abs(q).max() == 127 and all(len(np.unique(r)) == 1 << bits for r in q), f"HINT{bits}: range or duplicates"
        got_tie = float(np.min(np.abs(np.abs(v.astype(np.float64) - np.floor(v)) - 0.5)))
        got_zero = int(np.sum((q == 0) & np.signbit(q)))
        got_sha = hashlib.sha256(t.tobytes()).hexdigest()
        if abs(got_tie - tie) > 1e-5 or got_zero != neg_zero or got_sha != sha:
            failed.append(f"HINT{bits}: tie {got_tie:.3e}, -0.0 pairs {got_zero}, sha256 {got_sha}")
    assert not failed, "\n".join(["levels differ from the pins:"] + failed)


def packing():
    rng = np.random.default_rng(292)
    for bits in SPEC:
        assert b256_plane_block_bytes(bits) == 32 * bits
        places = {bit_position(bits, w, bit) for w in range(256) for bit in range(bits)}
        assert places == {(byte, sh) for byte in range(32 * bits) for sh in range(8)}, f"HINT{bits}: the page's layout has holes"
        one_bit = np.zeros((256 * bits, 256), dtype=np.uint8)
        for w in range(256):
            for bit in range(bits):
                one_bit[w * bits + bit, w] = 1 << bit
        for codes in (one_bit, rng.integers(0, 1 << bits, (64, 256), dtype=np.uint8)):
            want = spec_pack(codes, bits)
            assert np.array_equal(pack_codes_b256_plane(codes, bits), want), f"HINT{bits}: packed bytes"
            assert np.array_equal(unpack_codes_b256_plane(want, bits), codes), f"HINT{bits}: unpacked codes"
        two = rng.integers(0, 1 << bits, (3, 512), dtype=np.uint8)
        want = np.concatenate([spec_pack(two[:, :256], bits), spec_pack(two[:, 256:], bits)], axis=1)
        assert np.array_equal(pack_codes_b256_plane(two, bits), want), f"HINT{bits}: the planes are per 256-weight block"
    # Verify HINT2 G8 5-bit split-plane selector packing (20 B / 256w) round-trips bit-for-bit.
    sels = rng.integers(0, 32, (4, 64), dtype=np.uint8)
    packed_ms = pack_mscales_g8_m5(sels)
    assert packed_ms.shape == (4, 40) and np.array_equal(unpack_mscales_g8_m5(packed_ms), sels)


def decode():
    """Every (selector, code) pair through decode_packed, as an expert bank and as a trunk linear."""
    for bits in SPEC:
        gs = 8 if bits == 2 else 16
        n_rows = SPEC[bits][3] * SPEC[bits][4]
        n_codes = max(gs, 1 << bits)
        # Ensure K is a multiple of 256 and covers all (row, code) pairs.
        n_grps_per_row = n_codes // gs
        reps = max(1, 256 // (n_rows * n_codes))
        codes = np.tile(np.arange(n_codes, dtype=np.uint8) % (1 << bits), n_rows * reps)
        sel = np.tile(np.repeat(np.arange(n_rows, dtype=np.uint8), n_grps_per_row), reps)
        sel2 = np.stack([sel, sel[::-1]])
        codes2 = np.stack([codes, codes])
        packed = np.stack([spec_pack(r.reshape(-1, 256), bits).reshape(-1) for r in codes2])
        want = np.rint(spec_values(bits)).astype(np.int8)[np.repeat(sel2, gs, axis=1), codes2]
        t = HINT_V2_TABLES[bits].table()
        ms_row = pack_mscales_g8_m5(sel2) if bits == 2 else sel2
        assert np.array_equal(hv2.decode_packed(packed[None], ms_row[None], t, bits, stacked=True)[0], want), f"HINT{bits} bank"
        assert np.array_equal(hv2.decode_packed(packed, ms_row, t, bits, stacked=False), want), f"HINT{bits} trunk"


def record(bits, scope="experts"):
    if scope == "trunk":
        lay = "L2G8M5-H256-B256F-RM-V2" if bits == 2 else f"L{bits}G16M8-H256-B256F-RM-V2"
    else:
        lay = "L2G8M5-H256-B256F-V2" if bits == 2 else f"L{bits}G16M8-H256-B256F-V2"
    return {
        "bits": bits,
        "format": "hint2v2-g8-m5" if bits == 2 else f"hint{bits}v2-g16-m8",
        "layout": lay,
        "packing": "b256-plane",
        "table": SPEC[bits][0],
        "levels": np.rint(spec_values(bits)).astype(int).tolist(),
        "tensors": [BANK] if scope == "experts" else [Q_PROJ, SHARED],
    }


def metadata():
    assert hv2.format_id(4) == h4v2.V2_M8_FORMAT
    for bits in SPEC:
        good = record(bits)
        assert (hv2.format_id(bits), hv2.layout_id(bits)) == (good["format"], good["layout"])
        marker = {"expert_format": good["format"]}
        cfg = {"hint_v2": {"experts": good}, "hint4l_quant": marker}
        got_bits, got_lut, _ = hv2.resolve_pack_specs(cfg, ("experts",))["experts"]
        assert got_bits == bits and got_lut.tolist() == good["levels"]
        other = 3 if bits == 6 else bits + 1
        changed = [list(r) for r in good["levels"]]
        changed[-1][0] -= 1
        unregistered = parse("halfbits-s384-o192-ns16-nd16-b11-d16-abs")
        other_fmt = "hint2v2-g8-m5" if other == 2 else f"hint{other}v2-g16-m8"
        other_lay = "L2G8M5-H256-B256F-V2" if other == 2 else f"L{other}G16M8-H256-B256F-V2"
        accepted = []
        for what, bad in (
            ("the width of another format", {"experts": {**good, "bits": other}}),
            ("the table of another width", {"experts": {**good, "table": SPEC[other][0]}}),
            ("one changed level", {"experts": {**good, "levels": changed}}),
            ("no levels", {"experts": {k: v for k, v in good.items() if k != "levels"}}),
            ("an unregistered table",
             {"experts": {**good, "table": unregistered.name, "levels": unregistered.table().tolist()}}),
            ("the format of another width", {"experts": {**good, "format": other_fmt}}),
            ("the layout of another width", {"experts": {**good, "layout": other_lay}}),
            ("another packing", {"experts": {**good, "packing": "contiguous"}}),
            ("no packing", {"experts": {k: v for k, v in good.items() if k != "packing"}}),
            ("no tensor list", {"experts": {k: v for k, v in good.items() if k != "tensors"}}),
            ("an empty tensor list", {"experts": {**good, "tensors": []}}),
        ):
            try:
                hv2.resolve_pack_specs({"hint_v2": bad, "hint4l_quant": marker}, ("experts",))
            except SystemExit:
                continue
            accepted.append(what)
        for what, bad in (("of another width", {"expert_format": other_fmt}), ("missing", {})):
            try:
                hv2.resolve_pack_specs({**cfg, "hint4l_quant": bad}, ("experts",))
            except SystemExit:
                continue
            accepted.append(f"the hint4l_quant format {what}")
        assert not accepted, f"HINT{bits}: records accepted with {accepted}"

        # Trunk layout must carry the row-major -RM-V2 ID; legacy block-major layout ID is refused by name.
        t_good = record(bits, scope="trunk")
        assert hv2.trunk_layout_id(bits) == t_good["layout"]
        t_marker = {"trunk_format": t_good["format"], "trunk_layout": t_good["layout"]}
        t_cfg = {"hint_v2": {"trunk": t_good}, "hint4l_quant": t_marker}
        got_tb, _, _ = hv2.resolve_pack_specs(t_cfg, ("trunk",))["trunk"]
        assert got_tb == bits
        old_lay = hv2.layout_id(bits)
        for label, bad_cfg in (
            ("legacy block-major layout in hint_v2.trunk",
             {"hint_v2": {"trunk": {**t_good, "layout": old_lay}}, "hint4l_quant": t_marker}),
            ("legacy block-major trunk_layout in hint4l_quant",
             {"hint_v2": {"trunk": t_good}, "hint4l_quant": {**t_marker, "trunk_layout": old_lay}}),
        ):
            try:
                hv2.resolve_pack_specs(bad_cfg, ("trunk",))
            except SystemExit as exc:
                assert old_lay in str(exc) and t_good["layout"] in str(exc), str(exc)
            else:
                raise AssertionError(f"HINT{bits} trunk accepted {label}")


BANK = "model.language_model.layers.0.mlp.experts.down_proj"
Q_PROJ = "model.language_model.layers.0.self_attn.q_proj"  # K = 256: HINT8 scales are 1-D
SHARED = "model.language_model.layers.0.mlp.shared_expert.down_proj"  # K = 512: HINT8 scales are [2, N]
SHAPES = {BANK: (8, 512), Q_PROJ: (4, 256), SHARED: (4, 512)}  # the bank is [2, 4, 512]


def random_tensor(rng, b, bits):
    """(codes, selectors, scales, int8) as stored, from random codes; int8 comes from the formula."""
    n, k = SHAPES[b]
    gs = 8 if bits == 2 else 16
    n_rows = SPEC[bits][3] * SPEC[bits][4]
    codes = rng.integers(0, 1 << bits, (n, k), dtype=np.uint8)
    sel = rng.integers(0, n_rows, (n, k // gs), dtype=np.uint8)
    sc = rng.random((n, k // 256), dtype=np.float32)
    q = np.rint(spec_values(bits)).astype(np.int8)[np.repeat(sel, gs, axis=1), codes]
    packed = spec_pack(codes.reshape(-1, 256), bits).reshape(n, -1)
    ms_packed = pack_mscales_g8_m5(sel) if bits == 2 else sel
    if b == BANK:
        return tuple(x.reshape(2, 4, -1) for x in (packed, ms_packed, sc, q))
    return packed, np.ascontiguousarray(ms_packed), np.ascontiguousarray(sc.T), q


def packed_entries(b, tensor):
    return [(f"{b}.{x}", dt, list(a.shape), a.tobytes())
            for x, dt, a in zip(("weight", "mscales", "scales"), ("U8", "U8", "F32"), tensor)]


def hint8_entries(b, tensor):
    _, _, sc, q = tensor
    sc = sc.reshape(-1) if b == Q_PROJ else sc
    return [(f"{b}.weight", "I8", list(q.shape), q.tobytes()), (f"{b}.scales", "F32", list(sc.shape), sc.tobytes())]


def write_pack(d, entries, cfg):
    d.mkdir()
    st.write_shard(d / "a.safetensors", None, entries)
    wm = {k: "a.safetensors" for k, _, _, _ in entries}
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))
    (d / "config.json").write_text(json.dumps(cfg))


def config(d):
    return json.loads((d / "config.json").read_text())


def hint8_tensor(rng, b):
    """A HINT8 trunk linear in random_tensor's form: any int8 level, not only those of a table."""
    n, k = SHAPES[b]
    q = rng.integers(-127, 128, (n, k), dtype=np.int8)
    return None, None, rng.random((k // 256, n), dtype=np.float32), q


def base_pack(d, rng):
    """HINT4 v2 experts beside a HINT8 trunk, as hint4_v2.py writes it."""
    r = record(4)
    entries = packed_entries(BANK, random_tensor(rng, BANK, 4))
    for b in (Q_PROJ, SHARED):
        entries += hint8_entries(b, hint8_tensor(rng, b))
    write_pack(d, entries, {"hint4l_quant": {"expert_format": r["format"], "trunk_format": "hint8"},
                            "hint4_v2": {"table": r["table"], "levels": r["levels"]}})


def full_config(bits):
    """The config of a pack with every tensor of SHAPES at this width."""
    re = record(bits, scope="experts")
    rt = record(bits, scope="trunk")
    return {
        "hint4l_quant": {
            "expert_format": re["format"],
            "expert_layout": re["layout"],
            "trunk_format": rt["format"],
            "trunk_layout": rt["layout"],
        },
        "hint_v2": {"experts": {**re, "tensors": [BANK]}, "trunk": {**rt, "tensors": sorted((Q_PROJ, SHARED))}},
        **({"hint4_v2": {"table": re["table"], "levels": re["levels"]}} if bits == 4 else {}),
    }


def expand():
    rng = np.random.default_rng(293)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        base_pack(root / "base", rng)
        for bits in SPEC:
            tensors = {b: random_tensor(rng, b, bits) for b in SHAPES}
            pack, i8 = root / f"w{bits}", root / f"w{bits}-i8"
            write_pack(pack, [e for b, t in tensors.items() for e in packed_entries(b, t)], full_config(bits))
            assert hv2.main(["expand", "--pack", str(pack), "--dst", str(i8)]) == 0
            got = st.Source(i8)
            want = {e[0]: e[1:] for b, t in tensors.items() for e in hint8_entries(b, t)}
            assert set(got.wm) == set(want), sorted(got.wm)
            for k, v in want.items():
                assert tuple(got.read(k)) == v, f"HINT{bits}: expanded {k}"
            for sc in ("experts", "trunk"):
                assert config(i8)["decoded_from"][sc]["bits"] == bits and "hint_v2" not in config(i8), f"HINT{bits}: {sc}"
            assert hv2.main(["check", "--base", str(root / "base"), "--pack", str(pack), "--expanded", str(i8)]) == 0


def expand_hint4_v2_experts_with_v2_trunk():
    """Experts recorded by hint4_v2 beside a trunk recorded by hint_v2: expand must decode both."""
    rng = np.random.default_rng(297)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for bits in SPEC:
            tensors = {b: random_tensor(rng, b, 4 if b == BANK else bits) for b in SHAPES}
            cfg = full_config(bits)
            experts = record(4)
            del cfg["hint_v2"]["experts"]
            cfg["hint4_v2"] = {"table": experts["table"], "levels": experts["levels"]}
            cfg["hint4l_quant"].update(expert_format=experts["format"], expert_layout=experts["layout"])
            pack, i8 = root / f"w{bits}", root / f"w{bits}-i8"
            write_pack(pack, [e for b, t in tensors.items() for e in packed_entries(b, t)], cfg)
            assert hv2.main(["expand", "--pack", str(pack), "--dst", str(i8)]) == 0
            got = st.Source(i8)
            for b, t in tensors.items():
                for k, *v in hint8_entries(b, t):
                    assert list(got.read(k)) == v, f"HINT{bits} trunk: expanded {k}"


def refused_expand_leaves_nothing():
    """expand must refuse a wrong selector dtype before it creates anything, or every later run stops at the leftover."""
    rng = np.random.default_rng(298)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        entries = [e for b in SHAPES for e in packed_entries(b, random_tensor(rng, b, 5))]
        k, _, shape, raw = entries[-2]
        assert k == f"{SHARED}.mscales"
        entries[-2] = (k, "I8", shape, raw)
        write_pack(root / "pack", entries, full_config(5))
        try:
            hv2.main(["expand", "--pack", str(root / "pack"), "--dst", str(root / "i8")])
        except SystemExit as exc:
            assert k in str(exc), str(exc)
        else:
            raise AssertionError("expand must refuse I8 selectors")
        assert [p.name for p in root.iterdir()] == ["pack"], sorted(p.name for p in root.iterdir())


def unconverted_tensor():
    """check must refuse a pack whose record lists a trunk linear that kept the base's HINT8 bytes."""
    rng = np.random.default_rng(295)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        base_pack(root / "base", rng)
        base = st.Source(root / "base")
        kept = [(f"{SHARED}.{x}", *base.read(f"{SHARED}.{x}")) for x in ("weight", "scales")]
        for bits in SPEC:
            pack = root / f"w{bits}"
            packed = [e for b in (BANK, Q_PROJ) for e in packed_entries(b, random_tensor(rng, b, bits))]
            write_pack(pack, packed + kept, full_config(bits))
            assert hv2.main(["check", "--base", str(root / "base"), "--pack", str(pack)]) == 1, f"HINT{bits}: check passed"


def emitted_pack():
    """In a pack decoded to HINT8, check must find a listed tensor, or one group, that is not made of the table's levels."""
    rng = np.random.default_rng(296)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        base_pack(root / "base", rng)
        base = st.Source(root / "base")
        for bits in SPEC:
            cfg = full_config(bits)
            cfg["hint4l_quant"] = {"expert_format": "hint8", "trunk_format": "hint8"}
            cfg["decoded_from"] = cfg.pop("hint_v2")
            cfg.pop("hint4_v2", None)
            good = {b: hint8_entries(b, random_tensor(rng, b, bits)) for b in SHAPES}
            kept = {**good, SHARED: [(f"{SHARED}.{x}", *base.read(f"{SHARED}.{x}")) for x in ("weight", "scales")]}
            q = np.frombuffer(good[BANK][0][3], np.int8).copy()
            q[-16:] = rng.integers(-127, 128, 16)
            one_group = {**good, BANK: [(*good[BANK][0][:3], q.tobytes()), good[BANK][1]]}
            for what, tensors, want in (("good", good, 0), ("kept", kept, 1), ("one-group", one_group, 1)):
                pack = root / f"w{bits}-{what}"
                write_pack(pack, [e for entries in tensors.values() for e in entries], cfg)
                got = hv2.main(["check", "--base", str(root / "base"), "--pack", str(pack)])
                assert got == want, f"HINT{bits}: check of the emitted pack '{what}' returned {got}"


def rebuild_experts():
    """Experts rebuilt at another width must not keep the base's hint4_v2 record. Only the rounding is replaced."""
    rng = np.random.default_rng(294)
    with tempfile.TemporaryDirectory() as td, mock.patch.multiple(
        hv2, bank_input=lambda *_: (None, None, None), h_error=lambda *_: 0.0, round_tensor=mock.DEFAULT,
    ) as m, mock.patch.object(hv2.qh, "hessian_source", lambda *_: {}):
        root = Path(td)
        base_pack(root / "base", rng)
        write_pack(root / "src", [
            (f"{BANK}.weight", "BF16", [2, 4, 512], np.zeros((2, 4, 512), dtype=np.uint16).tobytes()),
        ], {})
        for bits in SPEC:
            m["round_tensor"].return_value = random_tensor(rng, BANK, bits)
            dst = root / f"w{bits}"
            assert hv2.main(["build", "--src", str(root / "src"), "--hessians", td, "--base", str(root / "base"),
                             "--dst", str(dst), "--bits", str(bits)]) == 0
            cfg = config(dst)
            want_fmt = "hint2v2-g8-m5" if bits == 2 else f"hint{bits}v2-g16-m8"
            assert cfg["hint4l_quant"]["expert_format"] == cfg["hint_v2"]["experts"]["format"] == want_fmt
            assert ("hint4_v2" in cfg) == (bits == 4), f"HINT{bits}: hint4_v2 record of the base"
            assert hv2.main(["check", "--base", str(root / "base"), "--pack", str(dst)]) == 0


GU_BANK = "model.language_model.layers.0.mlp.experts.gate_up_proj"


def _two_bank_base(d, rng):
    """Base pack with both gate_up_proj and down_proj expert banks plus two trunk linears."""
    r = record(4)
    entries = []
    for b in (GU_BANK, BANK):
        entries += packed_entries(b, random_tensor(rng, BANK, 4))
    for b in (Q_PROJ, SHARED):
        entries += hint8_entries(b, hint8_tensor(rng, b))
    write_pack(d, entries, {
        "hint4l_quant": {"expert_format": r["format"], "trunk_format": "hint8"},
        "hint4_v2": {"table": r["table"], "levels": r["levels"]},
    })


def mixed_width_roundtrip_and_guards():
    """One-pass --trunk-bits and --down-bits builds, expand, check, emit-as-hint8, and fail-closed refusals."""
    rng = np.random.default_rng(299)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        base = root / "base"
        _two_bank_base(base, rng)
        base_src = root / "base-src"
        # Minimal 16-bit source stub for trunk shape classification (K=256 and K=512).
        src_entries = [
            (f"{b}.weight", "BF16", list(SHAPES[b]), np.zeros(SHAPES[b], dtype=np.uint16).tobytes())
            for b in (Q_PROJ, SHARED)
        ] + [
            (f"{b}.weight", "BF16", [2, 4, 512], np.zeros((2, 4, 512), dtype=np.uint16).tobytes())
            for b in (GU_BANK, BANK)
        ]
        write_pack(base_src, src_entries, {})

        # Pre-generate deterministic mock outputs per (kind, bits) so build+expand == build --emit-as-hint8.
        fixed = {}
        for bits in (2, 3, 4, 5, 6):
            fixed[(GU_BANK, bits)] = random_tensor(rng, BANK, bits)
            fixed[(BANK, bits)] = random_tensor(rng, BANK, bits)
            fixed[(Q_PROJ, bits)] = random_tensor(rng, Q_PROJ, bits)
            fixed[(SHARED, bits)] = random_tensor(rng, SHARED, bits)

        def fake_bank(_src, _hess, b):
            return b, None, None

        def fake_trunk(_src, _hess, b):
            return b, None, None

        def fake_round(rot_name, _h, form):
            b_width = int(form.lut.shape[1]).bit_length() - 1
            c, m, sc, q = fixed[(rot_name, b_width)]
            # Real round_tensor returns block-major mscales [n_ms, N] for stacked=False.
            return c, (m if form.stacked else np.ascontiguousarray(m.T)), sc, q

        with mock.patch.multiple(
            hv2, bank_input=fake_bank, trunk_input=fake_trunk, h_error=lambda *_: 0.0, round_tensor=fake_round,
        ), mock.patch.object(hv2.qh, "hessian_source", lambda *_: {}):
            # 1. One-pass HINT3 gate_up + HINT5 down_proj + HINT5 trunk (packed + expand + emit-as-hint8).
            p_53 = root / "mix-53"
            x_53 = root / "mix-53-i8"
            e_53 = root / "mix-53-emit"
            assert hv2.main([
                "build", "--src", str(base_src), "--hessians", td, "--base", str(base), "--dst", str(p_53),
                "--bits", "3", "--down-bits", "5", "--trunk-bits", "5", "--scope", "all",
            ]) == 0
            cfg53 = config(p_53)
            assert cfg53["hint4l_quant"]["expert_format"] == "hint3+down5v2-g16-m8"
            assert cfg53["hint4l_quant"]["expert_layout"] == "L3+D5G16M8-H256-B256F-V2"
            assert cfg53["hint4l_quant"]["trunk_format"] == "hint5v2-g16-m8"
            assert cfg53["hint4l_quant"]["trunk_layout"] == "L5G16M8-H256-B256F-RM-V2"
            assert "hint4_v2" not in cfg53
            assert cfg53["hint_v2"]["experts"]["bits"] == 3
            assert cfg53["hint_v2"]["experts"]["down_proj"]["bits"] == 5
            assert cfg53["hint_v2"]["experts"]["down_proj"]["tensors"] == [BANK]
            assert cfg53["hint_v2"]["trunk"]["bits"] == 5

            assert hv2.main(["expand", "--pack", str(p_53), "--dst", str(x_53), "--scope", "all"]) == 0
            assert hv2.main([
                "check", "--base", str(base), "--pack", str(p_53), "--expanded", str(x_53),
                "--bits", "3", "--down-bits", "5", "--trunk-bits", "5", "--scope", "all",
            ]) == 0

            assert hv2.main([
                "build", "--src", str(base_src), "--hessians", td, "--base", str(base), "--dst", str(e_53),
                "--bits", "3", "--down-bits", "5", "--trunk-bits", "5", "--scope", "all", "--emit-as-hint8",
            ]) == 0
            assert hv2.main([
                "check", "--base", str(base), "--pack", str(e_53),
                "--bits", "3", "--down-bits", "5", "--trunk-bits", "5", "--scope", "all",
            ]) == 0
            X53, E53 = st.Source(x_53), st.Source(e_53)
            assert set(X53.wm) == set(E53.wm)
            for k in sorted(X53.wm):
                assert X53.read(k) == E53.read(k), f"mix-53 emit-as-hint8 mismatch on {k}"

            # 2. One-pass HINT4 gate_up + HINT6 down_proj (experts only): must drop base's hint4_v2 record!
            p_64 = root / "mix-64-exp"
            assert hv2.main([
                "build", "--src", str(base_src), "--hessians", td, "--base", str(base), "--dst", str(p_64),
                "--bits", "4", "--down-bits", "6", "--scope", "experts",
            ]) == 0
            cfg64 = config(p_64)
            assert cfg64["hint4l_quant"]["expert_format"] == "hint4+down6v2-g16-m8"
            assert "hint4_v2" not in cfg64, "mixed 4+down6 pack must not keep uniform hint4_v2 record"
            assert hv2.main(["check", "--base", str(base), "--pack", str(p_64), "--scope", "experts"]) == 0

            # 3. One-pass HINT6 trunk + HINT4 uniform experts: keeps hint4_v2 for uniform 4-bit experts.
            p_t6_e4 = root / "mix-t6-e4"
            assert hv2.main([
                "build", "--src", str(base_src), "--hessians", td, "--base", str(base), "--dst", str(p_t6_e4),
                "--bits", "4", "--trunk-bits", "6", "--scope", "all",
            ]) == 0
            cfg_t6e4 = config(p_t6_e4)
            assert cfg_t6e4["hint4l_quant"]["expert_format"] == "hint4v2-g16-m8"
            assert cfg_t6e4["hint4l_quant"]["trunk_format"] == "hint6v2-g16-m8"
            assert "hint4_v2" in cfg_t6e4 and "down_proj" not in cfg_t6e4["hint_v2"]["experts"]
            assert hv2.main(["check", "--base", str(base), "--pack", str(p_t6_e4), "--scope", "all"]) == 0

            # 3b. One-pass HINT4/2 (HINT4 trunk + HINT2 G8 4s x 8d experts) AND HINT4 down + HINT2 gate_up!
            p_42 = root / "mix-h4t-h2e"
            x_42 = root / "mix-h4t-h2e-i8"
            assert hv2.main([
                "build", "--src", str(base_src), "--hessians", td, "--base", str(base), "--dst", str(p_42),
                "--bits", "2", "--trunk-bits", "4", "--scope", "all",
            ]) == 0
            cfg42 = config(p_42)
            assert cfg42["hint4l_quant"]["expert_format"] == "hint2v2-g8-m5"
            assert cfg42["hint4l_quant"]["trunk_format"] == "hint4v2-g16-m8"
            assert "hint4_v2" not in cfg42
            assert hv2.main(["expand", "--pack", str(p_42), "--dst", str(x_42), "--scope", "all"]) == 0
            assert hv2.main([
                "check", "--base", str(base), "--pack", str(p_42), "--expanded", str(x_42),
                "--bits", "2", "--trunk-bits", "4", "--scope", "all",
            ]) == 0

            # Mixing 2-bit (G8M5) with 3..6-bit (G16M8) via --down-bits is refused before begin().
            for b_e, b_d, nm in ((2, 4, "bad-2d4"), (3, 2, "bad-3d2")):
                try:
                    hv2.main([
                        "build", "--src", str(base_src), "--hessians", td, "--base", str(base),
                        "--dst", str(root / nm), "--bits", str(b_e), "--down-bits", str(b_d), "--scope", "experts",
                    ])
                except SystemExit as exc:
                    assert "2-bit" in str(exc) and "--down-bits" in str(exc), str(exc)
                else:
                    raise AssertionError(f"must refuse --bits {b_e} --down-bits {b_d}")
                assert not (root / nm).exists() and not (root / f"{nm}.partial").exists()
            for fn in (
                lambda: hv2.expert_format_id(2, 4),
                lambda: hv2.expert_format_id(3, 2),
                lambda: hv2.expert_layout_id(2, 4),
                lambda: hv2.expert_layout_id(3, 2),
            ):
                try:
                    fn()
                except ValueError:
                    continue
                raise AssertionError("expert_format_id/expert_layout_id must refuse mixing 2-bit with 3..6-bit")

            # 4. Fail-closed CLI flag guards across build, expand, AND check (must leave no .partial or dst).
            for label, bad_argv in (
                ("build trunk-bits with experts scope",
                 ["build", "--src", str(base_src), "--hessians", td, "--base", str(base),
                  "--dst", str(root / "bad-tb"), "--bits", "3", "--trunk-bits", "5", "--scope", "experts"]),
                ("build down-bits with trunk scope",
                 ["build", "--src", str(base_src), "--hessians", td, "--base", str(base),
                  "--dst", str(root / "bad-db"), "--bits", "3", "--down-bits", "5", "--scope", "trunk"]),
                ("expand trunk-bits with experts scope",
                 ["expand", "--pack", str(p_53), "--dst", str(root / "bad-etb"),
                  "--trunk-bits", "5", "--scope", "experts"]),
                ("expand down-bits with trunk scope",
                 ["expand", "--pack", str(p_53), "--dst", str(root / "bad-edb"),
                  "--down-bits", "5", "--scope", "trunk"]),
                ("check trunk-bits with experts scope",
                 ["check", "--base", str(base), "--pack", str(p_53),
                  "--trunk-bits", "5", "--scope", "experts"]),
                ("check down-bits with trunk scope",
                 ["check", "--base", str(base), "--pack", str(p_53),
                  "--down-bits", "5", "--scope", "trunk"]),
            ):
                try:
                    hv2.main(bad_argv)
                except SystemExit:
                    continue
                raise AssertionError(f"expected refusal for {label}")
            for nm in ("bad-tb", "bad-db", "bad-etb", "bad-edb"):
                assert not (root / nm).exists() and not (root / f"{nm}.partial").exists()

            # 5. --down-bits on a single-bank base (no gate_up_proj) fails closed before begin().
            one_bank = root / "one-bank"
            base_pack(one_bank, rng)
            try:
                hv2.main([
                    "build", "--src", str(base_src), "--hessians", td, "--base", str(one_bank),
                    "--dst", str(root / "bad-one"), "--bits", "3", "--down-bits", "5", "--scope", "experts",
                ])
            except SystemExit:
                pass
            else:
                raise AssertionError("--down-bits with only down_proj banks must fail closed")
            assert not (root / "bad-one").exists() and not (root / "bad-one.partial").exists()

        # 6. Metadata fail-closed tests on corrupted down_proj records.
        good_exp = {**record(3), "tensors": sorted((GU_BANK, BANK)), "down_proj": {**record(5), "tensors": [BANK]}}
        good_cfg = {"hint_v2": {"experts": good_exp}, "hint4l_quant": {"expert_format": "hint3+down5v2-g16-m8"}}
        assert hv2.resolve_pack_specs(good_cfg, ("experts",), expect_bits=3, expect_down_bits=5)["experts"][0] == 3
        for what, bad_cfg in (
            ("uniform marker on mixed pack", {**good_cfg, "hint4l_quant": {"expert_format": "hint3v2-g16-m8"}}),
            ("duplicate down_bits == bits", {
                "hint_v2": {"experts": {**good_exp, "down_proj": {**record(3), "tensors": [BANK]}}},
                "hint4l_quant": {"expert_format": "hint3v2-g16-m8"},
            }),
            ("gate_up_proj listed in down_proj", {
                "hint_v2": {"experts": {**good_exp, "down_proj": {**record(5), "tensors": [GU_BANK, BANK]}}},
                "hint4l_quant": {"expert_format": "hint3+down5v2-g16-m8"},
            }),
            ("down_proj in trunk scope", {
                "hint_v2": {"trunk": {**record(5, scope="trunk"), "tensors": [Q_PROJ], "down_proj": {**record(6), "tensors": [BANK]}}},
                "hint4l_quant": {"trunk_format": "hint5v2-g16-m8", "trunk_layout": hv2.trunk_layout_id(5)},
            }),
        ):
            try:
                hv2.resolve_pack_specs(bad_cfg, ("experts", "trunk"))
            except SystemExit:
                continue
            raise AssertionError(f"resolve_pack_specs accepted {what}")

        # 7. Wrong --down-bits assertion on expand/check must fail closed.
        try:
            hv2.resolve_pack_specs(good_cfg, ("experts",), expect_bits=3, expect_down_bits=6)
        except SystemExit:
            pass
        else:
            raise AssertionError("resolve_pack_specs accepted mismatched expect_down_bits")

        # 8. Swapping 5-bit down_proj weights into 3-bit gate_up_proj on an emit-as-hint8 pack fails check()!
        swapped = root / "mix-53-swap"
        swapped.mkdir()
        for p in e_53.iterdir():
            (swapped / p.name).write_bytes(p.read_bytes())
        gu_raw = st.Source(e_53).read(f"{GU_BANK}.weight")[2]
        dn_raw = st.Source(e_53).read(f"{BANK}.weight")[2]
        assert gu_raw != dn_raw
        s_bytes = bytearray((swapped / "a.safetensors").read_bytes())
        pos = bytes(s_bytes).index(gu_raw)
        s_bytes[pos : pos + len(gu_raw)] = dn_raw
        (swapped / "a.safetensors").write_bytes(s_bytes)
        assert hv2.main(["check", "--base", str(base), "--pack", str(swapped), "--scope", "all"]) == 1


def build_input_and_check_completeness_guards() -> None:
    """Upfront build validation (missing src tensor, shape mismatch, NaN/Inf) and check completeness."""
    rng = np.random.default_rng(1231)

    def _write_src(dst: Path, tensors: list[tuple[str, str, list[int], bytes]]) -> None:
        dst.mkdir(parents=True)
        st.write_shard(dst / "a.safetensors", None, tensors)
        (dst / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {k: "a.safetensors" for k, _, _, _ in tensors}})
        )
        (dst / "config.json").write_text(json.dumps({"model_type": "test"}))

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        base = root / "base"
        base_pack(base, rng)
        # Also place an auxiliary subdirectory in base to verify finish() preserves subdirs.
        aux_dir = base / "tokenizer-compat"
        aux_dir.mkdir()
        (aux_dir / "marker.txt").write_text("keep-me\n")

        E, N, K = 2, 4, 512
        N_Q, K_Q = SHAPES[Q_PROJ]
        N_SH, K_SH = SHAPES[SHARED]
        w_exp = rng.standard_normal((E, N, K), dtype=np.float32)
        w_q = rng.standard_normal((N_Q, K_Q), dtype=np.float32)
        w_sh = rng.standard_normal((N_SH, K_SH), dtype=np.float32)

        def _fake_round(rot, h, form):
            bits = int(form.lut.shape[1]).bit_length() - 1
            gs = hv2.group_size_for_bits(bits)
            n_rows = form.lut.shape[0]
            if form.stacked:
                e_dim, n_dim, k_dim = rot.shape
                c = rng.integers(0, 1 << bits, size=(e_dim, n_dim, k_dim), dtype=np.uint8)
                m_raw = rng.integers(0, n_rows, size=(e_dim, n_dim, k_dim // gs), dtype=np.uint8)
                m = hv2.pack_mscales_g8_m5(m_raw) if bits == 2 else m_raw
                sc = np.full((e_dim, n_dim, k_dim // 256), 0.05, dtype=np.float32)
                codes = pack_codes_b256_plane(c, bits)
                q = hv2.decode_packed(codes, m, form.lut, bits, stacked=True)
                return codes, m, sc, q
            n_dim, k_dim = rot.shape
            c = rng.integers(0, 1 << bits, size=(n_dim, k_dim), dtype=np.uint8)
            m_raw = rng.integers(0, n_rows, size=(n_dim, k_dim // gs), dtype=np.uint8)
            m_row = hv2.pack_mscales_g8_m5(m_raw) if bits == 2 else m_raw
            m = m_row.T.copy()
            sc = np.full((k_dim // 256, n_dim), 0.05, dtype=np.float32)
            codes = pack_codes_b256_plane(c, bits)
            q = hv2.decode_packed(codes, m_row, form.lut, bits, stacked=False)
            return codes, m, sc, q

        # 1. Source missing one trunk tensor (SHARED) -> named SystemExit, no dst or .partial.
        src_miss = root / "src-miss"
        _write_src(src_miss, [
            (BANK, "F32", [E, N, K], w_exp.tobytes()),
            (f"{Q_PROJ}.weight", "F32", [N_Q, K_Q], w_q.tobytes()),
        ])
        with (
            mock.patch.object(hv2, "round_tensor", side_effect=_fake_round),
            mock.patch.object(hv2, "h_error", return_value=0.01),
            mock.patch.object(hv2.qh, "hessian_source", return_value={"tool_commit": "t"}),
            mock.patch.object(hv2.qh, "_tool_commit", return_value="t"),
            mock.patch.object(hv2, "bank_input", return_value=(w_exp, np.ones((E, K // 256, 256, 256), np.float32), {})),
            mock.patch.object(hv2, "trunk_input", side_effect=lambda s, h, b: (w_q if b == Q_PROJ else w_sh, np.eye(K_Q if b == Q_PROJ else K_SH, dtype=np.float32), {})),
        ):
            dst_miss = root / "out-miss"
            try:
                hv2.main([
                    "build", "--src", str(src_miss), "--hessians", td, "--base", str(base),
                    "--dst", str(dst_miss), "--bits", "5", "--scope", "trunk",
                ])
            except SystemExit as exc:
                assert SHARED in str(exc), f"expected {SHARED} named in refusal, got {exc}"
            else:
                raise AssertionError("build must refuse when a base trunk target is missing from src")
            assert not dst_miss.exists() and not dst_miss.with_name(dst_miss.name + ".partial").exists()

            # 2. Source with N off by one on Q_PROJ -> named SystemExit, no dst or .partial.
            src_badn = root / "src-badn"
            w_q_bad = rng.standard_normal((N_Q + 1, K_Q), dtype=np.float32)
            _write_src(src_badn, [
                (BANK, "F32", [E, N, K], w_exp.tobytes()),
                (f"{Q_PROJ}.weight", "F32", [N_Q + 1, K_Q], w_q_bad.tobytes()),
                (f"{SHARED}.weight", "F32", [N_SH, K_SH], w_sh.tobytes()),
            ])
            dst_badn = root / "out-badn"
            try:
                hv2.main([
                    "build", "--src", str(src_badn), "--hessians", td, "--base", str(base),
                    "--dst", str(dst_badn), "--bits", "5", "--scope", "trunk",
                ])
            except SystemExit as exc:
                assert Q_PROJ in str(exc) and "shape" in str(exc), f"got {exc}"
            else:
                raise AssertionError("build must refuse when src N differs from base")
            assert not dst_badn.exists() and not dst_badn.with_name(dst_badn.name + ".partial").exists()

            # 3. Source with a single NaN (F32) and +Inf (BF16) -> named SystemExit, no dst or .partial.
            src_nan = root / "src-nan"
            w_sh_nan = w_sh.copy()
            w_sh_nan[1, 17] = np.float32("nan")
            bf16_q = np.zeros((N_Q, K_Q), dtype="<u2")
            bf16_q[0, 3] = np.uint16(0x7F80)  # BF16 +Inf
            _write_src(src_nan, [
                (BANK, "F32", [E, N, K], w_exp.tobytes()),
                (f"{Q_PROJ}.weight", "BF16", [N_Q, K_Q], bf16_q.tobytes()),
                (f"{SHARED}.weight", "F32", [N_SH, K_SH], w_sh_nan.tobytes()),
            ])
            dst_nan = root / "out-nan"
            try:
                hv2.main([
                    "build", "--src", str(src_nan), "--hessians", td, "--base", str(base),
                    "--dst", str(dst_nan), "--bits", "5", "--scope", "trunk",
                ])
            except SystemExit as exc:
                msg = str(exc)
                assert Q_PROJ in msg and SHARED in msg and "non-finite" in msg, f"got {msg}"
            else:
                raise AssertionError("build must refuse non-finite weights in src")
            assert not dst_nan.exists() and not dst_nan.with_name(dst_nan.name + ".partial").exists()

            # 4. Good build succeeds and preserves auxiliary subdirectory from base.
            src_ok = root / "src-ok"
            _write_src(src_ok, [
                (BANK, "F32", [E, N, K], w_exp.tobytes()),
                (f"{Q_PROJ}.weight", "F32", [N_Q, K_Q], w_q.tobytes()),
                (f"{SHARED}.weight", "F32", [N_SH, K_SH], w_sh.tobytes()),
            ])
            dst_ok = root / "out-ok"
            assert hv2.main([
                "build", "--src", str(src_ok), "--hessians", td, "--base", str(base),
                "--dst", str(dst_ok), "--bits", "5", "--scope", "trunk",
            ]) == 0
            assert (dst_ok / "tokenizer-compat" / "marker.txt").read_text() == "keep-me\n"
            assert hv2.main(["check", "--base", str(base), "--pack", str(dst_ok), "--bits", "5", "--scope", "trunk"]) == 0

            # 5. check() rejects a pack whose recorded hint_v2.trunk.tensors omits a base target (even if kept as HINT8).
            skipped = root / "skipped-trunk"
            skipped.mkdir()
            for p in dst_ok.iterdir():
                if p.is_file():
                    (skipped / p.name).write_bytes(p.read_bytes())
            # Revert SHARED back to base HINT8 and remove it from hint_v2.trunk.tensors (the exact silent-skip bug).
            wm_s = json.loads((skipped / "model.safetensors.index.json").read_text())
            wm_s["weight_map"].pop(f"{SHARED}.mscales", None)
            (skipped / "model.safetensors.index.json").write_text(json.dumps(wm_s))
            hdr_b, off_b = hv2.read_safetensors_header(base / "a.safetensors")
            hdr_p, off_p = hv2.read_safetensors_header(dst_ok / "a.safetensors")
            meta_p = hdr_p.pop("__metadata__", None)
            ents = []
            for k in sorted(hdr_p):
                if k.startswith(f"{SHARED}."):
                    continue
                o0, o1 = hdr_p[k]["data_offsets"]
                ents.append((k, hdr_p[k]["dtype"], hdr_p[k]["shape"], hv2.read_range(dst_ok / "a.safetensors", off_p + o0, o1 - o0)))
            for suf in ("weight", "scales"):
                k = f"{SHARED}.{suf}"
                o0, o1 = hdr_b[k]["data_offsets"]
                ents.append((k, hdr_b[k]["dtype"], hdr_b[k]["shape"], hv2.read_range(base / "a.safetensors", off_b + o0, o1 - o0)))
            st.write_shard(skipped / "a.safetensors", meta_p, ents)
            cfg_s = config(skipped)
            cfg_s["hint_v2"]["trunk"]["tensors"] = [Q_PROJ]
            (skipped / "config.json").write_text(json.dumps(cfg_s))
            assert hv2.main(["check", "--base", str(base), "--pack", str(skipped), "--bits", "5", "--scope", "trunk"]) == 1

            # 6. check() rejects non-strict JSON NaN in config.json.
            nan_cfg_pack = root / "nan-cfg"
            nan_cfg_pack.mkdir()
            for p in dst_ok.iterdir():
                if p.is_file():
                    (nan_cfg_pack / p.name).write_bytes(p.read_bytes())
            cfg_n = config(nan_cfg_pack)
            cfg_n["hint_v2"]["trunk"]["relative_h_error"][Q_PROJ] = float("nan")
            (nan_cfg_pack / "config.json").write_text(json.dumps(cfg_n, allow_nan=True))
            try:
                hv2.main(["check", "--base", str(base), "--pack", str(nan_cfg_pack), "--bits", "5", "--scope", "trunk"])
            except SystemExit as exc:
                assert "NaN" in str(exc), f"got {exc}"
            else:
                raise AssertionError("check must refuse non-strict JSON NaN in config.json")

            # 7. Post-rounding non-finite scale refusal (hint_v2.py build).
            def _nan_scale_round(rot, h, form):
                c, m, sc, q = _fake_round(rot, h, form)
                sc = sc.copy()
                sc.flat[0] = np.float32("nan")
                return c, m, sc, q

            with mock.patch.object(hv2, "round_tensor", side_effect=_nan_scale_round):
                dst_nsc = root / "out-nan-scale"
                try:
                    hv2.main([
                        "build", "--src", str(src_ok), "--hessians", td, "--base", str(base),
                        "--dst", str(dst_nsc), "--bits", "5", "--scope", "trunk",
                    ])
                except SystemExit as exc:
                    assert "non-finite scale" in str(exc), f"got {exc}"
                else:
                    raise AssertionError("build must refuse non-finite scale after rounding")
                assert not dst_nsc.exists()

            # 8. Post-rounding non-finite h_error refusal (hint_v2.py build).
            with mock.patch.object(hv2, "h_error", return_value=float("nan")):
                dst_nerr = root / "out-nan-err"
                try:
                    hv2.main([
                        "build", "--src", str(src_ok), "--hessians", td, "--base", str(base),
                        "--dst", str(dst_nerr), "--bits", "5", "--scope", "trunk",
                    ])
                except SystemExit as exc:
                    assert "non-finite relative_h_error" in str(exc), f"got {exc}"
                else:
                    raise AssertionError("build must refuse non-finite h_error after rounding")
                assert not dst_nerr.exists()

            # 9. publish_pack() allow_nan=False rejects NaN in metadata before writing config.json.
            part_nan = root / "fin-nan.partial"
            part_nan.mkdir()
            (part_nan / "a.safetensors").write_bytes((dst_ok / "a.safetensors").read_bytes())
            nan_rec = {**record(5, scope="trunk"), "relative_h_error": {Q_PROJ: float("nan")}}
            try:
                hv2.publish_pack(
                    base, part_nan, root / "fin-nan",
                    json.loads((dst_ok / "model.safetensors.index.json").read_text())["weight_map"],
                    json.loads((base / "config.json").read_text()),
                    {"trunk": {"format": "hint5v2-g16-m8", "record": nan_rec}},
                )
            except ValueError as exc:
                assert "NaN" in str(exc) or "Out of range" in str(exc), f"got {exc}"
            else:
                raise AssertionError("publish_pack must refuse NaN via allow_nan=False")
            assert not (root / "fin-nan").exists()

            # 10. check() catches logical shape mismatch vs base on BOTH packed U8 and emit-as-hint8 I8 packs.
            bad_sh_pack = root / "bad-shape-packed"
            bad_sh_pack.mkdir()
            for p in dst_ok.iterdir():
                if p.is_file():
                    (bad_sh_pack / p.name).write_bytes(p.read_bytes())
            # Replace Q_PROJ in bad_sh_pack with N_Q + 1 rows (internally consistent 5-bit U8/mscales/scales, wrong vs base!).
            hdr_ok, off_ok = hv2.read_safetensors_header(dst_ok / "a.safetensors")
            meta_ok = hdr_ok.pop("__metadata__", None)
            ents_sh = []
            for k in sorted(hdr_ok):
                if k.startswith(f"{Q_PROJ}."):
                    continue
                o0, o1 = hdr_ok[k]["data_offsets"]
                ents_sh.append((k, hdr_ok[k]["dtype"], hdr_ok[k]["shape"], hv2.read_range(dst_ok / "a.safetensors", off_ok + o0, o1 - o0)))
            n_bad = N_Q + 1
            ents_sh += [
                (f"{Q_PROJ}.weight", "U8", [n_bad, (K_Q * 5) // 8], np.zeros((n_bad, (K_Q * 5) // 8), dtype=np.uint8).tobytes()),
                (f"{Q_PROJ}.mscales", "U8", [n_bad, 16], np.zeros((n_bad, 16), dtype=np.uint8).tobytes()),
                (f"{Q_PROJ}.scales", "F32", [1, n_bad], np.ones((1, n_bad), dtype=np.float32).tobytes()),
            ]
            st.write_shard(bad_sh_pack / "a.safetensors", meta_ok, ents_sh)
            assert hv2.main(["check", "--base", str(base), "--pack", str(bad_sh_pack), "--bits", "5", "--scope", "trunk"]) == 1

            # Also verify emit-as-hint8 I8 logical shape mismatch caught by check().
            dst_ok_i8 = root / "out-ok-i8"
            assert hv2.main([
                "build", "--src", str(src_ok), "--hessians", td, "--base", str(base),
                "--dst", str(dst_ok_i8), "--bits", "5", "--scope", "trunk", "--emit-as-hint8",
            ]) == 0
            bad_sh_i8 = root / "bad-shape-i8"
            bad_sh_i8.mkdir()
            for p in dst_ok_i8.iterdir():
                if p.is_file():
                    (bad_sh_i8 / p.name).write_bytes(p.read_bytes())
            hdr_i8, off_i8 = hv2.read_safetensors_header(dst_ok_i8 / "a.safetensors")
            meta_i8 = hdr_i8.pop("__metadata__", None)
            ents_i8 = []
            for k in sorted(hdr_i8):
                if k.startswith(f"{Q_PROJ}."):
                    continue
                o0, o1 = hdr_i8[k]["data_offsets"]
                ents_i8.append((k, hdr_i8[k]["dtype"], hdr_i8[k]["shape"], hv2.read_range(dst_ok_i8 / "a.safetensors", off_i8 + o0, o1 - o0)))
            lvl0 = int(HINT_V2_TABLES[5].table()[0, 0])
            ents_i8 += [
                (f"{Q_PROJ}.weight", "I8", [n_bad, K_Q], np.full((n_bad, K_Q), lvl0, dtype=np.int8).tobytes()),
                (f"{Q_PROJ}.scales", "F32", [n_bad], np.ones((n_bad,), dtype=np.float32).tobytes()),
            ]
            st.write_shard(bad_sh_i8 / "a.safetensors", meta_i8, ents_i8)
            assert hv2.main(["check", "--base", str(base), "--pack", str(bad_sh_i8), "--bits", "5", "--scope", "trunk"]) == 1

            # 11. End-to-end refusal of legacy block-major trunk layout ID (L5G16M8-H256-B256F-V2) in expand & check.
            for label, mutate in (
                ("hint_v2.trunk.layout", lambda c: c["hint_v2"]["trunk"].__setitem__("layout", hv2.layout_id(5))),
                ("hint4l_quant.trunk_layout", lambda c: c["hint4l_quant"].__setitem__("trunk_layout", hv2.layout_id(5))),
            ):
                old_pack = root / f"old-trunk-lay-{label.replace('.', '_')}"
                old_pack.mkdir()
                for p in dst_ok.iterdir():
                    if p.is_file():
                        (old_pack / p.name).write_bytes(p.read_bytes())
                c_old = config(old_pack)
                mutate(c_old)
                (old_pack / "config.json").write_text(json.dumps(c_old))
                for cmd in (
                    ["expand", "--pack", str(old_pack), "--dst", str(root / f"exp-{old_pack.name}"), "--scope", "trunk"],
                    ["check", "--base", str(base), "--pack", str(old_pack), "--bits", "5", "--scope", "trunk"],
                ):
                    try:
                        hv2.main(cmd)
                    except SystemExit as exc:
                        assert hv2.layout_id(5) in str(exc) and hv2.trunk_layout_id(5) in str(exc), str(exc)
                    else:
                        raise AssertionError(f"{cmd[0]} must refuse legacy block-major trunk layout ({label})")
                assert not (root / f"exp-{old_pack.name}").exists()
                assert not (root / f"exp-{old_pack.name}.partial").exists()


if __name__ == "__main__":
    packing()
    decode()
    metadata()
    levels()
    expand()
    expand_hint4_v2_experts_with_v2_trunk()
    refused_expand_leaves_nothing()
    unconverted_tensor()
    emitted_pack()
    rebuild_experts()
    mixed_width_roundtrip_and_guards()
    build_input_and_check_completeness_guards()
    print("ok")
