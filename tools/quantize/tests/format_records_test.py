"""The format records of config.json (format_records.py) without a GPU (python3 -I format_records_test.py).

The stored shapes are written out here from docs/formats; nothing expected is computed with the code under test."""
import copy
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np

sys.dont_write_bytecode = True
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import format_records as fr  # noqa: E402
import hint36_format_test as fx  # noqa: E402
import hint_v2 as hv2  # noqa: E402
import quantize_ple_ngram as qn  # noqa: E402
import splice_trunk as st  # noqa: E402

LAYERS = "model.language_model.layers"
BANKS = [f"{LAYERS}.{li}.mlp.experts.{p}" for li in (0, 1) for p in ("down_proj", "gate_up_proj")]
MTP_BANK, MTP_LINEAR = "mtp.layers.0.mlp.experts.down_proj", "mtp.layers.0.self_attn.q_proj"
NGRAM = f"{LAYERS}.2.ple.ple_embedding.ngram_embedding.shard_0.weight"

# format: (weight dtype, elements per 256 weights, selector dtype, elements, bias, trunk selectors one row per output row)
STORED = {
    "hint8": ("I8", 256, None, 0, False, False),
    "hint4l-g16": ("U8", 128, "U64", 1, False, False),
    "hint4l-g32": ("U8", 128, "U32", 1, False, False),
    "hint4l-g8": ("U8", 128, "U64", 2, False, False),
    "hint4l-g16b": ("U8", 128, "U64", 1, True, False),
    "hint4l-g16-m6": ("U8", 128, "U8", 16, False, False),
    "hint4l-g16-m8": ("U8", 128, "U8", 16, False, False),
    "hint2v2-g8-m5": ("U8", 64, "U8", 20, False, True),
    "hint3v2-g16-m8": ("U8", 96, "U8", 16, False, True),
    "hint4v2-g16-m8": ("U8", 128, "U8", 16, False, True),
    "hint5v2-g16-m8": ("U8", 160, "U8", 16, False, True),
    "hint6v2-g16-m8": ("U8", 192, "U8", 16, False, True),
}
ALIKE = {"hint4l-g16-m6", "hint4l-g16-m8", "hint4v2-g16-m8"}  # an expert bank does not show which of these it is


def headers_of(fmt, base, n_blk=2):
    """The headers of an expert bank [2, 4, 256 n_blk] or a linear [4, 256 n_blk]."""
    dtype, width, sel, sels, biases, by_row = STORED[fmt]
    lead = [2, 4] if ".experts." in base else [4]

    def shape(count, by_row):
        return lead + [n_blk * count] if by_row or len(lead) == 2 else [n_blk * count] + lead

    out = {f"{base}.weight": {"dtype": dtype, "shape": lead + [n_blk * width]},
           f"{base}.scales": {"dtype": "F32", "shape": lead if fmt == "hint8" and len(lead) == n_blk == 1 else shape(1, False)}}
    if sel:
        out[f"{base}.mscales"] = {"dtype": sel, "shape": shape(sels, by_row)}
    if biases:
        out[f"{base}.mbiases"] = {"dtype": "U32", "shape": shape(1, False)}
    return out


def headers(**formats):
    """headers_of for {base name: format}, and one tensor that is not quantized."""
    out = {"model.norm.weight": {"dtype": "BF16", "shape": [7]}}
    for base, fmt in formats.items():
        out.update(headers_of(fmt, base))
    return out


def record(fmt, scope, tensors):
    return {**fx.record(int(fmt[4]), scope), "tensors": sorted(tensors)}


def config(**formats):
    """The records of a pack with experts and trunk in these formats: {scope: (format, tensors)}."""
    cfg = {"hint4l_quant": {}}
    for scope, (fmt, tensors) in formats.items():
        cfg["hint4l_quant"]["expert_format" if scope == "experts" else "trunk_format"] = fmt
        if "v2-" in fmt:
            cfg.setdefault("hint_v2", {})[scope] = record(fmt, scope, tensors)
    return cfg


def refusal(fn, *words):
    try:
        fn()
    except SystemExit as exc:
        assert all(w in str(exc) for w in words), f"refused without naming {words}: {exc}"
        return
    raise AssertionError(f"not refused; expected a refusal naming {words}")


def stored_shapes():
    """Every format passes with its own shapes and is refused with those of any other format, but for the alike ones."""
    for base, scope in ((BANKS[0], "experts"), (fx.SHARED, "trunk"), (fx.Q_PROJ, "trunk")):
        n_blk = 1 if base == fx.Q_PROJ else 2
        for said in STORED:
            cfg = config(**{scope: (said, [base])})
            for stored in STORED:
                h = headers_of(stored, base, n_blk)
                same = h == headers_of(said, base, n_blk)
                if same:
                    fr.write_format_records(cfg, h)
                else:
                    refusal(lambda: fr.write_format_records(cfg, h), base, said)
                if scope == "experts" and said != stored:
                    assert same == ({said, stored} <= ALIKE), f"{said} and {stored}"


def alike_formats():
    """A part of the experts rebuilt as HINT4 v2 beside HINT4XL: only the record of the kept part shows the fault."""
    h = headers(**{b: "hint4v2-g16-m8" for b in BANKS})
    built = {"experts": {"format": "hint4v2-g16-m8", "record": record("hint4v2-g16-m8", "experts", BANKS), "tensors": BANKS[:2]}}
    refusal(lambda: fr.write_format_records(config(experts=("hint4l-g16-m8", BANKS)), h, built), "hint4l-g16-m8", BANKS[2])
    fr.write_format_records(config(experts=("hint4v2-g16-m8", BANKS)), h, built)


def mtp_head():
    pack = {**{b: "hint4v2-g16-m8" for b in BANKS}, fx.SHARED: "hint8"}
    h = headers(**pack, **{MTP_BANK: "hint8", MTP_LINEAR: "hint8"})
    cfg = config(experts=("hint4v2-g16-m8", BANKS), trunk=("hint8", []))
    _, notes = fr.write_format_records(cfg, h)
    assert len(notes) == 1 and "mtp_splice" in notes[0], notes
    cfg["hint4l_quant"]["mtp_splice"] = {"expert_format": "hint8", "linear_format": "hint8"}
    got, notes = fr.write_format_records(cfg, h)
    assert not notes and got["hint4l_quant"]["mtp_splice"] == cfg["hint4l_quant"]["mtp_splice"]
    assert got["hint4l_quant"]["counts"] == {
        "expert_packed": 4, "expert_hint8": 0, "trunk_packed": 0, "trunk_hint8": 1, "skipped": 1}
    refusal(lambda: fr.write_format_records(cfg, headers(**pack, **{MTP_BANK: "hint4l-g16"})), MTP_BANK)


def only_hint4_v2():
    """The published form of 4-bit experts: hint4_v2 without hint_v2, counts under the old names."""
    h = headers(**{b: "hint4v2-g16-m8" for b in BANKS}, **{fx.SHARED: "hint8", MTP_BANK: "hint8"})
    rec = fx.record(4)
    cfg = {"hint4l_quant": {
        "expert_format": "hint4v2-g16-m8", "expert_layout": "L4G16M8-H256-B256F-V2", "trunk_format": "hint8",
        "trunk_layout": "I8-H256-B256F", "emit_as_hint8": False, "mtp_splice": {"expert_format": "hint8", "linear_format": "hint8"},
        "counts": {"expert_hint4l": 4, "trunk_hint8": 2, "trunk_hint4l": 0, "skipped": 823},
    }, "hint4_v2": {"table": rec["table"], "levels": rec["levels"]}}
    got, _ = fr.write_format_records(cfg, h)
    assert fr.record_changes(cfg, got, h) == [] and got["hint4_v2"] == cfg["hint4_v2"] and "hint_v2" not in got
    wrong = copy.deepcopy(cfg)
    wrong["hint4l_quant"]["counts"].update(trunk_hint8=1, trunk_hint4l=1)
    assert fr.record_changes(wrong, fr.write_format_records(wrong, h)[0], h) == [
        "hint4l_quant.counts.trunk_hint8", "hint4l_quant.counts.trunk_hint4l"]
    wrong = {**cfg, "hint4_v2": {**cfg["hint4_v2"], "table": fx.SPEC[5][0]}}
    refusal(lambda: fr.write_format_records(wrong, h), fx.SPEC[5][0])


def record_without_a_mark():
    """A HINT v2 record beside HINT8 weights is an origin only if an old tool marked it as one."""
    h = headers(**{b: "hint8" for b in BANKS})
    rec = record("hint5v2-g16-m8", "experts", BANKS)
    unmarked = {"hint4l_quant": {"expert_format": "hint8"}, "hint_v2": {"experts": rec}}
    refusal(lambda: fr.write_format_records(unmarked, h), "hint8", "hint5v2-g16-m8")
    alone = {"hint4l_quant": {"expert_format": "hint8"}, "hint4_v2": {k: fx.record(4)[k] for k in ("table", "levels")}}
    refusal(lambda: fr.write_format_records(alone, h), "hint8", "hint4v2-g16-m8")
    for marked in (
        {**unmarked, "hint4l_quant": {"expert_format": "hint8", "emit_as_hint8": True}},
        {**unmarked, "hint_v2": {"experts": {**rec, "emit_as_hint8": True}}},
        {**unmarked, "hint_v2": {"experts": {**rec, "expanded_from": "p"}}},
        {**unmarked, "hint_v2": {"experts": rec, "expanded_from": "p", "expanded_scopes": ["experts"]}},
    ):
        got, _ = fr.write_format_records(marked, h)
        origin = got["decoded_from"]["experts"]
        assert "hint_v2" not in got and {k: v for k, v in origin.items() if k != "pack"} == rec
        assert origin.get("pack") == ("p" if "expanded_from" in json.dumps(marked) else None)


def old_hint4l_records():
    """quantize_hint4l.py --emit-as-hint8 kept the HINT4L format beside a flag; expand of HINT4L kept only the pack's name."""
    cfg = {"hint4l_quant": {"expert_format": "hint4l-g16", "expert_layout": "L4G16-H256-B256F", "emit_as_hint8": True}}
    got, _ = fr.write_format_records(cfg, headers(**{b: "hint8" for b in BANKS}))
    assert (got["hint4l_quant"]["expert_format"], got["hint4l_quant"]["expert_layout"]) == ("hint8", "I8-H256-B256F")
    assert got["decoded_from"] == {"experts": {"format": "hint4l-g16", "layout": "L4G16-H256-B256F"}}
    got, _ = fr.write_format_records(cfg, headers(**{b: "hint4l-g16" for b in BANKS}))  # packed again: a stale flag
    assert got["hint4l_quant"]["expert_format"] == "hint4l-g16" and "decoded_from" not in got
    assert got["hint4l_quant"]["emit_as_hint8"] is False
    cfg = {"hint4l_quant": {"expert_format": "hint8"}, "hint_v2": {"expanded_from": "p", "expanded_scopes": ["experts"]}}
    got, _ = fr.write_format_records(cfg, headers(**{b: "hint8" for b in BANKS}))
    assert got["decoded_from"] == {"experts": {"pack": "p"}} and "hint_v2" not in got


def two_widths():
    """gate_up_proj at 3 bits beside down_proj at 5, and every rule of that record."""
    fmt = "hint3+down5v2-g16-m8"
    h = headers(**{b: "hint5v2-g16-m8" if b.endswith("down_proj") else "hint3v2-g16-m8" for b in BANKS})
    down = [b for b in BANKS if b.endswith("down_proj")]
    rec = {**record("hint3v2-g16-m8", "experts", BANKS), "down_proj": record("hint5v2-g16-m8", "experts", down)}
    cfg = {"hint4l_quant": {"expert_format": fmt, "expert_layout": "L3+D5G16M8-H256-B256F-V2"}, "hint_v2": {"experts": rec}}
    got, _ = fr.write_format_records(cfg, h)
    assert got["hint_v2"] == cfg["hint_v2"] and "hint4_v2" not in got
    assert hv2.resolve_pack_specs(cfg, ("experts",))["experts"][0] == 3

    def bad_down(**change):
        return {**cfg, "hint_v2": {"experts": {**rec, "down_proj": {**rec["down_proj"], **change}}}}

    uniform = {"hint4l_quant": {"expert_format": "hint3v2-g16-m8"},
               "hint_v2": {"experts": {**rec, "down_proj": record("hint3v2-g16-m8", "experts", down)}}}
    h3 = headers(**{b: "hint3v2-g16-m8" for b in BANKS})
    for what, bad, files, words in (
        ("a down_proj bank that the record does not list", bad_down(tensors=down[:1]), h, ["down_proj"]),
        ("a gate_up_proj bank in down_proj", bad_down(tensors=BANKS), h, ["down_proj"]),
        ("the same width twice", uniform, h3, ["duplicates"]),
        ("the uniform format's name", {**cfg, "hint4l_quant": {"expert_format": "hint3v2-g16-m8"}}, h, [fmt]),
        ("uniform files", cfg, h3, [down[0]]),
    ):
        refusal(lambda: fr.write_format_records(bad, files), *words)
        if files is h or what == "the same width twice":
            refusal(lambda: hv2.resolve_pack_specs(bad, ("experts",)), *words)

    alone = {"hint4l_quant": {"expert_format": "hint4+down3v2-g16-m8"}, "hint4_v2": {k: fx.record(4)[k] for k in ("table", "levels")}}
    h43 = headers(**{b: "hint3v2-g16-m8" if b.endswith("down_proj") else "hint4v2-g16-m8" for b in BANKS})
    refusal(lambda: fr.write_format_records(alone, h43), "hint4+down3v2-g16-m8", "hint4v2-g16-m8")
    never = {"hint4l_quant": {"expert_format": "hint2+down3v2-g16-m8"}}
    refusal(lambda: fr.write_format_records(never, h), "hint2+down3v2-g16-m8")
    trunk = config(trunk=("hint5v2-g16-m8", [fx.SHARED]))
    trunk["hint_v2"]["trunk"]["down_proj"] = record("hint6v2-g16-m8", "experts", [fx.SHARED])
    refusal(lambda: fr.write_format_records(trunk, headers(**{fx.SHARED: "hint5v2-g16-m8"})), "unexpected down_proj")


def contradictions():
    """Records that disagree with each other, beside files that fit one of them."""
    fmt = "hint5v2-g16-m8"
    h, good = headers(**{b: fmt for b in BANKS}), config(experts=(fmt, BANKS))
    rec = good["hint_v2"]["experts"]
    got, _ = fr.write_format_records({**good, "hint_v2": {"experts": {**rec, "emit_as_hint8": False}}}, h)
    assert "emit_as_hint8" not in got["hint_v2"]["experts"]
    for bad, words in (
        ({"hint4l_quant": {"expert_format": fmt, "expert_layout": "L4G16M8-H256-B256F-V2"}}, ["L4G16M8-H256-B256F-V2"]),
        ({"decoded_from": {"experts": rec}}, ["decoded_from"]),
        ({"hint_v2": {"experts": {**rec, "emit_as_hint8": True}}}, ["emit_as_hint8"]),
        ({"hint_v2": {"experts": {**rec, "k_scale_hex": fx.SPEC[4][6]}}}, ["k_scale_hex"]),
        ({"hint_v2": {"experts": {**rec, "tensors": BANKS[:3]}}}, [BANKS[3]]),
        ({"hint_v2": {}}, ["hint_v2.experts is missing"]),
        ({"hint_v2": {"experts": "x"}}, ["must be an object"]),
        ({"hint_v2": "x"}, ["must be an object"]),
    ):
        refusal(lambda: fr.write_format_records({**good, **bad}, h), *words)


def mixed_layers():
    h =headers(**{b: "hint8" if ".0." in b else "hint4v2-g16-m8" for b in BANKS})
    cfg = config(experts=("hint4v2-g16-m8", BANKS))
    refusal(lambda: fr.write_format_records(cfg, h), BANKS[0])
    refusal(lambda: fr.write_format_records(cfg, h, {"mixed_layers": {1: "hint8"}}), BANKS[0], BANKS[2])
    refusal(lambda: fr.write_format_records(cfg, h, {"mixed_layers": {0: "hint8", 7: "hint8"}}), "[7]")
    refusal(lambda: fr.write_format_records(cfg, h, {"mixed_layers": {0: "hint5v2-g16-m8"}}), BANKS[0])
    got, _ = fr.write_format_records(cfg, h, {"mixed_layers": {0: "hint8"}})
    assert got["hint4l_quant"]["mixed_layers"] == {"hint8": [0]}
    assert got["hint_v2"]["experts"]["tensors"] == BANKS[2:] and "hint4_v2" not in got, "only layer 1 is HINT4 v2"
    # the list is a record too: it is checked, and it goes when the layers are alike again
    assert fr.write_format_records(got, h)[0] == got
    refusal(lambda: fr.write_format_records(got, headers(**{b: "hint4v2-g16-m8" for b in BANKS})), BANKS[0])
    old = {**config(experts=("hint4v2-g16-m8", BANKS)), "hint4_v2": {k: fx.record(4)[k] for k in ("table", "levels")}}
    del old["hint_v2"]
    assert fr.write_format_records(old, h, {"mixed_layers": {0: "hint8"}})[0]["hint_v2"]["experts"]["tensors"] == BANKS[2:]
    # every layer replaced: the pack is in the donor's format now, not a mixed one
    got, _ = fr.write_format_records(cfg, headers(**{b: "hint5v2-g16-m8" for b in BANKS}),
                                     {"mixed_layers": {li: "hint5v2-g16-m8" for li in (0, 1)}})
    assert got["hint4l_quant"]["expert_format"] == "hint5v2-g16-m8" and "mixed_layers" not in got["hint4l_quant"]
    assert got["hint_v2"]["experts"]["bits"] == 5 and "hint4_v2" not in got


def ngram_marker(key):
    if key == "hint4l":
        return {"format": "L4G16-B128F", "row_bytes": 72}
    return {"format": "L4G16M8-B128F-V2", "row_bytes": 76, "lut": fx.SPEC[4][0], "lut_sha256": fx.SPEC[4][10]}


def ngram_rows(row_bytes):
    if row_bytes is None:
        return {NGRAM: {"dtype": "BF16", "shape": [3, 128]}}
    return {NGRAM: {"dtype": "U8", "shape": [3, row_bytes]}}


def ngram_inside():
    good = ngram_marker("hint4v2")
    fr.write_format_records({"ple_ngram_quant": good}, ngram_rows(76))
    fr.write_format_records({}, ngram_rows(None))
    ext = {"dir": "T", "sha256": "0" * 64}
    for cfg, rows, words in (
        ({"ple_ngram_quant": good}, ngram_rows(None), [NGRAM]),
        ({"ple_ngram_quant": good}, ngram_rows(72), [NGRAM, "76"]),
        ({}, ngram_rows(76), [NGRAM, "ple_ngram_quant"]),
        ({"ple_ngram_quant": {**good, "row_bytes": 72}}, ngram_rows(72), ["72"]),
        ({"ple_ngram_quant": {**good, "lut_sha256": "0" * 64}}, ngram_rows(76), ["lut_sha256"]),
        ({"ple_ngram_quant": {k: v for k, v in good.items() if k != "lut_sha256"}}, ngram_rows(76), ["lut_sha256"]),
        ({"ple_ngram_quant": {**good, "lut": fx.SPEC[5][0]}}, ngram_rows(76), [fx.SPEC[5][0]]),
        ({"ple_ngram_quant": {**good, "format": "x"}}, ngram_rows(76), ["'x'"]),
        ({"ple_ngram_quant": good, "ple_ngram_table": ext}, ngram_rows(76), ["ple_ngram_table"]),
        ({"ple_ngram_quant": good}, {}, ["ple_ngram_table"]),
        ({"ple_ngram_table": ext}, {}, ["ple_ngram_quant"]),
    ):
        refusal(lambda: fr.write_format_records(cfg, rows), *words)


def ngram_beside():
    """The table beside the pack: with its files, with only the manifest, and not there."""
    good = ngram_marker("hint4v2")
    with tempfile.TemporaryDirectory() as td:
        table = Path(td) / "T"
        table.mkdir()
        raw = json.dumps({"format": good}).encode()
        cfg = {"ple_ngram_quant": good, "ple_ngram_table": {"dir": "T", "sha256": hashlib.sha256(raw).hexdigest()}}
        for where in (None, table):
            got, notes = fr.write_format_records(cfg, {}, table=where)
            assert got == cfg and len(notes) == 1 and "not checked" in notes[0], notes
        (table / "ple_ngram_table.json").write_bytes(raw)
        assert fr.write_format_records(cfg, {}, table=table) == (cfg, [])
        other = {**cfg, "ple_ngram_table": {"dir": "T", "sha256": "0" * 64}}
        refusal(lambda: fr.write_format_records(other, {}, table=table), "0" * 64)
        xl = {**cfg, "ple_ngram_quant": {"format": "L4G16M8-B128F", "row_bytes": 76}}
        refusal(lambda: fr.write_format_records(xl, {}, table=table), "L4G16M8-B128F")
        (table / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {NGRAM: "t.safetensors"}}))
        for width in (76, 72):
            st.write_shard(table / "t.safetensors", None, [(NGRAM, "U8", [3, width], bytes(3 * width))])
            if width == 76:
                assert fr.write_format_records(cfg, {}, table=table) == (cfg, [])
            else:
                refusal(lambda: fr.write_format_records(cfg, {}, table=table), NGRAM, "76")


def assemble_after_expand():
    """An n-gram table attached to a pack whose rows were expanded to BF16: nothing says expanded any more."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        marker = ngram_marker("hint4v2")
        bf16 = [("model.norm.weight", "BF16", [1], bytes(2)), (NGRAM, "BF16", [3, 128], bytes(768))]
        fx.write_pack(root / "pack", bf16, {"ple_ngram_expanded_from": ngram_marker("hint4l")})
        art = root / "art"
        art.mkdir()
        qn.write_safetensors(art / "n.safetensors", [(NGRAM, "U8", [3, 76], bytes(3 * 76))])
        fsha = {"n.safetensors": qn.sha256_file(art / "n.safetensors")}
        marker = {**marker, "verified": True, "files_sha256": fsha}
        (art / "ple_ngram.index.json").write_text(json.dumps({NGRAM: "n.safetensors"}))
        (art / "ple_ngram_report.json").write_text(json.dumps({"files_sha256": fsha}))
        (art / "ple_ngram_quant.json").write_text(json.dumps(marker))
        assert qn.main(["assemble", "--pack", str(root / "pack"), "--artifact", str(art), "--dst", str(root / "new")]) == 0
        assert fx.config(root / "new") == {"ple_ngram_quant": marker}


def expert_entries(rng, fmt, banks):
    """The stored tensors of expert banks at 2 to 6 bits, or their HINT8 form."""
    out = []
    for b in banks:
        t = fx.random_tensor(rng, fx.BANK, 4 if fmt == "hint8" else int(fmt[4]))
        out += fx.hint8_entries(b, t) if fmt == "hint8" else fx.packed_entries(b, t)
    return out


def donor_splice():
    """splice_trunk.py donor names the layers that it took from a pack in another format."""
    rng = np.random.default_rng(311)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        fx.write_pack(root / "base", expert_entries(rng, "hint4v2-g16-m8", BANKS), config(experts=("hint4v2-g16-m8", BANKS)))
        fx.write_pack(root / "h8", expert_entries(rng, "hint8", BANKS), config(experts=("hint8", BANKS)))
        assert st.main(["donor", "--base", str(root / "base"), "--donor", str(root / "h8"), "--dst", str(root / "new"),
                        "--layers", "0", "--workers", "1"]) == 0
        cfg = fx.config(root / "new")
        assert cfg["hint4l_quant"]["mixed_layers"] == {"hint8": [0]} and cfg["hint_v2"]["experts"]["tensors"] == BANKS[2:]
        assert hv2.main(["restate", "--pack", str(root / "new"), "--check"]) == 0
        # the same pack from before mixed_layers: restate needs the list, and then writes the same records
        cfg["hint4l_quant"].pop("mixed_layers")
        cfg["hint_v2"]["experts"] = record("hint4v2-g16-m8", "experts", BANKS)
        (root / "new" / "config.json").write_text(json.dumps(cfg))
        refusal(lambda: hv2.main(["restate", "--pack", str(root / "new")]), BANKS[0])
        assert hv2.main(["restate", "--pack", str(root / "new"), "--mixed-layers", "hint8=0"]) == 0
        assert fx.config(root / "new")["hint4l_quant"]["mixed_layers"] == {"hint8": [0]}


def old_form(cfg, scopes, expanded_from=None):
    """The records that hint_v2.py wrote for unpacked scopes before decoded_from."""
    cfg = copy.deepcopy(cfg)
    cfg["hint4l_quant"]["emit_as_hint8"] = True
    v2 = cfg.setdefault("hint_v2", {})
    for scope in scopes:
        rec = cfg["decoded_from"].pop(scope)
        pack = rec.pop("pack", None)
        assert pack == expanded_from
        v2[scope] = {**rec, "emit_as_hint8": True, **({"expanded_from": pack} if pack else {})}
        if scope == "experts" and rec["bits"] == 4 and "down_proj" not in rec:
            mirror = {k: rec[k] for k in ("table", "levels", "tool_commit", "rounding", "hessians", "relative_h_error", "kept")}
            cfg["hint4_v2"] = {**mirror, **({"expanded_from": pack} if pack else {"emit_as_hint8": True})}
    if expanded_from:
        v2.update(expanded_from=expanded_from, expanded_scopes=list(scopes))
    if not cfg["decoded_from"]:
        del cfg["decoded_from"]
    return cfg


def commands():
    """build, build --emit-as-hint8 and expand in every order, and restate on what the old commands wrote."""
    rng = np.random.default_rng(301)
    tensors = {(b, bits): fx.random_tensor(rng, b, bits) for b in fx.SHAPES for bits in (4, 6)}

    def round_tensor(b, _h, form):
        codes, sel, scales, q = tensors[(b, int(form.lut.shape[1]).bit_length() - 1)]
        return codes, sel if form.stacked else np.ascontiguousarray(sel.T), scales, q

    with tempfile.TemporaryDirectory() as td, mock.patch.multiple(
        hv2, bank_input=lambda _s, _h, b: (b, None, None), trunk_input=lambda _s, _h, b: (b, None, None),
        h_error=lambda *_: 0.5, round_tensor=round_tensor,
    ), mock.patch.object(hv2.qh, "hessian_source", lambda *_: {}), mock.patch.object(hv2.qh, "_tool_commit", lambda: "t"):
        root = Path(td)
        fx.base_pack(root / "base", rng)
        shapes = {b: [2, 4, 512] if b == fx.BANK else list(s) for b, s in fx.SHAPES.items()}
        fx.write_pack(root / "src", [(f"{b}.weight", "BF16", s, bytes(2 * int(np.prod(s)))) for b, s in shapes.items()], {})

        def run(cmd, dst, *extra, base="base"):
            where = ["--pack", str(root / base)] if cmd == "expand" else [
                "--src", str(root / "src"), "--hessians", td, "--base", str(root / base)]
            assert hv2.main([cmd, *where, "--dst", str(root / dst), *extra]) == 0
            assert hv2.main(["restate", "--pack", str(root / dst), "--check"]) == 0, f"{dst}: a fresh pack is not true"
            return fx.config(root / dst)

        packed = run("build", "packed", "--bits", "4", "--trunk-bits", "6", "--scope", "all")
        assert set(packed["hint_v2"]) == {"experts", "trunk"} and "hint4_v2" in packed and "decoded_from" not in packed

        emitted = run("build", "emitted", "--bits", "4", "--trunk-bits", "6", "--scope", "all", "--emit-as-hint8")
        expanded = run("expand", "expanded", base="packed")
        for what, cfg in (("emitted", emitted), ("expanded", expanded)):
            assert "hint4_v2" not in cfg and "hint_v2" not in cfg, f"{what}: a record of packed weights beside HINT8 ones"
            assert cfg["hint4l_quant"]["emit_as_hint8"] is False and cfg["hint4l_quant"]["expert_format"] == "hint8"
            assert cfg["decoded_from"]["experts"]["levels"] == fx.record(4)["levels"], what
        assert expanded["decoded_from"]["trunk"]["pack"] == "packed"

        half = run("expand", "half", "--scope", "experts", base="packed")
        assert set(half["hint_v2"]) == {"trunk"} and set(half["decoded_from"]) == {"experts"}
        assert half["hint4l_quant"]["trunk_format"] == "hint6v2-g16-m8" and "hint4_v2" not in half

        again = run("build", "again", "--bits", "4", "--trunk-bits", "6", "--scope", "all", base="emitted")
        assert again == packed, "a packed build on an unpacked base is not the packed build"

        # restate gives an old config the records of a clean build, and check refuses the old one
        for name, clean, old in (
            ("emitted", emitted, old_form(emitted, ("experts", "trunk"))),
            ("expanded", expanded, old_form(expanded, ("experts", "trunk"), "packed")),
            ("half", half, old_form(half, ("experts",), "packed")),
            ("again", packed, {**packed, "hint4l_quant": {**packed["hint4l_quant"], "emit_as_hint8": True},
                               "hint_v2": {**packed["hint_v2"], "expanded_from": "x", "expanded_scopes": ["experts"]}}),
        ):
            path = root / name / "config.json"
            path.write_text(json.dumps(old))
            assert hv2.main(["restate", "--pack", str(root / name), "--check"]) == 1, f"{name}: the old records passed"
            assert json.loads(path.read_text()) == old, "--check wrote"
            if name != "half":
                assert hv2.main(["check", "--base", str(root / "base"), "--pack", str(root / name)]) == 1, name
            assert hv2.main(["restate", "--pack", str(root / name)]) == 0
            assert json.loads(path.read_text()) == clean, f"{name}: restate is not the clean build"
            if name != "half":
                assert hv2.main(["check", "--base", str(root / "base"), "--pack", str(root / name)]) == 0, name

        # counts of a base: restate names them, check only notes them, because no loader reads them
        stale = copy.deepcopy(packed)
        stale["hint4l_quant"]["counts"] = {"expert_hint4l": 1, "trunk_hint8": 2, "trunk_hint4l": 0, "skipped": 0}
        (root / "packed" / "config.json").write_text(json.dumps(stale))
        assert hv2.main(["restate", "--pack", str(root / "packed"), "--check"]) == 1
        assert hv2.main(["check", "--base", str(root / "base"), "--pack", str(root / "packed")]) == 0

        # a base with a false record stops a build before it rounds or writes anything
        bad = copy.deepcopy(packed)
        bad["hint4l_quant"]["expert_format"] = "hint8"
        del bad["hint_v2"]["experts"], bad["hint4_v2"]
        (root / "packed" / "config.json").write_text(json.dumps(bad))
        refusal(lambda: run("build", "never", "--bits", "6", "--scope", "trunk", base="packed"), fx.BANK, "hint8")
        assert not list(root.glob("never*"))


if __name__ == "__main__":
    stored_shapes()
    alike_formats()
    mtp_head()
    only_hint4_v2()
    record_without_a_mark()
    old_hint4l_records()
    two_widths()
    contradictions()
    mixed_layers()
    ngram_inside()
    ngram_beside()
    assemble_after_expand()
    donor_splice()
    commands()
    print("ok")
