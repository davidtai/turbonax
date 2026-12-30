"""The records in config.json that say how a pack's weights are stored: one owner, `write_format_records`.

Every tool that writes a pack calls it last, with the headers of the finished files. A record names a format if and only
if the weights are stored in it (docs/formats/hint-v2.md, "Pack metadata"); where unpacked weights came from is in
`decoded_from`, which no engine reads.

The function is told each format, by the tool or by the record that is there, and checks it against names, dtypes and
shapes. It never works a format out from them: HINT4 v2 and HINT4XL are stored alike, for the weights and for the n-gram
rows, and every code is valid in both tables. A swap of these two cannot be found in the files.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

from formats.block_lut import b256_plane_block_bytes
from formats.formula_lut import HINT_V2_CONSTANTS_HEX, HINT_V2_TABLES, HalfBitsShiftLut, parse
from formats.job_memory import read_safetensors_header

VALID_BITS = (2, 3, 4, 5, 6)
Headers = Dict[str, Dict[str, Any]]


# ---------------------------------------------------------------------------------------------------------------
# Format and layout names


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


class Stored(NamedTuple):
    """How a format stores 256 weights of one row, beside their one F32 in `scales`."""

    layout: Optional[str]  # None: a format without a standard name
    weight: str
    width: int  # elements of `weight`
    selector: Optional[str] = None
    selectors: int = 0  # elements of `mscales`
    biases: bool = False  # one U32 in `mbiases`


FORMATS: Dict[str, Stored] = {
    "hint8": Stored("I8-H256-B256F", "I8", 256),
    "hint4l-g16": Stored("L4G16-H256-B256F", "U8", 128, "U64", 1),
    "hint4l-g32": Stored("L4G32-H256-B256F", "U8", 128, "U32", 1),
    "hint4l-g8": Stored("L4G8-H256-B256F", "U8", 128, "U64", 2),
    "hint4l-g16-m8": Stored("L4G16M8-H256-B256F", "U8", 128, "U8", 16),
    "hint4l-g16-m6": Stored(None, "U8", 128, "U8", 16),
    "hint4l-g16b": Stored(None, "U8", 128, "U64", 1, biases=True),
    **{format_id(b): Stored(layout_id(b), "U8", b256_plane_block_bytes(b), "U8", 20 if b == 2 else 16) for b in VALID_BITS},
}

_V2_RE = re.compile(r"^hint([2-6])(?:\+down([2-6]))?v2-")


def v2_bits(fmt: Optional[str]) -> Optional[Tuple[int, Optional[int]]]:
    """(bits, bits of down_proj or None) of a HINT v2 format name; None for any other format."""
    m = _V2_RE.match(fmt or "")
    if not m:
        return None
    bits, down = int(m.group(1)), int(m.group(2)) if m.group(2) else None
    if down is not None and (bits == 2) != (down == 2):
        return None
    return (bits, down) if fmt == expert_format_id(bits, down) else None


def format_layout(fmt: str, scope: str) -> Optional[str]:
    v2 = v2_bits(fmt)
    if v2 is None:
        return FORMATS[fmt].layout if fmt in FORMATS else None
    return trunk_layout_id(v2[0]) if scope == "trunk" else expert_layout_id(*v2)


def layer_index(name: str) -> Optional[int]:
    m = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def is_mtp_tensor(name: str) -> bool:
    """True for a tensor of the MTP head, whose layers.N are not the trunk's."""
    return "mtp." in name


# ---------------------------------------------------------------------------------------------------------------
# HINT v2 records


def table_record_validate(
    rec: Dict[str, Any],
    expect_bits: Optional[int] = None,
    strict_v2: bool = False,
    scope: str = "experts",
) -> Tuple[int, HalfBitsShiftLut, Any]:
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
    for key, hex_ in zip(("k_scale_hex", "k_shift_hex"), HINT_V2_CONSTANTS_HEX[f.bits]):
        if rec.get(key, hex_) != hex_:
            raise SystemExit(f"config.json: {key} is {rec[key]!r}, want {hex_!r} for table {name!r}")
    t = f.table()
    if "levels" not in rec or t.tolist() != rec["levels"]:
        raise SystemExit(f"config.json: recorded levels do not match canonical table {name!r}")
    return f.bits, f, t


def v2_record_bits(
    rec: Any, scope: str, expect_bits: Optional[int] = None, expect_down_bits: Optional[int] = None,
) -> Tuple[int, Optional[int]]:
    """(bits, bits of down_proj or None) of a `hint_v2` record or the origin of an unpacked scope, or a refusal."""
    if not isinstance(rec, dict):
        raise SystemExit(f"config.json: hint_v2.{scope} must be an object")
    bits, _, _ = table_record_validate(rec, expect_bits=expect_bits, strict_v2=True, scope=scope)
    if "down_proj" not in rec:
        if expect_down_bits is not None and expect_down_bits != bits:
            raise SystemExit(f"config.json: hint_v2.{scope} is uniform {bits}-bit, requested --down-bits {expect_down_bits}")
        return bits, None
    down = rec["down_proj"]
    if scope != "experts":
        raise SystemExit(f"config.json: unexpected down_proj record in hint_v2.{scope}")
    if not isinstance(down, dict):
        raise SystemExit("config.json: hint_v2.experts.down_proj must be an object")
    down_bits, _, _ = table_record_validate(down, expect_bits=expect_down_bits, strict_v2=True)
    if down_bits == bits:
        raise SystemExit(f"config.json: hint_v2.experts.down_proj bits={down_bits} duplicates experts bits={bits}")
    if (bits == 2) != (down_bits == 2):
        raise SystemExit("config.json: hint_v2.experts cannot mix 2-bit (G8M5) with 3..6-bit (G16M8) in down_proj")
    tensors = set(rec["tensors"])
    if set(down["tensors"]) != {b for b in tensors if is_down_expert_bank(b)} or tensors == set(down["tensors"]):
        raise SystemExit("config.json: hint_v2.experts.down_proj tensors must match all and only *.down_proj expert banks")
    return bits, down_bits


SCOPE_KEYS = {"experts": ("expert_format", "expert_layout"), "trunk": ("trunk_format", "trunk_layout")}


def name_problem(q: Dict[str, Any], scope: str, fmt: str) -> Optional[str]:
    """What is wrong with the names in `hint4l_quant` for a scope whose record says fmt, or None."""
    fk, lk = SCOPE_KEYS[scope]
    for key, want in ((fk, fmt), (lk, format_layout(fmt, scope))):
        if q.get(key) != want and (key == fk or q.get(key) is not None):
            return f"hint4l_quant.{key} is {q.get(key)!r}, want {want!r} for {scope}"
    return None


def table_record(bits: int, scope: str, tensors: Sequence[str]) -> Dict[str, Any]:
    """The part of a `hint_v2` record that the width decides."""
    ks_hex, kd_hex = HINT_V2_CONSTANTS_HEX[bits]
    return {
        "bits": bits,
        "format": format_id(bits),
        "layout": trunk_layout_id(bits) if scope == "trunk" else layout_id(bits),
        "packing": "b256-plane",
        "table": HINT_V2_TABLES[bits].name,
        "k_scale_hex": ks_hex,
        "k_shift_hex": kd_hex,
        "levels": HINT_V2_TABLES[bits].table().tolist(),
        "tensors": sorted(tensors),
    }


_MIRRORED = ("table", "levels", "tool_commit", "rounding", "hessians", "relative_h_error", "kept")


def stored_record(cfg: Dict[str, Any], scope: str, tensors: Sequence[str]) -> Dict[str, Any]:
    """The record of a scope as it is stored in cfg, in the form that `decoded_from` keeps when the scope is unpacked."""
    rec = (cfg.get("hint_v2") or {}).get(scope)
    if rec is None and scope == "experts" and "hint4_v2" in cfg:
        rec = {**cfg["hint4_v2"], **table_record(4, scope, tensors)}
        table_record_validate(cfg["hint4_v2"], expect_bits=4)
    if rec is None:
        fmt = cfg["hint4l_quant"][SCOPE_KEYS[scope][0]]
        rec = {"format": fmt, "layout": format_layout(fmt, scope)}
    return {k: copy.deepcopy(v) for k, v in rec.items() if k != "emit_as_hint8"}


# ---------------------------------------------------------------------------------------------------------------
# Headers


NGRAM_SHARD_MARK = ".ple.ple_embedding.ngram_embedding.shard_"
_SUFFIXES = ("weight", "mscales", "mbiases", "scales")


def pack_headers(root: Path, weight_map: Dict[str, str]) -> Headers:
    out: Headers = {}
    for shard in sorted(set(weight_map.values())):
        hdr, _ = read_safetensors_header(root / shard)
        out.update({k: v for k, v in hdr.items() if k != "__metadata__"})
    missing = sorted(set(weight_map) - set(out))
    if missing:
        raise SystemExit(f"{root}: the index names tensors that no shard has: {missing[:5]}")
    return out


def _is_expert(name: str) -> bool:
    return ".experts." in name or ".switch_mlp." in name


def quantized_banks(headers: Headers) -> Dict[str, List[str]]:
    """The quantized tensors by scope, by base name: `experts`, `trunk` and `mtp` (everything of the MTP head)."""
    out: Dict[str, set] = {"experts": set(), "trunk": set(), "mtp": set()}
    for k, meta in headers.items():
        base, _, suffix = k.rpartition(".")
        if NGRAM_SHARD_MARK in k or suffix not in _SUFFIXES or (suffix == "weight" and meta["dtype"] not in ("I8", "U8")):
            continue
        rank3 = len(headers.get(f"{base}.weight", meta)["shape"]) == 3
        out["mtp" if is_mtp_tensor(k) else "experts" if _is_expert(k) or rank3 else "trunk"].add(base)
    return {scope: sorted(v) for scope, v in out.items()}


def _bank_problem(headers: Headers, base: str, fmt: str) -> Optional[str]:
    """What is wrong with bank `base` as a tensor of format `fmt`, or None."""
    v2 = v2_bits(fmt)
    if v2 is not None:
        fmt = format_id(v2[1] if v2[1] is not None and is_down_expert_bank(base) else v2[0])
    if fmt not in FORMATS:
        return f"{base} is quantized, the record says {fmt!r}"
    st = FORMATS[fmt]
    got = {s: (headers[f"{base}.{s}"]["dtype"], list(headers[f"{base}.{s}"]["shape"])) for s in _SUFFIXES if f"{base}.{s}" in headers}
    if "weight" not in got:
        return f"{base}.weight is missing"
    dtype, shape = got["weight"]
    n_blk, rest = divmod(shape[-1], st.width)
    if dtype != st.weight or len(shape) not in (2, 3) or rest or n_blk == 0:
        return f"{base}.weight is {dtype} {shape}, {fmt} stores {st.weight} with {st.width} for 256 weights"
    lead = shape[:-1]

    def per_block(count: int, row_major: bool) -> List[int]:
        return lead + [n_blk * count] if row_major or len(shape) == 3 else [n_blk * count] + lead

    want = {"weight": (dtype, shape), "scales": ("F32", per_block(1, False))}
    if fmt == "hint8" and len(shape) == 2 and n_blk == 1:
        want["scales"] = ("F32", lead)
    if st.selector:
        want["mscales"] = (st.selector, per_block(st.selectors, v2 is not None))
    if st.biases:
        want["mbiases"] = ("U32", per_block(1, False))
    for s in _SUFFIXES:
        if got.get(s) != want.get(s):
            have, need = (" ".join(map(str, x[s])) if s in x else "no such tensor" for x in (got, want))
            return f"{base}.{s}: the file has {have}, {fmt} stores {need}"
    return None


# ---------------------------------------------------------------------------------------------------------------
# The records


def _move_old_records(cfg: Dict[str, Any], headers: Headers, banks: Dict[str, List[str]]) -> None:
    """Records of tools before `decoded_from`: a mark (emit_as_hint8 or expanded_from) beside the record that an unpacked
    scope came from. A record beside HINT8 weights without a mark says nothing about their origin, and is refused."""
    q, v2 = cfg["hint4l_quant"], cfg.get("hint_v2") or {}
    flagged = bool(q.get("emit_as_hint8"))
    q["emit_as_hint8"] = False
    source, sources = v2.pop("expanded_from", None), v2.pop("expanded_scopes", [])
    for scope, (fk, lk) in SCOPE_KEYS.items():
        fmt = q.get(fk)
        recs = [r for r in (v2.get(scope), cfg.get("hint4_v2") if scope == "experts" else None) if isinstance(r, dict)]
        marked = flagged or scope in sources or any(r.get("emit_as_hint8") or r.get("expanded_from") for r in recs)
        unpacked = banks[scope] and all(headers[f"{b}.weight"]["dtype"] == "I8" for b in banks[scope] if f"{b}.weight" in headers)
        if flagged and unpacked and str(fmt).startswith("hint4l"):
            origin = stored_record(cfg, scope, banks[scope])
            q[fk], q[lk] = "hint8", format_layout("hint8", scope)
        elif fmt == "hint8" and recs and marked:
            origin = stored_record(cfg, scope, banks[scope])
        elif fmt == "hint8" and scope in sources:
            origin = {}
        else:
            continue
        pack = origin.pop("expanded_from", None) or (source if scope in sources else None)
        if pack:
            origin["pack"] = pack
        v2.pop(scope, None)
        if scope == "experts":
            cfg.pop("hint4_v2", None)
        cfg.setdefault("decoded_from", {})[scope] = origin


def _only(rec: Dict[str, Any], tensors: Sequence[str]) -> Dict[str, Any]:
    """A `hint_v2` record cut down to some of its tensors."""
    keep = set(tensors)
    out = {**rec, "tensors": [b for b in rec["tensors"] if b in keep]}
    if "relative_h_error" in rec:
        out["relative_h_error"] = {b: e for b, e in rec["relative_h_error"].items() if b in keep}
    if "down_proj" in rec:
        out["down_proj"] = _only(rec["down_proj"], tensors)
    return out


def _write_mixed(cfg: Dict[str, Any], headers: Headers, new: Dict[int, str], bad: List[str]) -> Dict[int, str]:
    """Settle the expert layers in another format than `expert_format`. Returns layer -> format."""
    q = cfg["hint4l_quant"]
    mixed = {int(li): f for f, layers in (q.pop("mixed_layers", None) or {}).items() for li in layers}
    mixed.update(new)
    present = {layer_index(k) for k in headers if _is_expert(k) and not is_mtp_tensor(k)}
    absent = sorted(set(mixed) - present)
    if absent:
        bad.append(f"mixed_layers names layers without experts: {absent}")
    old = q.get("expert_format")
    if present and present <= set(mixed) and old not in mixed.values():  # no layer is left in the old format
        fmt = Counter(mixed.values()).most_common(1)[0][0]
        banks = quantized_banks(headers)["experts"]
        bits, rec = v2_bits(fmt), None
        if bits is not None:  # the donor's name of the format says its table; its Hessians and errors stay with the donor
            mine = [b for b in banks if mixed[layer_index(b)] == fmt]
            rec = table_record(bits[0], "experts", mine)
            if bits[1] is not None:
                rec["down_proj"] = table_record(bits[1], "experts", [b for b in mine if is_down_expert_bank(b)])
        _take_built(cfg, banks, "experts", {"format": fmt, "record": rec}, bad)
    mixed = {li: f for li, f in mixed.items() if f != q.get("expert_format")}
    if mixed:
        q["mixed_layers"] = {f: sorted(li for li, g in mixed.items() if g == f) for f in sorted(set(mixed.values()))}
    return mixed


def _take_built(cfg: Dict[str, Any], banks: List[str], scope: str, new: Dict[str, Any], bad: List[str]) -> None:
    """Replace the records of a scope that was rewritten."""
    fk, lk = SCOPE_KEYS[scope]
    q = cfg["hint4l_quant"]
    kept = sorted(set(banks) - set(new.get("tensors", banks)))
    if kept and q.get(fk) != new["format"]:
        bad.append(f"{kept[0]} was not rewritten and is {q.get(fk)!r} by its record, the build says {new['format']!r}")
    q[fk], q[lk] = new["format"], format_layout(new["format"], scope)
    for old in (cfg["hint_v2"], cfg["decoded_from"]):
        old.pop(scope, None)
    if scope == "experts":
        cfg.pop("hint4_v2", None)
        q.pop("mixed_layers", None)
    if new.get("record"):
        cfg["decoded_from" if new["format"] == "hint8" else "hint_v2"][scope] = new["record"]


def _write_scope(cfg: Dict[str, Any], headers: Headers, banks: List[str], scope: str, mixed: Dict[int, str],
                 bad: List[str]) -> None:
    fk, lk = SCOPE_KEYS[scope]
    q, v2, decoded = cfg["hint4l_quant"], cfg["hint_v2"], cfg["decoded_from"]
    fmt = q.get(fk)
    if fmt is None:
        if banks:
            bad.append(f"{banks[0]} is quantized and hint4l_quant has no {fk}")
        return
    rec, said = v2.get(scope), fmt
    alone = rec is None and scope == "experts" and "hint4_v2" in cfg
    if rec is not None:
        said = expert_format_id(*v2_record_bits(rec, scope))
    elif alone:
        table_record_validate(cfg["hint4_v2"], expect_bits=4)
        said = format_id(4)
    problem = name_problem(q, scope, said)
    bad += [p for p in (problem, *(_bank_problem(headers, b, mixed.get(layer_index(b), fmt)) for b in banks)) if p]
    if fmt != "hint8" and scope in decoded:
        bad.append(f"decoded_from has {scope}, which are stored as {fmt}")
    q[lk] = format_layout(fmt, scope)
    if problem or v2_bits(fmt) is None or (alone and not mixed):
        return  # packs from before `hint_v2` have `hint4_v2` only, and it is enough
    mine = [b for b in banks if layer_index(b) not in mixed]
    if alone:
        rec = stored_record(cfg, scope, banks)
    if rec is None:
        bad.append(f"{scope} are {fmt} and hint_v2.{scope} is missing")
        return
    if rec.get("emit_as_hint8"):
        bad.append(f"hint_v2.{scope}.emit_as_hint8 is true and the weights are {fmt}")
    if mixed:
        rec = _only(rec, mine)
    if set(rec["tensors"]) != set(mine):
        bad.append(f"hint_v2.{scope}.tensors is not the list of {fmt} tensors: {sorted(set(rec['tensors']) ^ set(mine))[:5]}")
    v2[scope] = {k: v for k, v in rec.items() if k != "emit_as_hint8"}
    if scope == "experts":
        if fmt != format_id(4) or mixed:
            cfg.pop("hint4_v2", None)
        elif "hint4_v2" in cfg:
            table_record_validate(cfg["hint4_v2"], expect_bits=4)
        else:
            cfg["hint4_v2"] = {k: copy.deepcopy(rec[k]) for k in _MIRRORED if k in rec}


def _counts(headers: Headers, banks: Dict[str, List[str]]) -> Dict[str, int]:
    out = {}
    for scope, name in (("experts", "expert"), ("trunk", "trunk")):
        dtypes = [headers[f"{b}.weight"]["dtype"] for b in banks[scope] if f"{b}.weight" in headers]
        out[f"{name}_packed"], out[f"{name}_hint8"] = dtypes.count("U8"), dtypes.count("I8")
    parts = {f"{b}.{s}" for v in banks.values() for b in v for s in _SUFFIXES}
    out["skipped"] = sum(1 for k in headers if k not in parts and NGRAM_SHARD_MARK not in k)
    return out


# ---------------------------------------------------------------------------------------------------------------
# The n-gram table


NGRAM_TABLE_MANIFEST = "ple_ngram_table.json"


def _ngram_marker(fmt: Any) -> Optional[Dict[str, Any]]:
    """What the owner of the n-gram row formats says about fmt, or None if it does not know it."""
    import quantize_ple_ngram as qn  # it imports this module

    return next((f.marker() for f in map(qn.fmt_of, qn.FORMAT_KEYS) if f.name == fmt), None)


def _ngram_rows_problem(headers: Headers, row_bytes: Optional[int]) -> Optional[str]:
    """The n-gram rows are U8 rows of row_bytes; with None they are the 16-bit rows of the checkpoint."""
    for k, m in headers.items():
        if NGRAM_SHARD_MARK not in k:
            continue
        ok = m["dtype"] == "U8" and m["shape"][-1] == row_bytes if row_bytes else m["dtype"] != "U8"
        if not ok:
            return f"{k} is {m['dtype']} {m['shape']}, " + (f"want U8 rows of {row_bytes} bytes" if row_bytes else "and ple_ngram_quant is missing")
    return None


def _ngram_table_problem(table: Path, ext: Dict[str, Any], quant: Dict[str, Any]) -> Optional[str]:
    raw = (table / NGRAM_TABLE_MANIFEST).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != ext.get("sha256"):
        return f"{table / NGRAM_TABLE_MANIFEST} has sha256 {sha}, ple_ngram_table names {ext.get('sha256')}"
    told = json.loads(raw)["format"]
    for k in ("format", "row_bytes", "lut", "lut_sha256"):
        if told.get(k) != quant.get(k):
            return f"ple_ngram_quant.{k} is {quant.get(k)!r}, the table's manifest says {told.get(k)!r}"
    index = table / "model.safetensors.index.json"
    if index.exists():
        return _ngram_rows_problem(pack_headers(table, json.loads(index.read_text())["weight_map"]), quant["row_bytes"])
    return None


def _write_ngram(cfg: Dict[str, Any], headers: Headers, new: Dict[str, Any], table: Optional[Path], bad: List[str]) -> List[str]:
    """`new`: {"record": the row format, or None for 16-bit rows, "table": ple_ngram_table, "origin": the old row format}"""
    decoded = cfg["decoded_from"]
    origin = cfg.pop("ple_ngram_expanded_from", None)  # the record of tools before `decoded_from`
    if origin is not None and "ple_ngram_quant" not in cfg:
        decoded["ple_ngram"] = origin
    if new:
        decoded.pop("ple_ngram", None)
        for key, value in (("ple_ngram_quant", new.get("record")), ("ple_ngram_table", new.get("table"))):
            cfg.pop(key, None)
            if value is not None:
                cfg[key] = value
        if new.get("origin"):
            decoded["ple_ngram"] = new["origin"]
    quant, ext = cfg.get("ple_ngram_quant"), cfg.get("ple_ngram_table")
    inside = any(NGRAM_SHARD_MARK in k for k in headers)
    if quant is not None:
        known = _ngram_marker(quant.get("format"))
        if known is None:
            bad.append(f"ple_ngram_quant.format {quant.get('format')!r} is not a known row format")
        for k in ("row_bytes", "lut", "lut_sha256"):
            if known is not None and quant.get(k) != known[k]:
                bad.append(f"ple_ngram_quant.{k} is {quant.get(k)!r}, want {known[k]!r} for {quant['format']}")
        if "ple_ngram" in decoded:
            bad.append("decoded_from has ple_ngram beside ple_ngram_quant")
    if inside:
        if ext is not None:
            bad.append("ple_ngram_table names a table beside the pack, and the pack holds the n-gram rows itself")
        problem = _ngram_rows_problem(headers, quant.get("row_bytes") if quant else None)
    elif (quant is None) != (ext is None):
        problem = "ple_ngram_quant and ple_ngram_table belong together when the pack holds no n-gram rows"
    elif ext is None:
        problem = None
    elif table is None or not (table / NGRAM_TABLE_MANIFEST).exists():
        return ["the n-gram table beside the pack was not found: its record is kept and was not checked"]
    else:
        problem = _ngram_table_problem(table, ext, quant)
    if problem:
        bad.append(problem)
    return []


# ---------------------------------------------------------------------------------------------------------------
# The owner


def write_format_records(config: Dict[str, Any], headers: Headers, built: Optional[Dict[str, Any]] = None,
                         table: Optional[Path] = None) -> Tuple[Dict[str, Any], List[str]]:
    """config with true format records for a pack with these headers, and notes on what could not be checked.

    `built` says what the tool wrote; a scope that is not in it keeps its record, which is checked:
      experts, trunk: {"format": as stored, "record": its `hint_v2` record, or for hint8 where it came from (None: made
                       as HINT8), "tensors": the rewritten ones (all by default)}
      mixed_layers:   {layer: format} of expert layers that now differ from `expert_format`
      ple_ngram:      see `_write_ngram`
    `table` is the folder of an n-gram table beside the pack. A contradiction raises SystemExit with every one found."""
    cfg, built = copy.deepcopy(config), built or {}
    banks = quantized_banks(headers)
    bad: List[str] = []
    notes: List[str] = []
    for key in ("hint4l_quant", "hint_v2", "hint4_v2", "decoded_from", "ple_ngram_quant", "ple_ngram_table"):
        if not isinstance(cfg.get(key, {}), dict):
            raise SystemExit(f"config.json: {key} must be an object")
    q = cfg.get("hint4l_quant")
    if q is None and any(banks.values()):
        raise SystemExit("config.json: missing 'hint4l_quant' metadata object")
    if q is not None:
        _move_old_records(cfg, headers, banks)
    for key in ("hint_v2", "decoded_from"):
        cfg[key] = cfg.get(key) or {}
    if q is not None:
        for scope in SCOPE_KEYS:
            if scope in built:
                _take_built(cfg, banks[scope], scope, built[scope], bad)
        mixed = _write_mixed(cfg, headers, built.get("mixed_layers") or {}, bad)
        _write_scope(cfg, headers, banks["experts"], "experts", mixed, bad)
        _write_scope(cfg, headers, banks["trunk"], "trunk", {}, bad)
        mtp = q.get("mtp_splice")
        if mtp:
            bad += [p for b in banks["mtp"]
                    if (p := _bank_problem(headers, b, mtp["expert_format" if _is_expert(b) else "linear_format"]))]
        elif banks["mtp"]:
            notes.append("the MTP head has no record of its own (hint4l_quant.mtp_splice): not checked")
        q["counts"] = _counts(headers, banks)
    notes += _write_ngram(cfg, headers, built.get("ple_ngram") or {}, table, bad)
    for key in ("hint_v2", "decoded_from"):
        if not cfg[key]:
            del cfg[key]
    if bad:
        raise SystemExit("config.json does not say how the weights are stored:\n  " + "\n  ".join(bad))
    return cfg, notes


def _old_counts(headers: Headers, banks: Dict[str, List[str]]) -> Dict[str, int]:
    """`counts` under the names of tools before this file: the MTP head counts too, and HINT8 experts as trunk."""
    out = {"expert_hint4l": 0, "trunk_hint8": 0, "trunk_hint4l": 0}
    for b in (b for v in banks.values() for b in v):
        i8 = headers[f"{b}.weight"]["dtype"] == "I8"
        out["trunk_hint8" if i8 else "expert_hint4l" if _is_expert(b) else "trunk_hint4l"] += 1
    return out


def _said(cfg: Dict[str, Any]) -> Dict[str, Any]:
    q = cfg.get("hint4l_quant") or {}
    out = {f"hint4l_quant.{k}": q.get(k) for k in ("expert_format", "trunk_format", "mixed_layers")}
    out["hint4l_quant.emit_as_hint8"] = q.get("emit_as_hint8") or None
    for key in ("hint_v2", "decoded_from"):
        for name, rec in (cfg.get(key) or {}).items():
            flagged = isinstance(rec, dict) and rec.get("emit_as_hint8") is False
            out[f"{key}.{name}"] = {k: v for k, v in rec.items() if k != "emit_as_hint8"} if flagged else rec
    for key in ("hint4_v2", "ple_ngram_quant", "ple_ngram_table", "ple_ngram_expanded_from"):
        out[key] = cfg.get(key)
    return out


def record_changes(config: Dict[str, Any], true: Dict[str, Any], headers: Headers) -> List[str]:
    """The records of config that say something else than those of `true`. A layout or counts that are missing, and
    counts under their old names with the right numbers, say nothing false."""
    old, new = _said(config), _said(true)
    out = [k for k in sorted(set(old) | set(new)) if old.get(k) != new.get(k)]
    counts = (config.get("hint4l_quant") or {}).get("counts")
    if counts is not None:
        want = _old_counts(headers, quantized_banks(headers)) if "expert_hint4l" in counts else true["hint4l_quant"]["counts"]
        out += [f"hint4l_quant.counts.{k}" for k, v in want.items() if counts.get(k) != v]
    return out


def read_records(pack: Path, table: Optional[Path] = None, built: Optional[Dict[str, Any]] = None,
                 ) -> Tuple[Dict[str, Any], List[str], List[str]]:
    """(true config, the records of the pack that are false, notes) of a pack on disk. An n-gram table is looked for in
    the folder next to the pack that `ple_ngram_table.dir` names, unless `table` gives it."""
    config = json.loads((pack / "config.json").read_text())
    headers = pack_headers(pack, json.loads((pack / "model.safetensors.index.json").read_text())["weight_map"])
    name = (config.get("ple_ngram_table") or {}).get("dir")
    if table is None and name:
        table = pack.resolve().parent / name
    true, notes = write_format_records(config, headers, built, table)
    return true, record_changes(config, true, headers), notes
