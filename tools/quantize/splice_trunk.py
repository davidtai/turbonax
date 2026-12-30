#!/usr/bin/env python3
"""A pack's HINT8 trunk re-rounded by GPTQ, every other tensor kept byte for byte (no second pack on disk).

    splice_trunk.py build --base <pack> --src <16-bit source> --hessians <dir> --dst <new pack>
    splice_trunk.py check --base <pack> --dst <new pack>

build: for each shard of the base pack, every HINT8 linear (an I8 `<x>.weight` with `<x>.scales` and no `.mscales`)
is re-derived from the 16-bit source on the GPU (formats/gpu_lut.round_tensor, the shards in turn in one process): the
RTN codes and scales must equal the base pack's bytes (else it stops), then the tensor takes GPTQ (the H from
--hessians through tensor_hessian) or, with no Hessian, keeps the base's RTN bytes with a logged line. Every other
tensor (the expert banks, norms, embeddings, ...) is the base shard's bytes. The index is the base's; config.json is the
base's with `hint4l_quant.hint8_rounding` (the GPTQ record) added; hint4l_report.json is the base's with the trunk
entries updated and a `splice` record. Shards with no HINT8 linear are hard links to the base's files.

check: every tensor of the new pack is the base's (name, dtype, shape, bytes) except the HINT8 linears the record says
took GPTQ, whose scales must be the base's and whose codes differ.

    splice_trunk.py donor --base <pack> --donor <pack> --dst <new pack> --layers 0-9,20 [--workers 4]
    splice_trunk.py donor-check --base <pack> --donor <pack> --dst <new pack>
    splice_trunk.py layers --base <pack> --plan <plan.json> --pack M=<dir> --pack XL=<dir> --pack H8=<dir> --dst <new pack>
    splice_trunk.py layers-check --base <pack> --dst <new pack>

donor (mixed-precision and attribution packs): the routed expert banks of --layers are the donor pack's tensors byte for
byte (a HINT8, HINT4L/XL/M or BF16 pack of the same model; a bare BF16 name is stored as `.weight`), the base's tensors
of those banks dropped; every other tensor is the base's bytes and shards without such a bank are hard links. The
plugin picks each layer's expert decoder from its tensors' dtypes. config.json names the layers and their format in
`hint4l_quant.mixed_layers` (format_records.py). donor-check re-reads the new pack against both.

layers (per-layer allocation): every trunk layer's routed expert banks (gate_up and down together) in the format a plan
JSON names ({"layers": {"<layer>": "M" | "L" | "XL" | "H8"}}), byte for byte from that format's pack
(HINT4M, HINT4L, HINT4XL, HINT8, all GPTQ from the same Hessians); a layer in the base's own format keeps the base's
bytes. The donor splice's shard writer and check, with one donor per bank. config.json names the layers in another
format than `expert_format` in `hint4l_quant.mixed_layers`, and the plan in hint_layer_splice. layers-check re-reads the
new pack against the base and each donor.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import numpy as np
except ModuleNotFoundError as exc:
    raise SystemExit(
        f"Missing required dependency ({exc}). Install requirements first:\n"
        f"  pip install -r {Path(__file__).resolve().parent / 'requirements.txt'}"
    ) from None

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import hint_spec  # noqa: E402
import quantize_hint4l as qh  # noqa: E402
from format_records import is_mtp_tensor, pack_headers, read_records, write_format_records  # noqa: E402
from formats.gpu_lut import RoundForm, round_tensor  # noqa: E402
from formats.job_memory import admit, read_range, tensor_bill  # noqa: E402
from formats.job_memory import sha256_file as sha256_nocache  # noqa: E402

_DEFAULT_ROUND_TENSOR = round_tensor
PACK_FILES = ("config.json", "model.safetensors.index.json", "hint4l_report.json")


def sha256_file(p: Path) -> str:
    return sha256_nocache(p)


def hint8_linears(hdr: Dict[str, Any]) -> List[str]:
    """The HINT8 linears of one shard header: bases with an I8 `.weight`, a `.scales` and no `.mscales`."""
    return sorted(k[: -len(".weight")] for k, m in hdr.items()
                  if k.endswith(".weight") and m["dtype"] == "I8" and k[: -len(".weight")] + ".scales" in hdr
                  and k[: -len(".weight")] + ".mscales" not in hdr)


class Source:
    def __init__(self, root: Path):
        self.root = root
        idx_path = root / "model.safetensors.index.json"
        if not idx_path.is_file():
            raise SystemExit(
                f"{root}: missing model.safetensors.index.json (expected a sharded safetensors checkpoint/pack directory)"
            )
        self.wm = json.loads(idx_path.read_text())["weight_map"]
        self.hdrs: Dict[str, Tuple[Dict[str, Any], int]] = {}

    def read(self, name: str) -> Tuple[str, List[int], bytes]:
        f = self.root / self.wm[name]
        if f.name not in self.hdrs:
            self.hdrs[f.name] = qh.read_safetensors_header(f)
        hdr, base = self.hdrs[f.name]
        m = hdr[name]
        o0, o1 = m["data_offsets"]
        return m["dtype"], m["shape"], bytes(read_range(f, base + o0, o1 - o0))


def write_shard(path: Path, meta: Optional[Dict[str, str]], entries: List[Tuple[str, str, List[int], Any]]) -> None:
    """quantize_hint4l.write_safetensors's layout, with the base shard's __metadata__ (if any) carried first."""
    hdr: Dict[str, Any] = {"__metadata__": meta} if meta is not None else {}
    o = 0
    for name, dtype, shape, buf in entries:
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [o, o + len(buf)]}
        o += len(buf)
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for _, _, _, buf in entries:
            f.write(buf)


def splice_shard(base_file: Path, dst_file: Path, src_root: Path, hessians: Path, damp: float):
    hdr, off = qh.read_safetensors_header(base_file)
    meta = hdr.pop("__metadata__", None)
    lin = hint8_linears(hdr)
    if not lin:
        os.link(base_file, dst_file)
        return base_file.name, [], f"{base_file.name}: no HINT8 linear, hard link"
    src = Source(src_root)
    repl: Dict[str, bytes] = {}
    rep: List[Dict[str, Any]] = []
    # the base pack's bytes read with no page cache (formats/job_memory.read_range)

    def raw(k: str) -> memoryview:
        o0, o1 = hdr[k]["data_offsets"]
        return read_range(base_file, off + o0, o1 - o0)

    for b in lin:
        name = f"{b}.weight"
        t0 = time.time()
        dt, sh, sraw = src.read(name)
        kind = qh.classify_tensor(name, sh)
        if kind != "trunk_2d":
            raise SystemExit(f"{name}: classified {kind}, not a trunk linear")
        rot = qh.rotated_f32(sraw, dt, sh)
        q_r, s_r = round_tensor(rot, None, RoundForm("hint8", damp=damp))
        if bytes(raw(name)) != q_r.tobytes() or bytes(raw(f"{b}.scales")) != s_r.tobytes():
            raise SystemExit(f"{name}: the base pack's HINT8 bytes are not the RTN of the source (refused: the splice "
                             "re-rounds an RTN trunk only)")
        # a missing H is refused, except the MTP head's (the collector's forward has none): RTN, recorded
        h, h_rec = qh.tensor_hessian(hessians, None, name, kind, sh, shared_bank_hessian=False,
                                     min_expert_tokens=None, expert_h_shrink=False, rtn_without_hessian="mtp")
        if h is None:
            q, s, rounding = q_r, s_r, "rtn"
        else:
            q, s = round_tensor(rot, h, RoundForm("hint8", damp=damp))
            if s.tobytes() != s_r.tobytes():
                raise SystemExit(f"{name}: GPTQ changed the scales")
            repl[name] = q.tobytes()
            rounding = "gptq"
        sqnr, rel_l2, worst = qh._eval_hint8_chunked(rot, q, s, 4096)
        rep.append({"name": name, "kind": kind, "format": "hint8", "shape": sh, "rounding": rounding,
                    "gptq": rounding == "gptq", "hessian": h_rec, "sqnr_db": round(sqnr, 3), "rel_l2": round(rel_l2, 6),
                    "worst_row_rel_l2": round(worst, 6), "codes_changed": float(np.mean(q != q_r)),
                    "seconds": round(time.time() - t0, 1)})
    order = sorted((k for k in hdr), key=lambda k: hdr[k]["data_offsets"][0])
    entries = [(k, hdr[k]["dtype"], hdr[k]["shape"], repl.get(k, raw(k))) for k in order]
    write_shard(dst_file, meta, entries)
    return base_file.name, rep, f"{base_file.name}: {len(repl)} of {len(lin)} HINT8 linears GPTQ"


def build(a: argparse.Namespace) -> int:
    t0 = time.time()
    if a.dst.exists():
        raise SystemExit(f"{a.dst} exists: never overwritten")
    for f in PACK_FILES:
        if not (a.base / f).exists():
            raise SystemExit(f"{a.base}: no {f}")
    cfg, _changes, _notes = read_records(a.base)
    if "hint4l_quant" not in cfg:
        raise SystemExit(f"{a.base}: no hint4l_quant marker")
    idx = json.loads((a.base / "model.safetensors.index.json").read_text())
    shards = sorted(set(idx["weight_map"].values()))
    peak = 0
    for sname in shards:
        hdr_s, _ = qh.read_safetensors_header(a.base / sname)
        for b in hint8_linears(hdr_s):
            peak = max(peak, tensor_bill(hdr_s[f"{b}.weight"]["shape"], hdr_s[f"{b}.weight"]["shape"][-1]))
    if round_tensor is _DEFAULT_ROUND_TENSOR and not qh.is_gpu_available():
        raise SystemExit(
            "splice_trunk.py build requires an Apple Silicon Metal GPU with MLX installed "
            "(pip install -r tools/quantize/requirements.txt). "
            "Subcommands `check`, `donor`, `donor-check`, `layers`, and `layers-check` run on CPU."
        )
    admit(peak + max(os.path.getsize(a.base / sname) for sname in shards), f"splice_trunk build {a.dst}")
    part = a.dst.with_name(a.dst.name + ".partial")
    if part.exists():
        raise SystemExit(f"{part} exists: remove or rename the leftover .partial directory first")
    part.mkdir(parents=True)
    rep: List[Dict[str, Any]] = []
    for s in shards:
        _name, r, msg = splice_shard(a.base / s, part / s, a.src, a.hessians, a.gptq_damp)
        rep += r
        print(msg, flush=True)
    summary = qh.hint8_rounding_summary(rep, a.hessians, "gptq")
    meta_p = a.hessians.parent / "meta.json" if a.hessians.name == "h1" else a.hessians / "meta.json"
    summary.update({
        "trunk_only": True,
        "hessian_form": "full K x K (collect_h1.py)",
        "hessians_meta_sha256": sha256_file(meta_p) if meta_p.exists() else None,
        "damp": a.gptq_damp, "actorder": True,
        "splice": {"tool": "splice_trunk.py", "tool_commit": qh._tool_commit(), "base": str(a.base),
                   "base_config_sha256": sha256_file(a.base / "config.json"),
                   "kept": "every tensor but the GPTQ HINT8 linears is the base pack's bytes"},
    })
    cfg["hint4l_quant"]["hint8_rounding"] = summary
    cfg, _notes = write_format_records(cfg, pack_headers(part, idx["weight_map"]), {"trunk": {"format": "hint8"}})
    (part / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    shutil.copy2(a.base / "model.safetensors.index.json", part / "model.safetensors.index.json")
    report = json.loads((a.base / "hint4l_report.json").read_text())
    by_name = {r["name"]: r for r in rep}
    for t in report.get("tensors", []):
        if t["name"] in by_name:
            r = by_name[t["name"]]
            t.update({k: r[k] for k in ("rounding", "gptq", "hessian", "sqnr_db", "rel_l2", "worst_row_rel_l2", "codes_changed")})
    report["hint8_rounding"] = summary
    (part / "hint4l_report.json").write_text(json.dumps(report, indent=2) + "\n")
    for p in sorted(a.base.iterdir()):
        if p.name in PACK_FILES or p.name in shards or p.name.endswith(".safetensors"):
            continue
        d = part / p.name
        if p.is_dir():
            shutil.copytree(p, d, symlinks=True)
        else:
            shutil.copy2(p, d, follow_symlinks=False)
    part.rename(a.dst)
    print(f"wrote {a.dst}: {summary['gptq']} HINT8 linears GPTQ, {summary['rtn']} RTN {summary['rtn_tensors']} "
          f"({time.time() - t0:.0f} s)", flush=True)
    return 0


def check(a: argparse.Namespace) -> int:
    cfg = json.loads((a.dst / "config.json").read_text())
    hr = cfg["hint4l_quant"].get("hint8_rounding") or {}
    rtn = {hint_spec.stored_weight_key(n) for n in hr.get("rtn_tensors", [])}  # the record names source tensors
    wb = json.loads((a.base / "model.safetensors.index.json").read_text())["weight_map"]
    wd = json.loads((a.dst / "model.safetensors.index.json").read_text())["weight_map"]
    fails: List[str] = []
    if wb != wd:
        fails.append("the weight maps differ")
    hb, hd = {}, {}
    same = gptq = 0
    expert_same = 0
    for s in sorted(set(wb.values())):
        hb[s], hd[s] = qh.read_safetensors_header(a.base / s), qh.read_safetensors_header(a.dst / s)
        if hb[s][0].get("__metadata__") != hd[s][0].get("__metadata__"):
            fails.append(f"{s}: __metadata__ differs from the base's")
    lin = set()
    for s in hb:
        lin |= {f"{b}.weight" for b in hint8_linears(hb[s][0])}
    for k, s in sorted(wb.items()):
        (h1, o1), (h2, o2) = hb[s], hd[s]
        m1, m2 = h1[k], h2[k]
        if m1["dtype"] != m2["dtype"] or m1["shape"] != m2["shape"]:
            fails.append(f"{k}: dtype/shape differ")
            continue
        p1, p2 = o1 + m1["data_offsets"][0], o2 + m2["data_offsets"][0]
        n = m1["data_offsets"][1] - m1["data_offsets"][0]
        eq, done = True, 0
        while done < n and eq:  # both packs read with no page cache (formats/job_memory)
            c = min(n - done, 1 << 26)
            eq = read_range(a.base / s, p1 + done, c) == read_range(a.dst / s, p2 + done, c)
            done += c
        if k in lin and k not in rtn:
            if eq:
                fails.append(f"{k}: GPTQ per the record, but its codes are the base's")
            gptq += 1
        else:
            if not eq:
                fails.append(f"{k}: differs from the base pack")
            same += 1
            if ".mlp.experts." in k:
                expert_same += 1
    print(f"check: {same} tensors byte-identical to the base (expert-bank tensors among them: {expert_same}), "
          f"{gptq} GPTQ HINT8 linears differ from the base, {len(rtn)} RTN by the record")
    for f in fails:
        print(f"FAIL {f}")
    print("PASS" if not fails else f"{len(fails)} failures")
    return 0 if not fails else 1


def hint4l_group_of(ms_dtype: str) -> int:
    """The group size of a HINT4L bank by its selector dtype (U64: G16, U32: G32, U8: G16-M8)."""
    g = {"U64": 16, "U32": 32, "U8": 16}.get(ms_dtype)
    if g is None:
        raise SystemExit(f"a HINT4L .mscales of dtype {ms_dtype} is not G16, G32 or M8")
    return g


def decode_hint4l_bank(codes: np.ndarray, ms: np.ndarray, sc: np.ndarray, ms_dtype: str,
                       m8_lut: Optional[np.ndarray]) -> np.ndarray:
    """A stacked HINT4L bank decoded bit-exactly to its rotated weights, float64 [E, N, K]: G16/G32 through
    block_lut.unpack_lut_moe; M8 (U8 selectors [E, N, K/16], one per 16 values, into the 256-row table) through
    unpack_lut_to_int8 with the selectors handed over as [K/16, E*N]."""
    from formats.block_lut import unpack_lut_moe, unpack_lut_to_int8
    if ms_dtype != "U8":
        return unpack_lut_moe(codes, ms, sc, group_size=hint4l_group_of(ms_dtype))[1]
    if m8_lut is None:
        raise SystemExit("an M8 bank (U8 selectors) needs --lut-npy (the g16-m8-v1 table)")
    e, n, half = codes.shape
    k = half * 2
    if ms.shape != (e, n, k // 16) or sc.shape != (e, n, k // 256):
        raise SystemExit(f"M8 bank shapes {codes.shape} {ms.shape} {sc.shape} do not match [E, N, K/16] / [E, N, K/256]")
    _q, deq = unpack_lut_to_int8(codes.reshape(e * n, half), np.ascontiguousarray(ms.reshape(e * n, k // 16).T),
                                 np.ascontiguousarray(sc.reshape(e * n, k // 256).T), group_size=16, lut=m8_lut)
    return deq.reshape(e, n, k)


EXPERT_BANKS = ("mlp.experts.gate_up_proj", "mlp.experts.down_proj")


def donor_bases(wm: Dict[str, str], layers: set) -> List[str]:
    """The routed expert banks (not the MTP head's) of the named trunk layers, by base name."""
    out = set()
    for k in wm:
        if is_mtp_tensor(k):
            continue
        for bank in EXPERT_BANKS:
            i = k.find(bank)
            if i < 0:
                continue
            b = k[: i + len(bank)]
            li = qh._layer_idx_of(b)
            if li is not None and li in layers:
                out.add(b)
    return sorted(out)


def bank_names(wm: Dict[str, str], b: str) -> List[str]:
    """Every stored tensor of bank b: the unsuffixed BF16 tensor, or .weight with its .scales and .mscales."""
    return [k for k in (b, f"{b}.weight", f"{b}.scales", f"{b}.mscales") if k in wm]


def donor_shard(base_file: Path, dst_file: Path, donors: Dict[str, Path]):
    """One shard of a donor splice: each bank named in donors (bank -> donor pack) takes that donor's tensors."""
    hdr, off = qh.read_safetensors_header(base_file)
    meta = hdr.pop("__metadata__", None)
    mine = [b for b in donors if f"{b}.weight" in hdr or b in hdr]
    if not mine:
        os.link(base_file, dst_file)
        return base_file.name, [], [], [], f"{base_file.name}: no named bank, hard link"
    srcs = {r: Source(r) for r in {donors[b] for b in mine}}
    drop = {k for b in mine for k in bank_names(hdr, b)}
    new: List[Tuple[str, str, List[int], bytes]] = []
    rep: List[Dict[str, Any]] = []
    for b in mine:
        dsrc = srcs[donors[b]]
        names = bank_names(dsrc.wm, b)
        if not names:
            raise SystemExit(f"{b}: the donor has no such bank")
        for dk in names:
            dt, sh, raw_ = dsrc.read(dk)
            # A BF16 donor bank is stored unsuffixed in the release; the plugin reads `.weight` or the bare name.
            sk = f"{b}.weight" if dk == b else dk
            new.append((sk, dt, list(sh), raw_))
        rep.append({"bank": b, "donor": str(donors[b]), "donor_tensors": names,
                    "donor_dtype": dsrc.read(f"{b}.weight" if f"{b}.weight" in dsrc.wm else b)[0]})
    # the base pack's bytes read with no page cache (formats/job_memory.read_range)

    def raw(k: str) -> memoryview:
        o0, o1 = hdr[k]["data_offsets"]
        return read_range(base_file, off + o0, o1 - o0)

    order = sorted((k for k in hdr if k not in drop), key=lambda k: hdr[k]["data_offsets"][0])
    entries = [(k, hdr[k]["dtype"], hdr[k]["shape"], raw(k)) for k in order] + new
    write_shard(dst_file, meta, entries)
    return base_file.name, rep, sorted(drop), [e[0] for e in new], f"{base_file.name}: {len(mine)} banks from the donor"


def expert_formats(pack: Path, layers: set) -> Dict[int, str]:
    """The stored format of each layer's routed expert banks in a pack; "raw" in a 16-bit checkpoint."""
    q = read_records(pack)[0].get("hint4l_quant") or {"expert_format": "raw"}
    mixed = {li: f for f, of in (q.get("mixed_layers") or {}).items() for li in of}
    return {li: mixed.get(li, q["expert_format"]) for li in layers}


def donor(a: argparse.Namespace) -> int:
    """The routed expert banks of --layers taken byte for byte from --donor (another pack of the same model, or the
    BF16 release); every other tensor is the base's bytes; shards without such a bank are hard links."""
    t0 = time.time()
    if a.dst.exists():
        raise SystemExit(f"{a.dst} exists: never overwritten")
    part = a.dst.with_name(a.dst.name + ".partial")
    if part.exists():
        raise SystemExit(f"{part} exists: remove or rename the leftover .partial directory first")
    layers = qh._parse_layer_set(a.layers)
    if not layers:
        raise SystemExit("--layers names no layer")
    idx = json.loads((a.base / "model.safetensors.index.json").read_text())
    bases = donor_bases(idx["weight_map"], layers)
    missing = sorted(li for li in layers if not any(qh._layer_idx_of(b) == li for b in bases))
    if missing:
        raise SystemExit(f"--layers {a.layers}: no routed expert bank in the base for layers {missing}")
    shards = sorted(set(idx["weight_map"].values()))
    cfg, _changes, _notes = read_records(a.base)
    donor_formats = expert_formats(a.donor, layers)
    part.mkdir(parents=True)
    rep: List[Dict[str, Any]] = []
    dropped: List[str] = []
    added: Dict[str, str] = {}
    with ProcessPoolExecutor(max_workers=max(1, a.workers)) as ex:
        futs = {s: ex.submit(donor_shard, a.base / s, part / s, {b: a.donor for b in bases}) for s in shards}
        for s, f in futs.items():
            _n, r, d, new_names, msg = f.result()
            rep += r
            dropped += d
            for k in new_names:
                added[k] = s
            print(msg, flush=True)
    if len(rep) != len(bases):
        raise SystemExit(f"spliced {len(rep)} banks, want {len(bases)}")
    wm = {k: v for k, v in idx["weight_map"].items() if k not in set(dropped)}
    wm.update(added)
    idx["weight_map"] = dict(sorted(wm.items()))
    (part / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2) + "\n")
    cfg["hint_donor_splice"] = {
        "layers": sorted(layers), "banks": [r["bank"] for r in rep], "donor_dtypes": sorted({r["donor_dtype"] for r in rep}),
        "base": str(a.base), "base_config_sha256": sha256_file(a.base / "config.json"), "donor": str(a.donor),
        "donor_config_sha256": sha256_file(a.donor / "config.json"),
        "tool": "splice_trunk.py donor", "tool_commit": qh._tool_commit(),
        "kept": "every other tensor is the base's bytes; the MTP head's tensors are kept",
    }
    cfg, _notes = write_format_records(cfg, pack_headers(part, wm), {"mixed_layers": {li: donor_formats[li] for li in layers}})
    (part / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    for p in sorted(a.base.iterdir()):
        if p.name in ("config.json", "model.safetensors.index.json") or p.name in shards or p.name.endswith(".safetensors"):
            continue
        d = part / p.name
        if p.is_dir():
            shutil.copytree(p, d, symlinks=True)
        else:
            shutil.copy2(p, d, follow_symlinks=False)
    part.rename(a.dst)
    print(f"wrote {a.dst}: {len(rep)} expert banks of layers {a.layers} from {a.donor} ({time.time() - t0:.0f} s)", flush=True)
    return 0


def donor_check(a: argparse.Namespace) -> int:
    """The new pack against the base and the donor: each named bank's tensors are the donor's bytes (a bare BF16 name
    stored as `.weight`) and none of the base's tensors of that bank remain; every other tensor is the base's bytes."""
    rec = json.loads((a.dst / "config.json").read_text())["hint_donor_splice"]
    return check_donors(a.base, a.dst, {b: a.donor for b in rec["banks"]}, f"layers {rec['layers']} from the donor")


def check_donors(base: Path, dst: Path, donors: Dict[str, Path], what: str) -> int:
    """donor_check's rule for a bank -> donor map (one owner for donor and layers splices)."""
    banks = set(donors)
    wb = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    wd = json.loads((dst / "model.safetensors.index.json").read_text())["weight_map"]
    srcs = {r: Source(r) for r in set(donors.values())}
    bsrc, nsrc = Source(base), Source(dst)
    fails: List[str] = []
    n_same = n_donor = 0
    for b in sorted(banks):
        dsrc = srcs[donors[b]]
        want = {f"{b}.weight" if k == b else k for k in bank_names(dsrc.wm, b)}
        have = set(bank_names(wd, b))
        if want != have:
            fails.append(f"{b}: tensors {sorted(have)}, want the donor's {sorted(want)}")
    linked = {s for s in set(wd.values()) if s in set(wb.values()) and os.path.samefile(base / s, dst / s)}
    for k in sorted(wd):
        bk = next((b for b in banks if k in (b, f"{b}.weight", f"{b}.scales", f"{b}.mscales")), None)
        if bk is None and wd[k] in linked and wb.get(k) == wd[k]:
            n_same += 1  # a hard link to the base's shard: the same bytes by construction
            continue
        got = nsrc.read(k)
        if bk is not None:
            dsrc = srcs[donors[bk]]
            dk = k if k in dsrc.wm else bk
            if got != dsrc.read(dk):
                fails.append(f"{k}: not the donor's {dk}")
            else:
                n_donor += 1
        elif k not in wb or got != bsrc.read(k):
            fails.append(f"{k}: differs from the base")
        else:
            n_same += 1
    for k in wb:
        bk = next((b for b in banks if k in (b, f"{b}.weight", f"{b}.scales", f"{b}.mscales")), None)
        if bk is None and k not in wd:
            fails.append(f"{k}: the base's tensor is missing")
    print(f"donor-check: {len(banks)} banks of {what} ({n_donor} tensors the donor's bytes); "
          f"{n_same} tensors byte-identical to the base")
    for f in fails[:20]:
        print(f"FAIL {f}")
    print("PASS" if not fails else f"{len(fails)} failures")
    return 0 if not fails else 1


LAYER_FORMATS = {"M": "hint4l-g32", "L": "hint4l-g16", "XL": "hint4l-g16-m8", "H8": "hint8"}


def layer_donors(plan: Dict[str, str], packs: Dict[str, Path], base: Path, bases: List[str]) -> Dict[str, Path]:
    """bank -> donor pack for a per-layer plan (layer -> M | L | XL | H8): every routed expert bank of a layer takes
    the pack of the layer's format; a layer in the base's own format keeps the base's bytes (no donor)."""
    base_fmt = json.loads((base / "config.json").read_text())["hint4l_quant"]["expert_format"]
    fmt_of = {}
    for name, root in packs.items():
        got = json.loads((root / "config.json").read_text())["hint4l_quant"]["expert_format"]
        if got != LAYER_FORMATS[name]:
            raise SystemExit(f"--pack {name}={root}: expert_format {got!r}, want {LAYER_FORMATS[name]!r}")
        fmt_of[name] = root
    layers = {qh._layer_idx_of(b) for b in bases}
    if {int(k) for k in plan} != layers:
        raise SystemExit(f"the plan names layers {sorted(int(k) for k in plan)}, the base has {sorted(layers)}")
    out: Dict[str, Path] = {}
    for b in bases:
        f = plan[str(qh._layer_idx_of(b))]
        if f not in LAYER_FORMATS:
            raise SystemExit(f"layer {qh._layer_idx_of(b)}: format {f!r} is not one of {sorted(LAYER_FORMATS)}")
        if LAYER_FORMATS[f] == base_fmt:
            continue
        if f not in fmt_of:
            raise SystemExit(f"layer {qh._layer_idx_of(b)} takes {f}: no --pack {f}=<dir>")
        out[b] = fmt_of[f]
    return out


def hessian_source_sha(pack: Path) -> Optional[str]:
    """The meta.json sha256 of the Hessians a pack was rounded from (its marker's hint8_rounding.hessian_source), or
    None for a pack rounded without Hessians."""
    q = json.loads((pack / "config.json").read_text()).get("hint4l_quant", {})
    return ((q.get("hint8_rounding") or {}).get("hessian_source") or {}).get("meta_sha256")


def layers_splice(a: argparse.Namespace) -> int:
    """A served per-layer pack: every trunk layer's routed expert banks (gate_up and down together) in the format the
    plan names, byte for byte from that format's pack (all of them GPTQ from the same Hessians); every other tensor, the
    MTP head's included, the base's bytes. The plugin decodes each layer's banks by their own dtypes."""
    t0 = time.time()
    if a.dst.exists():
        raise SystemExit(f"{a.dst} exists: never overwritten")
    part = a.dst.with_name(a.dst.name + ".partial")
    if part.exists():
        raise SystemExit(f"{part} exists: remove or rename the leftover .partial directory first")
    plan = json.loads(a.plan.read_text())["layers"]
    packs = {k: Path(v) for k, v in (x.split("=", 1) for x in a.pack)}
    if not getattr(a, "pack_name", None):
        raise SystemExit("--pack-name is required: the spliced pack's marker names it (the base's name would be stale)")
    src_of = {"base": hessian_source_sha(a.base), **{k: hessian_source_sha(v) for k, v in packs.items()}}
    if len(set(src_of.values())) != 1:
        raise SystemExit(f"the base and the donors were rounded from different Hessians: {src_of} (refused: a per-layer "
                         "pack takes every layer from the same Hessians)")
    idx = json.loads((a.base / "model.safetensors.index.json").read_text())
    layers = {qh._layer_idx_of(k) for k in idx["weight_map"] if ".mlp.experts." in k and not is_mtp_tensor(k)}
    bases = donor_bases(idx["weight_map"], layers)
    donors = layer_donors(plan, packs, a.base, bases)
    cfg, _changes, _notes = read_records(a.base)
    shards = sorted(set(idx["weight_map"].values()))
    part.mkdir(parents=True)
    rep: List[Dict[str, Any]] = []
    dropped: List[str] = []
    added: Dict[str, str] = {}
    with ProcessPoolExecutor(max_workers=max(1, a.workers)) as ex:
        futs = {s: ex.submit(donor_shard, a.base / s, part / s, donors) for s in shards}
        for s, f in futs.items():
            _n, r, d, new_names, msg = f.result()
            rep += r
            dropped += d
            for k in new_names:
                added[k] = s
            print(msg, flush=True)
    if len(rep) != len(donors):
        raise SystemExit(f"spliced {len(rep)} banks, want {len(donors)}")
    wm = {k: v for k, v in idx["weight_map"].items() if k not in set(dropped)}
    wm.update(added)
    idx["weight_map"] = dict(sorted(wm.items()))
    (part / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2) + "\n")
    bpw = float(np.mean([FMT_BPW[LAYER_FORMATS[plan[str(li)]]] for li in sorted(layers)]))
    base_name = cfg.get("hint4l_quant", {}).get("pack_name")
    cfg.setdefault("hint4l_quant", {})["pack_name"] = a.pack_name
    cfg["hint_layer_splice"] = {
        "pack_name": a.pack_name, "base_pack_name": base_name, "hessian_source_meta_sha256": src_of["base"],
        "layers": {str(li): plan[str(li)] for li in sorted(layers)}, "formats": LAYER_FORMATS, "expert_bpw": bpw,
        "plan": str(a.plan), "plan_sha256": sha256_file(a.plan),
        "donors": {b: str(r) for b, r in sorted(donors.items())},
        "packs": {k: {"dir": str(v), "config_sha256": sha256_file(v / "config.json")} for k, v in sorted(packs.items())},
        "base": str(a.base), "base_config_sha256": sha256_file(a.base / "config.json"),
        "tool": "splice_trunk.py layers", "tool_commit": qh._tool_commit(),
        "kept": "every other tensor is the base's bytes (the plugin decodes each layer's banks by their dtypes); the MTP "
                "head's tensors are kept",
    }
    spliced = {li: LAYER_FORMATS[plan[str(li)]] for li in {qh._layer_idx_of(b) for b in donors}}
    cfg, _notes = write_format_records(cfg, pack_headers(part, wm), {"mixed_layers": spliced})
    (part / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    for p in sorted(a.base.iterdir()):
        if p.name in ("config.json", "model.safetensors.index.json") or p.name in shards or p.name.endswith(".safetensors"):
            continue
        d = part / p.name
        if p.is_dir():
            shutil.copytree(p, d, symlinks=True)
        else:
            shutil.copy2(p, d, follow_symlinks=False)
    part.rename(a.dst)
    print(f"wrote {a.dst}: {len(rep)} expert banks from {len(set(donors.values()))} donor packs, expert bpw {bpw:.4f} "
          f"({time.time() - t0:.0f} s)", flush=True)
    return 0


def layers_check(a: argparse.Namespace) -> int:
    """A layers splice against its sources: each layer's banks are its format's pack's bytes, the rest the base's."""
    rec = json.loads((a.dst / "config.json").read_text())["hint_layer_splice"]
    idx = json.loads((a.base / "model.safetensors.index.json").read_text())
    layers = {qh._layer_idx_of(k) for k in idx["weight_map"] if ".mlp.experts." in k and not is_mtp_tensor(k)}
    donors = layer_donors(rec["layers"], {k: Path(v["dir"]) for k, v in rec["packs"].items()}, a.base,
                          donor_bases(idx["weight_map"], layers))
    if {b: str(r) for b, r in donors.items()} != rec["donors"]:
        print("FAIL the recorded donors are not the plan's")
        return 1
    return check_donors(a.base, a.dst, donors, f"{len(rec['layers'])} layers by plan {rec['plan']}")


FMT_BPW = {"hint8": 8.125, "hint4l-g16": 4.375, "hint4l-g32": 4.25, "hint4l-g16-m8": 4.625}


def decode_bank(src: "Source", b: str, m8_lut: Optional[np.ndarray]) -> Tuple[np.ndarray, str]:
    """Bank b of a pack decoded to its weights in the rotated basis (bit-exact), float64 [E, N, K], and its format name."""
    wk = f"{b}.weight"
    dt, sh, raw_ = src.read(wk)
    _sdt, ssh, sraw = src.read(f"{b}.scales")
    sc = np.frombuffer(sraw, dtype=np.float32).reshape(ssh)
    if f"{b}.mscales" in src.wm:
        mdt, msh, mraw = src.read(f"{b}.mscales")
        npdt = {"U64": np.uint64, "U32": np.uint32, "U8": np.uint8}[mdt]
        deq = decode_hint4l_bank(np.frombuffer(raw_, dtype=np.uint8).reshape(sh), np.frombuffer(mraw, dtype=npdt).reshape(msh),
                                 sc, mdt, m8_lut)
        return deq, {"U64": "hint4l-g16", "U32": "hint4l-g32", "U8": "hint4l-g16-m8"}[mdt]
    if dt != "I8":
        raise SystemExit(f"{b}: {dt} is neither HINT8 nor HINT4L")
    return qh.dequantize_hint8(np.frombuffer(raw_, dtype=np.int8).reshape(sh), sc), "hint8"


def build_parser() -> argparse.ArgumentParser:
    """The command line (tests/round_tensor_test.py parses through it). build has no --workers and no device switch:
    it rounds on the GPU, the shards in turn."""
    ap = argparse.ArgumentParser(
        description=(
            "Splice GPTQ-rounded HINT8 trunks or donor/per-layer routed expert banks into existing packs.\n\n"
            "Examples:\n"
            "  # Re-round an RTN HINT8 trunk with GPTQ (GPU/MLX)\n"
            "  python3 tools/quantize/splice_trunk.py build --base ./base --src ./bf16 --hessians ./h1 --dst ./pack-gptq-trunk\n\n"
            "  # Splice selected layers' routed experts from a donor pack (CPU)\n"
            "  python3 tools/quantize/splice_trunk.py donor --base ./base --donor ./hint8-pack --dst ./mixed --layers 0-3,38-39"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="Re-round a base pack's RTN HINT8 trunk linears with GPTQ (GPU/MLX)")
    b.add_argument("--base", type=Path, required=True, help="Base pack directory with an RTN HINT8 trunk")
    b.add_argument("--src", type=Path, required=True, help="16-bit source safetensors checkpoint directory")
    b.add_argument("--hessians", type=Path, required=True, help="Collected H1 Hessian directory (e.g. <h1-out>/h1)")
    b.add_argument("--dst", type=Path, required=True, help="Destination pack directory (must not exist)")
    b.add_argument("--gptq-damp", type=float, default=0.01, help="Diagonal damping fraction for GPTQ (default: 0.01)")

    c = sub.add_parser("check", help="Verify a `splice_trunk.py build` pack against its base (CPU)")
    c.add_argument("--base", type=Path, required=True, help="Base pack directory")
    c.add_argument("--dst", type=Path, required=True, help="Spliced pack directory to verify")

    dn = sub.add_parser("donor", help="Replace selected layers' routed expert banks byte-for-byte from a donor pack (CPU)")
    dn.add_argument("--base", type=Path, required=True, help="Base pack directory")
    dn.add_argument("--donor", type=Path, required=True, help="Donor pack (or 16-bit source) supplying replacement expert banks")
    dn.add_argument("--dst", type=Path, required=True, help="Destination pack directory (must not exist)")
    dn.add_argument("--layers", required=True, help="Trunk layer indices/ranges whose routed expert banks come from --donor, e.g. 0-9,20")
    dn.add_argument("--workers", type=int, default=4, help="Parallel shard worker processes (default: 4)")

    dk = sub.add_parser("donor-check", help="Verify a `donor` splice against its base and donor packs (CPU)")
    dk.add_argument("--base", type=Path, required=True, help="Base pack directory")
    dk.add_argument("--donor", type=Path, required=True, help="Donor pack directory")
    dk.add_argument("--dst", type=Path, required=True, help="Spliced pack directory to verify")

    ls_ = sub.add_parser("layers", help="Assemble a mixed per-layer expert pack from a JSON layer allocation plan (CPU)")
    ls_.add_argument("--base", type=Path, required=True, help="Base pack directory")
    ls_.add_argument("--plan", type=Path, required=True, help="JSON plan mapping layers to formats: {\"layers\": {\"<layer>\": \"M\"|\"L\"|\"XL\"|\"H8\"}}")
    ls_.add_argument("--pack", action="append", default=[], help="Donor pack mapping NAME=DIR for M, XL, H8 (and L if base is not HINT4L)")
    ls_.add_argument("--dst", type=Path, required=True, help="Destination pack directory (must not exist)")
    ls_.add_argument("--pack-name", required=True, help="Pack name recorded in config.json (hint4l_quant.pack_name)")
    ls_.add_argument("--workers", type=int, default=4, help="Parallel shard worker processes (default: 4)")

    lk = sub.add_parser("layers-check", help="Verify a `layers` splice against its base and recorded donor packs (CPU)")
    lk.add_argument("--base", type=Path, required=True, help="Base pack directory")
    lk.add_argument("--dst", type=Path, required=True, help="Spliced pack directory to verify")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    return {"build": build, "check": check, "donor": donor, "donor-check": donor_check,
            "layers": layers_splice, "layers-check": layers_check}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
