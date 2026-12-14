#!/usr/bin/env python3
"""A pack's HINT8 trunk re-rounded by GPTQ, every other tensor kept byte for byte (no second pack on disk).

    splice_trunk.py build --base <pack> --src <16-bit source> --hessians <dir> --dst <new pack> [--workers 4]
    splice_trunk.py check --base <pack> --dst <new pack>

build: for each shard of the base pack, every HINT8 linear (an I8 `<x>.weight` with `<x>.scales` and no `.mscales`)
is re-derived from the 16-bit source: the RTN codes and scales (quantize_hint4l.quantize_hint8_2d_from_rot) must equal
the base pack's bytes (else it stops), then the tensor takes GPTQ (quantize_hint8_gptq_from_rot, the H from
--hessians through tensor_hessian) or, with no Hessian, keeps the base's RTN bytes with a logged line. Every other
tensor (the expert banks, norms, embeddings, ...) is the base shard's bytes. The index is the base's; config.json is the
base's with `hint4l_quant.hint8_rounding` (the GPTQ record) added; hint4l_report.json is the base's with the trunk
entries updated and a `splice` record. Shards with no HINT8 linear are hard links to the base's files.

check: every tensor of the new pack is the base's (name, dtype, shape, bytes) except the HINT8 linears the record says
took GPTQ, whose scales must be the base's and whose codes differ.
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

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import quantize_hint4l as qh  # noqa: E402

PACK_FILES = ("config.json", "model.safetensors.index.json", "hint4l_report.json")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def hint8_linears(hdr: Dict[str, Any]) -> List[str]:
    """The HINT8 linears of one shard header: bases with an I8 `.weight`, a `.scales` and no `.mscales`."""
    return sorted(k[: -len(".weight")] for k, m in hdr.items()
                  if k.endswith(".weight") and m["dtype"] == "I8" and k[: -len(".weight")] + ".scales" in hdr
                  and k[: -len(".weight")] + ".mscales" not in hdr)


class Source:
    def __init__(self, root: Path):
        self.root = root
        self.wm = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        self.hdrs: Dict[str, Tuple[Dict[str, Any], int]] = {}

    def read(self, name: str) -> Tuple[str, List[int], bytes]:
        f = self.root / self.wm[name]
        if f.name not in self.hdrs:
            self.hdrs[f.name] = qh.read_safetensors_header(f)
        hdr, base = self.hdrs[f.name]
        m = hdr[name]
        o0, o1 = m["data_offsets"]
        with f.open("rb") as fp:
            fp.seek(base + o0)
            return m["dtype"], m["shape"], fp.read(o1 - o0)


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


def splice_shard(base_file: Path, dst_file: Path, src_root: Path, hessians: Path, damp: float, actorder: bool):
    hdr, off = qh.read_safetensors_header(base_file)
    meta = hdr.pop("__metadata__", None)
    lin = hint8_linears(hdr)
    if not lin:
        os.link(base_file, dst_file)
        return base_file.name, [], f"{base_file.name}: no HINT8 linear, hard link"
    src = Source(src_root)
    repl: Dict[str, bytes] = {}
    rep: List[Dict[str, Any]] = []
    with base_file.open("rb") as fp:
        mm = np.memmap(fp, dtype=np.uint8, mode="r")

        def raw(k: str) -> memoryview:
            o0, o1 = hdr[k]["data_offsets"]
            return memoryview(mm)[off + o0: off + o1]

        for b in lin:
            name = f"{b}.weight"
            t0 = time.time()
            dt, sh, sraw = src.read(name)
            kind = qh.classify_tensor(name, sh)
            if kind != "trunk_2d":
                raise SystemExit(f"{name}: classified {kind}, not a trunk linear")
            rot = qh.rotated_f32(sraw, dt, sh, kind, False)
            q_r, s_r = qh.quantize_hint8_2d_from_rot(rot)
            if bytes(raw(name)) != q_r.tobytes() or bytes(raw(f"{b}.scales")) != s_r.tobytes():
                raise SystemExit(f"{name}: the base pack's HINT8 bytes are not the RTN of the source (refused: the splice "
                                 "re-rounds an RTN trunk only)")
            h, h_rec = qh.tensor_hessian(hessians, None, name, kind, sh, shared_bank_hessian=False,
                                         min_expert_tokens=None, expert_h_shrink=False)
            if h is None:
                print(f"  [hessian] {name}: no Hessian in {hessians}; HINT8 RTN (the base's bytes)", flush=True)
                q, s, rounding = q_r, s_r, "rtn"
            else:
                q, s = qh.quantize_hint8_gptq_from_rot(rot, h, False, damp, actorder)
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
        del mm
    return base_file.name, rep, f"{base_file.name}: {len(repl)} of {len(lin)} HINT8 linears GPTQ"


def build(a: argparse.Namespace) -> int:
    t0 = time.time()
    if a.dst.exists():
        raise SystemExit(f"{a.dst} exists: never overwritten")
    for f in PACK_FILES:
        if not (a.base / f).exists():
            raise SystemExit(f"{a.base}: no {f}")
    cfg = json.loads((a.base / "config.json").read_text())
    if "hint4l_quant" not in cfg:
        raise SystemExit(f"{a.base}: no hint4l_quant marker")
    idx = json.loads((a.base / "model.safetensors.index.json").read_text())
    shards = sorted(set(idx["weight_map"].values()))
    part = a.dst.with_name(a.dst.name + ".partial")
    if part.exists():
        raise SystemExit(f"{part} exists (move it to ~/hold/)")
    part.mkdir(parents=True)
    rep: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max(1, a.workers)) as ex:
        futs = [ex.submit(splice_shard, a.base / s, part / s, a.src, a.hessians, a.gptq_damp, not a.no_actorder) for s in shards]
        for f in futs:
            _name, r, msg = f.result()
            rep += r
            print(msg, flush=True)
    summary = qh.hint8_rounding_summary(rep, a.hessians, "gptq")
    meta_p = a.hessians.parent / "meta.json" if a.hessians.name == "h1" else a.hessians / "meta.json"
    summary.update({
        "trunk_only": True,
        "hessian_form": "full K x K (collect_h1.py)",
        "hessians_meta_sha256": sha256_file(meta_p) if meta_p.exists() else None,
        "damp": a.gptq_damp, "actorder": not a.no_actorder,
        "splice": {"tool": "splice_trunk.py", "tool_commit": qh._tool_commit(), "base": str(a.base),
                   "base_config_sha256": sha256_file(a.base / "config.json"),
                   "kept": "every tensor but the GPTQ HINT8 linears is the base pack's bytes"},
    })
    cfg["hint4l_quant"]["hint8_rounding"] = summary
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
    rtn = set(hr.get("rtn_tensors", []))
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
        with (a.base / s).open("rb") as f1, (a.dst / s).open("rb") as f2:
            f1.seek(o1 + m1["data_offsets"][0])
            f2.seek(o2 + m2["data_offsets"][0])
            n = m1["data_offsets"][1] - m1["data_offsets"][0]
            eq = True
            while n > 0 and eq:
                c = min(n, 1 << 26)
                eq = f1.read(c) == f2.read(c)
                n -= c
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--base", type=Path, required=True)
    b.add_argument("--src", type=Path, required=True)
    b.add_argument("--hessians", type=Path, required=True)
    b.add_argument("--dst", type=Path, required=True)
    b.add_argument("--workers", type=int, default=4)
    b.add_argument("--gptq-damp", type=float, default=0.01)
    b.add_argument("--no-actorder", action="store_true")
    c = sub.add_parser("check")
    c.add_argument("--base", type=Path, required=True)
    c.add_argument("--dst", type=Path, required=True)
    a = ap.parse_args()
    return build(a) if a.cmd == "build" else check(a)


if __name__ == "__main__":
    raise SystemExit(main())
