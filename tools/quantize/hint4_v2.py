#!/usr/bin/env python3
"""The quality trial of HINT4 v2 (turbonax #268): HINT4L packs whose 16 x 16 table comes from a formula.

    hint4_v2.py probe  --src <16-bit source> --hessians <dir> --out <probe.json> [--layers 5,20,35] [--experts 32]
    hint4_v2.py build  --src <16-bit source> --hessians <dir> --base <HINT4L pack> --probe <probe.json> --kinds halfbits --dst <pack>
    hint4_v2.py expand --pack <HINT4L or v2 pack> --dst <int8 pack>
    hint4_v2.py check  --base <HINT4L pack> --pack <v2 pack> [--expanded <int8 pack>]

probe:  rounds the same expert banks with GPTQ on the collected Hessians for a grid of tables (today's HINT4L table
        first) and writes each table's Hessian-weighted error relative to HINT4L's. It names the best table of each kind.
build:  one pack for each of --kinds (halfbits, cubic, affine) in one pass over the source. The routed expert banks are rounded with the standard recipe's settings
        and one formula table each; every other tensor is the base pack's bytes (shards without a bank: hard links).
expand: the routed experts decoded to int8 (`I8` weights and the same `F32` scales, HINT8's own form), so that a pack is
        measured on the served HINT8 kernels before a v2 decoder exists. Lossless: the int8 values are what HINT4 means.
check:  a v2 pack against its base (only the banks differ), and an expanded pack against its source.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import quantize_hint4l as qh  # noqa: E402
import quantize_ple_ngram as qn  # noqa: E402
import splice_trunk as st  # noqa: E402
from formats.block_lut import HINT4_LUT_G16  # noqa: E402
from formats.formula_lut import FormulaLut, HalfBitsLut, HalfBitsShiftLut, parse  # noqa: E402
from formats.gpu_lut import RoundForm, round_tensor  # noqa: E402
from formats.job_memory import after_tensor, read_range  # noqa: E402

GRID = [HalfBitsLut(s, o, b) for s, o in ((384, 192), (384, 144), (352, 132), (352, 176), (416, 156), (416, 208)) for b in (9, 11, 13)] + \
       [FormulaLut(0.008, 11), FormulaLut(0.0, 9)]  # the last two are references: cubic and evenly spaced
V2_FORMAT = "hint4v2-g16"  # never hint4l-g16: an engine that knows only today's table must refuse a v2 pack
V2_M8_FORMAT = "hint4v2-g16-m8"  # 8-bit selector (256 rows, 4.625 bpw)


def recipe_form(lut: np.ndarray) -> RoundForm:
    """The standard recipe's rounding of an expert bank (tools/quantize/README.md), with this table."""
    s = qh.convert_settings(qh.with_parser_defaults(argparse.Namespace(src=Path("."), dst=Path("."), no_hessians=True)))
    alphas = qn.M8_ALPHAS if lut.shape[0] > 16 else s["alphas"]
    return RoundForm("hint4", stacked=True, group_size=16, lut=lut, passes=s["passes"], alphas=alphas,
                     bf16_outer=s["bf16_scales"], damp=s["gptq_damp"], cd_iters=s["cd_iters"])


def bank_input(src: st.Source, hess: Path, b: str):
    dt, sh, raw = src.read(b if b in src.wm else f"{b}.weight")
    h, rec = qh.tensor_hessian(hess, None, b, "expert_3d", list(sh), shared_bank_hessian=False, min_expert_tokens=None,
                               expert_h_shrink=False)
    if h is None or h.ndim != 4:
        raise SystemExit(f"{b}: want per-expert Hessian blocks, got {None if h is None else h.shape}")
    return qh.rotated_f32(raw, dt, sh), h, rec


def h_error(rot: np.ndarray, q: np.ndarray, sc: np.ndarray, h: np.ndarray) -> float:
    """sum d^T H d / sum w^T H w over a bank's rows and 256-blocks: what GPTQ minimises, relative."""
    import mlx.core as mx
    E, N, K = rot.shape
    num = den = 0.0
    for e in range(E):
        w = mx.array(rot[e].reshape(N, K // 256, 256)).transpose(1, 0, 2)
        d = w - (mx.array(q[e].astype(np.float32).reshape(N, K // 256, 256)) * mx.array(sc[e])[:, :, None]).transpose(1, 0, 2)
        H = mx.array(np.asarray(h[e], dtype=np.float32))
        a, z = mx.sum((d @ H) * d), mx.sum((w @ H) * w)
        mx.eval(a, z)
        num, den = num + a.item(), den + z.item()
    after_tensor()
    return num / den


def probe(a: argparse.Namespace) -> int:
    src = st.Source(a.src)
    if a.tables:
        tables = {"hint4l": HINT4_LUT_G16}
        for name in a.tables.split(","):
            if name == "hint4l":
                continue
            elif name == "hint4xl":
                tables["hint4xl"] = qn.load_hint4xl_lut()
            else:
                tables[name] = parse(name).table()
    else:
        tables = {"hint4l": HINT4_LUT_G16, **{f.name: f.table() for f in GRID}}
    rel: Dict[str, List[float]] = {k: [] for k in tables}
    banks = st.donor_bases(src.wm, {int(x) for x in a.layers.split(",")})
    for b in banks:
        rot, h, _ = bank_input(src, a.hessians, b)
        rot, h = rot[: a.experts], h[: a.experts]
        for k, lut in tables.items():
            _c, _m, sc, q = round_tensor(rot, h, recipe_form(lut))
            rel[k].append(h_error(rot, q, sc, h))
        print(b, " ".join(f"{k}={v[-1] / rel['hint4l'][-1]:.4f}" for k, v in rel.items()), flush=True)
    ratio = {k: float(np.exp(np.mean(np.log(np.array(v) / np.array(rel["hint4l"]))))) for k, v in rel.items()}
    best = {kind: min((k for k in ratio if k.startswith(kind)), key=ratio.get)
            for kind in ("halfbits", "cubic", "affine") if any(k.startswith(kind) for k in ratio)}
    a.out.write_text(json.dumps({"banks": banks, "experts": a.experts, "relative_error": rel,
                                 "geomean_vs_hint4l": ratio, "best": best}, indent=1) + "\n")
    for k in sorted(ratio, key=ratio.get):
        print(f"PROBE {k:42s} {ratio[k]:.4f}")
    print("BEST", best, flush=True)
    return 0


def new_shard(base: Path, name: str, part: Path, repl: Dict[str, List[Any]]) -> None:
    """The base's shard with the banks in repl (bank -> tensor entries) replaced; a hard link when it holds none."""
    hdr, off = qh.read_safetensors_header(base / name)
    meta = hdr.pop("__metadata__", None)
    if not repl:
        os.link(base / name, part / name)
        return
    drop = {k for b in repl for k in st.bank_names(hdr, b)}
    keep = sorted((k for k in hdr if k not in drop), key=lambda k: hdr[k]["data_offsets"][0])
    ent = [(k, hdr[k]["dtype"], hdr[k]["shape"],
            read_range(base / name, off + hdr[k]["data_offsets"][0], hdr[k]["data_offsets"][1] - hdr[k]["data_offsets"][0]))
           for k in keep]
    st.write_shard(part / name, meta, ent + [e for b in sorted(repl) for e in repl[b]])


def begin(dst: Path) -> Path:
    part = dst.with_name(dst.name + ".partial")
    if dst.exists() or part.exists():
        raise SystemExit(f"{dst} or its .partial exists: never overwritten")
    part.mkdir(parents=True)
    return part


def finish(base: Path, part: Path, dst: Path, marker: Dict[str, Any], record: Dict[str, Any], wm: Dict[str, str]) -> None:
    idx = json.loads((base / "model.safetensors.index.json").read_text())
    idx["weight_map"] = dict(sorted(wm.items()))
    (part / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2) + "\n")
    cfg = json.loads((base / "config.json").read_text())
    cfg["hint4l_quant"].update(marker)
    cfg["hint4_v2"] = record
    (part / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    for p in sorted(base.iterdir()):
        if p.is_file() and p.suffix != ".safetensors" and p.name not in ("config.json", "model.safetensors.index.json"):
            (part / p.name).write_bytes(p.read_bytes())
    part.rename(dst)
    print(f"wrote {dst}", flush=True)


def pack_banks(base: Path):
    wm = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]
    cfg = json.loads((base / "config.json").read_text())
    if "hint4_v2" in cfg:
        want = V2_M8_FORMAT if len(cfg["hint4_v2"]["levels"]) > 16 else V2_FORMAT
    else:
        want = "hint4l-g16"
    if cfg["hint4l_quant"]["expert_format"] != want:
        raise SystemExit(f"{base}: experts are {cfg['hint4l_quant']['expert_format']}, want {want}")
    by: Dict[str, List[str]] = {s: [] for s in sorted(set(wm.values()))}
    for b in st.donor_bases(wm, set(range(1000))):
        by[wm[f"{b}.weight"]].append(b)
    return wm, cfg, by


def build(a: argparse.Namespace) -> int:
    if a.tables:
        arms = [(parse(t), d, begin(d)) for t, d in zip(a.tables, a.dst, strict=True)]
    else:
        best = json.loads(a.probe.read_text())["best"]
        arms = [(parse(best[k]), d, begin(d)) for k, d in zip(a.kinds, a.dst, strict=True)]
    wm, _cfg, by = pack_banks(a.base)
    src = st.Source(a.src)
    errs: Dict[str, Dict[str, float]] = {f.name: {} for f, _, _ in arms}
    for shard, banks in by.items():
        t0 = time.time()
        repl: List[Dict[str, List[Any]]] = [{} for _ in arms]
        for b in banks:
            rot, h, _ = bank_input(src, a.hessians, b)
            for i, (f, _, _) in enumerate(arms):
                lut = f.table()
                codes, ms, sc, q = round_tensor(rot, h, recipe_form(lut))
                if not np.array_equal(st_decode(codes, ms, lut), q):
                    raise SystemExit(f"{b}: the packed codes do not decode to the rounder's int8 values")
                errs[f.name][b] = h_error(rot, q, sc, h)
                want_ms_dt = np.uint8 if lut.shape[0] > 16 else np.uint64
                if ms.dtype != want_ms_dt:
                    raise SystemExit(f"{b}: expected mscales dtype {want_ms_dt}, got {ms.dtype}")
                ms_dt = "U8" if ms.dtype == np.uint8 else "U64"
                repl[i][b] = [(f"{b}.weight", "U8", list(codes.shape), codes.tobytes()),
                              (f"{b}.mscales", ms_dt, list(ms.shape), ms.tobytes()),
                              (f"{b}.scales", "F32", list(sc.shape), sc.tobytes())]
        for i, (_, _, part) in enumerate(arms):
            new_shard(a.base, shard, part, repl[i])
        print(f"{shard}: {len(banks)} banks, {time.time() - t0:.0f} s", flush=True)
    for f, dst, part in arms:
        lut = f.table()
        fmt = V2_M8_FORMAT if lut.shape[0] > 16 else V2_FORMAT
        finish(a.base, part, dst, {"expert_format": fmt, "expert_layout": None}, {
            "table": f.name, "levels": lut.tolist(), "tool_commit": qh._tool_commit(),
            "rounding": "gptq, the standard recipe's settings", "hessians": qh.hessian_source(a.hessians),
            "relative_h_error": errs[f.name], "kept": "every tensor outside the routed expert banks is the base's bytes"}, wm)
    return 0


def st_decode(codes: np.ndarray, ms: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """int8 values of a stacked HINT4 bank: codes [E, N, K/2]; ms u64 [E, N, K/256] (16 rows) or u8 [E, N, K/16] (256 rows)."""
    E, N, hk = codes.shape
    if lut.shape[0] > 16:
        sel = ms.astype(np.uint8).reshape(E, N, -1)
    else:
        sel = ((ms[..., None] >> (np.arange(16, dtype=np.uint64) * np.uint64(4))) & np.uint64(15)).astype(np.uint8).reshape(E, N, -1)
    out = np.empty((E, N, hk * 2), dtype=np.int8)
    row = np.repeat(sel, 8, axis=2).astype(np.uint16) << 4
    flat = lut.reshape(-1)
    out[..., 0::2] = flat[row | (codes & 15)]
    out[..., 1::2] = flat[row | (codes >> 4)]
    return out


def table_of(cfg: Dict[str, Any]) -> np.ndarray:
    v2 = cfg.get("hint4_v2")
    if v2 is None:
        return HINT4_LUT_G16
    t = parse(v2["table"]).table()
    if t.tolist() != v2["levels"]:
        raise SystemExit("config.json: hint4_v2.levels are not the levels of its table")
    return t


def expand(a: argparse.Namespace) -> int:
    part = begin(a.dst)
    wm, cfg, by = pack_banks(a.pack)
    lut, src = table_of(cfg), st.Source(a.pack)
    for shard, banks in by.items():
        repl = {}
        for b in banks:
            arr = {x: src.read(f"{b}.{x}") for x in ("weight", "mscales", "scales")}
            codes = np.frombuffer(arr["weight"][2], np.uint8).reshape(arr["weight"][1])
            ms_dt = np.uint8 if lut.shape[0] > 16 else np.uint64
            ms = np.frombuffer(arr["mscales"][2], ms_dt).reshape(arr["mscales"][1])
            q = st_decode(codes, ms, lut)
            repl[b] = [(f"{b}.weight", "I8", list(q.shape), q.tobytes()), (f"{b}.scales", "F32", arr["scales"][1], arr["scales"][2])]
            del wm[f"{b}.mscales"]
        new_shard(a.pack, shard, part, repl)
    finish(a.pack, part, a.dst, {"expert_format": "hint8", "expert_layout": "I8-H256-B256F", "emit_as_hint8": True},
           {**cfg.get("hint4_v2", {"table": "hint4l"}), "expanded_from": a.pack.name}, wm)
    return 0


def check(a: argparse.Namespace) -> int:
    bad: List[str] = []
    wb, _, by = pack_banks(a.base)
    wp, cfg, _ = pack_banks(a.pack)
    B, P = st.Source(a.base), st.Source(a.pack)
    banks = {b for v in by.values() for b in v}
    mine = {k for b in banks for k in st.bank_names(wb, b)}
    if wb != wp:
        bad.append("the weight maps differ")
    n = 0
    for k in sorted(set(wb) & set(wp)):
        if k not in mine and not os.path.samefile(a.base / wb[k], a.pack / wp[k]):
            n += 1
            if B.read(k) != P.read(k):
                bad.append(f"{k}: differs from the base")
    print(f"check: {len(banks)} banks, {n} other tensors in rewritten shards compared")
    if a.expanded:
        X, lut = st.Source(a.expanded), table_of(cfg)
        ms_dt = np.uint8 if lut.shape[0] > 16 else np.uint64
        for b in sorted(banks):
            c, m = P.read(f"{b}.weight"), P.read(f"{b}.mscales")
            q = st_decode(np.frombuffer(c[2], np.uint8).reshape(c[1]), np.frombuffer(m[2], ms_dt).reshape(m[1]), lut)
            if X.read(f"{b}.weight")[2] != q.tobytes() or X.read(f"{b}.scales") != P.read(f"{b}.scales"):
                bad.append(f"{b}: the expanded bank is not the pack's int8 values")
    print("\n".join(f"FAIL {x}" for x in bad[:20]) or "PASS")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe"); p.set_defaults(fn=probe)
    p.add_argument("--src", type=Path, required=True); p.add_argument("--hessians", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True); p.add_argument("--layers", default="5,20,35")
    p.add_argument("--experts", type=int, default=32)
    p.add_argument("--tables", default=None, help="comma-separated table names to probe (plus hint4l baseline)")
    p = sub.add_parser("build"); p.set_defaults(fn=build)
    for x in ("src", "hessians", "base"):
        p.add_argument(f"--{x}", type=Path, required=True)
    src_tbl = p.add_mutually_exclusive_group(required=True)
    src_tbl.add_argument("--probe", type=Path, default=None)
    src_tbl.add_argument("--tables", nargs="+", default=None, help="explicit formula table names instead of --probe + --kinds")
    p.add_argument("--kinds", nargs="+", choices=("halfbits", "cubic", "affine"))
    p.add_argument("--dst", type=Path, nargs="+", required=True)
    p = sub.add_parser("expand"); p.set_defaults(fn=expand)
    p.add_argument("--pack", type=Path, required=True); p.add_argument("--dst", type=Path, required=True)
    p = sub.add_parser("check"); p.set_defaults(fn=check)
    p.add_argument("--base", type=Path, required=True); p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--expanded", type=Path)
    a = ap.parse_args()
    if a.cmd == "build":
        if a.probe is not None and not a.kinds:
            ap.error("build: --probe requires --kinds")
        if a.tables is not None and a.kinds:
            ap.error("build: --kinds cannot be combined with --tables")
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
