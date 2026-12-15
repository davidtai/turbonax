#!/usr/bin/env python3
"""Check a schema v1 HINT pack (`hint8_quant` / `hint4l_quant`) against the HINT8/HINT4L standard, numpy only.

    v1_check.py <pack>                      # marker, names, dtypes, shapes, scale floors (headers + side tensors)
    v1_check.py <pack> --decode 8           # also decode 8 rows of every HINT4L tensor by Section 4.2-4.3
    v1_check.py <pack> --src <16-bit src>   # also: every HINT8 tensor's codes and scales equal Section 2.2 on the
                                            # rotated source, bit for bit (rule 4); every unquantized tensor is the
                                            # source's bytes (rule 12)
    v1_check.py <pack> --src <src> --hint4l-sqnr   # also decode every HINT4L row and print its SQNR vs the source
    v1_check.py <pack> --src <src> --weight-ref <pack2>   # also the weight band: every expert bank's sampled rows
                                            # against the source, next to the same rows of a reference pack

The checks follow the standard's rules (draft hint8-hint4l-standard.md, Section 6), from its text, not from the
quantizer: the rotation and HINT8 quantizer come from hint_spec.py (TurboNAX's host-oracle rules), and the HINT4L
decode below reads the bits by Section 4.2 itself. The 16-row tables come from formats/block_lut.py (the standard's
Appendix A.1 source) and the M8 table from TurboNAX src/hint4l/lut_g16_m8_v1.npy, refused unless its sha256 is
g16-m8-v1's. Exit 0 when the pack passes; every failure is printed by name.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
QDIR = HERE.parent
sys.path.insert(0, str(QDIR))

import hint_spec as spec  # noqa: E402
from formats.block_lut import HINT4_LUT_G8, HINT4_LUT_G16, HINT4_LUT_G32  # noqa: E402

M8_LUT_PATH = QDIR.parent.parent / "src" / "hint4l" / "lut_g16_m8_v1.npy"
NP_DTYPE = {"I8": np.int8, "U8": np.uint8, "U32": np.uint32, "U64": np.uint64, "F32": np.float32, "BF16": np.uint16, "F16": np.float16}

# Section 5.1's marker table: value -> (code dtype, selector dtype, U as a function of K, has .mbiases)
MARKER = {
    "hint8": ("I8", None, None, False),
    "hint4l-g16-m8": ("U8", "U8", lambda k: k // 16, False),
    "hint4l-g16": ("U8", "U64", lambda k: k // 256, False),
    "hint4l-g32": ("U8", "U32", lambda k: k // 256, False),
    "hint4l-g8": ("U8", "U64", lambda k: k // 128, False),
    "hint4l-g16b": ("U8", "U64", lambda k: k // 256, True),
}
# Section 4.2's selector units: (group G, width w, selectors per unit P)
UNITS = {"hint4l-g16-m8": (16, 8, 1), "hint4l-g16": (16, 4, 16), "hint4l-g32": (32, 4, 8), "hint4l-g8": (8, 4, 16)}


def m8_table() -> np.ndarray:
    lut = np.load(M8_LUT_PATH)
    h = hashlib.sha256(np.ascontiguousarray(lut).tobytes()).hexdigest()
    if lut.dtype != np.int8 or lut.shape != (256, 16) or h != spec.LUT_TABLE_SHA256:
        raise SystemExit(f"{M8_LUT_PATH}: not g16-m8-v1 (sha256 {h})")
    return lut


def table_of(fmt: str) -> np.ndarray:
    if fmt == "hint4l-g16-m8":
        return m8_table()
    return {"hint4l-g16": HINT4_LUT_G16, "hint4l-g32": HINT4_LUT_G32, "hint4l-g8": HINT4_LUT_G8}[fmt]


def decode_rows(fmt: str, codes: np.ndarray, units: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Section 4.3 on rows given row-wise: codes [r, K/2] u8, units [r, U] (each row's selector units in K order),
    scales [r, K/256] f32 -> w_rot [r, K] f64 (q x s)."""
    G, w, P = UNITS[fmt]
    r, half = codes.shape
    K = 2 * half
    k = np.arange(K)
    c = (codes[:, k // 2].astype(np.uint64) >> (np.uint64(4) * (k % 2).astype(np.uint64))) & np.uint64(0xF)
    sg = k // G
    u, j = sg // P, sg % P
    m = (units[:, u].astype(np.uint64) >> (np.uint64(w) * j.astype(np.uint64))) & np.uint64((1 << w) - 1)
    q = table_of(fmt)[m.astype(np.int64), c.astype(np.int64)].astype(np.float64)
    return q * np.repeat(scales.astype(np.float64), 256, axis=1)


class Pack:
    def __init__(self, root: Path):
        self.root = Path(root)
        idx = self.root / "model.safetensors.index.json"
        if idx.exists():
            wm = json.loads(idx.read_text())["weight_map"]
            files = sorted(set(wm.values()))
        else:
            files = ["model.safetensors"]
        self.meta: Dict[str, Tuple[str, Dict[str, Any], int]] = {}
        for f in files:
            with (self.root / f).open("rb") as fp:
                n = int.from_bytes(fp.read(8), "little")
                hdr = json.loads(fp.read(n))
            for key, m in hdr.items():
                if key != "__metadata__":
                    self.meta[key] = (f, m, 8 + n)

    def dtype(self, key: str) -> str:
        return self.meta[key][1]["dtype"]

    def shape(self, key: str) -> List[int]:
        return list(self.meta[key][1]["shape"])

    def raw(self, key: str) -> bytes:
        f, m, base = self.meta[key]
        o0, o1 = m["data_offsets"]
        with (self.root / f).open("rb") as fp:
            fp.seek(base + o0)
            return fp.read(o1 - o0)

    def same_bytes(self, key: str, other: "Pack", chunk: int = 1 << 26) -> bool:
        """Byte equality with the same tensor of another pack, read in chunks (tensors can be tens of GB)."""
        f, m, base = self.meta[key]
        g, n, obase = other.meta[key]
        a0, a1 = m["data_offsets"]
        b0, b1 = n["data_offsets"]
        if a1 - a0 != b1 - b0:
            return False
        with (self.root / f).open("rb") as fa, (other.root / g).open("rb") as fb:
            fa.seek(base + a0)
            fb.seek(obase + b0)
            left = a1 - a0
            while left > 0:
                k = min(chunk, left)
                if fa.read(k) != fb.read(k):
                    return False
                left -= k
        return True

    def array(self, key: str) -> np.ndarray:
        return np.frombuffer(self.raw(key), dtype=NP_DTYPE[self.dtype(key)]).reshape(self.shape(key))

    def f32(self, key: str) -> np.ndarray:
        a = self.array(key)
        dt = self.dtype(key)
        if dt == "BF16":
            return (a.astype(np.uint32) << 16).view(np.float32)
        return a.astype(np.float32)


def check(
    pack_dir: Path, src_dir: Optional[Path] = None, decode: int = 0, verbose: bool = True, hint4l_sqnr: bool = True
) -> List[str]:
    fails: List[str] = []
    pk = Pack(pack_dir)
    cfg = json.loads((Path(pack_dir) / "config.json").read_text())

    # rules 13, 15a-15e, 19: the marker
    blocks = [b for b in ("hint8_quant", "hint4l_quant") if b in cfg]
    if len(blocks) != 1:
        fails.append(f"config.json: {len(blocks)} schema v1 blocks ({blocks}), need exactly one")
        return fails
    qc = cfg.get("quantization_config")
    if isinstance(qc, dict) and qc.get("quant_method") == "hint":
        fails.append("config.json: a 'hint' quantization_config beside a v1 marker (rules 15a, 19)")
    mk = cfg[blocks[0]]
    # HINT8 tensors rounded by GPTQ (quantize_hint4l.py / splice_trunk.py record them in the marker's hint8_rounding):
    # rule 4 holds for their scales, bit for bit; their codes are GPTQ's, not the F quantizer's (counted, not failed).
    # The tensors the record names as RTN keep the whole of rule 4.
    hr = mk.get("hint8_rounding") if isinstance(mk.get("hint8_rounding"), dict) else None
    gptq_hint8 = hr is not None and hr.get("rounding") in ("gptq", "gptq+rtn")
    rtn_named = {spec.stored_weight_key(n) for n in hr.get("rtn_tensors", [])} if hr else set()  # source names -> stored keys
    n_gptq_seen = 0
    for f in ("block_size", "hadamard"):
        if mk.get(f) != 256:
            fails.append(f"config.json {blocks[0]}.{f} = {mk.get(f)!r}, must be written as 256 (rule 13)")
    if blocks[0] == "hint8_quant":
        if mk.get("format") != "hint8":
            fails.append(f"hint8_quant.format = {mk.get('format')!r}, must be 'hint8' (rule 15b)")
        trunk_fmt = expert_fmt = "hint8"
    else:
        trunk_fmt, expert_fmt = mk.get("trunk_format"), mk.get("expert_format")
        for f, v in (("trunk_format", trunk_fmt), ("expert_format", expert_fmt)):
            if v is None:
                fails.append(f"hint4l_quant.{f} is absent (rule 15b)")
            elif v != "raw" and v not in MARKER:
                fails.append(f"hint4l_quant.{f} = {v!r} is not in the 5.1 marker table (rule 15d)")
        if mk.get("emit_as_hint8", False) is not False:
            fails.append(f"hint4l_quant.emit_as_hint8 = {mk.get('emit_as_hint8')!r} (rules 14, 15c)")
    if fails:
        return fails

    src = Pack(src_dir) if src_dir is not None else None
    names = set(pk.meta)
    quantized = sorted(k for k in names if k.endswith(".weight") and pk.dtype(k) in ("I8", "U8") and k[: -len(".weight")] + ".scales" in names)
    qbases = {k[: -len(".weight")] for k in quantized}
    for k in names:
        if k.endswith(".scales") and k[: -len(".scales")] not in qbases:
            fails.append(f"{k}: a .scales with no I8/U8 .weight sibling (rule 12)")
    if verbose:
        print(f"[v1] {pack_dir}: {blocks[0]} trunk={trunk_fmt} expert={expert_fmt}, {len(quantized)} quantized tensors")

    floor = spec.SCALE_FLOOR
    sides = set()
    for wk in quantized:
        base = wk[: -len(".weight")]
        sides.update({wk, base + ".scales", base + ".mscales", base + ".mbiases"})
        shp, dt = pk.shape(wk), pk.dtype(wk)
        bank = len(shp) == 3
        if len(shp) not in (2, 3):
            fails.append(f"{wk}: {len(shp)}-D code tensor (rule 16)")
            continue
        is_expert = bank or ".experts." in wk
        want_fmt = expert_fmt if is_expert else trunk_fmt
        K = shp[-1] * (2 if dt == "U8" else 1)
        if K % 256 != 0:
            fails.append(f"{wk}: K = {K} is not a multiple of 256 (rule 7, Section 5.1)")
            continue
        has_m = base + ".mscales" in names
        has_b = base + ".mbiases" in names
        # identify the format by the 5.1 marker table
        if dt == "I8":
            fmt = "hint8"
        else:
            sel_dt = pk.dtype(base + ".mscales") if has_m else None
            U = (pk.shape(base + ".mscales")[-1] if bank else pk.shape(base + ".mscales")[0]) if has_m else None
            cands = [f for f, (cd, sd, uf, b) in MARKER.items() if cd == "U8" and sd == sel_dt and uf is not None and uf(K) == U and b == has_b]
            fmt = cands[0] if len(cands) == 1 else None
            if fmt is None:
                fails.append(f"{wk}: U8 codes with selectors {sel_dt} U={U} mbiases={has_b} match no 5.1 marker row (rules 16, 17)")
                continue
        if fmt != want_fmt:
            fails.append(f"{wk}: stored as {fmt}, but the marker names {want_fmt} for this {'expert' if is_expert else 'trunk'} tensor (rules 13, 17)")
            continue
        sc = pk.array(base + ".scales")
        if pk.dtype(base + ".scales") != "F32":
            fails.append(f"{base}.scales: {pk.dtype(base + '.scales')}, scales must be F32 (rule 12)")
            continue
        N = shp[-2]
        E = shp[0] if bank else None
        nb = K // 256
        # Section 5.1's shapes
        if fmt == "hint8":
            want_sc = [E, N, nb] if bank else ([N] if K == 256 else [nb, N])
        else:
            want_sc = [E, N, nb] if bank else [nb, N]
            U_want = MARKER[fmt][2](K)
            want_m = [E, N, U_want] if bank else [U_want, N]
            if pk.shape(base + ".mscales") != want_m:
                fails.append(f"{base}.mscales: shape {pk.shape(base + '.mscales')}, want {want_m} (rule 16)")
        if list(sc.shape) != want_sc:
            fails.append(f"{base}.scales: shape {list(sc.shape)}, want {want_sc} (rule 16)")
            continue
        if not np.all(np.isfinite(sc)) or np.any(sc < floor):
            fails.append(f"{base}.scales: a scale is non-finite or below the floor 0x1E3CE508 (rules 4, 8)")
        if fmt == "hint8" and int(np.max(np.abs(pk.array(wk).astype(np.int16)))) > 127:
            fails.append(f"{wk}: an I8 code of -128 (Section 2.2 clamps to [-127, 127])")

        # rows in row-major order for decode / source checks
        def rows_of(lo: int, hi: int) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
            c = pk.array(wk).reshape(-1, shp[-1])[lo:hi]
            s_ = sc.reshape(-1, nb)[lo:hi] if (bank or fmt == "hint8" and K == 256) else sc.T[lo:hi]
            if fmt == "hint8":
                return c, None, s_.reshape(hi - lo, -1)
            mm = pk.array(base + ".mscales")
            u_ = mm.reshape(-1, mm.shape[-1])[lo:hi] if bank else mm.T[lo:hi]
            return c, u_, s_

        total = int(np.prod(shp[:-1]))
        if fmt not in UNITS and fmt != "hint8":
            if decode or src is not None:
                print(f"[v1]   {wk}: {fmt} is not decoded by this checker (its bias indexes); shapes checked only")
            continue
        if decode and fmt != "hint8":
            c, u_, s_ = rows_of(0, min(decode, total))
            w = decode_rows(fmt, c, u_, s_)
            if not np.all(np.isfinite(w)):
                fails.append(f"{wk}: decoded weights are not finite")

        if src is not None:
            skey = base if base in src.meta else wk
            if skey not in src.meta:
                fails.append(f"{wk}: no source tensor {skey}")
                continue
            if src.dtype(skey) not in ("BF16", "F16", "F32"):
                fails.append(f"{skey}: source dtype {src.dtype(skey)} is not 16/32-bit float")
                continue
            if fmt == "hint8" or hint4l_sqnr:
                ref = spec.rotate_h_f32(src.f32(skey).reshape(-1, K), 256)
            if fmt == "hint8":
                q_ref, s_ref = spec.quantize_hint8_rows(ref, 256)
                c, _, s_ = rows_of(0, total)
                if gptq_hint8 and wk not in rtn_named:
                    n_gptq_seen += 1
                    ns = int(np.sum(s_.reshape(total, nb).view(np.uint32) != s_ref.view(np.uint32)))
                    if ns:
                        fails.append(f"{wk}: GPTQ HINT8 scales differ from Section 2.2 on the rotated source ({ns} scales; rule 4)")
                    elif verbose:
                        print(f"[v1]   {wk} hint8 (GPTQ): scales = Section 2.2 bit for bit; codes differ from RTN in "
                              f"{100.0 * float(np.mean(c != q_ref)):.1f}%")
                elif not np.array_equal(c, q_ref) or not np.array_equal(s_.reshape(total, nb).view(np.uint32), s_ref.view(np.uint32)):
                    nq = int(np.sum(c != q_ref))
                    ns = int(np.sum(s_.reshape(total, nb).view(np.uint32) != s_ref.view(np.uint32)))
                    fails.append(f"{wk}: HINT8 codes/scales differ from Section 2.2 on the rotated source ({nq} codes, {ns} scales; rule 4)")
            elif hint4l_sqnr:
                err = 0.0
                ref2 = 0.0
                for lo in range(0, total, 4096):
                    hi = min(total, lo + 4096)
                    c, u_, s_ = rows_of(lo, hi)
                    w = decode_rows(fmt, c, u_, s_)
                    err += float(np.sum((w - ref[lo:hi]) ** 2))
                    ref2 += float(np.sum(ref[lo:hi].astype(np.float64) ** 2))
                sq = -10.0 * math.log10(max(err / max(ref2, 1e-300), 1e-30))
                if not np.isfinite(sq):
                    fails.append(f"{wk}: decoded weights are not finite")
                elif verbose:
                    print(f"[v1]   {wk} {fmt} {shp}: decodes, SQNR {sq:.2f} dB vs the rotated source")

    if src is not None and gptq_hint8 and n_gptq_seen != int(hr.get("gptq", -1)):
        fails.append(f"hint8_rounding records {hr.get('gptq')} GPTQ HINT8 tensors, the pack holds {n_gptq_seen}")
    if src is not None:
        for k in sorted(names - sides):
            if k not in src.meta:
                fails.append(f"{k}: not in the source (an unquantized tensor must be the source's)")
            elif pk.dtype(k) != src.dtype(k) or pk.shape(k) != src.shape(k) or not pk.same_bytes(k, src):
                fails.append(f"{k}: differs from the source (rule 12: copied unchanged)")
    return fails


# The weight band (review 9b359b89 finding 5). A pack can be well formed and still wrong: rows put back in the wrong
# order, an expert given another expert's factors, a feedback sign that overshoots. Per expert bank, the decoded HINT4L
# rows are compared with the rotated source (rel L2 = ||W_hat - W|| / ||W||), on ROWS_PER_EXPERT evenly spaced rows of
# every expert, and next to the same rows of a reference pack of the same format (the old GPTQ pack). A wrong order or
# assignment hits every row of its expert, so the sample sees it: such a row's rel L2 is ~1.4 (unrelated weights)
# against ~0.1 for a rounded one. The bands are wide on purpose, since YAQA minimizes a different loss than GPTQ and
# need not match its weight-space error: a bank's mean within MEAN_BAND x the reference's, each expert within
# EXPERT_BAND x its own reference value (+ EXPERT_ABS).
ROWS_PER_EXPERT, MEAN_BAND, EXPERT_BAND, EXPERT_ABS = 16, 1.5, 3.0, 0.02


# The bank-mean limit by the pack's rounding (the coordinator, 2026-12-07): the band catches misassigned or garbled
# experts (~14 x the reference's error), not a rounding that trades weight error for KL on purpose. YAQA packs: 2.0 x
# (still ~7 x below a misassignment); every other rounding: MEAN_BAND. The per-expert rule is the same for all.
MEAN_BAND_BY_ROUNDING = {"yaqa": 2.0}


def mean_band_for(pack_dir: Path) -> Tuple[str, float]:
    """(the pack's rounding from its marker, the bank-mean limit the weight band uses for it)."""
    mk = json.loads((Path(pack_dir) / "config.json").read_text()).get("hint4l_quant", {})
    rounding = str(mk.get("rounding") or "unknown")
    return rounding, MEAN_BAND_BY_ROUNDING.get(rounding, MEAN_BAND)


def weight_band(pack_dir: Path, src_dir: Path, ref_dir: Path, verbose: bool = True,
                mean_band: Optional[float] = None) -> List[str]:
    """mean_band: the bank-mean limit (default MEAN_BAND; mean_band_for gives the one for the pack's rounding)."""
    mean_band = MEAN_BAND if mean_band is None else float(mean_band)
    fails: List[str] = []
    pk, src, ref = Pack(pack_dir), Pack(src_dir), Pack(ref_dir)
    fmt_of = lambda d: json.loads((Path(d) / "config.json").read_text()).get("hint4l_quant", {}).get("expert_format")  # noqa: E731
    fmt, fmt_ref = fmt_of(pack_dir), fmt_of(ref_dir)
    if fmt != fmt_ref or fmt not in UNITS:
        return [f"weight band: the pack's expert format {fmt!r} and the reference's {fmt_ref!r} must be one decodable format"]
    banks = sorted(k for k in pk.meta if k.endswith(".weight") and len(pk.shape(k)) == 3 and pk.dtype(k) == "U8"
                   and k[: -len(".weight")] + ".mscales" in pk.meta)
    if not banks:
        return ["weight band: no HINT4L expert banks in the pack"]

    def rows(p: Pack, wk: str, idx: np.ndarray) -> np.ndarray:
        base = wk[: -len(".weight")]
        c = p.array(wk)
        E, N, half = c.shape
        nb = half * 2 // 256
        return decode_rows(fmt, c.reshape(-1, half)[idx], p.array(base + ".mscales").reshape(E * N, -1)[idx],
                           p.array(base + ".scales").reshape(E * N, nb)[idx])

    for wk in banks:
        base = wk[: -len(".weight")]
        if wk not in ref.meta or ref.shape(wk) != pk.shape(wk):
            fails.append(f"weight band: {wk} is not in the reference with the same shape")
            continue
        skey = base if base in src.meta else wk
        E, N, half = pk.shape(wk)
        K = half * 2
        step = max(N // ROWS_PER_EXPERT, 1)
        local = np.arange(0, N, step)[:ROWS_PER_EXPERT]
        idx = (np.arange(E)[:, None] * N + local[None, :]).reshape(-1)
        w_src = spec.rotate_h_f32(src.f32(skey).reshape(E * N, K)[idx], 256).astype(np.float64)
        nrm = np.sqrt(np.sum(w_src.reshape(E, -1) ** 2, axis=1))
        rel = np.sqrt(np.sum((rows(pk, wk, idx) - w_src).reshape(E, -1) ** 2, axis=1)) / np.maximum(nrm, 1e-30)
        rel_r = np.sqrt(np.sum((rows(ref, wk, idx) - w_src).reshape(E, -1) ** 2, axis=1)) / np.maximum(nrm, 1e-30)
        m, m_r = float(np.mean(rel)), float(np.mean(rel_r))
        bad = np.where(rel > EXPERT_BAND * rel_r + EXPERT_ABS)[0]
        ok = m <= mean_band * m_r and bad.size == 0
        if verbose:
            print(f"[v1]   weight band {base}: rel L2 mean {m:.4f} (reference {m_r:.4f}, ratio {m / max(m_r, 1e-30):.3f}), "
                  f"worst expert {int(np.argmax(rel / np.maximum(rel_r, 1e-30)))} at {float(np.max(rel / np.maximum(rel_r, 1e-30))):.2f} x "
                  f"its reference {'ok' if ok else 'FAIL'}")
        if m > mean_band * m_r:
            fails.append(f"weight band: {base} rel L2 mean {m:.4f} > {mean_band} x the reference's {m_r:.4f}")
        if bad.size:
            fails.append(f"weight band: {base} experts {bad[:8].tolist()} above {EXPERT_BAND} x their reference rel L2 (+{EXPERT_ABS})")
    return fails


def same_layout(pack_dir: Path, ref_dir: Path) -> List[str]:
    """The pack has the reference pack's tensor names, dtypes and shapes (so its size and layout)."""
    a, b = Pack(pack_dir), Pack(ref_dir)
    only = sorted(set(a.meta) ^ set(b.meta))
    diff = sorted(k for k in set(a.meta) & set(b.meta) if (a.dtype(k), a.shape(k)) != (b.dtype(k), b.shape(k)))
    out = []
    if only:
        out.append(f"layout: {len(only)} tensor names in only one of the pack and {ref_dir} (e.g. {only[:4]})")
    if diff:
        out.append(f"layout: {len(diff)} tensors differ in dtype or shape from {ref_dir} (e.g. {diff[:4]})")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("pack", type=Path)
    ap.add_argument("--src", type=Path, default=None)
    ap.add_argument("--decode", type=int, default=0)
    ap.add_argument("--hint4l-sqnr", action="store_true", help="with --src: decode every HINT4L row (slow on a full model)")
    ap.add_argument("--weight-ref", type=Path, default=None,
                    help="with --src: the weight band against this reference pack (same expert format)")
    a = ap.parse_args()
    fails = check(a.pack, a.src, a.decode, hint4l_sqnr=a.hint4l_sqnr)
    if a.weight_ref is not None:
        if a.src is None:
            fails.append("--weight-ref needs --src")
        else:
            fails += weight_band(a.pack, a.src, a.weight_ref)
    for f in fails:
        print(f"FAIL {f}")
    print("PASS" if not fails else f"{len(fails)} failures")
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
