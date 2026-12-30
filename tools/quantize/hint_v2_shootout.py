#!/usr/bin/env python3
"""Reproducible post-H256 synthetic Gaussian SQNR shootout for the HINT v2 family (docs/formats/hint-v2.md).

CPU-only (numpy; no GPU or MLX required). Generates N = 512 blocks of 256 N(0, 1) weights (seed 292), applies the
exact orthonormal H256 Sylvester-Hadamard transform, and evaluates RTN B256F outer-scale-refit SQNR across:
  - Canonical HINT2 (G8 4s x 8d), HINT3–HINT6 (G16 16s x 16d), and HINT8
  - Equal-bpw G8 (4s x 4d) vs G16 (16s x 16d) crossover across 2–6 bits
  - Sub-3-bit / 2-bit alternatives (5-level, 6-level, 2D k-means LUT, D4 lattice, I8-MUL1 trellis L=10)
  - Reference baselines (MXFP4, Affine-2/3/4, HINT4L SMEM LUT, HINT4XL 4 KB LUT)

Example:
    python3 tools/quantize/hint_v2_shootout.py --blocks 512 --trellis-blocks 64 --json shootout.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Tuple

try:
    import numpy as np
except ModuleNotFoundError as exc:
    raise SystemExit(
        f"Missing required dependency ({exc}). Install CPU requirements first:\n"
        f"  pip install -r {Path(__file__).resolve().parent / 'requirements.txt'}"
    ) from None

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from formats import trellis as tr  # noqa: E402
from formats.block_lut import HINT4_LUT_G16  # noqa: E402
from formats.formula_lut import HINT_V2_TABLES  # noqa: E402
from formats.staging import atomic_write_text  # noqa: E402


def hadamard_256(x: np.ndarray) -> np.ndarray:
    y = x.reshape(-1, 256).astype(np.float64).copy()
    h = 1
    while h < 256:
        y = y.reshape(-1, 256 // (2 * h), 2, h)
        a, b = y[:, :, 0, :].copy(), y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        h *= 2
    return y.reshape(x.shape) / 16.0


def sqnr_lut_refit(
    W: np.ndarray, lut: np.ndarray, gsize: int, alphas: Tuple[float, ...] = (0.90, 1.00, 1.10), passes: int = 2
) -> float:
    n_blk = W.shape[0]
    n_grp = 256 // gsize
    lut_s = np.sort(lut.astype(np.float64), axis=1)
    n_rows, n_lv = lut_s.shape
    s0 = np.maximum(np.max(np.abs(W), axis=1) / 127.0, 1e-20)
    best_err = np.full(n_blk, np.inf)
    for a in alphas:
        s = s0 * a
        for _ in range(passes):
            wn = (W / s[:, None]).reshape(n_blk * n_grp, gsize)
            g_best_e = np.full(wn.shape[0], np.inf)
            g_best_q = np.zeros_like(wn)
            for r in range(n_rows):
                lv = lut_s[r]
                idx = np.searchsorted(lv, wn)
                hi = np.minimum(idx, n_lv - 1)
                lo = np.maximum(idx - 1, 0)
                q_hi, q_lo = lv[hi], lv[lo]
                q = np.where(np.abs(wn - q_lo) <= np.abs(wn - q_hi), q_lo, q_hi)
                e = np.sum((wn - q) ** 2, axis=1)
                better = e < g_best_e
                g_best_e = np.where(better, e, g_best_e)
                g_best_q[better] = q[better]
            q_blk = g_best_q.reshape(n_blk, 256)
            num = np.sum(W * q_blk, axis=1)
            den = np.maximum(np.sum(q_blk * q_blk, axis=1), 1e-30)
            s = np.maximum(num / den, 1e-20)
            best_err = np.minimum(best_err, np.sum((W - q_blk * s[:, None]) ** 2, axis=1))
    return float(10.0 * np.log10(np.sum(W ** 2) / np.sum(best_err)))


def make_halfbits_table(bits: int, step: int, off: int, b_min: float, d_max: float, ns: int, nd: int) -> np.ndarray:
    c = np.arange(1 << bits)
    t = c & ((1 << (bits - 1)) - 1)
    sgn = c >> (bits - 1)
    h = (((t * step + off) | (sgn << 15)).astype(np.uint16)).view(np.float16).astype(np.float64)
    h_max = float(h[(1 << (bits - 1)) - 1])
    A = 126.8 / (1.0 + d_max)
    m = np.arange(ns, dtype=np.float64)
    k = np.arange(nd, dtype=np.float64)
    s = (m + b_min) * (A / (b_min + ns - 1) / h_max)
    d = (2.0 * k - (nd - 1)) * (A * d_max / max(nd - 1, 1)) if nd > 1 else np.zeros(1)
    return np.rint(h[None, None, :] * s[None, :, None] + d[:, None, None]).astype(np.int8).reshape(ns * nd, 1 << bits)


def make_levels_table(base_lv: Tuple[float, ...], b_min: float, d_max: float, ns: int, nd: int) -> np.ndarray:
    lv = np.asarray(base_lv, dtype=np.float64)
    A = 126.8 / (1.0 + d_max)
    m = np.arange(ns, dtype=np.float64)
    k = np.arange(nd, dtype=np.float64)
    s = (m + b_min) * (A / (b_min + ns - 1)) if ns > 1 else np.array([A])
    d = (2.0 * k - (nd - 1)) * (A * d_max / max(nd - 1, 1)) if nd > 1 else np.zeros(1)
    return np.rint(lv[None, None, :] * s[None, :, None] + d[:, None, None]).astype(np.int8).reshape(ns * nd, len(lv))


def sqnr_hint8(W: np.ndarray) -> float:
    s = np.maximum(np.max(np.abs(W), axis=1, keepdims=True) / 127.0, 1e-20)
    q = np.clip(np.rint(W / s), -127, 127)
    return float(10.0 * np.log10(np.sum(W ** 2) / np.sum((W - q * s) ** 2)))


def sqnr_affine(W: np.ndarray, bits: int, gsize: int) -> float:
    Wg = W.reshape(-1, gsize)
    lo, hi = Wg.min(axis=1, keepdims=True), Wg.max(axis=1, keepdims=True)
    step = np.maximum((hi - lo) / ((1 << bits) - 1), 1e-20)
    q = np.clip(np.rint((Wg - lo) / step), 0, (1 << bits) - 1) * step + lo
    return float(10.0 * np.log10(np.sum(W ** 2) / np.sum((Wg - q) ** 2)))


def sqnr_mxfp4(W: np.ndarray) -> float:
    lv = np.array([-6, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float64)
    Wg = W.reshape(-1, 32)
    m = np.maximum(np.max(np.abs(Wg), axis=1, keepdims=True), 1e-20)
    sc = np.exp2(np.ceil(np.log2(m / 6.0)))
    idx = np.argmin(np.abs((Wg / sc)[:, :, None] - lv[None, None, :]), axis=2)
    return float(10.0 * np.log10(np.sum(W ** 2) / np.sum((Wg - lv[idx] * sc) ** 2)))


def sqnr_2d_kmeans(W: np.ndarray, gsize: int = 256) -> float:
    X2 = W.reshape(-1, 2)
    X2 = X2 / np.std(X2)
    pts = [[0.0, 0.0]]
    for n, r, ph in ((7, 0.92, 0.0), (12, 1.85, np.pi / 12), (12, 2.85, 0.0)):
        for a in 2 * np.pi * np.arange(n) / n + ph:
            pts.append([r * np.cos(a), r * np.sin(a)])
    cb = np.array(pts, dtype=np.float64)
    for _ in range(15):
        idx = np.argmin(np.sum((X2[:20000, None, :] - cb[None, :, :]) ** 2, axis=2), axis=1)
        for k in range(32):
            m = idx == k
            if np.any(m):
                cb[k] = X2[:20000][m].mean(axis=0)
    Wg = W.reshape(-1, gsize // 2, 2)
    rms = np.maximum(np.sqrt(np.mean(Wg ** 2, axis=(1, 2), keepdims=True)), 1e-20)
    idx = np.argmin(np.sum(((Wg / rms)[:, :, None, :] - cb[None, None, :, :]) ** 2, axis=3), axis=2)
    q = cb[idx]
    s = np.sum(Wg * q, axis=(1, 2), keepdims=True) / np.maximum(np.sum(q * q, axis=(1, 2), keepdims=True), 1e-30)
    return float(10.0 * np.log10(np.sum(Wg ** 2) / np.sum((Wg - q * s) ** 2)))


def sqnr_d4_lattice(W: np.ndarray, max_r2: int) -> float:
    def qd4(x: np.ndarray) -> np.ndarray:
        f = np.rint(x)
        odd = (np.sum(f, axis=-1).astype(np.int64) & 1) != 0
        worst = np.argmax(np.abs(x - f), axis=-1)
        f_alt = f.copy()
        i0 = np.arange(x.shape[0])
        f_alt[i0, worst] = f[i0, worst] + np.where(x[i0, worst] >= f[i0, worst], 1.0, -1.0)
        return np.where(odd[:, None], f_alt, f)

    X4 = W.reshape(-1, 4)
    best = 0.0
    for sc in np.linspace(0.8, 1.7, 19):
        Q4 = qd4(X4 * sc)
        r2 = np.sum(Q4 ** 2, axis=1)
        over = r2 > max_r2
        if np.any(over):
            Q4[over] = qd4(X4[over] * sc * np.sqrt(max_r2 / np.maximum(r2[over], 1.0))[:, None] * 0.92)
        Qb = Q4.reshape(W.shape)
        s = np.sum(W * Qb, axis=1, keepdims=True) / np.maximum(np.sum(Qb * Qb, axis=1, keepdims=True), 1e-30)
        best = max(best, float(10.0 * np.log10(np.sum(W ** 2) / np.sum((W - Qb * s) ** 2))))
    return best


def sqnr_trellis(W_sub: np.ndarray, rate: float, L: int = 10) -> float:
    res = tr.pack_trellis_open256(W_sub, codebook="mul1", L=L, rate_bits=rate)
    qf = res[-1].astype(np.float64)
    s = np.sum(W_sub * qf, axis=1, keepdims=True) / np.maximum(np.sum(qf * qf, axis=1, keepdims=True), 1e-30)
    return float(10.0 * np.log10(np.sum(W_sub ** 2) / np.sum((W_sub - qf * s) ** 2)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--blocks", type=int, default=512,
                    help="Number of 256-weight Gaussian blocks to evaluate (default: 512)")
    ap.add_argument("--trellis-blocks", type=int, default=64,
                    help="Subset of blocks evaluated by the slower trellis baselines (default: 64)")
    ap.add_argument("--json", type=Path, default=None,
                    help="Optional path to save {name: [bpw, sqnr_db]} results as JSON")
    args = ap.parse_args()
    if args.blocks <= 0:
        ap.error("--blocks must be a positive integer")
    if args.trellis_blocks <= 0:
        ap.error("--trellis-blocks must be a positive integer")
    trellis_blocks = min(args.trellis_blocks, args.blocks)

    rng = np.random.default_rng(292)
    W = hadamard_256(rng.standard_normal((args.blocks, 256), dtype=np.float64))
    Wt = W[:trellis_blocks]

    L5 = (-1.0, -0.4435, 0.0, 0.4435, 1.0)
    L6 = (-1.0, -0.5282, -0.1678, 0.1678, 0.5282, 1.0)

    # Storage bpw for trellis.py open256: rate_bits + u16 seed (16/256 = 0.0625) + f32 scale (32/256 = 0.125) = rate + 0.1875
    rows = [
        ("HINT2 G16 16s×16d", 2.625, sqnr_lut_refit(W, make_halfbits_table(2, 1792, 1536, 5, 0.35, 16, 16), 16)),
        ("HINT2 G8  4s×4d", 2.625, sqnr_lut_refit(W, make_halfbits_table(2, 1792, 1536, 2.5, 0.35, 4, 4), 8)),
        ("HINT2 G8  4s×8d (canonical)", 2.750, sqnr_lut_refit(W, HINT_V2_TABLES[2].table(), 8)),
        ("5-level (5^8=19b/8w) G16 4s×4d", 2.750, sqnr_lut_refit(W, make_levels_table(L5, 2.5, 0.28, 4, 4), 16)),
        ("5-level (3-in-7) G16 4s×4d", 2.708, sqnr_lut_refit(W, make_levels_table(L5, 2.5, 0.25, 4, 4), 16)),
        ("6-level (6^8=21b/8w) B256F", 2.750, sqnr_lut_refit(W, make_levels_table(L6, 1.0, 0.00, 1, 1), 256)),
        ("2D 32-pt k-means LUT (B256F)", 2.625, sqnr_2d_kmeans(W, 256)),
        ("2D 32-pt k-means LUT (G32)", 2.750, sqnr_2d_kmeans(W, 32)),
        ("D4 Lattice shell<=18", 2.625, sqnr_d4_lattice(W, 18)),
        ("D4 Lattice shell<=24", 2.875, sqnr_d4_lattice(W, 24)),
        ("I8-MUL1 Trellis (L=10, K=2.000)", 2.1875, sqnr_trellis(Wt, 2.0)),
        ("I8-MUL1 Trellis (L=10, K=2.250)", 2.4375, sqnr_trellis(Wt, 2.25)),
        ("I8-MUL1 Trellis (L=10, K=2.500)", 2.6875, sqnr_trellis(Wt, 2.5)),
        ("I8-MUL1 Trellis (L=10, K=2.625)", 2.8125, sqnr_trellis(Wt, 2.625)),
        ("HINT3 G16 16s×16d (canonical)", 3.625, sqnr_lut_refit(W, HINT_V2_TABLES[3].table(), 16)),
        ("HINT3 G8  4s×4d", 3.625, sqnr_lut_refit(W, make_halfbits_table(3, 672, 320, 2.5, 0.30, 4, 4), 8)),
        ("HINT3 G16 32s×8d", 3.625, sqnr_lut_refit(W, make_halfbits_table(3, 672, 320, 20, 0.26, 32, 8), 16)),
        ("HINT3 G16 8s×32d", 3.625, sqnr_lut_refit(W, make_halfbits_table(3, 672, 320, 5, 0.26, 8, 32), 16)),
        ("HINT4 G16 16s×16d (locked)", 4.625, sqnr_lut_refit(W, HINT_V2_TABLES[4].table(), 16)),
        ("HINT4 G8  4s×4d", 4.625, sqnr_lut_refit(W, make_halfbits_table(4, 384, 192, 3.5, 0.25, 4, 4), 8)),
        ("HINT5 G16 16s×16d (canonical)", 5.625, sqnr_lut_refit(W, HINT_V2_TABLES[5].table(), 16)),
        ("HINT5 G8  4s×4d", 5.625, sqnr_lut_refit(W, make_halfbits_table(5, 212, 80, 3.5, 0.20, 4, 4), 8)),
        ("HINT6 G16 16s×16d (canonical)", 6.625, sqnr_lut_refit(W, HINT_V2_TABLES[6].table(), 16)),
        ("HINT6 G8  4s×4d", 6.625, sqnr_lut_refit(W, make_halfbits_table(6, 104, 40, 4.0, 0.15, 4, 4), 8)),
        ("HINT8 (I8-H256-B256F)", 8.125, sqnr_hint8(W)),
        ("MXFP4 (E2M1, G32)", 4.250, sqnr_mxfp4(W)),
        ("Affine-2 (G16, fp16 s+z)", 4.000, sqnr_affine(W, 2, 16)),
        ("Affine-3 (G64, fp16 s+z)", 3.500, sqnr_affine(W, 3, 64)),
        ("Affine-4 (G64, fp16 s+z)", 4.500, sqnr_affine(W, 4, 64)),
        ("Affine-4 (G32, fp16 s+z)", 5.000, sqnr_affine(W, 4, 32)),
        ("HINT4L (G16, SMEM LUT)", 4.375, sqnr_lut_refit(W, HINT4_LUT_G16, 16)),
        ("HINT4XL (G16, 4KB LUT)", 4.625, sqnr_lut_refit(W, np.load(HERE / "data" / "lut_g16_m8_v1.npy"), 16)),
    ]

    out: Dict[str, Tuple[float, float]] = {}
    for name, bpw, val in rows:
        out[name] = (bpw, round(val, 2))
        print(f"{name:34s} | {bpw:6.4f} bpw | {val:6.2f} dB", flush=True)
    if args.json:
        atomic_write_text(args.json, json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
