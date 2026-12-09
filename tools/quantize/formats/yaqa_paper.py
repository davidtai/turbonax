"""YAQA's rounding as the paper's official code runs it (`--yaqa-mode paper`; NumPy, CPU, float64).

Written from a behavioural description, not from code: we read the official code (Cornell-RelaxML/yaqa-quantization
at f950872, GPL v3) to describe what it does, and wrote this module from that description; nothing here is copied
from it. The rounding core of formats/yaqa.py already equals its LDLQ step bit for bit when set up alike (our
reference check). This module is that step with the official settings and preprocessing, and HINT4L as the codebook
(the format choice, the one deliberate difference):

- One linear W [N, K] (N outputs, K inputs; for HINT4L the H256-rotated weight and the H256-rotated factors), the
  proxy tr(D^T H_O D H_I), D = W - W_hat.
- Factors (`paper_factor`): H / mean(diag H); with `rht="both"` the random Hadamard below; then sigma = 0.01 is added
  to the diagonal, again and again until the Cholesky factor exists (H = L L^T, L lower). L's columns are scaled by
  the inverse of each b x b diagonal block, so the diagonal blocks are I, and then zeroed: L' = L - blockdiag(I).
  b = 1 on the output side (HINT4L rounds inside one row: the official td_x = 16 is its 16 x 16 trellis tile); b =
  `input_block` on the input side, 16 by default (a HINT4L group, one row and 16 columns with one table row, is one
  16-wide vector, like the official td_y = 16), or 1 (column mode, measured beside it).
- Order: the natural order, no permutation (no act-order), from the last row and the last column block to the first.
  With L' lower, block (i, J) is rounded towards
      t = W_iJ + (L_O'^T D L_I')_iJ + (L_O'^T D)_iJ + (D L_I')_iJ,
  using D of every block (k, l) with k >= i and l >= J already rounded. Here it runs row by row (the output side's
  feedback u = L_O'[>i, i]^T D[>i] is complete when row i starts), then block by block along the row with the
  input-side feedback accumulated, which is the same t in another summation order (float64 rounding only).
- The codebook step: a fixed scale per row and 256-column block (HINT4L's), chosen before the sweep from the weight
  by the format's own scale rule, unweighted (`_init_scales_h_weighted` with unit weights): the analog of the official
  code's one scale fixed before LDLQ. Each 16-wide target picks the table row and its 16 codes with the least plain
  squared error (the nearest level per weight, the first row on a tie). In column mode the group's table row is picked
  when its first column (in sweep order, its last) is reached, from the group's targets at that point.
- No refinement: no coordinate descent and no scale refit after the sweep.
- Incoherence: `rht="input"` (the default, and the only form a pack can hold) leaves the basis as it is (HINT4L's
  fixed H256 on the input side). `rht="both"` is the official random Hadamard on both sides, W_r = H_N S_V W S_U H_K
  and H_r = H S H S H on each factor (orthonormal Sylvester Hadamards, random signs), applied to the given (H256-basis)
  weight and factors. It is offline only: the pack format has no output rotation, so `rht="both"` returns W_hat in
  the given basis and no pack tensors.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .block_lut import _init_scales_h_weighted, _pack_tensors_from_assignments, default_lut_for_group

PAPER_DAMP = 0.01  # the official sigma_reg default, added to H / mean(diag H)
MAX_DAMP_TRIES = 1000
RHT_MODES = ("input", "both")
INPUT_BLOCKS = (16, 1)
BLOCK = 256


def fwht(X: np.ndarray, axis: int = -1) -> np.ndarray:
    """The orthonormal Sylvester Hadamard transform along one axis (a power-of-2 length), float64: H x / sqrt(n)."""
    a = np.moveaxis(np.asarray(X, dtype=np.float64), axis, -1)
    shp = a.shape
    n = shp[-1]
    if n < 1 or n & (n - 1):
        raise ValueError(f"fwht: length {n} is not a power of 2")
    v = a.reshape(-1, n)
    h = 1
    while h < n:
        v = v.reshape(-1, n // (2 * h), 2, h)
        v = np.stack((v[:, :, 0, :] + v[:, :, 1, :], v[:, :, 0, :] - v[:, :, 1, :]), axis=2)
        h *= 2
    return np.moveaxis(v.reshape(shp) / np.sqrt(n), -1, axis)


def rht_signs(n: int, seed: int, which: int) -> np.ndarray:
    """Random +-1 signs for one side (which: 0 input, 1 output), keyed by (seed, which, n)."""
    return np.where(np.random.default_rng([int(seed), int(which), int(n)]).random(n) < 0.5, -1.0, 1.0)


def rht_factor(H: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """H_r = Had S H S Had (S = diag(signs))."""
    M = np.asarray(H, dtype=np.float64) * signs[None, :] * signs[:, None]
    return fwht(fwht(M, -1), 0)


def rht_weight(W: np.ndarray, s_in: np.ndarray, s_out: np.ndarray) -> np.ndarray:
    """W_r = Had_N S_out W S_in Had_K."""
    return fwht(fwht(np.asarray(W, dtype=np.float64) * s_in[None, :], -1) * s_out[:, None], 0)


def rht_weight_inverse(Wr: np.ndarray, s_in: np.ndarray, s_out: np.ndarray) -> np.ndarray:
    """W = S_out Had_N W_r Had_K S_in (the inverse of rht_weight)."""
    return fwht(fwht(np.asarray(Wr, dtype=np.float64), 0) * s_out[:, None], -1) * s_in[None, :]


def paper_factor(H: np.ndarray, block: int, damp: float = PAPER_DAMP,
                 signs: Optional[np.ndarray] = None) -> Tuple[np.ndarray, float]:
    """(L', sigma): H symmetrized, divided by its mean diagonal, rotated when signs are given, then damped by `damp`
    on the diagonal as many times as the Cholesky factor needs (sigma = the total added); L lower with H = L L^T,
    each column block times the inverse of its diagonal block, the diagonal blocks then zeroed."""
    H = np.array(H, dtype=np.float64, copy=True)
    H = 0.5 * (H + H.T)
    n = H.shape[0]
    if n % block:
        raise ValueError(f"paper_factor: size {n} is not a multiple of the block {block}")
    md = float(np.mean(np.diag(H)))
    if not (md > 0 and np.isfinite(md)):
        raise ValueError(f"paper_factor: mean diagonal {md}: no positive trace (the caller gives identity factors)")
    H /= md
    if signs is not None:
        H = rht_factor(H, signs)
    di = np.arange(n)
    m = n // block
    sigma = 0.0
    for _ in range(MAX_DAMP_TRIES):
        H[di, di] += damp
        sigma += damp
        try:
            L = np.linalg.cholesky(H)
        except np.linalg.LinAlgError:
            continue
        if block > 1:
            DL = np.stack([L[i * block:(i + 1) * block, i * block:(i + 1) * block] for i in range(m)])
            L = np.einsum("rmb,mbc->rmc", L.reshape(n, m, block), np.linalg.inv(DL)).reshape(n, n)
        else:
            L = L / np.diag(L)[None, :]
        if not np.all(np.isfinite(L)):
            continue
        for i in range(m):
            L[i * block:(i + 1) * block, i * block:(i + 1) * block] = 0.0
        return L, sigma
    raise np.linalg.LinAlgError(f"paper_factor: no Cholesky factor after {MAX_DAMP_TRIES} dampings of {damp}")


def group_quantize(t: np.ndarray, s: np.ndarray, lut_f: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """HINT4L's codebook step on targets t [E, g] at scales s [E, 1]: (table row [E], code index [E, g], level [E, g])
    with the least plain squared error; the nearest level per weight, the first row on a tie."""
    tn = t / s
    best_e = np.full(t.shape[0], np.inf)
    best_m = np.zeros(t.shape[0], dtype=np.int64)
    best_i = np.zeros(t.shape, dtype=np.int64)
    for mi in range(lut_f.shape[0]):
        cb = lut_f[mi]
        ci = np.argmin(np.abs(tn[..., None] - cb), axis=-1)
        e = np.sum((t - cb[ci] * s) ** 2, axis=1)
        better = e < best_e
        best_e = np.where(better, e, best_e)
        best_m = np.where(better, mi, best_m)
        best_i = np.where(better[:, None], ci, best_i)
    return best_m, best_i, lut_f[best_m[:, None], best_i]


def sweep_paper(Wr: np.ndarray, Lin: np.ndarray, Lout: np.ndarray, scales: np.ndarray, lut_f: np.ndarray,
                group_size: int, input_block: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The LDLQ sweep, batched over a stack of linears: Wr [E, N, K], Lin [E, K, K] and Lout [E, N, N] (L' of
    paper_factor), scales [E, N, K/256]. Returns (table rows [E, N, K/g], code indices [E, N, K], W_hat [E, N, K])."""
    E, N, K = Wr.shape
    g = group_size
    if K % BLOCK or BLOCK % g or input_block not in (1, g):
        raise ValueError(f"sweep_paper: K {K}, group {g}, input block {input_block}")
    D = np.zeros((E, N, K))
    m_sel = np.zeros((E, N, K // g), dtype=np.int64)
    c_idx = np.zeros((E, N, K), dtype=np.int64)
    W_hat = np.zeros((E, N, K))
    for i in range(N - 1, -1, -1):
        u = np.einsum("ek,ekc->ec", Lout[:, i + 1:, i], D[:, i + 1:, :]) if i < N - 1 else np.zeros((E, K))
        T0 = Wr[:, i, :] + u
        acc = np.zeros((E, K))  # sum over the blocks J' done of e_J' L_I'[J', :], e = u + D_i
        for G in range(K // g - 1, -1, -1):
            c0, c1 = G * g, (G + 1) * g
            s = scales[:, i, c0 // BLOCK][:, None]
            if input_block == g:
                mi, ci, lv = group_quantize(T0[:, c0:c1] + acc[:, c0:c1], s, lut_f)
                q = lv * s
                W_hat[:, i, c0:c1] = q
                D[:, i, c0:c1] = Wr[:, i, c0:c1] - q
                c_idx[:, i, c0:c1] = ci
                if c0 > 0:
                    acc[:, :c0] += np.einsum("eb,ebk->ek", u[:, c0:c1] + D[:, i, c0:c1], Lin[:, c0:c1, :c0])
            else:
                mi, _, _ = group_quantize(T0[:, c0:c1] + acc[:, c0:c1], s, lut_f)
                row = lut_f[mi]  # [E, g]
                for c in range(c1 - 1, c0 - 1, -1):
                    t = T0[:, c] + acc[:, c]
                    ci = np.argmin(np.abs((t / s[:, 0])[:, None] - row), axis=1)
                    q = row[np.arange(E), ci] * s[:, 0]
                    W_hat[:, i, c] = q
                    D[:, i, c] = Wr[:, i, c] - q
                    c_idx[:, i, c] = ci
                    if c > 0:
                        acc[:, :c] += (u[:, c] + D[:, i, c])[:, None] * Lin[:, c, :c]
            m_sel[:, i, G] = mi
    return m_sel, c_idx, W_hat


def paper_scales(Wr: np.ndarray, group_size: int, lut_i8: np.ndarray, bf16_outer: bool,
                 alphas: Tuple[float, ...]) -> np.ndarray:
    """The fixed per-row, per-256-block scales of one linear [N, K], from the weight, before the sweep: the format's
    own scale rule with unit weights. [N, K/256]."""
    return _init_scales_h_weighted(Wr, np.ones(Wr.shape[1]), group_size=group_size, lut_i8=lut_i8,
                                   bf16_outer=bf16_outer, alphas=alphas)


def round_paper(
    W: np.ndarray,
    factors: List[Tuple[np.ndarray, Optional[np.ndarray]]],
    group_size: int = 16,
    lut: Optional[np.ndarray] = None,
    input_block: int = 16,
    rht: str = "input",
    rht_seed: int = 0,
    signs: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
    damp: float = PAPER_DAMP,
    bf16_outer: bool = False,
    alphas: Tuple[float, ...] = (0.90, 1.0, 1.10),
    scales: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Paper-mode YAQA on a stack of linears W [E, N, K] with factors [(H_in [K, K], H_out [N, N] or None)] per
    linear (None or no positive trace: the identity, as SketchStore gives experts without data).

    Returns {"m": table rows [E, N, K/g], "idx": code indices [E, N, K], "q": int8 levels [E, N, K], "scales":
    [E, N, K/256], "W_hat": [E, N, K] in the given basis, "sigma_in"/"sigma_out": [E] damping added, "signs": the RHT
    signs or None, and for rht="input" "pack": (codes, mscales, scales, q) in pack_lut_moe's layout}.
    `scales` [E, N, K/256] replaces the scale rule (the oracle gate gives both sides the same scales)."""
    if rht not in RHT_MODES:
        raise ValueError(f"rht={rht!r}: one of {RHT_MODES}")
    if input_block not in INPUT_BLOCKS:
        raise ValueError(f"input_block={input_block}: one of {INPUT_BLOCKS}")
    W = np.asarray(W, dtype=np.float64)
    E, N, K = W.shape
    if len(factors) != E:
        raise ValueError(f"{len(factors)} factor pairs for {E} linears")
    if rht == "input" and signs is not None:
        raise ValueError("signs are for rht='both'")
    lut_i8 = default_lut_for_group(group_size) if lut is None else np.asarray(lut, dtype=np.int8)
    lut_f = lut_i8.astype(np.float64)
    Wr = np.empty_like(W)
    Lin = np.empty((E, K, K))
    Lout = np.empty((E, N, N))
    sig_in, sig_out, used_signs = np.zeros(E), np.zeros(E), []
    for e in range(E):
        H_in, H_out = factors[e]
        if signs is not None:
            s_in, s_out = (np.asarray(x, dtype=np.float64) for x in signs[e])
        elif rht == "both":
            s_in, s_out = rht_signs(K, rht_seed + e, 0), rht_signs(N, rht_seed + e, 1)
        else:
            s_in = s_out = None
        used_signs.append(None if s_in is None else (s_in, s_out))
        Wr[e] = W[e] if s_in is None else rht_weight(W[e], s_in, s_out)
        H_in = np.eye(K) if (H_in is None or not np.trace(H_in) > 0) else H_in
        H_out = np.eye(N) if (H_out is None or not np.trace(H_out) > 0) else H_out
        Lin[e], sig_in[e] = paper_factor(H_in, input_block, damp, s_in)
        Lout[e], sig_out[e] = paper_factor(H_out, 1, damp, s_out)
    if scales is None:
        scales = np.stack([paper_scales(Wr[e], group_size, lut_i8, bf16_outer, alphas) for e in range(E)])
    scales = np.asarray(scales, dtype=np.float64)
    if scales.shape != (E, N, K // BLOCK):
        raise ValueError(f"scales {scales.shape}, want {(E, N, K // BLOCK)}")
    m_sel, c_idx, Wh_r = sweep_paper(Wr, Lin, Lout, scales, lut_f, group_size, input_block)
    q_i8 = lut_i8[m_sel.repeat(group_size, axis=2), c_idx]
    out: Dict[str, object] = {"m": m_sel, "idx": c_idx, "q": q_i8, "scales": scales, "sigma_in": sig_in,
                              "sigma_out": sig_out, "signs": None if rht == "input" else used_signs}
    if rht == "both":
        out["W_hat"] = np.stack([rht_weight_inverse(Wh_r[e], *used_signs[e]) for e in range(E)])
        out["W_hat_rotated"] = Wh_r
        return out
    out["W_hat"] = Wh_r
    packs = [_pack_tensors_from_assignments(c_idx[e].astype(np.uint8), m_sel[e].astype(np.uint8), scales[e],
                                            q_i8[e], N, K, group_size, bf16_outer, n_lut=lut_i8.shape[0])
             for e in range(E)]
    out["pack"] = (np.ascontiguousarray(np.stack([p[0] for p in packs])),
                   np.ascontiguousarray(np.stack([p[1].T for p in packs])),
                   np.ascontiguousarray(np.stack([p[2].T for p in packs]), dtype=np.float32),
                   np.ascontiguousarray(np.stack([p[3] for p in packs])))
    return out


def round_paper_bank(
    W_3d: np.ndarray,
    factors: Callable[[int], Tuple[np.ndarray, Optional[np.ndarray]]],
    batch: int = 64,
    log: Optional[Callable[[str], None]] = None,
    **kw,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A stacked bank [E, N, K] in batches of `batch` experts (rht="input": a pack's tensors), factors(e) -> (H_in,
    H_out). Returns pack_lut_moe's layout: (codes [E, N, K/2], mscales [E, N, U], scales [E, N, K/256], q [E, N, K])."""
    if kw.get("rht", "input") != "input":
        raise ValueError("round_paper_bank writes pack tensors: rht='both' is offline only (round_paper)")
    E = W_3d.shape[0]
    parts: List[Tuple[np.ndarray, ...]] = []
    for e0 in range(0, E, batch):
        ex = list(range(e0, min(E, e0 + batch)))
        r = round_paper(np.asarray(W_3d[ex[0]:ex[-1] + 1], dtype=np.float64), [factors(e) for e in ex], **kw)
        parts.append(r["pack"])
        if log is not None:
            log(f"    experts {ex[-1] + 1}/{E} (paper mode)")
    return tuple(np.ascontiguousarray(np.concatenate([p[j] for p in parts])) for j in range(4))  # type: ignore[return-value]
