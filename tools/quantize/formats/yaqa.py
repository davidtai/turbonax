"""YAQA rounding for HINT4L: LDLQ with linear feedback along both the output and the input dimension (NumPy, CPU).

Clean-room implementation from the paper only: A. Tseng, Z. Sun, C. De Sa, "Model-Preserving Adaptive Rounding",
arXiv 2505.22988 (v3). The authors' code (GPL v3) was not opened, read or copied.

The math. A linear y = x W^T with W [m, n] (m outputs, n inputs) is rounded to W_hat to minimise the proxy

    L(W_hat) = tr(D^T H_O D H_I),  D = W - W_hat,

the second-order term of the full model's KL in a Kronecker-factored Hessian H ~ H_O (x) H_I (H_O [m, m] from the
output gradients, H_I [n, n] from the inputs; for HINT4L both act on the H256-rotated weight, and H_I is the
rotated-space input factor). With the LDL forms H_O = U_O D_O U_O^T and H_I = U_I D_I U_I^T (U unit upper),
L = || D_O^1/2 U_O^T D U_I D_I^1/2 ||^2, so element (i, j) can absorb the rounding error of every element (a, b)
with a <= i and b <= j: the paper's fixed point W_hat = Q(W + ...) with feedback L_O'^T D L_I' + L_O'^T D + D L_I'.
GPTQ/LDLQ is the case H_O = I.

How it runs here (`pack_lut_yaqa`; formats/yaqa_gpu.py runs the same steps batched over a bank's experts on MLX):

- Input side: GPTQ's machinery of block_lut.py, unchanged: full-K (`_gptq_prepare_full`, `_ldlq_lut_sweep`) or
  256-block-diagonal (`_gptq_prepare_blocks`, `_ldlq_sweep_blocks`), with the same damping, group actorder, factor
  R = chol(H_I^-1)^T, table-row search and column-by-column feedback.
- Output side (`output_factor`): rows are ordered by descending diag(H_O) (when actorder) and cut into blocks of
  `row_block` rows. The ordered, damped H_O = Cu Cu^T (Cu upper: a Cholesky factor of the reversed matrix, no
  inverse) gives the block LDL form U D U^T with U = Cu blockdiag(Cu_rr)^-1. Block r is swept towards the target
  W_r + Cu_rr^-T Cu[:r, r]^T D_:r, where D = W - W_hat of the blocks already rounded. Between blocks this is exact;
  inside a block the rows round independently, which ignores the off-diagonal of that block's D (the paper's block
  LDL does the same for a vector quantizer). row_block = 1 is exact Kronecker LDLQ.
- Refinement: GPTQ's coordinate descent and closed-form scale refit, made two-sided: with the other row blocks
  fixed, block r's part of L is tr((D_r + S_r)^T H_rr (D_r + S_r) H_I) with S_r = H_rr^-1 sum_{a not in r} H_ra D_a,
  so each block runs GPTQ's `_cd_refine_lut` towards the shifted target W_r + S_r (block Gauss-Seidel), and a step
  is kept only when the two-sided loss falls (the per-row CD ignores H_rr's off-diagonal, so it is checked).
- When H_O is diagonal there is no output-side coupling at all, and the function runs GPTQ's own code path
  (`pack_lut_gptq_full_k` or `pack_lut_gptq_b256f`), bit for bit.

Sketches (the factors): `SketchStore` reads what yaqa_sketch.py writes (store v2: compact, with each factor's
storage error measured against the damping); the reference math of sketches A and B (`sketch_*`) is here too,
numpy only, so the MLX collector's self-test and the unit tests share one definition.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .block_lut import (
    _cd_refine_lut,
    _gptq_prepare_blocks,
    _gptq_prepare_full,
    _init_scales_h_weighted,
    _ldlq_lut_sweep,
    _ldlq_sweep_blocks,
    _pack_tensors_from_assignments,
    _refit_outer_scales_h,
    default_lut_for_group,
    pack_lut_gptq_b256f,
    pack_lut_gptq_full_k,
)

GPTQ_ALPHAS: Tuple[float, ...] = (0.82, 0.88, 0.94, 1.00, 1.06, 1.12)
SKETCH_FORMAT = "yaqa-sketch-v3"  # v3: the eps bound, its statistic and damping, and the source model hashes in meta
SKETCH_KINDS = ("A", "B")


# ── symmetric factors stored as their upper triangle ──


def tri_pack(M: np.ndarray) -> np.ndarray:
    """The upper triangle of the last two axes [..., d, d], row-major (numpy triu_indices order): [..., d(d+1)/2]."""
    d = M.shape[-1]
    iu = np.triu_indices(d)
    return M[..., iu[0], iu[1]]


def tri_unpack(p: np.ndarray, d: int, dtype=np.float64) -> np.ndarray:
    """Inverse of tri_pack for one factor [d(d+1)/2] -> symmetric [d, d]."""
    if p.shape[-1] != d * (d + 1) // 2:
        raise ValueError(f"packed length {p.shape[-1]} is not d(d+1)/2 for d={d}")
    M = np.zeros((d, d), dtype=dtype)
    iu = np.triu_indices(d)
    M[iu] = p
    M = M + M.T
    M[np.arange(d), np.arange(d)] *= 0.5
    return M


def tri_full_index(d: int) -> np.ndarray:
    """For each position of a row-major [d, d] matrix, its index in the packed upper triangle (one gather unpacks)."""
    i, j = np.meshgrid(np.arange(d), np.arange(d), indexing="ij")
    lo, hi = np.minimum(i, j), np.maximum(i, j)
    # row r of the upper triangle starts at r*d - r(r-1)/2
    return (lo * d - lo * (lo - 1) // 2 + (hi - lo)).reshape(-1).astype(np.int64)


def tri_flat_index(d: int) -> np.ndarray:
    """Positions (row-major, i*d + j) of the packed upper-triangle entries in a [d, d] matrix."""
    iu = np.triu_indices(d)
    return (iu[0] * d + iu[1]).astype(np.int64)


# ── the proxy and the Kronecker fit ──


def proxy_loss(W: np.ndarray, W_hat: np.ndarray, H_O: np.ndarray, H_I: np.ndarray) -> float:
    """tr(D^T H_O D H_I) with D = W - W_hat: vec(D) (H_O (x) H_I) vec(D)^T in row-major vec."""
    D = np.asarray(W, dtype=np.float64) - np.asarray(W_hat, dtype=np.float64)
    return float(np.sum((H_O @ D @ H_I) * D))


def kron_rearrange(H: np.ndarray, m: int, n: int) -> np.ndarray:
    """Van Loan's rearrangement: H [(m n), (m n)] (row-major vec of an [m, n] matrix) -> R [m*m, n*n], so that
    H = H_O (x) H_I exactly when R = vec(H_O) vec(H_I)^T."""
    return H.reshape(m, n, m, n).transpose(0, 2, 1, 3).reshape(m * m, n * n)


def nearest_kronecker(
    H: np.ndarray, m: int, n: int, iters: int = 30, H_O0: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """argmin ||H - H_O (x) H_I||_F by the paper's power iteration (eqs. 8-9): H_I <- H(H_O) / ||H_O||^2,
    H_O <- H(H_I) / ||H_I||^2, from H_O0 (default I). Returns (H_O, H_I); their product is the fit, the split of
    the scale between them is arbitrary."""
    R = kron_rearrange(np.asarray(H, dtype=np.float64), m, n)
    H_O = np.eye(m) if H_O0 is None else np.asarray(H_O0, dtype=np.float64)
    H_I = np.eye(n)
    for _ in range(iters):
        H_I = (R.T @ H_O.reshape(-1)).reshape(n, n) / max(float(np.sum(H_O * H_O)), 1e-300)
        H_O = (R @ H_I.reshape(-1)).reshape(m, m) / max(float(np.sum(H_I * H_I)), 1e-300)
    return H_O, H_I


def cosine(A: np.ndarray, B: np.ndarray) -> float:
    a = np.asarray(A, dtype=np.float64).reshape(-1)
    b = np.asarray(B, dtype=np.float64).reshape(-1)
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-300))


# ── the sketches' statistics (one expert / one linear; X [T, n] inputs, G [T, m] output gradients) ──


def sketch_h1(X: np.ndarray) -> np.ndarray:
    """Sum_t x_t^T x_t: the layer-local Hessian H1 (GPTQ's), sketch A's starting H_I."""
    X = np.asarray(X, dtype=np.float64)
    return X.T @ X


def sketch_a_in(X: np.ndarray, G: np.ndarray, H_O: np.ndarray) -> np.ndarray:
    """Sketch A's H_I update (eq. 10, summed over tokens): sum_t x_t^T x_t <H_O, g_t^T g_t> / ||H_O||_F^2."""
    X = np.asarray(X, dtype=np.float64)
    G = np.asarray(G, dtype=np.float64)
    w = np.einsum("tm,mk,tk->t", G, H_O, G) / max(float(np.sum(H_O * H_O)), 1e-300)
    return X.T @ (X * w[:, None])


def sketch_a_out(X: np.ndarray, G: np.ndarray, H_I: np.ndarray) -> np.ndarray:
    """Sketch A's H_O update (eq. 11, summed over tokens): sum_t g_t^T g_t <H_I, x_t^T x_t> / ||H_I||_F^2."""
    X = np.asarray(X, dtype=np.float64)
    G = np.asarray(G, dtype=np.float64)
    v = np.einsum("tn,nk,tk->t", X, H_I, X) / max(float(np.sum(H_I * H_I)), 1e-300)
    return G.T @ (G * v[:, None])


def sketch_b(X: np.ndarray, G: np.ndarray, seq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Sketch B (eqs. 12-13 from H_I = H_O = I, summed over sequences): with G_s = sum_{t in s} g_t^T x_t, the
    per-sequence gradient of the linear, returns (sum_s G_s^T G_s, sum_s G_s G_s^T) = (H_I, H_O) up to scale."""
    X = np.asarray(X, dtype=np.float64)
    G = np.asarray(G, dtype=np.float64)
    n, m = X.shape[1], G.shape[1]
    H_I = np.zeros((n, n))
    H_O = np.zeros((m, m))
    for s in np.unique(seq):
        sel = seq == s
        Gs = G[sel].T @ X[sel]
        H_I += Gs.T @ Gs
        H_O += Gs @ Gs.T
    return H_I, H_O


# ── the rounder ──


def is_diagonal(H: Optional[np.ndarray]) -> bool:
    if H is None:
        return True
    H = np.asarray(H)
    return bool(np.count_nonzero(H - np.diag(np.diag(H))) == 0)


def hmul(X: np.ndarray, H: np.ndarray) -> np.ndarray:
    """X [r, K] @ H for a full H [K, K] or a block-diagonal H given as its blocks [K / 256, 256, 256]."""
    if H.ndim == 2:
        return X @ H
    r, K = X.shape
    return np.einsum("rgk,gkj->rgj", X.reshape(r, H.shape[0], 256), H).reshape(r, K)


def output_factor(H_out: np.ndarray, damp: float, actorder: bool, row_block: int) -> Dict[str, object]:
    """H_O's step: symmetrize and damp it (damp x mean diagonal, as GPTQ does H_I), order the rows by descending
    diagonal (when actorder), and factor the ordered H_p = Cu Cu^T with Cu upper triangular (a Cholesky factor of the
    row-and-column-reversed matrix, no inverse). Cut into blocks of row_block rows, H_p = U D U^T with U = Cu B^-1
    block-unit-upper and B = blockdiag(Cu_rr), so block r takes the feedback U[a, r]^T D_a = Cu_rr^-T Cu[a, r]^T D_a
    from every earlier block a. Returns order, H (damped, ordered), Cu, blocks, Minv = [inv(Cu_rr)]."""
    H = np.array(H_out, dtype=np.float64, copy=True)
    H = 0.5 * (H + H.T)
    n = H.shape[0]
    d_mean = max(float(np.mean(np.diag(H))), 1e-12)
    di = np.arange(n)
    H[di, di] += damp * d_mean
    order = np.argsort(-np.diag(H), kind="mergesort") if actorder else np.arange(n)
    H_p = H[np.ix_(order, order)]
    Cu = None
    extra = 0.0
    for attempt in range(6):
        try:
            Cu = np.linalg.cholesky(H_p[::-1, ::-1] + np.eye(n) * extra)[::-1, ::-1]
            break
        except np.linalg.LinAlgError:
            extra = damp * (10.0 ** attempt) * d_mean
    if Cu is None:
        Cu = np.diag(np.sqrt(np.maximum(np.diag(H_p), 1e-30)))
    blocks = [(r0, min(n, r0 + row_block)) for r0 in range(0, n, row_block)]
    Minv = [np.linalg.inv(Cu[r0:r1, r0:r1]) for r0, r1 in blocks]
    return {"order": order, "H": H_p, "Cu": Cu, "blocks": blocks, "Minv": Minv}


def _dequant_rows(q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    rows, n_blk = scales.shape
    return (q.astype(np.float64).reshape(rows, n_blk, 256) * scales[:, :, None]).reshape(rows, n_blk * 256)


def pack_lut_yaqa(
    W_rot: np.ndarray,
    H_in: np.ndarray,
    H_out: Optional[np.ndarray],
    group_size: int = 16,
    lut: Optional[np.ndarray] = None,
    damp: float = 0.01,
    damp_out: Optional[float] = None,
    bf16_outer: bool = False,
    actorder: bool = True,
    alphas: Tuple[float, ...] = GPTQ_ALPHAS,
    cd_iters: int = 2,
    row_block: int = 64,
    chunk_rows: int = 4096,
    force_blocked: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """YAQA-round one H256-rotated weight [N, K] into HINT4L; returns what the GPTQ functions return
    (codes [N, K/2] u8, selectors block-major, scales [K/256, N] f32, decoded int8 [N, K]).

    H_in is the rotated-space input factor, full [K, K] or block-diagonal [K/256, 256, 256]; H_out [N, N] the output
    factor (None or diagonal: GPTQ's own function, pack_lut_gptq_full_k or pack_lut_gptq_b256f, bit for bit).
    damp / damp_out are the diagonal damping fractions (damp_out defaults to damp). `force_blocked` runs the
    output-side machinery even for a diagonal H_out (tests only).
    """
    rows, K = W_rot.shape
    blocks_in = H_in.ndim == 3
    if (blocks_in and H_in.shape != (K // 256, 256, 256)) or (not blocks_in and H_in.shape != (K, K)):
        raise ValueError(f"H_in shape {H_in.shape} must be ({K}, {K}) or ({K // 256}, 256, 256)")
    if H_out is not None and H_out.shape != (rows, rows):
        raise ValueError(f"H_out shape {H_out.shape} must be ({rows}, {rows})")
    if not force_blocked and is_diagonal(H_out):
        if blocks_in:
            return pack_lut_gptq_b256f(
                W_rot, H_in, group_size=group_size, lut=lut, damp=damp, bf16_outer=bf16_outer, actorder=actorder,
                alphas=alphas, cd_iters=cd_iters,
            )
        return pack_lut_gptq_full_k(
            W_rot, H_in, group_size=group_size, lut=lut, damp=damp, bf16_outer=bf16_outer, actorder=actorder,
            alphas=alphas, cd_iters=cd_iters, chunk_rows=chunk_rows,
        )
    if H_out is None:
        H_out = np.eye(rows)
    if row_block < 1:
        raise ValueError(f"row_block={row_block} must be >= 1")
    damp_out = damp if damp_out is None else damp_out
    n_blk = K // 256
    n_sub = 256 // group_size
    lut_i8 = default_lut_for_group(group_size) if lut is None else np.asarray(lut, dtype=np.int8)
    lut_f = lut_i8.astype(np.float64)

    if blocks_in:
        H, h_diag, factors = _gptq_prepare_blocks(H_in, damp, actorder, group_size)

        def sweep(T, sc, idx, m, q):
            _ldlq_sweep_blocks(T, factors, sc, lut_i8, lut_f, group_size, idx, m, q)
    else:
        H, sb_order, col_perm, L_chol, obs_w, h_diag = _gptq_prepare_full(H_in, damp, actorder, group_size)

        def sweep(T, sc, idx, m, q):
            _ldlq_lut_sweep(np.array(T[:, col_perm], dtype=np.float64, copy=True), L_chol, obs_w, sb_order, sc,
                            lut_i8, lut_f, group_size, idx, m, q)

    of = output_factor(H_out, damp_out, actorder, row_block)
    order, H_O, Cu, blocks, Minv = of["order"], of["H"], of["Cu"], of["blocks"], of["Minv"]

    W = np.asarray(W_rot, dtype=np.float64)[order]
    D = np.zeros_like(W)  # W - W_hat of the rows already rounded (sweep-time scales)
    all_idx = np.empty((rows, n_blk, n_sub, group_size), dtype=np.uint8)
    all_m = np.empty((rows, n_blk, n_sub), dtype=np.uint8)
    all_q = np.empty((rows, n_blk, n_sub, group_size), dtype=np.int8)
    scales = np.empty((rows, n_blk), dtype=np.float64)

    for bi, (r0, r1) in enumerate(blocks):
        T = W[r0:r1].copy()
        if r0 > 0:
            T += Minv[bi].T @ (Cu[:r0, r0:r1].T @ D[:r0])
        sc = _init_scales_h_weighted(T, h_diag, group_size=group_size, lut_i8=lut_i8, bf16_outer=bf16_outer, alphas=alphas)
        sweep(T, sc, all_idx[r0:r1], all_m[r0:r1], all_q[r0:r1])
        scales[r0:r1] = sc
        D[r0:r1] = W[r0:r1] - _dequant_rows(all_q[r0:r1].reshape(r1 - r0, K), sc)

    # Two-sided refinement: block Gauss-Seidel. With the other rows fixed, block r's part of L is
    # tr((D_r + S_r)^T H_rr (D_r + S_r) H_I), S_r = H_rr^-1 sum_{a not in r} H_ra D_a; GPTQ's per-row CD runs towards
    # the shifted target W_r + S_r (it ignores H_rr's off-diagonal), and the step is kept only when the two-sided
    # loss falls, so the refinement never undoes the sweep.
    for _it in range(max(cd_iters, 1)):
        for r0, r1 in blocks:
            g = r1 - r0
            H_rr = H_O[r0:r1, r0:r1]
            HD = H_O[r0:r1] @ D
            shift = np.linalg.solve(H_rr, HD - H_rr @ D[r0:r1])
            tgt = W[r0:r1] + shift
            saved = (all_idx[r0:r1].copy(), all_m[r0:r1].copy(), all_q[r0:r1].copy(), scales[r0:r1].copy())
            if cd_iters > 0:
                scales[r0:r1] = _cd_refine_lut(
                    tgt, all_idx[r0:r1], all_m[r0:r1], all_q[r0:r1], scales[r0:r1], H,
                    group_size=group_size, lut_i8=lut_i8, cd_iters=1, bf16_outer=bf16_outer,
                )
            else:
                scales[r0:r1] = _refit_outer_scales_h(
                    tgt, all_q[r0:r1].reshape(g, K), H, scales[r0:r1], bf16_outer=bf16_outer
                )
            D_new = W[r0:r1] - _dequant_rows(all_q[r0:r1].reshape(g, K), scales[r0:r1])
            dD = D_new - D[r0:r1]
            # L(D + E_r dD) - L(D) = 2 <(H_O D)_r H_I, dD> + <H_rr dD H_I, dD>
            dL = float(np.sum(hmul(2.0 * HD + H_rr @ dD, H) * dD))
            if dL < 0.0:
                D[r0:r1] = D_new
            else:
                all_idx[r0:r1], all_m[r0:r1], all_q[r0:r1], scales[r0:r1] = saved

    inv = np.argsort(order)
    return _pack_tensors_from_assignments(
        all_idx[inv], all_m[inv], scales[inv], all_q[inv], rows, K, group_size,
        bf16_outer=bf16_outer, n_lut=lut_i8.shape[0],
    )


def pack_lut_moe_yaqa(
    W_rot_3d: np.ndarray,
    factors: Callable[[int], Tuple[np.ndarray, Optional[np.ndarray]]],
    group_size: int = 16,
    lut: Optional[np.ndarray] = None,
    log: Optional[Callable[[str], None]] = None,
    **kw,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """YAQA-round a stacked bank [E, N, K] expert by expert on the CPU, factors(e) -> (H_in, H_out or None).
    Returns pack_lut_moe's layout: (codes [E, N, K/2], mscales [E, N, U], scales [E, N, K/256], q [E, N, K])."""
    E, N, K = W_rot_3d.shape
    out: List[List[np.ndarray]] = [[], [], [], []]
    for e in range(E):
        H_in, H_out = factors(e)
        c, m, s, q = pack_lut_yaqa(W_rot_3d[e], H_in, H_out, group_size=group_size, lut=lut, **kw)
        out[0].append(c)
        out[1].append(m.T)
        out[2].append(s.T)
        out[3].append(q)
        if log is not None and (e + 1) % 32 == 0:
            log(f"    expert {e + 1}/{E}")
    return (
        np.ascontiguousarray(np.stack(out[0])),
        np.ascontiguousarray(np.stack(out[1])),
        np.ascontiguousarray(np.stack(out[2]), dtype=np.float32),
        np.ascontiguousarray(np.stack(out[3])),
    )


# ── compact storage of the factors, and how much error it adds ──
#
# The rounders use a factor only after damping it by lam = damp x mean diagonal (0.01 by default). If the stored
# H_s differs from the measured H by ||H_s - H||_2 <= eps * lam, then for every error D the damped proxy changes by
# |D^T (H_s - H) D| <= eps * lam * ||D||^2 <= eps * D^T (H + lam I) D: within a factor (1 +- eps). So eps, the
# spectral error over the damping, is the precision that matters. 16-bit storage does not meet it for the factors
# YAQA measures: they are close to low rank, so the damping is tiny next to the top eigenvalue, and an f16 rounding of
# the top part alone (relative 2^-11) is already several times the damping (a test gives eps ~ 3.5 on a
# rank-4 factor). The store therefore keeps f32 (the precision the sums are made in) and saves space by structure:
# the input factors whole or as their 256-blocks (exact, eps 0), and H_O as a rank-r eigen part plus a flat tail, with r
# chosen per bank so that the measured eps meets a target.

BLOCK = 256
RANKS = (64, 128, 256)

# The input factor's form, the one owner (set 2026-12-08, after our reference check against GPTQ): "full"
# keeps H_I (and H1) whole, K x K, the same matrix GPTQ's full-H path rounds with (block_lut.pack_lut_gptq_full_k);
# "blocks256" keeps only the 256 x 256 diagonal blocks of the H256-rotated factor, which on Qwen4's gate_up hold 13-15%
# of its squared norm. Full is the default for new sketches; a store records its form in meta "input_factor".
INPUT_FACTORS = ("full", "blocks256")
INPUT_FACTOR_DEFAULT = "full"

# The gate/up split, the one owner (paper mode): the official code sketches and rounds
# gate_proj and up_proj as two linears, each with its own H_I and H_O. A split sketch stores a fused gate_up bank
# [E, 2 I, K] as two banks "<bank>#gate" (rows 0:I) and "<bank>#up" (rows I:2I), each [E, I, K] with its own factors;
# the pack still holds the fused bank (HINT4L rounds rows independently, so the two halves' codes stack).
GATE_UP_HALVES = ("gate", "up")
GATE_UP_FORMS = ("fused", "split")


def half_name(bank: str, half: str) -> str:
    if half not in GATE_UP_HALVES:
        raise ValueError(f"half {half!r}: one of {GATE_UP_HALVES}")
    return f"{bank}#{half}"


def fused_of(name: str) -> Tuple[str, Optional[str]]:
    """(the fused bank, the half or None) of a store bank name."""
    if "#" in name:
        b, h = name.rsplit("#", 1)
        if h not in GATE_UP_HALVES or not b.endswith("gate_up_proj"):
            raise ValueError(f"{name}: a half is <gate_up bank>#gate or #up")
        return b, h
    return name, None


def fused_shapes(shapes: Dict[str, Tuple[int, int, int]]) -> Dict[str, Tuple[int, int, int]]:
    """The pack's banks [E, N, K] from a store's banks: each pair of halves [E, I, K] becomes its fused bank
    [E, 2 I, K] (both halves required, equal shapes); other banks are unchanged. Keeps the first-seen order."""
    out: Dict[str, Tuple[int, int, int]] = {}
    seen: Dict[str, Dict[str, Tuple[int, int, int]]] = {}
    for name, shp in shapes.items():
        b, h = fused_of(name)
        if h is None:
            if b in out or b in seen:
                raise ValueError(f"{b}: both fused and split in one store")
            out[b] = tuple(shp)
            continue
        if b in out and b not in seen:
            raise ValueError(f"{b}: both fused and split in one store")
        seen.setdefault(b, {})[h] = tuple(shp)
        out.setdefault(b, (0, 0, 0))
    for b, hs in seen.items():
        if set(hs) != set(GATE_UP_HALVES) or hs["gate"] != hs["up"]:
            raise ValueError(f"{b}: the halves {sorted(hs)} must be gate and up of one shape, got {hs}")
        E_, I_, K_ = hs["gate"]
        out[b] = (E_, 2 * I_, K_)
    return out


def tri_dim(L: int) -> int:
    """d with d (d + 1) / 2 == L (a packed upper triangle's length), else ValueError."""
    d = int(round((np.sqrt(8 * int(L) + 1) - 1) / 2))
    if d * (d + 1) // 2 != int(L):
        raise ValueError(f"{L} is not the length of a packed upper triangle")
    return d


def input_factor_of(H: np.ndarray) -> str:
    """The form of a bank's input factor (H_in or H1) array: blocks [E, nb, 256, 256] or their packed triangles
    [E, nb, 32896] -> "blocks256"; whole [E, K, K] or its packed triangle [E, K (K + 1) / 2] -> "full"."""
    sh = np.shape(H)
    if len(sh) == 4 and sh[-2:] == (BLOCK, BLOCK):
        return "blocks256"
    if len(sh) == 3 and sh[-1] == BLOCK * (BLOCK + 1) // 2 and sh[-2] != sh[-1]:
        return "blocks256"
    if (len(sh) == 3 and sh[-1] == sh[-2]) or len(sh) == 2:
        return "full"
    raise ValueError(f"input factor shape {list(sh)}: not [E, nb, 256, 256], [E, nb, 32896], [E, K, K] or [E, K(K+1)/2]")


def input_part(H: np.ndarray) -> np.ndarray:
    """A bank's input factor as the store keeps it, f32: blocks [E, nb, 32896] or the whole factor [E, K(K+1)/2]
    (upper triangles, tri_pack order); an array already in that form passes unchanged."""
    H = np.asarray(H, dtype=np.float32)
    if (H.ndim == 4) or (H.ndim == 3 and H.shape[-1] == H.shape[-2]):
        return np.ascontiguousarray(tri_pack(H))
    return np.ascontiguousarray(H)


def input_K(part_shape: Tuple[int, ...], form: str) -> int:
    """K from a stored input part's shape ([E, nb, 32896] or [E, K(K+1)/2])."""
    return int(part_shape[1]) * BLOCK if form == "blocks256" else tri_dim(part_shape[-1])


def input_unpack(p_e: np.ndarray, K: int, form: str, dtype=np.float64) -> np.ndarray:
    """One expert's stored input factor back: [K/256, 256, 256] blocks or the whole [K, K]."""
    if form == "blocks256":
        return np.stack([tri_unpack(np.asarray(p_e[b], dtype=np.float64), BLOCK, dtype=dtype) for b in range(p_e.shape[0])])
    return tri_unpack(np.asarray(p_e, dtype=np.float64), K, dtype=dtype)


def input_identity(K: int, form: str, dtype=np.float64) -> np.ndarray:
    """The identity input factor (an expert without data: round to nearest), in the form."""
    return np.stack([np.eye(BLOCK, dtype=dtype)] * (K // BLOCK)) if form == "blocks256" else np.eye(K, dtype=dtype)


def input_trace(H: np.ndarray) -> float:
    """The trace of one expert's input factor, blocks [nb, 256, 256] or whole [K, K]."""
    return float(np.einsum("bii->", H)) if H.ndim == 3 else float(np.trace(H))


def blocks_of(H: np.ndarray) -> np.ndarray:
    """The 256 x 256 diagonal blocks of [..., K, K] -> [..., K/256, 256, 256]."""
    nb = H.shape[-1] // BLOCK
    return np.stack([H[..., b * BLOCK : (b + 1) * BLOCK, b * BLOCK : (b + 1) * BLOCK] for b in range(nb)], axis=-3)


def blocks_unpack(tri: np.ndarray) -> np.ndarray:
    """One expert's stored blocks back: [nb, 32896] upper triangles -> [nb, 256, 256] float64."""
    return np.stack([tri_unpack(np.asarray(tri[b], dtype=np.float64), BLOCK) for b in range(tri.shape[0])])


def lowrank_psd_batch(H: np.ndarray, r: int, oversample: int = 32, iters: int = 2, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """The top-r eigenpairs of each PSD H [E, N, N] (randomized range finder with `iters` power steps, float32
    batched): (U [E, N, r], lam [E, r]) with lam descending."""
    E, n, _ = H.shape
    r = min(r, n)
    k = min(n, r + oversample)
    Hf = np.asarray(H, dtype=np.float32)
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(Hf @ rng.standard_normal((n, k)).astype(np.float32))
    for _ in range(iters):
        Q, _ = np.linalg.qr(Hf @ Q)
    lam, V = np.linalg.eigh(np.swapaxes(Q, 1, 2) @ Hf @ Q)
    top = np.argsort(-lam, axis=1)[:, :r]
    lam = np.maximum(np.take_along_axis(lam, top, axis=1), 0.0)
    U = Q @ np.take_along_axis(V, top[:, None, :], axis=2)
    return U.astype(np.float32), lam.astype(np.float32)


def lowrank_tail(trace: np.ndarray, lam: np.ndarray, n: int) -> np.ndarray:
    """The flat tail that keeps each trace (and so the damping's mean diagonal): (tr - sum lam) / (n - r)."""
    r = lam.shape[-1]
    if r >= n:
        return np.zeros(lam.shape[:-1], dtype=np.float32)
    return np.maximum((np.asarray(trace, dtype=np.float64) - lam.sum(axis=-1)) / (n - r), 0.0).astype(np.float32)


def lowrank_full(U: np.ndarray, lam: np.ndarray, tail: float) -> np.ndarray:
    """H ~ U diag(lam - tail) U^T + tail I (one factor, float64)."""
    U = np.asarray(U, dtype=np.float64)
    return (U * (np.asarray(lam, dtype=np.float64) - float(tail))) @ U.T + float(tail) * np.eye(U.shape[0])


def spectral_norm_batch(M: np.ndarray, iters: int = 40, seed: int = 0) -> np.ndarray:
    """||M_e||_2 of each symmetric M [E, n, n] by power iteration (converges from below)."""
    v = np.random.default_rng(seed).standard_normal((M.shape[0], M.shape[1], 1)).astype(M.dtype)
    nrm = np.zeros(M.shape[0])
    for _ in range(iters):
        w = M @ v
        nrm = np.linalg.norm(w[..., 0], axis=1)
        v = w / np.maximum(nrm, 1e-30)[:, None, None]
    return nrm


def storage_eps(H: np.ndarray, H_s: np.ndarray, damp: float) -> float:
    """||H_s - H||_2 / (damp x mean diag(H)) for one factor."""
    lam = damp * max(float(np.mean(np.diag(H))), 1e-30)
    return float(spectral_norm_batch(np.asarray(H_s - H, dtype=np.float64)[None])[0]) / lam


# The one owner of H_O's storage bound: the store's rank choice (lowrank_choose) and the
# quantizer's refusal (SketchStore) test the same statistic, bank_eps(), against the same bound, EPS_BOUND (the
# store records the bound and the damping it was measured at; --sketch-eps-max may only lower the bound).
EPS_BOUND = 0.2
EPS_DAMP = 0.01  # the damping (x mean diagonal) the stored eps is measured against
EPS_STATISTIC = "max over the experts with data of ||H_O stored - H_O||_2 / (damp x mean diag H_O)"


def eps_meta(bound: float, worst: float) -> Dict[str, object]:
    """meta.json's "eps" (the store's one record of its bound): SketchStore reads bound, damp and statistic."""
    return {"bound": float(bound), "damp": EPS_DAMP, "statistic": EPS_STATISTIC, "worst": float(worst),
            "meaning": "at the damping, every expert's damped H_O proxy is within (1 +- eps) of the true one; the "
                       "quantizer refuses a store whose worst eps (rescaled to its damping) is above the bound"}


def bank_eps(eps: np.ndarray, live: np.ndarray) -> float:
    """THE statistic: the largest stored-H_O error over the damping among a bank's experts that have data."""
    eps, live = np.asarray(eps), np.asarray(live, dtype=bool)
    return float(np.max(eps[live])) if live.any() else 0.0


def lowrank_eps_exact(mu_desc: np.ndarray, r: int, damp: float = EPS_DAMP) -> np.ndarray:
    """eps of the rank-r store form with EXACT top-r eigenvectors, from a factor's eigenvalues mu_desc [..., n]
    (descending): the residual U (lam - tail) U^T + tail I - H has eigenvalues tail - mu_i (i > r), so
    eps = max_{i > r} |mu_i - tail| / (damp x tr / n), tail = (tr - sum_{i <= r} mu_i) / (n - r)."""
    mu = np.asarray(mu_desc, dtype=np.float64)
    n = mu.shape[-1]
    tr = mu.sum(axis=-1)
    if r >= n:
        return np.zeros(mu.shape[:-1])
    tail = np.maximum((tr - mu[..., :r].sum(axis=-1)) / (n - r), 0.0)
    res = np.max(np.abs(mu[..., r:] - tail[..., None]), axis=-1)
    return res / (damp * np.maximum(tr / n, 1e-300))


def rank_needed(mu_desc: np.ndarray, bound: float, damp: float = EPS_DAMP) -> np.ndarray:
    """Per factor (rows of mu_desc [M, n], descending eigenvalues): the smallest r whose exact store eps
    (lowrank_eps_exact) is <= bound; n when none is. With mu sorted, max_{i>=r} |mu_i - tail_r| is
    max(mu_r - tail_r, tail_r - mu_{n-1}), so every r costs O(1)."""
    mu = np.asarray(mu_desc, dtype=np.float64)
    M, n = mu.shape
    tr = mu.sum(axis=1)
    cs = np.concatenate([np.zeros((M, 1)), np.cumsum(mu, axis=1)], axis=1)  # cs[:, r] = sum of the top r
    r = np.arange(n)
    tail = np.maximum((tr[:, None] - cs[:, :n]) / (n - r)[None, :], 0.0)
    res = np.maximum(mu - tail, tail - mu[:, -1:])
    eps = res / (damp * np.maximum(tr / n, 1e-300))[:, None]
    ok = eps <= bound
    return np.where(ok.any(axis=1), np.argmax(ok, axis=1), n)


def lowrank_choose(H: np.ndarray, live: Optional[np.ndarray] = None, damp: float = EPS_DAMP, eps_bound: float = EPS_BOUND,
                   ranks: Tuple[int, ...] = RANKS) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One bank's H_O [E, N, N]: the smallest rank in `ranks` whose bank_eps meets eps_bound (else the largest; the
    store records it and SketchStore refuses it). live [E]: the experts with data (default: a positive trace).
    Returns (U [E, N, r], lam [E, r], tail [E], eps [E])."""
    E, n, _ = H.shape
    Hf = np.asarray(H, dtype=np.float32)
    tr = np.trace(Hf, axis1=1, axis2=2).astype(np.float64)
    live = (tr > 0) if live is None else (np.asarray(live, dtype=bool) & (tr > 0))
    U_all, lam_all = lowrank_psd_batch(Hf, max(ranks))
    lam_d = damp * np.maximum(tr / n, 1e-30)
    best = None
    for r in ranks:
        r_ = min(r, n)
        U, lam = U_all[:, :, :r_], lam_all[:, :r_]
        tail = lowrank_tail(tr, lam, n)
        H_s = (U * (lam - tail[:, None])[:, None, :]) @ np.swapaxes(U, 1, 2) + tail[:, None, None] * np.eye(n, dtype=np.float32)
        eps = spectral_norm_batch(H_s - Hf) / lam_d
        eps[~live] = 0.0
        best = (U, lam, tail, eps.astype(np.float32))
        if bank_eps(eps, live) <= eps_bound or r_ >= n:
            break
    return best


# ── the sketch store (written by yaqa_sketch.py, read by quantize_hint4l.py --sketch, or held in memory) ──
#
# <dir>/meta.json            {"format": "yaqa-sketch-v3", "kind": "A"|"B", "complete": true, "banks": {...},
#                             "input_factor": "full"|"blocks256", "has_h1": bool, "eps": {...}, "truncated": bool, ...}
# Per bank (<bank> = the source tensor name of a stacked-experts bank, no ".weight"), all f32 but the count:
#   <bank>.H_in.npy      the input factor (H256-rotated space), by meta "input_factor": "full" [E, K(K+1)/2], the
#                        whole factor's upper triangle; "blocks256" [E, K/256, 32896], its 256-blocks' upper triangles
#   <bank>.H1.npy        H1 = sum x^T x on the same tokens (GPTQ's Hessian), when kept, in the same form
#   H_O, by meta banks.<bank>.h_out_form:
#     "exact":   <bank>.H_out.tri.npy  [E, N(N+1)/2]  the measured f32 H_O, upper triangle (eps 0)
#     "lowrank": <bank>.H_out.U.npy    [E, N, r]      top-r eigenvectors (r = banks.<bank>.h_out_rank)
#                <bank>.H_out.lam.npy  [E, r]         their eigenvalues
#                <bank>.H_out.tail.npy [E]            the flat tail (trace kept)
#   <bank>.count.npy     i64 [E]            tokens (A) or sequences (B) that reached the expert
#   <bank>.eps.npy       [E]                H_O's storage eps (0 for "exact")
#
# The same parts can live in memory (SketchStore(meta=..., parts=...)): yaqa_sketch.py run rounds from them in the
# sketch's own process with the exact H_O. A store with any "lowrank" bank whose eps is above the bound is TRUNCATED
# (meta "truncated": true, with the reason): the run's crash fallback (gate_up exact, down rank 256). The quantizer
# refuses it unless told it is a restart (allow_truncated / --sketch-truncated-ok), and records that in the pack.

PARTS = ("H_in", "H1", "H_out.tri", "H_out.U", "H_out.lam", "H_out.tail", "count", "eps")
H_OUT_FORMS = ("exact", "lowrank")
EPS_METHOD = "power iteration on the residual, 100 steps: a lower estimate, recorded for truncated banks, never gated"


def factor_path(root: Path, bank: str, which: str) -> Path:
    if which not in PARTS:
        raise ValueError(f"unknown sketch part {which}")
    return Path(root) / f"{bank}.{which}.npy"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            b = f.read(1 << 24)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def bank_parts(H_in: np.ndarray, H_out: np.ndarray, count: np.ndarray, H1: Optional[np.ndarray] = None,
               form: str = "exact", rank: Optional[int] = None, damp: float = EPS_DAMP,
               eps_bound: float = EPS_BOUND) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
    """One bank's store parts (the arrays a store holds, on disk or in memory) and its meta entry, from the measured
    f32 factors: H_in in either input form (input_factor_of: blocks [E, nb, 256, 256] or whole [E, K, K], or either
    already packed), H_out [E, N, N] (or its packed triangle [E, N(N+1)/2]), H1 like H_in (the same form) or None.
    form "exact" keeps H_O whole; "lowrank" keeps rank `rank` (None: lowrank_choose's)."""
    if form not in H_OUT_FORMS:
        raise ValueError(f"h_out form {form!r}: one of {H_OUT_FORMS}")
    count = np.asarray(count, dtype=np.int64)
    live = count > 0
    in_form = input_factor_of(H_in)
    parts: Dict[str, np.ndarray] = {"H_in": input_part(H_in), "count": count}
    if H1 is not None:
        if input_factor_of(H1) != in_form:
            raise ValueError(f"H1 is {input_factor_of(H1)}, H_in is {in_form}: one input form per bank")
        parts["H1"] = input_part(H1)
    H_out = np.asarray(H_out, dtype=np.float32)
    E = count.shape[0]
    if H_out.ndim == 2:  # a packed triangle
        n = int((np.sqrt(8 * H_out.shape[1] + 1) - 1) / 2)
        tri = H_out
    else:
        n = H_out.shape[-1]
        tri = None
    if form == "exact":
        parts["H_out.tri"] = np.ascontiguousarray(tri if tri is not None else tri_pack(H_out), dtype=np.float32)
        eps = np.zeros(E, dtype=np.float32)
        r = n
    else:
        full = H_out if tri is None else np.stack([tri_unpack(tri[e], n, dtype=np.float32) for e in range(E)])
        if rank is None:
            U, lam, tail, eps = lowrank_choose(full, live=live, damp=damp, eps_bound=eps_bound)
        else:
            U, lam, tail, eps = lowrank_at(full, rank, live=live, damp=damp)
        parts.update({"H_out.U": U, "H_out.lam": lam, "H_out.tail": tail})
        r = int(U.shape[-1])
    parts["eps"] = np.asarray(eps, dtype=np.float32)
    el = parts["eps"][live] if live.any() else np.zeros(1, dtype=np.float32)
    info = {"h_out_form": form, "h_out_rank": r, "input_factor": in_form, "eps": bank_eps(parts["eps"], live),
            "eps_p50": float(np.quantile(el, 0.5)), "eps_p99": float(np.quantile(el, 0.99)), "eps_max": float(np.max(el)),
            "experts_without_data": int(np.sum(~live))}
    if form == "lowrank":
        info["eps_method"] = EPS_METHOD
    return parts, info


def lowrank_at(H: np.ndarray, r: int, live: Optional[np.ndarray] = None, damp: float = EPS_DAMP):
    """H_O [E, N, N] at a fixed rank r: (U, lam, tail, eps), eps by EPS_METHOD (a lower estimate)."""
    E, n, _ = H.shape
    Hf = np.asarray(H, dtype=np.float32)
    tr = np.trace(Hf, axis1=1, axis2=2).astype(np.float64)
    live = (tr > 0) if live is None else (np.asarray(live, dtype=bool) & (tr > 0))
    U, lam = lowrank_psd_batch(Hf, r)
    tail = lowrank_tail(tr, lam, n)
    H_s = (U * (lam - tail[:, None])[:, None, :]) @ np.swapaxes(U, 1, 2) + tail[:, None, None] * np.eye(n, dtype=np.float32)
    eps = spectral_norm_batch(H_s - Hf, iters=100) / (damp * np.maximum(tr / n, 1e-30))
    eps[~live] = 0.0
    return U, lam, tail, eps.astype(np.float32)


def store_meta(kind: str, banks: Dict[str, Dict[str, object]], has_h1: bool, eps_bound: float,
               truncated_reason: Optional[str] = None, **extra) -> Dict[str, object]:
    """meta.json's content for a store of `banks` (bank_parts' infos + E, N, K). A store is truncated exactly when a
    reason is given; then it must say so (and the eps bound is not met by its lowrank banks)."""
    worst = max((float(v["eps"]) for v in banks.values()), default=0.0)
    if truncated_reason is None and worst > eps_bound:
        raise ValueError(f"store eps {worst:.3g} > bound {eps_bound}: write it as truncated (with the reason) or not at all")
    meta = {"kind": kind, "complete": True, "banks": banks, "has_h1": bool(has_h1),
            "eps": eps_meta(eps_bound, worst), "truncated": truncated_reason is not None}
    if truncated_reason is not None:
        meta["truncation"] = truncated_reason
        meta["use_only"] = "to restart a quantize after a crash (quantize_hint4l.py --sketch-truncated-ok); not YAQA's exact H_O"
    meta.update(extra)
    meta["format"] = SKETCH_FORMAT
    meta.setdefault("input_space", "H256-rotated")
    forms = {str(v.get("input_factor", "blocks256")) for v in banks.values()}
    if len(forms) > 1:
        raise ValueError(f"the banks' input factors differ ({sorted(forms)}): one form per store")
    meta.setdefault("input_factor", forms.pop() if forms else "blocks256")
    if meta["input_factor"] not in INPUT_FACTORS or any(str(v.get("input_factor", "blocks256")) != meta["input_factor"]
                                                         for v in banks.values()):
        raise ValueError(f"input factor {meta['input_factor']!r}: one of {INPUT_FACTORS}, and the banks' own")
    return meta


class SumsAccumulator:
    """Sketch B's unnormalized f32 sums (H_in and H1 as the sketch's 256-blocks, H_out packed) and int64 counts per
    bank, on disk, merged one sequence chunk at a time (the 64K run: yaqa_sketch.py chunk). Per bank, the manifest
    <bank>.json is the commit point: it names the current version of each part (<bank>.<part>.v<n>.npy) and the chunks
    merged so far ([first, end) sequence ids). A merge writes version n + 1 of every part, then replaces the manifest
    atomically, then unlinks the older versions; a version the manifest does not name is a crash's leftover and is
    unlinked (this class's own scratch). A chunk already in the manifest is skipped (a restarted run), and a chunk
    that overlaps one merged before is refused."""

    PARTS = ("H_in", "H_out", "H1", "count")

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def manifest(self, bank: str) -> Dict[str, object]:
        p = self.root / f"{bank}.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def _clean(self, bank: str, keep: List[str]) -> None:
        import os

        for f in self.root.glob(f"{bank}.*.v*.npy"):
            if f.name not in keep:
                os.unlink(f)

    def merge(self, bank: str, sums: Dict[str, np.ndarray], chunk: Tuple[int, int], info: Optional[Dict[str, object]] = None) -> bool:
        """Adds one chunk's sums (H_in, H_out, H1 as f32, count as int) to the bank; False if already merged."""
        import os

        m = self.manifest(bank)
        chunks = [tuple(c) for c in m.get("chunks", [])]
        chunk = (int(chunk[0]), int(chunk[1]))
        self._clean(bank, list(m.get("files", {}).values()))
        if chunk in chunks:
            return False
        for c in chunks:
            if chunk[0] < c[1] and c[0] < chunk[1]:
                raise ValueError(f"{bank}: chunk {chunk} overlaps the merged chunk {c}")
        v = len(chunks) + 1
        files: Dict[str, str] = {}
        for part in self.PARTS:
            add = np.asarray(sums[part]).astype(np.int64 if part == "count" else np.float32, copy=False)
            if chunks:
                old = np.load(self.root / m["files"][part])
                if old.shape != add.shape:
                    raise ValueError(f"{bank}.{part}: shape {add.shape}, the accumulator holds {old.shape}")
                add = old + add
                del old
            fn = f"{bank}.{part}.v{v}.npy"
            with open(self.root / fn, "wb") as fh:
                np.save(fh, add)
                fh.flush()
                os.fsync(fh.fileno())
            files[part] = fn
            del add
        new = {"bank": bank, "chunks": [list(c) for c in chunks + [chunk]], "files": files,
               "sequences": int(sum(c[1] - c[0] for c in chunks + [chunk])),
               "log": list(m.get("log", [])) + [dict(info or {}, chunk=list(chunk))]}
        tmp = self.root / f"{bank}.json.partial"
        tmp.write_text(json.dumps(new, indent=1) + "\n")
        os.replace(tmp, self.root / f"{bank}.json")
        self._clean(bank, list(files.values()))
        return True

    def load(self, bank: str) -> Tuple[Dict[str, np.ndarray], Dict[str, object]]:
        m = self.manifest(bank)
        if not m:
            raise KeyError(f"{self.root}: no sums for {bank}")
        return {p_: np.load(self.root / m["files"][p_]) for p_ in self.PARTS}, m


class CodesStore:
    """The grouped chain's rounded expert banks (yaqa_sketch.py group: one <bank>.npz of codes, mscales and scales per
    bank, and one meta-<group>.json per layer group), for quantize_hint4l.convert in place of a sketch: a covered bank
    takes its saved codes (rounded by quantize_hint4l.yaqa_round_bank in the group's process, its unpack round trip
    checked there); a bank no group saved (the MTP head) takes convert's no-sketch path, as with a sketch."""

    def __init__(self, root: Path, use: str, src: Optional[Path] = None):
        if use not in ("yaqa", "h1"):
            raise ValueError(f"use={use!r}: yaqa or h1")
        self.root, self.use, self.truncated = Path(root), use, False
        metas = [json.loads(p_.read_text()) for p_ in sorted(self.root.glob("meta-*.json"))]
        if not metas:
            raise FileNotFoundError(f"{self.root}: no meta-*.json (no group finished)")
        self.banks: Dict[str, Dict[str, object]] = {}
        for m in metas:
            if m.get("use") != use:
                raise ValueError(f"{self.root}: a group saved use={m.get('use')!r}, not {use!r}")
            if src is not None:
                for key, fname in (("model_config_sha256", "config.json"), ("model_index_sha256", "model.safetensors.index.json")):
                    f = Path(src) / fname
                    if m.get(key) != (file_sha256(f) if f.exists() else None):
                        raise ValueError(f"{self.root}: group {m.get('group')} was rounded from another model ({fname})")
            for b, info in m["banks"].items():
                if b in self.banks:
                    raise ValueError(f"{self.root}: {b} saved by two groups")
                self.banks[b] = info
        self.meta = {"kind": metas[0].get("kind"), "groups": [m.get("group") for m in metas],
                     "sketches": [m.get("sketch") for m in metas]}
        # one rounding setting set for the whole pack (the row block, the input factor, ...): the marker records it
        sets = {json.dumps(m.get("settings"), sort_keys=True) for m in metas}
        if len(sets) > 1:
            raise ValueError(f"{self.root}: the groups were rounded with different settings ({len(sets)} sets)")
        self.settings: Dict[str, object] = dict(metas[0].get("settings") or {})
        self._metas = metas

    def has(self, bank: str) -> bool:
        return bank in self.banks

    def check_bank(self, bank: str, E: Optional[int], N: int, K: int) -> None:
        info = self.banks.get(bank)
        if info is None:
            raise KeyError(f"the saved codes {self.root} have no {bank} (a group is missing)")
        got = {k: int(info[k]) for k in ("E", "N", "K")}
        want = {"E": E if E is not None else 1, "N": N, "K": K}
        if got != want:
            raise ValueError(f"the saved codes {self.root}: {bank} is {got}, the source tensor is {want}")

    def precomputed(self, bank: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        with np.load(self.root / f"{bank}.npz") as z:
            return z["codes"], z["msc"], z["sc"]

    def describe(self) -> Dict[str, object]:
        return {
            "kind": self.meta["kind"], "use": self.use,
            "dir": f"{self.root} (the grouped chain's saved codes; each group's sketch in memory, its own process)",
            "meta_sha256": hashlib.sha256(json.dumps(self._metas, sort_keys=True).encode()).hexdigest(),
            "groups": self.meta["groups"], "sketches": self.meta["sketches"], "truncated": False,
            "settings": self.settings,
        }


class SketchStore:
    """One complete sketch, from a directory or from memory. use="yaqa": (H_in, H_out); use="h1": (H1, None), which
    is GPTQ on the sketch's own tokens. The input factors are whole K x K or 256-blocks, by meta "input_factor"
    (self.input_factor). factors() gives float64, unpacked; bank_factors() the GPU rounder's whole-bank inputs (the
    256-block form only: the GPU kernels take blocks, so a full input factor rounds on the CPU, as GPTQ's full-H path)."""

    def __init__(self, root: Optional[Path] = None, use: str = "yaqa", damp_out: float = EPS_DAMP,
                 src: Optional[Path] = None, allow_truncated: bool = False,
                 meta: Optional[Dict[str, object]] = None, parts: Optional[Dict[Tuple[str, str], np.ndarray]] = None):
        """damp_out: the output-side damping the rounder will use (the stored eps scales as 1 / damping, so the
        bound is checked at it). src: the checkpoint about to be rounded; its config and index hashes must be the
        ones the sketch was measured on. meta + parts instead of root: the store in memory ({(bank, part): array})."""
        if use not in ("yaqa", "h1"):
            raise ValueError(f"use={use!r}: yaqa or h1")
        self.use = use
        if parts is not None:
            self.root, self._parts, self.meta = None, parts, dict(meta or {})
            where = "the in-memory sketch"
        else:
            self.root, self._parts = Path(root), None
            mp = self.root / "meta.json"
            if not mp.exists():
                raise FileNotFoundError(f"{mp}: no sketch meta.json")
            self.meta = json.loads(mp.read_text())
            where = str(mp)
        if self.meta.get("format") != SKETCH_FORMAT:
            raise ValueError(f"{where}: format {self.meta.get('format')!r} is not {SKETCH_FORMAT}")
        if self.meta.get("kind") not in SKETCH_KINDS:
            raise ValueError(f"{where}: kind {self.meta.get('kind')!r} is not A or B")
        if not self.meta.get("complete"):
            raise ValueError(f"{where}: the sketch is not complete (passes done: {self.meta.get('passes_done')})")
        if self.meta.get("input_space") != "H256-rotated" or self.meta.get("input_factor") not in INPUT_FACTORS:
            raise ValueError(f"{where}: input factor {self.meta.get('input_space')} / {self.meta.get('input_factor')} is not "
                             f"H256-rotated and one of {INPUT_FACTORS}")
        self.input_factor = str(self.meta["input_factor"])
        if use == "h1" and not self.meta.get("has_h1"):
            raise ValueError(f"{where}: this sketch kept no H1")
        if src is not None:
            for key, fname in (("model_config_sha256", "config.json"), ("model_index_sha256", "model.safetensors.index.json")):
                want = self.meta.get(key)
                f = Path(src) / fname
                got = file_sha256(f) if f.exists() else None
                if want != got:
                    raise ValueError(f"{where}: sketched on a model whose {fname} sha256 is {want}, {src} has {got}")
        self.banks: Dict[str, Dict[str, object]] = self.meta.get("banks", {})
        self._cache: Dict[Tuple[str, str], np.ndarray] = {}
        ep = self.meta.get("eps") or {}
        self.eps_bound = float(ep["bound"])
        self.eps_damp = float(ep["damp"])
        if ep.get("statistic") != EPS_STATISTIC:
            raise ValueError(f"{where}: eps statistic {ep.get('statistic')!r} is not {EPS_STATISTIC!r}")
        if not damp_out > 0:
            raise ValueError(f"damp_out {damp_out} must be positive")
        self.damp_out = float(damp_out)
        self.truncated = bool(self.meta.get("truncated"))
        if self.truncated and use == "yaqa" and not allow_truncated:
            raise ValueError(f"{where}: a TRUNCATED store ({self.meta.get('truncation')}): only to restart a quantize "
                             "after a crash, and only when told so (--sketch-truncated-ok)")
        if use == "yaqa" and not self.truncated:
            worst = self.worst_eps()
            if worst > self.eps_bound:
                raise ValueError(f"{where}: a stored H_O's error is {worst:.3f} x the damping {self.damp_out} (stored at "
                                 f"{self.eps_damp}), above the store's bound {self.eps_bound} ({EPS_STATISTIC})")

    def has(self, bank: str) -> bool:
        return bank in self.banks or self.halves(bank) is not None

    def halves(self, bank: str) -> Optional[List[str]]:
        """The two half banks [gate, up] of a fused gate_up bank in a split store, else None."""
        if bank in self.banks:
            return None
        hs = [half_name(bank, h) for h in GATE_UP_HALVES] if bank.endswith("gate_up_proj") else []
        return hs if hs and all(h in self.banks for h in hs) else None

    def gate_up_form(self) -> str:
        return "split" if any("#" in b for b in self.banks) else "fused"

    def _part(self, bank: str, which: str) -> np.ndarray:
        if self._parts is not None:
            return self._parts[(bank, which)]
        key = (bank, which)
        if key not in self._cache:
            self._cache[key] = np.load(factor_path(self.root, bank, which), mmap_mode="r")
        return self._cache[key]

    def form(self, bank: str) -> str:
        return str(self.banks[bank].get("h_out_form", "lowrank"))

    def worst_eps(self) -> float:
        """bank_eps over every bank, at the rounder's damping (0 for use="h1": H1 is stored exactly)."""
        if self.use == "h1" or not self.banks:
            return 0.0
        scale = self.eps_damp / self.damp_out
        return max(bank_eps(self._part(b, "eps"), np.asarray(self._part(b, "count")) > 0) for b in self.banks) * scale

    def check_bank(self, bank: str, E: Optional[int], N: int, K: int) -> None:
        hs = self.halves(bank)
        if hs is not None:  # a split store: each half is [E, N / 2, K]
            if N % 2:
                raise ValueError(f"sketch {self.root or 'in memory'}: {bank} has {N} rows, its halves need an even count")
            for h in hs:
                self.check_bank(h, E, N // 2, K)
            return
        info = self.banks.get(bank)
        if info is None:
            raise KeyError(f"sketch {self.root or 'in memory'} has no factors for {bank}")
        want = {"E": E if E is not None else 1, "N": N, "K": K}
        got = {k: int(info[k]) for k in ("E", "N", "K")}
        if got != want:
            raise ValueError(f"sketch {self.root or 'in memory'}: {bank} was sketched as {got}, the source tensor is {want}")
        E_, r = got["E"], int(info.get("h_out_rank", 0))
        blk = (E_, K // BLOCK, BLOCK * (BLOCK + 1) // 2) if self.input_factor == "blocks256" else (E_, K * (K + 1) // 2)
        shapes = {"count": (E_,), "eps": (E_,)}
        if self.use == "h1":
            shapes["H1"] = blk
        else:
            shapes["H_in"] = blk
            if self.form(bank) == "exact":
                shapes["H_out.tri"] = (E_, N * (N + 1) // 2)
            else:
                shapes.update({"H_out.U": (E_, N, r), "H_out.lam": (E_, r), "H_out.tail": (E_,)})
        for nm, shp in shapes.items():
            got_s = tuple(self._part(bank, nm).shape)
            if got_s != shp:
                raise ValueError(f"sketch {self.root or 'in memory'}: {bank}.{nm} is {list(got_s)}, the meta says {list(shp)}")

    def _h_out(self, bank: str, e: int, N: int, dtype=np.float64) -> np.ndarray:
        if self.form(bank) == "exact":
            return tri_unpack(np.asarray(self._part(bank, "H_out.tri")[e], dtype=np.float64), N, dtype=dtype)
        return lowrank_full(np.asarray(self._part(bank, "H_out.U")[e]), np.asarray(self._part(bank, "H_out.lam")[e]),
                            float(self._part(bank, "H_out.tail")[e])).astype(dtype)

    def factors(self, bank: str, e: int = 0) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """(H_in, H_out [N, N] or None) of expert e; H_in is [K/256, 256, 256] (blocks256) or [K, K] (full). An expert
        no calibration token reached gets identity factors (round-to-nearest); so does a factor with no positive
        trace, on its own."""
        info = self.banks[bank]
        N, K = int(info["N"]), int(info["K"])
        eye_in = input_identity(K, self.input_factor)
        if int(self._part(bank, "count")[e]) <= 0:
            return eye_in, (None if self.use == "h1" else np.eye(N))
        name = "H_in" if self.use == "yaqa" else "H1"
        H_in = input_unpack(np.asarray(self._part(bank, name)[e]), K, self.input_factor)
        if not np.isfinite(H_in).all():
            raise ValueError(f"sketch {self.root or 'in memory'}: {bank} expert {e} has a non-finite {name}")
        if input_trace(H_in) <= 0:
            H_in = eye_in
        if self.use == "h1":
            return H_in, None
        H_out = self._h_out(bank, e, N)
        if not np.isfinite(H_out).all():
            raise ValueError(f"sketch {self.root or 'in memory'}: {bank} expert {e} has a non-finite H_out")
        if np.trace(H_out) <= 0:
            H_out = np.eye(N)
        return H_in, H_out

    def bank_factors(self, bank: str, experts: Optional[List[int]] = None) -> Tuple[np.ndarray, Optional[Dict[str, object]]]:
        """A whole bank (or the listed experts) for the GPU rounder: (input blocks [E, K/256, 256, 256] f32, the
        rounder's output-factor keywords or None for use="h1"): {"H_out": [E, N, N] f32} for an exact bank,
        {"H_out_lowrank": (U [E, N, r], lam [E, r], tail [E])} for a lowrank one. Experts without data (or with a
        factor of no positive trace) get identities, as factors() gives them."""
        if self.input_factor != "blocks256":
            raise ValueError(f"sketch {self.root or 'in memory'}: {bank}: the GPU rounder takes 256-block input factors; "
                             f"a {self.input_factor} input factor rounds on the CPU (factors(), as GPTQ's full-H path)")
        info = self.banks[bank]
        E, N, K = int(info["E"]), int(info["N"]), int(info["K"])
        ex = list(range(E)) if experts is None else list(experts)
        name = "H_in" if self.use == "yaqa" else "H1"
        tri = self._part(bank, name)
        Hb = np.stack([np.stack([tri_unpack(np.asarray(tri[e, b], dtype=np.float32), BLOCK, dtype=np.float32)
                                 for b in range(K // BLOCK)]) for e in ex])
        cnt = np.asarray(self._part(bank, "count"))[ex]
        dead_in = (cnt <= 0) | (np.einsum("ebii->e", Hb) <= 0)
        Hb[dead_in] = np.eye(BLOCK, dtype=np.float32)
        if not np.isfinite(Hb).all():
            raise ValueError(f"sketch {self.root or 'in memory'}: {bank} has a non-finite {name}")
        if self.use == "h1":
            return Hb, None
        if self.form(bank) == "exact":
            H = np.stack([self._h_out(bank, e, N, dtype=np.float32) for e in ex])
            dead_out = (cnt <= 0) | (np.einsum("eii->e", H) <= 0)
            H[dead_out] = np.eye(N, dtype=np.float32)
            if not np.isfinite(H).all():
                raise ValueError(f"sketch {self.root or 'in memory'}: {bank} has a non-finite H_out")
            return Hb, {"H_out": H}
        U = np.array(self._part(bank, "H_out.U")[ex], dtype=np.float32)
        lam = np.array(self._part(bank, "H_out.lam")[ex], dtype=np.float32)
        tail = np.array(self._part(bank, "H_out.tail")[ex], dtype=np.float32)
        dead_out = (cnt <= 0) | ((lam.sum(axis=1) + tail * (N - lam.shape[1])) <= 0)
        lam[dead_out] = 1.0
        tail[dead_out] = 1.0
        if not (np.isfinite(U).all() and np.isfinite(lam).all() and np.isfinite(tail).all()):
            raise ValueError(f"sketch {self.root or 'in memory'}: {bank} has a non-finite H_out")
        return Hb, {"H_out_lowrank": (U, lam, tail)}

    def describe(self) -> Dict[str, object]:
        """The fields a pack's marker records about the sketch it was rounded with."""
        return {
            "kind": self.meta.get("kind"),
            "use": self.use,
            "dir": str(self.root) if self.root is not None else "in memory (yaqa_sketch.py run: the sketch's own process)",
            "meta_sha256": (file_sha256(self.root / "meta.json") if self.root is not None
                            else hashlib.sha256(json.dumps(self.meta, sort_keys=True).encode()).hexdigest()),
            "calib": self.meta.get("calib", {}).get("id"),
            "tokens": self.meta.get("tokens"),
            "sequences": self.meta.get("sequences"),
            "ctx": self.meta.get("ctx"),
            "passes": self.meta.get("passes_done"),
            "input_factor": self.meta.get("input_factor"),
            "gate_up": self.gate_up_form(),
            "h_out_forms": {f: sorted({int(v.get("h_out_rank", 0)) for v in self.banks.values() if v.get("h_out_form", "lowrank") == f})
                            for f in H_OUT_FORMS},
            "truncated": self.truncated,
            "truncation": self.meta.get("truncation"),
            "worst_eps": round(self.worst_eps(), 5),
            "eps_bound": self.eps_bound,
            "eps_damp": self.eps_damp,
            "damp_out": self.damp_out,
            "model_config_sha256": self.meta.get("model_config_sha256"),
        }


def write_sketch_meta(root: Path, meta: Dict[str, object]) -> None:
    """Write meta.json atomically (the store's one writer of its meta)."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    meta = dict(meta)
    meta["format"] = SKETCH_FORMAT
    meta.setdefault("input_space", "H256-rotated")
    meta.setdefault("input_factor", "blocks256")
    meta.setdefault("storage", "f32. Input factors and H1: 256-blocks, upper triangles (exact). H_out per bank: "
                               "exact (upper triangle) or top-r eigenpairs and a trace-keeping flat tail (eps per expert)")
    tmp = root / "meta.json.partial"
    tmp.write_text(json.dumps(meta, indent=2) + "\n")
    tmp.replace(root / "meta.json")


def write_factor(root: Path, bank: str, which: str, arr: np.ndarray) -> None:
    """Write one part (np.save, then rename, so a reader never sees half a file)."""
    p = factor_path(root, bank, which)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".partial.npy")
    np.save(tmp, arr)
    tmp.replace(p)


def write_bank_parts(root: Path, bank: str, parts: Dict[str, np.ndarray]) -> None:
    for which, arr in parts.items():
        write_factor(root, bank, which, arr)


def write_bank_factors(
    root: Path, bank: str, H_in_blocks: np.ndarray, H_out: np.ndarray, count: np.ndarray,
    H1_blocks: Optional[np.ndarray] = None, damp: float = EPS_DAMP, eps_bound: float = EPS_BOUND,
    form: str = "lowrank", rank: Optional[int] = None,
) -> Dict[str, object]:
    """bank_parts, written: returns its meta entry."""
    parts, info = bank_parts(H_in_blocks, H_out, count, H1_blocks, form=form, rank=rank, damp=damp, eps_bound=eps_bound)
    write_bank_parts(root, bank, parts)
    return info
