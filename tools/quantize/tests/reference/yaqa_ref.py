"""YAQA rounding in numpy (float64): the reference for formats/yaqa_gpu.py. Moved here unchanged from formats/yaqa.py
(2026-12-20), whose header describes the math; the sketch store and its math stay there."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from formats.block_lut import _pack_tensors_from_assignments, default_lut_for_group
from formats.yaqa import GPTQ_ALPHAS
from tests.reference.rounders import (
    _cd_refine_lut,
    _gptq_prepare_blocks,
    _gptq_prepare_full,
    _init_scales_h_weighted,
    _ldlq_lut_sweep,
    _ldlq_sweep_blocks,
    _refit_outer_scales_h,
    pack_lut_gptq_b256f,
    pack_lut_gptq_full_k,
)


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
    """YAQA-round one H256-rotated weight [N, K] into HINT4; returns what the GPTQ functions return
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
