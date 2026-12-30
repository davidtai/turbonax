"""YAQA (and GPTQ with per-expert input factors) on the GPU: formats/yaqa.py's rounder, batched over one bank's
experts, on MLX Metal (an Apple silicon Mac with MLX). Every step runs on the GPU in float32.

The steps are the CPU rounder's (`pack_lut_yaqa`), with the GPU pieces of gpu_lut.py:

- Input side: gpu_lut's GPTQ (`gpu_gptq_factors`, `gpu_gptq_sweep`, `gpu_gptq_refine`) on per-expert input factors,
  256-block [E, K/256, 256, 256] or full [E, K, K], the same code `quantize_hint4l.py` uses for GPTQ. With no H_O,
  the whole bank is that GPTQ (`pack_lut_moe_gpu`).
- Output side: `yaqa.output_factor`'s step per expert on the GPU (`_output_factor_gpu`: order, damping, the reversed
  Cholesky factor Cu and its inverse, H_rr and inv(H_rr) per row block); the row blocks then run for all experts at
  once: target W_r + Cu_rr^-T Cu[:r, r]^T D_:r (batched matmuls, as Cu[:, r]^T D while D's rows from r on are still
  zero), sweep, D_r = W_r - W_hat_r.
- Refinement: per row block, the shifted target W_r + H_rr^-1 sum_{a != r} H_ra D_a, one CD round (or the scale
  refit alone) on the GPU, kept per expert only where the two-sided loss falls. The off-block sum comes from one
  function, offblock_coupling, in residual form on both routes: the exact H_O's rows r against D with rows r zeroed, or with H_O in
  the store's form (rank-r eigenpairs and a flat tail) Up_r (lam - tail) (U^T D - Up_r^T D_r), with U^T D kept up to
  date (E N r K per round instead of E N^2 K).

Not bit-identical to the CPU rounder: the CPU runs in float64 and the GPU in float32, and LDLQ feeds every rounding
difference forward. tests/gpu_rounding_parity.py compares the two on real tensors (codes, proxy, SQNR).
"""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .block_lut import default_lut_for_group
from .gpu_lut import (
    _desc_order,
    _lut_bits,
    _pack_outputs_on_gpu,
    _require_gpu,
    _take_cols,
    _take_rows,
    gpu_chol_inv,
    gpu_gptq_factors,
    gpu_gptq_refine,
    gpu_gptq_sweep,
    gpu_hmul,
    mx,
    pack_lut_moe_gpu,
)
from .yaqa import GPTQ_ALPHAS

OUTPUT_FACTOR_ATTEMPTS = 6  # yaqa.output_factor's retries


def offblock_coupling(D, r0: int, r1: int, matmul, H=None, lowrank=None):
    """THE output-side shift's residual, the one function both GPU routes use: for rows
    r0:r1 of every expert, sum_{a != r} H_ra D_a, in residual form, never as (H D)_r - H_rr D_r (two large terms
    whose f32 difference inv(H_rr) amplifies).
    Exact route, H [E, N, N] (ordered, damped): H[:, r, :] times D with rows r0:r1 zeroed.
    Rank route, lowrank = (Up [E, N, r], coef [E, r, 1], UtD [E, r, K]) with H = Up coef Up^T + s I: the s I part has
    no off-block term, and the rest is Up_r coef (U^T D - Up_r^T D_r), a difference in the r coefficients only.
    D [E, N, K]; matmul = mx.matmul or np.matmul (so the CPU tests run the same function)."""
    if lowrank is not None:
        Up, coef, UtD = lowrank
        Upr = Up[:, r0:r1]
        return matmul(Upr, coef * (UtD - matmul(Upr.transpose(0, 2, 1), D[:, r0:r1])))
    # D with rows r0:r1 zeroed: H[:, r] times it is the off-block sum term by term (the zeroed rows add exact zeros),
    # and every buffer is [E, N, K] or [E, g, K] whatever r0 is (two slabs that grow and shrink block by block left
    # MLX's cache a new size each time, exhausting Metal buffer cache; see job_memory)
    keep = np.ones((1, D.shape[1], 1), dtype=np.float32)
    keep[:, r0:r1] = 0.0
    if not isinstance(D, np.ndarray):
        keep = mx.array(keep)
    return matmul(H[:, r0:r1, :], D * keep)


def _deq(q, sc, E: int, g: int, K: int):
    nb = K // 256
    return (q.astype(mx.float32).reshape(E, g, nb, 256) * sc.reshape(E, g, nb)[..., None]).reshape(E, g, K)


def _output_factor_gpu(H, damp: float, actorder: bool, blocks: List[Tuple[int, int]]):
    """yaqa.output_factor for a batch H [E, N, N] (f32 MLX) on the GPU: symmetrize, damp (damp x mean diagonal),
    order the rows by descending diagonal (ties in row order), and H_p = Cu Cu^T with Cu upper (the Cholesky factor of
    the reversed matrix; on failure more damping, damp x 10^attempt x mean diagonal, then a diagonal Cu, as the CPU
    does). Returns (order [E, N], H_p, Cu, [inv(Cu_rr)^T], [H_rr], [inv(H_rr)]) per row block."""
    E, N, _ = H.shape
    Hs = 0.5 * (H + H.transpose(0, 2, 1))
    dg = mx.diagonal(Hs, axis1=1, axis2=2)
    d_mean = mx.maximum(mx.mean(dg, axis=1), 1e-12)
    eye = mx.eye(N, dtype=mx.float32)
    Hd = Hs + eye[None] * (damp * d_mean)[:, None, None]
    if actorder:
        order = _desc_order(dg + (damp * d_mean)[:, None])
    else:
        order = mx.broadcast_to(mx.arange(N, dtype=mx.uint32)[None], (E, N))
    Hp = _take_rows(_take_cols(Hd, order), order)
    mx.eval(Hp, order)
    del Hs, Hd
    Cu = CuInv = None
    done = mx.zeros((E,), dtype=mx.bool_)
    extra = 0.0
    for attempt in range(OUTPUT_FACTOR_ATTEMPTS):
        Ht = Hp if extra == 0.0 else Hp + eye[None] * (extra * d_mean)[:, None, None]
        Lr, Xr, ok = gpu_chol_inv(Ht[:, ::-1, ::-1], want_l=True)
        ok = ok & mx.all(mx.isfinite(Xr), axis=(1, 2))
        C, Ci = Lr[:, ::-1, ::-1], Xr[:, ::-1, ::-1]
        take = (ok & ~done)[:, None, None]
        Cu = C if Cu is None else mx.where(take, C, Cu)
        CuInv = Ci if CuInv is None else mx.where(take, Ci, CuInv)
        done = done | ok
        mx.eval(Cu, CuInv, done)
        if bool(mx.all(done).item()):
            break
        extra = damp * (10.0 ** attempt)
    if not bool(mx.all(done).item()):
        dsq = mx.sqrt(mx.maximum(mx.diagonal(Hp, axis1=1, axis2=2), 1e-30))
        fail = (~done)[:, None, None]
        Cu = mx.where(fail, eye[None] * dsq[:, None, :], Cu)
        CuInv = mx.where(fail, eye[None] / dsq[:, None, :], CuInv)
    Minv_t, Hrr, Hrr_inv = [], [], []
    for r0, r1 in blocks:
        Minv_t.append(mx.contiguous(CuInv[:, r0:r1, r0:r1].transpose(0, 2, 1)))  # inv(Cu_rr) = inv(Cu)_rr (triangular)
        h = mx.contiguous(Hp[:, r0:r1, r0:r1])
        X, _ok = gpu_chol_inv(h)
        Hrr.append(h)
        Hrr_inv.append(mx.matmul(X.transpose(0, 2, 1), X))
    mx.eval(*Minv_t, *Hrr, *Hrr_inv)
    return order, Hp, Cu, Minv_t, Hrr, Hrr_inv


def pack_lut_moe_yaqa_gpu(
    W_rot_3d: np.ndarray,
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
    log: Optional[Callable[[str], None]] = None,
    H_out_lowrank: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    timing: Optional[Dict[str, List[float]]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Round a bank [E, N, K] (H256-rotated) with per-expert input factors H_in, 256-block [E, K/256, 256, 256] or
    full [E, K, K], and output factors H_out [E, N, N], or H_out_lowrank = (U [E, N, r], lam [E, r], tail [E])
    meaning U (lam - tail) U^T + tail I (both None: GPTQ). Returns pack_lut_moe's layout (codes [E, N, K/2],
    selectors [E, N, U], scales [E, N, K/256] f32, decoded int8 [E, N, K]).

    timing (a dict): each phase is evaluated on its own and its seconds and matmul FLOPs added as name -> [s, flop]
    (a measurement run only: the extra syncs cost a little; the rounding is the same)."""
    _require_gpu()
    clock = [time.perf_counter()]

    def tick(name: str, arrs=(), flop: float = 0.0) -> None:
        if timing is None:
            return
        if arrs:
            mx.eval(*arrs)
        now = time.perf_counter()
        v = timing.setdefault(name, [0.0, 0.0])
        v[0] += now - clock[0]
        v[1] += flop
        clock[0] = now

    E, N, K = W_rot_3d.shape
    nb = K // 256
    n_sub = 256 // group_size
    lut_i8 = default_lut_for_group(group_size) if lut is None else np.asarray(lut, dtype=np.int8)
    if tuple(H_in.shape) not in ((E, nb, 256, 256), (E, K, K)):
        raise ValueError(f"H_in shape {list(H_in.shape)} must be [{E}, {nb}, 256, 256] or [{E}, {K}, {K}]")
    if H_out is None and H_out_lowrank is None:
        return pack_lut_moe_gpu(
            W_rot_3d, group_size=group_size, lut=lut_i8, passes=2, alphas=alphas, bf16_outer=bf16_outer,
            H_blocks=np.asarray(H_in), damp=damp, actorder=actorder, cd_iters=cd_iters,
        )
    if H_out is not None and H_out.shape != (E, N, N):
        raise ValueError(f"H_out shape {H_out.shape} must be ({E}, {N}, {N})")
    damp_out = damp if damp_out is None else damp_out

    fac = gpu_gptq_factors(np.asarray(H_in), group_size, 256, damp, actorder, nb, where="a YAQA input factor")
    tick("input factors (GPU)")
    blocks = [(r0, min(N, r0 + row_block)) for r0 in range(0, N, row_block)]
    if H_out is not None:
        H_dense = mx.array(np.ascontiguousarray(H_out, dtype=np.float32))
    else:
        Ul, laml, taill = (mx.array(np.ascontiguousarray(a, dtype=np.float32)) for a in H_out_lowrank)
        # U (lam - tail) U^T + tail I, yaqa.lowrank_full's matrix, batched
        H_dense = mx.matmul(Ul * (laml - taill[:, None])[:, None, :], Ul.transpose(0, 2, 1)) + \
            mx.eye(N, dtype=mx.float32)[None] * taill[:, None, None]
    order, H_O, Cu, Minv_t, H_rr_all, Hrr_inv = _output_factor_gpu(H_dense, damp_out, actorder, blocks)
    del H_dense
    if H_out_lowrank is not None:
        H_O = None  # the rank route never needs the dense factor past here
    tick("output factors (GPU)")
    W = _take_rows(mx.array(np.ascontiguousarray(W_rot_3d, dtype=np.float32)), order)
    D = mx.zeros((E, N, K), dtype=mx.float32)
    if H_out_lowrank is not None:  # H_O (damped, ordered) = Up diag(coef) Up^T + s I
        Up = _take_rows(Ul, order)
        coef = (laml - taill[:, None])[:, :, None]

    res = []  # per row block: (sc [E*g, nb], idx [E*g, K], m [E*g, groups], q [E*g, K])

    for bi, (r0, r1) in enumerate(blocks):
        g = r1 - r0
        T = W[:, r0:r1]
        if r0 > 0:
            # D's rows r0.. are still zero here, so all of Cu's column block against all of D is the sum over the
            # rows before r0, in buffers of one size for every block (no slab that grows with r0: job_memory)
            T = T + mx.matmul(Minv_t[bi], mx.matmul(Cu[:, :, r0:r1].transpose(0, 2, 1), D))
        tick("sweep: feedback matmuls", [T], 2.0 * E * g * N * K + 2.0 * E * g * g * K if r0 > 0 else 0.0)
        sc, idx, m, q = gpu_gptq_sweep(T.reshape(E * g, K), fac, lut_i8, group_size, 256, alphas, bf16_outer)
        D[:, r0:r1] = W[:, r0:r1] - _deq(q, sc, E, g, K)
        mx.eval(D, sc, idx, m, q)
        tick("sweep: GPTQ kernel")
        res.append([sc, idx, m, q])
    if log is not None:
        log(f"    sweep done ({len(blocks)} row blocks)")

    UtD = mx.matmul(Up.transpose(0, 2, 1), D) if H_out_lowrank is not None else None
    for _it in range(max(cd_iters, 1)):
        n_kept = 0
        for bi, (r0, r1) in enumerate(blocks):
            g = r1 - r0
            H_rr = H_rr_all[bi]
            D_r = D[:, r0:r1]
            off = offblock_coupling(D, r0, r1, mx.matmul, H=H_O,
                                    lowrank=(Up, coef, UtD) if H_out_lowrank is not None else None)
            HD = off + mx.matmul(H_rr, D_r)  # (H_O D)_r, for the keep test (a sum, no cancellation)
            tgt = W[:, r0:r1] + mx.matmul(Hrr_inv[bi], off)
            tick("refine: coupling matmuls", [HD, tgt],
                 (2.0 * E * g * (N - g) * K if H_out_lowrank is None else 0.0) + 4.0 * E * g * g * K)
            sc, idx, m, q = res[bi]
            sc2, idx2, m2, q2 = gpu_gptq_refine(
                tgt.reshape(E * g, K), fac, sc, idx, m, q, lut_i8, group_size, 256, bf16_outer, 1 if cd_iters > 0 else 0
            )
            D_new = W[:, r0:r1] - _deq(q2, sc2, E, g, K)
            dD = D_new - D_r
            X = 2.0 * HD + mx.matmul(H_rr, dD)
            XH = gpu_hmul(fac, X.reshape(E * g, K)).reshape(E, g, K)
            keep = mx.sum(XH * dD, axis=(1, 2)) < 0.0  # [E]
            k3 = keep[:, None, None]
            D[:, r0:r1] = mx.where(k3, D_new, D_r)
            if UtD is not None:
                UtD = UtD + mx.matmul(Up[:, r0:r1].transpose(0, 2, 1), mx.where(k3, dD, 0.0))
            res[bi] = [
                mx.where(k3, sc2.reshape(E, g, -1), sc.reshape(E, g, -1)).reshape(E * g, -1),
                mx.where(k3, idx2.reshape(E, g, -1), idx.reshape(E, g, -1)).reshape(E * g, -1),
                mx.where(k3, m2.reshape(E, g, -1), m.reshape(E, g, -1)).reshape(E * g, -1),
                mx.where(k3, q2.reshape(E, g, -1), q.reshape(E, g, -1)).reshape(E * g, -1),
            ]
            mx.eval(D, *res[bi], keep, *([UtD] if UtD is not None else []))
            n_kept += int(mx.sum(keep).item())
            tick("refine: CD kernel + keep test", (), 2.0 * E * g * g * K + 2.0 * E * g * K * 256)
        if log is not None:
            log(f"    refinement round {_it + 1}: {n_kept} of {E * len(blocks)} expert row blocks improved")

    # back to the source row order and packed, on the GPU
    inv = mx.argsort(order, axis=1).astype(mx.uint32)

    def gather(k: int):
        a = mx.concatenate([r[k].reshape(E, r1 - r0, -1) for r, (r0, r1) in zip(res, blocks)], axis=1)
        return _take_rows(a, inv).reshape(E * N, -1)

    sc_a, idx_a, m_a, q_a = gather(0), gather(1), gather(2), gather(3)
    bits = _lut_bits(lut_i8)
    packed_k = (K * bits) // 8
    c, mm, s, qq = _pack_outputs_on_gpu(idx_a, m_a, q_a, sc_a, E * N, K, group_size, 256, False,
                                         n_lut=lut_i8.shape[0], bits=bits)
    n_ms = mm.shape[0]
    mx.clear_cache()
    tick("pack (GPU)")
    return (
        np.ascontiguousarray(c.reshape(E, N, packed_k)),
        np.ascontiguousarray(mm.T.reshape(E, N, n_ms)),
        np.ascontiguousarray(s.T.reshape(E, N, nb), dtype=np.float32),
        np.ascontiguousarray(qq.reshape(E, N, K)),
    )
