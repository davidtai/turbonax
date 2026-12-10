"""YAQA (and GPTQ with per-expert 256-block factors) on the GPU: formats/yaqa.py's rounder, batched over one bank's
experts, on MLX Metal (an Apple silicon Mac with MLX).

The steps are the CPU rounder's (`pack_lut_yaqa` with a block-diagonal H_I), with the GPU pieces of gpu_lut.py:

- Input side: gpu_lut's GPTQ kernels on per-(expert, 256-block) factors (`gpu_gptq_factors`, `gpu_gptq_sweep`,
  `gpu_gptq_refine`), the same kernels `quantize_hint4l.py --gpu` uses for GPTQ. With no H_O, the whole bank is
  that GPTQ (`pack_lut_moe_gpu` with [E, K/256, 256, 256] factors).
- Output side: `yaqa.output_factor` per expert on the CPU in float64 (order, Cu, inv(Cu_rr)); the row blocks then run
  for all experts at once: target W_r + Cu_rr^-T Cu[:r, r]^T D_:r (batched matmuls), sweep, D_r = W_r - W_hat_r.
- Refinement: per row block, the shifted target W_r + H_rr^-1 sum_{a != r} H_ra D_a, one CD round (or the scale
  refit alone) on the GPU, kept per expert only where the two-sided loss falls. The off-block sum comes from one
  function, offblock_coupling, in residual form on both routes: the exact H_O's two off-block slabs, or with H_O in
  the store's form (rank-r eigenpairs and a flat tail) Up_r (lam - tail) (U^T D - Up_r^T D_r), with U^T D kept up to
  date (E N r K per round instead of E N^2 K).

Not bit-identical to the CPU rounder: the CPU runs in float64 and the GPU in float32, and LDLQ feeds every rounding
difference forward. Our GPU self-test compared the two on real-shape experts (codes, selectors, scales, proxy).
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .block_lut import _pack_tensors_from_assignments, default_lut_for_group
from .gpu_lut import _require_gpu, gpu_gptq_factors, gpu_gptq_refine, gpu_gptq_sweep, mx, pack_lut_moe_gpu
from .yaqa import GPTQ_ALPHAS, output_factor


def offblock_coupling(D, r0: int, r1: int, matmul, H=None, lowrank=None):
    """THE output-side shift's residual, the one function both GPU routes use: for rows
    r0:r1 of every expert, sum_{a != r} H_ra D_a, in residual form, never as (H D)_r - H_rr D_r (two large terms
    whose f32 difference inv(H_rr) amplifies).
    Exact route, H [E, N, N] (ordered, damped): H[:, r, :r0] D[:, :r0] + H[:, r, r1:] D[:, r1:].
    Rank route, lowrank = (Up [E, N, r], coef [E, r, 1], UtD [E, r, K]) with H = Up coef Up^T + s I: the s I part has
    no off-block term, and the rest is Up_r coef (U^T D - Up_r^T D_r), a difference in the r coefficients only.
    D [E, N, K]; matmul = mx.matmul or np.matmul (so the CPU tests run the same function)."""
    if lowrank is not None:
        Up, coef, UtD = lowrank
        Upr = Up[:, r0:r1]
        return matmul(Upr, coef * (UtD - matmul(Upr.transpose(0, 2, 1), D[:, r0:r1])))
    N = H.shape[-1]
    out = None
    if r0 > 0:
        out = matmul(H[:, r0:r1, :r0], D[:, :r0])
    if r1 < N:
        t = matmul(H[:, r0:r1, r1:], D[:, r1:])
        out = t if out is None else out + t
    if out is None:  # one block: nothing off it
        out = 0.0 * D[:, r0:r1]
    return out


def _deq(q, sc, E: int, g: int, K: int):
    nb = K // 256
    return (q.astype(mx.float32).reshape(E, g, nb, 256) * sc.reshape(E, g, nb)[..., None]).reshape(E, g, K)


def pack_lut_moe_yaqa_gpu(
    W_rot_3d: np.ndarray,
    H_in_blocks: np.ndarray,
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
    factor_workers: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Round a bank [E, N, K] (H256-rotated) with per-expert input factors H_in_blocks [E, K/256, 256, 256] and output
    factors H_out [E, N, N], or H_out_lowrank = (U [E, N, r], lam [E, r], tail [E]) meaning U (lam - tail) U^T + tail I
    (both None: GPTQ). Returns pack_lut_moe's layout (codes [E, N, K/2], selectors [E, N, U], scales [E, N, K/256]
    f32, decoded int8 [E, N, K]).

    timing (a dict): each phase is evaluated on its own and its seconds and matmul FLOPs added as name -> [s, flop]
    (a measurement run only: the extra syncs cost a little; the rounding is the same).

    factor_workers: CPU threads for the float64 factors, per expert (output) and per (expert, block) (input)
    (default: min(16, cores); 1 = serial).
    Each expert's factor is the same computation on its own slice, so the result does not depend on it."""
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
    if H_in_blocks.shape != (E, nb, 256, 256):
        raise ValueError(f"H_in_blocks shape {H_in_blocks.shape} must be ({E}, {nb}, 256, 256)")
    if H_out is None and H_out_lowrank is not None:
        from .yaqa import lowrank_full

        Ul, laml, taill = H_out_lowrank
        dense = lambda e: lowrank_full(Ul[e], laml[e], float(taill[e]))  # noqa: E731
    elif H_out is not None:
        dense = lambda e: np.asarray(H_out[e], dtype=np.float64)  # noqa: E731
    else:
        return pack_lut_moe_gpu(
            W_rot_3d, group_size=group_size, lut=lut_i8, passes=2, alphas=alphas, bf16_outer=bf16_outer,
            H_blocks=np.asarray(H_in_blocks), damp=damp, actorder=actorder, cd_iters=cd_iters,
        )
    if H_out is not None and H_out.shape != (E, N, N):
        raise ValueError(f"H_out shape {H_out.shape} must be ({E}, {N}, {N})")
    damp_out = damp if damp_out is None else damp_out

    fac = gpu_gptq_factors(np.asarray(H_in_blocks), group_size, 256, damp, actorder, nb, workers=factor_workers)
    tick("input factors", [v for v in fac.values() if isinstance(v, mx.array)])
    h_work = fac["h_work"].reshape(E, nb, 256, 256)  # damped H_I blocks, f32
    # Per expert, only what the row blocks use, in f32 as it is made (the f64 factor is dropped at once): order, Cu,
    # inv(Cu_rr)^T, H_rr, inv(H_rr), and the dense damped H_O only on the dense route.
    blocks = [(r0, min(N, r0 + row_block)) for r0 in range(0, N, row_block)]
    order = np.zeros((E, N), dtype=np.int64)
    Cu_np = np.zeros((E, N, N), dtype=np.float32)
    H_np = np.zeros((E, N, N), dtype=np.float32) if H_out_lowrank is None else None
    Minv_np = [np.zeros((E, r1 - r0, r1 - r0), dtype=np.float32) for r0, r1 in blocks]
    Hrr_np = [np.zeros((E, r1 - r0, r1 - r0), dtype=np.float32) for r0, r1 in blocks]
    Hrr_inv_np = [np.zeros((E, r1 - r0, r1 - r0), dtype=np.float32) for r0, r1 in blocks]

    def one_factor(e: int) -> None:  # writes expert e's slices only (LAPACK and the copies release the GIL)
        He = dense(e)
        o = output_factor(He, damp_out, actorder, row_block)
        del He
        order[e], Cu_np[e] = o["order"], o["Cu"]
        if H_np is not None:
            H_np[e] = o["H"]
        for bi, (r0, r1) in enumerate(blocks):
            Minv_np[bi][e] = o["Minv"][bi].T
            Hrr_np[bi][e] = o["H"][r0:r1, r0:r1]
            Hrr_inv_np[bi][e] = np.linalg.inv(o["H"][r0:r1, r0:r1])

    nw = factor_workers if factor_workers is not None else min(16, os.cpu_count() or 1)
    if nw <= 1:
        for e in range(E):
            one_factor(e)
    else:
        with ThreadPoolExecutor(max_workers=nw) as ex:
            list(ex.map(one_factor, range(E)))
    Cu = mx.array(Cu_np)
    H_O = mx.array(H_np) if H_np is not None else None
    Minv_t = [mx.array(a) for a in Minv_np]
    Hrr_inv = [mx.array(a) for a in Hrr_inv_np]
    H_rr_all = [mx.array(a) for a in Hrr_np]
    tick("output factors (CPU f64)")
    Cu_np = H_np = Minv_np = Hrr_np = Hrr_inv_np = None  # freed (the GPU copies are made)
    W = mx.array(np.take_along_axis(np.asarray(W_rot_3d, dtype=np.float32), order[:, :, None], axis=1))
    D = mx.zeros((E, N, K), dtype=mx.float32)
    if H_out_lowrank is not None:  # H_O (damped, ordered) = Up diag(coef) Up^T + s I
        Up = mx.array(np.take_along_axis(np.asarray(Ul, dtype=np.float32), order[:, :, None], axis=1))
        coef = mx.array((np.asarray(laml, dtype=np.float32) - np.asarray(taill, dtype=np.float32)[:, None]))[:, :, None]

    res = []  # per row block: (sc [E*g, nb], idx [E*g, K], m [E*g, groups], q [E*g, K])

    for bi, (r0, r1) in enumerate(blocks):
        g = r1 - r0
        T = W[:, r0:r1]
        if r0 > 0:
            T = T + mx.matmul(Minv_t[bi], mx.matmul(Cu[:, :r0, r0:r1].transpose(0, 2, 1), D[:, :r0]))
        tick("sweep: feedback matmuls", [T], 2.0 * E * g * r0 * K + 2.0 * E * g * g * K if r0 > 0 else 0.0)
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
            XH = mx.matmul(X.reshape(E, g, nb, 256).transpose(0, 2, 1, 3), h_work).transpose(0, 2, 1, 3).reshape(E, g, K)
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

    def gather(k: int, width: int, dtype) -> np.ndarray:
        a = np.concatenate([np.array(r[k]).reshape(E, r1 - r0, width) for r, (r0, r1) in zip(res, blocks)], axis=1)
        inv = np.argsort(order, axis=1)
        return np.ascontiguousarray(np.take_along_axis(a, inv[:, :, None], axis=1), dtype=dtype)

    sc_a = gather(0, nb, np.float64)
    idx_a = gather(1, K, np.uint8)
    m_a = gather(2, nb * n_sub, np.uint8)
    q_a = gather(3, K, np.int8)
    out = [[], [], [], []]
    for e in range(E):
        c, mm, s, qq = _pack_tensors_from_assignments(
            idx_a[e].reshape(N, nb, n_sub, group_size), m_a[e].reshape(N, nb, n_sub), sc_a[e], q_a[e], N, K,
            group_size, bf16_outer=bf16_outer, n_lut=lut_i8.shape[0],
        )
        out[0].append(c)
        out[1].append(mm.T)
        out[2].append(s.T)
        out[3].append(qq)
    mx.clear_cache()
    tick("pack (CPU)")
    return (
        np.ascontiguousarray(np.stack(out[0])),
        np.ascontiguousarray(np.stack(out[1])),
        np.ascontiguousarray(np.stack(out[2]), dtype=np.float32),
        np.ascontiguousarray(np.stack(out[3])),
    )
