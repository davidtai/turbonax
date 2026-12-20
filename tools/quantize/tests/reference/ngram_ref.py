"""The PLE n-gram table's rounding in numpy: the reference for its GPU path (quantize_ple_ngram.gptq_rows_gpu,
through formats.gpu_lut.round_tensor). Moved here unchanged from quantize_ple_ngram.py (2026-12-20)."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from formats.block_lm16 import LM16_SIGMA_SCALE
from formats.common import bf16_round
from quantize_ple_ngram import DAMP, GROUP, NGRP, ROW, RTN_ALPHAS, Fmt
from tests.reference.rounders import _gptq_prepare_full, _ldlq_lut_sweep


def _assign(b: np.ndarray, h: np.ndarray, scale: np.ndarray, fmt: Fmt):
    """Nearest level per value and the h-weighted best table row per group, then the h-weighted least-squares scale.
    b [R, 8, 16] f32, h [1, 8, 16] f32, scale [R, 1, 1] f32 -> (q levels f32 [R, 8, 16], sel u8 [R, 8], s [R, 1, 1])."""
    bn = b / scale
    best_e = np.full(b.shape[:2], np.inf, dtype=np.float32)
    best_m = np.zeros(b.shape[:2], dtype=np.uint8)
    if fmt.sym:
        a = np.abs(bn)
        key = np.clip(np.ceil(a * np.float32(2.0)) - np.float32(1.0), 0, 255).astype(np.uint8)
        for m in range(fmt.lut.shape[0]):
            d = a - fmt.pos_q[m][key]
            e = np.einsum("rgk,rgk->rg", d * h, d)
            better = e < best_e
            best_e = np.where(better, e, best_e)
            best_m = np.where(better, np.uint8(m), best_m)
        qpos = fmt.pos_q[best_m[:, :, None], key]
        q = np.where(bn <= 0, -qpos, qpos).astype(np.float32)
    else:
        kbin = np.clip(np.floor((bn + np.float32(128.0)) * np.float32(2.0)), 0, 511).astype(np.intp)
        for m in range(fmt.lut.shape[0]):
            d = bn - fmt.near_q32[m][kbin]
            e = np.einsum("rgk,rgk->rg", d * h, d)
            better = e < best_e
            best_e = np.where(better, e, best_e)
            best_m = np.where(better, np.uint8(m), best_m)
        q = fmt.near_q32[best_m[:, :, None].astype(np.intp), kbin]
    num = np.sum(h * b * q, axis=(1, 2), dtype=np.float64)
    den = np.maximum(np.sum(h * q * q, axis=(1, 2), dtype=np.float64), 1e-20)
    s = np.maximum(num / den, 1e-20).astype(np.float32).reshape(-1, 1, 1)
    return q, best_m, s


def _start_scale(b: np.ndarray) -> np.ndarray:
    rms = np.sqrt(np.mean(b * b, axis=2))
    return (np.maximum(np.max(rms, axis=1), np.float32(1e-20)) * np.float32(LM16_SIGMA_SCALE)).reshape(-1, 1, 1)


def _scale_search(b: np.ndarray, h: np.ndarray, alphas, fmt: Fmt) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two assign passes per start multiple; keep each row's least h-weighted error. Returns (q, sel, s)."""
    s0 = _start_scale(b)
    best = None
    for alpha in alphas:
        q, m, s = _assign(b, h, s0 * np.float32(alpha), fmt)
        q, m, s = _assign(b, h, s, fmt)
        err = np.sum(h * (b - q * s) ** 2, axis=(1, 2), dtype=np.float64)
        if best is None:
            best = [q, m, s, err]
        else:
            w = err < best[3]
            best[0] = np.where(w[:, None, None], q, best[0])
            best[1] = np.where(w[:, None], m, best[1])
            best[2] = np.where(w[:, None, None], s, best[2])
            best[3] = np.where(w, err, best[3])
    return best[0], best[1], best[2]


def rtn_rows(w: np.ndarray, fmt: Fmt) -> np.ndarray:
    """Round to nearest (quantize_hint4l.py's RTN settings on one 128-value block): decoded bf16 bits [R, 128]."""
    r = w.shape[0]
    b = np.asarray(w, dtype=np.float32).reshape(r, NGRP, GROUP)
    q, _m, s = _scale_search(b, np.ones((1, NGRP, GROUP), np.float32), RTN_ALPHAS, fmt)
    v = (s.reshape(r, 1).astype(np.float32) * q.reshape(r, ROW)).astype(np.float32)
    return (bf16_round(v).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


class HeadFactor:
    """GPTQ's step on G_h: symmetrise, damp, order 16-value groups by mean diagonal (act-order), factor."""

    def __init__(self, gram: np.ndarray):
        self.G = np.asarray(gram, dtype=np.float64)
        self.H, self.sb_order, self.col_perm, self.L, self.obs_w, self.h_diag = _gptq_prepare_full(
            self.G, DAMP, True, GROUP)


def gptq_rows(w: np.ndarray, f: HeadFactor, fmt: Fmt) -> np.ndarray:
    """GPTQ/LDLQ on one head's rows w [R, 128] -> packed rows [R, 72] u8.

    Start scale: the diag(H)-weighted search of pack_lut_gptq_b256f. Sweep: the shared _ldlq_lut_sweep with one
    128-value block per row. Then the closed-form scale s = q^T H w / q^T H q, kept where it lowers d^T H d."""
    r = w.shape[0]
    w64 = np.asarray(w, dtype=np.float64)
    b = w64.astype(np.float32).reshape(r, NGRP, GROUP)
    _q, _m, s0 = _scale_search(b, f.h_diag.astype(np.float32).reshape(1, NGRP, GROUP), fmt.alphas, fmt)
    scales = s0.reshape(r, 1).astype(np.float64)
    all_idx = np.empty((r, 1, NGRP, GROUP), dtype=np.uint8)
    all_m = np.empty((r, 1, NGRP), dtype=np.uint8)
    all_q = np.empty((r, 1, NGRP, GROUP), dtype=np.int8)
    wg = np.array(w64[:, f.col_perm], dtype=np.float64, copy=True)
    _ldlq_lut_sweep(wg, f.L, f.obs_w, f.sb_order, scales, fmt.lut, fmt.lut_f, GROUP, all_idx, all_m, all_q, block_size=ROW,
                    near_q=None if fmt.sym else fmt.near_q)
    q = all_q.reshape(r, ROW).astype(np.float64)
    qh = q @ f.H
    qhw = np.einsum("rk,rk->r", qh, w64)
    qhq = np.maximum(np.einsum("rk,rk->r", qh, q), 1e-20)
    s_old = scales[:, 0]
    s_fit = qhw / qhq

    def obj(s):
        return s * s * qhq - 2.0 * s * qhw  # d^T H d minus the constant w^T H w

    use = (s_fit > 1e-20) & np.isfinite(s_fit) & (obj(s_fit) < obj(s_old))
    s_new = np.where(use, s_fit, s_old).astype(np.float32)
    return fmt.pack(all_idx.reshape(r, ROW), all_m.reshape(r, NGRP), s_new)
