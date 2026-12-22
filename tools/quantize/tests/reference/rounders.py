"""HINT4 and HINT8 rounding in numpy (float64 sweeps): the reference for the GPU rounders of formats/gpu_lut.py.

Moved here unchanged from formats/block_lut.py and quantize_hint4l.py (2026-12-20): GPTQ/LDLQ and RTN for HINT4L/M/XL,
L4G8 and L4G16B, the coordinate descent and the scale refit, HINT8's F quantizer and GPTQ, and the f32 H256 rotation.
The shared pieces (the tables, the factor _ldlq_factor, pack and unpack) stay in formats/block_lut.py."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from formats.block_lm16 import LM16_SIGMA_SCALE
from formats.block_lut import (
    HINT4_G16B_BIASES,
    HINT4_LUT_G16B,
    _get_g16b_tables,
    _get_sym_pos_tables,
    _ldlq_factor,
    _pack_g16b_from_assignments,
    _pack_tensors_from_assignments,
    default_lut_for_group,
    HINT8_GPTQ_CHUNK,
)
from formats.common import bf16_round, splitmix64_signs

MAX_I8 = np.float32(127.0)


_F32_INV16 = np.float32(1.0 / 16.0)


_SIGN_F32_CACHE: dict[int, np.ndarray] = {}


def rotate_h256_f32(w_f32: np.ndarray) -> np.ndarray:
    """Bit-identical IEEE f32 radix-2 FWHT (H=256) matching TurboNAX's H256 rotation."""
    rows, K = w_f32.shape
    if K % 256 != 0:
        raise ValueError(f"K={K} must be a multiple of 256 for rotate_h256_f32")
    if K not in _SIGN_F32_CACHE:
        _SIGN_F32_CACHE[K] = splitmix64_signs(K).astype(np.float32)
    nb = K // 256
    v = (np.asarray(w_f32, dtype=np.float32) * _SIGN_F32_CACHE[K]).reshape(rows, nb, 256)
    for stage in range(8):
        bit = 1 << stage
        pairs = 256 // (2 * bit)
        vr = v.reshape(rows, nb, pairs, 2, bit)
        p = vr[..., 0, :]
        r = vr[..., 1, :]
        v = np.stack((p + r, p - r), axis=-2).reshape(rows, nb, 256)
    return (v * _F32_INV16).reshape(rows, K)


def pack_lut_b256f(
    W_rot: np.ndarray,
    group_size: int = 16,
    lut: Optional[np.ndarray] = None,
    passes: int = 1,
    bf16_outer: bool = False,
    alphas: Tuple[float, ...] = (1.0,),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Quantize and pack H256-rotated weights into HINT4L or HINT4M (L4G{16,32}-H256-B256F).

    Args:
        W_rot: [N, K] rotated weights (K % 256 == 0).
        group_size: 16 (HINT4L, 4.375 bpw) or 32 (HINT4M, 4.250 bpw).
        lut: optional [16, 16] int8 table; defaults to HINT4_LUT_G16/G32.
        passes: 1 (fast) or 2 (re-assign with refined scale).
        bf16_outer: if True, round outer [K//256, N] scales to RNE BF16 (stored as f32).
        alphas: initial scale multipliers to search per 256-block (e.g. (0.90, 1.0, 1.10)).

    Returns:
        codes:   [N, K // 2] uint8 (low nibble = even col, high nibble = odd col)
        mscales: [K // 256, N] uint64 (g=16, 16x4b) or uint32 (g=32, 8x4b) block-major
        scales:  [K // 256, N] float32 block-major outer scales
        q_i8:    [N, K] int8 decoded values in [-127, 127]
    """
    rows, K = W_rot.shape
    if K % 256 != 0:
        raise ValueError(f"K={K} must be a multiple of 256")
    if group_size not in (8, 16, 32):
        raise ValueError(f"group_size={group_size} must be 8, 16, or 32")

    lut_i8 = default_lut_for_group(group_size) if lut is None else np.asarray(lut, dtype=np.int8)
    if lut_i8.shape != (16, 16):
        raise ValueError(f"lut shape {lut_i8.shape} must be (16, 16)")

    n_blk = K // 256
    n_sub = 256 // group_size
    B = rows * n_blk

    is_sym_pos = bool(
        np.all(lut_i8[:, 8:] > 0)
        and np.all(lut_i8[:, :8] == -lut_i8[:, 15:7:-1])
        and np.all(np.diff(lut_i8[:, 8:].astype(np.int16), axis=1) > 0)
    )

    if is_sym_pos:
        lut_pos_idx, lut_pos_q = _get_sym_pos_tables(lut_i8)
        b_f32 = np.asarray(W_rot, dtype=np.float32).reshape(B, n_sub, group_size)
        sub_rms = np.sqrt(np.mean(b_f32 * b_f32, axis=2))  # [B, n_sub]
        max_sub_rms = np.maximum(np.max(sub_rms, axis=1, keepdims=True), np.float32(1e-20))[:, :, None]
        s0_base = max_sub_rms * np.float32(LM16_SIGMA_SCALE)  # [B, 1, 1] f32

        def _assign_fast(scale: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            best_m = np.zeros((B, n_sub), dtype=np.uint8)
            best_e = np.full((B, n_sub), np.float32(np.inf), dtype=np.float32)
            inv_s = np.float32(1.0) / np.asarray(scale, dtype=np.float32)
            bn = b_f32 * inv_s
            abs_bn = np.abs(bn)
            key = np.clip(
                np.ceil(abs_bn * np.float32(2.0)) - np.float32(1.0), np.float32(0.0), np.float32(255.0)
            ).astype(np.uint8)
            for m in range(16):
                diff = abs_bn - lut_pos_q[m][key]
                e = np.einsum("ijk,ijk->ij", diff, diff)
                mask = e < best_e
                best_e = np.where(mask, e, best_e)
                best_m = np.where(mask, np.uint8(m), best_m)
            pos_idx = lut_pos_idx[best_m[:, :, None], key]
            best_idx = np.where(bn <= np.float32(0.0), np.uint8(7) - pos_idx, np.uint8(8) + pos_idx)
            best_q = lut_i8[best_m[:, :, None], best_idx]
            qf = best_q.astype(np.float32)
            num = np.sum(b_f32 * qf, axis=(1, 2), dtype=np.float64).reshape(B, 1, 1)
            den = np.maximum(np.sum(qf * qf, axis=(1, 2), dtype=np.float64).reshape(B, 1, 1), 1e-20)
            s_opt = np.maximum(num / den, 1e-20)
            return best_idx, best_m, best_q, s_opt

        best_idx_all: Optional[np.ndarray] = None
        best_m_all: Optional[np.ndarray] = None
        best_q_all: Optional[np.ndarray] = None
        best_s_all: Optional[np.ndarray] = None
        best_tot_err = np.full((B, 1, 1), np.inf, dtype=np.float64)

        for alpha in alphas:
            idx_a, m_a, q_a, s_a = _assign_fast(s0_base * np.float32(alpha))
            if passes >= 2:
                idx_a, m_a, q_a, s_a = _assign_fast(s_a)
            if len(alphas) == 1:
                best_idx_all, best_m_all, best_q_all, best_s_all = idx_a, m_a, q_a, s_a
                break
            err_a = np.sum(
                (b_f32 - q_a.astype(np.float32) * s_a.astype(np.float32)) ** 2, axis=(1, 2), dtype=np.float64
            ).reshape(B, 1, 1)
            better = err_a < best_tot_err
            best_tot_err = np.where(better, err_a, best_tot_err)
            if best_idx_all is None:
                best_idx_all, best_m_all, best_q_all, best_s_all = idx_a, m_a, q_a, s_a
            else:
                b_sub = better[:, :, 0]
                best_idx_all = np.where(better, idx_a, best_idx_all)
                best_m_all = np.where(b_sub, m_a, best_m_all)
                best_q_all = np.where(better, q_a, best_q_all)
                best_s_all = np.where(better, s_a, best_s_all)

        assert best_idx_all is not None and best_m_all is not None and best_q_all is not None and best_s_all is not None
        return _pack_tensors_from_assignments(
            best_idx_all, best_m_all, best_s_all, best_q_all, rows, K, group_size, bf16_outer
        )

    lut_f = lut_i8.astype(np.float64)
    b = np.asarray(W_rot, dtype=np.float64).reshape(B, n_sub, group_size)

    sub_rms = np.sqrt(np.mean(b * b, axis=2))  # [B, n_sub]
    max_sub_rms = np.maximum(np.max(sub_rms, axis=1, keepdims=True), 1e-20)[:, :, None]
    s0_base = max_sub_rms * LM16_SIGMA_SCALE  # [B, 1, 1]

    def _assign(scale: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        best_idx = np.zeros((B, n_sub, group_size), dtype=np.uint8)
        best_m = np.zeros((B, n_sub), dtype=np.uint8)
        best_q = np.zeros((B, n_sub, group_size), dtype=np.int8)
        best_e = np.full((B, n_sub, 1), np.inf, dtype=np.float64)
        bn = b / scale
        for m in range(16):
            cb_i8 = lut_i8[m]
            cb = lut_f[m]
            idx_m = np.argmin(np.abs(bn[..., None] - cb), axis=-1)
            qt_f = cb[idx_m]
            e = np.sum((b - qt_f * scale) ** 2, axis=2, keepdims=True)
            mask = e < best_e
            best_e = np.where(mask, e, best_e)
            mask_full = np.broadcast_to(mask, b.shape)
            best_q = np.where(mask_full, cb_i8[idx_m], best_q)
            best_idx = np.where(mask_full, idx_m.astype(np.uint8), best_idx)
            best_m = np.where(mask[:, :, 0], np.uint8(m), best_m)
        qf = best_q.astype(np.float64)
        num = np.sum(b * qf, axis=(1, 2), keepdims=True)
        den = np.maximum(np.sum(qf * qf, axis=(1, 2), keepdims=True), 1e-20)
        s_opt = np.maximum(num / den, 1e-20)
        return best_idx, best_m, best_q, s_opt

    best_idx_all = None
    best_m_all = None
    best_q_all = None
    best_s_all = None
    best_tot_err = np.full((B, 1, 1), np.inf, dtype=np.float64)

    for alpha in alphas:
        idx_a, m_a, q_a, s_a = _assign(s0_base * alpha)
        if passes >= 2:
            idx_a, m_a, q_a, s_a = _assign(s_a)
        if len(alphas) == 1:
            best_idx_all, best_m_all, best_q_all, best_s_all = idx_a, m_a, q_a, s_a
            break
        err_a = np.sum((b - q_a.astype(np.float64) * s_a) ** 2, axis=(1, 2), keepdims=True)
        better = err_a < best_tot_err
        best_tot_err = np.where(better, err_a, best_tot_err)
        if best_idx_all is None:
            best_idx_all, best_m_all, best_q_all, best_s_all = idx_a, m_a, q_a, s_a
        else:
            b_sub = better[:, :, 0]
            best_idx_all = np.where(better, idx_a, best_idx_all)
            best_m_all = np.where(b_sub, m_a, best_m_all)
            best_q_all = np.where(better, q_a, best_q_all)
            best_s_all = np.where(better, s_a, best_s_all)

    assert best_idx_all is not None and best_m_all is not None and best_q_all is not None and best_s_all is not None
    return _pack_tensors_from_assignments(
        best_idx_all, best_m_all, best_s_all, best_q_all, rows, K, group_size, bf16_outer
    )


def _init_scales_h_weighted(
    W_rot: np.ndarray,
    h_diag: np.ndarray,
    group_size: int,
    lut_i8: np.ndarray,
    bf16_outer: bool = False,
    alphas: Tuple[float, ...] = (0.82, 0.88, 0.94, 1.00, 1.06, 1.12),
) -> np.ndarray:
    """Select per-256-block outer scales minimizing diag(H)-weighted quantization MSE."""
    rows, K = W_rot.shape
    n_blk = K // 256
    n_sub = 256 // group_size
    B = rows * n_blk
    b_f64 = np.asarray(W_rot, dtype=np.float64).reshape(B, n_sub, group_size)
    h_sub = np.broadcast_to(
        np.maximum(np.asarray(h_diag, dtype=np.float64), 1e-12).reshape(n_blk, n_sub, group_size)[None, ...],
        (rows, n_blk, n_sub, group_size),
    ).reshape(B, n_sub, group_size)

    sub_rms = np.sqrt(np.mean(b_f64 * b_f64, axis=2))
    max_sub_rms = np.maximum(np.max(sub_rms, axis=1, keepdims=True), 1e-20)[:, :, None]
    s0_base = max_sub_rms * LM16_SIGMA_SCALE
    lut_f = lut_i8.astype(np.float64)

    def _assign_hw(scale: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        best_q = np.zeros((B, n_sub, group_size), dtype=np.float64)
        best_e = np.full((B, n_sub), np.inf, dtype=np.float64)
        bn = b_f64 / scale
        for mi in range(lut_f.shape[0]):
            cb = lut_f[mi]
            idx_m = np.argmin(np.abs(bn[..., None] - cb), axis=-1)
            qt = cb[idx_m]
            diff = b_f64 - qt * scale
            e = np.sum((diff * diff) * h_sub, axis=2)
            mask = e < best_e
            best_e = np.where(mask, e, best_e)
            best_q = np.where(mask[:, :, None], qt, best_q)
        num = np.sum(h_sub * b_f64 * best_q, axis=(1, 2), keepdims=True)
        den = np.maximum(np.sum(h_sub * best_q * best_q, axis=(1, 2), keepdims=True), 1e-20)
        s_opt = np.maximum(num / den, 1e-20)
        if bf16_outer:
            s_opt = bf16_round(s_opt.reshape(-1)).astype(np.float64).reshape(B, 1, 1)
        return best_q, s_opt

    best_s = s0_base.copy()
    best_err = np.full((B, 1, 1), np.inf, dtype=np.float64)
    for alpha in alphas:
        q_a, s_a = _assign_hw(s0_base * alpha)
        q_a, s_a = _assign_hw(s_a)
        err_a = np.sum(((b_f64 - q_a * s_a) ** 2) * h_sub, axis=(1, 2), keepdims=True)
        better = err_a < best_err
        best_err = np.where(better, err_a, best_err)
        best_s = np.where(better, s_a, best_s)
    return best_s.reshape(rows, n_blk)


def _compute_hessian_residual(W_orig: np.ndarray, W_hat: np.ndarray, H_src: np.ndarray) -> np.ndarray:
    """Compute R = (W_orig - W_hat) @ H for either full [K, K] or block-diag [n_blk, 256, 256] Hessian."""
    d = W_orig - W_hat
    if H_src.ndim == 2:
        return d @ H_src
    rows, K = W_orig.shape
    n_blk = K // 256
    return np.einsum("rgk,gkj->rgj", d.reshape(rows, n_blk, 256), H_src).reshape(rows, K)


def _refit_outer_scales_h(
    W_orig: np.ndarray,
    q_i8: np.ndarray,
    H_src: np.ndarray,
    prev_scales: np.ndarray,
    bf16_outer: bool = False,
) -> np.ndarray:
    """Exact closed-form Hessian-optimal per-256-block outer scale solve A @ s = b."""
    rows, K = W_orig.shape
    n_blk = K // 256
    Qf = q_i8.astype(np.float64)
    if H_src.ndim == 3:
        out_s = prev_scales.copy()
        for g in range(n_blk):
            c0, c1 = g * 256, (g + 1) * 256
            qg = Qf[:, c0:c1]
            wg = W_orig[:, c0:c1]
            qh = qg @ H_src[g]
            num = np.einsum("ij,ij->i", qh, wg)
            den = np.einsum("ij,ij->i", qh, qg)
            valid = den > 1e-20
            raw_s = num / np.maximum(den, 1e-20)
            ok = valid & np.isfinite(raw_s) & (raw_s > 1e-20)
            clamped = np.clip(raw_s, 0.5 * prev_scales[:, g], 2.0 * prev_scales[:, g])
            out_s[:, g] = np.where(ok, clamped, prev_scales[:, g])
    else:
        Qr = Qf.reshape(rows, n_blk, 256)
        HW = (W_orig @ H_src).reshape(rows, n_blk, 256)
        b_vec = np.einsum("rgk,rgk->rg", Qr, HW)
        A_mat = np.empty((rows, n_blk, n_blk), dtype=np.float64)
        for g2 in range(n_blk):
            qg2h = (Qr[:, g2, :] @ H_src[g2 * 256 : (g2 + 1) * 256, :]).reshape(rows, n_blk, 256)
            A_mat[:, :, g2] = np.einsum("rgk,rgk->rg", Qr, qg2h)
        diag_a = np.maximum(np.mean(np.diagonal(A_mat, axis1=1, axis2=2), axis=1), 1e-20)
        A_reg = A_mat + (1e-8 * diag_a)[:, None, None] * np.eye(n_blk, dtype=np.float64)[None, :, :]
        try:
            sol = np.linalg.solve(A_reg, b_vec[..., None])[..., 0]
        except np.linalg.LinAlgError:
            sol = prev_scales.copy()
        ok = np.isfinite(sol) & (sol > 1e-20)
        clamped = np.clip(sol, 0.5 * prev_scales, 2.0 * prev_scales)
        out_s = np.where(ok, clamped, prev_scales)

    if bf16_outer:
        out_s = bf16_round(out_s.reshape(-1)).astype(np.float64).reshape(rows, n_blk)
    return out_s


def _cd_refine_lut(
    W_orig: np.ndarray,
    all_idx: np.ndarray,
    all_m: np.ndarray,
    all_q: np.ndarray,
    scales_f: np.ndarray,
    H_src: np.ndarray,
    group_size: int,
    lut_i8: np.ndarray,
    cd_iters: int = 2,
    bf16_outer: bool = False,
) -> np.ndarray:
    """Monotonic coordinate-descent refinement over LUT codes, sub-block rows, and outer scales."""
    if cd_iters <= 0:
        return scales_f
    rows, K = W_orig.shape
    n_blk = K // 256
    n_sub = 256 // group_size
    tot_sb = n_blk * n_sub
    lut_f = lut_i8.astype(np.float64)
    row_arange = np.arange(rows)

    if H_src.ndim == 3:
        H_diag = np.concatenate([np.diag(H_src[g]) for g in range(n_blk)])
    else:
        H_diag = np.diag(H_src)
    H_diag = np.maximum(H_diag, 1e-12)
    sb_order = np.argsort(-H_diag.reshape(tot_sb, group_size).mean(axis=1), kind="mergesort")

    def _current_what() -> np.ndarray:
        return (all_q.astype(np.float64).reshape(rows, n_blk, 256) * scales_f[:, :, None]).reshape(rows, K)

    for _it in range(cd_iters):
        W_hat = _current_what()
        R = _compute_hessian_residual(W_orig, W_hat, H_src)

        for sb in sb_order:
            g = int(sb) // n_sub
            loc_sb = int(sb) % n_sub
            c0 = int(sb) * group_size
            c1 = c0 + group_size
            sg = scales_f[:, g]  # [N]
            inv_sg = 1.0 / np.maximum(sg, 1e-20)

            Hg_row = H_src[g] if H_src.ndim == 3 else None
            Hc = H_src[c0:c1, c0:c1] if H_src.ndim == 2 else Hg_row[loc_sb * group_size : (loc_sb + 1) * group_size, loc_sb * group_size : (loc_sb + 1) * group_size]
            W_sub_init = W_hat[:, c0:c1].copy()
            R_sub = R[:, c0:c1].copy()

            # 1) Joint sub-block row m* check against current quadratic loss.
            w_tgt = W_sub_init + R_sub / H_diag[c0:c1][None, :]
            wt_n = w_tgt * inv_sg[:, None]
            best_mi = all_m[:, g, loc_sb].copy()
            best_idx_cand = all_idx[:, g, loc_sb, :].copy()
            best_q_cand = all_q[:, g, loc_sb, :].copy()
            best_dl = np.zeros(rows, dtype=np.float64)
            for mi in range(lut_f.shape[0]):
                cb = lut_f[mi]
                idx_m = np.argmin(np.abs(wt_n[..., None] - cb), axis=-1)
                q_m = lut_i8[mi][idx_m]
                w_m = q_m.astype(np.float64) * sg[:, None]
                dW = w_m - W_sub_init
                dl = np.einsum("ij,ij->i", dW @ Hc, dW) - 2.0 * np.einsum("ij,ij->i", R_sub, dW)
                better = dl < best_dl - 1e-12
                if np.any(better):
                    best_dl = np.where(better, dl, best_dl)
                    best_mi = np.where(better, np.uint8(mi), best_mi)
                    best_idx_cand = np.where(better[:, None], idx_m.astype(np.uint8), best_idx_cand)
                    best_q_cand = np.where(better[:, None], q_m, best_q_cand)

            changed = best_dl < -1e-12
            if np.any(changed):
                all_m[:, g, loc_sb] = best_mi
                all_idx[:, g, loc_sb, :] = best_idx_cand
                all_q[:, g, loc_sb, :] = best_q_cand
                w_new_sub = best_q_cand.astype(np.float64) * sg[:, None]
                dW_m = w_new_sub - W_sub_init
                W_hat[:, c0:c1] = w_new_sub
                R_sub -= dW_m @ Hc

            # 2) Column-by-column exact CD inside the sub-block.
            cur_m = all_m[:, g, loc_sb]
            cb_rows_f = lut_f[cur_m]
            cb_rows_i8 = lut_i8[cur_m]
            for j_loc in range(group_size):
                j_abs = c0 + j_loc
                w_old = W_hat[:, j_abs]
                wt_col = w_old + R_sub[:, j_loc] / H_diag[j_abs]
                new_idx = np.argmin(np.abs((wt_col[:, None] * inv_sg[:, None]) - cb_rows_f), axis=1).astype(np.uint8)
                new_qi8 = cb_rows_i8[row_arange, new_idx]
                w_new = new_qi8.astype(np.float64) * sg
                dq = w_new - w_old
                if np.any(dq != 0.0):
                    all_idx[:, g, loc_sb, j_loc] = new_idx
                    all_q[:, g, loc_sb, j_loc] = new_qi8
                    W_hat[:, j_abs] = w_new
                    R_sub -= dq[:, None] * Hc[j_loc : j_loc + 1, :]

            dW_tot = W_hat[:, c0:c1] - W_sub_init
            if np.any(dW_tot != 0.0):
                if H_src.ndim == 2:
                    R -= dW_tot @ H_src[c0:c1, :]
                else:
                    g0, g1 = g * 256, (g + 1) * 256
                    loc0, loc1 = loc_sb * group_size, (loc_sb + 1) * group_size
                    R[:, g0:g1] -= dW_tot @ Hg_row[loc0:loc1, :]
                R[:, c0:c1] = R_sub

        scales_f = _refit_outer_scales_h(W_orig, all_q.reshape(rows, K), H_src, scales_f, bf16_outer=bf16_outer)

    return scales_f


def _ldlq_order_and_factor(
    H: np.ndarray, d_mean: float, damp: float, actorder: bool, group_size: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Order a damped Hessian's columns by group (descending mean diagonal when `actorder`) and factor it.

    Returns (sb_order [n / group_size], col_perm [n], L_chol [n, n] in the permuted order, obs_w [n]), where obs_w
    is the per-column weight 1 / R[j, j]^2 that the selector search uses.
    """
    n = H.shape[0]
    n_grp = n // group_size
    if actorder:
        sb_sens = np.diag(H).reshape(n_grp, group_size).mean(axis=1)
        sb_order = np.argsort(-sb_sens, kind="mergesort")
        col_perm = (sb_order[:, None] * group_size + np.arange(group_size)[None, :]).reshape(n)
        H_p = H[np.ix_(col_perm, col_perm)]
    else:
        sb_order = np.arange(n_grp)
        col_perm = np.arange(n)
        H_p = H
    L_chol = _ldlq_factor(H_p, d_mean, damp)
    obs_w = 1.0 / np.maximum(np.diag(L_chol) ** 2, 1e-12)
    return sb_order, col_perm, L_chol, obs_w


def _ldlq_lut_sweep(
    Wg: np.ndarray,
    L_chol: np.ndarray,
    obs_w: np.ndarray,
    sb_ids: np.ndarray,
    scales: np.ndarray,
    lut_i8: np.ndarray,
    lut_f: np.ndarray,
    group_size: int,
    all_idx: np.ndarray,
    all_m: np.ndarray,
    all_q: np.ndarray,
    err_out: Optional[np.ndarray] = None,
    block_size: int = 256,
    near_q: Optional[np.ndarray] = None,
) -> None:
    """The one GPTQ/LDLQ sweep of HINT4 (GPTQ and YAQA both run it; HINT8 has its own, _ldlq_int8_sweep).

    Wg [rows, ncols] holds the targets in processing order (columns permuted by the caller) and is updated in place
    with the input-side feedback. Group p of Wg is the global selector group sb_ids[p] (block sb_ids[p] // n_sub,
    group sb_ids[p] % n_sub, n_sub = block_size / group_size), whose block scale is scales[:, block]. Each group picks
    the table row with the least obs_w-weighted error, then rounds its columns one by one, feeding each column's error
    err = (w - q) / R[j, j] forward through R (L_chol). Writes all_idx / all_q [rows, n_blk, n_sub, group_size] and
    all_m [rows, n_blk, n_sub]; err_out [rows, ncols], when given, receives err in processing order.

    block_size (default 256: every HINT4L linear) and near_q (default None) are the n-gram table's opt-ins
    (quantize_ple_ngram.py, from quantize/ple-ngram-hint4l a629c50 and quantize/ple-ngram-hint4xl 6136bcf): 128 gives
    one scale per table row; near_q [n_lut, 512] f64 is each table row's nearest level for the half-unit bins of
    [-128, 128), bin k = floor(2 (x + 128)) (nearest_level_tables), read in place of the argmin over the levels (same
    levels except at an exact midpoint). With both defaults the sweep is unchanged.
    """
    rows, ncols = Wg.shape
    n_sub = block_size // group_size
    row_arange = np.arange(rows)
    for sb_p in range(ncols // group_size):
        orig = int(sb_ids[sb_p])
        orig_g = orig // n_sub
        orig_sb = orig % n_sub
        c0 = sb_p * group_size
        c1 = c0 + group_size
        Wsub = Wg[:, c0:c1]
        h_sub = obs_w[c0:c1]
        sg = scales[:, orig_g : orig_g + 1]

        best_m = np.zeros(rows, dtype=np.uint8)
        best_e = np.full(rows, np.inf, dtype=np.float64)
        wsub_n = Wsub / sg
        kbin = None if near_q is None else np.clip(np.floor((wsub_n + 128.0) * 2.0), 0, 511).astype(np.intp)
        for mi in range(lut_f.shape[0]):
            cb = lut_f[mi]
            if kbin is None:
                qt = cb[np.argmin(np.abs(wsub_n[..., None] - cb), axis=-1)] * sg
            else:
                qt = near_q[mi][kbin] * sg
            e = np.sum(((Wsub - qt) ** 2) * h_sub[None, :], axis=1)
            mask = e < best_e
            best_e = np.where(mask, e, best_e)
            best_m = np.where(mask, np.uint8(mi), best_m)

        all_m[:, orig_g, orig_sb] = best_m
        cb_rows_f = lut_f[best_m]
        cb_rows_i8 = lut_i8[best_m]
        err_sb = np.empty((rows, group_size), dtype=np.float64)

        for j_loc in range(group_size):
            j = c0 + j_loc
            w_col = Wsub[:, j_loc]
            col_idx = np.argmin(np.abs((w_col[:, None] / sg) - cb_rows_f), axis=1)
            q_i8_col = cb_rows_i8[row_arange, col_idx]
            q_col = cb_rows_f[row_arange, col_idx] * sg[:, 0]
            all_idx[:, orig_g, orig_sb, j_loc] = col_idx.astype(np.uint8)
            all_q[:, orig_g, orig_sb, j_loc] = q_i8_col

            err = (w_col - q_col) / L_chol[j, j]
            err_sb[:, j_loc] = err
            if j_loc + 1 < group_size:
                Wsub[:, j_loc + 1 :] -= err[:, None] * L_chol[j, j + 1 : c1][None, :]

        if err_out is not None:
            err_out[:, c0:c1] = err_sb
        if c1 < ncols:
            Wg[:, c1:] -= err_sb @ L_chol[c0:c1, c1:]


def _gptq_prepare_full(
    H_full: np.ndarray, damp: float, actorder: bool, group_size: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Full-K GPTQ's Hessian step: symmetrize, damp (damp x mean diagonal), order and factor.

    Returns (H damped [K, K], sb_order, col_perm, L_chol, obs_w, h_diag = max(diag(H), 1e-12)).
    """
    H = np.array(H_full, dtype=np.float64, copy=True)
    H = 0.5 * (H + H.T)
    d_mean = max(float(np.mean(np.diag(H))), 1e-12)
    diag_k = np.arange(H.shape[0])
    H[diag_k, diag_k] += damp * d_mean
    sb_order, col_perm, L_chol, obs_w = _ldlq_order_and_factor(H, d_mean, damp, actorder, group_size)
    h_diag = np.maximum(np.diag(H), 1e-12)
    return H, sb_order, col_perm, L_chol, obs_w, h_diag


def _gptq_prepare_blocks(
    H_blocks: np.ndarray, damp: float, actorder: bool, group_size: int
) -> Tuple[np.ndarray, np.ndarray, list]:
    """Block-diagonal GPTQ's Hessian step: each 256 x 256 block symmetrized, damped (damp x its mean diagonal),
    ordered and factored. Returns (H_work [n_blk, 256, 256], h_diag [K], [(sb_order, col_perm, L_chol, obs_w)] per block)."""
    n_blk = H_blocks.shape[0]
    H_work = np.array(H_blocks, dtype=np.float64, copy=True)
    for g in range(n_blk):
        Hg = 0.5 * (H_work[g] + H_work[g].T)
        d_mean_g = max(float(np.mean(np.diag(Hg))), 1e-12)
        Hg[np.arange(256), np.arange(256)] += damp * d_mean_g
        H_work[g] = Hg
    h_diag = np.concatenate([np.diag(H_work[g]) for g in range(n_blk)])
    factors = []
    for g in range(n_blk):
        H = H_work[g]
        d_mean = max(float(np.mean(np.diag(H))), 1e-12)
        factors.append(_ldlq_order_and_factor(H, d_mean, damp, actorder, group_size))
    return H_work, h_diag, factors


def _ldlq_sweep_blocks(
    T: np.ndarray, factors: list, scales: np.ndarray, lut_i8: Optional[np.ndarray], lut_f: Optional[np.ndarray],
    group_size: int, all_idx: Optional[np.ndarray], all_m: Optional[np.ndarray], all_q: np.ndarray,
) -> None:
    """The LDLQ sweep of block-diagonal GPTQ on the targets T [rows, K]: each 256-column block on its own factor."""
    n_sub = 256 // group_size
    for g, (sb_order, col_perm, L_chol, obs_w) in enumerate(factors):
        Wg = np.array(T[:, g * 256 : (g + 1) * 256][:, col_perm], dtype=np.float64, copy=True)
        _ldlq_lut_sweep(
            Wg, L_chol, obs_w, g * n_sub + sb_order, scales, lut_i8, lut_f, group_size, all_idx, all_m, all_q,
        )


def hint8_scales(rot_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The F quantizer's block scales of H256-rotated weights [..., K] (docs/formats/hint8.md, "Quantization (F)"):
    s = max(a / 127, f32(1e-20)) and inv = 1 / s, each a correctly rounded f32 division, a the block's max |w|.
    Returns (s, inv), f32 [..., K // 256]. The one owner, for RTN (quantize_hint4l.py) and GPTQ alike."""
    k = rot_f32.shape[-1]
    blk = np.asarray(rot_f32, dtype=np.float32).reshape(*rot_f32.shape[:-1], k // 256, 256)
    amax = np.max(np.abs(blk), axis=-1)
    s = np.maximum(amax / np.float32(127.0), np.float32(1e-20)).astype(np.float32)
    inv = (np.float32(1.0) / s).astype(np.float32)
    return s, inv


def _ldlq_int8_sweep(Wg: np.ndarray, L_chol: np.ndarray, cols: np.ndarray, s: np.ndarray, inv: np.ndarray,
                     q_out: np.ndarray, chunk: int = HINT8_GPTQ_CHUNK) -> None:
    """HINT8's GPTQ sweep (Frantar et al. 2023, Algorithm 1, with its lazy batch updates). Wg [rows, n] holds the
    targets in processing order: column p is the original column cols[p] (act-order: descending Hessian diagonal, one
    column at a time). Each column rounds as the F quantizer does, q = clip(rint(f32(w) x inv[block]), -127, 127),
    under its own 256-block's scale (block = cols[p] // 256), and err = (w - q x s) / R[p, p] is fed forward: to the
    rest of its chunk column by column, to the later chunks in one product. q_out [rows, K] is written at cols."""
    rows, n = Wg.shape
    blk = np.asarray(cols) // 256
    for c0 in range(0, n, chunk):
        c1 = min(n, c0 + chunk)
        err = np.empty((rows, c1 - c0), dtype=np.float64)
        for p in range(c0, c1):
            b = int(blk[p])
            qf = np.clip(np.rint(Wg[:, p].astype(np.float32) * inv[:, b]), np.float32(-127.0), np.float32(127.0))
            q_out[:, int(cols[p])] = qf.astype(np.int8)
            e = (Wg[:, p] - qf.astype(np.float64) * s[:, b].astype(np.float64)) / L_chol[p, p]
            err[:, p - c0] = e
            if p + 1 < c1:
                Wg[:, p + 1:c1] -= e[:, None] * L_chol[p, p + 1:c1][None, :]
        if c1 < n:
            Wg[:, c1:] -= err @ L_chol[c0:c1, c1:]


def hint8_gptq_plan(H: np.ndarray, K: int, damp: float, actorder: bool) -> list:
    """HINT8 GPTQ's Hessian step, the one owner for the CPU sweep (gptq_hint8_rows) and the GPU sweep
    (gpu_lut.gptq_hint8_rows_gpu): a list of (cols, R), cols the original column of each processing position and R the
    upper Cholesky factor of the ordered, damped H^-1 (float64, on the CPU). Full H [K, K] gives one entry over all K
    columns; 256-block-diagonal H [K // 256, 256, 256] gives one entry per block."""
    n_blk = K // 256
    if H.shape == (K, K):
        _H, _sbo, col_perm, L_chol, _obs, _hd = _gptq_prepare_full(H, damp, actorder, 1)
        return [(np.asarray(col_perm), L_chol)]
    if H.shape == (n_blk, 256, 256):
        _H, _hd, factors = _gptq_prepare_blocks(H, damp, actorder, 1)
        return [(b * 256 + np.asarray(f[1]), f[2]) for b, f in enumerate(factors)]
    raise ValueError(f"HINT8 GPTQ: H shape {H.shape}, want ({K}, {K}) or ({n_blk}, 256, 256)")


def gptq_hint8_rows(
    W_rot: np.ndarray,
    H: np.ndarray,
    damp: float = 0.01,
    actorder: bool = True,
    chunk_rows: int = 16384,
) -> Tuple[np.ndarray, np.ndarray]:
    """GPTQ onto HINT8: plain symmetric int8 (-127..127) under the F quantizer's block scales, which stay as RTN sets
    them (hint8_scales). W_rot [rows, K] f32 (H256-rotated), H the rotated Hessian, full [K, K] or 256-block-diagonal
    [K // 256, 256, 256]. GPTQ as published (Frantar et al. 2023; the reference gptq.py with --act-order): damping
    (damp x mean diagonal, the shared factor's retries), act-order one column at a time (HINT8 has no selector groups
    and static scales, so nothing ties columns together; the paper-faithfulness audit, 2026-12-13, class A3), lazy
    batch updates of HINT8_GPTQ_CHUNK columns. In block form each 256-block is factored and ordered on its own.
    Returns (q int8 [rows, K], s f32 [rows, K // 256]). With H = I there is no feedback and q is exactly the RTN code
    (quantize_hint4l.py --oracle checks it)."""
    rows, K = W_rot.shape
    s, inv = hint8_scales(W_rot)
    q = np.empty((rows, K), dtype=np.int8)
    step = max(int(chunk_rows), 256)
    plan = hint8_gptq_plan(H, K, damp, actorder)
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        for cols, L in plan:
            Wg = np.array(np.asarray(W_rot[r0:r1], dtype=np.float64)[:, cols], dtype=np.float64, copy=True)
            _ldlq_int8_sweep(Wg, L, cols, s[r0:r1], inv[r0:r1], q[r0:r1])
    return q, s


def gptq_hint8_moe(
    W_rot_3d: np.ndarray, H: np.ndarray, damp: float = 0.01, actorder: bool = True
) -> Tuple[np.ndarray, np.ndarray]:
    """gptq_hint8_rows on stacked experts [E, N, K]: per-expert H [E, K, K] / [E, K // 256, 256, 256] (each expert on its
    own), or one shared H [K, K] / [K // 256, 256, 256] (the caller's --shared-bank-hessian opt-in).
    Returns (q int8 [E, N, K], s f32 [E, N, K // 256]), quantize_hint8_moe_from_rot's layout."""
    E, N, K = W_rot_3d.shape
    n_blk = K // 256
    q = np.empty((E, N, K), dtype=np.int8)
    s = np.empty((E, N, n_blk), dtype=np.float32)
    per_expert = H.shape in ((E, K, K), (E, n_blk, 256, 256))
    if per_expert:
        for e in range(E):
            q[e], s[e] = gptq_hint8_rows(W_rot_3d[e], H[e], damp=damp, actorder=actorder)
    else:
        qf, sf = gptq_hint8_rows(W_rot_3d.reshape(E * N, K), H, damp=damp, actorder=actorder)
        q[:], s[:] = qf.reshape(E, N, K), sf.reshape(E, N, n_blk)
    return q, s


def pack_lut_gptq_b256f(
    W_rot: np.ndarray,
    H_blocks: np.ndarray,
    group_size: int = 16,
    lut: Optional[np.ndarray] = None,
    damp: float = 0.01,
    bf16_outer: bool = False,
    actorder: bool = True,
    alphas: Tuple[float, ...] = (0.82, 0.88, 0.94, 1.00, 1.06, 1.12),
    cd_iters: int = 2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Option 1: Block-wise GPTQ/LDLQ + CD refinement for HINT4 (0 format change, 0 kernel change)."""
    rows, K = W_rot.shape
    n_blk = K // 256
    n_sub = 256 // group_size
    if H_blocks.shape != (n_blk, 256, 256):
        raise ValueError(f"H_blocks shape {H_blocks.shape} must be ({n_blk}, 256, 256)")
    lut_i8 = default_lut_for_group(group_size) if lut is None else np.asarray(lut, dtype=np.int8)
    lut_f = lut_i8.astype(np.float64)

    H_work, h_diag, factors = _gptq_prepare_blocks(H_blocks, damp, actorder, group_size)
    scales_f = _init_scales_h_weighted(
        W_rot, h_diag, group_size=group_size, lut_i8=lut_i8, bf16_outer=bf16_outer, alphas=alphas
    )

    all_idx = np.empty((rows, n_blk, n_sub, group_size), dtype=np.uint8)
    all_m = np.empty((rows, n_blk, n_sub), dtype=np.uint8)
    all_q = np.empty((rows, n_blk, n_sub, group_size), dtype=np.int8)
    _ldlq_sweep_blocks(W_rot, factors, scales_f, lut_i8, lut_f, group_size, all_idx, all_m, all_q)

    if cd_iters is None:
        pass  # SWEEP_ONLY: the sweep's own codes and scales, no CD, no refit (GPTAQ's switch)
    elif cd_iters > 0:
        scales_f = _cd_refine_lut(
            np.asarray(W_rot, dtype=np.float64),
            all_idx,
            all_m,
            all_q,
            scales_f,
            H_work,
            group_size=group_size,
            lut_i8=lut_i8,
            cd_iters=cd_iters,
            bf16_outer=bf16_outer,
        )
    else:
        scales_f = _refit_outer_scales_h(
            np.asarray(W_rot, dtype=np.float64),
            all_q.reshape(rows, K),
            H_work,
            scales_f,
            bf16_outer=bf16_outer,
        )

    return _pack_tensors_from_assignments(
        all_idx, all_m, scales_f, all_q, rows, K, group_size, bf16_outer=bf16_outer, n_lut=lut_i8.shape[0]
    )


def pack_lut_gptq_full_k(
    W_rot: np.ndarray,
    H_full: np.ndarray,
    group_size: int = 16,
    lut: Optional[np.ndarray] = None,
    damp: float = 0.01,
    bf16_outer: bool = False,
    actorder: bool = True,
    alphas: Tuple[float, ...] = (0.82, 0.88, 0.94, 1.00, 1.06, 1.12),
    cd_iters: int = 2,
    chunk_rows: int = 4096,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """V2 Full-K GPTQ with cross-block 16-col actorder, CD refinement, and exact H-optimal scale re-fit."""
    rows, K = W_rot.shape
    n_blk = K // 256
    n_sub = 256 // group_size
    if H_full.shape != (K, K):
        raise ValueError(f"H_full shape {H_full.shape} must be ({K}, {K})")
    lut_i8 = default_lut_for_group(group_size) if lut is None else np.asarray(lut, dtype=np.int8)
    lut_f = lut_i8.astype(np.float64)

    H, sb_order, col_perm, L_chol, obs_w, h_diag_orig = _gptq_prepare_full(H_full, damp, actorder, group_size)

    all_idx = np.empty((rows, n_blk, n_sub, group_size), dtype=np.uint8)
    all_m = np.empty((rows, n_blk, n_sub), dtype=np.uint8)
    all_q = np.empty((rows, n_blk, n_sub, group_size), dtype=np.int8)
    scales_all = np.empty((rows, n_blk), dtype=np.float64)

    step = max(int(chunk_rows), 512)
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        rn = r1 - r0
        W_sub_orig = np.asarray(W_rot[r0:r1], dtype=np.float64)

        scales_c = _init_scales_h_weighted(
            W_sub_orig, h_diag_orig, group_size=group_size, lut_i8=lut_i8, bf16_outer=bf16_outer, alphas=alphas
        )
        Wg = np.array(W_sub_orig[:, col_perm], dtype=np.float64, copy=True)

        idx_c = np.empty((rn, n_blk, n_sub, group_size), dtype=np.uint8)
        m_c = np.empty((rn, n_blk, n_sub), dtype=np.uint8)
        q_c = np.empty((rn, n_blk, n_sub, group_size), dtype=np.int8)
        _ldlq_lut_sweep(Wg, L_chol, obs_w, sb_order, scales_c, lut_i8, lut_f, group_size, idx_c, m_c, q_c)

        if cd_iters is None:
            pass  # SWEEP_ONLY
        elif cd_iters > 0:
            scales_c = _cd_refine_lut(
                W_sub_orig,
                idx_c,
                m_c,
                q_c,
                scales_c,
                H,
                group_size=group_size,
                lut_i8=lut_i8,
                cd_iters=cd_iters,
                bf16_outer=bf16_outer,
            )
        else:
            scales_c = _refit_outer_scales_h(
                W_sub_orig,
                q_c.reshape(rn, K),
                H,
                scales_c,
                bf16_outer=bf16_outer,
            )

        all_idx[r0:r1] = idx_c
        all_m[r0:r1] = m_c
        all_q[r0:r1] = q_c
        scales_all[r0:r1] = scales_c

    return _pack_tensors_from_assignments(
        all_idx, all_m, scales_all, all_q, rows, K, group_size, bf16_outer=bf16_outer, n_lut=lut_i8.shape[0]
    )


def pack_lut_moe(
    W_rot_3d: np.ndarray,
    group_size: int = 16,
    lut: Optional[np.ndarray] = None,
    passes: int = 1,
    alphas: Tuple[float, ...] = (1.0,),
    bf16_outer: bool = False,
    chunk_rows: int = 1024,
    H_blocks: Optional[np.ndarray] = None,
    damp: float = 0.01,
    actorder: bool = True,
    cd_iters: int = 2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Quantize stacked 3D MoE weights [E, N, K] into HINT4 MoE layout.

    Supports shared `[K, K]` / `[K//256, 256, 256]` and per-expert `[E, K, K]` / `[E, K//256, 256, 256]` Hessians.
    Returns (codes [E, N, K//2] u8, mscales [E, N, K//256] u64/u32, scales [E, N, K//256] f32, q_i8 [E, N, K] i8).
    """
    E, N, K = W_rot_3d.shape
    total_rows = E * N
    flat = W_rot_3d.reshape(total_rows, K)
    n_blk = K // 256
    if lut is not None and np.asarray(lut).shape[0] > 16:  # HINT4XL: one u8 selector per 16-weight group
        n_ms, m_dtype = K // 16, np.uint8
    else:
        n_ms = K // 128 if group_size == 8 else n_blk
        m_dtype = np.uint32 if group_size == 32 else np.uint64

    codes_all = np.empty((total_rows, K // 2), dtype=np.uint8)
    mscales_all = np.empty((total_rows, n_ms), dtype=m_dtype)
    scales_all = np.empty((total_rows, n_blk), dtype=np.float32)
    q_all = np.empty((total_rows, K), dtype=np.int8)

    gptq_alphas = alphas if len(alphas) > 1 else (0.82, 0.88, 0.94, 1.00, 1.06, 1.12)

    if H_blocks is not None and H_blocks.shape == (K, K):
        c, m, s, q = pack_lut_gptq_full_k(
            flat,
            H_blocks,
            group_size=group_size,
            lut=lut,
            damp=damp,
            bf16_outer=bf16_outer,
            actorder=actorder,
            alphas=gptq_alphas,
            cd_iters=cd_iters,
            chunk_rows=max(chunk_rows, 4096),
        )
        codes_all[:] = c
        mscales_all[:] = m.T
        scales_all[:] = s.T
        q_all[:] = q
    elif H_blocks is not None and (H_blocks.shape == (E, K, K) or H_blocks.ndim == 4):
        if H_blocks.shape[0] != E:
            raise ValueError(f"Per-expert H_blocks E={H_blocks.shape[0]} != {E}")
        is_full_k = H_blocks.shape == (E, K, K)
        for ex in range(E):
            r0 = ex * N
            r1 = r0 + N
            if is_full_k:
                c, m, s, q = pack_lut_gptq_full_k(
                    flat[r0:r1],
                    H_blocks[ex],
                    group_size=group_size,
                    lut=lut,
                    damp=damp,
                    bf16_outer=bf16_outer,
                    actorder=actorder,
                    alphas=gptq_alphas,
                    cd_iters=cd_iters,
                    chunk_rows=max(chunk_rows, 4096),
                )
            else:
                c, m, s, q = pack_lut_gptq_b256f(
                    flat[r0:r1],
                    H_blocks[ex],
                    group_size=group_size,
                    lut=lut,
                    damp=damp,
                    bf16_outer=bf16_outer,
                    actorder=actorder,
                    alphas=gptq_alphas,
                    cd_iters=cd_iters,
                )
            codes_all[r0:r1] = c
            mscales_all[r0:r1] = m.T
            scales_all[r0:r1] = s.T
            q_all[r0:r1] = q
    elif H_blocks is not None:
        # Shared [K//256, 256, 256] Hessian: run pack_lut_gptq_b256f across large chunks to amortize Cholesky.
        step = max(chunk_rows, 8192)
        for r0 in range(0, total_rows, step):
            r1 = min(total_rows, r0 + step)
            c, m, s, q = pack_lut_gptq_b256f(
                flat[r0:r1],
                H_blocks,
                group_size=group_size,
                lut=lut,
                damp=damp,
                bf16_outer=bf16_outer,
                actorder=actorder,
                alphas=gptq_alphas,
                cd_iters=cd_iters,
            )
            codes_all[r0:r1] = c
            mscales_all[r0:r1] = m.T
            scales_all[r0:r1] = s.T
            q_all[r0:r1] = q
    else:
        for r0 in range(0, total_rows, chunk_rows):
            r1 = min(total_rows, r0 + chunk_rows)
            c, m, s, q = pack_lut_b256f(
                flat[r0:r1], group_size=group_size, lut=lut, passes=passes, bf16_outer=bf16_outer, alphas=alphas
            )
            codes_all[r0:r1] = c
            mscales_all[r0:r1] = m.T
            scales_all[r0:r1] = s.T
            q_all[r0:r1] = q

    return (
        codes_all.reshape(E, N, K // 2),
        mscales_all.reshape(E, N, n_ms),
        scales_all.reshape(E, N, n_blk),
        q_all.reshape(E, N, K),
    )


def _init_scales_h_weighted_lut64(
    W_rot: np.ndarray,
    h_diag: np.ndarray,
    lut64_f64: np.ndarray,
    bin_idx: np.ndarray,
    bin_q: np.ndarray,
    bf16_outer: bool = False,
    alphas: Tuple[float, ...] = (0.82, 0.88, 0.94, 1.00, 1.06, 1.12),
) -> np.ndarray:
    """Select per-256-block outer scales for 64-entry codebook minimizing diag(H)-weighted MSE."""
    rows, K = W_rot.shape
    n_blk = K // 256
    B = rows * n_blk
    b_f32 = np.asarray(W_rot, dtype=np.float32).reshape(B, 16, 16)
    b_f64 = np.asarray(W_rot, dtype=np.float64).reshape(B, 16, 16)
    h_sub = np.broadcast_to(
        np.maximum(np.asarray(h_diag, dtype=np.float64), 1e-12).reshape(n_blk, 16, 16)[None, ...],
        (rows, n_blk, 16, 16),
    ).reshape(B, 16, 16)
    h_sub_f32 = h_sub.astype(np.float32)

    sub_rms = np.sqrt(np.mean(b_f64 * b_f64, axis=2))
    max_sub_rms = np.maximum(np.max(sub_rms, axis=1, keepdims=True), 1e-20)[:, :, None]
    s0_base = max_sub_rms * LM16_SIGMA_SCALE
    lut64_f32 = lut64_f64.astype(np.float32)

    def _assign_hw(scale: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        best_mb = np.zeros((B, 16), dtype=np.uint8)
        best_e = np.full((B, 16), np.float32(np.inf), dtype=np.float32)
        s32 = np.asarray(scale, dtype=np.float32)
        bn = b_f32 / s32
        key = np.clip(np.floor(bn * np.float32(2.0)).astype(np.int32) + 256, 0, 511)
        for mb in range(64):
            diff = bn - bin_q[mb][key]
            e = np.einsum("ijk,ijk,ijk->ij", diff, diff, h_sub_f32)
            mask = e < best_e
            best_e = np.where(mask, e, best_e)
            best_mb = np.where(mask, np.uint8(mb), best_mb)
        col_idx = bin_idx[best_mb[:, :, None], key]
        qt = lut64_f64[best_mb[:, :, None], col_idx]
        num = np.sum(h_sub * b_f64 * qt, axis=(1, 2), keepdims=True)
        den = np.maximum(np.sum(h_sub * qt * qt, axis=(1, 2), keepdims=True), 1e-20)
        s_opt = np.maximum(num / den, 1e-20)
        if bf16_outer:
            s_opt = bf16_round(s_opt.reshape(-1)).astype(np.float64).reshape(B, 1, 1)
        return qt, s_opt

    best_s = s0_base.copy()
    best_err = np.full((B, 1, 1), np.inf, dtype=np.float64)
    for alpha in alphas:
        q_a, s_a = _assign_hw(s0_base * alpha)
        q_a, s_a = _assign_hw(s_a)
        err_a = np.sum(((b_f64 - q_a * s_a) ** 2) * h_sub, axis=(1, 2), keepdims=True)
        better = err_a < best_err
        best_err = np.where(better, err_a, best_err)
        best_s = np.where(better, s_a, best_s)
    return best_s.reshape(rows, n_blk)


def pack_lut_g16b_b256f(
    W_rot: np.ndarray,
    lut: Optional[np.ndarray] = None,
    biases: Optional[np.ndarray] = None,
    passes: int = 2,
    bf16_outer: bool = False,
    alphas: Tuple[float, ...] = (1.0,),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Quantize H256-rotated weights [N, K] into L4G16B (4.500 bpw)."""
    rows, K = W_rot.shape
    if K % 256 != 0:
        raise ValueError(f"K={K} must be a multiple of 256")
    lut_i8 = HINT4_LUT_G16B if lut is None else np.asarray(lut, dtype=np.int8)
    biases_i8 = HINT4_G16B_BIASES if biases is None else np.asarray(biases, dtype=np.int8)
    lut64_i8, lut64_f64, bin_idx, bin_q = _get_g16b_tables(lut_i8, biases_i8)

    n_blk = K // 256
    B = rows * n_blk
    b_f32 = np.asarray(W_rot, dtype=np.float32).reshape(B, 16, 16)
    sub_rms = np.sqrt(np.mean(b_f32 * b_f32, axis=2))
    max_sub_rms = np.maximum(np.max(sub_rms, axis=1, keepdims=True), np.float32(1e-20))[:, :, None]
    s0_base = max_sub_rms * np.float32(LM16_SIGMA_SCALE)

    def _assign(scale: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        best_mb = np.zeros((B, 16), dtype=np.uint8)
        best_e = np.full((B, 16), np.float32(np.inf), dtype=np.float32)
        bn = b_f32 / np.asarray(scale, dtype=np.float32)
        key = np.clip(np.floor(bn * np.float32(2.0)).astype(np.int32) + 256, 0, 511)
        for mb in range(64):
            diff = bn - bin_q[mb][key]
            e = np.einsum("ijk,ijk->ij", diff, diff)
            mask = e < best_e
            best_e = np.where(mask, e, best_e)
            best_mb = np.where(mask, np.uint8(mb), best_mb)
        col_idx = bin_idx[best_mb[:, :, None], key]
        best_q = lut64_i8[best_mb[:, :, None], col_idx]
        qf = best_q.astype(np.float32)
        num = np.sum(b_f32 * qf, axis=(1, 2), dtype=np.float64).reshape(B, 1, 1)
        den = np.maximum(np.sum(qf * qf, axis=(1, 2), dtype=np.float64).reshape(B, 1, 1), 1e-20)
        s_opt = np.maximum(num / den, 1e-20)
        return col_idx, best_mb, best_q, s_opt

    best_idx_all = best_mb_all = best_q_all = best_s_all = None
    best_tot_err = np.full((B, 1, 1), np.inf, dtype=np.float64)
    for alpha in alphas:
        idx_a, mb_a, q_a, s_a = _assign(s0_base * np.float32(alpha))
        if passes >= 2:
            idx_a, mb_a, q_a, s_a = _assign(s_a)
        if len(alphas) == 1:
            best_idx_all, best_mb_all, best_q_all, best_s_all = idx_a, mb_a, q_a, s_a
            break
        err_a = np.sum((b_f32 - q_a.astype(np.float32) * s_a.astype(np.float32)) ** 2, axis=(1, 2), dtype=np.float64).reshape(
            B, 1, 1
        )
        better = err_a < best_tot_err
        best_tot_err = np.where(better, err_a, best_tot_err)
        if best_idx_all is None:
            best_idx_all, best_mb_all, best_q_all, best_s_all = idx_a, mb_a, q_a, s_a
        else:
            b_sub = better[:, :, 0]
            best_idx_all = np.where(better, idx_a, best_idx_all)
            best_mb_all = np.where(b_sub, mb_a, best_mb_all)
            best_q_all = np.where(better, q_a, best_q_all)
            best_s_all = np.where(better, s_a, best_s_all)

    assert best_idx_all is not None and best_mb_all is not None and best_q_all is not None and best_s_all is not None
    return _pack_g16b_from_assignments(best_idx_all, best_mb_all, best_s_all, best_q_all, rows, K, bf16_outer)


def pack_lut_gptq_g16b_b256f(
    W_rot: np.ndarray,
    H_blocks: np.ndarray,
    lut: Optional[np.ndarray] = None,
    biases: Optional[np.ndarray] = None,
    damp: float = 0.01,
    bf16_outer: bool = False,
    actorder: bool = True,
    alphas: Tuple[float, ...] = (0.82, 0.88, 0.94, 1.00, 1.06, 1.12),
    cd_iters: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Block-wise GPTQ/LDLQ for L4G16B."""
    if cd_iters is None:
        raise ValueError("the sweep-only switch is not defined for L4G16B (not a HINT4M/L/XL format): refused")
    rows, K = W_rot.shape
    n_blk = K // 256
    if H_blocks.shape != (n_blk, 256, 256):
        raise ValueError(f"H_blocks shape {H_blocks.shape} must be ({n_blk}, 256, 256)")
    lut_i8 = HINT4_LUT_G16B if lut is None else np.asarray(lut, dtype=np.int8)
    biases_i8 = HINT4_G16B_BIASES if biases is None else np.asarray(biases, dtype=np.int8)
    lut64_i8, lut64_f64, bin_idx, bin_q = _get_g16b_tables(lut_i8, biases_i8)

    H_work = np.array(H_blocks, dtype=np.float64, copy=True)
    for g in range(n_blk):
        Hg = 0.5 * (H_work[g] + H_work[g].T)
        d_mean_g = max(float(np.mean(np.diag(Hg))), 1e-12)
        Hg[np.arange(256), np.arange(256)] += damp * d_mean_g
        H_work[g] = Hg

    h_diag = np.concatenate([np.diag(H_work[g]) for g in range(n_blk)])
    scales_f = _init_scales_h_weighted_lut64(
        W_rot, h_diag, lut64_f64, bin_idx, bin_q, bf16_outer=bf16_outer, alphas=alphas
    )

    all_idx = np.empty((rows, n_blk, 16, 16), dtype=np.uint8)
    all_mb = np.empty((rows, n_blk, 16), dtype=np.uint8)
    all_q = np.empty((rows, n_blk, 16, 16), dtype=np.int8)
    row_arange = np.arange(rows)

    for g in range(n_blk):
        H = H_work[g]
        d_mean = max(float(np.mean(np.diag(H))), 1e-12)

        if actorder:
            sb_sens = np.diag(H).reshape(16, 16).mean(axis=1)
            sb_order = np.argsort(-sb_sens, kind="mergesort")
            col_perm = (sb_order[:, None] * 16 + np.arange(16)[None, :]).reshape(256)
            H_p = H[np.ix_(col_perm, col_perm)]
            Wg = np.array(W_rot[:, g * 256 : (g + 1) * 256][:, col_perm], dtype=np.float64, copy=True)
        else:
            sb_order = np.arange(16)
            H_p = H
            Wg = np.array(W_rot[:, g * 256 : (g + 1) * 256], dtype=np.float64, copy=True)

        cur_damp = 0.0
        for _attempt in range(5):
            try:
                H_try = H_p if cur_damp == 0.0 else (H_p + np.eye(256) * (cur_damp * d_mean))
                L_chol = np.linalg.cholesky(np.linalg.inv(H_try)).T
                break
            except np.linalg.LinAlgError:
                cur_damp = damp * (10.0 ** _attempt)
        else:
            L_chol = np.eye(256, dtype=np.float64)

        obs_w = (1.0 / np.maximum(np.diag(L_chol) ** 2, 1e-12)).astype(np.float32)
        sg = scales_f[:, g : g + 1]
        sg32 = sg.astype(np.float32)

        for sb_p in range(16):
            orig_sb = int(sb_order[sb_p])
            c0 = sb_p * 16
            c1 = c0 + 16
            Wsub = Wg[:, c0:c1]
            h_sub32 = obs_w[c0:c1]
            best_mb = np.zeros(rows, dtype=np.uint8)
            best_e = np.full(rows, np.float32(np.inf), dtype=np.float32)
            wsub_n32 = Wsub.astype(np.float32) / sg32
            key = np.clip(np.floor(wsub_n32 * np.float32(2.0)).astype(np.int32) + 256, 0, 511)
            for mb in range(64):
                diff = wsub_n32 - bin_q[mb][key]
                e = (diff * diff) @ h_sub32
                mask = e < best_e
                best_e = np.where(mask, e, best_e)
                best_mb = np.where(mask, np.uint8(mb), best_mb)

            all_mb[:, g, orig_sb] = best_mb
            cb_rows_f = lut64_f64[best_mb]
            cb_rows_i8 = lut64_i8[best_mb]
            err_sb = np.empty((rows, 16), dtype=np.float64)

            for j_loc in range(16):
                j = c0 + j_loc
                w_col = Wsub[:, j_loc]
                col_idx = np.argmin(np.abs((w_col[:, None] / sg) - cb_rows_f), axis=1)
                q_i8_col = cb_rows_i8[row_arange, col_idx]
                q_col = cb_rows_f[row_arange, col_idx] * sg[:, 0]
                all_idx[:, g, orig_sb, j_loc] = col_idx.astype(np.uint8)
                all_q[:, g, orig_sb, j_loc] = q_i8_col

                err = (w_col - q_col) / L_chol[j, j]
                err_sb[:, j_loc] = err
                if j_loc + 1 < 16:
                    Wsub[:, j_loc + 1 :] -= err[:, None] * L_chol[j, j + 1 : c1][None, :]

            if c1 < 256:
                Wg[:, c1:] -= err_sb @ L_chol[c0:c1, c1:]

    if cd_iters > 0:
        scales_f = _cd_refine_lut(
            np.asarray(W_rot, dtype=np.float64),
            all_idx,
            all_mb,
            all_q,
            scales_f,
            H_work,
            group_size=16,
            lut_i8=lut64_i8,
            cd_iters=cd_iters,
            bf16_outer=bf16_outer,
        )
    else:
        scales_f = _refit_outer_scales_h(
            np.asarray(W_rot, dtype=np.float64),
            all_q.reshape(rows, K),
            H_work,
            scales_f,
            bf16_outer=bf16_outer,
        )

    return _pack_g16b_from_assignments(all_idx, all_mb, scales_f, all_q, rows, K, bf16_outer=bf16_outer)


def pack_lut_moe_g16b(
    W_rot_3d: np.ndarray,
    lut: Optional[np.ndarray] = None,
    biases: Optional[np.ndarray] = None,
    passes: int = 2,
    alphas: Tuple[float, ...] = (1.0,),
    bf16_outer: bool = False,
    chunk_rows: int = 1024,
    H_blocks: Optional[np.ndarray] = None,
    damp: float = 0.01,
    actorder: bool = True,
    cd_iters: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Quantize 3D MoE weights [E, N, K] into L4G16B (codes, mscales, mbiases, scales, q_i8)."""
    if cd_iters is None:
        raise ValueError("the sweep-only switch is not defined for L4G16B (not a HINT4M/L/XL format): refused")
    E, N, K = W_rot_3d.shape
    total_rows = E * N
    flat = W_rot_3d.reshape(total_rows, K)
    n_blk = K // 256

    codes_all = np.empty((total_rows, K // 2), dtype=np.uint8)
    mscales_all = np.empty((total_rows, n_blk), dtype=np.uint64)
    mbiases_all = np.empty((total_rows, n_blk), dtype=np.uint32)
    scales_all = np.empty((total_rows, n_blk), dtype=np.float32)
    q_all = np.empty((total_rows, K), dtype=np.int8)

    gptq_alphas = alphas if len(alphas) > 1 else (0.82, 0.88, 0.94, 1.00, 1.06, 1.12)
    if H_blocks is not None and H_blocks.ndim == 4:
        if H_blocks.shape[0] != E:
            raise ValueError(f"Per-expert H_blocks E={H_blocks.shape[0]} != {E}")
        for ex in range(E):
            r0 = ex * N
            r1 = r0 + N
            c, m, b, s, q = pack_lut_gptq_g16b_b256f(
                flat[r0:r1],
                H_blocks[ex],
                lut=lut,
                biases=biases,
                damp=damp,
                bf16_outer=bf16_outer,
                actorder=actorder,
                alphas=gptq_alphas,
                cd_iters=cd_iters,
            )
            codes_all[r0:r1] = c
            mscales_all[r0:r1] = m.T
            mbiases_all[r0:r1] = b.T
            scales_all[r0:r1] = s.T
            q_all[r0:r1] = q
    elif H_blocks is not None:
        step = max(chunk_rows, 8192)
        for r0 in range(0, total_rows, step):
            r1 = min(total_rows, r0 + step)
            c, m, b, s, q = pack_lut_gptq_g16b_b256f(
                flat[r0:r1],
                H_blocks,
                lut=lut,
                biases=biases,
                damp=damp,
                bf16_outer=bf16_outer,
                actorder=actorder,
                alphas=gptq_alphas,
                cd_iters=cd_iters,
            )
            codes_all[r0:r1] = c
            mscales_all[r0:r1] = m.T
            mbiases_all[r0:r1] = b.T
            scales_all[r0:r1] = s.T
            q_all[r0:r1] = q
    else:
        for r0 in range(0, total_rows, chunk_rows):
            r1 = min(total_rows, r0 + chunk_rows)
            c, m, b, s, q = pack_lut_g16b_b256f(
                flat[r0:r1], lut=lut, biases=biases, passes=passes, bf16_outer=bf16_outer, alphas=alphas
            )
            codes_all[r0:r1] = c
            mscales_all[r0:r1] = m.T
            mbiases_all[r0:r1] = b.T
            scales_all[r0:r1] = s.T
            q_all[r0:r1] = q

    return (
        codes_all.reshape(E, N, K // 2),
        mscales_all.reshape(E, N, n_blk),
        mbiases_all.reshape(E, N, n_blk),
        scales_all.reshape(E, N, n_blk),
        q_all.reshape(E, N, K),
    )


def quantize_hint8_2d_from_rot(rot_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact HINT8 quantizer on already-H256-rotated 2D weights [N, K]."""
    n, k = rot_f32.shape
    rot = rot_f32.reshape(n, k // 256, 256)
    s, inv = hint8_scales(rot_f32)
    q = np.clip(np.rint(rot * inv[..., None]), -MAX_I8, MAX_I8).astype(np.int8).reshape(n, k)
    if k == 256:
        return q, np.ascontiguousarray(s.reshape(n), dtype=np.float32)
    return q, np.ascontiguousarray(s.T, dtype=np.float32)


def quantize_hint8_moe_from_rot(rot_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact HINT8 quantizer on already-H256-rotated 3D MoE weights [E, N, K]."""
    e, n, k = rot_f32.shape
    rot = rot_f32.reshape(e, n, k // 256, 256)
    s, inv = hint8_scales(rot_f32)
    q = np.clip(np.rint(rot * inv[..., None]), -MAX_I8, MAX_I8).astype(np.int8).reshape(e, n, k)
    return q, np.ascontiguousarray(s, dtype=np.float32)


def quantize_hint8_gptq_from_rot(rot_f32: np.ndarray, h: np.ndarray, is_3d: bool, damp: float,
                                 actorder: bool) -> Tuple[np.ndarray, np.ndarray]:
    """HINT8 by GPTQ (gptq_hint8_rows / gptq_hint8_moe, float64) in the RTN quantizers' output layout: 2D scales
    [K // 256, N] (or [N] when K = 256), 3D [E, N, K // 256]. The codes stay plain int8 under the RTN scales."""
    if is_3d:
        return gptq_hint8_moe(rot_f32, h, damp=damp, actorder=actorder)
    q, s = gptq_hint8_rows(rot_f32, h, damp=damp, actorder=actorder)
    if rot_f32.shape[-1] == 256:
        return q, np.ascontiguousarray(s.reshape(-1), dtype=np.float32)
    return q, np.ascontiguousarray(s.T, dtype=np.float32)


def _quantize_2d_hint4l_chunked(
    rot_f32: np.ndarray,
    group_size: int,
    passes: int,
    alphas: Tuple[float, ...],
    bf16_scales: bool,
    chunk_rows: int,
    h_blocks: Optional[np.ndarray],
    gptq_damp: float = 0.01,
    actorder: bool = True,
    cd_iters: int = 2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows, k = rot_f32.shape
    n_blk = k // 256
    n_ms = k // 128 if group_size == 8 else n_blk
    lut = default_lut_for_group(group_size)
    m_dtype = np.uint32 if group_size == 32 else np.uint64

    gptq_alphas = alphas if len(alphas) > 1 else (0.82, 0.88, 0.94, 1.00, 1.06, 1.12)
    if h_blocks is not None and h_blocks.shape == (k, k):
        return pack_lut_gptq_full_k(
            rot_f32,
            h_blocks,
            group_size=group_size,
            lut=lut,
            damp=gptq_damp,
            bf16_outer=bf16_scales,
            actorder=actorder,
            alphas=gptq_alphas,
            cd_iters=cd_iters,
            chunk_rows=max(chunk_rows, 4096),
        )

    codes_all = np.empty((rows, k // 2), dtype=np.uint8)
    mscales_all = np.empty((n_ms, rows), dtype=m_dtype)
    scales_all = np.empty((n_blk, rows), dtype=np.float32)
    q_all = np.empty((rows, k), dtype=np.int8)

    step = max(chunk_rows, 4096) if h_blocks is not None else chunk_rows
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        sub = rot_f32[r0:r1]
        if h_blocks is not None:
            c, m, s, q = pack_lut_gptq_b256f(
                sub,
                h_blocks,
                group_size=group_size,
                lut=lut,
                damp=gptq_damp,
                bf16_outer=bf16_scales,
                actorder=actorder,
                alphas=gptq_alphas,
                cd_iters=cd_iters,
            )
        else:
            c, m, s, q = pack_lut_b256f(
                sub, group_size=group_size, lut=lut, passes=passes, bf16_outer=bf16_scales, alphas=alphas
            )
        codes_all[r0:r1] = c
        mscales_all[:, r0:r1] = m
        scales_all[:, r0:r1] = s
        q_all[r0:r1] = q
    return codes_all, mscales_all, scales_all, q_all


def _quantize_2d_hint4l_g16b_chunked(
    rot_f32: np.ndarray,
    passes: int,
    alphas: Tuple[float, ...],
    bf16_scales: bool,
    chunk_rows: int,
    h_blocks: Optional[np.ndarray],
    gptq_damp: float = 0.01,
    actorder: bool = True,
    cd_iters: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows, k = rot_f32.shape
    n_blk = k // 256
    gptq_alphas = alphas if len(alphas) > 1 else (0.82, 0.88, 0.94, 1.00, 1.06, 1.12)

    codes_all = np.empty((rows, k // 2), dtype=np.uint8)
    mscales_all = np.empty((n_blk, rows), dtype=np.uint64)
    mbiases_all = np.empty((n_blk, rows), dtype=np.uint32)
    scales_all = np.empty((n_blk, rows), dtype=np.float32)
    q_all = np.empty((rows, k), dtype=np.int8)

    step = max(chunk_rows, 4096) if h_blocks is not None else chunk_rows
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        sub = rot_f32[r0:r1]
        if h_blocks is not None:
            c, m, b, s, q = pack_lut_gptq_g16b_b256f(
                sub,
                h_blocks,
                lut=HINT4_LUT_G16B,
                biases=HINT4_G16B_BIASES,
                damp=gptq_damp,
                bf16_outer=bf16_scales,
                actorder=actorder,
                alphas=gptq_alphas,
                cd_iters=cd_iters,
            )
        else:
            c, m, b, s, q = pack_lut_g16b_b256f(
                sub,
                lut=HINT4_LUT_G16B,
                biases=HINT4_G16B_BIASES,
                passes=passes,
                bf16_outer=bf16_scales,
                alphas=alphas,
            )
        codes_all[r0:r1] = c
        mscales_all[:, r0:r1] = m
        mbiases_all[:, r0:r1] = b
        scales_all[:, r0:r1] = s
        q_all[r0:r1] = q
    return codes_all, mscales_all, mbiases_all, scales_all, q_all


def hint8_scale_of_amax_f64(a: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The HINT8 scale rule's reference for block maxima a (f32, >= 0, finite): s = max(f32(a / 127), f32(1e-20)) and
    inv = f32(1 / s), each quotient in float64 then rounded to f32 (the correctly rounded f32 quotient: 53 >= 2 x 24 + 2
    bits, so the double rounding is exact). The GPU's owner (gpu_lut.hint8_scale_of_amax) must equal it bit for bit."""
    a64 = np.asarray(a, dtype=np.float32).astype(np.float64)
    s = np.maximum((a64 / 127.0).astype(np.float32), np.float32(1e-20)).astype(np.float32)
    inv = (1.0 / s.astype(np.float64)).astype(np.float32)
    return s, inv
