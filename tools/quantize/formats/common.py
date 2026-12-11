"""Shared HINT8 H256 primitives, baselines, metrics, and stress-test suite."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np

E2M1 = np.array(
    [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
    dtype=np.float64,
)


def splitmix64_signs(n: int) -> np.ndarray:
    """Exact splitmix64(k) parity (+1 if even, -1 if odd) per TurboNAX docs/formats/hint8.md."""
    k = np.arange(n, dtype=np.uint64)
    z = k + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return np.where((z & np.uint64(1)) == 0, 1.0, -1.0).astype(np.float64)


def _build_h256_matrix() -> np.ndarray:
    H = np.array([[1.0]], dtype=np.float64)
    for _ in range(8):
        H = np.block([[H, H], [H, -H]])
    return H * (1.0 / 16.0)


H256_MAT = _build_h256_matrix()


def rotate_h256(M: np.ndarray) -> np.ndarray:
    """Apply block-diagonal H_256 with splitmix64 signs along K (K % 256 == 0)."""
    rows, K = M.shape
    if K % 256 != 0:
        raise ValueError(f"K={K} must be a multiple of 256 for rotate_h256")
    signs = splitmix64_signs(K)
    ms = np.asarray(M, dtype=np.float64) * signs[None, :]
    b = ms.reshape(rows, K // 256, 256)
    r = b @ H256_MAT.T
    return r.reshape(rows, K)


def quant_hint8_b256f(M_rot: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact HINT8-B256F symmetric int8 quantization on an H256-rotated matrix.

    Returns (q_i8 [rows, K], scales_f32 [K//256, rows], deq_f64 [rows, K]).
    """
    rows, K = M_rot.shape
    if K % 256 != 0:
        raise ValueError(f"K={K} must be a multiple of 256")
    b = np.asarray(M_rot, dtype=np.float32).reshape(rows, K // 256, 256)
    amax = np.max(np.abs(b), axis=2, keepdims=True)
    scales = np.maximum(amax / np.float32(127.0), np.float32(1e-20)).astype(np.float32)
    inv = np.float32(1.0) / scales
    q = np.clip(np.rint(b * inv), -127.0, 127.0).astype(np.int8)
    deq = (q.astype(np.float64) * scales.astype(np.float64)).reshape(rows, K)
    scales_bm = np.ascontiguousarray(scales[:, :, 0].T, dtype=np.float32)  # [K//256, rows]
    return q.reshape(rows, K), scales_bm, deq


def bf16_round(x: np.ndarray) -> np.ndarray:
    """IEEE-754 RNE rounding from float64/float32 to bfloat16 (returned as float64)."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    u = (u + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return u.view(np.float32).astype(np.float64)


def _nearest_cb(x: np.ndarray, cb: np.ndarray) -> np.ndarray:
    idx = np.argmin(np.abs(x[..., None] - cb), axis=-1)
    return cb[idx]


def quant_mxfp4(W: np.ndarray) -> np.ndarray:
    """OCP MXFP4 baseline: unrotated E2M1, group 32, E8M0 power-of-two scale."""
    rows, K = W.shape
    b = W.reshape(rows, K // 32, 32)
    amax = np.maximum(np.max(np.abs(b), axis=2, keepdims=True), 1e-30)
    s = 2.0 ** (np.floor(np.log2(amax)) - 2.0)
    q = _nearest_cb(b / s, E2M1)
    return (q * s).reshape(rows, K)


def _quant_e4m3_pos_vec(v: np.ndarray) -> np.ndarray:
    v = np.clip(v, 0.0, 448.0)
    out = np.zeros_like(v)
    nz = v > 0
    if not np.any(nz):
        return out
    vn = v[nz]
    e = np.floor(np.log2(vn))
    sub = e < -6
    res = np.empty_like(vn)
    res[sub] = np.round(vn[sub] * 512.0) / 512.0
    step = 2.0 ** (e[~sub] - 3.0)
    res[~sub] = np.round(vn[~sub] / step) * step
    out[nz] = res
    return out


def quant_nvfp4(W: np.ndarray) -> np.ndarray:
    """NVFP4 baseline: unrotated E2M1, group 16, E4M3FN local scale + FP32 tensor scale."""
    rows, K = W.shape
    t_amax = max(float(np.max(np.abs(W))), 1e-30)
    s_g = t_amax / (6.0 * 448.0)
    b = W.reshape(rows, K // 16, 16)
    amax = np.maximum(np.max(np.abs(b), axis=2, keepdims=True), 1e-30)
    s_loc = _quant_e4m3_pos_vec(amax / (6.0 * s_g))
    s = np.maximum(s_g * s_loc, 1e-30)
    q = _nearest_cb(b / s, E2M1)
    return (q * s).reshape(rows, K)


def quant_affine4_g64(W: np.ndarray) -> np.ndarray:
    """Affine-4 (g64, bf16 scale + bias) baseline."""
    rows, K = W.shape
    b = W.reshape(rows, K // 64, 64)
    mn = bf16_round(np.min(b, axis=2, keepdims=True))
    mx = np.max(b, axis=2, keepdims=True)
    sc = bf16_round(np.maximum((mx - mn) / 15.0, 1e-20))
    q = np.clip(np.rint((b - mn) / sc), 0.0, 15.0)
    return (q * sc + mn).reshape(rows, K)


def eval_metrics(ref: np.ndarray, est: np.ndarray) -> Tuple[float, float, float]:
    """Return (sqnr_db, rel_l2, worst_row_rel_l2)."""
    err = ref - est
    ref_norm = float(np.linalg.norm(ref))
    rel = float(np.linalg.norm(err)) / max(ref_norm, 1e-12)
    sqnr = -20.0 * math.log10(max(rel, 1e-12))
    row_ref = np.maximum(np.linalg.norm(ref, axis=1), 1e-12)
    row_rel = np.linalg.norm(err, axis=1) / row_ref
    return sqnr, rel, float(np.max(row_rel))


def make_test_suite(
    seed: int = 42, N: int = 64, K: int = 1024, M: int = 32
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Deterministic 7-regime weight suite + Gaussian and 20x-outlier activations."""
    rng = np.random.default_rng(seed)
    W_gauss = rng.standard_normal((N, K))
    W_t5 = rng.standard_t(5, size=(N, K))
    W_t3 = rng.standard_t(3, size=(N, K))

    W_spike = rng.standard_normal((N, K))
    W_spike[rng.random((N, K)) < 0.005] *= 40.0

    W_hotrow = rng.standard_normal((N, K))
    W_hotrow[rng.random((N, K)) < 0.005] *= 25.0
    W_hotrow[:4, :] *= 12.0

    W_skew = rng.standard_normal((N, K))
    W_skew[:, :256] *= 10.0

    # SparseZero: 20% of 16-weight sub-blocks in both domains zeroed;
    # specifically zero 20% of 16-weight sub-blocks after creating normal weights,
    # and we test rotated/unrotated cleanly by zeroing 20% of 16-weight sub-blocks directly.
    W_sparse = rng.standard_normal((N, K))
    sub_mask = rng.random((N, K // 16)) < 0.20
    W_sparse = W_sparse.reshape(N, K // 16, 16)
    W_sparse[sub_mask] = 0.0
    W_sparse = W_sparse.reshape(N, K)

    weights = {
        "Gauss": W_gauss,
        "t(5)": W_t5,
        "t(3)": W_t3,
        "Spike40x": W_spike,
        "HotRow12x": W_hotrow,
        "SkewK10x": W_skew,
        "SparseZero": W_sparse,
    }

    X_gauss = rng.standard_normal((M, K))
    X_out20x = rng.standard_normal((M, K))
    out_ch = rng.choice(K, size=max(1, K // 100), replace=False)
    X_out20x[:, out_ch] *= 20.0

    activations = {
        "X_gauss": X_gauss,
        "X_out20x": X_out20x,
    }
    return weights, activations
