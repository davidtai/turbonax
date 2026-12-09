"""Tier-1 ultra-simple 4-bit-to-int8 prototype: HINT4-LM16 (LM4-H256-B256F, 4.125 bpw).

Replaces HINT8's 8-bit uniform quantizer with a 16-entry symmetric Gaussian Lloyd-Max
int8 codebook, reusing HINT8's exact H256 rotation and [K//256, N] f32 scale layout.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

LM16_RAW = np.array(
    [
        -2.7326,
        -2.0690,
        -1.6180,
        -1.2562,
        -0.9424,
        -0.6568,
        -0.3881,
        -0.1284,
        0.1284,
        0.3881,
        0.6568,
        0.9424,
        1.2562,
        1.6180,
        2.0690,
        2.7326,
    ],
    dtype=np.float64,
)
LM16_I8 = np.round(LM16_RAW / 2.7326 * 127.0).astype(np.int8)
LM16_SIGMA_SCALE = 2.7326 / 127.0


def pack_lm16_b256f(W_rot: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize and pack H256-rotated weights into LM4-H256-B256F.

    Returns (codes [N, K//2] uint8, scales [K//256, N] f32, q_i8 [N, K] int8).
    """
    rows, K = W_rot.shape
    if K % 256 != 0:
        raise ValueError(f"K={K} must be a multiple of 256")
    cb = LM16_I8.astype(np.float64)
    b = np.asarray(W_rot, dtype=np.float64).reshape(rows, K // 256, 256)
    rms = np.maximum(np.sqrt(np.mean(b * b, axis=2, keepdims=True)), 1e-20)
    s0 = rms * LM16_SIGMA_SCALE
    idx = np.argmin(np.abs((b / s0)[..., None] - cb), axis=-1)  # [rows, K//256, 256]
    q_i8 = LM16_I8[idx]
    qf = q_i8.astype(np.float64)
    num = np.sum(b * qf, axis=2, keepdims=True)
    den = np.maximum(np.sum(qf * qf, axis=2, keepdims=True), 1e-20)
    scales = np.maximum(num / den, 1e-20).astype(np.float32)

    idx_flat = idx.reshape(rows, K // 2, 2).astype(np.uint8)
    codes = (idx_flat[:, :, 0] | (idx_flat[:, :, 1] << 4)).astype(np.uint8)
    scales_bm = np.ascontiguousarray(scales[:, :, 0].T, dtype=np.float32)
    return codes, scales_bm, q_i8.reshape(rows, K)


def unpack_lm16_to_int8(codes: np.ndarray, scales: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Decode LM4-H256-B256F -> (q_i8 [N, K], deq_f64 [N, K])."""
    rows, half_K = codes.shape
    K = half_K * 2
    lo = (codes & 0x0F).astype(np.int32)
    hi = ((codes >> 4) & 0x0F).astype(np.int32)
    idx = np.empty((rows, K), dtype=np.int32)
    idx[:, 0::2] = lo
    idx[:, 1::2] = hi
    q_i8 = LM16_I8[idx]
    sc = scales.T[:, :, None].astype(np.float64)
    deq = (q_i8.astype(np.float64).reshape(rows, K // 256, 256) * sc).reshape(rows, K)
    return q_i8, deq
