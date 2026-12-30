"""HINT4 (16x16 lookup table) block 4-bit-to-int8 formats on HINT8 (H256 + B256F):
  - HINT4L      (L4G16-H256-B256F):  group_size=16, 256-byte HINT4_LUT_G16  (4.375 bpw)
  - HINT4M      (L4G32-H256-B256F):  group_size=32, 256-byte HINT4_LUT_G32  (4.250 bpw)
  - L4G8        (L4G8-H256-B256F):   group_size=8,  256-byte HINT4_LUT_G8   (4.625 bpw; no kernels)
  - L4G16B      (L4G16B-H256-B256F): group_size=16 + 2b bias, HINT4_LUT_G16B (4.500 bpw; no kernels)
HINT4XL (L4G16M8-H256-B256F, 4.625 bpw) takes its 256-row table from a file (quantize_hint4l.load_m8_lut).

Each 256-weight block uses a single f32 outer scale (identical [K//256, N] layout
to HINT8-B256F), while per-subblock micro-scales (and optional 2-bit bias for L4G16B)
are folded directly into the decoded int8 values in [-127, 127].

This module holds what the rounders share: the tables, GPTQ's float64 factor (_ldlq_factor) and its refusal, and
pack / unpack. The rounding itself runs on the GPU (formats/gpu_lut.round_tensor); the numpy rounders that used to
live here are tests/reference/rounders.py, the checks' reference.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .block_lm16 import LM16_RAW
from .common import bf16_round


# Optimized on 4096 training blocks (seed=1234), verified on held-out seed=42
HINT4_LUT_G16 = np.array([
    [ -36,  -27,  -21,  -16,  -12,   -9,   -5,   -2,    2,    5,    9,   12,   16,   21,   27,   36],
    [ -42,  -32,  -25,  -19,  -14,  -10,   -6,   -2,    2,    6,   10,   14,   19,   25,   32,   42],
    [ -48,  -36,  -28,  -22,  -16,  -11,   -7,   -2,    2,    7,   11,   16,   22,   28,   36,   48],
    [ -54,  -41,  -32,  -25,  -19,  -13,   -8,   -3,    3,    8,   13,   19,   25,   32,   41,   54],
    [ -60,  -45,  -35,  -28,  -21,  -14,   -9,   -3,    3,    9,   14,   21,   28,   35,   45,   60],
    [ -66,  -50,  -39,  -30,  -23,  -16,   -9,   -3,    3,    9,   16,   23,   30,   39,   50,   66],
    [ -72,  -55,  -43,  -33,  -25,  -17,  -10,   -3,    3,   10,   17,   25,   33,   43,   55,   72],
    [ -78,  -59,  -46,  -36,  -27,  -19,  -11,   -4,    4,   11,   19,   27,   36,   46,   59,   78],
    [ -83,  -64,  -50,  -39,  -29,  -20,  -12,   -4,    4,   12,   20,   29,   39,   50,   64,   83],
    [ -90,  -68,  -54,  -42,  -31,  -22,  -13,   -4,    4,   13,   22,   31,   42,   54,   68,   90],
    [-100,  -71,  -57,  -44,  -33,  -23,  -14,   -5,    5,   14,   23,   33,   44,   57,   71,  100],
    [ -94,  -78,  -61,  -47,  -35,  -25,  -15,   -5,    5,   15,   25,   35,   47,   61,   78,   94],
    [-110,  -76,  -64,  -50,  -37,  -26,  -15,   -5,    5,   15,   26,   37,   50,   64,   76,  110],
    [-104,  -84,  -68,  -53,  -40,  -28,  -16,   -5,    5,   16,   28,   40,   53,   68,   84,  104],
    [-117,  -88,  -73,  -56,  -42,  -29,  -17,   -6,    6,   17,   29,   42,   56,   73,   88,  117],
    [-127,  -91,  -75,  -58,  -44,  -31,  -18,   -6,    6,   18,   31,   44,   58,   75,   91,  127],
], dtype=np.int8)

HINT4_LUT_G32 = np.array([
    [ -56,  -42,  -33,  -26,  -19,  -13,   -8,   -3,    3,    8,   13,   19,   26,   33,   42,   56],
    [ -61,  -46,  -36,  -28,  -21,  -15,   -9,   -3,    3,    9,   15,   21,   28,   36,   46,   61],
    [ -65,  -49,  -39,  -30,  -23,  -16,   -9,   -3,    3,    9,   16,   23,   30,   39,   49,   65],
    [ -70,  -53,  -42,  -32,  -24,  -17,  -10,   -3,    3,   10,   17,   24,   32,   42,   53,   70],
    [ -74,  -57,  -44,  -34,  -26,  -18,  -11,   -4,    4,   11,   18,   26,   34,   44,   57,   74],
    [ -80,  -60,  -47,  -37,  -27,  -19,  -11,   -4,    4,   11,   19,   27,   37,   47,   60,   80],
    [ -82,  -64,  -50,  -39,  -29,  -20,  -12,   -4,    4,   12,   20,   29,   39,   50,   64,   82],
    [ -89,  -67,  -53,  -41,  -31,  -21,  -13,   -4,    4,   13,   21,   31,   41,   53,   67,   89],
    [ -92,  -71,  -56,  -43,  -32,  -23,  -13,   -4,    4,   13,   23,   32,   43,   56,   71,   92],
    [ -98,  -75,  -58,  -45,  -34,  -24,  -14,   -5,    5,   14,   24,   34,   45,   58,   75,   98],
    [-103,  -78,  -61,  -47,  -36,  -25,  -15,   -5,    5,   15,   25,   36,   47,   61,   78,  103],
    [-108,  -82,  -64,  -50,  -37,  -26,  -15,   -5,    5,   15,   26,   37,   50,   64,   82,  108],
    [-111,  -88,  -67,  -52,  -39,  -27,  -16,   -5,    5,   16,   27,   39,   52,   67,   88,  111],
    [-127,  -83,  -68,  -54,  -41,  -28,  -17,   -6,    6,   17,   28,   41,   54,   68,   83,  127],
    [-116,  -92,  -72,  -56,  -42,  -29,  -17,   -6,    6,   17,   29,   42,   56,   72,   92,  116],
    [-127,  -97,  -73,  -58,  -44,  -31,  -18,   -6,    6,   18,   31,   44,   58,   73,   97,  127],
], dtype=np.int8)

HINT4_LUT_G8 = np.array([
    [ -25,  -19,  -15,  -12,   -9,   -6,   -4,   -1,    1,    4,    6,    9,   12,   15,   19,   25],
    [ -33,  -24,  -19,  -15,  -11,   -8,   -5,   -2,    2,    5,    8,   11,   15,   19,   24,   33],
    [ -40,  -29,  -23,  -18,  -13,   -9,   -6,   -2,    2,    6,    9,   13,   18,   23,   29,   40],
    [ -47,  -36,  -27,  -21,  -16,  -11,   -6,   -2,    2,    6,   11,   16,   21,   27,   36,   47],
    [ -53,  -41,  -31,  -24,  -18,  -13,   -7,   -2,    2,    7,   13,   18,   24,   31,   41,   53],
    [ -60,  -46,  -36,  -27,  -20,  -14,   -8,   -3,    3,    8,   14,   20,   27,   36,   46,   60],
    [ -67,  -50,  -40,  -30,  -23,  -16,   -9,   -3,    3,    9,   16,   23,   30,   40,   50,   67],
    [ -74,  -56,  -44,  -34,  -25,  -18,  -10,   -3,    3,   10,   18,   25,   34,   44,   56,   74],
    [ -81,  -61,  -48,  -38,  -27,  -19,  -11,   -4,    4,   11,   19,   27,   38,   48,   61,   81],
    [ -87,  -65,  -52,  -41,  -30,  -21,  -12,   -4,    4,   12,   21,   30,   41,   52,   65,   87],
    [ -94,  -71,  -56,  -44,  -33,  -22,  -13,   -4,    4,   13,   22,   33,   44,   56,   71,   94],
    [-102,  -76,  -60,  -47,  -35,  -24,  -14,   -5,    5,   14,   24,   35,   47,   60,   76,  102],
    [-108,  -81,  -64,  -50,  -38,  -26,  -15,   -5,    5,   15,   26,   38,   50,   64,   81,  108],
    [-115,  -87,  -69,  -54,  -40,  -27,  -16,   -5,    5,   16,   27,   40,   54,   69,   87,  115],
    [-121,  -92,  -72,  -56,  -42,  -29,  -17,   -6,    6,   17,   29,   42,   56,   72,   92,  121],
    [-127,  -98,  -76,  -60,  -45,  -31,  -18,   -6,    6,   18,   31,   45,   60,   76,   98,  127],
], dtype=np.int8)

HINT4_LUT_G16B = np.array([
    [ -32,  -24,  -19,  -15,  -11,   -8,   -5,   -2,    2,    5,    8,   11,   15,   19,   24,   32],
    [ -38,  -29,  -22,  -17,  -13,   -9,   -5,   -2,    2,    5,    9,   13,   17,   22,   29,   38],
    [ -43,  -33,  -26,  -20,  -15,  -10,   -6,   -2,    2,    6,   10,   15,   20,   26,   33,   43],
    [ -49,  -37,  -29,  -22,  -17,  -12,   -7,   -2,    2,    7,   12,   17,   22,   29,   37,   49],
    [ -54,  -41,  -32,  -25,  -19,  -13,   -8,   -3,    3,    8,   13,   19,   25,   32,   41,   54],
    [ -60,  -45,  -35,  -27,  -21,  -14,   -8,   -3,    3,    8,   14,   21,   27,   35,   45,   60],
    [ -65,  -49,  -39,  -30,  -23,  -16,   -9,   -3,    3,    9,   16,   23,   30,   39,   49,   65],
    [ -71,  -54,  -42,  -33,  -24,  -17,  -10,   -3,    3,   10,   17,   24,   33,   42,   54,   71],
    [ -76,  -58,  -45,  -35,  -26,  -18,  -11,   -4,    4,   11,   18,   26,   35,   45,   58,   76],
    [ -82,  -62,  -48,  -38,  -28,  -20,  -12,   -4,    4,   12,   20,   28,   38,   48,   62,   82],
    [ -87,  -66,  -52,  -40,  -30,  -21,  -12,   -4,    4,   12,   21,   30,   40,   52,   66,   87],
    [ -93,  -68,  -55,  -43,  -32,  -22,  -13,   -4,    4,   13,   22,   32,   43,   55,   68,   93],
    [ -98,  -72,  -58,  -45,  -34,  -24,  -14,   -5,    5,   14,   24,   34,   45,   58,   72,   98],
    [-104,  -74,  -62,  -48,  -36,  -25,  -15,   -5,    5,   15,   25,   36,   48,   62,   74,  104],
    [-115,  -77,  -65,  -50,  -38,  -26,  -16,   -5,    5,   16,   26,   38,   50,   65,   77,  115],
    [-115,  -84,  -68,  -53,  -40,  -28,  -16,   -5,    5,   16,   28,   40,   53,   68,   84,  115],
], dtype=np.int8)

HINT4_G16B_BIASES = np.array([-12, -4, 4, 12], dtype=np.int8)


def baseline_lut(r_min: float, r_max: float = 1.00) -> np.ndarray:
    """Reference linspace(r_min, r_max, 16) * LM16_RAW int8 LUT."""
    ratios = np.linspace(r_min, r_max, 16, dtype=np.float64)
    return np.round((ratios[:, None] * LM16_RAW[None, :]) / 2.7326 * 127.0).astype(np.int8)


def default_lut_for_group(group_size: int) -> np.ndarray:
    if group_size == 8:
        return HINT4_LUT_G8
    if group_size == 16:
        return HINT4_LUT_G16
    if group_size == 32:
        return HINT4_LUT_G32
    raise ValueError(f"Unsupported group_size={group_size}; expected 8, 16, or 32")


def _pack_tensors_from_assignments(
    idx: np.ndarray,
    m_idx: np.ndarray,
    s_opt: np.ndarray,
    q_i8: np.ndarray,
    rows: int,
    K: int,
    group_size: int,
    bf16_outer: bool,
    n_lut: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack [B, n_sub, group_size] assignments into row-major codes and block-major scales.

    A 16-row table packs 4-bit selectors into u64/u32 units; a 256-row table (HINT4XL, `g16-m8-v1`) stores one u8
    selector per 16-weight group, block-major [K // 16, N].
    """
    n_blk = K // 256
    n_sub = 256 // group_size
    if bf16_outer:
        scales_2d = bf16_round(s_opt.reshape(-1)).reshape(rows, n_blk).astype(np.float32)
    else:
        scales_2d = s_opt.reshape(rows, n_blk).astype(np.float32)
    scales_bm = np.ascontiguousarray(scales_2d.T, dtype=np.float32)  # [K // 256, N]

    idx_pairs = idx.reshape(rows, K // 2, 2)
    codes = (idx_pairs[:, :, 0] | (idx_pairs[:, :, 1] << 4)).astype(np.uint8)

    if n_lut > 16:
        if group_size != 16 or n_lut != 256:
            raise ValueError(f"a {n_lut}-row table needs group_size 16 and 256 rows (HINT4XL), got group_size={group_size}")
        mscales_bm = np.ascontiguousarray(m_idx.reshape(rows, K // 16).T, dtype=np.uint8)
    elif group_size == 8:
        # 32 micro-scales of 4 bits per 256-block -> 2 x uint64 per 256-block -> [K//128, N] u64
        m_dtype = np.uint64
        shifts = (np.arange(16, dtype=m_dtype) * m_dtype(4))[None, :]
        m_packed = np.sum(
            m_idx.reshape(rows * n_blk * 2, 16).astype(m_dtype) << shifts, axis=1, dtype=m_dtype
        ).reshape(rows, n_blk * 2)
        mscales_bm = np.ascontiguousarray(m_packed.T, dtype=m_dtype)
    else:
        m_dtype = np.uint64 if group_size == 16 else np.uint32
        shifts = (np.arange(n_sub, dtype=m_dtype) * m_dtype(4))[None, :]
        m_packed = np.sum(m_idx.reshape(rows * n_blk, n_sub).astype(m_dtype) << shifts, axis=1, dtype=m_dtype).reshape(
            rows, n_blk
        )
        mscales_bm = np.ascontiguousarray(m_packed.T, dtype=m_dtype)

    return codes, mscales_bm, scales_bm, q_i8.reshape(rows, K)


_SYM_LUT_CACHE: dict[bytes, Tuple[np.ndarray, np.ndarray]] = {}


def _get_sym_pos_tables(lut_i8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return cached (lut_pos_idx [16, 256] u8, lut_pos_q [16, 256] f32) for symmetric integer LUTs."""
    key = lut_i8.tobytes()
    cached = _SYM_LUT_CACHE.get(key)
    if cached is not None:
        return cached
    # All entries in pos_cb are integers in [1, 127], so every midpoint between adjacent levels
    # is an exact multiple of 0.5. Evaluating at interval midpoints 0.5*k + 0.25 yields exact
    # nearest-level assignments across (0.5*k, 0.5*(k+1)] for all 16 sub-tables.
    x_rep = np.arange(256, dtype=np.float32) * np.float32(0.5) + np.float32(0.25)
    pos_cb = lut_i8[:, 8:].astype(np.float32)  # [16, 8]
    lut_pos_idx = np.argmin(np.abs(x_rep[None, :, None] - pos_cb[:, None, :]), axis=-1).astype(np.uint8)
    lut_pos_q = np.take_along_axis(pos_cb, lut_pos_idx, axis=1).astype(np.float32)
    _SYM_LUT_CACHE[key] = (lut_pos_idx, lut_pos_q)
    return lut_pos_idx, lut_pos_q


def nearest_level_tables(lut_i8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """For any integer table [n, 16] (sorted or not, symmetric or not): (idx u8 [n, 512], q f64 [n, 512]), each row's
    nearest level (and its index) for the half-unit bins k of [-128, 128), bin k = [-128 + k / 2, -128 + (k + 1) / 2).
    Levels are integers, so every midpoint between two levels is a multiple of 0.5 and each bin has one nearest level.
    (From quantize/ple-ngram-hint4xl 6136bcf: the n-gram table's HINT4XL row format.)"""
    centers = -128.0 + 0.5 * np.arange(512) + 0.25
    lut_f = np.asarray(lut_i8, dtype=np.float64)
    idx = np.argmin(np.abs(centers[None, :, None] - lut_f[:, None, :]), axis=-1).astype(np.uint8)
    return idx, np.take_along_axis(lut_f, idx.astype(np.intp), axis=1)


class GptqFactorError(ValueError):
    """GPTQ's factor of a Hessian block could not be formed at any damping: the block is refused, never rounded
    without GPTQ."""


GPTQ_FACTOR_ATTEMPTS = 5


def _ldlq_factor(H_p: np.ndarray, d_mean: float, damp: float, where: str = "a Hessian block") -> np.ndarray:
    """GPTQ's factor of an ordered, damped Hessian: the upper Cholesky factor R of H_p^-1 (H_p^-1 = R^T R). The one
    owner of the factor for the CPU and the GPU rounding paths.

    R relates to the LDL form H_p = U D U^T (U unit upper) by U^-1[j, b] = R[j, b] / R[j, j], so feeding back
    err_j = (w_j - q_j) / R[j, j] times R[j, b] is LDLQ's linear feedback. On failure it retries with more damping
    (max(damp, 1e-6) x 10^attempt x d_mean); if every attempt fails it raises GptqFactorError naming `where` (an
    identity factor would round the block without GPTQ, unrecorded).
    """
    n = H_p.shape[0]
    cur_damp = 0.0
    for _attempt in range(GPTQ_FACTOR_ATTEMPTS):
        try:
            H_try = H_p if cur_damp == 0.0 else (H_p + np.eye(n) * (cur_damp * d_mean))
            R = np.linalg.cholesky(np.linalg.inv(H_try)).T
            if np.all(np.isfinite(R)):
                return R
        except np.linalg.LinAlgError:
            pass
        cur_damp = max(damp, 1e-6) * (10.0 ** _attempt)
    raise GptqFactorError(
        f"{where}: no Cholesky factor of H^-1 after {GPTQ_FACTOR_ATTEMPTS} dampings (mean diagonal {d_mean:.3e}); "
        "the Hessian is not positive definite. Refused: the block would round without GPTQ")


HINT8_GPTQ_CHUNK = 16  # GPTQ's lazy batch: columns rounded one by one, the error passed on to later columns per chunk


# --- Width-parameterized b256-plane bit-packing (HINT2–HINT6 v2, turbonax #292) ---


def b256_plane_block_bytes(bits: int) -> int:
    """Packed byte count per 256-weight block for b256-plane format (bits in {2, 3, 4, 5, 6})."""
    if bits not in (2, 3, 4, 5, 6):
        raise ValueError(f"b256-plane packing supports bits in {{2, 3, 4, 5, 6}}, got {bits}")
    return 32 * bits


def _pack_2b_pair_interleaved_np(v: np.ndarray) -> np.ndarray:
    """Pack [..., 16, 16] uint8 values in 0..3 -> [..., 64] uint8 (16 groups x 4 bytes, pair-interleaved word order):
      Byte 0 = w0  | (w1<<2)  | (w2<<4)  | (w3<<6)
      Byte 1 = w8  | (w9<<2)  | (w10<<4) | (w11<<6)
      Byte 2 = w4  | (w5<<2)  | (w6<<4)  | (w7<<6)
      Byte 3 = w12 | (w13<<2) | (w14<<4) | (w15<<6)
    """
    b0 = v[..., 0] | (v[..., 1] << 2) | (v[..., 2] << 4) | (v[..., 3] << 6)
    b1 = v[..., 8] | (v[..., 9] << 2) | (v[..., 10] << 4) | (v[..., 11] << 6)
    b2 = v[..., 4] | (v[..., 5] << 2) | (v[..., 6] << 4) | (v[..., 7] << 6)
    b3 = v[..., 12] | (v[..., 13] << 2) | (v[..., 14] << 4) | (v[..., 15] << 6)
    return np.stack((b0, b1, b2, b3), axis=-1).astype(np.uint8).reshape(*v.shape[:-2], 64)


def _unpack_2b_pair_interleaved_np(p: np.ndarray) -> np.ndarray:
    """Inverse of _pack_2b_pair_interleaved_np: [..., 64] uint8 -> [..., 16, 16] uint8 in 0..3."""
    b = p.reshape(*p.shape[:-1], 16, 4)
    out = np.empty((*p.shape[:-1], 16, 16), dtype=np.uint8)
    for k, sh in enumerate((0, 2, 4, 6)):
        out[..., k] = (b[..., 0] >> sh) & 3
        out[..., 4 + k] = (b[..., 2] >> sh) & 3
        out[..., 8 + k] = (b[..., 1] >> sh) & 3
        out[..., 12 + k] = (b[..., 3] >> sh) & 3
    return out


def _pack_1b_sign_np(s: np.ndarray) -> np.ndarray:
    """Pack [..., 16, 16] uint8 1-bit flags -> [..., 32] uint8 (16 groups x 2 bytes uint16 LE, bit j = w_j)."""
    sh = np.arange(8, dtype=np.uint8)
    lo = np.bitwise_or.reduce(s[..., :8] << sh, axis=-1)
    hi = np.bitwise_or.reduce(s[..., 8:] << sh, axis=-1)
    return np.stack((lo, hi), axis=-1).astype(np.uint8).reshape(*s.shape[:-2], 32)


def _unpack_1b_sign_np(p: np.ndarray) -> np.ndarray:
    """Inverse of _pack_1b_sign_np: [..., 32] uint8 -> [..., 16, 16] uint8 in 0..1."""
    b = p.reshape(*p.shape[:-1], 16, 2)
    sh = np.arange(8, dtype=np.uint8)
    lo = (b[..., 0:1] >> sh) & np.uint8(1)
    hi = (b[..., 1:2] >> sh) & np.uint8(1)
    return np.concatenate((lo, hi), axis=-1).astype(np.uint8)


def _pack_4b_nibble_np(lo4: np.ndarray) -> np.ndarray:
    """Pack [..., 16, 16] uint8 4-bit nibbles -> [..., 128] uint8 (even low nibble, odd high nibble)."""
    pairs = lo4.reshape(*lo4.shape[:-2], 128, 2)
    return (pairs[..., 0] | (pairs[..., 1] << np.uint8(4))).astype(np.uint8)


def _unpack_4b_nibble_np(p: np.ndarray) -> np.ndarray:
    """Inverse of _pack_4b_nibble_np: [..., 128] uint8 -> [..., 16, 16] uint8 in 0..15."""
    out = np.empty((*p.shape[:-1], 256), dtype=np.uint8)
    out[..., 0::2] = p & np.uint8(0x0F)
    out[..., 1::2] = (p >> np.uint8(4)) & np.uint8(0x0F)
    return out.reshape(*p.shape[:-1], 16, 16)


def pack_codes_b256_plane(codes_i: np.ndarray, bits: int) -> np.ndarray:
    """Pack integer codes `[..., K]` (`K % 256 == 0`, values in `0..(2^bits - 1)`) into single-tensor `b256-plane`
    `uint8 [..., (K * bits) // 8]`, matching the Metal/Zig HINT3–HINT6 v2 decoders bit-for-bit.

    Per 256-weight block (`16` groups of `16` weights): `[lo_plane || hi_plane]`:
      - bits == 2 (64 B):  lo[0..64) pair-interleaved 2b `code & 3`;  hi empty (single 2-bit plane)
      - bits == 3 (96 B):  lo[0..64) pair-interleaved 2b `code & 3`;  hi[64..96)  1b `(code >> 2) & 1` u16 LE
      - bits == 4 (128 B): lo[0..128) even-lo/odd-hi 4b nibbles;      hi empty (byte-identical to HINT4 v2)
      - bits == 5 (160 B): lo[0..128) even-lo/odd-hi 4b `code & 15`;  hi[128..160) 1b `(code >> 4) & 1` u16 LE
      - bits == 6 (192 B): lo[0..128) even-lo/odd-hi 4b `code & 15`;  hi[128..192) pair-interleaved 2b `(code >> 4) & 3`
    """
    blk_bytes = b256_plane_block_bytes(bits)
    arr = np.asarray(codes_i)
    if arr.ndim < 1 or arr.shape[-1] % 256 != 0:
        raise ValueError(f"pack_codes_b256_plane: last axis of shape {list(arr.shape)} must be a multiple of 256")
    if arr.size > 0:
        max_code = (1 << bits) - 1
        if int(arr.min()) < 0 or int(arr.max()) > max_code:
            raise ValueError(f"pack_codes_b256_plane(bits={bits}): codes outside [0, {max_code}]")
    lead = arr.shape[:-1]
    n_blk = arr.shape[-1] // 256
    c = arr.astype(np.uint8, copy=False).reshape(*lead, n_blk, 16, 16)
    if bits == 2:
        out = _pack_2b_pair_interleaved_np(c & np.uint8(0x03))
    elif bits == 4:
        out = _pack_4b_nibble_np(c & np.uint8(0x0F))
    elif bits == 3:
        lo = _pack_2b_pair_interleaved_np(c & np.uint8(0x03))
        hi = _pack_1b_sign_np((c >> np.uint8(2)) & np.uint8(0x01))
        out = np.concatenate((lo, hi), axis=-1)
    elif bits == 5:
        lo = _pack_4b_nibble_np(c & np.uint8(0x0F))
        hi = _pack_1b_sign_np((c >> np.uint8(4)) & np.uint8(0x01))
        out = np.concatenate((lo, hi), axis=-1)
    else:  # bits == 6
        lo = _pack_4b_nibble_np(c & np.uint8(0x0F))
        hi = _pack_2b_pair_interleaved_np((c >> np.uint8(4)) & np.uint8(0x03))
        out = np.concatenate((lo, hi), axis=-1)
    return np.ascontiguousarray(out.reshape(*lead, n_blk * blk_bytes), dtype=np.uint8)


def unpack_codes_b256_plane(packed_u8: np.ndarray, bits: int) -> np.ndarray:
    """Inverse of `pack_codes_b256_plane`: `uint8 [..., (K * bits) // 8]` -> `uint8 [..., K]`."""
    blk_bytes = b256_plane_block_bytes(bits)
    arr = np.asarray(packed_u8, dtype=np.uint8)
    if arr.ndim < 1 or arr.shape[-1] % blk_bytes != 0:
        raise ValueError(
            f"unpack_codes_b256_plane(bits={bits}): last axis of shape {list(arr.shape)} must be a multiple of {blk_bytes}"
        )
    lead = arr.shape[:-1]
    n_blk = arr.shape[-1] // blk_bytes
    blk = arr.reshape(*lead, n_blk, blk_bytes)
    if bits == 2:
        codes = _unpack_2b_pair_interleaved_np(blk)
    elif bits == 4:
        codes = _unpack_4b_nibble_np(blk)
    elif bits == 3:
        lo = _unpack_2b_pair_interleaved_np(blk[..., :64])
        hi = _unpack_1b_sign_np(blk[..., 64:96])
        codes = lo | (hi << np.uint8(2))
    elif bits == 5:
        lo = _unpack_4b_nibble_np(blk[..., :128])
        hi = _unpack_1b_sign_np(blk[..., 128:160])
        codes = lo | (hi << np.uint8(4))
    else:  # bits == 6
        lo = _unpack_4b_nibble_np(blk[..., :128])
        hi = _unpack_2b_pair_interleaved_np(blk[..., 128:192])
        codes = lo | (hi << np.uint8(4))
    return np.ascontiguousarray(codes.reshape(*lead, n_blk * 256), dtype=np.uint8)


def pack_mscales_g8_m5(sel_u8: np.ndarray) -> np.ndarray:
    """Pack 5-bit G8 selectors `[..., K//8]` (`K % 256 == 0`, values in `0..31`) into split-plane `20 B / 256w`
    `uint8 [..., (K // 256) * 20]`, SSD-streaming aligned (80 KiB / 160 KiB exact 16 KiB pages per Qwen4 expert):
      - bytes [0..16):  32 x 4-bit nibbles `sel & 0xF` (even G8 group low nibble, odd G8 group high nibble)
      - bytes [16..20): 32 x 1-bit top shift bit `(sel >> 4) & 1`, little-endian uint32 bitmask (bit g = group g)
    """
    arr = np.asarray(sel_u8, dtype=np.uint8)
    if arr.ndim < 1 or arr.shape[-1] % 32 != 0:
        raise ValueError(f"pack_mscales_g8_m5: last axis of shape {list(arr.shape)} must be a multiple of 32")
    if arr.size > 0 and int(arr.max()) > 31:
        raise ValueError(f"pack_mscales_g8_m5: selector value {int(arr.max())} > 31")
    lead = arr.shape[:-1]
    n_blk = arr.shape[-1] // 32
    s = arr.reshape(*lead, n_blk, 32)
    lo_pairs = (s & np.uint8(0x0F)).reshape(*lead, n_blk, 16, 2)
    lo = (lo_pairs[..., 0] | (lo_pairs[..., 1] << np.uint8(4))).astype(np.uint8)  # [..., n_blk, 16]
    hi_bits = ((s >> np.uint8(4)) & np.uint8(1)).reshape(*lead, n_blk, 4, 8)
    sh = np.arange(8, dtype=np.uint8)
    hi = np.bitwise_or.reduce(hi_bits << sh, axis=-1).astype(np.uint8)  # [..., n_blk, 4]
    return np.ascontiguousarray(np.concatenate((lo, hi), axis=-1).reshape(*lead, n_blk * 20), dtype=np.uint8)


def unpack_mscales_g8_m5(packed_u8: np.ndarray) -> np.ndarray:
    """Inverse of `pack_mscales_g8_m5`: `uint8 [..., (K // 256) * 20]` -> `uint8 [..., K // 8]` in `0..31`."""
    arr = np.asarray(packed_u8, dtype=np.uint8)
    if arr.ndim < 1 or arr.shape[-1] % 20 != 0:
        raise ValueError(f"unpack_mscales_g8_m5: last axis of shape {list(arr.shape)} must be a multiple of 20")
    lead = arr.shape[:-1]
    n_blk = arr.shape[-1] // 20
    blk = arr.reshape(*lead, n_blk, 20)
    lo_b = blk[..., :16]
    hi_b = blk[..., 16:20]
    lo = np.empty((*lead, n_blk, 32), dtype=np.uint8)
    lo[..., 0::2] = lo_b & np.uint8(0x0F)
    lo[..., 1::2] = (lo_b >> np.uint8(4)) & np.uint8(0x0F)
    sh = np.arange(8, dtype=np.uint8)
    hi = ((hi_b[..., :, None] >> sh) & np.uint8(1)).reshape(*lead, n_blk, 32)
    return np.ascontiguousarray((lo | (hi << np.uint8(4))).reshape(*lead, n_blk * 32), dtype=np.uint8)


def unpack_lut_moe(
    codes: np.ndarray,
    mscales: np.ndarray,
    scales: np.ndarray,
    group_size: int = 16,
    lut: Optional[np.ndarray] = None,
    bits: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Decode stacked 3D MoE HINT2–HINT6 weights -> (q_i8 [E, N, K], deq_f64 [E, N, K])."""
    lut_i8 = default_lut_for_group(group_size) if lut is None else np.asarray(lut, dtype=np.int8)
    if bits is None:
        bits = {4: 2, 8: 3, 16: 4, 32: 5, 64: 6}.get(int(lut_i8.shape[1]), 4)
    E, N, packed_k = codes.shape
    if (packed_k * 8) % bits != 0:
        raise ValueError(f"unpack_lut_moe(bits={bits}): packed_k={packed_k} not divisible by bits/8")
    K = (packed_k * 8) // bits
    n_blk = K // 256
    if int(lut_i8.shape[0]) == 32 and group_size == 8:
        n_ms = n_blk * 20
    elif int(lut_i8.shape[0]) > 16:
        n_ms = K // group_size
    else:
        n_ms = K // 128 if group_size == 8 else n_blk
    q2d, deq2d = unpack_lut_to_int8(
        codes.reshape(E * N, packed_k),
        np.ascontiguousarray(mscales.reshape(E * N, n_ms).T),
        np.ascontiguousarray(scales.reshape(E * N, n_blk).T),
        group_size=group_size,
        lut=lut_i8,
        bits=bits,
    )
    return q2d.reshape(E, N, K), deq2d.reshape(E, N, K)


def unpack_lut_to_int8(
    codes: np.ndarray,
    mscales: np.ndarray,
    scales: np.ndarray,
    group_size: int = 16,
    lut: Optional[np.ndarray] = None,
    bits: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Bit-exact decode of L{2,3,4,5,6}G{8,16,32}-H256-B256F -> (q_i8 [N, K], deq_f64 [N, K])."""
    if group_size not in (8, 16, 32):
        raise ValueError(f"group_size={group_size} must be 8, 16, or 32")

    lut_i8 = default_lut_for_group(group_size) if lut is None else np.asarray(lut, dtype=np.int8)
    if bits is None:
        bits = {4: 2, 8: 3, 16: 4, 32: 5, 64: 6}.get(int(lut_i8.shape[1]), 4)
    if int(lut_i8.shape[1]) != (1 << bits):
        raise ValueError(f"unpack_lut_to_int8: bits={bits} requires lut with {1 << bits} columns, got {lut_i8.shape}")

    rows, packed_k = codes.shape
    if bits == 4:
        K = packed_k * 2
        w_nibs = np.empty((rows, K), dtype=np.int32)
        w_nibs[:, 0::2] = codes & 0x0F
        w_nibs[:, 1::2] = (codes >> 4) & 0x0F
    else:
        w_nibs = unpack_codes_b256_plane(codes, bits).astype(np.int32)
        K = w_nibs.shape[1]
    w_sub = w_nibs.reshape(rows, K // group_size, group_size)

    if int(lut_i8.shape[0]) == 32 and group_size == 8:
        m_nibs = unpack_mscales_g8_m5(np.ascontiguousarray(mscales.T, dtype=np.uint8)).astype(np.int32)
    elif int(lut_i8.shape[0]) > 16:
        m_nibs = np.ascontiguousarray(mscales.T, dtype=np.int32).reshape(rows, K // group_size)
    else:
        # Unpack micro-scale nibbles from block-major mscales:
        # g=8 -> [K//128, N] u64 (16x4b); g=16 -> [K//256, N] u64 (16x4b); g=32 -> [K//256, N] u32 (8x4b).
        m_dtype = np.uint32 if group_size == 32 else np.uint64
        n_pack = 8 if group_size == 32 else 16
        m_blk = mscales.T.astype(m_dtype)[:, :, None]
        shifts = (np.arange(n_pack, dtype=m_dtype) * m_dtype(4))[None, None, :]
        m_nibs = ((m_blk >> shifts) & m_dtype(0x0F)).astype(np.int32).reshape(rows, K // group_size)

    q_i8 = lut_i8[m_nibs[:, :, None], w_sub].reshape(rows, K)
    sc = scales.T[:, :, None].astype(np.float64)  # [N, K // 256, 1]
    deq = (q_i8.astype(np.float64).reshape(rows, K // 256, 256) * sc).reshape(rows, K)
    return q_i8, deq


# --- Option 2: L4G16B (g=16 LUT +-115 + 2-bit signed subblock bias {-12, -4, +4, +12}) ---

_G16B_TABLE_CACHE: dict[bytes, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def _get_g16b_tables(
    lut_i8: np.ndarray, biases_i8: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return cached (lut64_i8 [64,16], lut64_f64 [64,16], bin_idx [64,512] u8, bin_q [64,512] f32)."""
    key = lut_i8.tobytes() + biases_i8.tobytes()
    cached = _G16B_TABLE_CACHE.get(key)
    if cached is not None:
        return cached
    lut64_i16 = lut_i8[:, None, :].astype(np.int16) + biases_i8[None, :, None].astype(np.int16)
    max_abs = int(np.max(np.abs(lut64_i16)))
    if max_abs > 127:
        raise ValueError(f"L4G16B lut+bias overflows int8 range: max_abs={max_abs} > 127")
    lut64_i8 = lut64_i16.astype(np.int8).reshape(64, 16)
    lut64_f64 = lut64_i8.astype(np.float64)
    # Every midpoint between two integers lies on 0.5*k, so evaluating (0.5*k + 0.25) across k in [-256, 255]
    # gives exact nearest-code assignment for all non-half-integer normalized values in (-128, 128).
    x_rep = (np.arange(512, dtype=np.float64) - 256.0) * 0.5 + 0.25
    bin_idx = np.argmin(np.abs(x_rep[None, :, None] - lut64_f64[:, None, :]), axis=-1).astype(np.uint8)
    bin_q = np.take_along_axis(lut64_f64, bin_idx, axis=1).astype(np.float32)
    _G16B_TABLE_CACHE[key] = (lut64_i8, lut64_f64, bin_idx, bin_q)
    return lut64_i8, lut64_f64, bin_idx, bin_q


def _pack_g16b_from_assignments(
    idx: np.ndarray,
    mb_idx: np.ndarray,
    s_opt: np.ndarray,
    q_i8: np.ndarray,
    rows: int,
    K: int,
    bf16_outer: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_blk = K // 256
    scales_flat = s_opt.reshape(rows, n_blk).astype(np.float32)
    if bf16_outer:
        scales_flat = bf16_round(scales_flat)
    scales_bm = np.ascontiguousarray(scales_flat.T, dtype=np.float32)

    idx_2d = idx.reshape(rows, K)
    codes = np.ascontiguousarray((idx_2d[:, 0::2] | (idx_2d[:, 1::2] << 4)).astype(np.uint8))

    mb_blk = mb_idx.reshape(rows * n_blk, 16)
    m_idx = (mb_blk >> 2).astype(np.uint64)
    b_idx = (mb_blk & 0x03).astype(np.uint32)

    m_shifts = (np.arange(16, dtype=np.uint64) * np.uint64(4))[None, :]
    m_packed = np.sum(m_idx << m_shifts, axis=1, dtype=np.uint64).reshape(rows, n_blk)
    mscales_bm = np.ascontiguousarray(m_packed.T, dtype=np.uint64)

    b_shifts = (np.arange(16, dtype=np.uint32) * np.uint32(2))[None, :]
    b_packed = np.sum(b_idx << b_shifts, axis=1, dtype=np.uint32).reshape(rows, n_blk)
    mbiases_bm = np.ascontiguousarray(b_packed.T, dtype=np.uint32)

    return codes, mscales_bm, mbiases_bm, scales_bm, q_i8.reshape(rows, K)


def unpack_lut_g16b_to_int8(
    codes: np.ndarray,
    mscales: np.ndarray,
    mbiases: np.ndarray,
    scales: np.ndarray,
    lut: Optional[np.ndarray] = None,
    biases: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Bit-exact decode of L4G16B-H256-B256F -> (q_i8 [N, K], deq_f64 [N, K])."""
    rows, half_K = codes.shape
    K = half_K * 2
    lut_i8 = HINT4_LUT_G16B if lut is None else np.asarray(lut, dtype=np.int8)
    biases_i8 = HINT4_G16B_BIASES if biases is None else np.asarray(biases, dtype=np.int8)

    w_nibs = np.empty((rows, K), dtype=np.int32)
    w_nibs[:, 0::2] = codes & 0x0F
    w_nibs[:, 1::2] = (codes >> 4) & 0x0F
    w_sub = w_nibs.reshape(rows, K // 16, 16)

    m_blk = mscales.T.astype(np.uint64)[:, :, None]
    m_shifts = (np.arange(16, dtype=np.uint64) * np.uint64(4))[None, None, :]
    m_nibs = ((m_blk >> m_shifts) & np.uint64(0x0F)).astype(np.int32).reshape(rows, K // 16)

    b_blk = mbiases.T.astype(np.uint32)[:, :, None]
    b_shifts = (np.arange(16, dtype=np.uint32) * np.uint32(2))[None, None, :]
    b_nibs = ((b_blk >> b_shifts) & np.uint32(0x03)).astype(np.int32).reshape(rows, K // 16)

    q_i16 = lut_i8[m_nibs[:, :, None], w_sub].astype(np.int16) + biases_i8[b_nibs[:, :, None]].astype(np.int16)
    q_i8 = q_i16.astype(np.int8).reshape(rows, K)
    sc = scales.T[:, :, None].astype(np.float64)
    deq = (q_i8.astype(np.float64).reshape(rows, K // 256, 256) * sc).reshape(rows, K)
    return q_i8, deq


def unpack_lut_moe_g16b(
    codes: np.ndarray,
    mscales: np.ndarray,
    mbiases: np.ndarray,
    scales: np.ndarray,
    lut: Optional[np.ndarray] = None,
    biases: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Decode stacked 3D MoE L4G16B weights -> (q_i8 [E, N, K], deq_f64 [E, N, K])."""
    E, N, half_K = codes.shape
    K = half_K * 2
    n_blk = K // 256
    q2d, deq2d = unpack_lut_g16b_to_int8(
        codes.reshape(E * N, half_K),
        np.ascontiguousarray(mscales.reshape(E * N, n_blk).T),
        np.ascontiguousarray(mbiases.reshape(E * N, n_blk).T),
        np.ascontiguousarray(scales.reshape(E * N, n_blk).T),
        lut=lut,
        biases=biases,
    )
    return q2d.reshape(E, N, K), deq2d.reshape(E, N, K)
