"""HINT4 (16x16 lookup table) block 4-bit-to-int8 formats on HINT8 (H256 + B256F):
  - HINT4L      (L4G16-H256-B256F):  group_size=16, 256-byte HINT4_LUT_G16  (4.375 bpw)
  - HINT4M      (L4G32-H256-B256F):  group_size=32, 256-byte HINT4_LUT_G32  (4.250 bpw)
  - L4G8        (L4G8-H256-B256F):   group_size=8,  256-byte HINT4_LUT_G8   (4.625 bpw; no kernels)
  - L4G16B      (L4G16B-H256-B256F): group_size=16 + 2b bias, HINT4_LUT_G16B (4.500 bpw; no kernels)
HINT4XL (L4G16M8-H256-B256F, 4.625 bpw) takes its 256-row table from a file (quantize_hint4l.load_m8_lut).

Each 256-weight block uses a single f32 outer scale (identical [K//256, N] layout
to HINT8-B256F), while per-subblock micro-scales (and optional 2-bit bias for L4G16B)
are folded directly into the decoded int8 values in [-127, 127].
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .block_lm16 import LM16_RAW, LM16_SIGMA_SCALE
from .common import bf16_round, splitmix64_signs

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


HINT8_GPTQ_CHUNK = 16  # GPTQ's lazy batch: columns rounded one by one, the error passed on to later columns per chunk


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


def unpack_lut_moe(
    codes: np.ndarray,
    mscales: np.ndarray,
    scales: np.ndarray,
    group_size: int = 16,
    lut: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Decode stacked 3D MoE HINT4 weights -> (q_i8 [E, N, K], deq_f64 [E, N, K])."""
    E, N, half_K = codes.shape
    K = half_K * 2
    n_blk = K // 256
    n_ms = K // 128 if group_size == 8 else n_blk
    q2d, deq2d = unpack_lut_to_int8(
        codes.reshape(E * N, half_K),
        np.ascontiguousarray(mscales.reshape(E * N, n_ms).T),
        np.ascontiguousarray(scales.reshape(E * N, n_blk).T),
        group_size=group_size,
        lut=lut,
    )
    return q2d.reshape(E, N, K), deq2d.reshape(E, N, K)


def unpack_lut_to_int8(
    codes: np.ndarray,
    mscales: np.ndarray,
    scales: np.ndarray,
    group_size: int = 16,
    lut: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Bit-exact decode of L4G{8,16,32}-H256-B256F -> (q_i8 [N, K], deq_f64 [N, K])."""
    rows, half_K = codes.shape
    K = half_K * 2
    if group_size not in (8, 16, 32):
        raise ValueError(f"group_size={group_size} must be 8, 16, or 32")

    lut_i8 = default_lut_for_group(group_size) if lut is None else np.asarray(lut, dtype=np.int8)

    # Unpack weight nibbles -> [N, K // group_size, group_size]
    w_nibs = np.empty((rows, K), dtype=np.int32)
    w_nibs[:, 0::2] = codes & 0x0F
    w_nibs[:, 1::2] = (codes >> 4) & 0x0F
    w_sub = w_nibs.reshape(rows, K // group_size, group_size)

    if int(lut_i8.shape[0]) > 16:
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
