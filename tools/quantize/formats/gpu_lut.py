"""MLX Metal GPU kernels for HINT4 / HINT8 quantization (fwht H256, scale search, GPTQ's Hessian factor, LDLQ sweep, CD,
scale refit, bitpack), for 256-block and full K x K Hessians."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from .mlx_f32 import check_f32_matmul, mx  # MLX with MLX_ENABLE_TF32=0: f32 matmuls are f32, not TF32
from .job_memory import after_tensor, configure_mlx

from .block_lm16 import LM16_SIGMA_SCALE
from .block_lut import (
    GPTQ_FACTOR_ATTEMPTS,
    HINT4_G16B_BIASES,
    HINT4_LUT_G16B,
    HINT8_GPTQ_CHUNK,
    GptqFactorError,
    _get_g16b_tables,
    b256_plane_block_bytes,
    default_lut_for_group,
)

# Width-matched initial scale factor (Gaussian Lloyd-Max max-level / 127); bits == 4 is LM16_SIGMA_SCALE bit-for-bit.
HINT_SIGMA_SCALE: Dict[int, float] = {
    2: 1.5104 / 127.0,
    3: 2.152 / 127.0,
    4: LM16_SIGMA_SCALE,
    5: 3.263 / 127.0,
    6: 3.750 / 127.0,
}

_LEVELS_TO_BITS: Dict[int, int] = {4: 2, 8: 3, 16: 4, 32: 5, 64: 6}
_HINT_FMT_BITS: Dict[str, int] = {"hint2": 2, "hint3": 3, "hint4": 4, "hint5": 5, "hint6": 6}


def _lut_bits(lut_i8: np.ndarray) -> int:
    if lut_i8.ndim != 2 or int(lut_i8.shape[1]) not in _LEVELS_TO_BITS:
        raise ValueError(f"LUT shape {list(lut_i8.shape)} must be [N_LUT, 2**bits] with bits in {{2, 3, 4, 5, 6}}")
    return _LEVELS_TO_BITS[int(lut_i8.shape[1])]


def build_sorted_lut_u16(lut_i8: np.ndarray) -> np.ndarray:
    """Build [N_LUT, N_LEVELS] uint16 table sorted by (int8_level_asc, code_asc), with duplicate-level runs
    canonicalized to each run's minimum code so branchless binary search matches linear scan bit-for-bit."""
    lut = np.asarray(lut_i8, dtype=np.int8)
    _lut_bits(lut)
    rows, n_lvl = lut.shape
    lvls = lut.astype(np.int32)
    codes = np.broadcast_to(np.arange(n_lvl, dtype=np.int32)[None, :], (rows, n_lvl))
    keys = ((lvls + 128) << 8) | codes
    order = np.argsort(keys, axis=1)
    s_lvls = np.take_along_axis(lvls, order, axis=1)
    s_codes = order.astype(np.uint16)
    for i in range(1, n_lvl):
        dup = s_lvls[:, i] == s_lvls[:, i - 1]
        if np.any(dup):
            s_codes[dup, i] = s_codes[dup, i - 1]
    hi_byte = s_lvls.astype(np.int8).view(np.uint8).astype(np.uint16) << np.uint16(8)
    return np.ascontiguousarray(hi_byte | s_codes, dtype=np.uint16)


_NEAREST_CODE_HEADER = """
template <uint N_LEVELS>
inline ushort nearest_code(float wn, device const ushort* row_sorted) {
    if (!(metal::abs(wn) < 4194304.0f)) {
        ushort best = row_sorted[0];
        float best_d = metal::abs(wn - float(as_type<char>(uchar(best >> 8))));
        uchar best_c = uchar(best & 0xFFu);
        for (uint i = 1u; i < N_LEVELS; ++i) {
            ushort e = row_sorted[i];
            float d = metal::abs(wn - float(as_type<char>(uchar(e >> 8))));
            uchar c = uchar(e & 0xFFu);
            if (d < best_d || (!(d > best_d) && c < best_c)) {
                best = e;
                best_d = d;
                best_c = c;
            }
        }
        return best;
    }
    uint lo = 0u;
    for (uint s = N_LEVELS >> 1; s > 0u; s >>= 1) {
        uint mid = lo + s;
        if (float(as_type<char>(uchar(row_sorted[mid] >> 8))) < wn) {
            lo = mid;
        }
    }
    uint hi = metal::min(lo + 1u, N_LEVELS - 1u);
    ushort e_lo = row_sorted[lo];
    ushort e_hi = row_sorted[hi];
    float d_lo = metal::abs(wn - float(as_type<char>(uchar(e_lo >> 8))));
    float d_hi = metal::abs(wn - float(as_type<char>(uchar(e_hi >> 8))));
    uchar c_lo = uchar(e_lo & 0xFFu);
    uchar c_hi = uchar(e_hi & 0xFFu);
    return (d_hi < d_lo || (d_hi == d_lo && c_hi < c_lo)) ? e_hi : e_lo;
}
"""


def is_gpu_available() -> bool:
    return mx is not None and bool(mx.metal.is_available())


def _require_gpu():
    if not is_gpu_available():
        raise RuntimeError(
            "MLX Metal GPU is not available. GPU quantization requires macOS on Apple Silicon "
            "with MLX installed (pip install -r tools/quantize/requirements.txt)."
        )
    check_f32_matmul()


_KERNEL_CACHE: Dict[Tuple, object] = {}


def _get_fwht_kernel():
    key = ("fwht_h256",)
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]
    src = """
    uint lane = thread_index_in_simdgroup;
    uint vec_id = thread_position_in_grid.y;
    uint n_vec = params[0];
    uint n_blk = params[1];
    if (vec_id >= n_vec) return;

    uint g = vec_id % n_blk;
    uint col0 = g * 256u + lane * 8u;
    uint w_off = vec_id * 256u + lane * 8u;

    float v[8];
    for (uint u = 0; u < 8; ++u) {
        ulong z = ulong(col0 + u) + 0x9E3779B97F4A7C15ULL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        float sgn = (z & 1ULL) == 0ULL ? 1.0f : -1.0f;
        v[u] = W_in[w_off + u] * sgn;
    }

    // Stage 0: stride 1
    for (uint u = 0; u < 8; u += 2) {
        float p = v[u];
        float r = v[u + 1];
        v[u] = p + r;
        v[u + 1] = p - r;
    }
    // Stage 1: stride 2
    for (uint u = 0; u < 8; u += 4) {
        for (uint k = 0; k < 2; ++k) {
            float p = v[u + k];
            float r = v[u + k + 2];
            v[u + k] = p + r;
            v[u + k + 2] = p - r;
        }
    }
    // Stage 2: stride 4
    for (uint k = 0; k < 4; ++k) {
        float p = v[k];
        float r = v[k + 4];
        v[k] = p + r;
        v[k + 4] = p - r;
    }
    // Stages 3..7: strides 8, 16, 32, 64, 128 across lanes
    for (uint s = 0; s < 5; ++s) {
        uint xor_mask = 1u << s;
        bool is_hi = (lane & xor_mask) != 0u;
        for (uint u = 0; u < 8; ++u) {
            float other = simd_shuffle_xor(v[u], xor_mask);
            v[u] = is_hi ? (other - v[u]) : (v[u] + other);
        }
    }

    const float inv16 = 1.0f / 16.0f;
    for (uint u = 0; u < 8; ++u) {
        W_out[w_off + u] = v[u] * inv16;
    }
    """
    kern = mx.fast.metal_kernel(
        name="fwht_h256",
        input_names=["W_in", "params"],
        output_names=["W_out"],
        source=src,
    )
    _KERNEL_CACHE[key] = kern
    return kern


def rotate_h256_gpu(w_f32: np.ndarray) -> np.ndarray:
    """Bit-accurate IEEE f32 radix-2 FWHT (H=256) on Metal GPU via MLX."""
    _require_gpu()
    orig_shape = w_f32.shape
    K = orig_shape[-1]
    if K % 256 != 0:
        raise ValueError(f"K={K} must be a multiple of 256 for rotate_h256_gpu")
    w2d = np.ascontiguousarray(w_f32, dtype=np.float32).reshape(-1, K)
    rows = w2d.shape[0]
    n_blk = K // 256
    out = np.empty_like(w2d)
    kern = _get_fwht_kernel()

    # Process up to 65536 rows (~512 MB max) per GPU dispatch
    max_rows = max(1, min(rows, (131072 // max(n_blk, 1)) or 1))
    for r0 in range(0, rows, max_rows):
        r1 = min(rows, r0 + max_rows)
        rn = r1 - r0
        n_vec = rn * n_blk
        w_mx = mx.array(w2d[r0:r1].reshape(n_vec * 256))
        params_mx = mx.array(np.array([n_vec, n_blk], dtype=np.uint32))
        grid_y = ((n_vec + 7) // 8) * 8
        y_mx = kern(
            inputs=[w_mx, params_mx],
            output_shapes=[(n_vec * 256,)],
            output_dtypes=[mx.float32],
            grid=(32, grid_y, 1),
            threadgroup=(32, 8, 1),
        )[0]
        mx.eval(y_mx)
        out[r0:r1] = np.array(y_mx, copy=False).reshape(rn, K)
        del w_mx, y_mx
    mx.clear_cache()
    return out.reshape(orig_shape)


HINT8_SCALE_FLOOR = np.float32(1e-20)


def _get_hint8_scale_kernel():
    """The F quantizer's scales from block maxima a (docs/formats/hint8.md): s = max(a / 127, f32(1e-20)) and
    inv = 1 / s, each one a correctly rounded f32 division. Metal's division is not correctly rounded, so each quotient
    is corrected: one Newton step from x / y, then of q and its two neighbours the one whose exact residual
    fma(-c, y, x) is least (|x - c y| / y is c's distance to x / y; a quotient by 127, or 1 / s, is never a tie).
    Bit-equal to numpy's correctly rounded f32 division for every finite a >= 0 (tests/round_tensor_test.py scales)."""
    key = ("hint8_scale",)
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]
    header = """
    inline float cr_div(float x, float y) {
        float q = x / y;
        if (q == 0.0f) return 0.0f;
        q = metal::fma(metal::fma(-q, y, x), 1.0f / y, q);
        float best = q;
        float rb = metal::abs(metal::fma(-q, y, x));
        float lo = as_type<float>(as_type<uint>(q) - 1u);
        float hi = as_type<float>(as_type<uint>(q) + 1u);
        float rl = metal::abs(metal::fma(-lo, y, x));
        float rh = metal::abs(metal::fma(-hi, y, x));
        if (rl < rb) { best = lo; rb = rl; }
        if (rh < rb) { best = hi; rb = rh; }
        return best;
    }
    """
    src = """
    uint i = thread_position_in_grid.x;
    if (i >= n_in[0]) return;
    float sc = metal::max(cr_div(a[i], 127.0f), 1e-20f);
    s_out[i] = sc;
    inv_out[i] = cr_div(1.0f, sc);
    """
    kern = mx.fast.metal_kernel(name="hint8_scale", input_names=["a", "n_in"], output_names=["s_out", "inv_out"],
                                source=src, header=header)
    _KERNEL_CACHE[key] = kern
    return kern


def hint8_scale_of_amax(amax):
    """(s, inv) for block maxima amax (an f32 MLX array of any shape): the one owner of HINT8's scale rule."""
    shp = amax.shape
    flat = mx.contiguous(amax.reshape(-1).astype(mx.float32))
    n = int(flat.shape[0])
    s_, inv_ = _get_hint8_scale_kernel()(
        inputs=[flat, mx.array(np.array([n], dtype=np.uint32))],
        output_shapes=[(n,), (n,)], output_dtypes=[mx.float32, mx.float32],
        grid=(((n + 255) // 256) * 256, 1, 1), threadgroup=(256, 1, 1),
    )
    return s_.reshape(shp), inv_.reshape(shp)


def hint8_scales_gpu(rot_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The F quantizer's block scales of H256-rotated weights [..., K] on the GPU: (s, inv) f32 [..., K // 256], a the
    block's max |w| (exact), the scale rule hint8_scale_of_amax's."""
    _require_gpu()
    k = rot_f32.shape[-1]
    blk = mx.array(np.ascontiguousarray(rot_f32, dtype=np.float32)).reshape(*rot_f32.shape[:-1], k // 256, 256)
    s_, inv_ = hint8_scale_of_amax(mx.max(mx.abs(blk), axis=-1))
    mx.eval(s_, inv_)
    return np.array(s_), np.array(inv_)


def quantize_hint8_from_rot_gpu(rot_f32: np.ndarray, is_3d: bool) -> Tuple[np.ndarray, np.ndarray]:
    """HINT8 by RTN (the F quantizer) on already-H256-rotated 2D [N, K] or 3D [E, N, K] weights, all on the GPU: the
    scales (hint8_scale_of_amax), then the codes rint(f32(v x inv)) clipped to [-127, 127] (one f32 multiply, round
    half to even). Returns the RTN layouts: 2D scales [K // 256, N] ([N] when K = 256), 3D [E, N, K // 256]."""
    _require_gpu()
    orig_shape = rot_f32.shape
    K = orig_shape[-1]
    if K % 256 != 0:
        raise ValueError(f"K={K} must be a multiple of 256")
    n_blk = K // 256
    r2d = np.ascontiguousarray(rot_f32, dtype=np.float32).reshape(-1, K)
    total_rows = r2d.shape[0]

    q_all = np.empty((total_rows, K), dtype=np.int8)
    s_all = np.empty((total_rows, n_blk), dtype=np.float32)

    chunk = max(1, min(total_rows, (131072 // max(n_blk, 1)) or 1))
    max_i8 = mx.array(127.0, dtype=mx.float32)
    min_i8 = mx.array(-127.0, dtype=mx.float32)
    for r0 in range(0, total_rows, chunk):
        r1 = min(total_rows, r0 + chunk)
        rn = r1 - r0
        blk = mx.array(r2d[r0:r1].reshape(rn, n_blk, 256))
        s_mx, inv_mx = hint8_scale_of_amax(mx.max(mx.abs(blk), axis=-1))
        q = mx.clip(mx.round(blk * inv_mx[..., None]), min_i8, max_i8).astype(mx.int8).reshape(rn, K)
        mx.eval(q, s_mx)
        q_all[r0:r1] = np.array(q, copy=False)
        s_all[r0:r1] = np.array(s_mx, copy=False)
        del blk, q, s_mx, inv_mx
    mx.clear_cache()

    if is_3d:
        E, N, _ = orig_shape
        return q_all.reshape(E, N, K), np.ascontiguousarray(s_all.reshape(E, N, n_blk), dtype=np.float32)
    if K == 256:
        return q_all, np.ascontiguousarray(s_all.reshape(total_rows), dtype=np.float32)
    return q_all, np.ascontiguousarray(s_all.T, dtype=np.float32)


def hint8_gptq_plan_gpu(H, K: int, damp: float, actorder: bool) -> list:
    """HINT8 GPTQ's Hessian step on the GPU: gpu_gptq_prepare (the one factor owner) with one-column groups, as a plan
    for _hint8_gptq_sweep_gpu: [(cols, R)], cols the original column of each processing position (numpy) and R the
    upper factor of the ordered, damped H^-1 (MLX f32). H: numpy or MLX, full [K, K] (one entry) or 256-block-diagonal
    [K // 256, 256, 256] (one entry per block, each factored and ordered on its own)."""
    _require_gpu()
    n_blk = K // 256
    shape = tuple(H.shape)
    if shape == (K, K):
        Hz, n = H, K
    elif shape == (n_blk, 256, 256):
        Hz, n = H, 256
    else:
        raise ValueError(f"HINT8 GPTQ: H shape {shape}, want ({K}, {K}) or ({n_blk}, 256, 256)")
    Hm = (Hz.astype(mx.float32) if isinstance(Hz, mx.array) else mx.array(np.asarray(Hz, dtype=np.float32))).reshape(-1, n, n)
    p = gpu_gptq_prepare(Hm, damp, actorder, 1, where="a HINT8 Hessian")
    perm = np.array(p["perm"]).astype(np.int64)
    return [(b * n + perm[b], p["r"][b]) for b in range(perm.shape[0])]


def finish_gram_gpu(sums: list, ntok: int, K: int):
    """A Hessian site's H1 from raw x^T x sums on the GPU, in f32 (finish_h1.py's step; MLX_ENABLE_TF32=0): the parts
    added as a pairwise tree, divided by the token count, then the H256 rotation of the Gram,
    B (S H S) B^T (S = splitmix64 signs, B = blockdiag(H256_MAT)) as two batched matmuls, symmetrized.
    sums: f32 [K, K] arrays (numpy or MLX). Returns an MLX f32 [K, K]."""
    from .common import H256_MAT, splitmix64_signs

    _require_gpu()
    parts = [mx.array(np.asarray(x, dtype=np.float32)) if isinstance(x, np.ndarray) else x for x in sums]
    while len(parts) > 1:  # pairwise: ((p0 + p1) + (p2 + p3)) + ...
        parts = [parts[i] + parts[i + 1] if i + 1 < len(parts) else parts[i] for i in range(0, len(parts), 2)]
    H = parts[0] / np.float32(ntok)
    s = mx.array(splitmix64_signs(K).astype(np.float32))
    nb = K // 256
    Bt = mx.array(np.ascontiguousarray(H256_MAT.T, dtype=np.float32))
    Hs = H * s[:, None] * s[None, :]
    R1 = (Hs.reshape(K, nb, 256) @ Bt).reshape(K, K)                       # (S H S) B^T
    R2 = (mx.transpose(R1).reshape(K, nb, 256) @ Bt).reshape(K, K)         # (B (S H S) B^T)^T
    out = 0.5 * (R2 + mx.transpose(R2))
    mx.eval(out)
    return out


HINT8_GPTQ_GPU_ROWS = 1 << 18  # rows per GPU pass of gptq_hint8_rows_gpu (the head: 262,144 x 5,632 f32 = 5.9 GB)


HINT8_SWEEP_OUTER = 256  # positions per outer block of the HINT8 sweep (its buffers are this size, whatever n is)


def _hint8_gptq_sweep_gpu(Wp, R: np.ndarray, blk: np.ndarray, s_t, inv_t, chunk: int = HINT8_GPTQ_CHUNK,
                          outer: int = HINT8_SWEEP_OUTER):
    """The reference's _ldlq_int8_sweep on MLX Metal, transposed: Wp [n, rows] f32 holds the targets in processing
    order (row p of Wp is processing position p), R [n, n] the factor (f32), blk [n] each position's 256-block, s_t /
    inv_t [K // 256, rows] the F scales and their inverses. Each position rounds as the F quantizer does,
    q = clip(rint(f32(w) x inv[block]), -127, 127), and err = (w - q x s) / R[p, p] goes to the rest of its chunk position
    by position, to the later chunks of its outer block in one f32 matmul each (addmm, MLX_ENABLE_TF32=0), and to each
    later outer block when that block starts (left-looking: one [outer, rows] update per earlier block). Every buffer
    is [outer, rows] or smaller and the same sizes recur in every outer block, so MLX's cache reuses them: a shrinking
    buffer per chunk (the form before) left a new size each time and held about 965 GiB of freed buffers on a
    262,144-row head (the m2 panic, 2026-12-20). Returns the codes [n, rows] int8 in processing order (an MLX array)."""
    n = Wp.shape[0]
    Rf = R.astype(mx.float32) if isinstance(R, mx.array) else mx.array(np.asarray(R, dtype=np.float32))
    lo, hi = mx.array(-127.0, dtype=mx.float32), mx.array(127.0, dtype=mx.float32)
    later = mx.array(np.triu(np.ones((chunk, chunk), dtype=np.float32), 1))  # later[j, i] = 1 for i > j
    done = []  # (o0, o1, the errors [o1 - o0, rows]) of the outer blocks already rounded
    q_chunks = []
    for o0 in range(0, n, outer):
        o1 = min(n, o0 + outer)
        rem = Wp[o0:o1]
        for p0, p1, e_blk in done:
            rem = mx.addmm(rem, mx.transpose(Rf[p0:p1, o0:o1]), e_blk, alpha=-1.0, beta=1.0)
        mx.eval(rem)
        block_errs = []
        for c0 in range(o0, o1, chunk):
            c1 = min(o1, c0 + chunk)
            m = c1 - c0
            cur = rem[:m]
            rest = rem[m:]
            qs, errs = [], []
            for j in range(m):
                p = c0 + j
                b = int(blk[p])
                w = cur[j]
                qf = mx.clip(mx.round(w * inv_t[b]), lo, hi)
                qs.append(qf.astype(mx.int8))
                e = (w - qf * s_t[b]) / Rf[p, p]
                errs.append(e)
                if j + 1 < m:
                    # positions j+1.. of the chunk take e x R[p, p+1:c1]; the mask keeps positions <= j as they are
                    coef = Rf[p, c0:c1] * later[j, :m]
                    cur = cur - coef[:, None] * e[None, :]
            e_c = mx.stack(errs)
            q_chunks.append(mx.stack(qs))
            block_errs.append(e_c)
            if c1 < o1:
                rest = mx.addmm(rest, mx.transpose(Rf[c0:c1, c1:o1]), e_c, alpha=-1.0, beta=1.0)
                mx.eval(rest, q_chunks[-1], e_c)
            else:
                mx.eval(q_chunks[-1], e_c)
            rem = rest
        done.append((o0, o1, mx.concatenate(block_errs, axis=0)))
        mx.eval(done[-1][2])
    return mx.concatenate(q_chunks, axis=0)


def gptq_hint8_rows_gpu(
    W_rot: np.ndarray,
    H: np.ndarray,
    damp: float = 0.01,
    actorder: bool = True,
    plan: Optional[list] = None,
    chunk_rows: int = HINT8_GPTQ_GPU_ROWS,
) -> Tuple[np.ndarray, np.ndarray]:
    """HINT8 GPTQ on the GPU (the reference: tests/reference/rounders.py gptq_hint8_rows): the F scales
    (hint8_scales_gpu, a / 127 correctly rounded), the Hessian step (hint8_gptq_plan_gpu: symmetrize, damp x mean
    diagonal, act-order one column at a time, the factor of gpu_gptq_prepare), the lazy batch (HINT8_GPTQ_CHUNK). The
    sweep (the O(rows x K^2) feedback) runs in float32 on MLX Metal (_hint8_gptq_sweep_gpu), where the reference runs
    in float64, so codes can differ by rounding. `plan` (a hint8_gptq_plan_gpu result for this H) lets a caller reuse
    one factor for every tensor that reads the same H.
    Returns (q int8 [rows, K], s f32 [rows, K // 256]), gptq_hint8_rows's layout."""
    _require_gpu()
    rows, K = W_rot.shape
    s, inv = hint8_scales_gpu(W_rot)
    if plan is None:
        plan = hint8_gptq_plan_gpu(H, K, damp, actorder)
    q = np.empty((rows, K), dtype=np.int8)
    step = max(int(chunk_rows), 256)
    for r0 in range(0, rows, step):
        r1 = min(rows, r0 + step)
        Wm = mx.array(np.ascontiguousarray(W_rot[r0:r1], dtype=np.float32))
        s_t = mx.contiguous(mx.transpose(mx.array(s[r0:r1])))
        inv_t = mx.contiguous(mx.transpose(mx.array(inv[r0:r1])))
        for cols, R in plan:
            cols = np.asarray(cols)
            Wp = mx.contiguous(mx.transpose(mx.take(Wm, mx.array(cols.astype(np.int32)), axis=1)))
            qp = _hint8_gptq_sweep_gpu(Wp, R, cols // 256, s_t, inv_t)
            lo = int(cols.min())
            if np.array_equal(np.sort(cols), np.arange(lo, lo + cols.size)):
                # back to the original column order on the GPU (cols covers columns lo .. lo + n - 1)
                back = mx.take(qp, mx.array(np.argsort(cols).astype(np.int32)), axis=0)
                q[r0:r1, lo:lo + cols.size] = np.array(mx.contiguous(mx.transpose(back)))
                del back
            else:
                q[r0:r1, cols] = np.array(mx.contiguous(mx.transpose(qp)))
            del Wp, qp
        del Wm, s_t, inv_t
        mx.clear_cache()
    return q, s


def _get_init_scales_kernel(return_assign: bool):
    key = ("init_scales", return_assign)
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]

    assign_outputs = (
        ""
        if not return_assign
        else """
    if (lane == owner_start) {
        out_m[row_global * (n_blk * N_SUB) + g * N_SUB + sb] = best_sb_m;
    }
    uint best_lut_off = uint(best_sb_m) * N_LEVELS;
    for (uint u = 0; u < W_PER_LANE; ++u) {
        uchar ci = best_idx[u];
        out_idx[w_base + u] = ci;
        out_q[w_base + u] = lut_i8[best_lut_off + uint(ci)];
    }
    """
    )

    src = f"""
    constexpr uint W_PER_LANE = OUTER_BLK / 32;
    constexpr uint N_SUB = OUTER_BLK / GROUP_SIZE;
    constexpr uint LANES_PER_SB = GROUP_SIZE / W_PER_LANE;
    static_assert(BITS >= 2 && BITS <= 6 && N_LEVELS == (1u << BITS), "width");
    constexpr float SIGMA_SCALE =
        (BITS == 2) ? {HINT_SIGMA_SCALE[2]:.12f}f :
        (BITS == 3) ? {HINT_SIGMA_SCALE[3]:.12f}f :
        (BITS == 4) ? {HINT_SIGMA_SCALE[4]:.12f}f :
        (BITS == 5) ? {HINT_SIGMA_SCALE[5]:.12f}f :
                      {HINT_SIGMA_SCALE[6]:.12f}f;

    uint lane = thread_index_in_simdgroup;
    uint r_loc = thread_position_in_grid.y;
    uint h_idx = thread_position_in_grid.z;

    uint total_rows = params[0];
    uint n_blk = params[1];
    uint rows_per_h = params[2];
    uint n_alphas = params[3];
    uint passes = params[4];

    if (r_loc >= rows_per_h) return;
    uint e = h_idx / n_blk;
    uint g = h_idx % n_blk;
    uint row_global = e * rows_per_h + r_loc;
    if (row_global >= total_rows) return;

    uint K = n_blk * OUTER_BLK;
    uint w_base = row_global * K + g * OUTER_BLK + lane * W_PER_LANE;
    uint h_base = h_idx * OUTER_BLK + lane * W_PER_LANE;

    float w[W_PER_LANE];
    float hw[W_PER_LANE];
    float sum_w2 = 0.0f;
    for (uint u = 0; u < W_PER_LANE; ++u) {{
        w[u] = W_rot[w_base + u];
        hw[u] = metal::max(h_diag[h_base + u], 1e-12f);
        sum_w2 += w[u] * w[u];
    }}
    if (LANES_PER_SB >= 2) sum_w2 += simd_shuffle_xor(sum_w2, 1);
    if (LANES_PER_SB >= 4) sum_w2 += simd_shuffle_xor(sum_w2, 2);
    if (LANES_PER_SB >= 8) sum_w2 += simd_shuffle_xor(sum_w2, 4);
    float sub_rms = metal::sqrt(sum_w2 / float(GROUP_SIZE));
    float max_sub_rms = metal::max(simd_max(sub_rms), 1e-20f);
    float s0_base = max_sub_rms * SIGMA_SCALE;

    uint sb = lane / LANES_PER_SB;
    uint owner_start = sb * LANES_PER_SB;

    float best_s_fin = s0_base;
    float best_tot_err = INFINITY;
    uchar best_idx[W_PER_LANE];
    for (uint u = 0; u < W_PER_LANE; ++u) best_idx[u] = 0;
    uchar best_sb_m = 0;

    for (uint ia = 0; ia < n_alphas; ++ia) {{
        float s_cur = s0_base * alphas[ia];
        uchar cur_idx[W_PER_LANE];
        uchar cur_sb_m = 0;
        for (uint p = 0; p < passes; ++p) {{
            float inv_s = 1.0f / s_cur;
            float best_sb_e = INFINITY;
            for (uint m = 0; m < N_LUT; ++m) {{
                float e_lane = 0.0f;
                uchar idx_m[W_PER_LANE];
                uint lut_off = m * N_LEVELS;
                for (uint u = 0; u < W_PER_LANE; ++u) {{
                    float wn = w[u] * inv_s;
                    ushort chosen = nearest_code<N_LEVELS>(wn, lut_sorted + lut_off);
                    uchar bc = uchar(chosen & 0xFFu);
                    float qf = float(as_type<char>(uchar(chosen >> 8)));
                    idx_m[u] = bc;
                    float diff = w[u] - qf * s_cur;
                    e_lane += diff * diff * hw[u];
                }}
                if (LANES_PER_SB >= 2) e_lane += simd_shuffle_xor(e_lane, 1);
                if (LANES_PER_SB >= 4) e_lane += simd_shuffle_xor(e_lane, 2);
                if (LANES_PER_SB >= 8) e_lane += simd_shuffle_xor(e_lane, 4);
                if (e_lane < best_sb_e) {{
                    best_sb_e = e_lane;
                    cur_sb_m = uchar(m);
                    for (uint u = 0; u < W_PER_LANE; ++u) cur_idx[u] = idx_m[u];
                }}
            }}
            cur_sb_m = uchar(simd_shuffle(uint(cur_sb_m), owner_start));
            float num_l = 0.0f;
            float den_l = 0.0f;
            uint lut_off = uint(cur_sb_m) * N_LEVELS;
            for (uint u = 0; u < W_PER_LANE; ++u) {{
                float qt = lut_f[lut_off + uint(cur_idx[u])];
                num_l += hw[u] * w[u] * qt;
                den_l += hw[u] * qt * qt;
            }}
            float num = simd_sum(num_l);
            float den = metal::max(simd_sum(den_l), 1e-20f);
            float s_opt = metal::max(num / den, 1e-20f);
            if (BF16_ROUND_LOOP != 0) {{
                uint ru = as_type<uint>(s_opt);
                uint rlsb = (ru >> 16u) & 1u;
                s_opt = as_type<float>((ru + 0x7FFFu + rlsb) & 0xFFFF0000u);
            }}
            s_cur = s_opt;
        }}
        float err_l = 0.0f;
        uint lut_off = uint(cur_sb_m) * N_LEVELS;
        for (uint u = 0; u < W_PER_LANE; ++u) {{
            float diff = w[u] - lut_f[lut_off + uint(cur_idx[u])] * s_cur;
            err_l += diff * diff * hw[u];
        }}
        float tot_err = simd_sum(err_l);
        if (tot_err < best_tot_err) {{
            best_tot_err = tot_err;
            best_s_fin = s_cur;
            best_sb_m = cur_sb_m;
            for (uint u = 0; u < W_PER_LANE; ++u) best_idx[u] = cur_idx[u];
        }}
    }}
    if (BF16_OUT != 0) {{
        uint ru = as_type<uint>(best_s_fin);
        uint rlsb = (ru >> 16u) & 1u;
        best_s_fin = as_type<float>((ru + 0x7FFFu + rlsb) & 0xFFFF0000u);
    }}
    if (lane == 0) {{
        scales[row_global * n_blk + g] = best_s_fin;
    }}
    {assign_outputs}
    """
    if return_assign:
        kern = mx.fast.metal_kernel(
            name="rtn_pack_lut",
            input_names=["W_rot", "h_diag", "lut_f", "lut_i8", "lut_sorted", "alphas", "params"],
            output_names=["scales", "out_idx", "out_m", "out_q"],
            source=src,
            header=_NEAREST_CODE_HEADER,
        )
    else:
        kern = mx.fast.metal_kernel(
            name="init_scales_h",
            input_names=["W_rot", "h_diag", "lut_f", "lut_sorted", "alphas", "params"],
            output_names=["scales"],
            source=src,
            header=_NEAREST_CODE_HEADER,
        )
    _KERNEL_CACHE[key] = kern
    return kern


# ── GPTQ's sweep and coordinate descent: one kernel each, in processing order ──
#
# Both kernels work on chunks of OUTER_BLK (256; 128 for the n-gram table's B128F rows) columns in processing order
# (act-order: the Hessian's 16-column groups by descending mean diagonal). One simdgroup owns one row of one chunk; each
# lane holds W_PER_LANE consecutive columns, so a group of GROUP_SIZE columns sits on LANES_PER_SB lanes. A dispatch
# covers n_chunk chunks per expert (grid z = expert x chunk):
#   - 256-block Hessians: every 256-block of K is its own chunk, all in one dispatch (the blocks do not couple).
#   - full K x K Hessians: one chunk per dispatch, the chunks in processing order; between dispatches the chunk's
#     feedback to the later columns is one f32 matmul (GPTQ's lazy batch, Frantar et al. 2023), on the GPU.
# Each group takes its scale from its own 256-block (grp_blk: the block of each processing group), so a chunk of a
# full-K order can mix blocks.


def _get_ldlq_sweep_kernel(write_err: bool):
    """GPTQ/LDLQ sweep of HINT3–HINT6 over one chunk (block_lut._ldlq_lut_sweep's steps): per group, the table row
    with the least obs_w-weighted error, then column by column round and feed err = (w - q) / R[j, j] forward through R
    inside the chunk. write_err: also write err (the full-K driver feeds it to the later chunks)."""
    key = ("ldlq_sweep", write_err)
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]
    err_line = "err_out[col0 + j] = err;" if write_err else ""
    src = f"""
    constexpr uint W_PER_LANE = OUTER_BLK / 32;
    constexpr uint N_SUB = OUTER_BLK / GROUP_SIZE;
    constexpr uint LANES_PER_SB = GROUP_SIZE / W_PER_LANE;
    static_assert(LANES_PER_SB >= 1 && LANES_PER_SB <= 8 && LANES_PER_SB * W_PER_LANE == GROUP_SIZE, "chunk shape");
    static_assert(BITS >= 2 && BITS <= 6 && N_LEVELS == (1u << BITS), "width");

    uint lane = thread_index_in_simdgroup;
    uint r_loc = thread_position_in_grid.y;
    uint z = thread_position_in_grid.z;

    uint total_rows = params[0];
    uint n_chunk = params[1];
    uint rows_per_e = params[2];
    uint n_blk = params[3];

    if (r_loc >= rows_per_e) return;
    uint e = z / n_chunk;
    uint c = z % n_chunk;
    uint row = e * rows_per_e + r_loc;
    if (row >= total_rows) return;

    uint KC = n_chunk * OUTER_BLK;
    uint col0 = row * KC + c * OUTER_BLK;
    uint lane_sb = lane / LANES_PER_SB;
    float sg = scales[row * n_blk + grp_blk[z * N_SUB + lane_sb]];
    float inv_sg = 1.0f / metal::max(sg, 1e-20f);

    float w[W_PER_LANE];
    float ow[W_PER_LANE];
    for (uint u = 0; u < W_PER_LANE; ++u) {{
        w[u] = W_in[col0 + lane * W_PER_LANE + u];
        ow[u] = obs_w[z * OUTER_BLK + lane * W_PER_LANE + u];
    }}

    uint l_base = z * OUTER_BLK * OUTER_BLK;

    for (uint sb_p = 0; sb_p < N_SUB; ++sb_p) {{
        uint c0 = sb_p * GROUP_SIZE;
        uint owner_start = sb_p * LANES_PER_SB;

        // The table-row search on all 32 lanes: lane = table slot x LANES_PER_SB + segment, each lane holding the
        // group's segment `seg` (the columns of lane owner_start + seg). Each table's error is summed as the group's
        // own lanes would (a segment, then the xor tree over segments) and the least error wins, ties to the lower
        // row: the same choice as a scan of the rows in order on the group's lanes alone.
        constexpr uint TPP = 32 / LANES_PER_SB;
        uint seg = lane % LANES_PER_SB;
        uint tslot = lane / LANES_PER_SB;
        float gw[W_PER_LANE];
        float gow[W_PER_LANE];
        for (uint u = 0; u < W_PER_LANE; ++u) {{
            gw[u] = simd_shuffle(w[u], owner_start + seg);
            gow[u] = simd_shuffle(ow[u], owner_start + seg);
        }}
        float gsg = simd_shuffle(sg, owner_start);
        float ginv = simd_shuffle(inv_sg, owner_start);
        float best_e = INFINITY;
        uint best_m = 0xFFFFu;
        for (uint m0 = 0; m0 < N_LUT; m0 += TPP) {{
            uint m = m0 + tslot;
            float e_lane = 0.0f;
            if (m < N_LUT) {{
                uint lut_off = m * N_LEVELS;
                for (uint u = 0; u < W_PER_LANE; ++u) {{
                    float wn = gw[u] * ginv;
                    ushort chosen = nearest_code<N_LEVELS>(wn, lut_sorted + lut_off);
                    float qf = float(as_type<char>(uchar(chosen >> 8)));
                    float diff = gw[u] - qf * gsg;
                    e_lane += diff * diff * gow[u];
                }}
            }}
            if (LANES_PER_SB >= 2) e_lane += simd_shuffle_xor(e_lane, 1);
            if (LANES_PER_SB >= 4) e_lane += simd_shuffle_xor(e_lane, 2);
            if (LANES_PER_SB >= 8) e_lane += simd_shuffle_xor(e_lane, 4);
            if (m < N_LUT && e_lane < best_e) {{
                best_e = e_lane;
                best_m = m;
            }}
        }}
        for (uint off = LANES_PER_SB; off < 32u; off <<= 1) {{
            float oe = simd_shuffle_xor(best_e, off);
            uint om = simd_shuffle_xor(best_m, off);
            if (oe < best_e || (oe == best_e && om < best_m)) {{
                best_e = oe;
                best_m = om;
            }}
        }}
        if (best_m == 0xFFFFu) best_m = 0u;
        if (lane == owner_start) {{
            out_m[row * (n_chunk * N_SUB) + c * N_SUB + sb_p] = uchar(best_m);
        }}
        uint lut_off = best_m * N_LEVELS;

        // GROUP_SIZE is a multiple of W_PER_LANE, so j % W_PER_LANE == j_loc % W_PER_LANE: a constant once the loop
        // unrolls, which keeps w[] in registers (a runtime index spills it to the stack)
        _Pragma("clang loop unroll(full)")
        for (uint j_loc = 0; j_loc < GROUP_SIZE; ++j_loc) {{
            uint j = c0 + j_loc;
            uint owner_lane = j / W_PER_LANE;
            uint u_loc = j_loc % W_PER_LANE;
            float err = 0.0f;
            if (lane == owner_lane) {{
                float w_col = w[u_loc];
                float wn = w_col * inv_sg;
                ushort chosen = nearest_code<N_LEVELS>(wn, lut_sorted + lut_off);
                uchar bc = uchar(chosen & 0xFFu);
                char qv = as_type<char>(uchar(chosen >> 8));
                out_idx[col0 + j] = bc;
                out_q[col0 + j] = qv;
                float q_col = float(qv) * sg;
                err = (w_col - q_col) / L_chol[l_base + j * OUTER_BLK + j];
                {err_line}
            }}
            err = simd_broadcast(err, owner_lane);
            uint l_row = l_base + j * OUTER_BLK + lane * W_PER_LANE;
            for (uint u = 0; u < W_PER_LANE; ++u) {{
                uint cl = lane * W_PER_LANE + u;
                if (cl > j) {{
                    w[u] -= err * L_chol[l_row + u];
                }}
            }}
        }}
    }}
    """
    outs = ["out_idx", "out_m", "out_q"] + (["err_out"] if write_err else [])
    kern = mx.fast.metal_kernel(
        name="ldlq_sweep" + ("_err" if write_err else ""),
        input_names=["W_in", "scales", "L_chol", "obs_w", "grp_blk", "lut_sorted", "params"],
        output_names=outs,
        source=src,
        header=_NEAREST_CODE_HEADER,
    )
    _KERNEL_CACHE[key] = kern
    return kern


def _get_cd_kernel(write_dw: bool):
    """One round of GPTQ's coordinate descent over one chunk (block_lut._cd_refine_lut's steps for each group in
    processing order): the joint table-row check against the quadratic loss, then exact column-by-column CD, with the
    Hessian residual R = (W - W_hat) H kept up to date inside the chunk. write_dw: also write each column's change of
    W_hat (the full-K driver feeds dW H to the later chunks' residual)."""
    key = ("cd", write_dw)
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]
    dw_init = "float w_hat0[W_PER_LANE];" if write_dw else ""
    dw_save = "w_hat0[u] = w_hat[u];" if write_dw else ""
    dw_out = "dw_out[w_base + u] = w_hat[u] - w_hat0[u];" if write_dw else ""
    src = f"""
    constexpr uint W_PER_LANE = OUTER_BLK / 32;
    constexpr uint N_SUB = OUTER_BLK / GROUP_SIZE;
    constexpr uint LANES_PER_SB = GROUP_SIZE / W_PER_LANE;
    static_assert(LANES_PER_SB >= 1 && LANES_PER_SB <= 8 && LANES_PER_SB * W_PER_LANE == GROUP_SIZE, "chunk shape");
    static_assert(BITS >= 2 && BITS <= 6 && N_LEVELS == (1u << BITS), "width");

    uint lane = thread_index_in_simdgroup;
    uint sg_id = thread_position_in_threadgroup.y;
    uint r_loc = thread_position_in_grid.y;
    uint z = thread_position_in_grid.z;

    uint total_rows = params[0];
    uint n_chunk = params[1];
    uint rows_per_e = params[2];
    uint n_blk = params[3];

    if (r_loc >= rows_per_e) return;
    uint e = z / n_chunk;
    uint c = z % n_chunk;
    uint row = e * rows_per_e + r_loc;
    if (row >= total_rows) return;

    uint KC = n_chunk * OUTER_BLK;
    uint w_base = row * KC + c * OUTER_BLK + lane * W_PER_LANE;
    uint h_base_2d = z * OUTER_BLK * OUTER_BLK;
    uint lane_sb = lane / LANES_PER_SB;
    float sg = scales[row * n_blk + grp_blk[z * N_SUB + lane_sb]];
    float inv_sg = 1.0f / metal::max(sg, 1e-20f);
    uchar cur_sb_m = in_m[row * (n_chunk * N_SUB) + c * N_SUB + lane_sb];

    uchar c_idx[W_PER_LANE];
    uchar c_q[W_PER_LANE];
    float w_hat[W_PER_LANE];
    float r_vec[W_PER_LANE];
    float h_diag_l[W_PER_LANE];
    {dw_init}

    uint cur_lut_off = uint(cur_sb_m) * N_LEVELS;
    for (uint u = 0; u < W_PER_LANE; ++u) {{
        c_idx[u] = in_idx[w_base + u];
        c_q[u] = uchar(in_q[w_base + u]);
        w_hat[u] = lut_f[cur_lut_off + uint(c_idx[u])] * sg;
        r_vec[u] = R_in[w_base + u];
        h_diag_l[u] = metal::max(H_work[h_base_2d + (lane * W_PER_LANE + u) * OUTER_BLK + (lane * W_PER_LANE + u)], 1e-12f);
        {dw_save}
    }}

    threadgroup float sh_dw[8][OUTER_BLK];  // per table slot, its candidate's change of W_hat over the group
    threadgroup float sh_r[8][32];

    for (uint sb = 0; sb < N_SUB; ++sb) {{
        uint c0 = sb * GROUP_SIZE;
        uint owner_start = sb * LANES_PER_SB;
        bool in_sb = (lane_sb == sb);

        float w_init[W_PER_LANE];
        if (in_sb) {{
            uint local_off = (lane - owner_start) * W_PER_LANE;
            for (uint u = 0; u < W_PER_LANE; ++u) {{
                w_init[u] = w_hat[u];
                sh_r[sg_id][local_off + u] = r_vec[u];
            }}
        }}
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // The table-row check on all 32 lanes: lane = table slot x LANES_PER_SB + segment computes the loss change of
        // its table for its segment of the group (the group's values shuffled from lane owner_start + seg), summed as
        // the group's own lanes would; then the rows are scanned in order with the threshold rule, so the choice is the
        // one a scan on the group's lanes alone makes.
        constexpr uint TPP = 32 / LANES_PER_SB;
        uint seg = lane % LANES_PER_SB;
        uint tslot = lane / LANES_PER_SB;
        uint src_lane = owner_start + seg;
        float g_init[W_PER_LANE];
        float g_r[W_PER_LANE];
        float g_hd[W_PER_LANE];
        for (uint u = 0; u < W_PER_LANE; ++u) {{
            g_init[u] = simd_shuffle(in_sb ? w_init[u] : 0.0f, src_lane);
            g_r[u] = simd_shuffle(r_vec[u], src_lane);
            g_hd[u] = simd_shuffle(h_diag_l[u], src_lane);
        }}
        float gsg = simd_shuffle(sg, owner_start);
        float ginv = simd_shuffle(inv_sg, owner_start);
        uchar orig_m = simd_broadcast(cur_sb_m, owner_start);
        uint best_m_local = orig_m;
        float best_dl = 0.0f;
        uchar cand_idx[W_PER_LANE];
        for (uint u = 0; u < W_PER_LANE; ++u) cand_idx[u] = c_idx[u];
        uint my_seg = lane - owner_start;  // meaningful on the group's lanes

        for (uint m0 = 0; m0 < N_LUT; m0 += TPP) {{
            uint m = m0 + tslot;
            uchar cand_m_idx[W_PER_LANE];
            uint lut_off = (m < N_LUT ? m : 0u) * N_LEVELS;
            for (uint u = 0; u < W_PER_LANE; ++u) {{
                float wt_n = (g_init[u] + g_r[u] / g_hd[u]) * ginv;
                ushort chosen = nearest_code<N_LEVELS>(wt_n, lut_sorted + lut_off);
                uchar bc = uchar(chosen & 0xFFu);
                float qf = float(as_type<char>(uchar(chosen >> 8)));
                cand_m_idx[u] = bc;
                float w_m = qf * gsg;
                sh_dw[sg_id][tslot * GROUP_SIZE + seg * W_PER_LANE + u] = w_m - g_init[u];
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float dl_lane = 0.0f;
            for (uint u = 0; u < W_PER_LANE; ++u) {{
                uint j_loc = seg * W_PER_LANE + u;
                uint j_abs = c0 + j_loc;
                float hc_dw = 0.0f;
                uint h_col_base = h_base_2d + j_abs * OUTER_BLK + c0;
                for (uint k = 0; k < GROUP_SIZE; ++k) {{
                    hc_dw += sh_dw[sg_id][tslot * GROUP_SIZE + k] * H_work[h_col_base + k];
                }}
                float dw_u = sh_dw[sg_id][tslot * GROUP_SIZE + j_loc];
                dl_lane += dw_u * hc_dw - 2.0f * sh_r[sg_id][j_loc] * dw_u;
            }}
            if (LANES_PER_SB >= 2) dl_lane += simd_shuffle_xor(dl_lane, 1);
            if (LANES_PER_SB >= 4) dl_lane += simd_shuffle_xor(dl_lane, 2);
            if (LANES_PER_SB >= 8) dl_lane += simd_shuffle_xor(dl_lane, 4);
            for (uint t = 0; t < TPP; ++t) {{
                float dl_t = simd_shuffle(dl_lane, t * LANES_PER_SB);
                if (m0 + t < N_LUT && dl_t < best_dl - 1e-12f) {{
                    best_dl = dl_t;
                    best_m_local = m0 + t;
                    for (uint u = 0; u < W_PER_LANE; ++u) {{
                        uchar ci = uchar(simd_shuffle(uint(cand_m_idx[u]), t * LANES_PER_SB + (in_sb ? my_seg : 0u)));
                        if (in_sb) cand_idx[u] = ci;
                    }}
                }}
            }}
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }}

        uint new_m = simd_broadcast(best_m_local, owner_start);
        bool m_changed = simd_broadcast((best_dl < -1e-12f) ? 1u : 0u, owner_start) != 0u;
        if (m_changed) {{
            if (in_sb) {{
                cur_sb_m = uchar(new_m);
                uint lut_off = new_m * N_LEVELS;
                for (uint u = 0; u < W_PER_LANE; ++u) {{
                    c_idx[u] = cand_idx[u];
                    c_q[u] = uchar(lut_i8[lut_off + uint(cand_idx[u])]);
                    w_hat[u] = lut_f[lut_off + uint(cand_idx[u])] * sg;
                }}
            }}
            _Pragma("clang loop unroll(full)")
            for (uint j_loc = 0; j_loc < GROUP_SIZE; ++j_loc) {{
                uint j_abs = c0 + j_loc;
                uint olane = j_abs / W_PER_LANE;
                uint u_loc = j_loc % W_PER_LANE;
                float dq = (lane == olane) ? (w_hat[u_loc] - w_init[u_loc]) : 0.0f;
                dq = simd_broadcast(dq, olane);
                if (dq != 0.0f) {{
                    uint h_row = h_base_2d + j_abs * OUTER_BLK + lane * W_PER_LANE;
                    for (uint u = 0; u < W_PER_LANE; ++u) {{
                        r_vec[u] -= dq * H_work[h_row + u];
                    }}
                }}
            }}
        }}

        uint sb_lut_off = new_m * N_LEVELS;
        _Pragma("clang loop unroll(full)")
        for (uint j_loc = 0; j_loc < GROUP_SIZE; ++j_loc) {{
            uint j_abs = c0 + j_loc;
            uint olane = j_abs / W_PER_LANE;
            uint u_loc = j_loc % W_PER_LANE;
            float dq = 0.0f;
            if (lane == olane) {{
                float w_old = w_hat[u_loc];
                float wt_n = (w_old + r_vec[u_loc] / h_diag_l[u_loc]) * inv_sg;
                ushort chosen = nearest_code<N_LEVELS>(wt_n, lut_sorted + sb_lut_off);
                uchar bc = uchar(chosen & 0xFFu);
                char qv = as_type<char>(uchar(chosen >> 8));
                float w_new = float(qv) * sg;
                if (w_new != w_old) {{
                    c_idx[u_loc] = bc;
                    c_q[u_loc] = uchar(qv);
                    w_hat[u_loc] = w_new;
                    dq = w_new - w_old;
                }}
            }}
            dq = simd_broadcast(dq, olane);
            if (dq != 0.0f) {{
                uint h_row = h_base_2d + j_abs * OUTER_BLK + lane * W_PER_LANE;
                for (uint u = 0; u < W_PER_LANE; ++u) {{
                    r_vec[u] -= dq * H_work[h_row + u];
                }}
            }}
        }}
    }}

    if (lane == lane_sb * LANES_PER_SB) {{
        out_m[row * (n_chunk * N_SUB) + c * N_SUB + lane_sb] = cur_sb_m;
    }}
    for (uint u = 0; u < W_PER_LANE; ++u) {{
        out_idx[w_base + u] = c_idx[u];
        out_q[w_base + u] = char(c_q[u]);
        {dw_out}
    }}
    """
    outs = ["out_idx", "out_m", "out_q"] + (["dw_out"] if write_dw else [])
    kern = mx.fast.metal_kernel(
        name="cd_round" + ("_dw" if write_dw else ""),
        input_names=["in_idx", "in_m", "in_q", "R_in", "scales", "H_work", "grp_blk", "lut_f", "lut_i8", "lut_sorted", "params"],
        output_names=outs,
        source=src,
        header=_NEAREST_CODE_HEADER,
    )
    _KERNEL_CACHE[key] = kern
    return kern



# ── GPTQ's Hessian step on the GPU (the one owner, both Hessian forms) ──
#
# symmetrize, damp (damp x mean diagonal), act-order (16-column groups by descending mean diagonal, ties in column
# order: mergesort's order), then R, the upper Cholesky factor of the ordered H^-1 (H^-1 = R^T R), as block_lut's
# _gptq_prepare_full / _gptq_prepare_blocks and _ldlq_factor do in float64. Here all of it is f32 on MLX Metal:
# R = J chol(J H J)^-1 J (J reverses the order: the Cholesky factor of the reversed matrix gives the upper factor of
# H, whose inverse is R), from a recursive Cholesky-and-inverse whose 32 x 32 leaves are one kernel and whose
# off-diagonal work is MLX f32 matmuls.


def _get_chol_inv32_kernel():
    """A batch of SPD 32 x 32 matrices [Z, 32, 32] -> X = chol(A)^-1 (lower), and ok [Z] (every pivot positive and
    finite). One simdgroup per matrix, the matrix in threadgroup memory."""
    key = ("chol_inv32",)
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]
    src = """
    uint lane = thread_position_in_threadgroup.x;
    uint z = threadgroup_position_in_grid.z;
    threadgroup float a[32][33];
    threadgroup float x[32][33];
    uint base = z * 1024u;
    for (uint i = 0; i < 32; ++i) a[i][lane] = A[base + i * 32u + lane];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    bool ok = true;
    for (uint j = 0; j < 32; ++j) {
        float d = a[j][j];
        ok = ok && (d > 0.0f) && metal::isfinite(d);
        float ljj = metal::sqrt(metal::max(d, 1e-30f));
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane > j) a[lane][j] = a[lane][j] / ljj;
        if (lane == j) a[j][j] = ljj;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane > j) {
            float lij = a[lane][j];
            for (uint k = j + 1; k <= lane; ++k) a[lane][k] -= lij * a[k][j];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 32; ++i) {
        float acc = (i == lane) ? 1.0f : 0.0f;
        for (uint k = lane; k < i; ++k) acc -= a[i][k] * x[k][lane];
        x[i][lane] = (i < lane) ? 0.0f : acc / a[i][i];
    }
    for (uint i = 0; i < 32; ++i) X[base + i * 32u + lane] = x[i][lane];
    if (lane == 0) ok_out[z] = ok ? 1u : 0u;
    """
    kern = mx.fast.metal_kernel(name="chol_inv32", input_names=["A"], output_names=["X", "ok_out"], source=src)
    _KERNEL_CACHE[key] = kern
    return kern


def _chol_inv(A, want_l: bool = False):
    """X = chol(A)^-1 (lower) for SPD A [Z, n, n] f32 (n a multiple of 32), and ok [Z]; with want_l, (L, X, ok).
    Recursive: with A = [[A11, .], [A21, A22]], L21 = A21 X11^T, S = A22 - L21 L21^T, X21 = -X22 L21 X11."""
    Z, n, _ = A.shape
    if n % 32:
        raise ValueError(f"_chol_inv: n={n} is not a multiple of 32")
    if n == 32:
        X, ok = _get_chol_inv32_kernel()(
            inputs=[A], output_shapes=[(Z, 32, 32), (Z,)], output_dtypes=[mx.float32, mx.uint32],
            grid=(32, 1, Z), threadgroup=(32, 1, 1),
        )
        if want_l:
            # the leaf's L: the inverse of its X (lower triangular, 32 x 32) by the same kernel on X X^T = (L L^T)^-1
            # would cost precision; instead L = A X^T (exact algebra: A = L L^T, so A X^T = L)
            return mx.tril(mx.matmul(A, X.transpose(0, 2, 1))), X, ok > 0
        return X, ok > 0
    n1 = 32 * ((n // 32 + 1) // 2)
    r11 = _chol_inv(A[:, :n1, :n1], want_l)
    X11, ok1 = r11[-2], r11[-1]
    L21 = mx.matmul(A[:, n1:, :n1], X11.transpose(0, 2, 1))
    S = A[:, n1:, n1:] - mx.matmul(L21, L21.transpose(0, 2, 1))
    r22 = _chol_inv(S, want_l)
    X22, ok2 = r22[-2], r22[-1]
    X21 = -mx.matmul(X22, mx.matmul(L21, X11))
    zero = mx.zeros((Z, n1, n - n1), dtype=mx.float32)
    X = mx.concatenate([mx.concatenate([X11, zero], axis=2), mx.concatenate([X21, X22], axis=2)], axis=1)
    L = None
    if want_l:
        L = mx.concatenate([mx.concatenate([r11[0], zero], axis=2), mx.concatenate([L21, r22[0]], axis=2)], axis=1)
    if n >= 1024:
        mx.eval(X, ok1, ok2, *([L] if want_l else []))
    return (L, X, ok1 & ok2) if want_l else (X, ok1 & ok2)


def gpu_chol_inv(A, want_l: bool = False):
    """_chol_inv for any n: A [Z, n, n] padded with an identity block to a multiple of 32 (the padding decouples, so
    the factor of the corner is exact), the results cut back to n."""
    Z, n, _ = A.shape
    pad = (-n) % 32
    if pad:
        Ap = mx.zeros((Z, n + pad, n + pad), dtype=mx.float32)
        Ap[:, :n, :n] = A
        Ap[:, n:, n:] = mx.eye(pad, dtype=mx.float32)[None]
        A = Ap
    r = _chol_inv(A, want_l)
    if not pad:
        return r
    cut = tuple(x[:, :n, :n] for x in r[:-1])
    return cut + (r[-1],)


def gpu_ldlq_factor(Hp, d_mean, damp: float, where: str = "a Hessian block"):
    """block_lut._ldlq_factor on the GPU, batched: Hp [Z, n, n] f32 (ordered, damped), d_mean [Z] -> R [Z, n, n] f32,
    upper, H_p^-1 = R^T R. A matrix whose factor fails (a pivot not positive, or R not finite) retries with more
    damping, max(damp, 1e-6) x 10^attempt x d_mean, as the CPU factor does; if every attempt fails it raises
    GptqFactorError naming `where` and the matrix."""
    Z, n, _ = Hp.shape
    eye = mx.eye(n, dtype=mx.float32)
    R = None
    done = mx.zeros((Z,), dtype=mx.bool_)
    cur = 0.0
    for attempt in range(GPTQ_FACTOR_ATTEMPTS):
        H_try = Hp if cur == 0.0 else Hp + eye[None] * (cur * d_mean)[:, None, None]
        X, ok = _chol_inv(H_try[:, ::-1, ::-1])
        Rt = X[:, ::-1, ::-1]
        ok = ok & mx.all(mx.isfinite(Rt), axis=(1, 2))
        R = Rt if R is None else mx.where((ok & ~done)[:, None, None], Rt, R)
        done = done | ok
        mx.eval(R, done)
        if bool(mx.all(done).item()):
            return R
        cur = max(damp, 1e-6) * (10.0 ** attempt)
    bad = np.nonzero(~np.array(done))[0].tolist()
    raise GptqFactorError(
        f"{where}: no Cholesky factor of H^-1 for matrix {bad[:8]} of {Z} after {GPTQ_FACTOR_ATTEMPTS} dampings; the "
        "Hessian is not positive definite. Refused: the block would round without GPTQ")


def _desc_order(m):
    """Descending order of m [Z, G] (f32) with ties in index order (numpy's mergesort of -m), as [Z, G] indices: one
    argsort of the 64-bit key (order-preserving bits of -m) << 32 | index, so equal values keep their index order."""
    G = m.shape[-1]
    u = (-m).view(mx.uint32)
    neg = (u >> 31) == 1
    key = mx.where(neg, mx.bitwise_invert(u), u | mx.array(0x80000000, dtype=mx.uint32)).astype(mx.uint64)
    comp = (key << 32) | mx.arange(G, dtype=mx.uint64)[None, :]
    return mx.argsort(comp, axis=1).astype(mx.uint32)


def _take_cols(x, idx):
    """x [Z, r, n] gathered along the last axis by idx [Z, n] (each matrix its own order)."""
    Z, r, n = x.shape
    if Z == 1:
        return mx.take(x, idx[0], axis=2)
    return mx.take_along_axis(x, mx.broadcast_to(idx[:, None, :], (Z, r, n)), axis=2)


def _take_rows(x, idx):
    """x [Z, n, c] gathered along axis 1 by idx [Z, m]."""
    Z, _, c = x.shape
    if Z == 1:
        return mx.take(x, idx[0], axis=1)
    return mx.take_along_axis(x, mx.broadcast_to(idx[:, :, None], (Z, idx.shape[1], c)), axis=1)


def gpu_gptq_prepare(H, damp: float, actorder: bool, group_size: int, where: str = "a Hessian"):
    """GPTQ's Hessian step for a batch H [Z, n, n] (any symmetric f32 MLX array): returns
    {"hp": the damped H in processing order, "r": R in processing order, "obs_w": 1 / R[j, j]^2 [Z, n],
     "perm": processing position -> column [Z, n], "inv": column -> processing position [Z, n],
     "h_diag": max(diag(damped H), 1e-12) in column order [Z, n]}."""
    Z, n, _ = H.shape
    Hs = 0.5 * (H + H.transpose(0, 2, 1))
    dg = mx.diagonal(Hs, axis1=1, axis2=2)
    d_mean = mx.maximum(mx.mean(dg, axis=1), 1e-12)
    eye = mx.eye(n, dtype=mx.float32)
    Hd = Hs + eye[None] * (damp * d_mean)[:, None, None]
    dd = dg + (damp * d_mean)[:, None]
    gidx = mx.arange(group_size, dtype=mx.uint32)
    if actorder:
        order = _desc_order(mx.mean(dd.reshape(Z, n // group_size, group_size), axis=2))
    else:
        order = mx.broadcast_to(mx.arange(n // group_size, dtype=mx.uint32)[None], (Z, n // group_size))
    perm = (order[:, :, None] * group_size + gidx[None, None, :]).reshape(Z, n)
    inv = mx.argsort(perm, axis=1).astype(mx.uint32)
    Hp = _take_rows(_take_cols(Hd, perm), perm)
    mx.eval(Hp, perm, inv, d_mean)
    del Hs, Hd
    R = gpu_ldlq_factor(Hp, d_mean, damp, where)
    rd = mx.diagonal(R, axis1=1, axis2=2)
    obs_w = 1.0 / mx.maximum(rd * rd, 1e-12)
    h_diag = mx.maximum(dd, 1e-12)
    mx.eval(obs_w, h_diag)
    return {"hp": Hp, "r": R, "obs_w": obs_w, "perm": perm, "inv": inv, "h_diag": h_diag}


def _get_spd_solve_kernel():
    """A batch of small SPD systems (A + reg I) x = b, A [S, N, N] (N = NB, a compile-time constant: the 256-blocks of
    K), one simdgroup each: Cholesky in device scratch, then the two triangular solves. ok [S]: every pivot positive and
    finite (else the caller keeps the old scales, as the CPU refit does on a singular system)."""
    key = ("spd_solve",)
    if key in _KERNEL_CACHE:
        return _KERNEL_CACHE[key]
    src = """
    uint lane = thread_index_in_simdgroup;
    uint s = thread_position_in_grid.y;
    if (s >= params[0]) return;
    uint base = s * NB * NB;
    float rg = reg[s];
    for (uint i = lane; i < NB * NB; i += 32) Ls[base + i] = A[base + i];
    simdgroup_barrier(mem_flags::mem_device);
    bool ok = true;
    for (uint j = 0; j < NB; ++j) {
        float part = 0.0f;
        for (uint k = lane; k < j; k += 32) { float v = Ls[base + j * NB + k]; part += v * v; }
        float d = Ls[base + j * NB + j] + rg - simd_sum(part);
        ok = ok && (d > 0.0f) && metal::isfinite(d);
        float ljj = metal::sqrt(metal::max(d, 1e-30f));
        for (uint i = j + 1 + lane; i < NB; i += 32) {
            float acc = 0.0f;
            for (uint k = 0; k < j; ++k) acc += Ls[base + i * NB + k] * Ls[base + j * NB + k];
            Ls[base + i * NB + j] = (Ls[base + i * NB + j] - acc) / ljj;
        }
        simdgroup_barrier(mem_flags::mem_device);
        if (lane == 0) Ls[base + j * NB + j] = ljj;
        simdgroup_barrier(mem_flags::mem_device);
    }
    uint xb = s * NB;
    for (uint j = 0; j < NB; ++j) {
        float part = 0.0f;
        for (uint k = lane; k < j; k += 32) part += Ls[base + j * NB + k] * x[xb + k];
        float yj = (b[xb + j] - simd_sum(part)) / Ls[base + j * NB + j];
        if (lane == 0) x[xb + j] = yj;
        simdgroup_barrier(mem_flags::mem_device);
    }
    for (int j = int(NB) - 1; j >= 0; --j) {
        float part = 0.0f;
        for (uint k = uint(j) + 1 + lane; k < NB; k += 32) part += Ls[base + k * NB + uint(j)] * x[xb + k];
        float xj = (x[xb + uint(j)] - simd_sum(part)) / Ls[base + uint(j) * NB + uint(j)];
        simdgroup_barrier(mem_flags::mem_device);
        if (lane == 0) x[xb + uint(j)] = xj;
        simdgroup_barrier(mem_flags::mem_device);
    }
    if (lane == 0) ok_out[s] = ok ? 1u : 0u;
    """
    kern = mx.fast.metal_kernel(
        name="spd_solve", input_names=["A", "b", "reg", "params"], output_names=["x", "ok_out", "Ls"], source=src
    )
    _KERNEL_CACHE[key] = kern
    return kern


def _spd_solve(A, b, reg):
    """(A + reg I) x = b for A [S, N, N], b [S, N], reg [S] -> (x [S, N], ok [S])."""
    S, N, _ = A.shape
    x, ok, _ls = _get_spd_solve_kernel()(
        inputs=[A, b, reg, mx.array(np.array([S], dtype=np.uint32))],
        template=[("NB", N)],
        output_shapes=[(S, N), (S,), (S, N, N)],
        output_dtypes=[mx.float32, mx.uint32, mx.float32],
        grid=(32, S, 1),
        threadgroup=(32, 1, 1),
    )
    return x, ok > 0


def _pack_2b_pair_interleaved_mx(v):
    """MLX GPU mirror of block_lut._pack_2b_pair_interleaved_np: [..., 16, 16] u8 in 0..3 -> [..., 64] u8."""
    s2 = mx.array(2, dtype=mx.uint8)
    s4 = mx.array(4, dtype=mx.uint8)
    s6 = mx.array(6, dtype=mx.uint8)
    b0 = mx.bitwise_or(
        mx.bitwise_or(v[..., 0], mx.left_shift(v[..., 1], s2)),
        mx.bitwise_or(mx.left_shift(v[..., 2], s4), mx.left_shift(v[..., 3], s6)),
    )
    b1 = mx.bitwise_or(
        mx.bitwise_or(v[..., 8], mx.left_shift(v[..., 9], s2)),
        mx.bitwise_or(mx.left_shift(v[..., 10], s4), mx.left_shift(v[..., 11], s6)),
    )
    b2 = mx.bitwise_or(
        mx.bitwise_or(v[..., 4], mx.left_shift(v[..., 5], s2)),
        mx.bitwise_or(mx.left_shift(v[..., 6], s4), mx.left_shift(v[..., 7], s6)),
    )
    b3 = mx.bitwise_or(
        mx.bitwise_or(v[..., 12], mx.left_shift(v[..., 13], s2)),
        mx.bitwise_or(mx.left_shift(v[..., 14], s4), mx.left_shift(v[..., 15], s6)),
    )
    return mx.stack([b0, b1, b2, b3], axis=-1).reshape(*v.shape[:-2], 64)


def _unpack_2b_pair_interleaved_mx(p):
    """MLX GPU inverse of _pack_2b_pair_interleaved_mx: [..., 64] u8 -> [..., 16, 16] u8 in 0..3."""
    b = p.reshape(*p.shape[:-1], 16, 4)
    sh = mx.array([0, 2, 4, 6], dtype=mx.uint8)
    m3 = mx.array(3, dtype=mx.uint8)
    g0 = mx.bitwise_and(mx.right_shift(b[..., 0:1], sh), m3)
    g1 = mx.bitwise_and(mx.right_shift(b[..., 2:3], sh), m3)
    g2 = mx.bitwise_and(mx.right_shift(b[..., 1:2], sh), m3)
    g3 = mx.bitwise_and(mx.right_shift(b[..., 3:4], sh), m3)
    return mx.concatenate([g0, g1, g2, g3], axis=-1)


def _pack_1b_sign_mx(s):
    """MLX GPU mirror of block_lut._pack_1b_sign_np: [..., 16, 16] u8 in 0..1 -> [..., 32] u8."""
    sh = mx.arange(8, dtype=mx.uint8)
    lo = mx.sum(mx.left_shift(s[..., :8], sh), axis=-1).astype(mx.uint8)
    hi = mx.sum(mx.left_shift(s[..., 8:], sh), axis=-1).astype(mx.uint8)
    return mx.stack([lo, hi], axis=-1).reshape(*s.shape[:-2], 32)


def _unpack_1b_sign_mx(p):
    """MLX GPU inverse of _pack_1b_sign_mx: [..., 32] u8 -> [..., 16, 16] u8 in 0..1."""
    b = p.reshape(*p.shape[:-1], 16, 2)
    sh = mx.arange(8, dtype=mx.uint8)
    m1 = mx.array(1, dtype=mx.uint8)
    lo = mx.bitwise_and(mx.right_shift(b[..., 0:1], sh), m1)
    hi = mx.bitwise_and(mx.right_shift(b[..., 1:2], sh), m1)
    return mx.concatenate([lo, hi], axis=-1)


def _pack_4b_nibble_mx(lo4):
    """MLX GPU mirror of block_lut._pack_4b_nibble_np: [..., 16, 16] u8 in 0..15 -> [..., 128] u8."""
    pairs = lo4.reshape(*lo4.shape[:-2], 128, 2)
    return mx.bitwise_or(pairs[..., 0], mx.left_shift(pairs[..., 1], mx.array(4, dtype=mx.uint8)))


def _unpack_4b_nibble_mx(p):
    """MLX GPU inverse of _pack_4b_nibble_mx: [..., 128] u8 -> [..., 16, 16] u8 in 0..15."""
    lo = mx.bitwise_and(p, mx.array(0x0F, dtype=mx.uint8))
    hi = mx.bitwise_and(mx.right_shift(p, mx.array(4, dtype=mx.uint8)), mx.array(0x0F, dtype=mx.uint8))
    return mx.stack([lo, hi], axis=-1).reshape(*p.shape[:-1], 16, 16)


def pack_codes_b256_plane_gpu(codes_mx, bits: int):
    """MLX GPU `b256-plane` packer matching `block_lut.pack_codes_b256_plane` bit-for-bit."""
    _require_gpu()
    blk_bytes = b256_plane_block_bytes(bits)
    arr = codes_mx if isinstance(codes_mx, mx.array) else mx.array(np.asarray(codes_mx, dtype=np.uint8))
    if arr.ndim < 1 or arr.shape[-1] % 256 != 0:
        raise ValueError(f"pack_codes_b256_plane_gpu: last axis of shape {list(arr.shape)} must be a multiple of 256")
    lead = arr.shape[:-1]
    n_blk = arr.shape[-1] // 256
    c = arr.astype(mx.uint8).reshape(*lead, n_blk, 16, 16)
    if bits == 2:
        out = _pack_2b_pair_interleaved_mx(mx.bitwise_and(c, mx.array(0x03, dtype=mx.uint8)))
    elif bits == 4:
        out = _pack_4b_nibble_mx(mx.bitwise_and(c, mx.array(0x0F, dtype=mx.uint8)))
    elif bits == 3:
        lo = _pack_2b_pair_interleaved_mx(mx.bitwise_and(c, mx.array(0x03, dtype=mx.uint8)))
        hi = _pack_1b_sign_mx(mx.bitwise_and(mx.right_shift(c, mx.array(2, dtype=mx.uint8)), mx.array(0x01, dtype=mx.uint8)))
        out = mx.concatenate([lo, hi], axis=-1)
    elif bits == 5:
        lo = _pack_4b_nibble_mx(mx.bitwise_and(c, mx.array(0x0F, dtype=mx.uint8)))
        hi = _pack_1b_sign_mx(mx.bitwise_and(mx.right_shift(c, mx.array(4, dtype=mx.uint8)), mx.array(0x01, dtype=mx.uint8)))
        out = mx.concatenate([lo, hi], axis=-1)
    else:  # bits == 6
        lo = _pack_4b_nibble_mx(mx.bitwise_and(c, mx.array(0x0F, dtype=mx.uint8)))
        hi = _pack_2b_pair_interleaved_mx(mx.bitwise_and(mx.right_shift(c, mx.array(4, dtype=mx.uint8)), mx.array(0x03, dtype=mx.uint8)))
        out = mx.concatenate([lo, hi], axis=-1)
    return out.reshape(*lead, n_blk * blk_bytes)


def unpack_codes_b256_plane_gpu(packed_mx, bits: int):
    """MLX GPU `b256-plane` unpacker matching `block_lut.unpack_codes_b256_plane` bit-for-bit."""
    _require_gpu()
    blk_bytes = b256_plane_block_bytes(bits)
    arr = packed_mx if isinstance(packed_mx, mx.array) else mx.array(np.asarray(packed_mx, dtype=np.uint8))
    if arr.ndim < 1 or arr.shape[-1] % blk_bytes != 0:
        raise ValueError(
            f"unpack_codes_b256_plane_gpu(bits={bits}): last axis of shape {list(arr.shape)} must be a multiple of {blk_bytes}"
        )
    lead = arr.shape[:-1]
    n_blk = arr.shape[-1] // blk_bytes
    blk = arr.astype(mx.uint8).reshape(*lead, n_blk, blk_bytes)
    if bits == 2:
        codes = _unpack_2b_pair_interleaved_mx(blk)
    elif bits == 4:
        codes = _unpack_4b_nibble_mx(blk)
    elif bits == 3:
        lo = _unpack_2b_pair_interleaved_mx(blk[..., :64])
        hi = _unpack_1b_sign_mx(blk[..., 64:96])
        codes = mx.bitwise_or(lo, mx.left_shift(hi, mx.array(2, dtype=mx.uint8)))
    elif bits == 5:
        lo = _unpack_4b_nibble_mx(blk[..., :128])
        hi = _unpack_1b_sign_mx(blk[..., 128:160])
        codes = mx.bitwise_or(lo, mx.left_shift(hi, mx.array(4, dtype=mx.uint8)))
    else:  # bits == 6
        lo = _unpack_4b_nibble_mx(blk[..., :128])
        hi = _unpack_2b_pair_interleaved_mx(blk[..., 128:192])
        codes = mx.bitwise_or(lo, mx.left_shift(hi, mx.array(4, dtype=mx.uint8)))
    return codes.reshape(*lead, n_blk * 256)


def _pack_outputs_on_gpu(
    idx_mx,
    m_mx,
    q_mx,
    scales_mx,
    rows: int,
    K: int,
    group_size: int,
    outer_blk: int = 256,
    is_g16b: bool = False,
    n_lut: int = 16,
    bits: int = 4,
) -> Tuple[np.ndarray, ...]:
    """Pack uint8 codes (nibble for 4-bit / b256-plane for 3/4/5/6-bit) and block-major micro-scales/biases on GPU."""
    n_blk = K // outer_blk
    if bits == 4:
        idx_2d = idx_mx.reshape(rows, K // 2, 2).astype(mx.uint8)
        codes_mx = mx.bitwise_or(idx_2d[:, :, 0], mx.left_shift(idx_2d[:, :, 1], mx.array(4, dtype=mx.uint8)))
    else:
        if outer_blk != 256 or is_g16b:
            raise ValueError(f"_pack_outputs_on_gpu(bits={bits}): b256-plane requires outer_blk=256 and is_g16b=False")
        codes_mx = pack_codes_b256_plane_gpu(idx_mx.reshape(rows, K), bits)
    scales_bm_mx = mx.transpose(scales_mx.reshape(rows, n_blk))

    if is_g16b:
        mb_blk = m_mx.reshape(rows * n_blk, 16)
        m_sub = mx.right_shift(mb_blk, mx.array(2, dtype=mx.uint8)).astype(mx.uint64)
        b_sub = mx.bitwise_and(mb_blk, mx.array(0x03, dtype=mx.uint8)).astype(mx.uint32)
        m_sh = (mx.arange(16, dtype=mx.uint64) * 4)[None, :]
        b_sh = (mx.arange(16, dtype=mx.uint32) * 2)[None, :]
        msc_bm_mx = mx.transpose(mx.sum(mx.left_shift(m_sub, m_sh), axis=1).astype(mx.uint64).reshape(rows, n_blk))
        mbi_bm_mx = mx.transpose(mx.sum(mx.left_shift(b_sub, b_sh), axis=1).astype(mx.uint32).reshape(rows, n_blk))
        mx.eval(codes_mx, msc_bm_mx, mbi_bm_mx, scales_bm_mx, q_mx)
        return (
            np.ascontiguousarray(np.array(codes_mx, copy=False)),
            np.ascontiguousarray(np.array(msc_bm_mx, copy=False), dtype=np.uint64),
            np.ascontiguousarray(np.array(mbi_bm_mx, copy=False), dtype=np.uint32),
            np.ascontiguousarray(np.array(scales_bm_mx, copy=False), dtype=np.float32),
            np.ascontiguousarray(np.array(q_mx, copy=False), dtype=np.int8),
        )

    n_sub = outer_blk // group_size
    if n_lut == 32 and group_size == 8 and outer_blk == 256:
        # HINT2 G8 4s x 8d (5-bit selector/8w -> split-plane 20 B/256w: lo[0..16) u4 nibbles || hi[16..20) u32 LE mask).
        m_dtype_np = np.uint8
        s = m_mx.reshape(rows, n_blk, 32).astype(mx.uint8)
        lo_p = mx.bitwise_and(s, mx.array(0x0F, dtype=mx.uint8)).reshape(rows, n_blk, 16, 2)
        lo = mx.bitwise_or(lo_p[..., 0], mx.left_shift(lo_p[..., 1], mx.array(4, dtype=mx.uint8)))
        hi_b = mx.bitwise_and(mx.right_shift(s, mx.array(4, dtype=mx.uint8)), mx.array(1, dtype=mx.uint8)).reshape(rows, n_blk, 4, 8)
        sh = mx.arange(8, dtype=mx.uint8)[None, None, None, :]
        hi = mx.sum(mx.left_shift(hi_b, sh), axis=-1).astype(mx.uint8)
        msc_bm_mx = mx.transpose(mx.concatenate([lo, hi], axis=-1).reshape(rows, n_blk * 20))
    elif n_lut > 16:
        m_dtype_np = np.uint8
        msc_bm_mx = mx.transpose(m_mx.reshape(rows, n_blk * n_sub).astype(mx.uint8))
    elif group_size == 8 and outer_blk == 256:
        m_dtype_mx = mx.uint64
        m_dtype_np = np.uint64
        m_sh = (mx.arange(16, dtype=mx.uint64) * 4)[None, :]
        m_pack = mx.sum(mx.left_shift(m_mx.reshape(rows * n_blk * 2, 16).astype(mx.uint64), m_sh), axis=1).astype(mx.uint64)
        msc_bm_mx = mx.transpose(m_pack.reshape(rows, n_blk * 2))
    else:
        m_dtype_mx = mx.uint64 if n_sub == 16 else mx.uint32
        m_dtype_np = np.uint64 if n_sub == 16 else np.uint32
        m_sh = (mx.arange(n_sub, dtype=m_dtype_mx) * 4)[None, :]
        m_pack = mx.sum(mx.left_shift(m_mx.reshape(rows * n_blk, n_sub).astype(m_dtype_mx), m_sh), axis=1).astype(m_dtype_mx)
        msc_bm_mx = mx.transpose(m_pack.reshape(rows, n_blk))

    mx.eval(codes_mx, msc_bm_mx, scales_bm_mx, q_mx)
    return (
        np.ascontiguousarray(np.array(codes_mx, copy=False)),
        np.ascontiguousarray(np.array(msc_bm_mx, copy=False), dtype=m_dtype_np),
        np.ascontiguousarray(np.array(scales_bm_mx, copy=False), dtype=np.float32),
        np.ascontiguousarray(np.array(q_mx, copy=False), dtype=np.int8),
    )


def _bf16_round_mx(x_mx):
    u = x_mx.view(mx.uint32)
    lsb = mx.bitwise_and(mx.right_shift(u, mx.array(16, dtype=mx.uint32)), mx.array(1, dtype=mx.uint32))
    u = mx.bitwise_and(u + mx.array(0x7FFF, dtype=mx.uint32) + lsb, mx.array(0xFFFF0000, dtype=mx.uint32))
    return u.view(mx.float32)


def gpu_gptq_factors(
    H: np.ndarray, group_size: int, outer_blk: int, damp: float, actorder: bool, n_blk: int, where: str = "a Hessian",
) -> Dict[str, object]:
    """GPTQ's Hessian step on the GPU for one tensor or bank, K = n_blk x outer_blk:
      - 256-block form ("blocks"): H [n_blk, b, b] (shared), [E, n_blk, b, b] (per expert), or [b, b] when n_blk == 1;
      - full form ("full", n_blk > 1): H [K, K] (shared) or [E, K, K] (per expert).
    The rows of a call are expert-major: rows / e_cnt rows per expert. Processing order: the blocks in order, act-order
    inside each block ("blocks"), or act-order over all K ("full")."""
    _require_gpu()
    K = n_blk * outer_blk
    sh = tuple(np.shape(H))
    if n_blk > 1 and (sh == (K, K) or (len(sh) == 3 and sh[1:] == (K, K))):
        form, n = "full", K
    elif (
        (n_blk == 1 and sh == (outer_blk, outer_blk))
        or (len(sh) == 3 and sh[1:] == (outer_blk, outer_blk) and sh[0] % n_blk == 0)
        or (len(sh) == 4 and sh[1:] == (n_blk, outer_blk, outer_blk))
    ):
        form, n = "blocks", outer_blk
    else:
        raise ValueError(
            f"{where}: Hessian shape {list(sh)} is neither 256-block ([{n_blk}, {outer_blk}, {outer_blk}], "
            f"[E, {n_blk}, {outer_blk}, {outer_blk}], or [{outer_blk}, {outer_blk}] for n_blk=1) "
            f"nor full K x K ([{K}, {K}] or [E, {K}, {K}]) for K={K}")
    H_mx = mx.array(np.ascontiguousarray(H, dtype=np.float32)).reshape(-1, n, n)
    p = gpu_gptq_prepare(H_mx, damp, actorder, group_size, where)
    del H_mx
    Z = p["perm"].shape[0]
    e_cnt = Z if form == "full" else Z // n_blk
    n_sub = outer_blk // group_size
    if form == "full":
        gperm = p["perm"]
        grp_blk = (gperm[:, ::group_size] // outer_blk).astype(mx.uint32)
    else:
        offs = (mx.arange(n_blk, dtype=mx.uint32) * outer_blk)[None, :, None]
        gperm = (p["perm"].reshape(e_cnt, n_blk, outer_blk) + offs).reshape(e_cnt, K)
        grp_blk = mx.broadcast_to((mx.arange(Z, dtype=mx.uint32) % n_blk)[:, None], (Z, n_sub))
    ginv = mx.argsort(gperm, axis=1).astype(mx.uint32)
    gorder = (gperm[:, ::group_size] // group_size).astype(mx.uint32)
    fac = {
        "form": form, "n": n, "K": K, "n_blk": n_blk, "outer_blk": outer_blk, "group_size": group_size, "e_cnt": e_cnt,
        "h_cnt": Z, "hp": p["hp"], "r": p["r"], "obs_w": p["obs_w"], "h_diag": p["h_diag"].reshape(e_cnt * n_blk, outer_blk),
        "gperm": gperm, "ginv": ginv, "gorder": gorder, "ginv_grp": mx.argsort(gorder, axis=1).astype(mx.uint32),
        "grp_blk": mx.contiguous(grp_blk),
    }
    mx.eval(*[v for v in fac.values() if isinstance(v, mx.array)])
    return fac


def _cols(x, fac, inverse: bool = False):
    """x [rows, K] (expert-major rows) to processing order (or back, inverse=True)."""
    rows, K = x.shape
    E = fac["e_cnt"]
    return _take_cols(x.reshape(E, rows // E, K), fac["ginv" if inverse else "gperm"]).reshape(rows, K)


def _grps(m, fac, inverse: bool = False):
    """Selectors m [rows, K / group] to processing group order (or back)."""
    rows, G = m.shape
    E = fac["e_cnt"]
    if inverse:
        return _take_cols(m.reshape(E, rows // E, G), fac["ginv_grp"]).reshape(rows, G)
    return _take_cols(m.reshape(E, rows // E, G), fac["gorder"]).reshape(rows, G)


def _hmul_p(fac, xp):
    """xp [rows, K] in processing order -> xp @ H (damped), in processing order."""
    rows, K = xp.shape
    E, b, n_blk, Z = fac["e_cnt"], fac["outer_blk"], fac["n_blk"], fac["h_cnt"]
    rpe = rows // E
    if fac["form"] == "full":
        return mx.matmul(xp.reshape(E, rpe, K), fac["hp"]).reshape(rows, K)
    xb = xp.reshape(E, rpe, n_blk, b).transpose(0, 2, 1, 3).reshape(Z, rpe, b)
    return mx.matmul(xb, fac["hp"]).reshape(E, n_blk, rpe, b).transpose(0, 2, 1, 3).reshape(rows, K)


def gpu_hmul(fac, x):
    """x [rows, K] (column order, expert-major rows) @ H (the damped Hessian of the factors), on the GPU."""
    return _cols(_hmul_p(fac, _cols(x, fac)), fac, inverse=True)


def _kernel_params(rows: int, n_chunk: int, rows_per_e: int, n_blk: int):
    return mx.array(np.array([rows, n_chunk, rows_per_e, n_blk], dtype=np.uint32))


def gpu_gptq_sweep(
    w_mx, fac: Dict[str, object], lut_i8: np.ndarray, group_size: int, outer_blk: int,
    alphas: Tuple[float, ...], bf16_outer: bool,
):
    """GPTQ on the GPU, without refinement: the H-weighted block-scale search, then the LDLQ sweep, on the targets
    w_mx [rows, K] (natural column order). Returns (scales [rows, n_blk], idx [rows, K], m [rows, groups],
    q [rows, K]) with the sweep's own scales, all in natural order."""
    rows, K = w_mx.shape
    n_blk = K // outer_blk
    n_sub = outer_blk // group_size
    n_lut = int(lut_i8.shape[0])
    bits = _lut_bits(lut_i8)
    n_levels = 1 << bits
    E = fac["e_cnt"]
    rpe = rows // E
    lut_f_mx = mx.array(np.ascontiguousarray(lut_i8, dtype=np.float32))
    lut_sorted_mx = mx.array(build_sorted_lut_u16(lut_i8))
    alphas_gptq = alphas if len(alphas) > 1 else (0.82, 0.88, 0.94, 1.00, 1.06, 1.12)
    alphas_g_mx = mx.array(np.ascontiguousarray(alphas_gptq, dtype=np.float32))
    grid_y = ((rpe + 7) // 8) * 8
    tmpl = [("GROUP_SIZE", group_size), ("N_LUT", n_lut), ("OUTER_BLK", outer_blk),
            ("N_LEVELS", n_levels), ("BITS", bits)]

    # Step 1: H-weighted initial outer scale search (natural order: the scales are per 256-block)
    scales_mx = _get_init_scales_kernel(return_assign=False)(
        inputs=[w_mx, fac["h_diag"], lut_f_mx, lut_sorted_mx, alphas_g_mx,
                mx.array(np.array([rows, n_blk, rpe, len(alphas_gptq), 2], dtype=np.uint32))],
        template=tmpl + [("BF16_ROUND_LOOP", 1 if bf16_outer else 0), ("BF16_OUT", 1 if bf16_outer else 0)],
        output_shapes=[(rows, n_blk)],
        output_dtypes=[mx.float32],
        grid=(32, grid_y, E * n_blk),
        threadgroup=(32, 8, 1),
    )[0]

    # Step 2: the LDLQ sweep in processing order
    wp = _cols(w_mx, fac)
    if fac["form"] == "blocks":
        idx_p, m_p, q_p = _get_ldlq_sweep_kernel(False)(
            inputs=[wp, scales_mx, fac["r"], fac["obs_w"], fac["grp_blk"], lut_sorted_mx,
                    _kernel_params(rows, n_blk, rpe, n_blk)],
            template=tmpl,
            output_shapes=[(rows, K), (rows, n_blk * n_sub), (rows, K)],
            output_dtypes=[mx.uint8, mx.uint8, mx.int8],
            grid=(32, grid_y, fac["h_cnt"]),
            threadgroup=(32, 8, 1),
        )
    else:
        R = fac["r"]
        W3 = wp.reshape(E, rpe, K)
        kern = _get_ldlq_sweep_kernel(True)
        prm = _kernel_params(rows, 1, rpe, n_blk)
        parts, errs = [], []
        for c in range(n_blk):
            c0, c1 = c * outer_blk, (c + 1) * outer_blk
            # GPTQ's lazy batch, left-looking: chunk c's targets take each earlier chunk's errors through R in one
            # f32 matmul each, every buffer [rows, 256] (a shrinking trailing buffer per chunk left MLX's cache a new
            # size each time: the m2 panic's pattern)
            t_c = W3[:, :, c0:c1]
            for j, e_j in enumerate(errs):
                t_c = t_c - mx.matmul(e_j, R[:, j * outer_blk:(j + 1) * outer_blk, c0:c1])
            idx_c, m_c, q_c, err_c = kern(
                inputs=[t_c.reshape(rows, outer_blk), scales_mx, R[:, c0:c1, c0:c1],
                        fac["obs_w"][:, c0:c1], fac["grp_blk"][:, c * n_sub:(c + 1) * n_sub], lut_sorted_mx, prm],
                template=tmpl,
                output_shapes=[(rows, outer_blk), (rows, n_sub), (rows, outer_blk), (rows, outer_blk)],
                output_dtypes=[mx.uint8, mx.uint8, mx.int8, mx.float32],
                grid=(32, grid_y, E),
                threadgroup=(32, 8, 1),
            )
            errs.append(err_c.reshape(E, rpe, outer_blk))
            mx.eval(idx_c, m_c, q_c, err_c)
            parts.append((idx_c, m_c, q_c))
        idx_p = mx.concatenate([p[0] for p in parts], axis=1)
        m_p = mx.concatenate([p[1] for p in parts], axis=1)
        q_p = mx.concatenate([p[2] for p in parts], axis=1)
    return scales_mx, _cols(idx_p, fac, True), _grps(m_p, fac, True), _cols(q_p, fac, True)


def _cd_pass(rp, idx_p, m_p, q_p, scales_mx, fac, lut_f_mx, lut_i8_mx, lut_sorted_mx, group_size: int, n_lut: int,
             bits: int):
    """One round of coordinate descent in processing order. rp = (W - W_hat) H [rows, K] in processing order."""
    rows, K = rp.shape
    E, ob, n_blk = fac["e_cnt"], fac["outer_blk"], fac["n_blk"]
    n_sub = ob // group_size
    rpe = rows // E
    grid_y = ((rpe + 7) // 8) * 8
    tmpl = [("GROUP_SIZE", group_size), ("N_LUT", n_lut), ("OUTER_BLK", ob),
            ("N_LEVELS", 1 << bits), ("BITS", bits)]
    if fac["form"] == "blocks":
        return _get_cd_kernel(False)(
            inputs=[idx_p, m_p, q_p, rp, scales_mx, fac["hp"], fac["grp_blk"], lut_f_mx, lut_i8_mx, lut_sorted_mx,
                    _kernel_params(rows, n_blk, rpe, n_blk)],
            template=tmpl,
            output_shapes=[(rows, K), (rows, n_blk * n_sub), (rows, K)],
            output_dtypes=[mx.uint8, mx.uint8, mx.int8],
            grid=(32, grid_y, fac["h_cnt"]),
            threadgroup=(32, 8, 1),
        )
    Hp = fac["hp"]
    R3 = rp.reshape(E, rpe, K)
    kern = _get_cd_kernel(True)
    prm = _kernel_params(rows, 1, rpe, n_blk)
    parts, dws = [], []
    for c in range(n_blk):
        c0, c1 = c * ob, (c + 1) * ob
        r_c = R3[:, :, c0:c1]  # left-looking: each earlier chunk's change of W_hat through H, fixed [rows, 256] buffers
        for j, dw_j in enumerate(dws):
            r_c = r_c - mx.matmul(dw_j, Hp[:, j * ob:(j + 1) * ob, c0:c1])
        idx_c, m_c, q_c, dw_c = kern(
            inputs=[idx_p[:, c0:c1], m_p[:, c * n_sub:(c + 1) * n_sub], q_p[:, c0:c1], r_c.reshape(rows, ob),
                    scales_mx, Hp[:, c0:c1, c0:c1], fac["grp_blk"][:, c * n_sub:(c + 1) * n_sub],
                    lut_f_mx, lut_i8_mx, lut_sorted_mx, prm],
            template=tmpl,
            output_shapes=[(rows, ob), (rows, n_sub), (rows, ob), (rows, ob)],
            output_dtypes=[mx.uint8, mx.uint8, mx.int8, mx.float32],
            grid=(32, grid_y, E),
            threadgroup=(32, 8, 1),
        )
        dws.append(dw_c.reshape(E, rpe, ob))
        mx.eval(idx_c, m_c, q_c, dw_c)
        parts.append((idx_c, m_c, q_c))
    return tuple(mx.concatenate([p[i] for p in parts], axis=1) for i in range(3))


def _refit(fac, w_mx, q_mx, prev_scales_mx, bf16_outer: bool, wh=None):
    """The H-optimal outer scales for fixed codes (block_lut._refit_outer_scales_h), clamped to [0.5, 2] x the
    previous scale, the previous scale kept where the fit is not usable. 256-block H: one scalar fit per (row, block).
    Full H: per row, the coupled n_blk x n_blk system A s = b with A[g, g2] = q_g H[g, g2] q_g2 and b_g = q_g (W H)_g
    (+ 1e-8 x its mean diagonal), solved on the GPU. wh: W H (column order) when the caller has it (it does not
    change between the refits of one refinement)."""
    rows, K = w_mx.shape
    E, ob, n_blk = fac["e_cnt"], fac["outer_blk"], fac["n_blk"]
    rpe = rows // E
    qf = q_mx.astype(mx.float32)
    if fac["form"] == "blocks":
        Z = fac["h_cnt"]
        Wb = _cols(w_mx, fac).reshape(E, rpe, n_blk, ob).transpose(0, 2, 1, 3).reshape(Z, rpe, ob)
        Qb = _cols(qf, fac).reshape(E, rpe, n_blk, ob).transpose(0, 2, 1, 3).reshape(Z, rpe, ob)
        QH = mx.matmul(Qb, fac["hp"])
        num = mx.sum(QH * Wb, axis=-1).reshape(E, n_blk, rpe).transpose(0, 2, 1).reshape(rows, n_blk)
        den = mx.sum(QH * Qb, axis=-1).reshape(E, n_blk, rpe).transpose(0, 2, 1).reshape(rows, n_blk)
        raw = num / mx.maximum(den, mx.array(1e-20, dtype=mx.float32))
        valid = (den > 1e-20) & mx.isfinite(raw) & (raw > 1e-20)
        out = mx.where(valid, mx.clip(raw, prev_scales_mx * 0.5, prev_scales_mx * 2.0), prev_scales_mx)
    else:
        Q3 = qf.reshape(E, rpe, K)
        WH = (gpu_hmul(fac, w_mx) if wh is None else wh).reshape(E, rpe, n_blk, ob)
        bvec = mx.sum(Q3.reshape(E, rpe, n_blk, ob) * WH, axis=-1)
        del WH
        Hp, ginv = fac["hp"], fac["ginv"]
        cols = []
        for g2 in range(n_blk):
            # rows of H for the columns of block g2, in column order: Hp's rows at their processing positions
            Hrows = _take_cols(_take_rows(Hp, ginv[:, g2 * ob:(g2 + 1) * ob]), ginv)
            T = mx.matmul(Q3[:, :, g2 * ob:(g2 + 1) * ob], Hrows)
            cols.append(mx.sum((Q3 * T).reshape(E, rpe, n_blk, ob), axis=-1))
            mx.eval(cols[-1])
        A = mx.stack(cols, axis=-1).reshape(rows, n_blk, n_blk)
        diag_a = mx.maximum(mx.mean(mx.diagonal(A, axis1=1, axis2=2), axis=1), 1e-20)
        sol, ok = _spd_solve(A, bvec.reshape(rows, n_blk), 1e-8 * diag_a)
        valid = ok[:, None] & mx.isfinite(sol) & (sol > 1e-20)
        out = mx.where(valid, mx.clip(sol, prev_scales_mx * 0.5, prev_scales_mx * 2.0), prev_scales_mx)
    if bf16_outer:
        out = _bf16_round_mx(out)
    mx.eval(out)
    return out


def gpu_gptq_refine(
    w_mx, fac: Dict[str, object], scales_mx, idx_mx, m_mx, q_mx, lut_i8: np.ndarray, group_size: int,
    outer_blk: int, bf16_outer: bool, cd_iters: int,
):
    """GPTQ's refinement on the GPU towards the targets w_mx: cd_iters rounds of coordinate descent (each followed by
    the H-optimal block-scale refit), or the refit alone when cd_iters is 0, or nothing when cd_iters is None (the
    sweep-only switch: the sweep's own codes and scales). Returns (scales, idx, m, q), natural order."""
    if cd_iters is None:
        return scales_mx, idx_mx, m_mx, q_mx
    rows, K = w_mx.shape
    n_blk = K // outer_blk
    n_lut = int(lut_i8.shape[0])
    bits = _lut_bits(lut_i8)
    lut_f_mx = mx.array(np.ascontiguousarray(lut_i8, dtype=np.float32))
    lut_i8_mx = mx.array(np.ascontiguousarray(lut_i8, dtype=np.int8))
    lut_sorted_mx = mx.array(build_sorted_lut_u16(lut_i8))
    wh = gpu_hmul(fac, w_mx) if fac["form"] == "full" else None
    for _ in range(cd_iters):
        w_hat = (q_mx.astype(mx.float32).reshape(rows, n_blk, outer_blk) * scales_mx[..., None]).reshape(rows, K)
        rp = _hmul_p(fac, _cols(w_mx - w_hat, fac))
        idx_p, m_p, q_p = _cd_pass(rp, _cols(idx_mx, fac), _grps(m_mx, fac), _cols(q_mx, fac), scales_mx, fac,
                                   lut_f_mx, lut_i8_mx, lut_sorted_mx, group_size, n_lut, bits)
        idx_mx, m_mx, q_mx = _cols(idx_p, fac, True), _grps(m_p, fac, True), _cols(q_p, fac, True)
        scales_mx = _refit(fac, w_mx, q_mx, scales_mx, bf16_outer, wh)
    if cd_iters == 0:
        scales_mx = _refit(fac, w_mx, q_mx, scales_mx, bf16_outer, wh)
    return scales_mx, idx_mx, m_mx, q_mx


def _run_lut_core_gpu(
    W_rot_2d: np.ndarray,
    fac: Optional[Dict[str, object]],
    lut_i8: np.ndarray,
    group_size: int,
    outer_blk: int,
    passes: int,
    alphas: Tuple[float, ...],
    bf16_outer: bool,
    cd_iters: int,
    is_g16b: bool,
) -> Tuple[np.ndarray, ...]:
    _require_gpu()
    rows, K = W_rot_2d.shape
    if K % outer_blk != 0:
        raise ValueError(f"K={K} must be a multiple of outer_blk={outer_blk}")
    n_blk = K // outer_blk
    n_sub = outer_blk // group_size
    n_lut = lut_i8.shape[0]
    bits = _lut_bits(lut_i8)
    n_levels = 1 << bits
    lut_f_mx = mx.array(np.ascontiguousarray(lut_i8, dtype=np.float32))
    lut_i8_mx = mx.array(np.ascontiguousarray(lut_i8, dtype=np.int8))
    lut_sorted_mx = mx.array(build_sorted_lut_u16(lut_i8))
    alphas_arr = np.ascontiguousarray(alphas, dtype=np.float32)
    alphas_mx = mx.array(alphas_arr)

    if fac is None:
        # RTN path on GPU
        h_cnt = n_blk
        rows_per_h = rows
        h_diag_mx = mx.ones((h_cnt, outer_blk), dtype=mx.float32)
        kern = _get_init_scales_kernel(return_assign=True)
        w_mx = mx.array(np.ascontiguousarray(W_rot_2d, dtype=np.float32))
        params_mx = mx.array(np.array([rows, n_blk, rows_per_h, len(alphas_arr), passes], dtype=np.uint32))
        grid_y = ((rows_per_h + 7) // 8) * 8
        scales_mx, idx_mx, m_mx, q_mx = kern(
            inputs=[w_mx, h_diag_mx, lut_f_mx, lut_i8_mx, lut_sorted_mx, alphas_mx, params_mx],
            template=[
                ("GROUP_SIZE", group_size),
                ("N_LUT", n_lut),
                ("OUTER_BLK", outer_blk),
                ("N_LEVELS", n_levels),
                ("BITS", bits),
                ("BF16_ROUND_LOOP", 0),
                ("BF16_OUT", 1 if bf16_outer else 0),
            ],
            output_shapes=[(rows, n_blk), (rows, K), (rows, n_blk * n_sub), (rows, K)],
            output_dtypes=[mx.float32, mx.uint8, mx.uint8, mx.int8],
            grid=(32, grid_y, h_cnt),
            threadgroup=(32, 8, 1),
        )
        res = _pack_outputs_on_gpu(
            idx_mx, m_mx, q_mx, scales_mx, rows, K, group_size, outer_blk, is_g16b, n_lut=n_lut, bits=bits
        )
        del w_mx, scales_mx, idx_mx, m_mx, q_mx
        mx.clear_cache()
        return res

    # GPTQ path on GPU
    if rows % fac["e_cnt"] != 0:
        raise ValueError(f"rows={rows} not divisible by Hessian expert count {fac['e_cnt']}")
    w_mx = mx.array(np.ascontiguousarray(W_rot_2d, dtype=np.float32))
    scales_mx, idx_mx, m_mx, q_mx = gpu_gptq_sweep(w_mx, fac, lut_i8, group_size, outer_blk, alphas, bf16_outer)
    scales_mx, idx_mx, m_mx, q_mx = gpu_gptq_refine(
        w_mx, fac, scales_mx, idx_mx, m_mx, q_mx, lut_i8, group_size, outer_blk, bf16_outer, cd_iters
    )
    res = _pack_outputs_on_gpu(
        idx_mx, m_mx, q_mx, scales_mx, rows, K, group_size, outer_blk, is_g16b, n_lut=n_lut, bits=bits
    )
    del w_mx, scales_mx, idx_mx, m_mx, q_mx
    mx.clear_cache()
    return res


def _dispatch_chunked_2d(
    W_rot: np.ndarray,
    H_blocks: Optional[np.ndarray],
    lut_i8: np.ndarray,
    group_size: int,
    outer_blk: int,
    passes: int,
    alphas: Tuple[float, ...],
    bf16_outer: bool,
    damp: float,
    actorder: bool,
    cd_iters: int,
    is_g16b: bool,
    max_rows_gpu: int = 32768,
) -> Tuple[np.ndarray, ...]:
    """One shared Hessian (256-block or full K x K; None: RTN) for every row: the factor once, the rows in chunks."""
    rows, K = W_rot.shape
    bits = _lut_bits(lut_i8)
    if bits != 4 and (outer_blk != 256 or is_g16b):
        raise ValueError(f"_dispatch_chunked_2d(bits={bits}): requires outer_blk=256 and is_g16b=False")
    fac = None if H_blocks is None else gpu_gptq_factors(H_blocks, group_size, outer_blk, damp, actorder, K // outer_blk)
    if rows <= max_rows_gpu:
        return _run_lut_core_gpu(
            np.ascontiguousarray(W_rot, dtype=np.float32), fac, lut_i8, group_size, outer_blk, passes, alphas,
            bf16_outer, cd_iters, is_g16b,
        )

    n_blk = K // outer_blk
    n_lut = int(lut_i8.shape[0])
    packed_k = (K * bits) // 8
    if (not is_g16b) and n_lut == 32 and group_size == 8 and outer_blk == 256:
        n_ms = n_blk * 20
        m_dtype = np.uint8
    elif (not is_g16b) and n_lut > 16:
        n_ms = K // group_size
        m_dtype = np.uint8
    else:
        n_ms = K // 128 if (group_size == 8 and outer_blk == 256) else n_blk
        m_dtype = np.uint32 if (group_size == 32 and not is_g16b) else np.uint64

    codes_all = np.empty((rows, packed_k), dtype=np.uint8)
    mscales_all = np.empty((n_ms, rows), dtype=m_dtype)
    scales_all = np.empty((n_blk, rows), dtype=np.float32)
    q_all = np.empty((rows, K), dtype=np.int8)
    mbiases_all = np.empty((n_blk, rows), dtype=np.uint32) if is_g16b else None

    for r0 in range(0, rows, max_rows_gpu):
        r1 = min(rows, r0 + max_rows_gpu)
        out = _run_lut_core_gpu(
            np.ascontiguousarray(W_rot[r0:r1], dtype=np.float32), fac, lut_i8, group_size, outer_blk, passes, alphas,
            bf16_outer, cd_iters, is_g16b,
        )
        if is_g16b:
            c, m, b, s, q = out
            codes_all[r0:r1] = c
            mscales_all[:, r0:r1] = m
            mbiases_all[:, r0:r1] = b  # type: ignore[index]
            scales_all[:, r0:r1] = s
            q_all[r0:r1] = q
        else:
            c, m, s, q = out
            codes_all[r0:r1] = c
            mscales_all[:, r0:r1] = m
            scales_all[:, r0:r1] = s
            q_all[r0:r1] = q

    if is_g16b:
        return codes_all, mscales_all, mbiases_all, scales_all, q_all  # type: ignore[return-value]
    return codes_all, mscales_all, scales_all, q_all


def pack_lut_b256f_gpu(
    W_rot: np.ndarray,
    group_size: int = 16,
    lut: Optional[np.ndarray] = None,
    passes: int = 1,
    bf16_outer: bool = False,
    alphas: Tuple[float, ...] = (1.0,),
    outer_blk: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lut_i8 = default_lut_for_group(group_size) if lut is None else np.asarray(lut, dtype=np.int8)
    return _dispatch_chunked_2d(
        W_rot, None, lut_i8, group_size, outer_blk, passes, alphas, bf16_outer, 0.01, True, 0, False
    )  # type: ignore[return-value]


def pack_lut_gptq_b256f_gpu(
    W_rot: np.ndarray,
    H_blocks: np.ndarray,
    group_size: int = 16,
    lut: Optional[np.ndarray] = None,
    damp: float = 0.01,
    bf16_outer: bool = False,
    actorder: bool = True,
    alphas: Tuple[float, ...] = (0.82, 0.88, 0.94, 1.00, 1.06, 1.12),
    cd_iters: int = 2,
    outer_blk: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lut_i8 = default_lut_for_group(group_size) if lut is None else np.asarray(lut, dtype=np.int8)
    return _dispatch_chunked_2d(
        W_rot, H_blocks, lut_i8, group_size, outer_blk, 2, alphas, bf16_outer, damp, actorder, cd_iters, False
    )  # type: ignore[return-value]


def pack_lut_g16b_b256f_gpu(
    W_rot: np.ndarray,
    lut: Optional[np.ndarray] = None,
    biases: Optional[np.ndarray] = None,
    passes: int = 2,
    bf16_outer: bool = False,
    alphas: Tuple[float, ...] = (1.0,),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lut_i8 = HINT4_LUT_G16B if lut is None else np.asarray(lut, dtype=np.int8)
    biases_i8 = HINT4_G16B_BIASES if biases is None else np.asarray(biases, dtype=np.int8)
    lut64_i8, _, _, _ = _get_g16b_tables(lut_i8, biases_i8)
    return _dispatch_chunked_2d(
        W_rot, None, lut64_i8, 16, 256, passes, alphas, bf16_outer, 0.01, True, 0, True
    )  # type: ignore[return-value]


def pack_lut_gptq_g16b_b256f_gpu(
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
    if cd_iters is None:
        raise ValueError("the sweep-only switch is not defined for L4G16B (not a HINT4M/L/XL format): refused")
    K = W_rot.shape[-1]
    if tuple(H_blocks.shape) != (K // 256, 256, 256):
        raise ValueError(f"L4G16B GPTQ takes 256-block Hessians [{K // 256}, 256, 256], got {list(H_blocks.shape)}: refused")
    lut_i8 = HINT4_LUT_G16B if lut is None else np.asarray(lut, dtype=np.int8)
    biases_i8 = HINT4_G16B_BIASES if biases is None else np.asarray(biases, dtype=np.int8)
    lut64_i8, _, _, _ = _get_g16b_tables(lut_i8, biases_i8)
    return _dispatch_chunked_2d(
        W_rot, H_blocks, lut64_i8, 16, 256, 2, alphas, bf16_outer, damp, actorder, cd_iters, True
    )  # type: ignore[return-value]


def pack_lut_moe_gpu(
    W_rot_3d: np.ndarray,
    group_size: int = 16,
    lut: Optional[np.ndarray] = None,
    passes: int = 1,
    alphas: Tuple[float, ...] = (1.0,),
    bf16_outer: bool = False,
    H_blocks: Optional[np.ndarray] = None,
    damp: float = 0.01,
    actorder: bool = True,
    cd_iters: int = 2,
    outer_blk: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """GPU 3D MoE quantizer: shared Hessians ([K // 256, 256, 256] or full [K, K]) or per-expert ones
    ([E, K // 256, 256, 256] or full [E, K, K]); None: RTN."""
    E, N, K = W_rot_3d.shape
    total_rows = E * N
    n_blk = K // outer_blk
    n_sub = outer_blk // group_size
    lut_i8 = default_lut_for_group(group_size) if lut is None else np.asarray(lut, dtype=np.int8)
    n_lut = int(lut_i8.shape[0])
    bits = _lut_bits(lut_i8)
    packed_k = (K * bits) // 8
    if n_lut == 32 and group_size == 8 and outer_blk == 256:
        n_ms = n_blk * 20
        m_dtype = np.uint8
    elif n_lut > 16:
        n_ms = n_blk * n_sub
        m_dtype = np.uint8
    else:
        n_ms = K // 128 if (group_size == 8 and outer_blk == 256) else n_blk
        m_dtype = np.uint32 if n_sub == 8 else np.uint64

    per_expert = H_blocks is not None and (
        H_blocks.ndim == 4 or (H_blocks.ndim == 3 and H_blocks.shape == (E, K, K) and H_blocks.shape != (n_blk, 256, 256))
    )
    if per_expert:
        if H_blocks.shape[0] != E:
            raise ValueError(f"Per-expert H_blocks E={H_blocks.shape[0]} != {E}")
        codes_all = np.empty((E, N, packed_k), dtype=np.uint8)
        mscales_all = np.empty((E, N, n_ms), dtype=m_dtype)
        scales_all = np.empty((E, N, n_blk), dtype=np.float32)
        q_all = np.empty((E, N, K), dtype=np.int8)
        # Process up to ~32768 rows per GPU dispatch (e.g. 64 experts for N=512, 32 for N=1024)
        e_step = max(1, min(E, 32768 // max(N, 1)))
        for e0 in range(0, E, e_step):
            e1 = min(E, e0 + e_step)
            ec = e1 - e0
            flat_sub = np.ascontiguousarray(W_rot_3d[e0:e1].reshape(ec * N, K), dtype=np.float32)
            fac = gpu_gptq_factors(H_blocks[e0:e1], group_size, outer_blk, damp, actorder, n_blk)
            c, m, s, q = _run_lut_core_gpu(
                flat_sub, fac, lut_i8, group_size, outer_blk, passes, alphas, bf16_outer, cd_iters, False,
            )
            del fac
            codes_all[e0:e1] = c.reshape(ec, N, packed_k)
            mscales_all[e0:e1] = m.T.reshape(ec, N, n_ms)
            scales_all[e0:e1] = s.T.reshape(ec, N, n_blk)
            q_all[e0:e1] = q.reshape(ec, N, K)
        return codes_all, mscales_all, scales_all, q_all

    # Shared Hessian or RTN
    flat = np.ascontiguousarray(W_rot_3d.reshape(total_rows, K), dtype=np.float32)
    c, m, s, q = _dispatch_chunked_2d(
        flat, H_blocks, lut_i8, group_size, outer_blk, passes, alphas, bf16_outer, damp, actorder, cd_iters, False
    )
    return (
        c.reshape(E, N, packed_k),
        m.T.reshape(E, N, n_ms),
        s.T.reshape(E, N, n_blk),
        q.reshape(E, N, K),
    )


def pack_lut_moe_g16b_gpu(
    W_rot_3d: np.ndarray,
    lut: Optional[np.ndarray] = None,
    biases: Optional[np.ndarray] = None,
    passes: int = 2,
    alphas: Tuple[float, ...] = (1.0,),
    bf16_outer: bool = False,
    H_blocks: Optional[np.ndarray] = None,
    damp: float = 0.01,
    actorder: bool = True,
    cd_iters: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """GPU 3D MoE quantizer for L4G16B (codes, mscales, mbiases, scales, q_i8)."""
    if cd_iters is None:
        raise ValueError("the sweep-only switch is not defined for L4G16B (not a HINT4M/L/XL format): refused")
    E, N, K = W_rot_3d.shape
    total_rows = E * N
    n_blk = K // 256
    if H_blocks is not None and tuple(H_blocks.shape) not in ((n_blk, 256, 256), (E, n_blk, 256, 256)):
        raise ValueError(f"L4G16B GPTQ takes 256-block Hessians, got {list(H_blocks.shape)}: refused")
    lut_i8 = HINT4_LUT_G16B if lut is None else np.asarray(lut, dtype=np.int8)
    biases_i8 = HINT4_G16B_BIASES if biases is None else np.asarray(biases, dtype=np.int8)
    lut64_i8, _, _, _ = _get_g16b_tables(lut_i8, biases_i8)

    if H_blocks is not None and H_blocks.ndim == 4:
        if H_blocks.shape[0] != E:
            raise ValueError(f"Per-expert H_blocks E={H_blocks.shape[0]} != {E}")
        codes_all = np.empty((E, N, K // 2), dtype=np.uint8)
        mscales_all = np.empty((E, N, n_blk), dtype=np.uint64)
        mbiases_all = np.empty((E, N, n_blk), dtype=np.uint32)
        scales_all = np.empty((E, N, n_blk), dtype=np.float32)
        q_all = np.empty((E, N, K), dtype=np.int8)
        e_step = max(1, min(E, 32768 // max(N, 1)))
        for e0 in range(0, E, e_step):
            e1 = min(E, e0 + e_step)
            ec = e1 - e0
            flat_sub = np.ascontiguousarray(W_rot_3d[e0:e1].reshape(ec * N, K), dtype=np.float32)
            fac = gpu_gptq_factors(H_blocks[e0:e1], 16, 256, damp, actorder, n_blk)
            c, m, b, s, q = _run_lut_core_gpu(
                flat_sub, fac, lut64_i8, 16, 256, passes, alphas, bf16_outer, cd_iters, True,
            )
            del fac
            codes_all[e0:e1] = c.reshape(ec, N, K // 2)
            mscales_all[e0:e1] = m.T.reshape(ec, N, n_blk)
            mbiases_all[e0:e1] = b.T.reshape(ec, N, n_blk)
            scales_all[e0:e1] = s.T.reshape(ec, N, n_blk)
            q_all[e0:e1] = q.reshape(ec, N, K)
        return codes_all, mscales_all, mbiases_all, scales_all, q_all

    flat = np.ascontiguousarray(W_rot_3d.reshape(total_rows, K), dtype=np.float32)
    c, m, b, s, q = _dispatch_chunked_2d(
        flat, H_blocks, lut64_i8, 16, 256, passes, alphas, bf16_outer, damp, actorder, cd_iters, True
    )
    return (
        c.reshape(E, N, K // 2),
        m.T.reshape(E, N, n_blk),
        b.T.reshape(E, N, n_blk),
        s.T.reshape(E, N, n_blk),
        q.reshape(E, N, K),
    )


def gptq_rows_b128f_gpu(
    w: np.ndarray, gram: np.ndarray, lut_i8: np.ndarray, alphas: Tuple[float, ...], damp: float = 0.01,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The PLE n-gram table's GPTQ (quantize_ple_ngram.gptq_rows) on the GPU: rows w [R, 128], each one B128F block
    (one scale, 8 groups of 16), all under one head's Gram [128, 128]. The factor, the diag(H)-weighted start-scale
    search (2 passes per alpha), the act-order LDLQ sweep, and the closed-form scale s = q^T H w / q^T H q (H damped),
    kept where it lowers d^T H d. Returns (code indices u8 [R, 128], table rows u8 [R, 8], scales f32 [R])."""
    _require_gpu()
    w = np.ascontiguousarray(w, dtype=np.float32)
    rows, K = w.shape
    if K != 128 or tuple(np.shape(gram)) != (128, 128):
        raise ValueError(f"B128F rows: w {list(w.shape)} and gram {list(np.shape(gram))}, want [R, 128] and [128, 128]")
    lut = np.ascontiguousarray(lut_i8, dtype=np.int8)
    fac = gpu_gptq_factors(np.asarray(gram)[None], 16, 128, damp, True, 1, where="the n-gram head's Gram")
    w_mx = mx.array(w)
    sc, idx, m, q = gpu_gptq_sweep(w_mx, fac, lut, 16, 128, alphas, False)
    qf = q.astype(mx.float32)
    qh = gpu_hmul(fac, qf)
    qhw = mx.sum(qh * w_mx, axis=1)
    qhq = mx.maximum(mx.sum(qh * qf, axis=1), 1e-20)
    s_old = sc[:, 0]
    s_fit = qhw / qhq

    def obj(s_):
        return s_ * s_ * qhq - 2.0 * s_ * qhw

    use = (s_fit > 1e-20) & mx.isfinite(s_fit) & (obj(s_fit) < obj(s_old))
    s_new = mx.where(use, s_fit, s_old)
    mx.eval(idx, m, s_new)
    out = (np.array(idx, copy=True), np.array(m, copy=True), np.array(s_new, copy=True).astype(np.float32))
    mx.clear_cache()
    return out


# ── round_tensor: the one entry point every pack builder rounds through ──
#
# A dispatch table from (format, rows, Hessian form) to a GPU rounder. A key the table lacks is refused by name, and
# the Hessian's shape is checked against the tensor before anything runs, so no form can reach a CPU rounder or a
# wrong reshape. The numpy rounders live in tests/reference, for the checks only.


@dataclass(frozen=True, eq=False)
class RoundForm:
    """How one tensor rounds (the Hessian's form comes from h itself, see hessian_form).

    fmt: "hint8" (I8-H256-B256F, the F quantizer), "hint3" / "hint4" / "hint5" / "hint6" (HINT3–HINT6 v2 and
    HINT4L/M/XL/L4G8: a 2^bits-level table per group; fails closed if lut.shape[1] != (1 << bits)), "hint4-g16b"
    (L4G16B), or "hint4-b128f" (the PLE n-gram table's 128-value rows: rows [R, 128], h the head's Gram).
    stacked: rows are an expert bank [E, N, K] (else [N, K]). The rest are the rounder's settings, as convert resolves
    them (round_settings): act-order is the standard and the only form (actorder False is refused)."""
    fmt: str
    stacked: bool = False
    group_size: int = 16
    lut: Optional[np.ndarray] = None
    passes: int = 2
    alphas: Tuple[float, ...] = (0.90, 1.0, 1.10)
    bf16_outer: bool = False
    damp: float = 0.01
    actorder: bool = True
    cd_iters: Optional[int] = 2
    row_block: int = 64
    damp_out: Optional[float] = None


@dataclass(frozen=True, eq=False)
class YaqaFactors:
    """A bank's YAQA factors (formats/yaqa.SketchStore.bank_factors): H_in per expert, 256-block [E, K/256, 256, 256]
    or full [E, K, K]; H_out [E, N, N], or H_out_lowrank (U [E, N, r], lam [E, r], tail [E])."""
    H_in: np.ndarray
    H_out: Optional[np.ndarray] = None
    H_out_lowrank: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None


def hessian_form(shape: Tuple[int, ...], h, stacked: bool) -> str:
    """The form of h for a tensor of `shape`: "none", "blocks" / "full" (one H for every row), "blocks-per-expert" /
    "full-per-expert" (a bank, one H per expert), "yaqa-blocks" / "yaqa-full" (YaqaFactors). Any other shape is
    refused, naming it."""
    K = int(shape[-1])
    nb = K // 256
    if h is None:
        return "none"
    if isinstance(h, YaqaFactors):
        if not stacked:
            raise ValueError(f"YAQA factors for a 2-D tensor {list(shape)}: the sketches cover stacked banks. Refused")
        E, N = int(shape[0]), int(shape[1])
        hi = tuple(np.shape(h.H_in))
        if hi not in ((E, nb, 256, 256), (E, K, K)):
            raise ValueError(f"YAQA H_in shape {list(hi)} does not fit the bank {list(shape)}: want [{E}, {nb}, 256, 256] "
                             f"or [{E}, {K}, {K}]. Refused")
        if h.H_out is not None and tuple(np.shape(h.H_out)) != (E, N, N):
            raise ValueError(f"YAQA H_out shape {list(np.shape(h.H_out))} does not fit the bank {list(shape)}. Refused")
        return "yaqa-blocks" if len(hi) == 4 else "yaqa-full"
    sh = tuple(np.shape(h))
    if nb >= 1 and sh == (nb, 256, 256):
        return "blocks"
    if sh == (K, K):
        return "full"
    if stacked and sh == (int(shape[0]), nb, 256, 256):
        return "blocks-per-expert"
    if stacked and sh == (int(shape[0]), K, K):
        return "full-per-expert"
    raise ValueError(f"Hessian shape {list(sh)} fits no form of a {'bank' if stacked else 'tensor'} {list(shape)}: "
                     f"want [{nb}, 256, 256] or [{K}, {K}]" + (f", or per expert [{shape[0]}, {nb}, 256, 256] or "
                                                               f"[{shape[0]}, {K}, {K}]" if stacked else "") + ". Refused")


def _hint8_layout(q: np.ndarray, s_rows: np.ndarray, stacked: bool, shape) -> Tuple[np.ndarray, np.ndarray]:
    """HINT8 codes and per-row scales [rows, K // 256] in the RTN quantizers' layouts."""
    K = int(shape[-1])
    if stacked:
        E, N = int(shape[0]), int(shape[1])
        return q.reshape(E, N, K), np.ascontiguousarray(s_rows.reshape(E, N, K // 256), dtype=np.float32)
    if K == 256:
        return q, np.ascontiguousarray(s_rows.reshape(-1), dtype=np.float32)
    return q, np.ascontiguousarray(s_rows.T, dtype=np.float32)


def _r_hint8_rtn(rot, h, form):
    return quantize_hint8_from_rot_gpu(rot, form.stacked)


def _r_hint8_gptq(rot, h, form):
    K = rot.shape[-1]
    if form.stacked and hessian_form(rot.shape, h, True).endswith("per-expert"):
        E, N, _ = rot.shape
        q = np.empty((E, N, K), dtype=np.int8)
        s = np.empty((E, N, K // 256), dtype=np.float32)
        for e in range(E):
            q[e], s[e] = gptq_hint8_rows_gpu(rot[e], h[e], damp=form.damp, actorder=form.actorder)
        return q, s
    q, s = gptq_hint8_rows_gpu(rot.reshape(-1, K), h, damp=form.damp, actorder=form.actorder)
    return _hint8_layout(q.reshape(rot.shape), s, form.stacked, rot.shape)


def _hint_lut(form: RoundForm) -> np.ndarray:
    bits = _HINT_FMT_BITS.get(form.fmt, 4)
    if form.lut is None:
        if bits != 4:
            raise ValueError(
                f"round_tensor: {form.fmt} requires an explicit lut of shape [N_LUT, {1 << bits}]. Refused"
            )
        lut = default_lut_for_group(form.group_size)
    else:
        lut = np.asarray(form.lut, dtype=np.int8)
    want_cols = 1 << bits
    if lut.ndim != 2 or int(lut.shape[1]) != want_cols:
        raise ValueError(
            f"round_tensor: {form.fmt} expects lut shape [N_LUT, {want_cols}], got {list(lut.shape)}. Refused"
        )
    return lut


def _gptq_alphas(form) -> Tuple[float, ...]:
    return form.alphas if len(form.alphas) > 1 else (0.82, 0.88, 0.94, 1.00, 1.06, 1.12)


def _r_hint_lut_2d(rot, h, form):
    lut = _hint_lut(form)
    if h is None:
        return pack_lut_b256f_gpu(rot, group_size=form.group_size, lut=lut, passes=form.passes,
                                  bf16_outer=form.bf16_outer, alphas=form.alphas)
    return pack_lut_gptq_b256f_gpu(rot, h, group_size=form.group_size, lut=lut, damp=form.damp,
                                   bf16_outer=form.bf16_outer, actorder=form.actorder, alphas=_gptq_alphas(form),
                                   cd_iters=form.cd_iters)


def _r_hint_lut_bank(rot, h, form):
    return pack_lut_moe_gpu(rot, group_size=form.group_size, lut=_hint_lut(form), passes=form.passes,
                            alphas=form.alphas, bf16_outer=form.bf16_outer, H_blocks=h, damp=form.damp,
                            actorder=form.actorder, cd_iters=form.cd_iters)


def _r_hint_lut_yaqa(rot, h, form):
    from .yaqa_gpu import pack_lut_moe_yaqa_gpu  # imports this module

    if form.cd_iters is None:
        raise NotImplementedError("YAQA has no sweep-only form (--sweep-only): refused")
    return pack_lut_moe_yaqa_gpu(rot, h.H_in, h.H_out, H_out_lowrank=h.H_out_lowrank, group_size=form.group_size,
                                 lut=_hint_lut(form), damp=form.damp, damp_out=form.damp_out,
                                 bf16_outer=form.bf16_outer, actorder=form.actorder, alphas=_gptq_alphas(form),
                                 cd_iters=form.cd_iters, row_block=form.row_block)


def _g16b_tables(form):
    return (HINT4_LUT_G16B if form.lut is None else np.asarray(form.lut, dtype=np.int8)), HINT4_G16B_BIASES


def _r_g16b_2d(rot, h, form):
    lut, biases = _g16b_tables(form)
    if h is None:
        return pack_lut_g16b_b256f_gpu(rot, lut=lut, biases=biases, passes=form.passes, bf16_outer=form.bf16_outer,
                                       alphas=form.alphas)
    return pack_lut_gptq_g16b_b256f_gpu(rot, h, lut=lut, biases=biases, damp=form.damp, bf16_outer=form.bf16_outer,
                                        actorder=form.actorder, alphas=_gptq_alphas(form), cd_iters=form.cd_iters)


def _r_g16b_bank(rot, h, form):
    lut, biases = _g16b_tables(form)
    return pack_lut_moe_g16b_gpu(rot, lut=lut, biases=biases, passes=form.passes, alphas=form.alphas,
                                 bf16_outer=form.bf16_outer, H_blocks=h, damp=form.damp, actorder=form.actorder,
                                 cd_iters=form.cd_iters)


def _r_b128f_rows(rot, h, form):
    return gptq_rows_b128f_gpu(rot, h, _hint_lut(form), form.alphas, form.damp)


_ROUNDERS = {
    **{("hint8", st, hf): _r_hint8_rtn for st in (False, True) for hf in ("none",)},
    **{("hint8", False, hf): _r_hint8_gptq for hf in ("blocks", "full")},
    **{("hint8", True, hf): _r_hint8_gptq for hf in ("blocks", "full", "blocks-per-expert", "full-per-expert")},
    **{(fmt, False, hf): _r_hint_lut_2d for fmt in _HINT_FMT_BITS for hf in ("none", "blocks", "full")},
    **{(fmt, True, hf): _r_hint_lut_bank for fmt in _HINT_FMT_BITS
       for hf in ("none", "blocks", "full", "blocks-per-expert", "full-per-expert")},
    **{(fmt, True, hf): _r_hint_lut_yaqa for fmt in _HINT_FMT_BITS for hf in ("yaqa-blocks", "yaqa-full")},
    **{("hint4-g16b", False, hf): _r_g16b_2d for hf in ("none", "blocks")},
    **{("hint4-g16b", True, hf): _r_g16b_bank for hf in ("none", "blocks", "blocks-per-expert")},
    ("hint4-b128f", False, "full"): _r_b128f_rows,
}


def round_tensor(rot: np.ndarray, h, form: RoundForm):
    """Round one H256-rotated tensor (rows [N, K], or a bank [E, N, K] with form.stacked) on the GPU, the one entry
    point of every pack builder. h: None (RTN), a Hessian (numpy: 256-block or full, shared or per expert) or
    YaqaFactors. Returns the rounder's outputs: hint8 (q int8, scales) in the RTN layouts; hint4 (codes, mscales,
    scales, q_enc); hint4-g16b (codes, mscales, mbiases, scales, q_enc); hint4-b128f (code indices, table rows,
    scales). A form the table lacks, a Hessian shape that fits no form, and act-order off are refused by name."""
    if not isinstance(form, RoundForm):
        raise TypeError(f"round_tensor: form is a RoundForm, got {type(form).__name__}")
    shape = tuple(np.shape(rot))
    if len(shape) != (3 if form.stacked else 2):
        raise ValueError(f"round_tensor: a {'bank' if form.stacked else '2-D tensor'} has "
                         f"{3 if form.stacked else 2} axes, got {list(shape)}. Refused")
    if not form.actorder:
        raise NotImplementedError("round_tensor: rounding without act-order (--no-actorder) is not a form; the standard "
                                  "rounds in act-order. Refused")
    hf = hessian_form(shape, h, form.stacked)
    fn = _ROUNDERS.get((form.fmt, form.stacked, hf))
    if fn is None:
        raise NotImplementedError(f"round_tensor: no GPU rounder for {form.fmt} "
                                  f"{'banks' if form.stacked else '2-D tensors'} with {hf} Hessians. Refused: nothing "
                                  "rounds on the CPU")
    _require_gpu()
    configure_mlx()
    try:
        return fn(rot, h, form)
    finally:
        after_tensor()  # MLX's freed buffers back after every tensor (job_memory, the memory owner)
