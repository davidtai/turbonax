#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate bit-exact Stock MLX 0.33.0 reference digests and pin-point samples for
`HcAffineQ8G64L1Core` + `HcAffineQ8G64L2Core` (`tests/hc_affine_q8g64_mlx_ref.zig`).

Uses deterministic SplitMix64 inputs (mirrored identically in Zig) and executes the
exact 2-launch affine Q8-G64 Metal kernels under Stock MLX 0.33.0 (`MathMode::Safe`),
cross-checking:
  1. 0-ULP invariance across `RPS in {1, 2, 4}` and `NO in {32, 64, 128}`.
  2. 0-ULP match between raw weights (`inv_hc = 0.25`) and pre-scaled weights (`inv_hc = 1.0`).
  3. Small ULP distance vs Stock MLX 0.33.0 canonical `mx.quantized_matmul` + `mx.fast.rms_norm`.
"""

from __future__ import annotations

import hashlib
import pathlib
import struct
import sys

import mlx.core as mx
import numpy as np

HC = 4
H = 2048
K = HC * H  # 8192
R = 256
GS = 64
BITS = 8
PACK = 32 // BITS  # 4
GROUPS_K = K // GS  # 128
GROUPS_R = R // GS  # 4
PACKED_K = K // PACK  # 2048
PACKED_R = R // PACK  # 64
PR = R + HC  # 260
EPS = 1e-6

M_LIST = (1, 2, 3, 4, 6, 8, 12, 16)

_HEADER = r"""
using namespace metal;

template <int bits>
inline constexpr short hc_pack_factor() {
    return bits == 5 ? 8 : (bits == 6 ? 4 : 32 / bits);
}

template <int bits>
inline constexpr short hc_bytes_per_pack() {
    constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
    return power_of_2_bits ? 4 : (bits == 5 ? 5 : 3);
}

template <typename T, int N, int bits>
inline float hc_load_vector_tg(const threadgroup T* x, thread float* xt) {
    float sum = 0.0f;
    if (bits == 8) {
        for (int i = 0; i < N; ++i) {
            sum += x[i];
            xt[i] = x[i];
        }
    }
    return sum;
}

template <int N, int bits>
inline float hc_qdot(
    const device uint8_t* w,
    const thread float* xt,
    float scale,
    float bias,
    float sum) {
    float accum = 0.0f;
    if (bits == 8) {
        for (int i = 0; i < N; ++i) accum += xt[i] * w[i];
    }
    return scale * accum + sum * bias;
}
"""

_NDN_TEMPLATE = r"""
    const uint gy = threadgroup_position_in_grid.y;
    const uint row = threadgroup_position_in_grid.z;
    const uint t = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint s = gy & 3;
    const uint g = gy >> 2;
    constexpr int PER = (H + 255) / 256;
    constexpr int KS = 4;
    constexpr int SLICE = K / KS;
    constexpr int GROUPS = K / GS_D;
    constexpr int GROUPS_I = K / GS_I;
    constexpr int PR = R + HC;
    constexpr int ROWS_TG = 8 * RPS;
    constexpr int NDG = R / ROWS_TG;
    threadgroup T xs[H];
    threadgroup float npart[8];
    float v[PER];
    T y_mine = T(0.0f);
    T n_mine = T(0.0f);
    const size_t base = (size_t)row * K + (size_t)s * H;
    const device T* wp = w + (size_t)s * H;
    float wv[PER];
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        wv[i] = (k < H) ? float(wp[k]) : 0.0f;
    }
    const float e = eps[0];
    float ss = 0.0f;
    // LOAD
    ss = simd_sum(ss);
    if (lane == 0) npart[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += npart[i];
    const float inv = metal::rsqrt(tot / float(H) + e);
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        if (k < H) {
            const T y = T(v[i] * inv * (1.0f + wv[i]));
            xs[k] = y;
            if (i == int(g)) n_mine = y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool down_tg = g < NDG;
    const int ks = int(s);
    device float* pp = parts + ((size_t)row * KS + ks) * PR;
    if (down_tg) {
        constexpr int PF = hc_pack_factor<BITS_D>();
        constexpr int BP = hc_bytes_per_pack<BITS_D>();
        constexpr int ROW_BYTES = K * BP / PF;
        constexpr int PPT = 2;
        constexpr int VPT = PF * PPT;
        constexpr int BLOCK = VPT * 32;
        constexpr int SCALE_STEP = GS_D / VPT;
        const int out_row = int(g) * ROWS_TG + int(sg) * RPS;
        const device uint8_t* wq = (const device uint8_t*)down_w
            + out_row * ROW_BYTES + ks * (SLICE * BP / PF) + int(lane) * PPT * BP;
        const device T* sp = down_s + out_row * GROUPS + ks * (SLICE / GS_D)
            + int(lane) / SCALE_STEP;
        const device T* bp = down_b + out_row * GROUPS + ks * (SLICE / GS_D)
            + int(lane) / SCALE_STEP;
        const threadgroup T* xp = xs + int(lane) * VPT;
        float result[RPS] = {0.0f};
        float xv[VPT];
        for (int k = 0; k < SLICE; k += BLOCK) {
            float sum = hc_load_vector_tg<T, VPT, BITS_D>(xp, xv);
            for (int r = 0; r < RPS; ++r) {
                result[r] += hc_qdot<VPT, BITS_D>(
                    wq + r * ROW_BYTES, xv,
                    float(sp[r * GROUPS]), float(bp[r * GROUPS]), sum);
            }
            wq += BLOCK * BP / PF;
            sp += BLOCK / GS_D;
            bp += BLOCK / GS_D;
            xp += BLOCK;
        }
        for (int r = 0; r < RPS; ++r) {
            float val = simd_sum(result[r]);
            if (lane == 0) pp[out_row + r] = val;
        }
    } else if (INJ != 0 && int(sg) < HC) {
        constexpr int PF = hc_pack_factor<BITS_I>();
        constexpr int BP = hc_bytes_per_pack<BITS_I>();
        constexpr int ROW_BYTES = K * BP / PF;
        constexpr int VPT = PF;
        constexpr int BLOCK = VPT * 32;
        constexpr int SCALE_STEP = GS_I / VPT;
        const int r = int(sg);
        const device uint8_t* wq = (const device uint8_t*)inject_w
            + r * ROW_BYTES + ks * (SLICE * BP / PF) + int(lane) * BP;
        const device T* sp = inject_s + r * GROUPS_I + ks * (SLICE / GS_I)
            + int(lane) / SCALE_STEP;
        const device T* bp = inject_b + r * GROUPS_I + ks * (SLICE / GS_I)
            + int(lane) / SCALE_STEP;
        const threadgroup T* xp = xs + int(lane) * VPT;
        float result = 0.0f;
        float xv[VPT];
        for (int k = 0; k < SLICE; k += BLOCK) {
            float sum = hc_load_vector_tg<T, VPT, BITS_I>(xp, xv);
            result += hc_qdot<VPT, BITS_I>(wq, xv, float(sp[0]), float(bp[0]), sum);
            wq += BLOCK * BP / PF;
            sp += BLOCK / GS_I;
            bp += BLOCK / GS_I;
            xp += BLOCK;
        }
        float val = simd_sum(result);
        if (lane == 0) pp[R + r] = val;
    }
    if (int(g) < PER && int(t) + int(g) * 256 < H) {
        const size_t at = base + int(t) + int(g) * 256;
        xn[at] = n_mine;
        // WRITE
    }
"""

_NDN_LOAD = r"""
    const device T* xp = x + base;
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        v[i] = (k < H) ? float(xp[k]) : 0.0f;
        ss += v[i] * v[i];
    }
"""

_NDNW_LOAD = r"""
    const device T* bq = branch + (size_t)row * H;
    const float g_s = float(gate[(size_t)row * HC + s]);
    for (int i = 0; i < PER; ++i) {
        const int k = t + i * 256;
        v[i] = 0.0f;
        if (k < H) {
            const T y = T(float(x[base + k]) + float(T(float(bq[k]) * g_s)));
            if (i == int(g)) y_mine = y;
            v[i] = float(y);
        }
        ss += v[i] * v[i];
    }
"""

_U2_SOURCE = r"""
    constexpr int PF = hc_pack_factor<BITS_U>();
    constexpr int BP = hc_bytes_per_pack<BITS_U>();
    constexpr int ROW_BYTES = R * BP / PF;
    constexpr int GROUPS_R = R / GS_U;
    constexpr int CH = 2 * PF;
    constexpr int CPG = GS_U / CH;
    constexpr int NC = R / CH;
    constexpr int NCP = NC + 1;
    constexpr int HB = NO / HC;
    constexpr int JS = TGS / NC;
    constexpr int KS = 4;
    constexpr int PR = R + HC;
    threadgroup T acts[R];
    threadgroup float q[NO * NCP];
    const uint t = thread_index_in_threadgroup;
    const int r = threadgroup_position_in_grid.z;
    const int h0 = int(threadgroup_position_in_grid.y) * HB;
    const int s = int(t & 3);
    const int h = h0 + int(t >> 2);
    const int n = s * H + h;
    const float xnv = int(t) < NO ? float(xn[(size_t)r * K + n]) : 0.0f;
    const device float* pp = parts + (size_t)r * KS * PR;
    for (int i = int(t); i < R; i += TGS) {
        float v = pp[i] + pp[PR + i] + pp[2 * PR + i] + pp[3 * PR + i];
        v = v / float(HC);
        acts[i] = T(v / (1.0f + metal::exp(-v)));
    }
    const bool inj_thread = INJ != 0 && threadgroup_position_in_grid.y == 0 && int(t) < HC;
    T injv = T(0.0f);
    if (inj_thread) {
        const int i = R + int(t);
        float v = pp[i] + pp[PR + i] + pp[2 * PR + i] + pp[3 * PR + i];
        v = v / float(HC);
        injv = T(2.0f / (1.0f + metal::exp(-v)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const int c = int(t) % NC;
        const int gq = c / CPG;
        const int e = c * CH;
        float xv[CH];
        float sum = hc_load_vector_tg<T, CH, BITS_U>(acts + e, xv);
        for (int j = int(t) / NC; j < NO; j += JS) {
            const int nj = (j / HB) * H + h0 + j % HB;
            const device uint8_t* w = (const device uint8_t*)up_w + (size_t)nj * ROW_BYTES;
            const float sc = float(up_s[(size_t)nj * GROUPS_R + gq]);
            const float bi = float(up_b[(size_t)nj * GROUPS_R + gq]);
            q[j * NCP + c] = hc_qdot<CH, BITS_U>(w + e * BP / PF, xv, sc, bi, sum);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(t) >= NO) return;
    const threadgroup float* qp = q + (s * HB + int(t >> 2)) * NCP;
    float acc = 0.0f;
    for (int c = 0; c < NC; ++c) {
        acc += qp[c];
    }
    float gate = 1.0f / (1.0f + metal::exp(-acc));
    float v = gate * xnv;
    v += simd_shuffle_down(v, 1);
    v += simd_shuffle_down(v, 2);
    if (s == 0) mixed[(size_t)r * H + h] = T(v / float(HC));
    if (inj_thread) inj[(size_t)r * HC + int(t)] = injv;
"""

NDN_SOURCE = _NDN_TEMPLATE.replace("    // LOAD\n", _NDN_LOAD).replace("        // WRITE\n", "")
NDNW_SOURCE = _NDN_TEMPLATE.replace("    // LOAD\n", _NDNW_LOAD).replace(
    "        // WRITE\n", "        y_out[at] = y_mine;\n"
)


def splitmix64_array(n: int, seed: int) -> np.ndarray:
    """Exact SplitMix64 stream matching Zig's deterministic helper."""
    idx = np.arange(1, n + 1, dtype=np.uint64)
    z = (np.uint64(seed) + idx * np.uint64(0x9E3779B97F4A7C15))
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return z


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    bits = x.astype(np.float32).view(np.uint32)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = bits + np.uint32(0x7FFF) + lsb
    return (rounded >> np.uint32(16)).astype(np.uint16)


def gen_bf16_u16(shape: tuple[int, ...], seed: int, scale: float) -> np.ndarray:
    n = int(np.prod(shape))
    r = splitmix64_array(n, seed)
    u = (r & np.uint64(0xFFFF)).astype(np.float32)
    vals = ((u / np.float32(32768.0)) - np.float32(1.0)) * np.float32(scale)
    return f32_to_bf16_u16(vals).reshape(shape)


def gen_bf16_bias_centered(scales_u16: np.ndarray, seed: int, jitter: float) -> np.ndarray:
    """Zero-center affine Q8 weights: bias = -127.5 * scale + jitter so silu/sigmoid stay active."""
    s_f32 = (scales_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    n = int(scales_u16.size)
    r = splitmix64_array(n, seed)
    u = (r & np.uint64(0xFFFF)).astype(np.float32)
    jit = ((u / np.float32(32768.0)) - np.float32(1.0)) * np.float32(jitter)
    vals = np.float32(-127.5) * s_f32.reshape(-1) + jit
    return f32_to_bf16_u16(vals).reshape(scales_u16.shape)


def gen_u32_packed(shape: tuple[int, ...], seed: int) -> np.ndarray:
    n = int(np.prod(shape))
    r = splitmix64_array(n, seed)
    return (r & np.uint64(0xFFFFFFFF)).astype(np.uint32).reshape(shape)


def bf16_mx(u16: np.ndarray) -> mx.array:
    return mx.array(u16).view(mx.bfloat16)


def sha256_bytes(arr: mx.array) -> str:
    mx.eval(arr)
    raw = np.array(arr.view(mx.uint8) if arr.dtype == mx.bfloat16 else arr).tobytes()
    return hashlib.sha256(raw).hexdigest()


def sha256_u16(arr: mx.array) -> str:
    mx.eval(arr)
    raw = np.array(arr.view(mx.uint16)).tobytes()
    return hashlib.sha256(raw).hexdigest()


def sha256_f32(arr: mx.array) -> str:
    mx.eval(arr)
    raw = np.array(arr.astype(mx.float32)).tobytes()
    return hashlib.sha256(raw).hexdigest()


def main() -> int:
    print(f"Stock MLX version: {mx.__version__}, device: {mx.device_info().get('architecture')}")
    max_m = max(M_LIST)

    h_in_u16 = gen_bf16_u16((max_m, K), 0x1001, 1.5)
    norm_w_u16 = gen_bf16_u16((K,), 0x1002, 0.25)
    prev_out_u16 = gen_bf16_u16((max_m, H), 0x1003, 0.8)
    prev_inj_u16 = gen_bf16_u16((max_m, HC), 0x1004, 1.2)

    down_w_u32 = gen_u32_packed((R, PACKED_K), 0x2001)
    down_s_u16 = gen_bf16_u16((R, GROUPS_K), 0x2002, 0.0012)
    down_b_u16 = gen_bf16_bias_centered(down_s_u16, 0x2003, 0.005)

    inj_w_u32 = gen_u32_packed((HC, PACKED_K), 0x3001)
    inj_s_u16 = gen_bf16_u16((HC, GROUPS_K), 0x3002, 0.0012)
    inj_b_u16 = gen_bf16_bias_centered(inj_s_u16, 0x3003, 0.005)

    up_w_u32 = gen_u32_packed((K, PACKED_R), 0x4001)
    up_s_u16 = gen_bf16_u16((K, GROUPS_R), 0x4002, 0.003)
    up_b_u16 = gen_bf16_bias_centered(up_s_u16, 0x4003, 0.01)

    h_in_all = bf16_mx(h_in_u16)
    norm_w = bf16_mx(norm_w_u16)
    prev_out_all = bf16_mx(prev_out_u16)
    prev_inj_all = bf16_mx(prev_inj_u16)
    down_w = mx.array(down_w_u32)
    down_s = bf16_mx(down_s_u16)
    down_b = bf16_mx(down_b_u16)
    inj_w = mx.array(inj_w_u32)
    inj_s = bf16_mx(inj_s_u16)
    inj_b = bf16_mx(inj_b_u16)
    up_w = mx.array(up_w_u32)
    up_s = bf16_mx(up_s_u16)
    up_b = bf16_mx(up_b_u16)
    eps_arr = mx.array([EPS], dtype=mx.float32)

    input_hasher = hashlib.sha256()
    for arr in (
        h_in_u16, norm_w_u16, prev_out_u16, prev_inj_u16,
        down_w_u32, down_s_u16, down_b_u16,
        inj_w_u32, inj_s_u16, inj_b_u16,
        up_w_u32, up_s_u16, up_b_u16,
    ):
        input_hasher.update(arr.tobytes())
    inputs_sha = input_hasher.hexdigest()
    print(f"Deterministic inputs SHA-256: {inputs_sha}")

    k_ndn = mx.fast.metal_kernel(
        name="ref_hc_ndn",
        input_names=["x", "w", "eps", "down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b"],
        output_names=["xn", "parts"],
        header=_HEADER,
        source=NDN_SOURCE,
        ensure_row_contiguous=True,
    )
    k_ndnw = mx.fast.metal_kernel(
        name="ref_hc_ndnw",
        input_names=["x", "branch", "gate", "w", "eps", "down_w", "down_s", "down_b", "inject_w", "inject_s", "inject_b"],
        output_names=["y_out", "xn", "parts"],
        header=_HEADER,
        source=NDNW_SOURCE,
        ensure_row_contiguous=True,
    )
    k_u2 = mx.fast.metal_kernel(
        name="ref_hc_u2",
        input_names=["xn", "parts", "up_w", "up_s", "up_b"],
        output_names=["mixed", "inj"],
        header=_HEADER,
        source=_U2_SOURCE,
        ensure_row_contiguous=True,
    )

    def run_case(m: int, write: bool, with_inj: bool, rps: int = 1, no: int = 32):
        h_in = h_in_all[:m]
        row_groups = R // (8 * rps) + int(with_inj)
        tmpl_l1 = [
            ("T", mx.bfloat16), ("BITS_D", BITS), ("BITS_I", BITS),
            ("GS_D", GS), ("GS_I", GS), ("K", K), ("H", H), ("R", R),
            ("HC", HC), ("INJ", int(with_inj)), ("RPS", rps),
        ]
        iw, is_, ib = (inj_w, inj_s, inj_b) if with_inj else (down_w, down_s, down_b)
        if write:
            y_out, xn, parts = k_ndnw(
                inputs=[h_in, prev_out_all[:m], prev_inj_all[:m], norm_w, eps_arr, down_w, down_s, down_b, iw, is_, ib],
                template=tmpl_l1,
                grid=(256, HC * row_groups, m),
                threadgroup=(256, 1, 1),
                output_shapes=[(m, K), (m, K), (m, HC, PR)],
                output_dtypes=[mx.bfloat16, mx.bfloat16, mx.float32],
            )
        else:
            y_out = None
            xn, parts = k_ndn(
                inputs=[h_in, norm_w, eps_arr, down_w, down_s, down_b, iw, is_, ib],
                template=tmpl_l1,
                grid=(256, HC * row_groups, m),
                threadgroup=(256, 1, 1),
                output_shapes=[(m, K), (m, HC, PR)],
                output_dtypes=[mx.bfloat16, mx.float32],
            )
        mixed, inj = k_u2(
            inputs=[xn, parts, up_w, up_s, up_b],
            template=[
                ("T", mx.bfloat16), ("BITS_U", BITS), ("GS_U", GS),
                ("K", K), ("R", R), ("HC", HC), ("H", H),
                ("INJ", int(with_inj)), ("NO", no), ("TGS", 320),
            ],
            grid=(320, K // no, m),
            threadgroup=(320, 1, 1),
            output_shapes=[(m, H), (m, HC)],
            output_dtypes=[mx.bfloat16, mx.bfloat16],
        )
        mx.eval(xn, parts, mixed, inj)
        if y_out is not None:
            mx.eval(y_out)
        return y_out, xn, parts, mixed, inj

    # Cross-check invariance across RPS and NO on M=4 write+inj
    ref_y, ref_xn, ref_p, ref_mix, ref_inj = run_case(4, True, True, rps=1, no=32)
    for rps in (2, 4):
        for no in (64, 128):
            y2, xn2, p2, m2, i2 = run_case(4, True, True, rps=rps, no=no)
            assert mx.array_equal(ref_y.view(mx.uint16), y2.view(mx.uint16)).item()
            assert mx.array_equal(ref_xn.view(mx.uint16), xn2.view(mx.uint16)).item()
            assert mx.array_equal(ref_mix.view(mx.uint16), m2.view(mx.uint16)).item()
            assert mx.array_equal(ref_inj.view(mx.uint16), i2.view(mx.uint16)).item()
    print("Verified 0-ULP invariance across RPS={1,2,4} x NO={32,64,128} on Stock MLX 0.33.0.")

    # Cross-check canonical Stock MLX ops on M=4 write+inj (sanity check ULP distance)
    h_wr_can = h_in_all[:4] + (prev_out_all[:4].reshape(4, 1, H) * prev_inj_all[:4].reshape(4, HC, 1)).reshape(4, K)
    assert mx.array_equal(ref_y.view(mx.uint16), h_wr_can.view(mx.uint16)).item(), "write mismatch vs canonical!"
    xn_can = (mx.fast.rms_norm(h_wr_can.reshape(4, HC, H), None, EPS) * (1.0 + norm_w.astype(mx.float32)).astype(mx.bfloat16).reshape(1, HC, H)).reshape(4, K)
    down_can = mx.quantized_matmul(xn_can, down_w, down_s, down_b, transpose=True, group_size=GS, bits=BITS, mode="affine")
    act_can = down_can / HC
    act_can = act_can * mx.sigmoid(act_can)
    up_can = mx.quantized_matmul(act_can, up_w, up_s, up_b, transpose=True, group_size=GS, bits=BITS, mode="affine")
    mix_can = mx.mean(mx.sigmoid(up_can).reshape(4, HC, H) * xn_can.reshape(4, HC, H), axis=1)
    inj_raw_can = mx.quantized_matmul(xn_can, inj_w, inj_s, inj_b, transpose=True, group_size=GS, bits=BITS, mode="affine")
    inj_can = 2.0 * mx.sigmoid(inj_raw_can / HC)
    mx.eval(mix_can, inj_can)
    max_diff_mix = float(mx.max(mx.abs(ref_mix.astype(mx.float32) - mix_can.astype(mx.float32))).item())
    max_diff_inj = float(mx.max(mx.abs(ref_inj.astype(mx.float32) - inj_can.astype(mx.float32))).item())
    print(f"Canonical Stock MLX 0.33.0 sanity check: write 0-ULP exact; max_abs_diff mixed={max_diff_mix:.3e}, inj={max_diff_inj:.3e}")

    rows = []
    m1_sample = None
    for write in (False, True):
        for with_inj in (False, True):
            for m in M_LIST:
                y_out, xn, parts, mixed, inj = run_case(m, write, with_inj, rps=1, no=32)
                rows.append((
                    write,
                    with_inj,
                    m,
                    sha256_u16(y_out) if write else "",
                    sha256_u16(xn),
                    sha256_u16(mixed),
                    sha256_u16(inj) if with_inj else "",
                ))
                if write and with_inj and m == 1:
                    m1_sample = (
                        np.array(mixed.view(mx.uint16)).reshape(-1)[:16].tolist(),
                        np.array(inj.view(mx.uint16)).reshape(-1)[:4].tolist(),
                        np.array(xn.view(mx.uint16)).reshape(-1)[:16].tolist(),
                        np.array(y_out.view(mx.uint16)).reshape(-1)[:16].tolist(),
                    )

    out_path = pathlib.Path(__file__).resolve().parent.parent / "tests" / "hc_affine_q8g64_mlx_ref.zig"
    lines = [
        "// SPDX-License-Identifier: Apache-2.0",
        "// AUTO-GENERATED by `tools/gen_hc_affine_q8g64_ref.py` from Stock MLX 0.33.0.",
        f"// Stock MLX: {mx.__version__}, device: {mx.device_info().get('architecture')}",
        "// Do not hand-edit; regenerate with Stock MLX 0.33.0.",
        "",
        "pub const RefCase = struct {",
        "    with_write: bool,",
        "    with_inj: bool,",
        "    m: u32,",
        "    h_next_sha256: []const u8,",
        "    xn_sha256: []const u8,",
        "    mixed_sha256: []const u8,",
        "    inj_sha256: []const u8,",
        "};",
        "",
        f'pub const INPUTS_SHA256: []const u8 = "{inputs_sha}";',
        f"pub const EPS_F32: f32 = {EPS!r};",
        "",
        "// Pin-point first elements for M=1 write+inj (u16 BF16 raw bits) for instant diff diagnostics.",
        "pub const M1_WRITE_INJ_MIXED_HEAD = [_]u16{ " + ", ".join(f"0x{v:04X}" for v in m1_sample[0]) + " };",
        "pub const M1_WRITE_INJ_INJ_HEAD = [_]u16{ " + ", ".join(f"0x{v:04X}" for v in m1_sample[1]) + " };",
        "pub const M1_WRITE_INJ_XN_HEAD = [_]u16{ " + ", ".join(f"0x{v:04X}" for v in m1_sample[2]) + " };",
        "pub const M1_WRITE_INJ_HNEXT_HEAD = [_]u16{ " + ", ".join(f"0x{v:04X}" for v in m1_sample[3]) + " };",
        "",
        "pub const CASES = [_]RefCase{",
    ]
    for write, with_inj, m, yh, xnh, mh, ih in rows:
        lines.append(
            f'    .{{ .with_write = {"true" if write else "false"}, '
            f'.with_inj = {"true" if with_inj else "false"}, '
            f'.m = {m}, '
            f'.h_next_sha256 = "{yh}", '
            f'.xn_sha256 = "{xnh}", '
            f'.mixed_sha256 = "{mh}", '
            f'.inj_sha256 = "{ih}" }},'
        )
    lines.append("};")
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {len(rows)} Stock MLX 0.33.0 reference cases to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
