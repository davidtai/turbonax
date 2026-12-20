// SPDX-License-Identifier: Apache-2.0
// TurboNAX 1.x hand-written Metal 4.0 Wave-31B 0-ULP ping-pong `x_smem` HINT8 Decode GEMV baseline.
// Extracted directly from `v1-mlx-shim:src/w8a8/hint8_gemv.metal` (HINT8_STEP=2, GEMV_SMEM_X=1,
// GEMV_NSG=4, GEMV_RPT=1, B_BLK=256, IS_ROW_MODE=0, XT=bfloat, TY=bfloat).
// Adapted only in its `kernel void` signature and buffer bindings for Quicksilver launch.
// Zero MLX dependencies.

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

struct V1Hint8GemvParams {
    uint m_dim;
    uint n_dim;
    uint k_dim;
};

template <int BM>
inline void v1_hint8_gemv_load_x_smem(
    const device bfloat* x_rot,
    threadgroup bfloat* x_smem,
    int slot,
    int blk_idx,
    int M,
    int K,
    uint sgi,
    uint lane
) {
    constexpr int B_BLK = 256;
    constexpr int NSG = 4;
    const size_t blk_off = size_t(blk_idx) * size_t(B_BLK);
    threadgroup bfloat* dst_base = x_smem + size_t(slot) * size_t(BM * B_BLK);
    for (int m_l = int(sgi); m_l < BM; m_l += NSG) {
        const int m_safe = (m_l < M) ? m_l : (M - 1);
        const device bfloat* src = x_rot + size_t(m_safe) * size_t(K) + blk_off;
        threadgroup bfloat* dst = dst_base + size_t(m_l) * size_t(B_BLK);
        *reinterpret_cast<threadgroup uint4*>(dst + int(lane) * 8) =
            *reinterpret_cast<const device uint4*>(src + int(lane) * 8);
    }
}

template <int BM>
inline void v1_hint8_gemv_body(
    const device bfloat* x_rot,
    const device int8_t* wq,
    const device float* ws,
    device bfloat* y,
    constant V1Hint8GemvParams& p,
    threadgroup bfloat* x_smem,
    uint3 tgid,
    uint sgi,
    uint lane
) {
    constexpr int NSG = 4;
    constexpr int B_BLK = 256;
    constexpr int LPR = B_BLK / 16;          // 16
    constexpr int BASE_ROWS_SG = 32 / LPR;   // 2
    constexpr int BN = NSG * BASE_ROWS_SG;   // 8

    const int M = int(p.m_dim);
    const int N = int(p.n_dim);
    const int K = int(p.k_dim);
    if (M <= 0 || N <= 0 || K <= 0 || (K % B_BLK) != 0) return;

    const int row_in_sg = int(lane) / LPR;
    const int lk = int(lane) & (LPR - 1);
    const int n_tg = int(tgid.x) * BN;
    const int n_row = n_tg + int(sgi) * BASE_ROWS_SG + row_in_sg;
    const bool live_n = n_row < N;
    const int n_safe = live_n ? n_row : (N - 1);
    const device int8_t* w_row = wq + size_t(n_safe) * size_t(K);
    const int nb = K / B_BLK;

    float acc[BM];
#pragma clang loop unroll(full)
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    if (nb > 0) {
        uint4 w4_c0 = *reinterpret_cast<const device uint4*>(w_row + lk * 16);
        float ws_c0 = ws[size_t(n_safe)];
        uint4 w4_c1 = uint4(0u);
        float ws_c1 = 0.0f;
        if (1 < nb) {
            w4_c1 = *reinterpret_cast<const device uint4*>(w_row + B_BLK + lk * 16);
            ws_c1 = ws[size_t(N) + size_t(n_safe)];
        }

        v1_hint8_gemv_load_x_smem<BM>(x_rot, x_smem, 0, 0, M, K, sgi, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int b = 0; b < nb; b += 2) {
            uint4 w4_n0 = uint4(0u);
            uint4 w4_n1 = uint4(0u);
            float ws_n0 = 0.0f;
            float ws_n1 = 0.0f;
            if (b + 2 < nb) {
                const int k_n0 = (b + 2) * B_BLK + lk * 16;
                w4_n0 = *reinterpret_cast<const device uint4*>(w_row + k_n0);
                ws_n0 = ws[size_t(b + 2) * size_t(N) + size_t(n_safe)];
            }
            if (b + 3 < nb) {
                const int k_n1 = (b + 3) * B_BLK + lk * 16;
                w4_n1 = *reinterpret_cast<const device uint4*>(w_row + k_n1);
                ws_n1 = ws[size_t(b + 3) * size_t(N) + size_t(n_safe)];
            }
            if (b + 1 < nb) {
                v1_hint8_gemv_load_x_smem<BM>(x_rot, x_smem, 1, b + 1, M, K, sgi, lane);
            }

            {
                const float4 w0 = float4(as_type<char4>(w4_c0.x));
                const float4 w1 = float4(as_type<char4>(w4_c0.y));
                const float4 w2 = float4(as_type<char4>(w4_c0.z));
                const float4 w3 = float4(as_type<char4>(w4_c0.w));
#pragma clang loop unroll(full)
                for (int m = 0; m < BM; ++m) {
                    const threadgroup uint4* xu = reinterpret_cast<const threadgroup uint4*>(
                        x_smem + size_t(m) * size_t(B_BLK) + size_t(lk) * 16u
                    );
                    const uint4 u0 = xu[0];
                    const uint4 u1 = xu[1];
                    const float4 x0_f = float4(as_type<vec<bfloat, 4>>(u0.xy));
                    const float4 x1_f = float4(as_type<vec<bfloat, 4>>(u0.zw));
                    const float4 x2_f = float4(as_type<vec<bfloat, 4>>(u1.xy));
                    const float4 x3_f = float4(as_type<vec<bfloat, 4>>(u1.zw));
                    const float d = dot(x0_f, w0) + dot(x1_f, w1) + dot(x2_f, w2) + dot(x3_f, w3);
                    acc[m] = fma(d, ws_c0, acc[m]);
                }
            }

            if (b + 1 < nb) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (b + 2 < nb) {
                    v1_hint8_gemv_load_x_smem<BM>(x_rot, x_smem, 0, b + 2, M, K, sgi, lane);
                }
                {
                    const float4 w0 = float4(as_type<char4>(w4_c1.x));
                    const float4 w1 = float4(as_type<char4>(w4_c1.y));
                    const float4 w2 = float4(as_type<char4>(w4_c1.z));
                    const float4 w3 = float4(as_type<char4>(w4_c1.w));
#pragma clang loop unroll(full)
                    for (int m = 0; m < BM; ++m) {
                        const threadgroup uint4* xu = reinterpret_cast<const threadgroup uint4*>(
                            x_smem + size_t(BM * B_BLK) + size_t(m) * size_t(B_BLK) + size_t(lk) * 16u
                        );
                        const uint4 u0 = xu[0];
                        const uint4 u1 = xu[1];
                        const float4 x0_f = float4(as_type<vec<bfloat, 4>>(u0.xy));
                        const float4 x1_f = float4(as_type<vec<bfloat, 4>>(u0.zw));
                        const float4 x2_f = float4(as_type<vec<bfloat, 4>>(u1.xy));
                        const float4 x3_f = float4(as_type<vec<bfloat, 4>>(u1.zw));
                        const float d = dot(x0_f, w0) + dot(x1_f, w1) + dot(x2_f, w2) + dot(x3_f, w3);
                        acc[m] = fma(d, ws_c1, acc[m]);
                    }
                }
                if (b + 2 < nb) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            w4_c0 = w4_n0;
            w4_c1 = w4_n1;
            ws_c0 = ws_n0;
            ws_c1 = ws_n1;
        }
    }

#pragma clang loop unroll(full)
    for (int m = 0; m < BM; ++m) {
#pragma clang loop unroll(full)
        for (ushort off = 1u; off < ushort(LPR); off <<= 1u) {
            acc[m] += simd_shuffle_xor(acc[m], off);
        }
    }

    if (lk == 0 && live_n) {
#pragma clang loop unroll(full)
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                y[size_t(m) * size_t(N) + size_t(n_row)] = bfloat(acc[m]);
            }
        }
    }
}

kernel void v1_hint8_gemv_m1(
    const device bfloat* x_rot [[buffer(0)]],
    const device int8_t* wq [[buffer(1)]],
    const device float* ws [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant V1Hint8GemvParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup bfloat x_smem[2 * 1 * 256] __attribute__((aligned(16)));
    v1_hint8_gemv_body<1>(x_rot, wq, ws, y, p, x_smem, tgid, sgi, lane);
}

kernel void v1_hint8_gemv_m4(
    const device bfloat* x_rot [[buffer(0)]],
    const device int8_t* wq [[buffer(1)]],
    const device float* ws [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant V1Hint8GemvParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup bfloat x_smem[2 * 4 * 256] __attribute__((aligned(16)));
    v1_hint8_gemv_body<4>(x_rot, wq, ws, y, p, x_smem, tgid, sgi, lane);
}
