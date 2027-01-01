// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Wide-M Q2-G64 Draft LM-Head Pass-1 Cores (`groups/nax_int8/`).
//
// Verbatim ports of `src/w8a8/hint8_decode.metal` (`Q2_WIDE_NAX` & `Q2_WIDE_NAX_M128_BN64`):
//   1. `Q2G64WideNaxCore`:         `BM_CHUNK=64`,  `BN=128`, `NSG=4`, 18,432 B SMEM, TG `(128, 1, 1)` (`M = 13..64`, handles `1..1024`)
//   2. `Q2G64WideNaxM128Bn64Core`: `BM_CHUNK=128`, `BN=64`,  `NSG=4`,  9,216 B SMEM, TG `(128, 1, 1)` (`M = 65..1024`, handles `1..1024`)
//
// Strict IEEE-754 non-finite propagation via `Q2FiniteBits::is_finite`, `qs_simd_max_nan_f32`,
// and `qs_simd_min_u32_fast` (zero non-finite-unsafe calls, zero stack allocas, `.mlx_safe`).

#ifndef QS_Q2_WIDE_NAX_CORE_QKH_HPP
#define QS_Q2_WIDE_NAX_CORE_QKH_HPP

#include "nax_int8/q2_lm_head_core.qkh.hpp"

namespace qs_cores {

// =============================================================================
// Core 1: Q2G64WideNaxCore (verbatim port of `Q2_WIDE_NAX`, BM_CHUNK=64, BN=128)
// =============================================================================
struct Q2G64WideNaxCore {
    QS_STATIC_CONSTEXPR qs_u32 kSmemBytes = 4u * 32u * 72u * 2u; // 18,432 B

    template <typename Binding>
    static constexpr qs_u32 smem_bytes() { return kSmemBytes; }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        constexpr bool NEED_LSE = Binding::in_t::Impl::kNeedLse;
        constexpr int NSG = 4;
        constexpr int BN_SG = 32;
        constexpr int BN = NSG * BN_SG; // 128
        constexpr int BK = 64;
        constexpr int W_STRIDE = 72; // 144 B/row: 16B-aligned & avoids 32-bank conflicts
        constexpr int TOP_K_P1 = 4;

        const int M = int(p.qs__op_m_rows);
        const int K = int(p.qs__op_k_dim);
        const int ng64 = K / 64;
        const int VOCAB = int(p.qs__op_vocab);
        const int NUM_TGS = int(p.qs__op_num_tgs);
        const bool has_mask = (p.qs__op_has_mask != 0u);
        const uint sgi = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        const int tgid = int(QS_BLOCK_IDX_X());
        const int n0 = tgid * BN;
        const int n_sg = n0 + int(sgi) * BN_SG;
        const int n_row = n_sg + int(lane);
        const bool live_row = (n_row < VOCAB);

        threadgroup half* w_sg = reinterpret_cast<threadgroup half*>(smem_raw) + int(sgi) * (BN_SG * W_STRIDE);
        threadgroup half* w_dst = w_sg + int(lane) * W_STRIDE;
        threadgroup float* scores_all = reinterpret_cast<threadgroup float*>(smem_raw);
        threadgroup float* scores_sg = scores_all + int(sgi) * (16 * BN_SG);

        const ushort4 q2_mask_h = ushort4(0x6400u);
        const half4 q2_bias_h = half4(1024.0h);
#define Q2_WIDE_NAX_DECODE16(u_, h0_, h1_, h2_, h3_)                                      \
        do {                                                                              \
            const uint uv_ = (u_);                                                        \
            const ushort4 a0_ = ushort4(uv_, uv_ >> 2, uv_ >> 4, uv_ >> 6) & ushort4(3u); \
            const ushort4 a1_ = ushort4(uv_ >> 8, uv_ >> 10, uv_ >> 12, uv_ >> 14) & ushort4(3u); \
            const ushort4 a2_ = ushort4(uv_ >> 16, uv_ >> 18, uv_ >> 20, uv_ >> 22) & ushort4(3u); \
            const ushort4 a3_ = ushort4(uv_ >> 24, uv_ >> 26, uv_ >> 28, uv_ >> 30) & ushort4(3u); \
            (h0_) = as_type<half4>(a0_ | q2_mask_h) - q2_bias_h;                          \
            (h1_) = as_type<half4>(a1_ | q2_mask_h) - q2_bias_h;                          \
            (h2_) = as_type<half4>(a2_ | q2_mask_h) - q2_bias_h;                          \
            (h3_) = as_type<half4>(a3_ | q2_mask_h) - q2_bias_h;                          \
        } while (0)

        const device uchar* w_row = live_row ? (b.qs__op_wq_q2 + size_t(n_row) * size_t(K / 4)) : nullptr;
        const device half* ws_q2 = reinterpret_cast<const device half*>(b.qs__op_ws_q2);
        const device half* wb_q2 = reinterpret_cast<const device half*>(b.qs__op_wb_q2);
        const size_t sb_row_off = live_row ? (size_t(n_row) * size_t(ng64)) : 0u;

        constexpr auto mm_desc = matmul2d_descriptor(
            16, BN_SG, BK, false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<mm_desc, metal::execution_simdgroup> gemm_op;

        const device half* x_base = reinterpret_cast<const device half*>(b.qs__op_x_rot);
        const int rows_ref = (M < 16) ? M : 16;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tA_ref(
            const_cast<device half*>(x_base),
            dextents<int32_t, 2>(BK, rows_ref),
            array<int32_t, 2>({1, K}));
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(
            w_sg,
            dextents<int32_t, 2>(BK, BN_SG),
            array<int32_t, 2>({1, W_STRIDE}));
        auto c0 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
        auto c1 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
        auto c2 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
        auto c3 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();

        for (int m_chunk = 0; m_chunk < M; m_chunk += 64) {
            const int rem_m = M - m_chunk;
            const int rows_chunk = (rem_m < 64) ? rem_m : 64;
            const int n_tiles = (rows_chunk + 15) / 16;
            const int rows0 = (rows_chunk < 16) ? rows_chunk : 16;
            const int r1_rem = rows_chunk - 16;
            const int rows1 = (r1_rem <= 0) ? 0 : ((r1_rem < 16) ? r1_rem : 16);
            const int r2_rem = rows_chunk - 32;
            const int rows2 = (r2_rem <= 0) ? 0 : ((r2_rem < 16) ? r2_rem : 16);
            const int r3_rem = rows_chunk - 48;
            const int rows3 = (r3_rem <= 0) ? 0 : ((r3_rem < 16) ? r3_rem : 16);

            TNX_FOR_HELD_V(c0, ci0) c0[ci0] = 0.0f;
            if (n_tiles > 1) { TNX_FOR_HELD_V(c1, ci1) c1[ci1] = 0.0f; }
            if (n_tiles > 2) { TNX_FOR_HELD_V(c2, ci2) c2[ci2] = 0.0f; }
            if (n_tiles > 3) { TNX_FOR_HELD_V(c3, ci3) c3[ci3] = 0.0f; }

            const device half* x_p0 = x_base + size_t(m_chunk) * size_t(K);
            const device half* x_p1 = x_p0 + size_t(16) * size_t(K);
            const device half* x_p2 = x_p0 + size_t(32) * size_t(K);
            const device half* x_p3 = x_p0 + size_t(48) * size_t(K);

            uint4 pw_cur = live_row ? *reinterpret_cast<const device uint4*>(w_row) : uint4(0);
            half qs_cur = live_row ? ws_q2[sb_row_off] : 0.0h;
            half qb_cur = live_row ? wb_q2[sb_row_off] : 0.0h;

            for (int g = 0; g < ng64; ++g) {
                uint4 pw_nxt = uint4(0);
                half qs_nxt = 0.0h;
                half qb_nxt = 0.0h;
                const int g_nxt = g + 1;
                if (g_nxt < ng64 && live_row) {
                    pw_nxt = *reinterpret_cast<const device uint4*>(w_row + size_t(g_nxt) * 16u);
                    qs_nxt = ws_q2[sb_row_off + size_t(g_nxt)];
                    qb_nxt = wb_q2[sb_row_off + size_t(g_nxt)];
                }

                if (live_row) {
                    const half4 qs4 = half4(qs_cur);
                    const half4 qb4 = half4(qb_cur);
                    half4 h0, h1, h2, h3;
                    Q2_WIDE_NAX_DECODE16(pw_cur.x, h0, h1, h2, h3);
                    *reinterpret_cast<threadgroup uint4*>(w_dst + 0)  = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
                    *reinterpret_cast<threadgroup uint4*>(w_dst + 8)  = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
                    Q2_WIDE_NAX_DECODE16(pw_cur.y, h0, h1, h2, h3);
                    *reinterpret_cast<threadgroup uint4*>(w_dst + 16) = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
                    *reinterpret_cast<threadgroup uint4*>(w_dst + 24) = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
                    Q2_WIDE_NAX_DECODE16(pw_cur.z, h0, h1, h2, h3);
                    *reinterpret_cast<threadgroup uint4*>(w_dst + 32) = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
                    *reinterpret_cast<threadgroup uint4*>(w_dst + 40) = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
                    Q2_WIDE_NAX_DECODE16(pw_cur.w, h0, h1, h2, h3);
                    *reinterpret_cast<threadgroup uint4*>(w_dst + 48) = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
                    *reinterpret_cast<threadgroup uint4*>(w_dst + 56) = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
                } else {
#pragma clang loop unroll(full)
                    for (int u = 0; u < 8; ++u) {
                        *reinterpret_cast<threadgroup uint4*>(w_dst + u * 8) = uint4(0);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                const size_t k_off = size_t(g) * 64u;
                tensor<device half, dextents<int32_t, 2>, tensor_inline> tA0(
                    const_cast<device half*>(x_p0 + k_off),
                    dextents<int32_t, 2>(BK, rows0),
                    array<int32_t, 2>({1, K}));
                gemm_op.run(tA0, tB, c0);
                if (n_tiles > 1) {
                    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA1(
                        const_cast<device half*>(x_p1 + k_off),
                        dextents<int32_t, 2>(BK, rows1),
                        array<int32_t, 2>({1, K}));
                    gemm_op.run(tA1, tB, c1);
                }
                if (n_tiles > 2) {
                    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA2(
                        const_cast<device half*>(x_p2 + k_off),
                        dextents<int32_t, 2>(BK, rows2),
                        array<int32_t, 2>({1, K}));
                    gemm_op.run(tA2, tB, c2);
                }
                if (n_tiles > 3) {
                    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA3(
                        const_cast<device half*>(x_p3 + k_off),
                        dextents<int32_t, 2>(BK, rows3),
                        array<int32_t, 2>({1, K}));
                    gemm_op.run(tA3, tB, c3);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                pw_cur = pw_nxt;
                qs_cur = qs_nxt;
                qb_cur = qb_nxt;
            }

            tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(
                scores_sg,
                dextents<int32_t, 2>(BN_SG, 16),
                array<int32_t, 2>({1, BN_SG}));
            for (int t = 0; t < n_tiles; ++t) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (t == 0) {
                    c0.store(tS);
                } else if (t == 1) {
                    c1.store(tS);
                } else if (t == 2) {
                    c2.store(tS);
                } else {
                    c3.store(tS);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const int m_t = m_chunk + t * 16;
                const int rem_t = M - m_t;
                const int rows_t = (rem_t < 16) ? rem_t : 16;
                for (int r = int(sgi); r < rows_t; r += NSG) {
                    const int m_row = m_t + r;
                    const size_t ms_idx = size_t(m_row) * size_t(NUM_TGS) + size_t(tgid);
                    float top_v = -INFINITY;
                    int top_i = VOCAB;
                    float acc_max = -INFINITY;
                    float acc_sum = 0.0f;
                    uint row_nf = 0u;
#pragma clang loop unroll(full)
                    for (int sg_c = 0; sg_c < NSG; ++sg_c) {
                        const int col_n = n0 + sg_c * BN_SG + int(lane);
                        float val = -INFINITY;
                        int idx = VOCAB;
                        if (col_n < VOCAB) {
                            bool is_masked = false;
                            if (has_mask) is_masked = (b.qs__op_mask[col_n] != 0u);
                            if (!is_masked) {
                                const float cval = float(bfloat(scores_all[sg_c * (16 * BN_SG) + r * BN_SG + int(lane)]));
                                if (qs_q2_lm_detail::Q2FiniteBits::is_finite(cval)) {
                                    val = cval;
                                    idx = col_n;
                                } else {
                                    row_nf = 1u;
                                }
                            }
                        }
                        if constexpr (NEED_LSE) {
                            const float lmax = qs_simd_max_nan_f32(val);
                            const float lsum = simd_sum((qs_q2_lm_detail::Q2FiniteBits::is_finite(val) && qs_q2_lm_detail::Q2FiniteBits::is_finite(lmax)) ? exp(val - lmax) : 0.0f);
                            if (qs_q2_lm_detail::Q2FiniteBits::is_finite(lmax) && lsum > 0.0f) {
                                if (acc_max == -INFINITY) {
                                    acc_max = lmax;
                                    acc_sum = lsum;
                                } else if (lmax > acc_max) {
                                    acc_sum = acc_sum * exp(acc_max - lmax) + lsum;
                                    acc_max = lmax;
                                } else {
                                    acc_sum += lsum * exp(lmax - acc_max);
                                }
                            }
                        }
                        if (sg_c == 0) {
#pragma clang loop unroll(full)
                            for (int kr = 0; kr < TOP_K_P1; ++kr) {
                                const float bval = qs_simd_max_nan_f32(val);
                                const uint bidu = qs_simd_min_u32_fast((val == bval) ? uint(idx) : 0xFFFFFFFFu);
                                const uint win = qs_simd_min_u32_fast((val == bval && uint(idx) == bidu) ? lane : 64u);
                                if (lane == uint(kr)) {
                                    top_v = bval;
                                    top_i = qs_q2_lm_detail::Q2FiniteBits::is_finite(bval) ? int(bidu) : VOCAB;
                                }
                                if (lane == win) {
                                    val = -INFINITY;
                                    idx = VOCAB;
                                }
                            }
                        } else {
                            const float thresh_v = simd_shuffle(top_v, ushort(TOP_K_P1 - 1));
                            const int thresh_i = simd_shuffle(top_i, ushort(TOP_K_P1 - 1));
                            const float cmax = qs_simd_max_nan_f32(val);
                            const uint cidu = qs_simd_min_u32_fast((val == cmax) ? uint(idx) : 0xFFFFFFFFu);
                            if (cmax > thresh_v || (cmax == thresh_v && cidu < uint(thresh_i))) {
                                float mv = (lane < uint(TOP_K_P1)) ? top_v : -INFINITY;
                                int mi = (lane < uint(TOP_K_P1)) ? top_i : VOCAB;
#pragma clang loop unroll(full)
                                for (int kr = 0; kr < TOP_K_P1; ++kr) {
                                    const float bval = qs_simd_max_nan_f32(val);
                                    const uint bidu = qs_simd_min_u32_fast((val == bval) ? uint(idx) : 0xFFFFFFFFu);
                                    const uint win = qs_simd_min_u32_fast((val == bval && uint(idx) == bidu) ? lane : 64u);
                                    if (lane == uint(TOP_K_P1 + kr)) {
                                        mv = bval;
                                        mi = qs_q2_lm_detail::Q2FiniteBits::is_finite(bval) ? int(bidu) : VOCAB;
                                    }
                                    if (lane == win) {
                                        val = -INFINITY;
                                        idx = VOCAB;
                                    }
                                }
#pragma clang loop unroll(full)
                                for (int kr = 0; kr < TOP_K_P1; ++kr) {
                                    const float bval = qs_simd_max_nan_f32(mv);
                                    const uint bidu = qs_simd_min_u32_fast((mv == bval) ? uint(mi) : 0xFFFFFFFFu);
                                    const uint win = qs_simd_min_u32_fast((mv == bval && uint(mi) == bidu) ? lane : 64u);
                                    if (lane == uint(kr)) {
                                        top_v = bval;
                                        top_i = qs_q2_lm_detail::Q2FiniteBits::is_finite(bval) ? int(bidu) : VOCAB;
                                    }
                                    if (lane == win) {
                                        mv = -INFINITY;
                                        mi = VOCAB;
                                    }
                                }
                            }
                        }
                    }
                    const bool tg_row_nonfinite = simd_any(row_nf != 0u);
                    if constexpr (NEED_LSE) {
                        if (lane == 0u) {
                            b.qs__op_out_max[ms_idx] = tg_row_nonfinite ? NAN : acc_max;
                            b.qs__op_out_sum[ms_idx] = tg_row_nonfinite ? NAN : acc_sum;
                        }
                    }
                    if (lane < uint(TOP_K_P1)) {
                        const size_t base_k = ms_idx * size_t(TOP_K_P1);
                        const bool poison_slot = tg_row_nonfinite && (lane == 0u);
                        b.qs__op_out_v[base_k + size_t(lane)] = poison_slot ? NAN : top_v;
                        b.qs__op_out_i[base_k + size_t(lane)] = (!poison_slot && qs_q2_lm_detail::Q2FiniteBits::is_finite(top_v)) ? top_i : VOCAB;
                    }
                }
            }
            if (m_chunk + 64 < M) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
#undef Q2_WIDE_NAX_DECODE16
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

// =============================================================================
// Core 2: Q2G64WideNaxM128Bn64Core (verbatim port of `Q2_WIDE_NAX_M128_BN64`,
//         BM_CHUNK=128, BN=64, NSG=4, 9,216 B SMEM)
// =============================================================================
struct Q2G64WideNaxM128Bn64Core {
    QS_STATIC_CONSTEXPR qs_u32 kSmemBytes = 64u * 72u * 2u; // 9,216 B

    template <typename Binding>
    static constexpr qs_u32 smem_bytes() { return kSmemBytes; }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        constexpr bool NEED_LSE = Binding::in_t::Impl::kNeedLse;
        constexpr int NSG = 4;
        constexpr int BN_SG = 32;
        constexpr int BN = 64;
        constexpr int BK = 64;
        constexpr int W_STRIDE = 72; // 144 B/row: 16B-aligned & avoids 32-bank conflicts
        constexpr int TOP_K_P1 = 4;

        const int M = int(p.qs__op_m_rows);
        const int K = int(p.qs__op_k_dim);
        const int ng64 = K / 64;
        const int VOCAB = int(p.qs__op_vocab);
        const int NUM_TGS = int(p.qs__op_num_tgs);
        const bool has_mask = (p.qs__op_has_mask != 0u);
        const uint sgi = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        const int sg_m = int(sgi >> 1);
        const int sg_n = int(sgi & 1u);
        const int decode_row = sg_n * BN_SG + sg_m * 16 + int(lane >> 1);
        const int half_k = int(lane & 1u);
        const int tgid = int(QS_BLOCK_IDX_X());
        const int n0 = tgid * BN;
        const int n_row = n0 + decode_row;
        const bool live_row = (n_row < VOCAB);

        threadgroup half* w_tg = reinterpret_cast<threadgroup half*>(smem_raw);
        threadgroup half* w_dst = w_tg + decode_row * W_STRIDE + half_k * 32;
        threadgroup half* w_sg = w_tg + sg_n * (BN_SG * W_STRIDE);
        threadgroup float* scores_all = reinterpret_cast<threadgroup float*>(smem_raw);
        threadgroup float* scores_sg = scores_all + int(sgi) * (16 * BN_SG);

        const ushort4 q2_mask_h = ushort4(0x6400u);
        const half4 q2_bias_h = half4(1024.0h);
#define Q2_WIDE_M128_DECODE16(u_, h0_, h1_, h2_, h3_)                                     \
        do {                                                                              \
            const uint uv_ = (u_);                                                        \
            const ushort4 a0_ = ushort4(uv_, uv_ >> 2, uv_ >> 4, uv_ >> 6) & ushort4(3u); \
            const ushort4 a1_ = ushort4(uv_ >> 8, uv_ >> 10, uv_ >> 12, uv_ >> 14) & ushort4(3u); \
            const ushort4 a2_ = ushort4(uv_ >> 16, uv_ >> 18, uv_ >> 20, uv_ >> 22) & ushort4(3u); \
            const ushort4 a3_ = ushort4(uv_ >> 24, uv_ >> 26, uv_ >> 28, uv_ >> 30) & ushort4(3u); \
            (h0_) = as_type<half4>(a0_ | q2_mask_h) - q2_bias_h;                          \
            (h1_) = as_type<half4>(a1_ | q2_mask_h) - q2_bias_h;                          \
            (h2_) = as_type<half4>(a2_ | q2_mask_h) - q2_bias_h;                          \
            (h3_) = as_type<half4>(a3_ | q2_mask_h) - q2_bias_h;                          \
        } while (0)

        const device uchar* w_row = live_row ? (b.qs__op_wq_q2 + size_t(n_row) * size_t(K / 4) + size_t(half_k) * 8u) : nullptr;
        const device half* ws_q2 = reinterpret_cast<const device half*>(b.qs__op_ws_q2);
        const device half* wb_q2 = reinterpret_cast<const device half*>(b.qs__op_wb_q2);
        const size_t sb_row_off = live_row ? (size_t(n_row) * size_t(ng64)) : 0u;

        constexpr auto mm_desc = matmul2d_descriptor(
            16, BN_SG, BK, false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<mm_desc, metal::execution_simdgroup> gemm_op;

        const device half* x_base = reinterpret_cast<const device half*>(b.qs__op_x_rot);
        const int rows_ref = (M < 16) ? M : 16;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tA_ref(
            const_cast<device half*>(x_base),
            dextents<int32_t, 2>(BK, rows_ref),
            array<int32_t, 2>({1, K}));
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(
            w_sg,
            dextents<int32_t, 2>(BK, BN_SG),
            array<int32_t, 2>({1, W_STRIDE}));
        auto c0 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
        auto c1 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
        auto c2 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
        auto c3 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();

        const int off0 = sg_m * 16;
        const int off1 = 32 + sg_m * 16;
        const int off2 = 64 + sg_m * 16;
        const int off3 = 96 + sg_m * 16;

        for (int m_chunk = 0; m_chunk < M; m_chunk += 128) {
            const int rem_m = M - m_chunk;
            const int rows_chunk = (rem_m < 128) ? rem_m : 128;
            const int n_pairs = (rows_chunk + 31) / 32;
            const int r0_rem = rows_chunk - off0;
            const int rows0 = (r0_rem <= 0) ? 0 : ((r0_rem < 16) ? r0_rem : 16);
            const int r1_rem = rows_chunk - off1;
            const int rows1 = (r1_rem <= 0) ? 0 : ((r1_rem < 16) ? r1_rem : 16);
            const int r2_rem = rows_chunk - off2;
            const int rows2 = (r2_rem <= 0) ? 0 : ((r2_rem < 16) ? r2_rem : 16);
            const int r3_rem = rows_chunk - off3;
            const int rows3 = (r3_rem <= 0) ? 0 : ((r3_rem < 16) ? r3_rem : 16);

            if (rows0 > 0) { TNX_FOR_HELD_V(c0, ci0) c0[ci0] = 0.0f; }
            if (rows1 > 0) { TNX_FOR_HELD_V(c1, ci1) c1[ci1] = 0.0f; }
            if (rows2 > 0) { TNX_FOR_HELD_V(c2, ci2) c2[ci2] = 0.0f; }
            if (rows3 > 0) { TNX_FOR_HELD_V(c3, ci3) c3[ci3] = 0.0f; }

            const device half* x_chunk = x_base + size_t(m_chunk) * size_t(K);
            const device half* x_p0 = x_chunk + size_t(off0) * size_t(K);
            const device half* x_p1 = x_chunk + size_t(off1) * size_t(K);
            const device half* x_p2 = x_chunk + size_t(off2) * size_t(K);
            const device half* x_p3 = x_chunk + size_t(off3) * size_t(K);

            uint2 pw_cur = live_row ? *reinterpret_cast<const device uint2*>(w_row) : uint2(0);
            half qs_cur = live_row ? ws_q2[sb_row_off] : 0.0h;
            half qb_cur = live_row ? wb_q2[sb_row_off] : 0.0h;

            for (int g = 0; g < ng64; ++g) {
                uint2 pw_nxt = uint2(0);
                half qs_nxt = 0.0h;
                half qb_nxt = 0.0h;
                const int g_nxt = g + 1;
                if (g_nxt < ng64 && live_row) {
                    pw_nxt = *reinterpret_cast<const device uint2*>(w_row + size_t(g_nxt) * 16u);
                    qs_nxt = ws_q2[sb_row_off + size_t(g_nxt)];
                    qb_nxt = wb_q2[sb_row_off + size_t(g_nxt)];
                }

                if (live_row) {
                    const half4 qs4 = half4(qs_cur);
                    const half4 qb4 = half4(qb_cur);
                    half4 h0, h1, h2, h3;
                    Q2_WIDE_M128_DECODE16(pw_cur.x, h0, h1, h2, h3);
                    *reinterpret_cast<threadgroup uint4*>(w_dst + 0)  = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
                    *reinterpret_cast<threadgroup uint4*>(w_dst + 8)  = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
                    Q2_WIDE_M128_DECODE16(pw_cur.y, h0, h1, h2, h3);
                    *reinterpret_cast<threadgroup uint4*>(w_dst + 16) = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
                    *reinterpret_cast<threadgroup uint4*>(w_dst + 24) = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
                } else {
#pragma clang loop unroll(full)
                    for (int u = 0; u < 4; ++u) {
                        *reinterpret_cast<threadgroup uint4*>(w_dst + u * 8) = uint4(0);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const size_t k_off = size_t(g) * 64u;
                if (rows0 > 0) {
                    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA0(
                        const_cast<device half*>(x_p0 + k_off),
                        dextents<int32_t, 2>(BK, rows0),
                        array<int32_t, 2>({1, K}));
                    gemm_op.run(tA0, tB, c0);
                }
                if (rows1 > 0) {
                    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA1(
                        const_cast<device half*>(x_p1 + k_off),
                        dextents<int32_t, 2>(BK, rows1),
                        array<int32_t, 2>({1, K}));
                    gemm_op.run(tA1, tB, c1);
                }
                if (rows2 > 0) {
                    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA2(
                        const_cast<device half*>(x_p2 + k_off),
                        dextents<int32_t, 2>(BK, rows2),
                        array<int32_t, 2>({1, K}));
                    gemm_op.run(tA2, tB, c2);
                }
                if (rows3 > 0) {
                    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA3(
                        const_cast<device half*>(x_p3 + k_off),
                        dextents<int32_t, 2>(BK, rows3),
                        array<int32_t, 2>({1, K}));
                    gemm_op.run(tA3, tB, c3);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                pw_cur = pw_nxt;
                qs_cur = qs_nxt;
                qb_cur = qb_nxt;
            }

            tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(
                scores_sg,
                dextents<int32_t, 2>(BN_SG, 16),
                array<int32_t, 2>({1, BN_SG}));
            for (int t = 0; t < n_pairs; ++t) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const int tile_rows = (t == 0) ? rows0 : ((t == 1) ? rows1 : ((t == 2) ? rows2 : rows3));
                if (tile_rows > 0) {
                    if (t == 0) {
                        c0.store(tS);
                    } else if (t == 1) {
                        c1.store(tS);
                    } else if (t == 2) {
                        c2.store(tS);
                    } else {
                        c3.store(tS);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const int m_pair = m_chunk + t * 32;
                const int rem_p = M - m_pair;
                const int rows_pair = (rem_p < 32) ? rem_p : 32;
                for (int rp = int(sgi); rp < rows_pair; rp += NSG) {
                    const int sm = rp >> 4;
                    const int r = rp & 15;
                    const int m_row = m_pair + rp;
                    const size_t ms_idx = size_t(m_row) * size_t(NUM_TGS) + size_t(tgid);
                    float top_v = -INFINITY;
                    int top_i = VOCAB;
                    float acc_max = -INFINITY;
                    float acc_sum = 0.0f;
                    uint row_nf = 0u;
#pragma clang loop unroll(full)
                    for (int sg_c = 0; sg_c < 2; ++sg_c) {
                        const int col_n = n0 + sg_c * BN_SG + int(lane);
                        float val = -INFINITY;
                        int idx = VOCAB;
                        if (col_n < VOCAB) {
                            bool is_masked = false;
                            if (has_mask) is_masked = (b.qs__op_mask[col_n] != 0u);
                            if (!is_masked) {
                                const float cval = float(bfloat(scores_all[(sm * 2 + sg_c) * (16 * BN_SG) + r * BN_SG + int(lane)]));
                                if (qs_q2_lm_detail::Q2FiniteBits::is_finite(cval)) {
                                    val = cval;
                                    idx = col_n;
                                } else {
                                    row_nf = 1u;
                                }
                            }
                        }
                        if constexpr (NEED_LSE) {
                            const float lmax = qs_simd_max_nan_f32(val);
                            const float lsum = simd_sum((qs_q2_lm_detail::Q2FiniteBits::is_finite(val) && qs_q2_lm_detail::Q2FiniteBits::is_finite(lmax)) ? exp(val - lmax) : 0.0f);
                            if (qs_q2_lm_detail::Q2FiniteBits::is_finite(lmax) && lsum > 0.0f) {
                                if (acc_max == -INFINITY) {
                                    acc_max = lmax;
                                    acc_sum = lsum;
                                } else if (lmax > acc_max) {
                                    acc_sum = acc_sum * exp(acc_max - lmax) + lsum;
                                    acc_max = lmax;
                                } else {
                                    acc_sum += lsum * exp(lmax - acc_max);
                                }
                            }
                        }
                        if (sg_c == 0) {
#pragma clang loop unroll(full)
                            for (int kr = 0; kr < TOP_K_P1; ++kr) {
                                const float bval = qs_simd_max_nan_f32(val);
                                const uint bidu = qs_simd_min_u32_fast((val == bval) ? uint(idx) : 0xFFFFFFFFu);
                                const uint win = qs_simd_min_u32_fast((val == bval && uint(idx) == bidu) ? lane : 64u);
                                if (lane == uint(kr)) {
                                    top_v = bval;
                                    top_i = qs_q2_lm_detail::Q2FiniteBits::is_finite(bval) ? int(bidu) : VOCAB;
                                }
                                if (lane == win) {
                                    val = -INFINITY;
                                    idx = VOCAB;
                                }
                            }
                        } else {
                            const float thresh_v = simd_shuffle(top_v, ushort(TOP_K_P1 - 1));
                            const int thresh_i = simd_shuffle(top_i, ushort(TOP_K_P1 - 1));
                            const float cmax = qs_simd_max_nan_f32(val);
                            const uint cidu = qs_simd_min_u32_fast((val == cmax) ? uint(idx) : 0xFFFFFFFFu);
                            if (cmax > thresh_v || (cmax == thresh_v && cidu < uint(thresh_i))) {
                                float mv = (lane < uint(TOP_K_P1)) ? top_v : -INFINITY;
                                int mi = (lane < uint(TOP_K_P1)) ? top_i : VOCAB;
#pragma clang loop unroll(full)
                                for (int kr = 0; kr < TOP_K_P1; ++kr) {
                                    const float bval = qs_simd_max_nan_f32(val);
                                    const uint bidu = qs_simd_min_u32_fast((val == bval) ? uint(idx) : 0xFFFFFFFFu);
                                    const uint win = qs_simd_min_u32_fast((val == bval && uint(idx) == bidu) ? lane : 64u);
                                    if (lane == uint(TOP_K_P1 + kr)) {
                                        mv = bval;
                                        mi = qs_q2_lm_detail::Q2FiniteBits::is_finite(bval) ? int(bidu) : VOCAB;
                                    }
                                    if (lane == win) {
                                        val = -INFINITY;
                                        idx = VOCAB;
                                    }
                                }
#pragma clang loop unroll(full)
                                for (int kr = 0; kr < TOP_K_P1; ++kr) {
                                    const float bval = qs_simd_max_nan_f32(mv);
                                    const uint bidu = qs_simd_min_u32_fast((mv == bval) ? uint(mi) : 0xFFFFFFFFu);
                                    const uint win = qs_simd_min_u32_fast((mv == bval && uint(mi) == bidu) ? lane : 64u);
                                    if (lane == uint(kr)) {
                                        top_v = bval;
                                        top_i = qs_q2_lm_detail::Q2FiniteBits::is_finite(bval) ? int(bidu) : VOCAB;
                                    }
                                    if (lane == win) {
                                        mv = -INFINITY;
                                        mi = VOCAB;
                                    }
                                }
                            }
                        }
                    }
                    const bool tg_row_nonfinite = simd_any(row_nf != 0u);
                    if constexpr (NEED_LSE) {
                        if (lane == 0u) {
                            b.qs__op_out_max[ms_idx] = tg_row_nonfinite ? NAN : acc_max;
                            b.qs__op_out_sum[ms_idx] = tg_row_nonfinite ? NAN : acc_sum;
                        }
                    }
                    if (lane < uint(TOP_K_P1)) {
                        const size_t base_k = ms_idx * size_t(TOP_K_P1);
                        const bool poison_slot = tg_row_nonfinite && (lane == 0u);
                        b.qs__op_out_v[base_k + size_t(lane)] = poison_slot ? NAN : top_v;
                        b.qs__op_out_i[base_k + size_t(lane)] = (!poison_slot && qs_q2_lm_detail::Q2FiniteBits::is_finite(top_v)) ? top_i : VOCAB;
                    }
                }
            }
            if (m_chunk + 128 < M) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
#undef Q2_WIDE_M128_DECODE16
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // QS_Q2_WIDE_NAX_CORE_QKH_HPP
