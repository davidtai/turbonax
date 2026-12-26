// SPDX-License-Identifier: Apache-2.0 AND MIT
// Portions adapted from Apple MLX mlx/backend/metal/kernels/quantized_nax.h,
// Copyright (c) 2023-2026 Apple Inc. (MIT License, see LICENSE-MIT and NOTICE).
//
// Composable Apple Metal 4.0 Tiled-Weight BF16 NAX Prefill Core (`LaneQmmTiledPrefillCore`).
//
// Computes `Y[M, N] = X[M, K] @ dequant(W_tiled, ST, BT)^T` in `bfloat16` for prompt-width
// or unaligned-view calls over weights reordered by `tileWeightHost` (`BITS in {4, 5, 6, 8}`,
// `GS = 64`, `NT in {32, 64}`), using pure `mpp::tensor_ops::matmul2d` (zero `mlx::steel`
// dependency) with identical 16x32x16 subtile MMA order to MLX `tile_matmad_nax`.
//
// Zero-overhead KGDAG decomposition:
//   - `in` slot (`Loader`): compile-time `(kBits, kBm)` trait struct (`4,5,6,8` x `32,64`).
//   - `store` slot (`Store`): `LaneQmmStoreBf16`.
//   - Model-fixed `(n_dim, k_dim, n_tot, r0, nt_shift)` are bound via fail-closed Metal
//     `[[function_constant]]`s; runtime `Params` carries only `m_dim`.
//
// Bit-identical to TurboNAX v1 `src/qmm/lane_qmm_prefill.metal`.
// Threadgroup memory: `64 * 72 * 2 = 9,216 B`. Zero stack allocas.

#ifndef QS_LANE_QMM_TILED_PREFILL_CORE_QKH_HPP
#define QS_LANE_QMM_TILED_PREFILL_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
constant int  tnx_fc_lp_n        [[function_constant(12)]];
constant int  tnx_fc_lp_k        [[function_constant(13)]];
constant int  tnx_fc_lp_n_tot    [[function_constant(14)]];
constant int  tnx_fc_lp_r0       [[function_constant(15)]];
constant uint tnx_fc_lp_nt_shift [[function_constant(16)]];
#endif

namespace qs_hooks {

#define QS_DEFINE_LANE_PREFILL_LOADER(Name, Bits, Bm) \
    struct Name { \
        QS_STATIC_CONSTEXPR int kBits = Bits; \
        QS_STATIC_CONSTEXPR int kBm = Bm; \
        template <typename CtxT> \
        static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { \
            (void)ctx; \
            return 0.0f; \
        } \
    }

QS_DEFINE_LANE_PREFILL_LOADER(LanePrefillB4Bm32, 4, 32);
QS_DEFINE_LANE_PREFILL_LOADER(LanePrefillB4Bm64, 4, 64);
QS_DEFINE_LANE_PREFILL_LOADER(LanePrefillB5Bm32, 5, 32);
QS_DEFINE_LANE_PREFILL_LOADER(LanePrefillB5Bm64, 5, 64);
QS_DEFINE_LANE_PREFILL_LOADER(LanePrefillB6Bm32, 6, 32);
QS_DEFINE_LANE_PREFILL_LOADER(LanePrefillB6Bm64, 6, 64);
QS_DEFINE_LANE_PREFILL_LOADER(LanePrefillB8Bm32, 8, 32);
QS_DEFINE_LANE_PREFILL_LOADER(LanePrefillB8Bm64, 8, 64);

#undef QS_DEFINE_LANE_PREFILL_LOADER

} // namespace qs_hooks

namespace qs_cores {

struct LaneQmmTiledPrefillCore {
    QS_STATIC_CONSTEXPR int kBk = 64;
    QS_STATIC_CONSTEXPR int kBn = 64;
    QS_STATIC_CONSTEXPR int kBkPadded = 72;
    QS_STATIC_CONSTEXPR int kSmemBytes = kBn * kBkPadded * 2; // 9,216 B

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename CTA>
    static QS_DEVICE QS_FORCEINLINE void load_a16x16_safe(
        thread CTA& ct_a,
        const device bfloat* x_base,
        int K,
        int k_off,
        int row_off,
        int fm,
        int fn,
        int sgp_sm
    ) {
        const int r0 = row_off + fm;
        const int r1 = row_off + fm + 8;
        if (r0 < sgp_sm) {
            const device bfloat* p0 = x_base + int64_t(r0) * K + k_off + fn;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) ct_a[j] = p0[j];
        } else {
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) ct_a[j] = bfloat(0.0f);
        }
        if (r1 < sgp_sm) {
            const device bfloat* p1 = x_base + int64_t(r1) * K + k_off + fn;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) ct_a[4 + j] = p1[j];
        } else {
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) ct_a[4 + j] = bfloat(0.0f);
        }
    }

    template <typename CTC>
    static QS_DEVICE QS_FORCEINLINE void store_c16x32_safe(
        thread const CTC& ct_c,
        device bfloat* y_base,
        int N,
        int row_off,
        int fm,
        int fn,
        int sgp_sm,
        int sgp_sn
    ) {
        const int r0 = row_off + fm;
        const int r1 = row_off + fm + 8;
        const int c0 = fn;
        const int c1 = 16 + fn;
        if (r0 < sgp_sm) {
            device bfloat* d0 = y_base + int64_t(r0) * N;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                if (c0 + int(j) < sgp_sn) d0[c0 + j] = static_cast<bfloat>(ct_c[0 + j]);
                if (c1 + int(j) < sgp_sn) d0[c1 + j] = static_cast<bfloat>(ct_c[8 + j]);
            }
        }
        if (r1 < sgp_sm) {
            device bfloat* d1 = y_base + int64_t(r1) * N;
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                if (c0 + int(j) < sgp_sn) d1[c0 + j] = static_cast<bfloat>(ct_c[4 + j]);
                if (c1 + int(j) < sgp_sn) d1[c1 + j] = static_cast<bfloat>(ct_c[12 + j]);
            }
        }
    }
    template <int BITS, int TM, bool ALIGNED_M, typename OpT, typename CTCT>
    static QS_DEVICE QS_FORCEINLINE void run_k_loop(
        int KG,
        int half_kg,
        int K,
        int NTOT,
        int NT,
        bool row_ok,
        int nrow,
        int sgp_sm,
        int fm,
        int fn,
        const device uint8_t* wsrc,
        threadgroup bfloat* wdst,
        const device bfloat* ST,
        const device bfloat* BT,
        const device bfloat* x_sg,
        const threadgroup bfloat* ws_tn,
        thread OpT& op,
        thread CTCT& ct_c0,
        thread CTCT& ct_c1
    ) {
        using namespace mpp::tensor_ops;
        constexpr int BK = kBk;
        constexpr int GB = 8 * BITS;
        using a_extents = metal::extents<int, 16, 16>;
        using a_tensor = metal::tensor<device bfloat, a_extents, metal::tensor_inline>;
        using b_extents = metal::extents<int, 16, 32>;
        using b_tensor = metal::tensor<threadgroup bfloat, b_extents, metal::tensor_inline>;

        for (int g = 0; g < KG; ++g) {
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (row_ok) {
                const device bfloat* sb = (g < half_kg ? ST : BT) +
                    (size_t(g - (g < half_kg ? 0 : half_kg)) * size_t(NTOT) + size_t(nrow)) * 2u;
                const float s = float(sb[0]);
                const float bv = float(sb[1]);
                const device uint8_t* w = wsrc + int64_t(g) * int64_t(NT * GB);
                if constexpr (BITS == 4) {
                    const float s_hi = s / 16.0f;
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < 16; ++i) {
                        const uint8_t byte = w[i];
                        wdst[2 * i] = static_cast<bfloat>(s * float(byte & 0x0fu) + bv);
                        wdst[2 * i + 1] = static_cast<bfloat>(s_hi * float(byte & 0xf0u) + bv);
                    }
                } else {
                    constexpr uint32_t mask = (1u << BITS) - 1u;
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < 32; ++i) {
                        const int bit = i * BITS;
                        const int by = bit >> 3;
                        const int sh = bit & 7;
                        const uint32_t hi = (sh + BITS > 8) ? (uint32_t(w[by + 1]) << 8) : 0u;
                        const uint32_t code = ((uint32_t(w[by]) | hi) >> sh) & mask;
                        wdst[i] = static_cast<bfloat>(float(code) * s + bv);
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                for (int i = 0; i < 32; ++i) wdst[i] = bfloat(0.0f);
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            if constexpr (ALIGNED_M) {
                #pragma clang loop unroll(disable)
                for (int kk1 = 0; kk1 < BK; kk1 += 32) {
                    a_tensor tA00(const_cast<device bfloat*>(x_sg + kk1), a_extents(), metal::array<int, 2>{1, K});
                    b_tensor tB0(const_cast<threadgroup bfloat*>(ws_tn + kk1), b_extents(), metal::array<int, 2>{1, kBkPadded});
                    op.run(tA00, tB0, ct_c0);

                    a_tensor tA01(const_cast<device bfloat*>(x_sg + kk1 + 16), a_extents(), metal::array<int, 2>{1, K});
                    b_tensor tB1(const_cast<threadgroup bfloat*>(ws_tn + kk1 + 16), b_extents(), metal::array<int, 2>{1, kBkPadded});
                    op.run(tA01, tB1, ct_c0);

                    if constexpr (TM > 1) {
                        a_tensor tA10(const_cast<device bfloat*>(x_sg + 16 * K + kk1), a_extents(), metal::array<int, 2>{1, K});
                        op.run(tA10, tB0, ct_c1);

                        a_tensor tA11(const_cast<device bfloat*>(x_sg + 16 * K + kk1 + 16), a_extents(), metal::array<int, 2>{1, K});
                        op.run(tA11, tB1, ct_c1);
                    }
                }
            } else {
                auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
                #pragma clang loop unroll(disable)
                for (int kk1 = 0; kk1 < BK; kk1 += 32) {
                    b_tensor tB0(const_cast<threadgroup bfloat*>(ws_tn + kk1), b_extents(), metal::array<int, 2>{1, kBkPadded});
                    b_tensor tB1(const_cast<threadgroup bfloat*>(ws_tn + kk1 + 16), b_extents(), metal::array<int, 2>{1, kBkPadded});

                    load_a16x16_safe(ct_a, x_sg, K, kk1 + 0, 0, fm, fn, sgp_sm);
                    op.run(ct_a, tB0, ct_c0);

                    load_a16x16_safe(ct_a, x_sg, K, kk1 + 16, 0, fm, fn, sgp_sm);
                    op.run(ct_a, tB1, ct_c0);

                    if constexpr (TM > 1) {
                        load_a16x16_safe(ct_a, x_sg, K, kk1 + 0, 16, fm, fn, sgp_sm);
                        op.run(ct_a, tB0, ct_c1);

                        load_a16x16_safe(ct_a, x_sg, K, kk1 + 16, 16, fm, fn, sgp_sm);
                        op.run(ct_a, tB1, ct_c1);
                    }
                }
            }
            x_sg += BK;
        }
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) qs_smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace mpp::tensor_ops;
        using Loader = typename Binding::in_t;
        constexpr int BITS = Loader::kBits;
        constexpr int BM = Loader::kBm;
        constexpr int BN = kBn;
        constexpr int BK_padded = kBkPadded;
        constexpr int WM = 2;
        constexpr int WN = 2;
        constexpr int SM = BM / WM;  // 16 or 32
        constexpr int SN = BN / WN;  // 32
        constexpr int TM = SM / 16;  // 1 or 2
        constexpr int GB = 8 * BITS; // bytes per column per 64-group

        const uint simd_gid = QS_HW_WARP_ID();
        const uint simd_lid = QS_HW_LANE_ID();
        const int tidx = int(simd_gid * 32u + simd_lid);

        const int M = int(p.qs__op_m_dim);
        const int N = tnx_fc_lp_n;
        const int K = tnx_fc_lp_k;
        const int NTOT = tnx_fc_lp_n_tot;
        const int R0 = tnx_fc_lp_r0;
        const uint nt_shift = tnx_fc_lp_nt_shift; // 5 (NT=32) or 6 (NT=64)
        const int NT = 1 << int(nt_shift);
        const int nt_mask = NT - 1;
        const int KG = K >> 6;
        const int half_kg = KG >> 1;
        const bool aligned_n = (N & 63) == 0;

        threadgroup bfloat* Ws = reinterpret_cast<threadgroup bfloat*>(qs_smem);
        const int y_row = int(QS_BLOCK_IDX_Y()) * BM;
        const int y_col = int(QS_BLOCK_IDX_X()) * BN;

        const int bi = tidx >> 1;
        const int bj = (tidx & 1) * (GB >> 1);
        const bool row_ok = aligned_n || ((y_col + bi) < N);
        const int nrow = R0 + y_col + bi;

        const device uint8_t* W_u8 = reinterpret_cast<const device uint8_t*>(b.qs__op_w_q);
        const device bfloat* ST = reinterpret_cast<const device bfloat*>(b.qs__op_st_in);
        const device bfloat* BT = reinterpret_cast<const device bfloat*>(b.qs__op_bt_in);
        const device bfloat* X = reinterpret_cast<const device bfloat*>(b.qs__op_x_in);
        device bfloat* Y = reinterpret_cast<device bfloat*>(b.qs__op_y_out);

        const device uint8_t* wsrc = W_u8 +
            int64_t(nrow >> int(nt_shift)) * int64_t(KG) * int64_t(NT * GB) +
            int64_t(nrow & nt_mask) * int64_t(GB) + bj;
        threadgroup bfloat* wdst = Ws + bi * BK_padded + (tidx & 1) * 32;

        const int tm = SM * int(simd_gid >> 1);
        const int tn = SN * int(simd_gid & 1u);
        const int sgp_sm = metal::min(SM, M - (y_row + tm));
        const int sgp_sn = aligned_n ? SN : metal::min(SN, N - (y_col + tn));
        const bool aligned_m = (sgp_sm == SM);
        const bool aligned_mn = aligned_m && (aligned_n || (sgp_sn == SN));

        const short qid = short(simd_lid >> 2);
        const int fm = int((qid & 4) | short((simd_lid >> 1) & 3));
        const int fn = int(((qid & 2) | short(simd_lid & 1)) * 4);

        const device bfloat* x_sg = X + int64_t(y_row + tm) * K;
        const threadgroup bfloat* ws_tn = Ws + tn * BK_padded;

        constexpr auto desc = matmul2d_descriptor(
            16, 32, 16, false, true, true,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, metal::execution_simdgroup> op;
        using a_extents = metal::extents<int, 16, 16>;
        using a_tensor = metal::tensor<device bfloat, a_extents, metal::tensor_inline>;
        using b_extents = metal::extents<int, 16, 32>;
        using b_tensor = metal::tensor<threadgroup bfloat, b_extents, metal::tensor_inline>;
        auto ct_c0 = op.template get_destination_cooperative_tensor<a_tensor, b_tensor, float>();
        auto ct_c1 = op.template get_destination_cooperative_tensor<a_tensor, b_tensor, float>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < 16; ++i) {
            ct_c0[i] = 0.0f;
            if constexpr (TM > 1) ct_c1[i] = 0.0f;
        }

        if (aligned_m) {
            run_k_loop<BITS, TM, true>(KG, half_kg, K, NTOT, NT, row_ok, nrow, sgp_sm, fm, fn,
                wsrc, wdst, ST, BT, x_sg, ws_tn, op, ct_c0, ct_c1);
        } else {
            run_k_loop<BITS, TM, false>(KG, half_kg, K, NTOT, NT, row_ok, nrow, sgp_sm, fm, fn,
                wsrc, wdst, ST, BT, x_sg, ws_tn, op, ct_c0, ct_c1);
        }

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        device bfloat* y_sg = Y + int64_t(y_row + tm) * int64_t(N) + (y_col + tn);
        if (aligned_mn) {
            auto dT0 = op.template get_destination_cooperative_tensor<a_tensor, b_tensor, bfloat>();
            #pragma clang loop unroll(full)
            for (short i = 0; i < 16; ++i) dT0[i] = static_cast<bfloat>(ct_c0[i]);
            metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tC0(
                y_sg,
                metal::dextents<int32_t, 2>(SN, 16),
                metal::array<int32_t, 2>({1, N}));
            dT0.store(tC0);
            if constexpr (TM > 1) {
                auto dT1 = op.template get_destination_cooperative_tensor<a_tensor, b_tensor, bfloat>();
                #pragma clang loop unroll(full)
                for (short i = 0; i < 16; ++i) dT1[i] = static_cast<bfloat>(ct_c1[i]);
                metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tC1(
                    y_sg + int64_t(16) * int64_t(N),
                    metal::dextents<int32_t, 2>(SN, 16),
                    metal::array<int32_t, 2>({1, N}));
                dT1.store(tC1);
            }
        } else {
            store_c16x32_safe(ct_c0, y_sg, N, 0, fm, fn, sgp_sm, sgp_sn);
            if constexpr (TM > 1) {
                store_c16x32_safe(ct_c1, y_sg, N, 16, fm, fn, sgp_sm, sgp_sn);
            }
        }
#else
        (void)b;
        (void)p;
        (void)qs_smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_LANE_QMM_TILED_PREFILL_CORE_QKH_HPP
