// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Wave-31B 0-ULP ping-pong x_smem Decode GEMV Core (`NaxInt8GenericGemvCore`).
//
// Single-body ping-pong x_smem core shared by:
//   1. Served generic decode GEMV (`BM in 1..8`, `FG in {32,64,128,256}`, `Int8B256`/`Hint4l`/`Hint4m`/`Hint8Packed`/`Mxfp4`, 0 FC references),
//   2. F5a `GEMV_SMEM_X` (`B_BLK in {64,128,256}`, `IS_ROW_MODE 0/1`, `x=bf16`, `y=f32`, `BM=1` and `BM<=8`).

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#include "nax_int8/nax_int8_f5a_common.qkh.hpp"

namespace qs_hooks {

template <int kMaxMVal>
struct H8GemvSmemXBf16LoaderImpl {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kIsSmemExt = true;
    QS_STATIC_CONSTEXPR int kMaxM = kMaxMVal;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_x_rot[ctx.col_idx]);
    }
};

struct H8GemvSmemXBf16Bm1Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kIsSmemExt = true;
    QS_STATIC_CONSTEXPR int kMaxM = 1;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return H8GemvSmemXBf16LoaderImpl<1>::apply(ctx);
    }
};

struct H8GemvSmemXBf16Bm8Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kIsSmemExt = true;
    QS_STATIC_CONSTEXPR int kMaxM = 8;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return H8GemvSmemXBf16LoaderImpl<8>::apply(ctx);
    }
};

} // namespace qs_hooks

namespace qs_cores {

template <typename T>
struct qs_i8_ggemv_void_t {
    typedef void type;
};

template <typename B, typename = void>
struct qs_i8_ggemv_is_ext {
    QS_STATIC_CONSTEXPR bool value = false;
};

template <typename B>
struct qs_i8_ggemv_is_ext<B, typename qs_i8_ggemv_void_t<typename B::in_t>::type> {
    QS_STATIC_CONSTEXPR bool value = B::in_t::kIsSmemExt;
};

template <typename StoreT>
struct qs_i8_generic_gemv_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_i8_generic_gemv_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
template <int B_BLK>
struct qs_ggemv_ext_weight {
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_gemv_16(
        QS_CONST_REF(Bindings) b, int n_safe, int blk_idx, int lk, int, int K
    ) {
        const device int8_t* w_row = b.qs__op_wq + size_t(n_safe) * size_t(K);
        return *reinterpret_cast<const device uint4*>(w_row + size_t(blk_idx) * size_t(B_BLK) + size_t(lk) * 16u);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_gemv_scale(
        QS_CONST_REF(Bindings) b, int n_safe, int blk_idx, int N, int
    ) {
        if (tnx_fc_n8g_row != 0u) return 1.0f;
        return float(b.qs__op_ws[size_t(blk_idx) * size_t(N) + size_t(n_safe)]);
    }
};

struct qs_ggemv_ext_fold {
    static QS_DEVICE QS_FORCEINLINE float fold_gemv(float acc, float d, float ws) {
        return (tnx_fc_n8g_row != 0u) ? (acc + d) : metal::fma(d, ws, acc);
    }
};

template <typename OutT>
struct qs_ggemv_ext_store {
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_gemv_elem(
        QS_CONST_REF(Bindings) b, int m, int n_row, int N, float acc_val
    ) {
        const bool is_row = (tnx_fc_n8g_row != 0u);
        const float v = is_row ? (acc_val * float(b.qs__op_ws[n_row])) : acc_val;
        reinterpret_cast<device OutT*>(b.qs__op_y)[size_t(m) * size_t(N) + size_t(n_row)] = OutT(v);
    }
};
#endif

struct NaxInt8GenericGemvCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        if constexpr (qs_i8_ggemv_is_ext<Binding>::value) {
            return ((2u * (qs_u32)Binding::in_t::kMaxM * 256u * 2u + 15u) & ~15u);
        } else {
            return ((2u * Binding::Tile::BM * Binding::Tile::FG * 2u + 15u) & ~15u);
        }
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    /// Single-owner ping-pong x_smem loader (`bfloat`, `FG in {32,64,128,256}`).
    template <bool kIsExt, qs_u32 BM, qs_u32 FG, qs_u32 NSG>
    static QS_DEVICE QS_FORCEINLINE void load_x_smem(
        const device bfloat* x_rot,
        threadgroup bfloat* x_smem,
        int slot,
        int blk_idx,
        int M,
        int K,
        qs_u32 sgi,
        qs_u32 lane
    ) {
        const size_t blk_off = (size_t)blk_idx * (size_t)FG;
        const int slot_rows = kIsExt ? M : (int)BM;
        threadgroup bfloat* dst_base = x_smem + (size_t)slot * (size_t)(slot_rows * (int)FG);
        const int m_lim = kIsExt ? M : (int)BM;
        for (int m_l = (int)sgi; m_l < m_lim; m_l += (int)NSG) {
            const int m_safe = kIsExt ? m_l : ((m_l < M) ? m_l : (M - 1));
            const device bfloat* src = x_rot + (size_t)m_safe * (size_t)K + blk_off;
            threadgroup bfloat* dst = dst_base + (size_t)m_l * (size_t)FG;
            if constexpr (FG == 256u) {
                *reinterpret_cast<threadgroup uint4*>(dst + (int)lane * 8) =
                    *reinterpret_cast<const device uint4*>(src + (int)lane * 8);
            } else if constexpr (FG == 128u) {
                *reinterpret_cast<threadgroup uint2*>(dst + (int)lane * 4) =
                    *reinterpret_cast<const device uint2*>(src + (int)lane * 4);
            } else if constexpr (FG == 64u) {
                *reinterpret_cast<threadgroup uint*>(dst + (int)lane * 2) =
                    *reinterpret_cast<const device uint*>(src + (int)lane * 2);
            } else {
                dst[lane] = src[lane];
            }
        }
    }

    /// Single-owner x_smem block accumulator using AccBank (zero served vs ext loop copy).
    template <qs_u32 FG, typename AccBank, typename KFold>
    static QS_DEVICE QS_FORCEINLINE void accum_block(
        thread AccBank& acc,
        const threadgroup bfloat* x_slot,
        uint4 w4,
        float ws,
        int lk,
        int M
    ) {
        const float4 w0 = float4(as_type<char4>(w4.x));
        const float4 w1 = float4(as_type<char4>(w4.y));
        const float4 w2 = float4(as_type<char4>(w4.z));
        const float4 w3 = float4(as_type<char4>(w4.w));
        acc.for_each(M, [&](int m, thread float& a) __attribute__((always_inline)) {
            const threadgroup uint4* xu = reinterpret_cast<const threadgroup uint4*>(
                x_slot + (size_t)m * (size_t)FG + (size_t)lk * 16u
            );
            const uint4 u0 = xu[0];
            const uint4 u1 = xu[1];
            const float4 x0_f = float4(as_type<metal::vec<bfloat, 4>>(u0.xy));
            const float4 x1_f = float4(as_type<metal::vec<bfloat, 4>>(u0.zw));
            const float4 x2_f = float4(as_type<metal::vec<bfloat, 4>>(u1.xy));
            const float4 x3_f = float4(as_type<metal::vec<bfloat, 4>>(u1.zw));
            const float d = metal::dot(x0_f, w0) + metal::dot(x1_f, w1) +
                            metal::dot(x2_f, w2) + metal::dot(x3_f, w3);
            a = KFold::fold_gemv(a, d, ws);
        });
    }

    /// Single unified ping-pong x_smem GEMV body shared by served AND F5a SMEM_X graphs.
    template <
        bool kIsExt, qs_u32 BM, qs_u32 FG, qs_u32 NSG,
        typename WeightLoader, typename KFold, typename Store, typename AccBank, typename Bindings
    >
    static QS_DEVICE QS_FORCEINLINE void run_pingpong(
        QS_CONST_REF(Bindings) b,
        QS_SHARED_PTR(qs_u8) smem,
        const device bfloat* x_rot,
        thread AccBank& acc,
        int M,
        int N,
        int K,
        qs_u32 tgid_x,
        qs_u32 sgi,
        qs_u32 lane
    ) {
        constexpr qs_u32 LPR = FG / 16u;
        constexpr qs_u32 ROWS_SG = 32u / LPR;
        constexpr qs_u32 BN = NSG * ROWS_SG;

        const int row_in_sg = (int)(lane / LPR);
        const int lk = (int)(lane & (LPR - 1u));
        const int n_tg = (int)tgid_x * (int)BN;
        const int n_row = n_tg + (int)sgi * (int)ROWS_SG + row_in_sg;
        const bool live_n = (n_row < N);
        const int n_safe = live_n ? n_row : (N - 1);
        const int nb = (int)((qs_u32)K / FG);
        const int slot_elems = (kIsExt ? M : (int)BM) * (int)FG;
        threadgroup bfloat* x_smem = reinterpret_cast<threadgroup bfloat*>(smem);

        acc.zero(M);

        if (nb > 0) {
            uint4 w4_c0 = WeightLoader::load_gemv_16(b, n_safe, 0, lk, N, K);
            float ws_c0 = WeightLoader::load_gemv_scale(b, n_safe, 0, N, nb);
            uint4 w4_c1 = uint4(0u);
            float ws_c1 = 0.0f;
            if (1 < nb) {
                w4_c1 = WeightLoader::load_gemv_16(b, n_safe, 1, lk, N, K);
                ws_c1 = WeightLoader::load_gemv_scale(b, n_safe, 1, N, nb);
            }

            load_x_smem<kIsExt, BM, FG, NSG>(x_rot, x_smem, 0, 0, M, K, sgi, lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int blk = 0; blk < nb; blk += 2) {
                uint4 w4_n0 = uint4(0u);
                uint4 w4_n1 = uint4(0u);
                float ws_n0 = 0.0f;
                float ws_n1 = 0.0f;
                if (blk + 2 < nb) {
                    w4_n0 = WeightLoader::load_gemv_16(b, n_safe, blk + 2, lk, N, K);
                    ws_n0 = WeightLoader::load_gemv_scale(b, n_safe, blk + 2, N, nb);
                }
                if (blk + 3 < nb) {
                    w4_n1 = WeightLoader::load_gemv_16(b, n_safe, blk + 3, lk, N, K);
                    ws_n1 = WeightLoader::load_gemv_scale(b, n_safe, blk + 3, N, nb);
                }
                if (blk + 1 < nb) {
                    load_x_smem<kIsExt, BM, FG, NSG>(x_rot, x_smem, 1, blk + 1, M, K, sgi, lane);
                }

                accum_block<FG, AccBank, KFold>(acc, x_smem, w4_c0, ws_c0, lk, M);

                if (blk + 1 < nb) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (blk + 2 < nb) {
                        load_x_smem<kIsExt, BM, FG, NSG>(x_rot, x_smem, 0, blk + 2, M, K, sgi, lane);
                    }
                    accum_block<FG, AccBank, KFold>(acc, x_smem + (size_t)slot_elems, w4_c1, ws_c1, lk, M);
                    if (blk + 2 < nb) {
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                w4_c0 = w4_n0;
                w4_c1 = w4_n1;
                ws_c0 = ws_n0;
                ws_c1 = ws_n1;
            }
        }

        acc.for_each(M, [&](int, thread float& a) __attribute__((always_inline)) {
#pragma clang loop unroll(full)
            for (ushort off = 1u; off < (ushort)LPR; off <<= 1u) {
                a += metal::simd_shuffle_xor(a, off);
            }
        });

        if (lk == 0 && live_n) {
            acc.for_each(M, [&](int m, thread float& a) __attribute__((always_inline)) {
                if constexpr (!kIsExt) {
                    if (m < M) Store::store_gemv_elem(b, m, n_row, N, a);
                } else {
                    Store::store_gemv_elem(b, m, n_row, N, a);
                }
            });
        }
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        const qs_u32 tgid_x = QS_BLOCK_IDX_X();
        const qs_u32 sgi = QS_HW_WARP_ID();
        const qs_u32 lane = QS_HW_LANE_ID();

        if constexpr (qs_i8_ggemv_is_ext<Binding>::value) {
            typedef typename Binding::store_t::OutT OutT;
            constexpr qs_u32 kMaxM = (qs_u32)Binding::in_t::kMaxM;
            const int N = int(tnx_fc_n8g_n);
            const int K = int(tnx_fc_n8g_k);
            const int m_fc = (kMaxM == 1u) ? 1 : int(tnx_fc_n8g_m);
            const int M = (m_fc < int(kMaxM)) ? m_fc : int(kMaxM);
            const device bfloat* x_rot = reinterpret_cast<const device bfloat*>(b.qs__op_x_rot);
            auto go_smemx = [&](thread auto& acc) __attribute__((always_inline)) {
                if (tnx_fc_n8g_bblk == 64u) {
                    run_pingpong<true, kMaxM, 64u, 4u, qs_ggemv_ext_weight<64>, qs_ggemv_ext_fold, qs_ggemv_ext_store<OutT>>(
                        b, smem, x_rot, acc, M, N, K, tgid_x, sgi, lane);
                } else if (tnx_fc_n8g_bblk == 128u) {
                    run_pingpong<true, kMaxM, 128u, 4u, qs_ggemv_ext_weight<128>, qs_ggemv_ext_fold, qs_ggemv_ext_store<OutT>>(
                        b, smem, x_rot, acc, M, N, K, tgid_x, sgi, lane);
                } else {
                    run_pingpong<true, kMaxM, 256u, 4u, qs_ggemv_ext_weight<256>, qs_ggemv_ext_fold, qs_ggemv_ext_store<OutT>>(
                        b, smem, x_rot, acc, M, N, K, tgid_x, sgi, lane);
                }
            };
            if constexpr (kMaxM == 1u) {
                qs_gemv_ssa_bank<1> acc;
                go_smemx(acc);
            } else {
                float buf[kMaxM];
                qs_gemv_arr_view<(int)kMaxM> acc{ buf };
                go_smemx(acc);
            }
            (void)p;
        } else {
            typedef typename Binding::Tile T;
            typedef typename Binding::weight_t WeightLoader;
            typedef typename Binding::k_fold_t KFold;
            typedef typename qs_i8_generic_gemv_unwrap_store<typename Binding::store_t>::type Store;

            constexpr qs_u32 BM = T::BM;
            constexpr qs_u32 FG = T::FG;
            constexpr qs_u32 NSG = T::NSG;
            constexpr qs_u32 LPR = FG / 16u;
            constexpr qs_u32 ROWS_SG = 32u / LPR;
            constexpr qs_u32 BN = NSG * ROWS_SG;
            constexpr qs_u32 CN = T::COMPTIME_N;
            constexpr qs_u32 CK = T::COMPTIME_K;

            QS_STATIC_ASSERT(NSG == 4u, "NaxInt8GenericGemvCore requires NSG == 4");
            QS_STATIC_ASSERT(BM >= 1u && BM <= 8u, "NaxInt8GenericGemvCore requires BM in 1..8");
            QS_STATIC_ASSERT(FG == 32u || FG == 64u || FG == 128u || FG == 256u,
                             "NaxInt8GenericGemvCore requires FG in {32, 64, 128, 256}");
            QS_STATIC_ASSERT(WeightLoader::k_quantum == FG,
                             "NaxInt8GenericGemvCore requires WeightLoader::k_quantum == FG");
            QS_STATIC_ASSERT(T::BN == BN,
                             "NaxInt8GenericGemvCore requires Tile::BN == NSG * (32 / (FG / 16))");
            QS_STATIC_ASSERT(smem_bytes<Binding>() <= 16384u,
                             "NaxInt8GenericGemvCore static threadgroup memory must not exceed 16384 bytes");

            const int M = (int)p.qs__op_m_dim;
            const int N = (CN > 0u) ? (int)CN : (int)p.qs__op_n_dim;
            const int K = (CK > 0u) ? (int)CK : (int)p.qs__op_k_dim;
            if (M <= 0 || N <= 0 || K <= 0) return;
            if ((K % (int)FG) != 0) return;

            const device bfloat* x_rot = reinterpret_cast<const device bfloat*>(b.qs__op_x_in);
            qs_gemv_static_arr_bank<(int)BM> acc;
            run_pingpong<false, BM, FG, NSG, WeightLoader, KFold, Store>(
                b, smem, x_rot, acc, M, N, K, tgid_x, sgi, lane);
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores
