// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 HINT8 Decode GEMV Core (`NaxInt8GemvCore`) and swappable hooks.
//
// Zero threadgroup memory (`smem_bytes() == 0`), zero barriers, zero stack allocas.
// Exact 0-ULP equivalence with verbatim `src/w8a8/hint8_gemv.metal`:
//   - `Tile::PAIR == true`  (`BM=1`): matches `tnx_hint8_gemv_blk_fast3` (`GEMV_PAIR=1`,
//     2-block lookahead `w4_c0/w4_c1` prefetching `w4_n0/w4_n1`).
//   - `Tile::PAIR == false` (`BM in {2..12}`): matches `tnx_hint8_gemv_blk_nsg4`
//     (`GEMV_NSG=4`, default `GEMV_RPT=1, GEMV_PAIR=0, GEMV_SMEM_X=0`).
//
// Swappable KGDAG slots (zero direct buffer accesses in core):
//   - `Binding::act_t`    (`Bf16DenseActLoader`): loads 16 bf16 activations -> 4x float4
//   - `Binding::weight_t` (`Int8TileWeightLoader`): loads 16 int8 weights (uint4) + per-block scale
//   - `Binding::k_fold_t` (`W8a16B256fScaleFold`): folds block dot product with block scale (`fma`)
//   - `Binding::store_t`  (`NaxStoreBf16`): stores `bfloat(acc[m])` to `y_out[m, n]`
//
// Grid: `(ceil(N / BN), 1, 1)`, Threadgroup: `(32, NSG, 1)` where `BN = NSG * (32 / (FG / 16))`
// (`NSG = 4, FG = 256 -> LPR = 16, ROWS_SG = 2, BN = 8, 128 threads/TG`).
// Requires `qs_kernel.h` to be concatenated/included before this unit.

#ifndef QS_NAX_INT8_GEMV_CORE_QKH_HPP
#define QS_NAX_INT8_GEMV_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct Bf16DenseActLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_in[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_x_block16(
        QS_CONST_REF(Bindings) b,
        int m,
        int k_offset,
        int K,
        thread float4& x0_f,
        thread float4& x1_f,
        thread float4& x2_f,
        thread float4& x3_f
    ) {
        const device bfloat* ptr =
            reinterpret_cast<const device bfloat*>(b.qs__op_x_in) + (size_t)m * (size_t)K + (size_t)k_offset;
        const device uint4* xu = reinterpret_cast<const device uint4*>(ptr);
        const uint4 u0 = xu[0];
        const uint4 u1 = xu[1];
        x0_f = float4(as_type<metal::vec<bfloat, 4>>(u0.xy));
        x1_f = float4(as_type<metal::vec<bfloat, 4>>(u0.zw));
        x2_f = float4(as_type<metal::vec<bfloat, 4>>(u1.xy));
        x3_f = float4(as_type<metal::vec<bfloat, 4>>(u1.zw));
    }
#endif
};

struct Int8TileWeightLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR qs_u32 k_quantum = 256u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_w_q[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_gemv_16(
        QS_CONST_REF(Bindings) b,
        int n_safe,
        int k_offset,
        int K
    ) {
        const device int8_t* w_row =
            reinterpret_cast<const device int8_t*>(b.qs__op_w_q) + (size_t)n_safe * (size_t)K;
        return *reinterpret_cast<const device uint4*>(w_row + (size_t)k_offset);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_gemv_scale(
        QS_CONST_REF(Bindings) b,
        int n_safe,
        int blk_idx,
        int N
    ) {
        return float(b.qs__op_w_s[(size_t)blk_idx * (size_t)N + (size_t)n_safe]);
    }
#endif
};

struct W8a16B256fScaleFold {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        return v * ctx.qs__op_w_s[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE float fold_gemv(float acc, float d, float ws) {
        return metal::fma(d, ws, acc);
    }
#endif
};

struct NaxStoreBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_gemv_elem(
        QS_CONST_REF(Bindings) b,
        int m,
        int n_row,
        int N,
        float val
    ) {
        reinterpret_cast<device bfloat*>(b.qs__op_y_out)[(size_t)m * (size_t)N + (size_t)n_row] =
            bfloat(val);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename StoreT>
struct qs_i8_gemv_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_i8_gemv_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

struct NaxInt8GemvCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 0u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::Tile T;
        typedef typename Binding::act_t ActLoader;
        typedef typename Binding::weight_t WeightLoader;
        typedef typename Binding::k_fold_t KFold;
        typedef typename qs_i8_gemv_unwrap_store<typename Binding::store_t>::type Store;

        constexpr qs_u32 BM = T::BM;
        constexpr qs_u32 FG = T::FG;
        constexpr qs_u32 NSG = T::NSG;
        constexpr bool PAIR = T::PAIR;
        constexpr qs_u32 LPR = FG / 16u;
        constexpr qs_u32 ROWS_SG = 32u / LPR;
        constexpr qs_u32 BN = NSG * ROWS_SG;

        QS_STATIC_ASSERT(NSG == 4u, "NaxInt8GemvCore requires NSG == 4");
        QS_STATIC_ASSERT(BM >= 1u && BM <= 12u, "NaxInt8GemvCore requires BM in 1..12");
        QS_STATIC_ASSERT(!PAIR || BM == 1u, "NaxInt8GemvCore PAIR path requires BM == 1");
        QS_STATIC_ASSERT(FG == 256u, "NaxInt8GemvCore requires FG == 256");
        QS_STATIC_ASSERT(WeightLoader::k_quantum == FG,
                         "NaxInt8GemvCore requires WeightLoader::k_quantum == FG");
        QS_STATIC_ASSERT(T::BN == BN,
                         "NaxInt8GemvCore requires Tile::BN == NSG * (32 / (FG / 16))");

        const int N = (int)p.qs__op_n_dim;
        const int K = (int)p.qs__op_k_dim;
        const qs_u32 sgi = QS_HW_WARP_ID();
        const qs_u32 lane = QS_HW_LANE_ID();
        const int row_in_sg = (int)(lane / LPR);
        const int lk = (int)(lane & (LPR - 1u));
        const int n_tg = (int)QS_BLOCK_IDX_X() * (int)BN;
        const int n_row = n_tg + (int)sgi * (int)ROWS_SG + row_in_sg;
        const bool live_n = (n_row < N);
        const int n_safe = metal::min(n_row, N - 1);
        const int nb = K / (int)FG;

        // Scalar SSA accumulators (strictly zero private stack allocas in Metal 4.0 AIR).
        float a0 = 0.0f;
        float a1 = 0.0f;
        float a2 = 0.0f;
        float a3 = 0.0f;
        float a4 = 0.0f;
        float a5 = 0.0f;
        float a6 = 0.0f;
        float a7 = 0.0f;
        float a8 = 0.0f;
        float a9 = 0.0f;
        float a10 = 0.0f;
        float a11 = 0.0f;

        auto accum_one = [&](int m_idx, int k_off, float4 w0, float4 w1, float4 w2, float4 w3, float ws, thread float& acc_m) __attribute__((always_inline)) {
            float4 x0_f, x1_f, x2_f, x3_f;
            ActLoader::load_x_block16(b, m_idx, k_off, K, x0_f, x1_f, x2_f, x3_f);
            const float d = metal::dot(x0_f, w0) + metal::dot(x1_f, w1) +
                            metal::dot(x2_f, w2) + metal::dot(x3_f, w3);
            acc_m = KFold::fold_gemv(acc_m, d, ws);
        };

        auto accum_all = [&](int k_off, float4 w0, float4 w1, float4 w2, float4 w3, float ws) __attribute__((always_inline)) {
            accum_one(0, k_off, w0, w1, w2, w3, ws, a0);
            if constexpr (BM >= 2u) accum_one(1, k_off, w0, w1, w2, w3, ws, a1);
            if constexpr (BM >= 3u) accum_one(2, k_off, w0, w1, w2, w3, ws, a2);
            if constexpr (BM >= 4u) accum_one(3, k_off, w0, w1, w2, w3, ws, a3);
            if constexpr (BM >= 5u) accum_one(4, k_off, w0, w1, w2, w3, ws, a4);
            if constexpr (BM >= 6u) accum_one(5, k_off, w0, w1, w2, w3, ws, a5);
            if constexpr (BM >= 7u) accum_one(6, k_off, w0, w1, w2, w3, ws, a6);
            if constexpr (BM >= 8u) accum_one(7, k_off, w0, w1, w2, w3, ws, a7);
            if constexpr (BM >= 9u) accum_one(8, k_off, w0, w1, w2, w3, ws, a8);
            if constexpr (BM >= 10u) accum_one(9, k_off, w0, w1, w2, w3, ws, a9);
            if constexpr (BM >= 11u) accum_one(10, k_off, w0, w1, w2, w3, ws, a10);
            if constexpr (BM >= 12u) accum_one(11, k_off, w0, w1, w2, w3, ws, a11);
        };

        if constexpr (PAIR) {
            // Exact `tnx_hint8_gemv_blk_fast3` (`GEMV_PAIR=1`, `GEMV_SMEM_X=0`, `GEMV_RPT=1`).
            if (nb > 0) {
                uint4 w4_c0 = WeightLoader::load_gemv_16(b, n_safe, lk * 16, K);
                float ws_c0 = WeightLoader::load_gemv_scale(b, n_safe, 0, N);
                uint4 w4_c1 = uint4(0u);
                float ws_c1 = 0.0f;
                if (1 < nb) {
                    w4_c1 = WeightLoader::load_gemv_16(b, n_safe, (int)FG + lk * 16, K);
                    ws_c1 = WeightLoader::load_gemv_scale(b, n_safe, 1, N);
                }
                for (int blk = 0; blk < nb; blk += 2) {
                    uint4 w4_n0 = uint4(0u);
                    uint4 w4_n1 = uint4(0u);
                    float ws_n0 = 0.0f;
                    float ws_n1 = 0.0f;
                    if (blk + 2 < nb) {
                        const int k_n0 = (blk + 2) * (int)FG + lk * 16;
                        w4_n0 = WeightLoader::load_gemv_16(b, n_safe, k_n0, K);
                        ws_n0 = WeightLoader::load_gemv_scale(b, n_safe, blk + 2, N);
                    }
                    if (blk + 3 < nb) {
                        const int k_n1 = (blk + 3) * (int)FG + lk * 16;
                        w4_n1 = WeightLoader::load_gemv_16(b, n_safe, k_n1, K);
                        ws_n1 = WeightLoader::load_gemv_scale(b, n_safe, blk + 3, N);
                    }
                    {
                        const int k = blk * (int)FG + lk * 16;
                        const float4 w0 = float4(as_type<char4>(w4_c0.x));
                        const float4 w1 = float4(as_type<char4>(w4_c0.y));
                        const float4 w2 = float4(as_type<char4>(w4_c0.z));
                        const float4 w3 = float4(as_type<char4>(w4_c0.w));
                        accum_all(k, w0, w1, w2, w3, ws_c0);
                    }
                    if (blk + 1 < nb) {
                        const int k1 = (blk + 1) * (int)FG + lk * 16;
                        const float4 w0 = float4(as_type<char4>(w4_c1.x));
                        const float4 w1 = float4(as_type<char4>(w4_c1.y));
                        const float4 w2 = float4(as_type<char4>(w4_c1.z));
                        const float4 w3 = float4(as_type<char4>(w4_c1.w));
                        accum_all(k1, w0, w1, w2, w3, ws_c1);
                    }
                    w4_c0 = w4_n0;
                    w4_c1 = w4_n1;
                    ws_c0 = ws_n0;
                    ws_c1 = ws_n1;
                }
            }
        } else if constexpr (BM <= 4u) {
            // Exact `tnx_hint8_gemv_blk_nsg4` for BM in 2..4 (fits in highest-occupancy register tier).
            for (int blk = 0; blk < nb; ++blk) {
                const int k = blk * (int)FG + lk * 16;
                const uint4 w4 = WeightLoader::load_gemv_16(b, n_safe, k, K);
                const float4 w0 = float4(as_type<char4>(w4.x));
                const float4 w1 = float4(as_type<char4>(w4.y));
                const float4 w2 = float4(as_type<char4>(w4.z));
                const float4 w3 = float4(as_type<char4>(w4.w));
                const float w_scale = WeightLoader::load_gemv_scale(b, n_safe, blk, N);
                accum_all(k, w0, w1, w2, w3, w_scale);
            }
        } else {
            // Exact `tnx_hint8_gemv_blk_nsg4` for BM in 5..12: roll M in 4-row groups so LLVM
            // does NOT hoist (BM - 1) 64-bit row pointers across the K loop or overlap 2*BM
            // uint4 loads in one basic block (preserving 0-alloca AIR and full M5 occupancy).
            constexpr qs_u32 N_GROUPS = (BM + 3u) / 4u; // 2 for 5..8, 3 for 9..12
            float4 va0 = float4(0.0f);
            float4 va1 = float4(0.0f);
            float4 va2 = float4(0.0f);
            for (int blk = 0; blk < nb; ++blk) {
                const int k = blk * (int)FG + lk * 16;
                const uint4 w4 = WeightLoader::load_gemv_16(b, n_safe, k, K);
                const float4 w0 = float4(as_type<char4>(w4.x));
                const float4 w1 = float4(as_type<char4>(w4.y));
                const float4 w2 = float4(as_type<char4>(w4.z));
                const float4 w3 = float4(as_type<char4>(w4.w));
                const float w_scale = WeightLoader::load_gemv_scale(b, n_safe, blk, N);
#pragma clang loop unroll(disable)
                for (int g = 0; g < (int)N_GROUPS; ++g) {
                    const int mb = g * 4;
                    float4 acc_g = (g == 0) ? va0 : ((N_GROUPS > 2u && g == 1) ? va1 : ((N_GROUPS > 2u) ? va2 : va1));
                    {
                        float4 x0_f, x1_f, x2_f, x3_f;
                        ActLoader::load_x_block16(b, mb + 0, k, K, x0_f, x1_f, x2_f, x3_f);
                        const float d0 = metal::dot(x0_f, w0) + metal::dot(x1_f, w1) +
                                         metal::dot(x2_f, w2) + metal::dot(x3_f, w3);
                        acc_g.x = KFold::fold_gemv(acc_g.x, d0, w_scale);
                    }
                    if ((BM % 4u == 0u) || (mb + 1 < (int)BM)) {
                        float4 x0_f, x1_f, x2_f, x3_f;
                        ActLoader::load_x_block16(b, mb + 1, k, K, x0_f, x1_f, x2_f, x3_f);
                        const float d1 = metal::dot(x0_f, w0) + metal::dot(x1_f, w1) +
                                         metal::dot(x2_f, w2) + metal::dot(x3_f, w3);
                        acc_g.y = KFold::fold_gemv(acc_g.y, d1, w_scale);
                    }
                    if ((BM % 4u == 0u) || (mb + 2 < (int)BM)) {
                        float4 x0_f, x1_f, x2_f, x3_f;
                        ActLoader::load_x_block16(b, mb + 2, k, K, x0_f, x1_f, x2_f, x3_f);
                        const float d2 = metal::dot(x0_f, w0) + metal::dot(x1_f, w1) +
                                         metal::dot(x2_f, w2) + metal::dot(x3_f, w3);
                        acc_g.z = KFold::fold_gemv(acc_g.z, d2, w_scale);
                    }
                    if ((BM % 4u == 0u) || (mb + 3 < (int)BM)) {
                        float4 x0_f, x1_f, x2_f, x3_f;
                        ActLoader::load_x_block16(b, mb + 3, k, K, x0_f, x1_f, x2_f, x3_f);
                        const float d3 = metal::dot(x0_f, w0) + metal::dot(x1_f, w1) +
                                         metal::dot(x2_f, w2) + metal::dot(x3_f, w3);
                        acc_g.w = KFold::fold_gemv(acc_g.w, d3, w_scale);
                    }
                    if (g == 0) va0 = acc_g;
                    else if (N_GROUPS > 2u && g == 1) va1 = acc_g;
                    else if (N_GROUPS > 2u) va2 = acc_g;
                    else va1 = acc_g;
                }
            }
            a0 = va0.x; a1 = va0.y; a2 = va0.z; a3 = va0.w;
            a4 = va1.x;
            if constexpr (BM >= 6u) a5 = va1.y;
            if constexpr (BM >= 7u) a6 = va1.z;
            if constexpr (BM >= 8u) a7 = va1.w;
            if constexpr (BM >= 9u) a8 = va2.x;
            if constexpr (BM >= 10u) a9 = va2.y;
            if constexpr (BM >= 11u) a10 = va2.z;
            if constexpr (BM >= 12u) a11 = va2.w;
        }

#pragma clang loop unroll(full)
        for (ushort off = 1u; off < (ushort)LPR; off <<= 1u) {
            a0 += metal::simd_shuffle_xor(a0, off);
            if constexpr (BM >= 2u) a1 += metal::simd_shuffle_xor(a1, off);
            if constexpr (BM >= 3u) a2 += metal::simd_shuffle_xor(a2, off);
            if constexpr (BM >= 4u) a3 += metal::simd_shuffle_xor(a3, off);
            if constexpr (BM >= 5u) a4 += metal::simd_shuffle_xor(a4, off);
            if constexpr (BM >= 6u) a5 += metal::simd_shuffle_xor(a5, off);
            if constexpr (BM >= 7u) a6 += metal::simd_shuffle_xor(a6, off);
            if constexpr (BM >= 8u) a7 += metal::simd_shuffle_xor(a7, off);
            if constexpr (BM >= 9u) a8 += metal::simd_shuffle_xor(a8, off);
            if constexpr (BM >= 10u) a9 += metal::simd_shuffle_xor(a9, off);
            if constexpr (BM >= 11u) a10 += metal::simd_shuffle_xor(a10, off);
            if constexpr (BM >= 12u) a11 += metal::simd_shuffle_xor(a11, off);
        }

        if (lk == 0 && live_n) {
            Store::store_gemv_elem(b, 0, n_row, N, a0);
            if constexpr (BM >= 2u) Store::store_gemv_elem(b, 1, n_row, N, a1);
            if constexpr (BM >= 3u) Store::store_gemv_elem(b, 2, n_row, N, a2);
            if constexpr (BM >= 4u) Store::store_gemv_elem(b, 3, n_row, N, a3);
            if constexpr (BM >= 5u) Store::store_gemv_elem(b, 4, n_row, N, a4);
            if constexpr (BM >= 6u) Store::store_gemv_elem(b, 5, n_row, N, a5);
            if constexpr (BM >= 7u) Store::store_gemv_elem(b, 6, n_row, N, a6);
            if constexpr (BM >= 8u) Store::store_gemv_elem(b, 7, n_row, N, a7);
            if constexpr (BM >= 9u) Store::store_gemv_elem(b, 8, n_row, N, a8);
            if constexpr (BM >= 10u) Store::store_gemv_elem(b, 9, n_row, N, a9);
            if constexpr (BM >= 11u) Store::store_gemv_elem(b, 10, n_row, N, a10);
            if constexpr (BM >= 12u) Store::store_gemv_elem(b, 11, n_row, N, a11);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_NAX_INT8_GEMV_CORE_QKH_HPP
