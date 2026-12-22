// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 HINT8 Decode GEMV Core (`NaxInt8GemvCore`) and swappable hooks.
//
// Zero threadgroup memory (`smem_bytes() == 0`), zero barriers, zero stack allocas.
// Exact 0-ULP equivalence with verbatim `src/w8a8/hint8_gemv.metal`:
//   - `Tile::PAIR == true`  (`BM=1`): matches `tnx_hint8_gemv_blk_fast3` (`GEMV_PAIR=1`,
//     2-block lookahead `w4_c0/w4_c1` prefetching `w4_n0/w4_n1`).
//   - `Tile::PAIR == false` (`BM in {2,3,4}`): matches `tnx_hint8_gemv_blk_nsg4`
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
        QS_STATIC_ASSERT(BM >= 1u && BM <= 4u, "NaxInt8GemvCore PR1 requires BM in 1..4");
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

        auto accum_one = [&](int m_idx, int k_off, float4 w0, float4 w1, float4 w2, float4 w3, float ws, thread float& acc_m) __attribute__((always_inline)) {
            float4 x0_f, x1_f, x2_f, x3_f;
            ActLoader::load_x_block16(b, m_idx, k_off, K, x0_f, x1_f, x2_f, x3_f);
            const float d = metal::dot(x0_f, w0) + metal::dot(x1_f, w1) +
                            metal::dot(x2_f, w2) + metal::dot(x3_f, w3);
            acc_m = KFold::fold_gemv(acc_m, d, ws);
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
                        accum_one(0, k, w0, w1, w2, w3, ws_c0, a0);
                        if constexpr (BM >= 2u) accum_one(1, k, w0, w1, w2, w3, ws_c0, a1);
                        if constexpr (BM >= 3u) accum_one(2, k, w0, w1, w2, w3, ws_c0, a2);
                        if constexpr (BM >= 4u) accum_one(3, k, w0, w1, w2, w3, ws_c0, a3);
                    }
                    if (blk + 1 < nb) {
                        const int k1 = (blk + 1) * (int)FG + lk * 16;
                        const float4 w0 = float4(as_type<char4>(w4_c1.x));
                        const float4 w1 = float4(as_type<char4>(w4_c1.y));
                        const float4 w2 = float4(as_type<char4>(w4_c1.z));
                        const float4 w3 = float4(as_type<char4>(w4_c1.w));
                        accum_one(0, k1, w0, w1, w2, w3, ws_c1, a0);
                        if constexpr (BM >= 2u) accum_one(1, k1, w0, w1, w2, w3, ws_c1, a1);
                        if constexpr (BM >= 3u) accum_one(2, k1, w0, w1, w2, w3, ws_c1, a2);
                        if constexpr (BM >= 4u) accum_one(3, k1, w0, w1, w2, w3, ws_c1, a3);
                    }
                    w4_c0 = w4_n0;
                    w4_c1 = w4_n1;
                    ws_c0 = ws_n0;
                    ws_c1 = ws_n1;
                }
            }
        } else {
            // Exact `tnx_hint8_gemv_blk_nsg4` (`GEMV_NSG=4`, default `RPT=1, PAIR=0, SMEM_X=0`).
            for (int blk = 0; blk < nb; ++blk) {
                const int k = blk * (int)FG + lk * 16;
                const uint4 w4 = WeightLoader::load_gemv_16(b, n_safe, k, K);
                const float4 w0 = float4(as_type<char4>(w4.x));
                const float4 w1 = float4(as_type<char4>(w4.y));
                const float4 w2 = float4(as_type<char4>(w4.z));
                const float4 w3 = float4(as_type<char4>(w4.w));
                const float w_scale = WeightLoader::load_gemv_scale(b, n_safe, blk, N);
                accum_one(0, k, w0, w1, w2, w3, w_scale, a0);
                if constexpr (BM >= 2u) accum_one(1, k, w0, w1, w2, w3, w_scale, a1);
                if constexpr (BM >= 3u) accum_one(2, k, w0, w1, w2, w3, w_scale, a2);
                if constexpr (BM >= 4u) accum_one(3, k, w0, w1, w2, w3, w_scale, a3);
            }
        }

#pragma clang loop unroll(full)
        for (ushort off = 1u; off < (ushort)LPR; off <<= 1u) {
            a0 += metal::simd_shuffle_xor(a0, off);
            if constexpr (BM >= 2u) a1 += metal::simd_shuffle_xor(a1, off);
            if constexpr (BM >= 3u) a2 += metal::simd_shuffle_xor(a2, off);
            if constexpr (BM >= 4u) a3 += metal::simd_shuffle_xor(a3, off);
        }

        if (lk == 0 && live_n) {
            Store::store_gemv_elem(b, 0, n_row, N, a0);
            if constexpr (BM >= 2u) Store::store_gemv_elem(b, 1, n_row, N, a1);
            if constexpr (BM >= 3u) Store::store_gemv_elem(b, 2, n_row, N, a2);
            if constexpr (BM >= 4u) Store::store_gemv_elem(b, 3, n_row, N, a3);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_NAX_INT8_GEMV_CORE_QKH_HPP
