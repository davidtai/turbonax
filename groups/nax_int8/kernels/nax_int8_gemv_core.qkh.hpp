// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 HINT8 Decode GEMV Core (`NaxInt8GemvCore`) and swappable hooks.
//
// Zero threadgroup memory (`smem_bytes() == 0`), zero barriers.
//   - `BM in {1..4}`: scalar SSA accumulators (strictly 0 AIR stack allocas).
//   - `BM in {5..12}`: 1 `[BM x float]` AIR alloca with `#pragma clang loop unroll(full)` matching
//     verbatim v1 so the AGX backend unrolls and promotes `acc[BM]` without mid-end LICM hoisting
//     `BM - 1` 64-bit row pointers across the K loop.
// Exact 0-ULP equivalence with verbatim `src/w8a8/hint8_gemv.metal`:
//   - `Tile::RPT == 2, Tile::PAIR == false` (`BM in {1..6}`): matches `tnx_hint8_gemv_blk_fast1`
//     (`GEMV_NSG=4, GEMV_RPT=2, GEMV_PAIR=0, GEMV_SMEM_X=0`, `BN=16`, scalar SSA accumulators = 0 allocas).
//   - `Tile::RPT == 1, Tile::PAIR == true`  (`BM=1`): matches `tnx_hint8_gemv_blk_fast3` (`GEMV_PAIR=1`,
//     2-block lookahead `w4_c0/w4_c1` prefetching `w4_n0/w4_n1`, `BN=8`).
//   - `Tile::RPT == 1, Tile::PAIR == false` (`BM in {2..12}`): matches `tnx_hint8_gemv_blk_nsg4`
//     (`GEMV_NSG=4, GEMV_RPT=1, GEMV_PAIR=0, GEMV_SMEM_X=0`, `BN=8`).
//
// Swappable KGDAG slots (zero direct buffer accesses in core):
//   - `Binding::act_t`    (`Bf16DenseActLoader`): loads 16 bf16 activations -> 4x float4
//   - `Binding::weight_t` (`Int8TileWeightLoader`): loads 16 int8 weights (uint4) + per-block scale
//   - `Binding::k_fold_t` (`W8a16B256fScaleFold`): folds block dot product with block scale (`fma`)
//   - `Binding::store_t`  (`NaxStoreBf16` or `NaxStoreF32`): stores `bfloat(acc[m])` or `acc[m]` to `y_out[m, n]`
//
// Grid: `(ceil(N / BN), 1, 1)`, Threadgroup: `(32, NSG, 1)` where `BN = NSG * (32 / (FG / 16)) * RPT`
// (`NSG = 4, FG = 256 -> LPR = 16, BASE_ROWS_SG = 2, RPT = 1 -> BN = 8; RPT = 2 -> BN = 16`).
// Requires `qs_kernel.h` to be concatenated/included before this unit.

#ifndef QS_NAX_INT8_GEMV_CORE_QKH_HPP
#define QS_NAX_INT8_GEMV_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#include "nax_int8/hint4v2_halfbits_decode.qkh.hpp"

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

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* x_base_at_k(
        QS_CONST_REF(Bindings) b,
        int k_offset
    ) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_x_in) + (size_t)k_offset;
    }

    static QS_DEVICE QS_FORCEINLINE void load_x_block16_from_base(
        const device bfloat* x_base,
        int m,
        int K,
        thread float4& x0_f,
        thread float4& x1_f,
        thread float4& x2_f,
        thread float4& x3_f
    ) {
        const device uint4* xu = reinterpret_cast<const device uint4*>(x_base + (size_t)m * (size_t)K);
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
    QS_STATIC_CONSTEXPR bool is_hint_v2 = false;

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

/// 2D trunk HINT v2 (`b256-plane`, `[N, K*Bits/8]` u8 `w_q`, row-major `[N, K/16]` u8 `w_ms`,
/// `[K/256, N]` f32 `w_s`) GEMV weight loader (`Bits` in `{4, 5, 6}`).
template <qs_u32 Bits>
struct HintV2GemvWeightLoaderBase {
    typedef HalfBitsPlaneDecode<Bits> Plane;
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR qs_u32 k_quantum = 256u;
    QS_STATIC_CONSTEXPR bool is_hint_v2 = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_w_q[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    struct Pack16 {
        typename Plane::Pack16 pw;
        uint sel;
    };

    static QS_DEVICE QS_FORCEINLINE Pack16 zero_pack() {
        return { Plane::zero16(), 0u };
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE Pack16 load_gemv_pack(
        QS_CONST_REF(Bindings) b,
        int n_safe,
        int blk,
        int lk,
        int nb
    ) {
        const device uchar* w_row = reinterpret_cast<const device uchar*>(b.qs__op_w_q) +
            (size_t)n_safe * (size_t)nb * (size_t)Plane::kBlockBytes;
        const device uchar* ms = reinterpret_cast<const device uchar*>(b.qs__op_w_ms);
        Pack16 out;
        out.pw = Plane::load16(w_row, (uint)blk, (uint)lk);
        out.sel = (uint)ms[(size_t)n_safe * (size_t)(nb * 16) + (size_t)(blk * 16 + lk)];
        return out;
    }

    static QS_DEVICE QS_FORCEINLINE void decode_gemv_pack(
        Pack16 pack,
        thread float4& w0,
        thread float4& w1,
        thread float4& w2,
        thread float4& w3
    ) {
        Plane::decode16_canonical(pack.pw, pack.sel, w0, w1, w2, w3);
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

#define QS_DEFINE_HINTV2_GEMV_WEIGHT_LOADER(NAME, BITS) \
struct NAME { \
    typedef HintV2GemvWeightLoaderBase<BITS> Impl; \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = Impl::is_direct_tensor; \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = Impl::uses_tgp_staging; \
    QS_STATIC_CONSTEXPR qs_u32 k_quantum = Impl::k_quantum; \
    QS_STATIC_CONSTEXPR bool is_hint_v2 = Impl::is_hint_v2; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE qs_u8 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } \
};

QS_DEFINE_HINTV2_GEMV_WEIGHT_LOADER(Hint4v2GemvWeightLoader, 4u)
QS_DEFINE_HINTV2_GEMV_WEIGHT_LOADER(Hint5v2GemvWeightLoader, 5u)
QS_DEFINE_HINTV2_GEMV_WEIGHT_LOADER(Hint6v2GemvWeightLoader, 6u)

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

struct NaxStoreF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y_out[ctx.col_idx] = v;
        return v;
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
        reinterpret_cast<device float*>(b.qs__op_y_out)[(size_t)m * (size_t)N + (size_t)n_row] =
            val;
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
        constexpr qs_u32 RPT = T::RPT;
        constexpr bool PAIR = T::PAIR;
        constexpr qs_u32 LPR = FG / 16u;
        constexpr qs_u32 BASE_ROWS_SG = 32u / LPR;
        constexpr qs_u32 ROWS_SG = BASE_ROWS_SG * RPT;
        constexpr qs_u32 BN = NSG * ROWS_SG;

        QS_STATIC_ASSERT(NSG == 4u, "NaxInt8GemvCore requires NSG == 4");
        QS_STATIC_ASSERT(RPT == 1u || RPT == 2u, "NaxInt8GemvCore requires RPT in {1, 2}");
        QS_STATIC_ASSERT(BM >= 1u && BM <= 12u, "NaxInt8GemvCore requires BM in 1..12");
        QS_STATIC_ASSERT(!PAIR || (BM == 1u && RPT == 1u), "NaxInt8GemvCore PAIR path requires BM == 1 and RPT == 1");
        QS_STATIC_ASSERT(RPT == 1u || BM <= 6u, "NaxInt8GemvCore RPT == 2 path requires BM in 1..6");
        QS_STATIC_ASSERT(FG == 256u, "NaxInt8GemvCore requires FG == 256");
        QS_STATIC_ASSERT(WeightLoader::k_quantum == FG,
                         "NaxInt8GemvCore requires WeightLoader::k_quantum == FG");
        QS_STATIC_ASSERT(T::BN == BN,
                         "NaxInt8GemvCore requires Tile::BN == NSG * (32 / (FG / 16)) * RPT");

        const int N = (int)p.qs__op_n_dim;
        const int K = (int)p.qs__op_k_dim;
        const qs_u32 sgi = QS_HW_WARP_ID();
        const qs_u32 lane = QS_HW_LANE_ID();
        const int row_in_sg = (int)(lane / LPR);
        const int lk = (int)(lane & (LPR - 1u));
        const int n_tg = (int)QS_BLOCK_IDX_X() * (int)BN;
        const int nb = K / (int)FG;

        if constexpr (RPT == 2u) {
            // Exact `tnx_hint8_gemv_blk_fast1` (`GEMV_NSG=4, GEMV_RPT=2, GEMV_PAIR=0, GEMV_SMEM_X=0`).
            // Scalar SSA accumulators for BM in 1..6 (strictly 0 private stack allocas in Metal 4.0 AIR).
            const int n_row0 = n_tg + (int)sgi * (int)ROWS_SG + row_in_sg;
            const int n_row1 = n_row0 + (int)BASE_ROWS_SG;
            const bool live_n0 = (n_row0 < N);
            const bool live_n1 = (n_row1 < N);
            const int n_safe0 = metal::min(n_row0, N - 1);
            const int n_safe1 = metal::min(n_row1, N - 1);

            float r0_0 = 0.0f, r0_1 = 0.0f, r0_2 = 0.0f, r0_3 = 0.0f, r0_4 = 0.0f, r0_5 = 0.0f;
            float r1_0 = 0.0f, r1_1 = 0.0f, r1_2 = 0.0f, r1_3 = 0.0f, r1_4 = 0.0f, r1_5 = 0.0f;

            auto accum_row_m = [&](const device bfloat* x_base, int m_idx, float4 w0, float4 w1, float4 w2, float4 w3, float ws, thread float& acc_m) __attribute__((always_inline)) {
                float4 x0_f, x1_f, x2_f, x3_f;
                ActLoader::load_x_block16_from_base(x_base, m_idx, K, x0_f, x1_f, x2_f, x3_f);
                const float d = metal::dot(x0_f, w0) + metal::dot(x1_f, w1) +
                                metal::dot(x2_f, w2) + metal::dot(x3_f, w3);
                acc_m = KFold::fold_gemv(acc_m, d, ws);
            };

            if constexpr (WeightLoader::is_hint_v2) {
                typedef typename WeightLoader::Impl WL;
                typedef typename WL::Pack16 Pack16;

                auto accum_row_all_hv2 = [&](const device bfloat* x_base, Pack16 pk, float ws,
                                             thread float& a0, thread float& a1, thread float& a2,
                                             thread float& a3, thread float& a4, thread float& a5) __attribute__((always_inline)) {
                    float4 w0, w1, w2, w3;
                    WL::decode_gemv_pack(pk, w0, w1, w2, w3);
                    accum_row_m(x_base, 0, w0, w1, w2, w3, ws, a0);
                    if constexpr (BM >= 2u) accum_row_m(x_base, 1, w0, w1, w2, w3, ws, a1);
                    if constexpr (BM >= 3u) accum_row_m(x_base, 2, w0, w1, w2, w3, ws, a2);
                    if constexpr (BM >= 4u) accum_row_m(x_base, 3, w0, w1, w2, w3, ws, a3);
                    if constexpr (BM >= 5u) accum_row_m(x_base, 4, w0, w1, w2, w3, ws, a4);
                    if constexpr (BM >= 6u) accum_row_m(x_base, 5, w0, w1, w2, w3, ws, a5);
                };

                if (nb > 0) {
                    Pack16 pk_cur0 = WL::load_gemv_pack(b, n_safe0, 0, lk, nb);
                    Pack16 pk_cur1 = WL::load_gemv_pack(b, n_safe1, 0, lk, nb);
                    float ws_cur0 = WL::load_gemv_scale(b, n_safe0, 0, N);
                    float ws_cur1 = WL::load_gemv_scale(b, n_safe1, 0, N);

                    for (int blk = 0; blk < nb; ++blk) {
                        Pack16 pk_nxt0 = WL::zero_pack();
                        Pack16 pk_nxt1 = WL::zero_pack();
                        float ws_nxt0 = 0.0f;
                        float ws_nxt1 = 0.0f;
                        if (blk + 1 < nb) {
                            pk_nxt0 = WL::load_gemv_pack(b, n_safe0, blk + 1, lk, nb);
                            pk_nxt1 = WL::load_gemv_pack(b, n_safe1, blk + 1, lk, nb);
                            ws_nxt0 = WL::load_gemv_scale(b, n_safe0, blk + 1, N);
                            ws_nxt1 = WL::load_gemv_scale(b, n_safe1, blk + 1, N);
                        }
                        const int k = blk * (int)FG + lk * 16;
                        if constexpr (BM == 1u) {
                            float4 x0_f, x1_f, x2_f, x3_f;
                            ActLoader::load_x_block16(b, 0, k, K, x0_f, x1_f, x2_f, x3_f);
                            {
                                float4 w0, w1, w2, w3;
                                WL::decode_gemv_pack(pk_cur0, w0, w1, w2, w3);
                                const float d = metal::dot(x0_f, w0) + metal::dot(x1_f, w1) +
                                                metal::dot(x2_f, w2) + metal::dot(x3_f, w3);
                                r0_0 = KFold::fold_gemv(r0_0, d, ws_cur0);
                            }
                            {
                                float4 w0, w1, w2, w3;
                                WL::decode_gemv_pack(pk_cur1, w0, w1, w2, w3);
                                const float d = metal::dot(x0_f, w0) + metal::dot(x1_f, w1) +
                                                metal::dot(x2_f, w2) + metal::dot(x3_f, w3);
                                r1_0 = KFold::fold_gemv(r1_0, d, ws_cur1);
                            }
                        } else {
                            const device bfloat* x_base = ActLoader::x_base_at_k(b, k);
                            accum_row_all_hv2(x_base, pk_cur0, ws_cur0, r0_0, r0_1, r0_2, r0_3, r0_4, r0_5);
                            accum_row_all_hv2(x_base, pk_cur1, ws_cur1, r1_0, r1_1, r1_2, r1_3, r1_4, r1_5);
                        }
                        pk_cur0 = pk_nxt0;
                        pk_cur1 = pk_nxt1;
                        ws_cur0 = ws_nxt0;
                        ws_cur1 = ws_nxt1;
                    }
                }
            } else {
                auto accum_row_all = [&](const device bfloat* x_base, uint4 w4, float ws,
                                         thread float& a0, thread float& a1, thread float& a2,
                                         thread float& a3, thread float& a4, thread float& a5) __attribute__((always_inline)) {
                    const float4 w0 = float4(as_type<char4>(w4.x));
                    const float4 w1 = float4(as_type<char4>(w4.y));
                    const float4 w2 = float4(as_type<char4>(w4.z));
                    const float4 w3 = float4(as_type<char4>(w4.w));
                    accum_row_m(x_base, 0, w0, w1, w2, w3, ws, a0);
                    if constexpr (BM >= 2u) accum_row_m(x_base, 1, w0, w1, w2, w3, ws, a1);
                    if constexpr (BM >= 3u) accum_row_m(x_base, 2, w0, w1, w2, w3, ws, a2);
                    if constexpr (BM >= 4u) accum_row_m(x_base, 3, w0, w1, w2, w3, ws, a3);
                    if constexpr (BM >= 5u) accum_row_m(x_base, 4, w0, w1, w2, w3, ws, a4);
                    if constexpr (BM >= 6u) accum_row_m(x_base, 5, w0, w1, w2, w3, ws, a5);
                };

                if (nb > 0) {
                    const int k_init = lk * 16;
                    uint4 w4_cur0 = WeightLoader::load_gemv_16(b, n_safe0, k_init, K);
                    uint4 w4_cur1 = WeightLoader::load_gemv_16(b, n_safe1, k_init, K);
                    float ws_cur0 = WeightLoader::load_gemv_scale(b, n_safe0, 0, N);
                    float ws_cur1 = WeightLoader::load_gemv_scale(b, n_safe1, 0, N);

                    for (int blk = 0; blk < nb; ++blk) {
                        uint4 w4_nxt0 = uint4(0u);
                        uint4 w4_nxt1 = uint4(0u);
                        float ws_nxt0 = 0.0f;
                        float ws_nxt1 = 0.0f;
                        if (blk + 1 < nb) {
                            const int k_nxt = (blk + 1) * (int)FG + lk * 16;
                            w4_nxt0 = WeightLoader::load_gemv_16(b, n_safe0, k_nxt, K);
                            w4_nxt1 = WeightLoader::load_gemv_16(b, n_safe1, k_nxt, K);
                            ws_nxt0 = WeightLoader::load_gemv_scale(b, n_safe0, blk + 1, N);
                            ws_nxt1 = WeightLoader::load_gemv_scale(b, n_safe1, blk + 1, N);
                        }
                        const int k = blk * (int)FG + lk * 16;
                        if constexpr (BM == 1u) {
                            float4 x0_f, x1_f, x2_f, x3_f;
                            ActLoader::load_x_block16(b, 0, k, K, x0_f, x1_f, x2_f, x3_f);
                            {
                                const float4 w0 = float4(as_type<char4>(w4_cur0.x));
                                const float4 w1 = float4(as_type<char4>(w4_cur0.y));
                                const float4 w2 = float4(as_type<char4>(w4_cur0.z));
                                const float4 w3 = float4(as_type<char4>(w4_cur0.w));
                                const float d = metal::dot(x0_f, w0) + metal::dot(x1_f, w1) +
                                                metal::dot(x2_f, w2) + metal::dot(x3_f, w3);
                                r0_0 = KFold::fold_gemv(r0_0, d, ws_cur0);
                            }
                            {
                                const float4 w0 = float4(as_type<char4>(w4_cur1.x));
                                const float4 w1 = float4(as_type<char4>(w4_cur1.y));
                                const float4 w2 = float4(as_type<char4>(w4_cur1.z));
                                const float4 w3 = float4(as_type<char4>(w4_cur1.w));
                                const float d = metal::dot(x0_f, w0) + metal::dot(x1_f, w1) +
                                                metal::dot(x2_f, w2) + metal::dot(x3_f, w3);
                                r1_0 = KFold::fold_gemv(r1_0, d, ws_cur1);
                            }
                        } else {
                            const device bfloat* x_base = ActLoader::x_base_at_k(b, k);
                            accum_row_all(x_base, w4_cur0, ws_cur0, r0_0, r0_1, r0_2, r0_3, r0_4, r0_5);
                            accum_row_all(x_base, w4_cur1, ws_cur1, r1_0, r1_1, r1_2, r1_3, r1_4, r1_5);
                        }
                        w4_cur0 = w4_nxt0;
                        w4_cur1 = w4_nxt1;
                        ws_cur0 = ws_nxt0;
                        ws_cur1 = ws_nxt1;
                    }
                }
            }

#pragma clang loop unroll(full)
            for (ushort off = 1u; off < (ushort)LPR; off <<= 1u) {
                r0_0 += metal::simd_shuffle_xor(r0_0, off);
                r1_0 += metal::simd_shuffle_xor(r1_0, off);
                if constexpr (BM >= 2u) {
                    r0_1 += metal::simd_shuffle_xor(r0_1, off);
                    r1_1 += metal::simd_shuffle_xor(r1_1, off);
                }
                if constexpr (BM >= 3u) {
                    r0_2 += metal::simd_shuffle_xor(r0_2, off);
                    r1_2 += metal::simd_shuffle_xor(r1_2, off);
                }
                if constexpr (BM >= 4u) {
                    r0_3 += metal::simd_shuffle_xor(r0_3, off);
                    r1_3 += metal::simd_shuffle_xor(r1_3, off);
                }
                if constexpr (BM >= 5u) {
                    r0_4 += metal::simd_shuffle_xor(r0_4, off);
                    r1_4 += metal::simd_shuffle_xor(r1_4, off);
                }
                if constexpr (BM >= 6u) {
                    r0_5 += metal::simd_shuffle_xor(r0_5, off);
                    r1_5 += metal::simd_shuffle_xor(r1_5, off);
                }
            }

            if (lk == 0) {
                if (live_n0) {
                    Store::store_gemv_elem(b, 0, n_row0, N, r0_0);
                    if constexpr (BM >= 2u) Store::store_gemv_elem(b, 1, n_row0, N, r0_1);
                    if constexpr (BM >= 3u) Store::store_gemv_elem(b, 2, n_row0, N, r0_2);
                    if constexpr (BM >= 4u) Store::store_gemv_elem(b, 3, n_row0, N, r0_3);
                    if constexpr (BM >= 5u) Store::store_gemv_elem(b, 4, n_row0, N, r0_4);
                    if constexpr (BM >= 6u) Store::store_gemv_elem(b, 5, n_row0, N, r0_5);
                }
                if (live_n1) {
                    Store::store_gemv_elem(b, 0, n_row1, N, r1_0);
                    if constexpr (BM >= 2u) Store::store_gemv_elem(b, 1, n_row1, N, r1_1);
                    if constexpr (BM >= 3u) Store::store_gemv_elem(b, 2, n_row1, N, r1_2);
                    if constexpr (BM >= 4u) Store::store_gemv_elem(b, 3, n_row1, N, r1_3);
                    if constexpr (BM >= 5u) Store::store_gemv_elem(b, 4, n_row1, N, r1_4);
                    if constexpr (BM >= 6u) Store::store_gemv_elem(b, 5, n_row1, N, r1_5);
                }
            }
            return;
        }

        const int n_row = n_tg + (int)sgi * (int)ROWS_SG + row_in_sg;
        const bool live_n = (n_row < N);
        const int n_safe = metal::min(n_row, N - 1);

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
            if constexpr (WeightLoader::is_hint_v2) {
                typedef typename WeightLoader::Impl WL;
                typedef typename WL::Pack16 Pack16;
                if (nb > 0) {
                    Pack16 pk_c0 = WL::load_gemv_pack(b, n_safe, 0, lk, nb);
                    float ws_c0 = WL::load_gemv_scale(b, n_safe, 0, N);
                    Pack16 pk_c1 = WL::zero_pack();
                    float ws_c1 = 0.0f;
                    if (1 < nb) {
                        pk_c1 = WL::load_gemv_pack(b, n_safe, 1, lk, nb);
                        ws_c1 = WL::load_gemv_scale(b, n_safe, 1, N);
                    }
                    for (int blk = 0; blk < nb; blk += 2) {
                        Pack16 pk_n0 = WL::zero_pack();
                        Pack16 pk_n1 = WL::zero_pack();
                        float ws_n0 = 0.0f;
                        float ws_n1 = 0.0f;
                        if (blk + 2 < nb) {
                            pk_n0 = WL::load_gemv_pack(b, n_safe, blk + 2, lk, nb);
                            ws_n0 = WL::load_gemv_scale(b, n_safe, blk + 2, N);
                        }
                        if (blk + 3 < nb) {
                            pk_n1 = WL::load_gemv_pack(b, n_safe, blk + 3, lk, nb);
                            ws_n1 = WL::load_gemv_scale(b, n_safe, blk + 3, N);
                        }
                        {
                            const int k = blk * (int)FG + lk * 16;
                            float4 w0, w1, w2, w3;
                            WL::decode_gemv_pack(pk_c0, w0, w1, w2, w3);
                            accum_all(k, w0, w1, w2, w3, ws_c0);
                        }
                        if (blk + 1 < nb) {
                            const int k1 = (blk + 1) * (int)FG + lk * 16;
                            float4 w0, w1, w2, w3;
                            WL::decode_gemv_pack(pk_c1, w0, w1, w2, w3);
                            accum_all(k1, w0, w1, w2, w3, ws_c1);
                        }
                        pk_c0 = pk_n0;
                        pk_c1 = pk_n1;
                        ws_c0 = ws_n0;
                        ws_c1 = ws_n1;
                    }
                }
            } else {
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
            }
        } else if constexpr (BM <= 4u) {
            // Exact `tnx_hint8_gemv_blk_nsg4` for BM in 2..4 (fits in highest-occupancy register tier).
            if constexpr (WeightLoader::is_hint_v2) {
                typedef typename WeightLoader::Impl WL;
                typedef typename WL::Pack16 Pack16;
                if (nb > 0) {
                    Pack16 pk_cur = WL::load_gemv_pack(b, n_safe, 0, lk, nb);
                    float ws_cur = WL::load_gemv_scale(b, n_safe, 0, N);
                    for (int blk = 0; blk < nb; ++blk) {
                        Pack16 pk_nxt = WL::zero_pack();
                        float ws_nxt = 0.0f;
                        if (blk + 1 < nb) {
                            pk_nxt = WL::load_gemv_pack(b, n_safe, blk + 1, lk, nb);
                            ws_nxt = WL::load_gemv_scale(b, n_safe, blk + 1, N);
                        }
                        const int k = blk * (int)FG + lk * 16;
                        float4 w0, w1, w2, w3;
                        WL::decode_gemv_pack(pk_cur, w0, w1, w2, w3);
                        accum_all(k, w0, w1, w2, w3, ws_cur);
                        pk_cur = pk_nxt;
                        ws_cur = ws_nxt;
                    }
                }
            } else {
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
            }
        } else {
            // Exact `tnx_hint8_gemv_blk_nsg4` loop layout for BM in 5..12. Emits 1 `[BM x float]`
            // AIR alloca tagged with `!llvm.loop.unroll.full` so the AGX backend unrolls and
            // promotes `acc[BM]` to registers without mid-end LICM hoisting `BM - 1` 64-bit row
            // pointers across the K loop.
            float acc[BM];
#pragma clang loop unroll(full)
            for (int m = 0; m < (int)BM; ++m) acc[m] = 0.0f;
            if constexpr (WeightLoader::is_hint_v2) {
                typedef typename WeightLoader::Impl WL;
                typedef typename WL::Pack16 Pack16;
                if (nb > 0) {
                    Pack16 pk_cur = WL::load_gemv_pack(b, n_safe, 0, lk, nb);
                    float ws_cur = WL::load_gemv_scale(b, n_safe, 0, N);
                    for (int blk = 0; blk < nb; ++blk) {
                        Pack16 pk_nxt = WL::zero_pack();
                        float ws_nxt = 0.0f;
                        if (blk + 1 < nb) {
                            pk_nxt = WL::load_gemv_pack(b, n_safe, blk + 1, lk, nb);
                            ws_nxt = WL::load_gemv_scale(b, n_safe, blk + 1, N);
                        }
                        const int k = blk * (int)FG + lk * 16;
                        float4 w0, w1, w2, w3;
                        WL::decode_gemv_pack(pk_cur, w0, w1, w2, w3);
                        const device bfloat* x_base = ActLoader::x_base_at_k(b, k);
#pragma clang loop unroll(full)
                        for (int m = 0; m < (int)BM; ++m) {
                            float4 x0_f, x1_f, x2_f, x3_f;
                            ActLoader::load_x_block16_from_base(x_base, m, K, x0_f, x1_f, x2_f, x3_f);
                            const float d = metal::dot(x0_f, w0) + metal::dot(x1_f, w1) +
                                            metal::dot(x2_f, w2) + metal::dot(x3_f, w3);
                            acc[m] = KFold::fold_gemv(acc[m], d, ws_cur);
                        }
                        pk_cur = pk_nxt;
                        ws_cur = ws_nxt;
                    }
                }
            } else {
                for (int blk = 0; blk < nb; ++blk) {
                    const int k = blk * (int)FG + lk * 16;
                    const uint4 w4 = WeightLoader::load_gemv_16(b, n_safe, k, K);
                    const float4 w0 = float4(as_type<char4>(w4.x));
                    const float4 w1 = float4(as_type<char4>(w4.y));
                    const float4 w2 = float4(as_type<char4>(w4.z));
                    const float4 w3 = float4(as_type<char4>(w4.w));
                    const float w_scale = WeightLoader::load_gemv_scale(b, n_safe, blk, N);
                    const device bfloat* x_base = ActLoader::x_base_at_k(b, k);
#pragma clang loop unroll(full)
                    for (int m = 0; m < (int)BM; ++m) {
                        float4 x0_f, x1_f, x2_f, x3_f;
                        ActLoader::load_x_block16_from_base(x_base, m, K, x0_f, x1_f, x2_f, x3_f);
                        const float d = metal::dot(x0_f, w0) + metal::dot(x1_f, w1) +
                                        metal::dot(x2_f, w2) + metal::dot(x3_f, w3);
                        acc[m] = KFold::fold_gemv(acc[m], d, w_scale);
                    }
                }
            }
#pragma clang loop unroll(full)
            for (int m = 0; m < (int)BM; ++m) {
                float v = acc[m];
#pragma clang loop unroll(full)
                for (ushort off = 1u; off < (ushort)LPR; off <<= 1u) {
                    v += metal::simd_shuffle_xor(v, off);
                }
                acc[m] = v;
            }
            if (lk == 0 && live_n) {
#pragma clang loop unroll(full)
                for (int m = 0; m < (int)BM; ++m) {
                    Store::store_gemv_elem(b, m, n_row, N, acc[m]);
                }
            }
            return;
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
