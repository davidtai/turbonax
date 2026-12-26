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

#include "nax_int8/nax_int8_pkg_e_common.qkh.hpp"

namespace qs_hooks {

template <int kXDt, int kMaxMVal, bool kMulti3Val>
struct H8GemvExtLoaderImpl {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kIsExt = true;
    QS_STATIC_CONSTEXPR int kXDtCode = kXDt; // 0 = bf16, 1 = f32
    QS_STATIC_CONSTEXPR int kMaxM = kMaxMVal;
    QS_STATIC_CONSTEXPR bool kMulti3 = kMulti3Val;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        if constexpr (kMulti3Val) {
            if constexpr (kXDt == 0) return qs_bf16_to_f32(ctx.qs__op_x0[ctx.col_idx]);
            else return ctx.qs__op_x0[ctx.col_idx];
        } else {
            if constexpr (kXDt == 0) return qs_bf16_to_f32(ctx.qs__op_x_rot[ctx.col_idx]);
            else return ctx.qs__op_x_rot[ctx.col_idx];
        }
    }
};
#define QS_DEF_H8_GEMV_EXT_LOADER(NAME_, XDT_, MAXM_, M3_)                  \
struct NAME_ {                                                              \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;                       \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;                      \
    QS_STATIC_CONSTEXPR bool kIsExt = true;                                 \
    QS_STATIC_CONSTEXPR int kXDtCode = XDT_;                                \
    QS_STATIC_CONSTEXPR int kMaxM = MAXM_;                                  \
    QS_STATIC_CONSTEXPR bool kMulti3 = M3_;                                 \
    template <typename CtxT>                                                \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {   \
        return H8GemvExtLoaderImpl<XDT_, MAXM_, M3_>::apply(ctx);           \
    }                                                                       \
};
QS_DEF_H8_GEMV_EXT_LOADER(H8GemvExtBf16Bm1Loader, 0, 1, false)
QS_DEF_H8_GEMV_EXT_LOADER(H8GemvExtBf16Bm16Loader, 0, 16, false)
QS_DEF_H8_GEMV_EXT_LOADER(H8GemvExtF32Bm1Loader, 1, 1, false)
QS_DEF_H8_GEMV_EXT_LOADER(H8GemvExtF32Bm16Loader, 1, 16, false)
QS_DEF_H8_GEMV_EXT_LOADER(H8GemvM3Bf16Bm1Loader, 0, 1, true)
QS_DEF_H8_GEMV_EXT_LOADER(H8GemvM3Bf16Bm16Loader, 0, 16, true)
QS_DEF_H8_GEMV_EXT_LOADER(H8GemvM3F32Bm1Loader, 1, 1, true)
QS_DEF_H8_GEMV_EXT_LOADER(H8GemvM3F32Bm16Loader, 1, 16, true)
#undef QS_DEF_H8_GEMV_EXT_LOADER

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

template <typename T>
struct qs_i8_gemv_void_t {
    typedef void type;
};

template <typename B, typename = void>
struct qs_i8_gemv_is_ext {
    QS_STATIC_CONSTEXPR bool value = false;
};

template <typename B>
struct qs_i8_gemv_is_ext<B, typename qs_i8_gemv_void_t<typename B::in_t>::type> {
    QS_STATIC_CONSTEXPR bool value = B::in_t::kIsExt;
};

struct NaxInt8GemvCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 0u;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename XT, typename OutT, int kMaxM, bool kMulti3, int B_BLK, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void run_ext_bblk(
        QS_CONST_REF(Bindings) b,
        uint tgid_x,
        uint sgi,
        uint lane,
        thread float (&acc0)[kMaxM],
        thread float (&acc1)[kMulti3 ? 1 : kMaxM]
    ) {
        constexpr int LPR = B_BLK / 16;
        constexpr int BASE_ROWS_SG = 32 / LPR;
        const int N = int(tnx_fc_n8g_n);
        const int K = int(tnx_fc_n8g_k);
        const int M = (kMaxM == 1) ? 1 : metal::min(int(tnx_fc_n8g_m), kMaxM);
        const bool is_row = (tnx_fc_n8g_row != 0u);
        const int NSG = int(tnx_fc_n8g_nsg);
        const uint fast = kMulti3 ? 0u : tnx_fc_n8g_fast; // 0=plain, 1=RPT2, 2=PAIR1
        const int nb = K / B_BLK;
        const int row_in_sg = int(lane) / LPR;
        const int lk = int(lane) & (LPR - 1);

        if constexpr (!kMulti3) {
        if (fast == 1u) {
            // RPT = 2 interleaved prefetch (`GEMV_RPT=2, GEMV_PAIR=0, GEMV_SMEM_X=0`)
            constexpr int ROWS_SG = BASE_ROWS_SG * 2;
            const int n_tg = int(tgid_x) * (NSG * ROWS_SG);
            const int n_row0 = n_tg + int(sgi) * ROWS_SG + row_in_sg;
            const int n_row1 = n_row0 + BASE_ROWS_SG;
            const bool live0 = (n_row0 < N);
            const bool live1 = (n_row1 < N);
            const int n_safe0 = metal::min(n_row0, N - 1);
            const int n_safe1 = metal::min(n_row1, N - 1);
            const size_t w_off0 = size_t(n_safe0) * size_t(K);
            const size_t w_off1 = size_t(n_safe1) * size_t(K);
            const device XT* x_rot = reinterpret_cast<const device XT*>(b.qs__op_x_rot);

            for (int m = 0; m < M; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }
            if (nb > 0) {
                const int k_init = lk * 16;
                uint4 w4_c0 = *reinterpret_cast<const device uint4*>(b.qs__op_wq + w_off0 + k_init);
                uint4 w4_c1 = *reinterpret_cast<const device uint4*>(b.qs__op_wq + w_off1 + k_init);
                float ws_c0 = is_row ? 1.0f : float(b.qs__op_ws[size_t(n_safe0)]);
                float ws_c1 = is_row ? 1.0f : float(b.qs__op_ws[size_t(n_safe1)]);
                for (int blk = 0; blk < nb; ++blk) {
                    uint4 w4_n0 = uint4(0u), w4_n1 = uint4(0u);
                    float ws_n0 = 0.0f, ws_n1 = 0.0f;
                    if (blk + 1 < nb) {
                        const int k_nxt = (blk + 1) * B_BLK + k_init;
                        w4_n0 = *reinterpret_cast<const device uint4*>(b.qs__op_wq + w_off0 + k_nxt);
                        w4_n1 = *reinterpret_cast<const device uint4*>(b.qs__op_wq + w_off1 + k_nxt);
                        if (!is_row) {
                            ws_n0 = float(b.qs__op_ws[size_t(blk + 1) * size_t(N) + size_t(n_safe0)]);
                            ws_n1 = float(b.qs__op_ws[size_t(blk + 1) * size_t(N) + size_t(n_safe1)]);
                        }
                    }
                    const int k = blk * B_BLK + k_init;
                    if constexpr (kMaxM == 1) {
                        float4 x0, x1, x2, x3;
                        qs_hooks::tnx_h8_load_x16<XT>(x_rot + k, x0, x1, x2, x3);
                        {
                            const float d = metal::dot(x0, float4(as_type<char4>(w4_c0.x))) +
                                            metal::dot(x1, float4(as_type<char4>(w4_c0.y))) +
                                            metal::dot(x2, float4(as_type<char4>(w4_c0.z))) +
                                            metal::dot(x3, float4(as_type<char4>(w4_c0.w)));
                            acc0[0] = is_row ? (acc0[0] + d) : metal::fma(d, ws_c0, acc0[0]);
                        }
                        {
                            const float d = metal::dot(x0, float4(as_type<char4>(w4_c1.x))) +
                                            metal::dot(x1, float4(as_type<char4>(w4_c1.y))) +
                                            metal::dot(x2, float4(as_type<char4>(w4_c1.z))) +
                                            metal::dot(x3, float4(as_type<char4>(w4_c1.w)));
                            acc1[0] = is_row ? (acc1[0] + d) : metal::fma(d, ws_c1, acc1[0]);
                        }
                    } else {
                        for (int m = 0; m < M; ++m) {
                            const float d = qs_hooks::tnx_h8_dot_x16_w4<XT>(x_rot + size_t(m) * size_t(K) + k, w4_c0);
                            acc0[m] = is_row ? (acc0[m] + d) : metal::fma(d, ws_c0, acc0[m]);
                        }
                        for (int m = 0; m < M; ++m) {
                            const float d = qs_hooks::tnx_h8_dot_x16_w4<XT>(x_rot + size_t(m) * size_t(K) + k, w4_c1);
                            acc1[m] = is_row ? (acc1[m] + d) : metal::fma(d, ws_c1, acc1[m]);
                        }
                    }
                    w4_c0 = w4_n0; w4_c1 = w4_n1;
                    ws_c0 = ws_n0; ws_c1 = ws_n1;
                }
            }
            for (int m = 0; m < M; ++m) {
#pragma clang loop unroll(full)
                for (ushort off = 1u; off < ushort(LPR); off <<= 1u) {
                    acc0[m] += metal::simd_shuffle_xor(acc0[m], off);
                    acc1[m] += metal::simd_shuffle_xor(acc1[m], off);
                }
            }
            if (lk == 0) {
                device OutT* y = reinterpret_cast<device OutT*>(b.qs__op_y);
                if (live0) {
                    const float ws0 = is_row ? float(b.qs__op_ws[n_row0]) : 1.0f;
                    for (int m = 0; m < M; ++m)
                        y[size_t(m) * size_t(N) + size_t(n_row0)] = OutT(is_row ? (acc0[m] * ws0) : acc0[m]);
                }
                if (live1) {
                    const float ws1 = is_row ? float(b.qs__op_ws[n_row1]) : 1.0f;
                    for (int m = 0; m < M; ++m)
                        y[size_t(m) * size_t(N) + size_t(n_row1)] = OutT(is_row ? (acc1[m] * ws1) : acc1[m]);
                }
            }
            return;
        }
        }

        const int n_tg = int(tgid_x) * (NSG * BASE_ROWS_SG);
        const int n_row = n_tg + int(sgi) * BASE_ROWS_SG + row_in_sg;
        const bool live_n = (n_row < N);
        const int n_safe = metal::min(n_row, N - 1);
        const device int8_t* w_row = b.qs__op_wq + size_t(n_safe) * size_t(K);
        const device XT* x_src;
        if constexpr (kMulti3) {
            const int n0_split = int(tnx_fc_n8g_n0);
            const int n01_split = int(tnx_fc_n8g_n01);
            x_src = (n_safe < n0_split)
                ? reinterpret_cast<const device XT*>(b.qs__op_x0)
                : ((n_safe < n01_split)
                    ? reinterpret_cast<const device XT*>(b.qs__op_x1)
                    : reinterpret_cast<const device XT*>(b.qs__op_x2));
        } else {
            x_src = reinterpret_cast<const device XT*>(b.qs__op_x_rot);
        }

        for (int m = 0; m < M; ++m) acc0[m] = 0.0f;

        if (!kMulti3 && fast == 2u) {
            // Paired 2-block lookahead (`GEMV_PAIR=1`)
            if (nb > 0) {
                uint4 w4_c0 = *reinterpret_cast<const device uint4*>(w_row + lk * 16);
                float ws_c0 = is_row ? 1.0f : float(b.qs__op_ws[size_t(n_safe)]);
                uint4 w4_c1 = uint4(0u);
                float ws_c1 = 0.0f;
                if (1 < nb) {
                    w4_c1 = *reinterpret_cast<const device uint4*>(w_row + B_BLK + lk * 16);
                    if (!is_row) ws_c1 = float(b.qs__op_ws[size_t(N) + size_t(n_safe)]);
                }
                for (int blk = 0; blk < nb; blk += 2) {
                    uint4 w4_n0 = uint4(0u), w4_n1 = uint4(0u);
                    float ws_n0 = 0.0f, ws_n1 = 0.0f;
                    if (blk + 2 < nb) {
                        w4_n0 = *reinterpret_cast<const device uint4*>(w_row + (blk + 2) * B_BLK + lk * 16);
                        if (!is_row) ws_n0 = float(b.qs__op_ws[size_t(blk + 2) * size_t(N) + size_t(n_safe)]);
                    }
                    if (blk + 3 < nb) {
                        w4_n1 = *reinterpret_cast<const device uint4*>(w_row + (blk + 3) * B_BLK + lk * 16);
                        if (!is_row) ws_n1 = float(b.qs__op_ws[size_t(blk + 3) * size_t(N) + size_t(n_safe)]);
                    }
                    {
                        const int k = blk * B_BLK + lk * 16;
                        for (int m = 0; m < M; ++m) {
                            const float d = qs_hooks::tnx_h8_dot_x16_w4<XT>(x_src + size_t(m) * size_t(K) + k, w4_c0);
                            acc0[m] = is_row ? (acc0[m] + d) : metal::fma(d, ws_c0, acc0[m]);
                        }
                    }
                    if (blk + 1 < nb) {
                        const int k1 = (blk + 1) * B_BLK + lk * 16;
                        for (int m = 0; m < M; ++m) {
                            const float d = qs_hooks::tnx_h8_dot_x16_w4<XT>(x_src + size_t(m) * size_t(K) + k1, w4_c1);
                            acc0[m] = is_row ? (acc0[m] + d) : metal::fma(d, ws_c1, acc0[m]);
                        }
                    }
                    w4_c0 = w4_n0; w4_c1 = w4_n1;
                    ws_c0 = ws_n0; ws_c1 = ws_n1;
                }
            }
        } else {
            // Plain STEP 2 or STEP 5 Multi3
            for (int blk = 0; blk < nb; ++blk) {
                const int k = blk * B_BLK + lk * 16;
                const uint4 w4 = *reinterpret_cast<const device uint4*>(w_row + k);
                const float w_scale = is_row ? 1.0f : float(b.qs__op_ws[size_t(blk) * size_t(N) + size_t(n_safe)]);
                for (int m = 0; m < M; ++m) {
                    const float d = qs_hooks::tnx_h8_dot_x16_w4<XT>(x_src + size_t(m) * size_t(K) + k, w4);
                    acc0[m] = is_row ? (acc0[m] + d) : metal::fma(d, w_scale, acc0[m]);
                }
            }
        }

        for (int m = 0; m < M; ++m) {
#pragma clang loop unroll(full)
            for (ushort off = 1u; off < ushort(LPR); off <<= 1u) {
                acc0[m] += metal::simd_shuffle_xor(acc0[m], off);
            }
        }
        if (lk == 0 && live_n) {
            const float ws_row = is_row ? float(b.qs__op_ws[n_row]) : 1.0f;
            device OutT* y = reinterpret_cast<device OutT*>(b.qs__op_y);
            for (int m = 0; m < M; ++m) {
                y[size_t(m) * size_t(N) + size_t(n_row)] = OutT(is_row ? (acc0[m] * ws_row) : acc0[m]);
            }
        }
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        if constexpr (qs_i8_gemv_is_ext<Binding>::value) {
            typedef typename Binding::store_t::OutT OutT;
            constexpr int kXDt = Binding::in_t::kXDtCode;
            constexpr int kMaxM = Binding::in_t::kMaxM;
            constexpr bool kMulti3 = Binding::in_t::kMulti3;
            float acc0[kMaxM];
            float acc1[kMulti3 ? 1 : kMaxM];
            const uint tgid_x = uint(QS_BLOCK_IDX_X());
            const uint sgi = uint(QS_HW_WARP_ID());
            const uint lane = uint(QS_HW_LANE_ID());
            if constexpr (kXDt == 0) {
                if (tnx_fc_n8g_bblk == 64u) {
                    run_ext_bblk<bfloat, OutT, kMaxM, kMulti3, 64>(b, tgid_x, sgi, lane, acc0, acc1);
                } else if (tnx_fc_n8g_bblk == 128u) {
                    run_ext_bblk<bfloat, OutT, kMaxM, kMulti3, 128>(b, tgid_x, sgi, lane, acc0, acc1);
                } else {
                    run_ext_bblk<bfloat, OutT, kMaxM, kMulti3, 256>(b, tgid_x, sgi, lane, acc0, acc1);
                }
            } else {
                if (tnx_fc_n8g_bblk == 64u) {
                    run_ext_bblk<float, OutT, kMaxM, kMulti3, 64>(b, tgid_x, sgi, lane, acc0, acc1);
                } else if (tnx_fc_n8g_bblk == 128u) {
                    run_ext_bblk<float, OutT, kMaxM, kMulti3, 128>(b, tgid_x, sgi, lane, acc0, acc1);
                } else {
                    run_ext_bblk<float, OutT, kMaxM, kMulti3, 256>(b, tgid_x, sgi, lane, acc0, acc1);
                }
            }
            (void)p;
            return;
        } else {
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
            // Exact `tnx_hint8_gemv_blk_nsg4` loop layout for BM in 5..12. Emits 1 `[BM x float]`
            // AIR alloca tagged with `!llvm.loop.unroll.full` so the AGX backend unrolls and
            // promotes `acc[BM]` to registers without mid-end LICM hoisting `BM - 1` 64-bit row
            // pointers across the K loop.
            float acc[BM];
#pragma clang loop unroll(full)
            for (int m = 0; m < (int)BM; ++m) acc[m] = 0.0f;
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
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_NAX_INT8_GEMV_CORE_QKH_HPP
