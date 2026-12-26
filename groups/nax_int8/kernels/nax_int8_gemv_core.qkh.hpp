// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 HINT8 Decode GEMV Core (`NaxInt8GemvCore`) and swappable hooks.
//
// Single-body core shared by:
//   1. Served HINT8 decode GEMV (`RPT=2` fast1, `PAIR=1` fast3, plain `nsg4` BM=1..12, 0 FC refs),
//   2. Package E STEP 2 (`GEMV_RPT=2`, `GEMV_PAIR=1`, plain, `B_BLK in {64,128,256}`, `IS_ROW_MODE 0/1`, `x in {bf16,f32}`, `y in {bf16,f16,f32}`),
//   3. Package E STEP 5 Multi3 (`x0`/`x1`/`x2` split by `n0`/`n01`).
//
// Zero threadgroup memory (`smem_bytes() == 0`), zero barriers.
//   - Served `BM in {1..4}` and `RPT=2` (`BM in {1..6}`): scalar SSA accumulators (0 AIR allocas).
//   - Served `BM in {5..12}` and ext `kMaxM == 16`: `float acc[BM]` array.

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
        qs_hooks::tnx_h8_load_x16<bfloat>(ptr, x0_f, x1_f, x2_f, x3_f);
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
        qs_hooks::tnx_h8_load_x16<bfloat>(x_base + (size_t)m * (size_t)K, x0_f, x1_f, x2_f, x3_f);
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

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
// Unified policy adapters for Package E STEP 2 / Multi3 to execute the exact same GEMV loops as served.
template <typename XT, bool kMulti3>
struct qs_gemv_ext_act {
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device XT* x_src_for(QS_CONST_REF(Bindings) b, int n_safe) {
        if constexpr (kMulti3) {
            const int n0_split = int(tnx_fc_n8g_n0);
            const int n01_split = int(tnx_fc_n8g_n01);
            return (n_safe < n0_split)
                ? reinterpret_cast<const device XT*>(b.qs__op_x0)
                : ((n_safe < n01_split)
                    ? reinterpret_cast<const device XT*>(b.qs__op_x1)
                    : reinterpret_cast<const device XT*>(b.qs__op_x2));
        } else {
            (void)n_safe;
            return reinterpret_cast<const device XT*>(b.qs__op_x_rot);
        }
    }
};

struct qs_gemv_ext_weight {
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_gemv_16(QS_CONST_REF(Bindings) b, int n_safe, int k_offset, int K) {
        return *reinterpret_cast<const device uint4*>(b.qs__op_wq + size_t(n_safe) * size_t(K) + size_t(k_offset));
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_gemv_scale(QS_CONST_REF(Bindings) b, int n_safe, int blk_idx, int N) {
        return (tnx_fc_n8g_row != 0u) ? 1.0f : float(b.qs__op_ws[size_t(blk_idx) * size_t(N) + size_t(n_safe)]);
    }
};

struct qs_gemv_ext_fold {
    static QS_DEVICE QS_FORCEINLINE float fold_gemv(float acc, float d, float ws) {
        return (tnx_fc_n8g_row != 0u) ? (acc + d) : metal::fma(d, ws, acc);
    }
};

template <typename OutT>
struct qs_gemv_ext_store {
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_gemv_elem(QS_CONST_REF(Bindings) b, int m, int n_row, int N, float val) {
        const float out_v = (tnx_fc_n8g_row != 0u) ? (val * float(b.qs__op_ws[n_row])) : val;
        reinterpret_cast<device OutT*>(b.qs__op_y)[size_t(m) * size_t(N) + size_t(n_row)] = OutT(out_v);
    }
};

/// Zero-alloca scalar SSA accumulator for served BM <= 6 (`kUseSsa == true`).
template <int kMaxM>
struct qs_gemv_ssa_bank {
    float v0, v1, v2, v3, v4, v5;
    QS_DEVICE QS_FORCEINLINE void zero(int) {
        v0 = 0.0f;
        if constexpr (kMaxM >= 2) v1 = 0.0f;
        if constexpr (kMaxM >= 3) v2 = 0.0f;
        if constexpr (kMaxM >= 4) v3 = 0.0f;
        if constexpr (kMaxM >= 5) v4 = 0.0f;
        if constexpr (kMaxM >= 6) v5 = 0.0f;
    }
    template <typename Fn>
    QS_DEVICE QS_FORCEINLINE void for_each(int, Fn fn) {
        fn(0, v0);
        if constexpr (kMaxM >= 2) fn(1, v1);
        if constexpr (kMaxM >= 3) fn(2, v2);
        if constexpr (kMaxM >= 4) fn(3, v3);
        if constexpr (kMaxM >= 5) fn(4, v4);
        if constexpr (kMaxM >= 6) fn(5, v5);
    }
};

/// Non-owning view over a caller-owned `float acc[kMaxM]` so multi-branch FC dispatch shares one `[kMaxM x float]` alloca.
template <int kMaxM>
struct qs_gemv_arr_view {
    thread float* arr;
    QS_DEVICE QS_FORCEINLINE void zero(int M) {
        for (int m = 0; m < M; ++m) arr[m] = 0.0f;
    }
    template <typename Fn>
    QS_DEVICE QS_FORCEINLINE void for_each(int M, Fn fn) {
        for (int m = 0; m < M; ++m) fn(m, arr[m]);
    }
};
#endif

struct NaxInt8GemvCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 0u;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    /// Single unified RPT=2 interleaved-prefetch GEMV body (served `fast1` + ext `fast == 1`).
    template <
        bool kIsExt, typename XT, int kMaxM, int FG,
        typename AccBank, typename WeightLoader, typename KFold, typename Store, typename Bindings
    >
    static QS_DEVICE QS_FORCEINLINE void run_rpt2_body(
        QS_CONST_REF(Bindings) b,
        const device XT* x_rot,
        thread AccBank& acc0,
        thread AccBank& acc1,
        int M, int N, int K, int NSG,
        uint tgid_x, uint sgi, uint lane
    ) {
        constexpr int LPR = FG / 16;
        constexpr int BASE_ROWS_SG = 32 / LPR;
        constexpr int ROWS_SG = BASE_ROWS_SG * 2;
        const int nb = K / FG;
        const int row_in_sg = int(lane) / LPR;
        const int lk = int(lane) & (LPR - 1);
        const int n_tg = int(tgid_x) * (NSG * ROWS_SG);
        const int n_row0 = n_tg + int(sgi) * ROWS_SG + row_in_sg;
        const int n_row1 = n_row0 + BASE_ROWS_SG;
        const bool live0 = (n_row0 < N);
        const bool live1 = (n_row1 < N);
        const int n_safe0 = metal::min(n_row0, N - 1);
        const int n_safe1 = metal::min(n_row1, N - 1);

        acc0.zero(M);
        acc1.zero(M);

        if (nb > 0) {
            const int k_init = lk * 16;
            uint4 w4_c0 = WeightLoader::load_gemv_16(b, n_safe0, k_init, K);
            uint4 w4_c1 = WeightLoader::load_gemv_16(b, n_safe1, k_init, K);
            float ws_c0 = WeightLoader::load_gemv_scale(b, n_safe0, 0, N);
            float ws_c1 = WeightLoader::load_gemv_scale(b, n_safe1, 0, N);

            for (int blk = 0; blk < nb; ++blk) {
                uint4 w4_n0 = uint4(0u), w4_n1 = uint4(0u);
                float ws_n0 = 0.0f, ws_n1 = 0.0f;
                if (blk + 1 < nb) {
                    const int k_nxt = (blk + 1) * FG + k_init;
                    w4_n0 = WeightLoader::load_gemv_16(b, n_safe0, k_nxt, K);
                    w4_n1 = WeightLoader::load_gemv_16(b, n_safe1, k_nxt, K);
                    ws_n0 = WeightLoader::load_gemv_scale(b, n_safe0, blk + 1, N);
                    ws_n1 = WeightLoader::load_gemv_scale(b, n_safe1, blk + 1, N);
                }
                const int k = blk * FG + k_init;
                if constexpr (kMaxM == 1) {
                    float4 x0, x1, x2, x3;
                    qs_hooks::tnx_h8_load_x16<XT>(x_rot + k, x0, x1, x2, x3);
                    {
                        const float d = metal::dot(x0, float4(as_type<char4>(w4_c0.x))) +
                                        metal::dot(x1, float4(as_type<char4>(w4_c0.y))) +
                                        metal::dot(x2, float4(as_type<char4>(w4_c0.z))) +
                                        metal::dot(x3, float4(as_type<char4>(w4_c0.w)));
                        acc0.for_each(1, [&](int, thread float& a) __attribute__((always_inline)) { a = KFold::fold_gemv(a, d, ws_c0); });
                    }
                    {
                        const float d = metal::dot(x0, float4(as_type<char4>(w4_c1.x))) +
                                        metal::dot(x1, float4(as_type<char4>(w4_c1.y))) +
                                        metal::dot(x2, float4(as_type<char4>(w4_c1.z))) +
                                        metal::dot(x3, float4(as_type<char4>(w4_c1.w)));
                        acc1.for_each(1, [&](int, thread float& a) __attribute__((always_inline)) { a = KFold::fold_gemv(a, d, ws_c1); });
                    }
                } else {
                    const device XT* x_base = x_rot + size_t(k);
                    const float4 w0_0 = float4(as_type<char4>(w4_c0.x)), w0_1 = float4(as_type<char4>(w4_c0.y));
                    const float4 w0_2 = float4(as_type<char4>(w4_c0.z)), w0_3 = float4(as_type<char4>(w4_c0.w));
                    acc0.for_each(M, [&](int m, thread float& a) __attribute__((always_inline)) {
                        float4 x0, x1, x2, x3;
                        qs_hooks::tnx_h8_load_x16<XT>(x_base + size_t(m) * size_t(K), x0, x1, x2, x3);
                        const float d = metal::dot(x0, w0_0) + metal::dot(x1, w0_1) + metal::dot(x2, w0_2) + metal::dot(x3, w0_3);
                        a = KFold::fold_gemv(a, d, ws_c0);
                    });
                    const float4 w1_0 = float4(as_type<char4>(w4_c1.x)), w1_1 = float4(as_type<char4>(w4_c1.y));
                    const float4 w1_2 = float4(as_type<char4>(w4_c1.z)), w1_3 = float4(as_type<char4>(w4_c1.w));
                    acc1.for_each(M, [&](int m, thread float& a) __attribute__((always_inline)) {
                        float4 x0, x1, x2, x3;
                        qs_hooks::tnx_h8_load_x16<XT>(x_base + size_t(m) * size_t(K), x0, x1, x2, x3);
                        const float d = metal::dot(x0, w1_0) + metal::dot(x1, w1_1) + metal::dot(x2, w1_2) + metal::dot(x3, w1_3);
                        a = KFold::fold_gemv(a, d, ws_c1);
                    });
                }
                w4_c0 = w4_n0; w4_c1 = w4_n1;
                ws_c0 = ws_n0; ws_c1 = ws_n1;
            }
        }

        acc0.for_each(M, [&](int, thread float& a) __attribute__((always_inline)) {
#pragma clang loop unroll(full)
            for (ushort off = 1u; off < ushort(LPR); off <<= 1u) a += metal::simd_shuffle_xor(a, off);
        });
        acc1.for_each(M, [&](int, thread float& a) __attribute__((always_inline)) {
#pragma clang loop unroll(full)
            for (ushort off = 1u; off < ushort(LPR); off <<= 1u) a += metal::simd_shuffle_xor(a, off);
        });

        if (lk == 0) {
            if (live0) acc0.for_each(M, [&](int m, thread float& a) __attribute__((always_inline)) { Store::store_gemv_elem(b, m, n_row0, N, a); });
            if (live1) acc1.for_each(M, [&](int m, thread float& a) __attribute__((always_inline)) { Store::store_gemv_elem(b, m, n_row1, N, a); });
        }
    }

    /// Single unified RPT=1 GEMV body (`PAIR` lookahead + plain loop, shared by served & ext/Multi3).
    template <
        bool kIsExt, typename XT, int kMaxM, int FG, bool kUseSsa, bool kPairStatic,
        typename AccBank, typename WeightLoader, typename KFold, typename Store, typename Bindings
    >
    static QS_DEVICE QS_FORCEINLINE void run_rpt1_body(
        QS_CONST_REF(Bindings) b,
        const device XT* x_src,
        thread AccBank& acc,
        int M, int N, int K, int NSG,
        bool use_pair,
        uint tgid_x, uint sgi, uint lane
    ) {
        constexpr int LPR = FG / 16;
        constexpr int ROWS_SG = 32 / LPR;
        const int nb = K / FG;
        const int row_in_sg = int(lane) / LPR;
        const int lk = int(lane) & (LPR - 1);
        const int n_row = int(tgid_x) * (NSG * ROWS_SG) + int(sgi) * ROWS_SG + row_in_sg;
        const bool live_n = (n_row < N);
        const int n_safe = metal::min(n_row, N - 1);

        acc.zero(M);

        auto accum_blk = [&](int k_off, uint4 w4, float ws) __attribute__((always_inline)) {
            const float4 w0 = float4(as_type<char4>(w4.x));
            const float4 w1 = float4(as_type<char4>(w4.y));
            const float4 w2 = float4(as_type<char4>(w4.z));
            const float4 w3 = float4(as_type<char4>(w4.w));
            const device XT* x_base = x_src + size_t(k_off);
            if constexpr (!kIsExt && !kUseSsa) {
#pragma clang loop unroll(full)
                for (int m = 0; m < kMaxM; ++m) {
                    float4 x0, x1, x2, x3;
                    qs_hooks::tnx_h8_load_x16<XT>(x_base + size_t(m) * size_t(K), x0, x1, x2, x3);
                    const float d = metal::dot(x0, w0) + metal::dot(x1, w1) + metal::dot(x2, w2) + metal::dot(x3, w3);
                    acc.arr[m] = KFold::fold_gemv(acc.arr[m], d, ws);
                }
            } else {
                acc.for_each(M, [&](int m, thread float& a) __attribute__((always_inline)) {
                    float4 x0, x1, x2, x3;
                    qs_hooks::tnx_h8_load_x16<XT>(x_base + size_t(m) * size_t(K), x0, x1, x2, x3);
                    const float d = metal::dot(x0, w0) + metal::dot(x1, w1) + metal::dot(x2, w2) + metal::dot(x3, w3);
                    a = KFold::fold_gemv(a, d, ws);
                });
            }
        };

        if (kPairStatic || (kIsExt && use_pair)) {
            if (nb > 0) {
                uint4 w4_c0 = WeightLoader::load_gemv_16(b, n_safe, lk * 16, K);
                float ws_c0 = WeightLoader::load_gemv_scale(b, n_safe, 0, N);
                uint4 w4_c1 = uint4(0u);
                float ws_c1 = 0.0f;
                if (1 < nb) {
                    w4_c1 = WeightLoader::load_gemv_16(b, n_safe, FG + lk * 16, K);
                    ws_c1 = WeightLoader::load_gemv_scale(b, n_safe, 1, N);
                }
                for (int blk = 0; blk < nb; blk += 2) {
                    uint4 w4_n0 = uint4(0u), w4_n1 = uint4(0u);
                    float ws_n0 = 0.0f, ws_n1 = 0.0f;
                    if (blk + 2 < nb) {
                        w4_n0 = WeightLoader::load_gemv_16(b, n_safe, (blk + 2) * FG + lk * 16, K);
                        ws_n0 = WeightLoader::load_gemv_scale(b, n_safe, blk + 2, N);
                    }
                    if (blk + 3 < nb) {
                        w4_n1 = WeightLoader::load_gemv_16(b, n_safe, (blk + 3) * FG + lk * 16, K);
                        ws_n1 = WeightLoader::load_gemv_scale(b, n_safe, blk + 3, N);
                    }
                    accum_blk(blk * FG + lk * 16, w4_c0, ws_c0);
                    if (blk + 1 < nb) {
                        accum_blk((blk + 1) * FG + lk * 16, w4_c1, ws_c1);
                    }
                    w4_c0 = w4_n0; w4_c1 = w4_n1;
                    ws_c0 = ws_n0; ws_c1 = ws_n1;
                }
            }
        } else {
            for (int blk = 0; blk < nb; ++blk) {
                const int k = blk * FG + lk * 16;
                const uint4 w4 = WeightLoader::load_gemv_16(b, n_safe, k, K);
                const float ws = WeightLoader::load_gemv_scale(b, n_safe, blk, N);
                accum_blk(k, w4, ws);
            }
        }

        if constexpr (!kIsExt && !kUseSsa) {
#pragma clang loop unroll(full)
            for (int m = 0; m < kMaxM; ++m) {
                float v = acc.arr[m];
#pragma clang loop unroll(full)
                for (ushort off = 1u; off < ushort(LPR); off <<= 1u) v += metal::simd_shuffle_xor(v, off);
                acc.arr[m] = v;
            }
            if (lk == 0 && live_n) {
#pragma clang loop unroll(full)
                for (int m = 0; m < kMaxM; ++m) Store::store_gemv_elem(b, m, n_row, N, acc.arr[m]);
            }
        } else {
            acc.for_each(M, [&](int, thread float& a) __attribute__((always_inline)) {
#pragma clang loop unroll(full)
                for (ushort off = 1u; off < ushort(LPR); off <<= 1u) a += metal::simd_shuffle_xor(a, off);
            });
            if (lk == 0 && live_n) {
                acc.for_each(M, [&](int m, thread float& a) __attribute__((always_inline)) { Store::store_gemv_elem(b, m, n_row, N, a); });
            }
        }
    }

    template <typename XT, typename OutT, int kMaxM, bool kMulti3, int B_BLK, typename AccBank, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void dispatch_ext_bblk(
        QS_CONST_REF(Bindings) b,
        thread AccBank& acc0,
        thread AccBank& acc1,
        uint tgid_x, uint sgi, uint lane
    ) {
        const int N = int(tnx_fc_n8g_n);
        const int K = int(tnx_fc_n8g_k);
        const int M = (kMaxM == 1) ? 1 : metal::min(int(tnx_fc_n8g_m), kMaxM);
        const int NSG = int(tnx_fc_n8g_nsg);
        const uint fast = kMulti3 ? 0u : tnx_fc_n8g_fast;
        if constexpr (!kMulti3) {
            if (fast == 1u) {
                const device XT* x_rot = reinterpret_cast<const device XT*>(b.qs__op_x_rot);
                run_rpt2_body<true, XT, kMaxM, B_BLK, AccBank, qs_gemv_ext_weight, qs_gemv_ext_fold, qs_gemv_ext_store<OutT>>(
                    b, x_rot, acc0, acc1, M, N, K, NSG, tgid_x, sgi, lane);
                return;
            }
        }
        constexpr int LPR = B_BLK / 16;
        constexpr int ROWS_SG = 32 / LPR;
        const int n_row = int(tgid_x) * (NSG * ROWS_SG) + int(sgi) * ROWS_SG + (int(lane) / LPR);
        const int n_safe = metal::min(n_row, N - 1);
        const device XT* x_src = qs_gemv_ext_act<XT, kMulti3>::x_src_for(b, n_safe);
        run_rpt1_body<true, XT, kMaxM, B_BLK, (kMaxM == 1), false, AccBank, qs_gemv_ext_weight, qs_gemv_ext_fold, qs_gemv_ext_store<OutT>>(
            b, x_src, acc0, M, N, K, NSG, (!kMulti3 && fast == 2u), tgid_x, sgi, lane);
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        const uint tgid_x = uint(QS_BLOCK_IDX_X());
        const uint sgi = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());

        if constexpr (qs_i8_gemv_is_ext<Binding>::value) {
            typedef typename Binding::store_t::OutT OutT;
            constexpr int kXDt = Binding::in_t::kXDtCode;
            constexpr int kMaxM = Binding::in_t::kMaxM;
            constexpr bool kMulti3 = Binding::in_t::kMulti3;
            auto go_ext = [&](thread auto& a0, thread auto& a1) __attribute__((always_inline)) {
                if constexpr (kXDt == 0) {
                    if (tnx_fc_n8g_bblk == 64u) dispatch_ext_bblk<bfloat, OutT, kMaxM, kMulti3, 64>(b, a0, a1, tgid_x, sgi, lane);
                    else if (tnx_fc_n8g_bblk == 128u) dispatch_ext_bblk<bfloat, OutT, kMaxM, kMulti3, 128>(b, a0, a1, tgid_x, sgi, lane);
                    else dispatch_ext_bblk<bfloat, OutT, kMaxM, kMulti3, 256>(b, a0, a1, tgid_x, sgi, lane);
                } else {
                    if (tnx_fc_n8g_bblk == 64u) dispatch_ext_bblk<float, OutT, kMaxM, kMulti3, 64>(b, a0, a1, tgid_x, sgi, lane);
                    else if (tnx_fc_n8g_bblk == 128u) dispatch_ext_bblk<float, OutT, kMaxM, kMulti3, 128>(b, a0, a1, tgid_x, sgi, lane);
                    else dispatch_ext_bblk<float, OutT, kMaxM, kMulti3, 256>(b, a0, a1, tgid_x, sgi, lane);
                }
            };
            if constexpr (kMaxM == 1) {
                qs_gemv_ssa_bank<1> a0, a1;
                go_ext(a0, a1);
            } else if constexpr (kMulti3) {
                float buf0[kMaxM];
                qs_gemv_arr_view<kMaxM> a0{ buf0 };
                go_ext(a0, a0);
            } else {
                float buf0[kMaxM];
                float buf1[kMaxM];
                qs_gemv_arr_view<kMaxM> a0{ buf0 };
                qs_gemv_arr_view<kMaxM> a1{ buf1 };
                go_ext(a0, a1);
            }
            (void)p;
        } else {
            typedef typename Binding::Tile T;
            typedef typename Binding::weight_t WeightLoader;
            typedef typename Binding::k_fold_t KFold;
            typedef typename qs_i8_gemv_unwrap_store<typename Binding::store_t>::type Store;

            constexpr qs_u32 BM = T::BM;
            constexpr qs_u32 FG = T::FG;
            constexpr qs_u32 NSG = T::NSG;
            constexpr qs_u32 RPT = T::RPT;
            constexpr bool PAIR = T::PAIR;
            constexpr qs_u32 LPR = FG / 16u;
            constexpr qs_u32 ROWS_SG = (32u / LPR) * RPT;
            constexpr qs_u32 BN = NSG * ROWS_SG;

            QS_STATIC_ASSERT(NSG == 4u, "NaxInt8GemvCore requires NSG == 4");
            QS_STATIC_ASSERT(RPT == 1u || RPT == 2u, "NaxInt8GemvCore requires RPT in {1, 2}");
            QS_STATIC_ASSERT(BM >= 1u && BM <= 12u, "NaxInt8GemvCore requires BM in 1..12");
            QS_STATIC_ASSERT(!PAIR || (BM == 1u && RPT == 1u), "NaxInt8GemvCore PAIR path requires BM == 1 and RPT == 1");
            QS_STATIC_ASSERT(RPT == 1u || BM <= 6u, "NaxInt8GemvCore RPT == 2 path requires BM in 1..6");
            QS_STATIC_ASSERT(FG == 256u, "NaxInt8GemvCore requires FG == 256");
            QS_STATIC_ASSERT(WeightLoader::k_quantum == FG, "NaxInt8GemvCore requires WeightLoader::k_quantum == FG");
            QS_STATIC_ASSERT(T::BN == BN, "NaxInt8GemvCore requires Tile::BN == NSG * (32 / (FG / 16)) * RPT");

            const int N = (int)p.qs__op_n_dim;
            const int K = (int)p.qs__op_k_dim;
            const device bfloat* x_rot = reinterpret_cast<const device bfloat*>(b.qs__op_x_in);
            if constexpr (RPT == 2u) {
                qs_gemv_ssa_bank<(int)BM> a0, a1;
                run_rpt2_body<false, bfloat, (int)BM, (int)FG, qs_gemv_ssa_bank<(int)BM>, WeightLoader, KFold, Store>(
                    b, x_rot, a0, a1, (int)BM, N, K, (int)NSG, tgid_x, sgi, lane);
            } else if constexpr (BM <= 4u) {
                qs_gemv_ssa_bank<(int)BM> a0;
                run_rpt1_body<false, bfloat, (int)BM, (int)FG, true, PAIR, qs_gemv_ssa_bank<(int)BM>, WeightLoader, KFold, Store>(
                    b, x_rot, a0, (int)BM, N, K, (int)NSG, PAIR, tgid_x, sgi, lane);
            } else {
                float buf0[(int)BM];
                qs_gemv_arr_view<(int)BM> a0{ buf0 };
                run_rpt1_body<false, bfloat, (int)BM, (int)FG, false, PAIR, qs_gemv_arr_view<(int)BM>, WeightLoader, KFold, Store>(
                    b, x_rot, a0, (int)BM, N, K, (int)NSG, PAIR, tgid_x, sgi, lane);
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
