// SPDX-License-Identifier: Apache-2.0
// Shared F5a function constants (`205..216`), single-owner HINT8 16-element vector load/dot helper,
// shared accumulator banks (`qs_gemv_ssa_bank`, `qs_gemv_static_arr_bank`, `qs_gemv_arr_view`),
// and caller-backed store hooks (`H8GemvExtStoreBf16`, `H8GemvExtStoreF32`) for `groups/nax_int8/`.
// Disjoint from `quant` FCs (`0..5`), `dense_int8` FCs (`100..111`), and `nax_int8_moe_core` FCs (`200..204`).

#ifndef QS_NAX_INT8_F5A_COMMON_QKH_HPP
#define QS_NAX_INT8_F5A_COMMON_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>

constant uint tnx_fc_n8g_n [[function_constant(205)]];
constant uint tnx_fc_n8g_k [[function_constant(206)]];
constant uint tnx_fc_n8g_m [[function_constant(207)]];
constant uint tnx_fc_n8g_bblk [[function_constant(208)]];
constant uint tnx_fc_n8g_row [[function_constant(209)]];
constant uint tnx_fc_n8g_nsg [[function_constant(210)]];
constant uint tnx_fc_n8g_fast [[function_constant(211)]];
constant uint tnx_fc_n8g_n0 [[function_constant(212)]];
constant uint tnx_fc_n8g_n01 [[function_constant(213)]];
constant uint tnx_fc_n8g_invb [[function_constant(214)]];
constant uint tnx_fc_n8g_stage_x [[function_constant(215)]];
constant uint tnx_fc_n8g_sum64 [[function_constant(216)]];
#endif

namespace qs_hooks {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Single-owner HINT8 16-element vector load helper shared across `NaxInt8GemvCore` and LM-head cores.
template <typename XT>
static QS_DEVICE QS_FORCEINLINE void tnx_h8_load_x16(
    const device XT* ptr,
    thread float4& x0,
    thread float4& x1,
    thread float4& x2,
    thread float4& x3
) {
    if constexpr (sizeof(XT) == 2) {
        const device uint4* xu = reinterpret_cast<const device uint4*>(ptr);
        const uint4 u0 = xu[0];
        const uint4 u1 = xu[1];
        x0 = float4(as_type<metal::vec<XT, 4>>(u0.xy));
        x1 = float4(as_type<metal::vec<XT, 4>>(u0.zw));
        x2 = float4(as_type<metal::vec<XT, 4>>(u1.xy));
        x3 = float4(as_type<metal::vec<XT, 4>>(u1.zw));
    } else {
        const device metal::vec<XT, 4>* xf = reinterpret_cast<const device metal::vec<XT, 4>*>(ptr);
        x0 = float4(xf[0]);
        x1 = float4(xf[1]);
        x2 = float4(xf[2]);
        x3 = float4(xf[3]);
    }
}

template <typename XT>
static QS_DEVICE QS_FORCEINLINE float tnx_h8_dot_x16_w4(const device XT* ptr, uint4 w4) {
    float4 x0, x1, x2, x3;
    tnx_h8_load_x16<XT>(ptr, x0, x1, x2, x3);
    const float4 w0 = float4(as_type<char4>(w4.x));
    const float4 w1 = float4(as_type<char4>(w4.y));
    const float4 w2 = float4(as_type<char4>(w4.z));
    const float4 w3 = float4(as_type<char4>(w4.w));
    return metal::dot(x0, w0) + metal::dot(x1, w1) + metal::dot(x2, w2) + metal::dot(x3, w3);
}
#endif

struct H8GemvExtStoreBf16 {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    typedef bfloat OutT;
#endif
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 o = qs_f32_to_bf16_rne(v);
        ctx.qs__op_y[ctx.col_idx] = o;
        return o;
    }
};

struct H8GemvExtStoreF32 {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    typedef float OutT;
#endif
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y[ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Zero-alloca scalar SSA accumulator bank for served `BM <= 6` and ext `kMaxM == 1`.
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

/// Statically unrolled fixed-size array bank for served `BM` tiles (`NaxInt8GemvCore` `BM=5..12`,
/// `NaxInt8GenericGemvCore` `BM=1..8`), eliminating duplicate `if constexpr (!kIsExt)` loops.
template <int kMaxM>
struct qs_gemv_static_arr_bank {
    float arr[kMaxM];
    QS_DEVICE QS_FORCEINLINE void zero(int) {
#pragma clang loop unroll(full)
        for (int m = 0; m < kMaxM; ++m) arr[m] = 0.0f;
    }
    template <typename Fn>
    QS_DEVICE QS_FORCEINLINE void for_each(int, Fn fn) {
#pragma clang loop unroll(full)
        for (int m = 0; m < kMaxM; ++m) fn(m, arr[m]);
    }
};

/// Non-owning dynamic-M view over a caller-owned `float buf[kMaxM]` so multi-branch FC dispatch
/// shares one `[kMaxM x float]` alloca across `B_BLK in {64, 128, 256}` branches.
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

} // namespace qs_cores

#endif // QS_NAX_INT8_F5A_COMMON_QKH_HPP
