// SPDX-License-Identifier: Apache-2.0
// Shared Package E function constants (`205..224`), single-owner HINT8 16-element dot helper,
// and dtype store/round helpers for `groups/nax_int8/`.
// Disjoint from `quant` FCs (`0..5`), `dense_int8` FCs (`100..111`), and `nax_int8_moe_core` FCs (`200..204`).

#ifndef QS_NAX_INT8_PKG_E_COMMON_QKH_HPP
#define QS_NAX_INT8_PKG_E_COMMON_QKH_HPP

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
// LM-head FCs (217..225)
constant uint tnx_fc_lmh_vocab [[function_constant(217)]];
constant uint tnx_fc_lmh_num_tgs [[function_constant(218)]];
constant uint tnx_fc_lmh_shards [[function_constant(219)]];
constant uint tnx_fc_lmh_topk [[function_constant(220)]];
constant uint tnx_fc_lmh_topk_p1 [[function_constant(221)]];
constant uint tnx_fc_lmh_has_mask [[function_constant(222)]];
constant uint tnx_fc_lmh_out_dt [[function_constant(223)]];   // 0=bf16, 1=f16, 2=f32
constant uint tnx_fc_lmh_rerank_k [[function_constant(224)]]; // 16 or 32
constant uint tnx_fc_lmh_topk1 [[function_constant(225)]];    // 1 if TOP_K_P1==1 && !NEED_LSE
#endif

namespace qs_hooks {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Single-owner HINT8 16-element vector load + int8 dot helper shared across `NaxInt8GemvCore`,
/// `Hint8BlockArgmaxCore` (STEP 6), and `Q2Top32RerankBlkCore` (STEP 17).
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

/// Exact v1 intermediate logit dtype rounding (`float(TY(val))`) + optional softcap (`softcap > 0`).
static QS_DEVICE QS_FORCEINLINE float tnx_lmh_round_cap(
    float val,
    uint out_dt_code,
    uint softcap_bits,
    uint inv_softcap_bits
) {
    float raw_v;
    if (out_dt_code == 0u) {
        raw_v = float(bfloat(val));
    } else if (out_dt_code == 1u) {
        raw_v = float(half(val));
    } else {
        raw_v = val;
    }
    if (softcap_bits != 0u) {
        const float softcap = as_type<float>(softcap_bits);
        const float inv_softcap = as_type<float>(inv_softcap_bits);
        return softcap * metal::precise::tanh(raw_v * inv_softcap);
    }
    return raw_v;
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

struct H8GemvExtStoreF16 {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    typedef half OutT;
#endif
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(float v, QS_CONST_REF(CtxT) ctx) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        const qs_f16 o = { as_type<ushort>(half(v)) };
#else
        const qs_f16 o = { 0u };
        (void)v;
#endif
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

#endif // QS_NAX_INT8_PKG_E_COMMON_QKH_HPP
