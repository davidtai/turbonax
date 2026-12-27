// SPDX-License-Identifier: Apache-2.0
// Shared Metal 4.0 function constants (`217..227`), hardware simdgroup reduction helpers,
// single-owner Q2 decode / online LSE merge helpers, and `#131`-compliant finite predicates
// for Package E F5b (`groups/nax_int8/` Q2-G64 LM Head: STEP 15 & STEP 17).
//
// Disjoint from `quant` (`0..5`), `dense_int8` (`100..111`), `nax_int8_moe_core` (`200..204`),
// and `nax_int8_f5a_common` (`205..216`).

#ifndef QS_NAX_INT8_F5B_COMMON_QKH_HPP
#define QS_NAX_INT8_F5B_COMMON_QKH_HPP

#include "nax_int8/nax_int8_f5a_common.qkh.hpp"

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>

constant uint tnx_fc_lmh_vocab       [[function_constant(217)]];
constant uint tnx_fc_lmh_num_tgs     [[function_constant(218)]];
constant uint tnx_fc_lmh_has_mask    [[function_constant(220)]];
constant uint tnx_fc_lmh_out_dt      [[function_constant(221)]]; // 0=bf16, 1=f16, 2=f32
constant uint tnx_fc_lmh_topk        [[function_constant(222)]];
constant uint tnx_fc_lmh_topk_p1     [[function_constant(223)]];
constant uint tnx_fc_lmh_topk1       [[function_constant(224)]];
constant uint tnx_fc_lmh_has_softcap [[function_constant(226)]]; // 0=none (eliminates tanh), 1=softcap
#endif

namespace qs_hooks {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
static QS_DEVICE QS_FORCEINLINE int tnx_lmh_imin(int a, int b) { return (a < b) ? a : b; }
static QS_DEVICE QS_FORCEINLINE int tnx_lmh_imax(int a, int b) { return (a > b) ? a : b; }
static QS_DEVICE QS_FORCEINLINE int tnx_lmh_imin_v1(int a, int b) { return metal::min(a, b); }
static QS_DEVICE QS_FORCEINLINE int tnx_lmh_imax_v1(int a, int b) { return metal::max(a, b); }
static QS_DEVICE QS_FORCEINLINE bool tnx_lmh_isfinite(float x) {
    return (as_type<uint>(x) & 0x7f800000u) != 0x7f800000u;
}
/// Hardware NaN-propagating 32-lane f32 max (`qs_nonfinite.h`, exact `3fe8db09` form).
static QS_DEVICE QS_FORCEINLINE float tnx_lmh_simd_fmax(float v) {
    return qs_simd_max_nan_f32(v);
}
/// Hardware 32-lane f32 max on values pre-filtered by `tnx_lmh_isfinite` and guarded by `#131`
/// `row_nf` poison (used only by the verbatim-v1 `Q2G64NaxSmallMLseCore`).
static QS_DEVICE QS_FORCEINLINE float tnx_lmh_simd_fmax_v1(float v) {
    return metal::simd_max(v);
}
/// Hardware 32-lane unsigned integer min (indices/lanes only — never float logits).
static QS_DEVICE QS_FORCEINLINE uint tnx_lmh_simd_umin(uint v) {
    return metal::simd_min(v);
}

/// Single-owner online LogSumExp merge used by STEP 15 NAX and SIMT GEMV.
static QS_DEVICE QS_FORCEINLINE void tnx_lmh_lse_merge(
    thread float& acc_m,
    thread float& acc_s,
    float bm,
    float bs
) {
    using namespace metal;
    if (acc_m == -INFINITY) {
        acc_m = bm;
        acc_s = bs;
    } else if (bm > acc_m) {
        acc_s = acc_s * exp(acc_m - bm) + bs;
        acc_m = bm;
    } else {
        acc_s += bs * exp(bm - acc_m);
    }
}

/// Single-owner 16-weight 2-bit unpack into 4 `half4` vectors (used by STEP 15 NAX and SIMT GEMV).
static QS_DEVICE QS_FORCEINLINE void tnx_q2_decode16(
    uint uv,
    thread half4& h0,
    thread half4& h1,
    thread half4& h2,
    thread half4& h3
) {
    using namespace metal;
    const ushort4 q2_mask_h = ushort4(0x6400u);
    const half4 q2_bias_h = half4(1024.0h);
    const ushort4 a0 = ushort4(uv, uv >> 2, uv >> 4, uv >> 6) & ushort4(3u);
    const ushort4 a1 = ushort4(uv >> 8, uv >> 10, uv >> 12, uv >> 14) & ushort4(3u);
    const ushort4 a2 = ushort4(uv >> 16, uv >> 18, uv >> 20, uv >> 22) & ushort4(3u);
    const ushort4 a3 = ushort4(uv >> 24, uv >> 26, uv >> 28, uv >> 30) & ushort4(3u);
    h0 = as_type<half4>(a0 | q2_mask_h) - q2_bias_h;
    h1 = as_type<half4>(a1 | q2_mask_h) - q2_bias_h;
    h2 = as_type<half4>(a2 | q2_mask_h) - q2_bias_h;
    h3 = as_type<half4>(a3 | q2_mask_h) - q2_bias_h;
}

/// Exact v1 LM-head dtype rounding + FC-gated FP32 logit softcapping (`out_dt_code`: 0=bf16, 1=f16, 2=f32).
/// When `has_softcap == false` (FC 226 == 0), `metal::precise::tanh` is dead-code-eliminated.
static QS_DEVICE QS_FORCEINLINE float tnx_lmh_round_cap(
    float raw_acc,
    uint out_dt_code,
    bool has_softcap,
    uint cap_bits,
    uint inv_cap_bits
) {
    float v;
    if (out_dt_code == 0u) v = float(bfloat(raw_acc));
    else if (out_dt_code == 1u) v = float(half(raw_acc));
    else v = raw_acc;
    if (has_softcap) {
        const float cap = as_type<float>(cap_bits);
        const float inv_cap = as_type<float>(inv_cap_bits);
        return cap * metal::precise::tanh(v * inv_cap);
    }
    return v;
}
#endif

} // namespace qs_hooks

#endif // QS_NAX_INT8_F5B_COMMON_QKH_HPP
