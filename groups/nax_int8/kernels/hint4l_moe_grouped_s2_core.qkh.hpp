// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Grouped HINT4L-G16 MoE Stage-2 Reuse-2 GEMV Core (`L10`, `M >= 4`).
//
// Exact 0-ULP port of `hint4l_moe_s2_reuse2` (`HINT4_MOE_MODE == 17`, `HINT4_N_LUT == 16`,
// `GROUP_SIZE == 16`, `H4_S2_REUSE == 2`, `K == 512`, `N == 2048`, `K_TOP == 8`,
// `IS_STAGE1 == 0`, `APPLY_SCORE == 1`, `S2_ITERS == 2`, `H4_S2_OUT_SORTED == 0`,
// `H4_S2_SORTED_X == 0`, `H4_CNT1_FAST == 0`):
//   Covers `L10` (19,000 served calls across `M=4..12`, `max_u=32..96`).
//   Zero static SMEM, zero stack allocas, zero scalar params.
//   Grid: `(1, 64, max_u)` threadgroups, Threadgroup: `(32, 8, 1)` (8 SGs/TG).

#ifndef QS_HINT4L_MOE_GROUPED_S2_CORE_QKH_HPP
#define QS_HINT4L_MOE_GROUPED_S2_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif
#include "nax_int8/hint4v2_halfbits_decode.qkh.hpp"

#ifndef TNX_H4_DECODE_S2_K_OUT
#error "TNX_H4_DECODE_S2_K_OUT must be defined by turbonax-fusion-gen from graphs.H4_DECODE_S2_K_OUT"
#endif
#ifndef TNX_H4_DECODE_S2_INTER
#error "TNX_H4_DECODE_S2_INTER must be defined by turbonax-fusion-gen from graphs.H4_DECODE_S2_INTER"
#endif
#ifndef TNX_H4_DECODE_S2_TOPK
#error "TNX_H4_DECODE_S2_TOPK must be defined by turbonax-fusion-gen from graphs.H4_DECODE_S2_TOPK"
#endif

static_assert(TNX_H4_DECODE_S2_INTER == 512 && TNX_H4_DECODE_S2_K_OUT == 2048 && TNX_H4_DECODE_S2_TOPK == 8,
              "Hint4lMoeGroupedS2Core expects K=512, N=2048, K_TOP=8");

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
constant float TNX_H4_GRP_S2_LUT_G16_F32[256] = {
  -36.0f, -27.0f, -21.0f, -16.0f, -12.0f,  -9.0f,  -5.0f,  -2.0f,   2.0f,   5.0f,   9.0f,  12.0f,  16.0f,  21.0f,  27.0f,  36.0f,
  -42.0f, -32.0f, -25.0f, -19.0f, -14.0f, -10.0f,  -6.0f,  -2.0f,   2.0f,   6.0f,  10.0f,  14.0f,  19.0f,  25.0f,  32.0f,  42.0f,
  -48.0f, -36.0f, -28.0f, -22.0f, -16.0f, -11.0f,  -7.0f,  -2.0f,   2.0f,   7.0f,  11.0f,  16.0f,  22.0f,  28.0f,  36.0f,  48.0f,
  -54.0f, -41.0f, -32.0f, -25.0f, -19.0f, -13.0f,  -8.0f,  -3.0f,   3.0f,   8.0f,  13.0f,  19.0f,  25.0f,  32.0f,  41.0f,  54.0f,
  -60.0f, -45.0f, -35.0f, -28.0f, -21.0f, -14.0f,  -9.0f,  -3.0f,   3.0f,   9.0f,  14.0f,  21.0f,  28.0f,  35.0f,  45.0f,  60.0f,
  -66.0f, -50.0f, -39.0f, -30.0f, -23.0f, -16.0f,  -9.0f,  -3.0f,   3.0f,   9.0f,  16.0f,  23.0f,  30.0f,  39.0f,  50.0f,  66.0f,
  -72.0f, -55.0f, -43.0f, -33.0f, -25.0f, -17.0f, -10.0f,  -3.0f,   3.0f,  10.0f,  17.0f,  25.0f,  33.0f,  43.0f,  55.0f,  72.0f,
  -78.0f, -59.0f, -46.0f, -36.0f, -27.0f, -19.0f, -11.0f,  -4.0f,   4.0f,  11.0f,  19.0f,  27.0f,  36.0f,  46.0f,  59.0f,  78.0f,
  -83.0f, -64.0f, -50.0f, -39.0f, -29.0f, -20.0f, -12.0f,  -4.0f,   4.0f,  12.0f,  20.0f,  29.0f,  39.0f,  50.0f,  64.0f,  83.0f,
  -90.0f, -68.0f, -54.0f, -42.0f, -31.0f, -22.0f, -13.0f,  -4.0f,   4.0f,  13.0f,  22.0f,  31.0f,  42.0f,  54.0f,  68.0f,  90.0f,
 -100.0f, -71.0f, -57.0f, -44.0f, -33.0f, -23.0f, -14.0f,  -5.0f,   5.0f,  14.0f,  23.0f,  33.0f,  44.0f,  57.0f,  71.0f, 100.0f,
  -94.0f, -78.0f, -61.0f, -47.0f, -35.0f, -25.0f, -15.0f,  -5.0f,   5.0f,  15.0f,  25.0f,  35.0f,  47.0f,  61.0f,  78.0f,  94.0f,
 -110.0f, -76.0f, -64.0f, -50.0f, -37.0f, -26.0f, -15.0f,  -5.0f,   5.0f,  15.0f,  26.0f,  37.0f,  50.0f,  64.0f,  76.0f, 110.0f,
 -104.0f, -84.0f, -68.0f, -53.0f, -40.0f, -28.0f, -16.0f,  -5.0f,   5.0f,  16.0f,  28.0f,  40.0f,  53.0f,  68.0f,  84.0f, 104.0f,
 -117.0f, -88.0f, -73.0f, -56.0f, -42.0f, -29.0f, -17.0f,  -6.0f,   6.0f,  17.0f,  29.0f,  42.0f,  56.0f,  73.0f,  88.0f, 117.0f,
 -127.0f, -91.0f, -75.0f, -58.0f, -44.0f, -31.0f, -18.0f,  -6.0f,   6.0f,  18.0f,  31.0f,  44.0f,  58.0f,  75.0f,  91.0f, 127.0f
};
#endif

namespace qs_hooks {

struct Hint4lGroupedS2Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_cold_offset = false;
    QS_STATIC_CONSTEXPR bool is_sorted_x = false;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 0u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 4u;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_u32 expert_u(QS_CONST_REF(Bindings) b, qs_u32 z) {
        (void)b;
        return z;
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S2_INTER + (size_t)ctx.col_idx];
    }
};

struct Hint4v2S16D16GroupedS2Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_cold_offset = false;
    QS_STATIC_CONSTEXPR bool is_sorted_x = false;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 2u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 4u;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_u32 expert_u(QS_CONST_REF(Bindings) b, qs_u32 z) {
        (void)b;
        return z;
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S2_INTER + (size_t)ctx.col_idx];
    }
};

struct Hint4lColdS2Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_cold_offset = true;
    QS_STATIC_CONSTEXPR bool is_sorted_x = true;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 0u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 4u;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_u32 expert_u(QS_CONST_REF(Bindings) b, qs_u32 z) {
        return z + b.qs__op_hot_meta[0];
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S2_INTER + (size_t)ctx.col_idx];
    }
};

struct Hint4v2S16D16ColdS2Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_cold_offset = true;
    QS_STATIC_CONSTEXPR bool is_sorted_x = true;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 2u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 4u;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_u32 expert_u(QS_CONST_REF(Bindings) b, qs_u32 z) {
        return z + b.qs__op_hot_meta[0];
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S2_INTER + (size_t)ctx.col_idx];
    }
};

struct Hint2v2G8M5ColdS2Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_cold_offset = true;
    QS_STATIC_CONSTEXPR bool is_sorted_x = true;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 2u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 2u;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_u32 expert_u(QS_CONST_REF(Bindings) b, qs_u32 z) {
        return z + b.qs__op_hot_meta[0];
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S2_INTER + (size_t)ctx.col_idx];
    }
};

struct Hint5v2S16D16ColdS2Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_cold_offset = true;
    QS_STATIC_CONSTEXPR bool is_sorted_x = true;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 2u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 5u;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_u32 expert_u(QS_CONST_REF(Bindings) b, qs_u32 z) {
        return z + b.qs__op_hot_meta[0];
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S2_INTER + (size_t)ctx.col_idx];
    }
};

struct Hint6v2S16D16ColdS2Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_cold_offset = true;
    QS_STATIC_CONSTEXPR bool is_sorted_x = true;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 2u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 6u;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_u32 expert_u(QS_CONST_REF(Bindings) b, qs_u32 z) {
        return z + b.qs__op_hot_meta[0];
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S2_INTER + (size_t)ctx.col_idx];
    }
};

struct Hint3v2S16D16ColdS2Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_cold_offset = true;
    QS_STATIC_CONSTEXPR bool is_sorted_x = true;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 2u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 3u;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_u32 expert_u(QS_CONST_REF(Bindings) b, qs_u32 z) {
        return z + b.qs__op_hot_meta[0];
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S2_INTER + (size_t)ctx.col_idx];
    }
};

struct Hint4lGroupedS2Bf16Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_out_sorted = false;
    QS_STATIC_CONSTEXPR bool is_f32_out = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S2_K_OUT + (size_t)ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_elem(QS_CONST_REF(Bindings) b, size_t idx, float v) {
        reinterpret_cast<device bfloat*>(b.qs__op_y)[idx] = bfloat(v);
    }
#endif
};

/// FP32 output store for `Hint4lMoeGroupedS2Core` (`nax_int8_hint4l_moe_s2_reuse2_f32`):
/// preserves exact FP32 per-expert products before `MoeSumTopkCore` (`ContigTopk8F32Loader`)
/// so `M=4..8` grouped S2 is 0-ULP bit-exact with `M=1..3` `Hint4lMoeDecodeS2ExactCore`.
struct Hint4lGroupedS2F32Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_out_sorted = false;
    QS_STATIC_CONSTEXPR bool is_f32_out = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S2_K_OUT + (size_t)ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_elem(QS_CONST_REF(Bindings) b, size_t idx, float v) {
        reinterpret_cast<device float*>(b.qs__op_y)[idx] = v;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_pair(QS_CONST_REF(Bindings) b, size_t idx0, float v0, float v1) {
        *reinterpret_cast<device float2*>(reinterpret_cast<device float*>(b.qs__op_y) + idx0) = float2(v0, v1);
    }
#endif
};

struct Hint4lColdS2Bf16Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_out_sorted = true;
    QS_STATIC_CONSTEXPR bool is_f32_out = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S2_K_OUT + (size_t)ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_elem(QS_CONST_REF(Bindings) b, size_t idx, float v) {
        reinterpret_cast<device bfloat*>(b.qs__op_y)[idx] = bfloat(v);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct Hint4lMoeGroupedS2Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() { return 0u; }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE void load_x16_bf16(
        const device bfloat* xp,
        thread float4& x0,
        thread float4& x1,
        thread float4& x2,
        thread float4& x3
    ) {
        const device uint4* xu = reinterpret_cast<const device uint4*>(xp);
        const uint4 u0 = xu[0];
        const uint4 u1 = xu[1];
        x0 = float4(as_type<metal::vec<bfloat, 4>>(u0.xy));
        x1 = float4(as_type<metal::vec<bfloat, 4>>(u0.zw));
        x2 = float4(as_type<metal::vec<bfloat, 4>>(u1.xy));
        x3 = float4(as_type<metal::vec<bfloat, 4>>(u1.zw));
    }

    static QS_DEVICE QS_FORCEINLINE void decode16_const_f32(
        uint2 pw,
        uint m4,
        thread float4& w0,
        thread float4& w1,
        thread float4& w2,
        thread float4& w3
    ) {
        constant float* row = TNX_H4_GRP_S2_LUT_G16_F32 + (m4 << 4);
        const uint u0 = pw.x;
        const uint u1 = pw.y;
        w0 = float4(row[u0 & 0xFu], row[(u0 >> 4) & 0xFu], row[(u0 >> 8) & 0xFu], row[(u0 >> 12) & 0xFu]);
        w1 = float4(row[(u0 >> 16) & 0xFu], row[(u0 >> 20) & 0xFu], row[(u0 >> 24) & 0xFu], row[u0 >> 28]);
        w2 = float4(row[u1 & 0xFu], row[(u1 >> 4) & 0xFu], row[(u1 >> 8) & 0xFu], row[(u1 >> 12) & 0xFu]);
        w3 = float4(row[(u1 >> 16) & 0xFu], row[(u1 >> 20) & 0xFu], row[(u1 >> 24) & 0xFu], row[u1 >> 28]);
    }

    static QS_DEVICE QS_FORCEINLINE float dot16_wregs_f32(
        float4 w0, float4 w1, float4 w2, float4 w3,
        float4 x0, float4 x1, float4 x2, float4 x3
    ) {
        const float d0 = metal::dot(w0, x0) + metal::dot(w1, x1);
        const float d1 = metal::dot(w2, x2) + metal::dot(w3, x3);
        return d0 + d1;
    }

    static QS_DEVICE QS_FORCEINLINE float dot16_const_f32_dev(
        uint2 pw, uint m4, const device bfloat* xp
    ) {
        constant float* row = TNX_H4_GRP_S2_LUT_G16_F32 + (m4 << 4);
        const uint w0 = pw.x;
        const uint w1 = pw.y;
        const device uint4* xu = reinterpret_cast<const device uint4*>(xp);
        const uint4 u0 = xu[0];
        const uint4 u1 = xu[1];
        const float4 x0 = float4(as_type<metal::vec<bfloat, 4>>(u0.xy));
        const float4 x1 = float4(as_type<metal::vec<bfloat, 4>>(u0.zw));
        const float d0 = metal::dot(float4(row[w0 & 0xFu], row[(w0 >> 4) & 0xFu], row[(w0 >> 8) & 0xFu], row[(w0 >> 12) & 0xFu]), x0)
                       + metal::dot(float4(row[(w0 >> 16) & 0xFu], row[(w0 >> 20) & 0xFu], row[(w0 >> 24) & 0xFu], row[w0 >> 28]), x1);
        const float4 x2 = float4(as_type<metal::vec<bfloat, 4>>(u1.xy));
        const float4 x3 = float4(as_type<metal::vec<bfloat, 4>>(u1.zw));
        const float d1 = metal::dot(float4(row[w1 & 0xFu], row[(w1 >> 4) & 0xFu], row[(w1 >> 8) & 0xFu], row[(w1 >> 12) & 0xFu]), x2)
                       + metal::dot(float4(row[(w1 >> 16) & 0xFu], row[(w1 >> 20) & 0xFu], row[(w1 >> 24) & 0xFu], row[w1 >> 28]), x3);
        return d0 + d1;
    }

    template <qs_u32 Fmt>
    static QS_DEVICE QS_FORCEINLINE void decode16_fmt(
        uint2 pw,
        uint sel,
        thread float4& w0,
        thread float4& w1,
        thread float4& w2,
        thread float4& w3
    ) {
        if constexpr (Fmt == 0u) {
            decode16_const_f32(pw, sel, w0, w1, w2, w3);
        } else {
            float s, d;
            ::qs_hooks::Hint4v2S16D16Params::decode_sd(sel, s, d);
            ::qs_hooks::HalfBitsDecode::decode16_scale_shift(pw, s, d, w0, w1, w2, w3);
        }
    }

    template <qs_u32 Fmt>
    static QS_DEVICE QS_FORCEINLINE float dot16_fmt_dev(
        uint2 pw, uint sel, const device bfloat* xp
    ) {
        if constexpr (Fmt == 0u) {
            return dot16_const_f32_dev(pw, sel, xp);
        } else {
            float4 w0, w1, w2, w3;
            decode16_fmt<Fmt>(pw, sel, w0, w1, w2, w3);
            float4 x0, x1, x2, x3;
            load_x16_bf16(xp, x0, x1, x2, x3);
            return dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3);
        }
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
        (void)p;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;
        constexpr int K = TNX_H4_DECODE_S2_INTER; // 512 (NB=2)
        constexpr int N = TNX_H4_DECODE_S2_K_OUT; // 2048
        constexpr int S2_ITERS = 2;

        const uint lane = uint(QS_HW_LANE_ID());
        const uint u = Loader::expert_u(b, uint(QS_BLOCK_IDX_Z()));
        if (u >= b.qs__op_num_active[0]) return;

        const int n0_base = int(QS_BLOCK_IDX_Y() * 8u + QS_HW_WARP_ID()) * (2 * S2_ITERS);
        if (n0_base >= N) return;

        const uint ex = b.qs__op_active_exp[u];
        const uint p_lo = b.qs__op_exp_off[u];
        const uint p_hi = b.qs__op_exp_off[u + 1u];

        const uint half_sg = lane >> 4;
        const uint sub16 = lane & 15u;
        const uint g = sub16 >> 3;
        const uint chunk32 = sub16 & 7u;
        const uint w_off = sub16 * 16u;
        const uint x_off = sub16 * 32u;
        const uint m_sh0 = chunk32 * 8u;
        const uint m_sh1 = m_sh0 + 4u;

        const device bfloat* X_ROT = reinterpret_cast<const device bfloat*>(b.qs__op_x_rot);
        const device bfloat* SCORES = reinterpret_cast<const device bfloat*>(b.qs__op_scores);
        const device uchar* W = b.qs__op_w;
        const device float* WS = b.qs__op_ws;
        const device uint* SORTED_PAIR = b.qs__op_sorted_pair;

        // Exact verbatim v1 `src/hint4l/moe.metal:5195-5368` (`H4_S2_REUSE == 2`):
        for (int it = 0; it < S2_ITERS; ++it) {
            const int n0 = n0_base + it * 2;
            const size_t row_my = size_t(ex) * size_t(N) + size_t(n0) + size_t(half_sg);
            uint4 pw = uint4(0u);
            if constexpr (Loader::kBits == 4u) {
                pw = *reinterpret_cast<const device uint4*>(W + row_my * 256u + w_off);
            }
            const size_t ms_idx = row_my * 2u + size_t(g);
            uint m0 = 0u, m1 = 0u;
            typedef ::qs_hooks::HalfBitsPlaneDecode<Loader::kBits != 4u ? Loader::kBits : 5u> PlaneS2;
            typename PlaneS2::Sel32 psel = PlaneS2::zero_sel32();
            if constexpr (Loader::kBits == 4u) {
                if constexpr (Loader::kHint4Format == 2u) {
                    const ushort ms16 = reinterpret_cast<const device ushort*>(b.qs__op_ms)[row_my * 16u + size_t(sub16)];
                    m0 = uint(ms16 & 0xFFu);
                    m1 = uint(ms16 >> 8u);
                } else {
                    const ulong m64 = b.qs__op_ms[ms_idx];
                    m0 = uint((m64 >> m_sh0) & 0xFul);
                    m1 = uint((m64 >> m_sh1) & 0xFul);
                }
            } else {
                psel = PlaneS2::load_sel32_cold_s2(reinterpret_cast<const device uchar*>(b.qs__op_ms), row_my, sub16);
            }
            const float ws = WS[ms_idx];

            uint p_idx = p_lo;
            if (p_hi - p_idx >= 2u) {
                float4 a, b4, c4, d4, e4, f4, g1, h4;
                if constexpr (Loader::kBits == 4u) {
                    decode16_fmt<Loader::kHint4Format>(pw.xy, m0, a, b4, c4, d4);
                    decode16_fmt<Loader::kHint4Format>(pw.zw, m1, e4, f4, g1, h4);
                } else {
                    (void)m0; (void)m1;
                    constexpr size_t W_ROW_BYTES = 2u * size_t(PlaneS2::kBlockBytes);
                    const typename PlaneS2::Pack32 pw_p = PlaneS2::load32(W + row_my * W_ROW_BYTES, g, chunk32);
                    PlaneS2::decode16_canonical(PlaneS2::sub0_of(pw_p), PlaneS2::sel0_of(psel), a, b4, c4, d4);
                    PlaneS2::decode16_canonical(PlaneS2::sub1_of(pw_p), PlaneS2::sel1_of(psel), e4, f4, g1, h4);
                }
#define H4_M17_S2R2_PAIR(P_IDX_)                                                    \
                do {                                                                \
                    const uint p_cur_ = (P_IDX_);                                   \
                    const uint id_ = Loader::is_sorted_x ? 0u : SORTED_PAIR[p_cur_]; \
                    const uint x_row_ = Loader::is_sorted_x ? p_cur_ : id_;         \
                    const device bfloat* xp_ = X_ROT + size_t(x_row_) * size_t(K) + x_off; \
                    float4 x0_, x1_, x2_, x3_;                                      \
                    load_x16_bf16(xp_, x0_, x1_, x2_, x3_);                         \
                    const float lo_ = dot16_wregs_f32(a, b4, c4, d4, x0_, x1_, x2_, x3_); \
                    load_x16_bf16(xp_ + 16u, x0_, x1_, x2_, x3_);                   \
                    const float hi_ = dot16_wregs_f32(e4, f4, g1, h4, x0_, x1_, x2_, x3_); \
                    float v_ = (lo_ + hi_) * ws;                                    \
                    v_ += simd_shuffle_xor(v_, ushort(8));                          \
                    v_ += simd_shuffle_xor(v_, ushort(4));                          \
                    v_ += simd_shuffle_xor(v_, ushort(2));                          \
                    v_ += simd_shuffle_xor(v_, ushort(1));                          \
                    if constexpr (Store::is_out_sorted) {                           \
                        const float v1_ = simd_shuffle(v_, ushort(16));             \
                        if (lane == 0u) {                                           \
                            const float sc_ = float(SCORES[SORTED_PAIR[p_cur_]]);   \
                            const float o0_ = v_ * sc_;                             \
                            const float o1_ = v1_ * sc_;                            \
                            device bfloat* Y_ = reinterpret_cast<device bfloat*>(b.qs__op_y); \
                            *reinterpret_cast<device uint*>(Y_ + size_t(p_cur_) * size_t(N) + size_t(n0)) = \
                                as_type<uint>(vec<bfloat, 2>(bfloat(o0_), bfloat(o1_))); \
                        }                                                           \
                    } else if constexpr (Store::is_f32_out) {                       \
                        const float v1_ = simd_shuffle(v_, ushort(16));             \
                        if (lane == 0u) {                                           \
                            const float sc_ = float(SCORES[id_]);                   \
                            Store::store_pair(b, size_t(id_) * size_t(N) + size_t(n0), v_ * sc_, v1_ * sc_); \
                        }                                                           \
                    } else if constexpr (Loader::kHint4Format == 2u) {              \
                        const float v1_ = simd_shuffle(v_, ushort(16));             \
                        if (lane == 0u) {                                           \
                            const float sc_ = float(SCORES[id_]);                   \
                            device bfloat* Y_ = reinterpret_cast<device bfloat*>(b.qs__op_y); \
                            *reinterpret_cast<device uint*>(Y_ + size_t(id_) * size_t(N) + size_t(n0)) = \
                                as_type<uint>(vec<bfloat, 2>(bfloat(v_ * sc_), bfloat(v1_ * sc_))); \
                        }                                                           \
                    } else {                                                        \
                        if (sub16 == 0u) {                                          \
                            v_ *= float(SCORES[id_]);                               \
                            Store::store_elem(b, size_t(id_) * size_t(N) + size_t(n0) + size_t(half_sg), v_); \
                        }                                                           \
                    }                                                               \
                } while (0)
                for (; p_idx + 4u <= p_hi; p_idx += 4u) {
#pragma clang loop unroll(full)
                    for (uint j = 0u; j < 4u; ++j) {
                        H4_M17_S2R2_PAIR(p_idx + j);
                    }
                }
                if (p_idx + 2u <= p_hi) {
                    H4_M17_S2R2_PAIR(p_idx);
                    H4_M17_S2R2_PAIR(p_idx + 1u);
                    p_idx += 2u;
                }
                if (p_idx < p_hi) {
                    H4_M17_S2R2_PAIR(p_idx);
                    p_idx += 1u;
                }
#undef H4_M17_S2R2_PAIR
            } else if (p_idx < p_hi) {
                const uint id = Loader::is_sorted_x ? 0u : SORTED_PAIR[p_idx];
                const uint x_row = Loader::is_sorted_x ? p_idx : id;
                const device bfloat* xp = X_ROT + size_t(x_row) * size_t(K) + x_off;
                float d0, d1;
                if constexpr (Loader::kBits == 4u) {
                    d0 = dot16_fmt_dev<Loader::kHint4Format>(pw.xy, m0, xp);
                    d1 = dot16_fmt_dev<Loader::kHint4Format>(pw.zw, m1, xp + 16u);
                } else {
                    (void)m0; (void)m1;
                    constexpr size_t W_ROW_BYTES = 2u * size_t(PlaneS2::kBlockBytes);
                    const typename PlaneS2::Pack32 pw_p = PlaneS2::load32(W + row_my * W_ROW_BYTES, g, chunk32);
                    float4 w0, w1, w2, w3, x0, x1, x2, x3;
                    PlaneS2::decode16_canonical(PlaneS2::sub0_of(pw_p), PlaneS2::sel0_of(psel), w0, w1, w2, w3);
                    load_x16_bf16(xp, x0, x1, x2, x3);
                    d0 = dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3);
                    PlaneS2::decode16_canonical(PlaneS2::sub1_of(pw_p), PlaneS2::sel1_of(psel), w0, w1, w2, w3);
                    load_x16_bf16(xp + 16u, x0, x1, x2, x3);
                    d1 = dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3);
                }
                float tot = (d0 + d1) * ws;
                tot += simd_shuffle_xor(tot, ushort(8));
                tot += simd_shuffle_xor(tot, ushort(4));
                tot += simd_shuffle_xor(tot, ushort(2));
                tot += simd_shuffle_xor(tot, ushort(1));
                if constexpr (Store::is_out_sorted) {
                    const float tot1 = simd_shuffle(tot, ushort(16));
                    if (lane == 0u) {
                        const float sc = float(SCORES[SORTED_PAIR[p_idx]]);
                        const float o0 = tot * sc;
                        const float o1 = tot1 * sc;
                        device bfloat* Y_ = reinterpret_cast<device bfloat*>(b.qs__op_y);
                        *reinterpret_cast<device uint*>(Y_ + size_t(p_idx) * size_t(N) + size_t(n0)) =
                            as_type<uint>(vec<bfloat, 2>(bfloat(o0), bfloat(o1)));
                    }
                } else if constexpr (Store::is_f32_out) {
                    const float tot1 = simd_shuffle(tot, ushort(16));
                    if (lane == 0u) {
                        const float sc = float(SCORES[id]);
                        Store::store_pair(b, size_t(id) * size_t(N) + size_t(n0), tot * sc, tot1 * sc);
                    }
                } else if constexpr (Loader::kHint4Format == 2u) {
                    const float tot1 = simd_shuffle(tot, ushort(16));
                    if (lane == 0u) {
                        const float sc = float(SCORES[id]);
                        device bfloat* Y_ = reinterpret_cast<device bfloat*>(b.qs__op_y);
                        *reinterpret_cast<device uint*>(Y_ + size_t(id) * size_t(N) + size_t(n0)) =
                            as_type<uint>(vec<bfloat, 2>(bfloat(tot * sc), bfloat(tot1 * sc)));
                    }
                } else {
                    if (sub16 == 0u) {
                        tot *= float(SCORES[id]);
                        Store::store_elem(b, size_t(id) * size_t(N) + size_t(n0) + size_t(half_sg), tot);
                    }
                }
            }
        }
#endif
    }
};

} // namespace qs_cores

#endif // QS_HINT4L_MOE_GROUPED_S2_CORE_QKH_HPP
