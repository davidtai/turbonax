// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Grouped HINT4L-G16 MoE Stage-1 Fast GEMV Core (`L9`, `M >= 4`).
//
// Exact 0-ULP port of `hint4l_moe_grouped_gemv_fast` (`HINT4_MOE_MODE == 17`, `HINT4_N_LUT == 16`,
// `GROUP_SIZE == 16`, `K == 2048`, `N == 1024`, `K_TOP == 8`, `IS_STAGE1 == 1`, `APPLY_SCORE == 0`,
// `S2_ITERS == 1`, `H4_S1_REUSE == 0`, `H4_S1_SWIGLU == 0`, `H4_CNT1_FAST == 0`):
//   Covers `L9` (19,000 served calls across `M=4..12`, `max_u=32..96`).
//   Zero static SMEM, 3 stack allocas (reference-matched kept/ids_o arrays), zero scalar params.
//   Grid: `(1, 64, max_u)` threadgroups, Threadgroup: `(32, 8, 1)` (8 SGs/TG).

#ifndef QS_HINT4L_MOE_GROUPED_S1_CORE_QKH_HPP
#define QS_HINT4L_MOE_GROUPED_S1_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif
#include "nax_int8/hint4v2_halfbits_decode.qkh.hpp"

#ifndef TNX_H4_DECODE_S1_K
#error "TNX_H4_DECODE_S1_K must be defined by turbonax-fusion-gen from graphs.H4_DECODE_S1_K"
#endif
#ifndef TNX_H4_DECODE_S1_N
#error "TNX_H4_DECODE_S1_N must be defined by turbonax-fusion-gen from graphs.H4_DECODE_S1_N"
#endif
#ifndef TNX_H4_DECODE_S1_TOPK
#error "TNX_H4_DECODE_S1_TOPK must be defined by turbonax-fusion-gen from graphs.H4_DECODE_S1_TOPK"
#endif

static_assert(TNX_H4_DECODE_S1_K == 2048 && TNX_H4_DECODE_S1_N == 1024 && TNX_H4_DECODE_S1_TOPK == 8,
              "Hint4lMoeGroupedS1Core expects K=2048, N=1024, K_TOP=8");

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
constant float TNX_H4_GRP_S1_LUT_G16_F32[256] = {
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

struct Hint4lGroupedS1Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_cold_offset = false;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 0u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 4u;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_u32 expert_u(QS_CONST_REF(Bindings) b, qs_u32 z) {
        (void)b;
        return z;
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S1_K + (size_t)ctx.col_idx];
    }
};

struct Hint4v2S16D16GroupedS1Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_cold_offset = false;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 2u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 4u;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_u32 expert_u(QS_CONST_REF(Bindings) b, qs_u32 z) {
        (void)b;
        return z;
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S1_K + (size_t)ctx.col_idx];
    }
};

struct Hint4lColdS1Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_cold_offset = true;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 0u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 4u;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_u32 expert_u(QS_CONST_REF(Bindings) b, qs_u32 z) {
        return z + b.qs__op_hot_meta[0];
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S1_K + (size_t)ctx.col_idx];
    }
};

struct Hint4v2S16D16ColdS1Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_cold_offset = true;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 2u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 4u;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_u32 expert_u(QS_CONST_REF(Bindings) b, qs_u32 z) {
        return z + b.qs__op_hot_meta[0];
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S1_K + (size_t)ctx.col_idx];
    }
};

struct Hint2v2G8M5ColdS1Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_cold_offset = true;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 2u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 2u;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_u32 expert_u(QS_CONST_REF(Bindings) b, qs_u32 z) {
        return z + b.qs__op_hot_meta[0];
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S1_K + (size_t)ctx.col_idx];
    }
};

struct Hint5v2S16D16ColdS1Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_cold_offset = true;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 2u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 5u;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_u32 expert_u(QS_CONST_REF(Bindings) b, qs_u32 z) {
        return z + b.qs__op_hot_meta[0];
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S1_K + (size_t)ctx.col_idx];
    }
};

struct Hint6v2S16D16ColdS1Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_cold_offset = true;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 2u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 6u;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_u32 expert_u(QS_CONST_REF(Bindings) b, qs_u32 z) {
        return z + b.qs__op_hot_meta[0];
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S1_K + (size_t)ctx.col_idx];
    }
};

struct Hint3v2S16D16ColdS1Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_cold_offset = true;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 2u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 3u;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_u32 expert_u(QS_CONST_REF(Bindings) b, qs_u32 z) {
        return z + b.qs__op_hot_meta[0];
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S1_K + (size_t)ctx.col_idx];
    }
};

struct Hint4lGroupedS1Bf16Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_out_sorted = false;

    static QS_DEVICE QS_FORCEINLINE size_t out_row(qs_u32 p_cur, qs_u32 pair_id) {
        (void)p_cur;
        return (size_t)pair_id;
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S1_N + (size_t)ctx.col_idx] = v;
        return v;
    }
};

struct Hint4lColdS1Bf16Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_out_sorted = true;

    static QS_DEVICE QS_FORCEINLINE size_t out_row(qs_u32 p_cur, qs_u32 pair_id) {
        (void)pair_id;
        return (size_t)p_cur;
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S1_N + (size_t)ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct Hint4lMoeGroupedS1Core {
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
        constant float* row = TNX_H4_GRP_S1_LUT_G16_F32 + (m4 << 4);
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

    static QS_DEVICE QS_FORCEINLINE float dot16_const_f32_regs(
        uint2 pw, uint m4, float4 x0, float4 x1, float4 x2, float4 x3
    ) {
        constant float* row = TNX_H4_GRP_S1_LUT_G16_F32 + (m4 << 4);
        const uint w0 = pw.x;
        const uint w1 = pw.y;
        const float d0 = metal::dot(float4(row[w0 & 0xFu], row[(w0 >> 4) & 0xFu], row[(w0 >> 8) & 0xFu], row[(w0 >> 12) & 0xFu]), x0)
                       + metal::dot(float4(row[(w0 >> 16) & 0xFu], row[(w0 >> 20) & 0xFu], row[(w0 >> 24) & 0xFu], row[w0 >> 28]), x1);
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
    static QS_DEVICE QS_FORCEINLINE float dot16_fmt_regs(
        uint2 pw, uint sel, float4 x0, float4 x1, float4 x2, float4 x3
    ) {
        if constexpr (Fmt == 0u) {
            return dot16_const_f32_regs(pw, sel, x0, x1, x2, x3);
        } else {
            float4 w0, w1, w2, w3;
            decode16_fmt<Fmt>(pw, sel, w0, w1, w2, w3);
            return dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3);
        }
    }

    template <qs_u32 Fmt, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_sel_pair(
        QS_CONST_REF(Bindings) b,
        size_t g_idx,
        uint chunk32,
        uint m_sh0,
        uint m_sh1,
        thread uint& sel0,
        thread uint& sel1
    ) {
        if constexpr (Fmt == 2u) {
            const ushort ms16 = reinterpret_cast<const device ushort*>(b.qs__op_ms)[g_idx * 8u + size_t(chunk32)];
            sel0 = uint(ms16 & 0xFFu);
            sel1 = uint(ms16 >> 8u);
        } else {
            const ulong m64 = b.qs__op_ms[g_idx];
            sel0 = uint((m64 >> m_sh0) & 0xFul);
            sel1 = uint((m64 >> m_sh1) & 0xFul);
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
        constexpr int K = TNX_H4_DECODE_S1_K; // 2048
        constexpr int N = TNX_H4_DECODE_S1_N; // 1024
        constexpr int K_TOP = TNX_H4_DECODE_S1_TOPK; // 8
        constexpr int NB = K / 256; // 8

        const uint lane = uint(QS_HW_LANE_ID());
        const uint u = Loader::expert_u(b, uint(QS_BLOCK_IDX_Z()));
        if (u >= b.qs__op_num_active[0]) return;

        const int n0 = int(QS_BLOCK_IDX_Y() * 8u + QS_HW_WARP_ID()) * 2;
        if (n0 >= N) return;

        const uint ex = b.qs__op_active_exp[u];
        const uint p_lo = b.qs__op_exp_off[u];
        const uint p_hi = b.qs__op_exp_off[u + 1u];

        const size_t row_idx0 = size_t(ex) * size_t(N) + size_t(n0);
        constexpr size_t W_ROW_BYTES = (Loader::kBits == 4u) ? size_t(K / 2) : (size_t(NB) * size_t(32u * Loader::kBits));
        const device uchar* w_row0 = b.qs__op_w + row_idx0 * W_ROW_BYTES;
        const device uchar* w_row1 = w_row0 + W_ROW_BYTES;
        const size_t ms_base0 = row_idx0 * size_t(NB);
        const size_t ms_base1 = ms_base0 + size_t(NB);

        const device bfloat* X_ROT = reinterpret_cast<const device bfloat*>(b.qs__op_x_rot);
        device bfloat* Y = reinterpret_cast<device bfloat*>(b.qs__op_y);
        const device float* WS = b.qs__op_ws;
        const device uint* SORTED_PAIR = b.qs__op_sorted_pair;

        const uint blk4 = lane >> 3;
        const uint chunk32 = lane & 7u;
        const uint w_lane_off = blk4 * 128u + chunk32 * 16u;
        const uint x_lane_off = blk4 * 256u + chunk32 * 32u;
        const uint m_sh0 = chunk32 * 8u;
        const uint m_sh1 = m_sh0 + 4u;

        // 1-pair fast path (exact v1 moe.metal `if (p_lo + 1u == p_hi)`):
        // Avoids 8-accumulator / p_cnt-branch overhead for single-pair active experts (~80% at M=4).
        if (p_lo + 1u == p_hi) {
            const uint id0 = SORTED_PAIR[p_lo];
            const device bfloat* x_ptr0 = X_ROT + size_t(id0 / uint(K_TOP)) * size_t(K);
            float a00 = 0.0f;
            float a01 = 0.0f;
            for (int g0 = 0; g0 < NB; g0 += 4) {
                const size_t g_idx0 = ms_base0 + size_t(g0) + size_t(blk4);
                const size_t g_idx1 = ms_base1 + size_t(g0) + size_t(blk4);
                uint4 pw0 = uint4(0u), pw1 = uint4(0u);
                if constexpr (Loader::kBits == 4u) {
                    pw0 = *reinterpret_cast<const device uint4*>(w_row0 + size_t(g0) * 128u + w_lane_off);
                    pw1 = *reinterpret_cast<const device uint4*>(w_row1 + size_t(g0) * 128u + w_lane_off);
                }
                uint m00 = 0u, m10 = 0u, m01 = 0u, m11 = 0u;
                typedef ::qs_hooks::HalfBitsPlaneDecode<Loader::kBits != 4u ? Loader::kBits : 5u> Plane1;
                typename Plane1::Sel32 psel0 = Plane1::zero_sel32();
                typename Plane1::Sel32 psel1 = Plane1::zero_sel32();
                if constexpr (Loader::kBits == 4u) {
                    load_sel_pair<Loader::kHint4Format>(b, g_idx0, chunk32, m_sh0, m_sh1, m00, m10);
                    load_sel_pair<Loader::kHint4Format>(b, g_idx1, chunk32, m_sh0, m_sh1, m01, m11);
                } else {
                    const device uchar* ms_u8 = reinterpret_cast<const device uchar*>(b.qs__op_ms);
                    psel0 = Plane1::load_sel32_blk(ms_u8, g_idx0, chunk32);
                    psel1 = Plane1::load_sel32_blk(ms_u8, g_idx1, chunk32);
                }
                const float ws0 = WS[g_idx0];
                const float ws1 = WS[g_idx1];
                const device bfloat* xp = x_ptr0 + size_t(g0) * 256u + x_lane_off;
                float4 x0, x1, x2, x3;
                if constexpr (Loader::kBits == 4u) {
                    load_x16_bf16(xp, x0, x1, x2, x3);
                    const float d0_0 = dot16_fmt_regs<Loader::kHint4Format>(pw0.xy, m00, x0, x1, x2, x3);
                    const float d0_1 = dot16_fmt_regs<Loader::kHint4Format>(pw1.xy, m01, x0, x1, x2, x3);
                    load_x16_bf16(xp + 16u, x0, x1, x2, x3);
                    const float d1_0 = dot16_fmt_regs<Loader::kHint4Format>(pw0.zw, m10, x0, x1, x2, x3);
                    const float d1_1 = dot16_fmt_regs<Loader::kHint4Format>(pw1.zw, m11, x0, x1, x2, x3);
                    a00 = fma(d0_0 + d1_0, ws0, a00);
                    a01 = fma(d0_1 + d1_1, ws1, a01);
                } else {
                    (void)m00; (void)m10; (void)m01; (void)m11;
                    const typename Plane1::Pack32 pw0_p = Plane1::load32(w_row0, uint(g0) + blk4, chunk32);
                    const typename Plane1::Pack32 pw1_p = Plane1::load32(w_row1, uint(g0) + blk4, chunk32);
                    float4 w0_0, w0_1, w0_2, w0_3, w1_0, w1_1, w1_2, w1_3;
                    Plane1::decode16_canonical(Plane1::sub0_of(pw0_p), Plane1::sel0_of(psel0), w0_0, w0_1, w0_2, w0_3);
                    Plane1::decode16_canonical(Plane1::sub0_of(pw1_p), Plane1::sel0_of(psel1), w1_0, w1_1, w1_2, w1_3);
                    load_x16_bf16(xp, x0, x1, x2, x3);
                    const float d0_0 = dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                    const float d0_1 = dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);
                    Plane1::decode16_canonical(Plane1::sub1_of(pw0_p), Plane1::sel1_of(psel0), w0_0, w0_1, w0_2, w0_3);
                    Plane1::decode16_canonical(Plane1::sub1_of(pw1_p), Plane1::sel1_of(psel1), w1_0, w1_1, w1_2, w1_3);
                    load_x16_bf16(xp + 16u, x0, x1, x2, x3);
                    const float d1_0 = dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                    const float d1_1 = dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);
                    a00 = fma(d0_0 + d1_0, ws0, a00);
                    a01 = fma(d0_1 + d1_1, ws1, a01);
                }
            }
            const float t00 = simd_sum(a00);
            const float t01 = simd_sum(a01);
            if (lane == 0u) {
                const size_t y0 = Store::out_row(p_lo, id0) * size_t(N) + size_t(n0);
                if constexpr (!Loader::is_cold_offset && Loader::kHint4Format == 2u) {
                    *reinterpret_cast<device uint*>(Y + y0) = as_type<uint>(vec<bfloat, 2>(bfloat(t00), bfloat(t01)));
                } else {
                    Y[y0] = bfloat(t00);
                    Y[y0 + 1u] = bfloat(t01);
                }
            }
        } else {
            uint p0 = p_lo;

            // 8-pair main loop (exact verbatim v1 `src/hint4l/moe.metal:6585-6725`)
            for (; p0 + 8u <= p_hi; p0 += 8u) {
            const uint id0 = SORTED_PAIR[p0];
            const uint id1 = SORTED_PAIR[p0 + 1u];
            const uint id2 = SORTED_PAIR[p0 + 2u];
            const uint id3 = SORTED_PAIR[p0 + 3u];
            const uint id4 = SORTED_PAIR[p0 + 4u];
            const uint id5 = SORTED_PAIR[p0 + 5u];
            const uint id6 = SORTED_PAIR[p0 + 6u];
            const uint id7 = SORTED_PAIR[p0 + 7u];
            const device bfloat* x_ptr0 = X_ROT + size_t(id0 / uint(K_TOP)) * size_t(K);
            const device bfloat* x_ptr1 = X_ROT + size_t(id1 / uint(K_TOP)) * size_t(K);
            const device bfloat* x_ptr2 = X_ROT + size_t(id2 / uint(K_TOP)) * size_t(K);
            const device bfloat* x_ptr3 = X_ROT + size_t(id3 / uint(K_TOP)) * size_t(K);
            const device bfloat* x_ptr4 = X_ROT + size_t(id4 / uint(K_TOP)) * size_t(K);
            const device bfloat* x_ptr5 = X_ROT + size_t(id5 / uint(K_TOP)) * size_t(K);
            const device bfloat* x_ptr6 = X_ROT + size_t(id6 / uint(K_TOP)) * size_t(K);
            const device bfloat* x_ptr7 = X_ROT + size_t(id7 / uint(K_TOP)) * size_t(K);

            float a00 = 0.0f, a01 = 0.0f;
            float a10 = 0.0f, a11 = 0.0f;
            float a20 = 0.0f, a21 = 0.0f;
            float a30 = 0.0f, a31 = 0.0f;
            float a40 = 0.0f, a41 = 0.0f;
            float a50 = 0.0f, a51 = 0.0f;
            float a60 = 0.0f, a61 = 0.0f;
            float a70 = 0.0f, a71 = 0.0f;

            for (int g0 = 0; g0 < NB; g0 += 4) {
                const size_t ms_off = size_t(g0) + size_t(blk4);
                uint4 pw0 = uint4(0u), pw1 = uint4(0u);
                if constexpr (Loader::kBits == 4u) {
                    pw0 = *reinterpret_cast<const device uint4*>(w_row0 + size_t(g0) * 128u + w_lane_off);
                    pw1 = *reinterpret_cast<const device uint4*>(w_row1 + size_t(g0) * 128u + w_lane_off);
                }
                uint m00 = 0u, m10 = 0u, m01 = 0u, m11 = 0u;
                typedef ::qs_hooks::HalfBitsPlaneDecode<Loader::kBits != 4u ? Loader::kBits : 5u> Plane8;
                typename Plane8::Sel32 psel0 = Plane8::zero_sel32();
                typename Plane8::Sel32 psel1 = Plane8::zero_sel32();
                if constexpr (Loader::kBits == 4u) {
                    load_sel_pair<Loader::kHint4Format>(b, ms_base0 + ms_off, chunk32, m_sh0, m_sh1, m00, m10);
                    load_sel_pair<Loader::kHint4Format>(b, ms_base1 + ms_off, chunk32, m_sh0, m_sh1, m01, m11);
                } else {
                    const device uchar* ms_u8 = reinterpret_cast<const device uchar*>(b.qs__op_ms);
                    psel0 = Plane8::load_sel32_blk(ms_u8, ms_base0 + ms_off, chunk32);
                    psel1 = Plane8::load_sel32_blk(ms_u8, ms_base1 + ms_off, chunk32);
                }
                const float ws0 = WS[ms_base0 + ms_off];
                const float ws1 = WS[ms_base1 + ms_off];
                const size_t xk = size_t(g0) * 256u + size_t(x_lane_off);

                float4 w0_0, w0_1, w0_2, w0_3;
                float4 w1_0, w1_1, w1_2, w1_3;
                if constexpr (Loader::kBits == 4u) {
                    decode16_fmt<Loader::kHint4Format>(pw0.xy, m00, w0_0, w0_1, w0_2, w0_3);
                    decode16_fmt<Loader::kHint4Format>(pw1.xy, m01, w1_0, w1_1, w1_2, w1_3);
                } else {
                    (void)m00; (void)m10; (void)m01; (void)m11;
                    const typename Plane8::Pack32 p0_32 = Plane8::load32(w_row0, uint(g0) + blk4, chunk32);
                    const typename Plane8::Pack32 p1_32 = Plane8::load32(w_row1, uint(g0) + blk4, chunk32);
                    Plane8::decode16_canonical(Plane8::sub0_of(p0_32), Plane8::sel0_of(psel0), w0_0, w0_1, w0_2, w0_3);
                    Plane8::decode16_canonical(Plane8::sub0_of(p1_32), Plane8::sel0_of(psel1), w1_0, w1_1, w1_2, w1_3);
                }
                float4 x0, x1, x2, x3;

                load_x16_bf16(x_ptr0 + xk, x0, x1, x2, x3);
                const float d00_0 = dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                const float d01_0 = dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);
                load_x16_bf16(x_ptr1 + xk, x0, x1, x2, x3);
                const float d10_0 = dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                const float d11_0 = dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);
                load_x16_bf16(x_ptr2 + xk, x0, x1, x2, x3);
                const float d20_0 = dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                const float d21_0 = dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);
                load_x16_bf16(x_ptr3 + xk, x0, x1, x2, x3);
                const float d30_0 = dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                const float d31_0 = dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);
                load_x16_bf16(x_ptr4 + xk, x0, x1, x2, x3);
                const float d40_0 = dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                const float d41_0 = dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);
                load_x16_bf16(x_ptr5 + xk, x0, x1, x2, x3);
                const float d50_0 = dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                const float d51_0 = dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);
                load_x16_bf16(x_ptr6 + xk, x0, x1, x2, x3);
                const float d60_0 = dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                const float d61_0 = dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);
                load_x16_bf16(x_ptr7 + xk, x0, x1, x2, x3);
                const float d70_0 = dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                const float d71_0 = dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);

                if constexpr (Loader::kBits == 4u) {
                    decode16_fmt<Loader::kHint4Format>(pw0.zw, m10, w0_0, w0_1, w0_2, w0_3);
                    decode16_fmt<Loader::kHint4Format>(pw1.zw, m11, w1_0, w1_1, w1_2, w1_3);
                } else {
                    const typename Plane8::Pack16 p0_hi = Plane8::load16(w_row0, uint(g0) + blk4, (chunk32 << 1u) + 1u);
                    const typename Plane8::Pack16 p1_hi = Plane8::load16(w_row1, uint(g0) + blk4, (chunk32 << 1u) + 1u);
                    Plane8::decode16_canonical(p0_hi, Plane8::sel1_of(psel0), w0_0, w0_1, w0_2, w0_3);
                    Plane8::decode16_canonical(p1_hi, Plane8::sel1_of(psel1), w1_0, w1_1, w1_2, w1_3);
                }

                load_x16_bf16(x_ptr0 + xk + 16u, x0, x1, x2, x3);
                a00 = fma(d00_0 + dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a00);
                a01 = fma(d01_0 + dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a01);
                load_x16_bf16(x_ptr1 + xk + 16u, x0, x1, x2, x3);
                a10 = fma(d10_0 + dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a10);
                a11 = fma(d11_0 + dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a11);
                load_x16_bf16(x_ptr2 + xk + 16u, x0, x1, x2, x3);
                a20 = fma(d20_0 + dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a20);
                a21 = fma(d21_0 + dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a21);
                load_x16_bf16(x_ptr3 + xk + 16u, x0, x1, x2, x3);
                a30 = fma(d30_0 + dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a30);
                a31 = fma(d31_0 + dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a31);
                load_x16_bf16(x_ptr4 + xk + 16u, x0, x1, x2, x3);
                a40 = fma(d40_0 + dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a40);
                a41 = fma(d41_0 + dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a41);
                load_x16_bf16(x_ptr5 + xk + 16u, x0, x1, x2, x3);
                a50 = fma(d50_0 + dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a50);
                a51 = fma(d51_0 + dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a51);
                load_x16_bf16(x_ptr6 + xk + 16u, x0, x1, x2, x3);
                a60 = fma(d60_0 + dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a60);
                a61 = fma(d61_0 + dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a61);
                load_x16_bf16(x_ptr7 + xk + 16u, x0, x1, x2, x3);
                a70 = fma(d70_0 + dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a70);
                a71 = fma(d71_0 + dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a71);
            }

            const float t00 = simd_sum(a00);
            const float t01 = simd_sum(a01);
            const float t10 = simd_sum(a10);
            const float t11 = simd_sum(a11);
            const float t20 = simd_sum(a20);
            const float t21 = simd_sum(a21);
            const float t30 = simd_sum(a30);
            const float t31 = simd_sum(a31);
            const float t40 = simd_sum(a40);
            const float t41 = simd_sum(a41);
            const float t50 = simd_sum(a50);
            const float t51 = simd_sum(a51);
            const float t60 = simd_sum(a60);
            const float t61 = simd_sum(a61);
            const float t70 = simd_sum(a70);
            const float t71 = simd_sum(a71);
            if (lane == 0u) {
                if constexpr (!Loader::is_cold_offset && Loader::kHint4Format == 2u) {
                    *reinterpret_cast<device uint*>(Y + Store::out_row(p0 + 0u, id0) * size_t(N) + size_t(n0)) = as_type<uint>(vec<bfloat, 2>(bfloat(t00), bfloat(t01)));
                    *reinterpret_cast<device uint*>(Y + Store::out_row(p0 + 1u, id1) * size_t(N) + size_t(n0)) = as_type<uint>(vec<bfloat, 2>(bfloat(t10), bfloat(t11)));
                    *reinterpret_cast<device uint*>(Y + Store::out_row(p0 + 2u, id2) * size_t(N) + size_t(n0)) = as_type<uint>(vec<bfloat, 2>(bfloat(t20), bfloat(t21)));
                    *reinterpret_cast<device uint*>(Y + Store::out_row(p0 + 3u, id3) * size_t(N) + size_t(n0)) = as_type<uint>(vec<bfloat, 2>(bfloat(t30), bfloat(t31)));
                    *reinterpret_cast<device uint*>(Y + Store::out_row(p0 + 4u, id4) * size_t(N) + size_t(n0)) = as_type<uint>(vec<bfloat, 2>(bfloat(t40), bfloat(t41)));
                    *reinterpret_cast<device uint*>(Y + Store::out_row(p0 + 5u, id5) * size_t(N) + size_t(n0)) = as_type<uint>(vec<bfloat, 2>(bfloat(t50), bfloat(t51)));
                    *reinterpret_cast<device uint*>(Y + Store::out_row(p0 + 6u, id6) * size_t(N) + size_t(n0)) = as_type<uint>(vec<bfloat, 2>(bfloat(t60), bfloat(t61)));
                    *reinterpret_cast<device uint*>(Y + Store::out_row(p0 + 7u, id7) * size_t(N) + size_t(n0)) = as_type<uint>(vec<bfloat, 2>(bfloat(t70), bfloat(t71)));
                } else {
                    const uint ids_o[8] = { id0, id1, id2, id3, id4, id5, id6, id7 };
                    const float v0_o[8] = { t00, t10, t20, t30, t40, t50, t60, t70 };
                    const float v1_o[8] = { t01, t11, t21, t31, t41, t51, t61, t71 };
#pragma clang loop unroll(full)
                    for (int oi = 0; oi < 8; ++oi) {
                        const size_t y_out = Store::out_row(p0 + uint(oi), ids_o[oi]) * size_t(N) + size_t(n0);
                        Y[y_out] = bfloat(v0_o[oi]);
                        Y[y_out + 1u] = bfloat(v1_o[oi]);
                    }
                }
            }
        }

        // 4-pair tail loop (exact v1 tail)
        for (; p0 < p_hi; p0 += 4u) {
            const uint p_cnt = min(4u, p_hi - p0);
            const uint id0 = SORTED_PAIR[p0];
            const uint id1 = (p_cnt > 1u) ? SORTED_PAIR[p0 + 1u] : id0;
            const uint id2 = (p_cnt > 2u) ? SORTED_PAIR[p0 + 2u] : id0;
            const uint id3 = (p_cnt > 3u) ? SORTED_PAIR[p0 + 3u] : id0;
            const device bfloat* x_ptr0 = X_ROT + size_t(id0 / uint(K_TOP)) * size_t(K);
            const device bfloat* x_ptr1 = X_ROT + size_t(id1 / uint(K_TOP)) * size_t(K);
            const device bfloat* x_ptr2 = X_ROT + size_t(id2 / uint(K_TOP)) * size_t(K);
            const device bfloat* x_ptr3 = X_ROT + size_t(id3 / uint(K_TOP)) * size_t(K);

            float a00 = 0.0f, a01 = 0.0f;
            float a10 = 0.0f, a11 = 0.0f;
            float a20 = 0.0f, a21 = 0.0f;
            float a30 = 0.0f, a31 = 0.0f;

            for (int g0 = 0; g0 < NB; g0 += 4) {
                const size_t g_idx0 = ms_base0 + size_t(g0) + size_t(blk4);
                const size_t g_idx1 = ms_base1 + size_t(g0) + size_t(blk4);
                uint4 pw0 = uint4(0u), pw1 = uint4(0u);
                if constexpr (Loader::kBits == 4u) {
                    pw0 = *reinterpret_cast<const device uint4*>(w_row0 + size_t(g0) * 128u + w_lane_off);
                    pw1 = *reinterpret_cast<const device uint4*>(w_row1 + size_t(g0) * 128u + w_lane_off);
                }
                uint m00 = 0u, m10 = 0u, m01 = 0u, m11 = 0u;
                typedef ::qs_hooks::HalfBitsPlaneDecode<Loader::kBits != 4u ? Loader::kBits : 5u> Plane4;
                typename Plane4::Sel32 psel0 = Plane4::zero_sel32();
                typename Plane4::Sel32 psel1 = Plane4::zero_sel32();
                if constexpr (Loader::kBits == 4u) {
                    load_sel_pair<Loader::kHint4Format>(b, g_idx0, chunk32, m_sh0, m_sh1, m00, m10);
                    load_sel_pair<Loader::kHint4Format>(b, g_idx1, chunk32, m_sh0, m_sh1, m01, m11);
                } else {
                    const device uchar* ms_u8 = reinterpret_cast<const device uchar*>(b.qs__op_ms);
                    psel0 = Plane4::load_sel32_blk(ms_u8, g_idx0, chunk32);
                    psel1 = Plane4::load_sel32_blk(ms_u8, g_idx1, chunk32);
                }
                const float ws0 = WS[g_idx0];
                const float ws1 = WS[g_idx1];
                const size_t xk = size_t(g0) * 256u + size_t(x_lane_off);
                float4 x0, x1, x2, x3;

                if constexpr (Loader::kHint4Format == 0u) {
                    load_x16_bf16(x_ptr0 + xk, x0, x1, x2, x3);
                    const float d00_0 = dot16_const_f32_regs(pw0.xy, m00, x0, x1, x2, x3);
                    const float d01_0 = dot16_const_f32_regs(pw1.xy, m01, x0, x1, x2, x3);
                    float d10_0 = 0.0f, d11_0 = 0.0f;
                    if (p_cnt > 1u) {
                        load_x16_bf16(x_ptr1 + xk, x0, x1, x2, x3);
                        d10_0 = dot16_const_f32_regs(pw0.xy, m00, x0, x1, x2, x3);
                        d11_0 = dot16_const_f32_regs(pw1.xy, m01, x0, x1, x2, x3);
                    }
                    float d20_0 = 0.0f, d21_0 = 0.0f;
                    if (p_cnt > 2u) {
                        load_x16_bf16(x_ptr2 + xk, x0, x1, x2, x3);
                        d20_0 = dot16_const_f32_regs(pw0.xy, m00, x0, x1, x2, x3);
                        d21_0 = dot16_const_f32_regs(pw1.xy, m01, x0, x1, x2, x3);
                    }
                    float d30_0 = 0.0f, d31_0 = 0.0f;
                    if (p_cnt > 3u) {
                        load_x16_bf16(x_ptr3 + xk, x0, x1, x2, x3);
                        d30_0 = dot16_const_f32_regs(pw0.xy, m00, x0, x1, x2, x3);
                        d31_0 = dot16_const_f32_regs(pw1.xy, m01, x0, x1, x2, x3);
                    }

                    load_x16_bf16(x_ptr0 + xk + 16u, x0, x1, x2, x3);
                    const float d00_1 = dot16_const_f32_regs(pw0.zw, m10, x0, x1, x2, x3);
                    const float d01_1 = dot16_const_f32_regs(pw1.zw, m11, x0, x1, x2, x3);
                    a00 = fma(d00_0 + d00_1, ws0, a00);
                    a01 = fma(d01_0 + d01_1, ws1, a01);
                    if (p_cnt > 1u) {
                        load_x16_bf16(x_ptr1 + xk + 16u, x0, x1, x2, x3);
                        const float d10_1 = dot16_const_f32_regs(pw0.zw, m10, x0, x1, x2, x3);
                        const float d11_1 = dot16_const_f32_regs(pw1.zw, m11, x0, x1, x2, x3);
                        a10 = fma(d10_0 + d10_1, ws0, a10);
                        a11 = fma(d11_0 + d11_1, ws1, a11);
                    }
                    if (p_cnt > 2u) {
                        load_x16_bf16(x_ptr2 + xk + 16u, x0, x1, x2, x3);
                        const float d20_1 = dot16_const_f32_regs(pw0.zw, m10, x0, x1, x2, x3);
                        const float d21_1 = dot16_const_f32_regs(pw1.zw, m11, x0, x1, x2, x3);
                        a20 = fma(d20_0 + d20_1, ws0, a20);
                        a21 = fma(d21_0 + d21_1, ws1, a21);
                    }
                    if (p_cnt > 3u) {
                        load_x16_bf16(x_ptr3 + xk + 16u, x0, x1, x2, x3);
                        const float d30_1 = dot16_const_f32_regs(pw0.zw, m10, x0, x1, x2, x3);
                        const float d31_1 = dot16_const_f32_regs(pw1.zw, m11, x0, x1, x2, x3);
                        a30 = fma(d30_0 + d30_1, ws0, a30);
                        a31 = fma(d31_0 + d31_1, ws1, a31);
                    }
                } else {
                    float4 w0_0, w0_1, w0_2, w0_3;
                    float4 w1_0, w1_1, w1_2, w1_3;
                    if constexpr (Loader::kBits == 4u) {
                        decode16_fmt<Loader::kHint4Format>(pw0.xy, m00, w0_0, w0_1, w0_2, w0_3);
                        decode16_fmt<Loader::kHint4Format>(pw1.xy, m01, w1_0, w1_1, w1_2, w1_3);
                    } else {
                        (void)m00; (void)m10; (void)m01; (void)m11;
                        const typename Plane4::Pack32 p0_32 = Plane4::load32(w_row0, uint(g0) + blk4, chunk32);
                        const typename Plane4::Pack32 p1_32 = Plane4::load32(w_row1, uint(g0) + blk4, chunk32);
                        Plane4::decode16_canonical(Plane4::sub0_of(p0_32), Plane4::sel0_of(psel0), w0_0, w0_1, w0_2, w0_3);
                        Plane4::decode16_canonical(Plane4::sub0_of(p1_32), Plane4::sel0_of(psel1), w1_0, w1_1, w1_2, w1_3);
                    }

                    load_x16_bf16(x_ptr0 + xk, x0, x1, x2, x3);
                    const float d00_0 = dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                    const float d01_0 = dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);
                    float d10_0 = 0.0f, d11_0 = 0.0f;
                    if (p_cnt > 1u) {
                        load_x16_bf16(x_ptr1 + xk, x0, x1, x2, x3);
                        d10_0 = dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                        d11_0 = dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);
                    }
                    float d20_0 = 0.0f, d21_0 = 0.0f;
                    if (p_cnt > 2u) {
                        load_x16_bf16(x_ptr2 + xk, x0, x1, x2, x3);
                        d20_0 = dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                        d21_0 = dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);
                    }
                    float d30_0 = 0.0f, d31_0 = 0.0f;
                    if (p_cnt > 3u) {
                        load_x16_bf16(x_ptr3 + xk, x0, x1, x2, x3);
                        d30_0 = dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                        d31_0 = dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);
                    }

                    if constexpr (Loader::kBits == 4u) {
                        decode16_fmt<Loader::kHint4Format>(pw0.zw, m10, w0_0, w0_1, w0_2, w0_3);
                        decode16_fmt<Loader::kHint4Format>(pw1.zw, m11, w1_0, w1_1, w1_2, w1_3);
                    } else {
                        const typename Plane4::Pack16 p0_hi = Plane4::load16(w_row0, uint(g0) + blk4, (chunk32 << 1u) + 1u);
                        const typename Plane4::Pack16 p1_hi = Plane4::load16(w_row1, uint(g0) + blk4, (chunk32 << 1u) + 1u);
                        Plane4::decode16_canonical(p0_hi, Plane4::sel1_of(psel0), w0_0, w0_1, w0_2, w0_3);
                        Plane4::decode16_canonical(p1_hi, Plane4::sel1_of(psel1), w1_0, w1_1, w1_2, w1_3);
                    }

                    load_x16_bf16(x_ptr0 + xk + 16u, x0, x1, x2, x3);
                    a00 = fma(d00_0 + dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a00);
                    a01 = fma(d01_0 + dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a01);
                    if (p_cnt > 1u) {
                        load_x16_bf16(x_ptr1 + xk + 16u, x0, x1, x2, x3);
                        a10 = fma(d10_0 + dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a10);
                        a11 = fma(d11_0 + dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a11);
                    }
                    if (p_cnt > 2u) {
                        load_x16_bf16(x_ptr2 + xk + 16u, x0, x1, x2, x3);
                        a20 = fma(d20_0 + dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a20);
                        a21 = fma(d21_0 + dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a21);
                    }
                    if (p_cnt > 3u) {
                        load_x16_bf16(x_ptr3 + xk + 16u, x0, x1, x2, x3);
                        a30 = fma(d30_0 + dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a30);
                        a31 = fma(d31_0 + dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a31);
                    }
                }
            }

            const float t00 = simd_sum(a00);
            const float t01 = simd_sum(a01);
            const float t10 = (p_cnt > 1u) ? simd_sum(a10) : 0.0f;
            const float t11 = (p_cnt > 1u) ? simd_sum(a11) : 0.0f;
            const float t20 = (p_cnt > 2u) ? simd_sum(a20) : 0.0f;
            const float t21 = (p_cnt > 2u) ? simd_sum(a21) : 0.0f;
            const float t30 = (p_cnt > 3u) ? simd_sum(a30) : 0.0f;
            const float t31 = (p_cnt > 3u) ? simd_sum(a31) : 0.0f;
            if (lane == 0u) {
                if constexpr (!Loader::is_cold_offset && Loader::kHint4Format == 2u) {
                    *reinterpret_cast<device uint*>(Y + Store::out_row(p0, id0) * size_t(N) + size_t(n0)) = as_type<uint>(vec<bfloat, 2>(bfloat(t00), bfloat(t01)));
                    if (p_cnt > 1u) {
                        *reinterpret_cast<device uint*>(Y + Store::out_row(p0 + 1u, id1) * size_t(N) + size_t(n0)) = as_type<uint>(vec<bfloat, 2>(bfloat(t10), bfloat(t11)));
                    }
                    if (p_cnt > 2u) {
                        *reinterpret_cast<device uint*>(Y + Store::out_row(p0 + 2u, id2) * size_t(N) + size_t(n0)) = as_type<uint>(vec<bfloat, 2>(bfloat(t20), bfloat(t21)));
                    }
                    if (p_cnt > 3u) {
                        *reinterpret_cast<device uint*>(Y + Store::out_row(p0 + 3u, id3) * size_t(N) + size_t(n0)) = as_type<uint>(vec<bfloat, 2>(bfloat(t30), bfloat(t31)));
                    }
                } else {
                    const size_t y0 = Store::out_row(p0, id0) * size_t(N) + size_t(n0);
                    Y[y0] = bfloat(t00);
                    Y[y0 + 1u] = bfloat(t01);
                    if (p_cnt > 1u) {
                        const size_t y1 = Store::out_row(p0 + 1u, id1) * size_t(N) + size_t(n0);
                        Y[y1] = bfloat(t10);
                        Y[y1 + 1u] = bfloat(t11);
                    }
                    if (p_cnt > 2u) {
                        const size_t y2 = Store::out_row(p0 + 2u, id2) * size_t(N) + size_t(n0);
                        Y[y2] = bfloat(t20);
                        Y[y2 + 1u] = bfloat(t21);
                    }
                    if (p_cnt > 3u) {
                        const size_t y3 = Store::out_row(p0 + 3u, id3) * size_t(N) + size_t(n0);
                        Y[y3] = bfloat(t30);
                        Y[y3 + 1u] = bfloat(t31);
                    }
                }
            }
        }
        }
#endif
    }
};

} // namespace qs_cores

#endif // QS_HINT4L_MOE_GROUPED_S1_CORE_QKH_HPP
