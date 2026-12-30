// SPDX-License-Identifier: Apache-2.0 AND MIT
// Portions adapted from Apple MLX quantized.h (load_vector / qdot / qmv_fast_impl) and
// reduce/col_reduce_small, Copyright © 2023-2026 Apple Inc. (MIT License, see LICENSE-MIT).
//
// Epic quicksilver-ai/qwen4#208 Slice 4: Unified MoE Decode (`M = 1`) & Form-2 Verify (`M = 1..16`) KGDAG Cores.
// Parameterizes ONE Stage-1 core, ONE register-only SLC Mid-FWHT core, and ONE Stage-2
// weighted-sum + inline-shared core across all three Qwen4 packs (HINT8, HINT4L, oQ4e) via
// zero-size compile-time hooks:
//   - `MoeUnifiedDecodeS1Core` (`Binding::in_t` = `QsChain<Id, RoutedDecoder, SharedDecoder>`,
//     `Binding::store_t` = `QsChain<Id, Store, MidEpilogue>`):
//       * HINT4L: `TG = (32, 2, 1)`, 1 `(gate, up)` pair/SG = 2 cols/TG -> `2,304 TGs` at
//         `INTER = 512`, `1024 B` SMEM (`lut_tg[256]`, 1 barrier on routed TGs matching S2),
//         exact double-buffered software prefetch matching `Hint4lMoeDecodeS1SharedFastCore`,
//         writes exact `swiglu_f32_hint` to SLC-resident `sw_out` f32 (`18 KiB` at `M = 1`).
//       * HINT8 : `TG = (32, 2, 1)`, `0 B` SMEM, `0` barriers, 8 lanes/col -> 4 cols/SG = 8 cols/TG -> `576 TGs` at
//         `INTER = 512`, double-buffered prefetch, writes `swiglu_f32_hint` to `sw_out` f32.
//       * oQ4e  : `TG = (32, 2, 1)`, `0 B` SMEM, `0` barriers, 2 cols/SG = 4 cols/TG -> `1,153` active TGs at `INTER = 512`,
//         with folded `shared_expert_gate` (`[1, K]` Q8-G64 -> `gate_out`), writes `swiglu_bf16_mlx`
//         directly to `act_out` bf16 (2 dispatches total for oQ4e MoE: S1 + S2!).
//   - `MoeUnifiedMidFwht256Core` (HINT8 & HINT4L ONLY, right after S1):
//       ZERO SMEM (`0 B`), ZERO barriers, `TG = (32, 1, 1)` (1 SG holds 256 floats in registers),
//       reads SLC-resident `sw_in` f32 (`18 KiB * M`) and runs exact 0-ULP `Fwht256RotEpilogue`
//       (`tnx_sign_mask8_lut` + 256-pt butterfly) -> writes `act_out` bf16 (`9 KiB * M`).
//   - `MoeUnifiedDecodeS2WsumCore` (`Binding::in_t` = `QsChain<Id, RoutedDecoder, SharedDecoder>`,
//     `Binding::store_t` = `MoeUnifiedBf16OutStore`):
//       Fuses Routed Stage-2 (`down`) + top-k weighted sum + balanced Inline Shared Expert
//       (`down * sigmoid(gate)`) in ONE dispatch (`TG = 64` / `256 TGs` HINT8 with SMEM `ex_tg`/`sc_tg`,
//       `TG = 256` HINT4L with SMEM `ex_tg`/`sc_tg` + `NB = 2` straight-line unroll,
//       `TG = 320` oQ4e with 2-warp K-split Q8-G128 rebalance; 0 allocas, 0 div).
//
// Arithmetic contract (`.mlx_safe`, 0-ULP bit-exact per pack):
//   - HINT8 : exact 8-lane block-256 dot16 + `fma(d0+d1, ws, acc)` + `xor(1,2,4)` + BF16
//             rounding before SwiGLU + SplitMix64 (`tnx_sign_mask8_lut`) + FWHT-256;
//             S2 `bfloat(total + sg_w * float(bfloat(sh_tot)))`.
//   - HINT4L: exact 32-lane G16 LUT dot16 + `fma(d0+d1, ws, acc)` + `simd_sum` (routed),
//             32-lane block-256 INT8 shared, BF16 rounding before SwiGLU + FWHT-256;
//             S2 exact `Hint4lMoeDecodeS2WsumInlineSharedCore` order.
//   - oQ4e  : exact MLX `qmv_fast` Q4-G64 (routed) & Q8-G128 (shared, 2-warp K-split on S2),
//             exact `Sigmoid<bfloat>` SwiGLU, exact `col_reduce_topk8` BF16 weighted combine.

#ifndef QS_MOE_UNIFIED_DECODE_CORE_QKH_HPP
#define QS_MOE_UNIFIED_DECODE_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

#include "quant/quant_decoder_hooks.qkh.hpp"
#include "nax_int8/hint4v2_halfbits_decode.qkh.hpp"

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
// Model-fixed shape function constants (bound via `@import("fc_pipeline")`).
// Disjoint index ranges for Stage-1 (0..5), Stage-2 (10..14), and Mid-FWHT256 (20..21).
constant uint tnx_fc_moeu_s1_k       [[function_constant(0)]];
constant uint tnx_fc_moeu_s1_inter   [[function_constant(1)]];
constant uint tnx_fc_moeu_s1_ns      [[function_constant(2)]];
constant uint tnx_fc_moeu_s1_e       [[function_constant(3)]];
constant uint tnx_fc_moeu_s1_m       [[function_constant(4)]];
constant uint tnx_fc_moeu_s1_h4_cols [[function_constant(5)]];

constant uint tnx_fc_moeu_s2_h     [[function_constant(10)]];
constant uint tnx_fc_moeu_s2_inter [[function_constant(11)]];
constant uint tnx_fc_moeu_s2_ns    [[function_constant(12)]];
constant uint tnx_fc_moeu_s2_e     [[function_constant(13)]];
constant uint tnx_fc_moeu_s2_m     [[function_constant(14)]];

constant uint tnx_fc_moeu_mid_inter [[function_constant(20)]];
constant uint tnx_fc_moeu_mid_ns    [[function_constant(21)]];

// Single pre-cast float32 copy of `qs_hint4_lut_g16` (exact IEEE-754 integers in [-127, 127]),
// shared across BOTH HINT4L S1 (avoiding 64 `sitofp i8 -> float` casts/iter) and HINT4L S2
// SMEM LUT staging (0-ULP identical to `float(qs_hint4_lut_g16[tid])`).
QS_UNUSED constant float TNX_MOEU_HINT4_LUT_G16_F32[256] = {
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

namespace qs_moeu_detail {

enum PackKind : qs_u32 {
    kPackHint8 = 0u,
    kPackHint4l = 1u,
    kPackOq4e = 2u,
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
template <bool Is8Bit>
struct Hint4MsTypes {
    typedef ulong s1_t;
    typedef ulong s2_t;
};

template <>
struct Hint4MsTypes<true> {
    typedef ushort s1_t;
    typedef uchar s2_t;
};
#endif

struct CommonMath {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE void load_x16_bf16(
        const device bfloat* xp,
        thread metal::float4& x0,
        thread metal::float4& x1,
        thread metal::float4& x2,
        thread metal::float4& x3
    ) {
        const device uint4* xu = reinterpret_cast<const device uint4*>(xp);
        const uint4 u0 = xu[0];
        const uint4 u1 = xu[1];
        x0 = metal::float4(as_type<metal::vec<bfloat, 4>>(u0.xy));
        x1 = metal::float4(as_type<metal::vec<bfloat, 4>>(u0.zw));
        x2 = metal::float4(as_type<metal::vec<bfloat, 4>>(u1.xy));
        x3 = metal::float4(as_type<metal::vec<bfloat, 4>>(u1.zw));
    }

    static QS_DEVICE QS_FORCEINLINE void load_x16_bf16(
        const threadgroup bfloat* xp,
        thread metal::float4& x0,
        thread metal::float4& x1,
        thread metal::float4& x2,
        thread metal::float4& x3
    ) {
        const threadgroup uint4* xu = reinterpret_cast<const threadgroup uint4*>(xp);
        const uint4 u0 = xu[0];
        const uint4 u1 = xu[1];
        x0 = metal::float4(as_type<metal::vec<bfloat, 4>>(u0.xy));
        x1 = metal::float4(as_type<metal::vec<bfloat, 4>>(u0.zw));
        x2 = metal::float4(as_type<metal::vec<bfloat, 4>>(u1.xy));
        x3 = metal::float4(as_type<metal::vec<bfloat, 4>>(u1.zw));
    }

    static QS_DEVICE QS_FORCEINLINE float dot16_i8_u4(
        uint4 w4,
        metal::float4 x0,
        metal::float4 x1,
        metal::float4 x2,
        metal::float4 x3
    ) {
        metal::float4 w0, w1, w2, w3;
        ::qs_hooks::Hint8RowDecoder<256, true>::decode_u4_to_f4(w4, w0, w1, w2, w3);
        return (metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3));
    }

    // Exact left-to-right 16-element dot matching `NaxInt8GemvCore` (`((d0 + d1) + d2) + d3`)
    // for 0-ULP HINT8 shared-expert parity with `encodeGemv`.
    static QS_DEVICE QS_FORCEINLINE float dot16_i8_u4_gemv(
        uint4 w4,
        metal::float4 x0,
        metal::float4 x1,
        metal::float4 x2,
        metal::float4 x3
    ) {
        metal::float4 w0, w1, w2, w3;
        ::qs_hooks::Hint8RowDecoder<256, true>::decode_u4_to_f4(w4, w0, w1, w2, w3);
        return ((metal::dot(x0, w0) + metal::dot(x1, w1)) + metal::dot(x2, w2)) + metal::dot(x3, w3);
    }

    static QS_DEVICE QS_FORCEINLINE metal::float4 decode_h4_tg_4(const threadgroup float* row, uint w16) {
        return metal::float4(
            row[(w16 >> 0) & 0xFu],
            row[(w16 >> 4) & 0xFu],
            row[(w16 >> 8) & 0xFu],
            row[(w16 >> 12) & 0xFu]
        );
    }

    static QS_DEVICE QS_FORCEINLINE void decode_h4_tg_16(
        uint2 pw,
        ulong m64,
        uint sub,
        const threadgroup float* lut_tg,
        thread metal::float4& w0,
        thread metal::float4& w1,
        thread metal::float4& w2,
        thread metal::float4& w3
    ) {
        const uint m4 = uint((m64 >> (sub << 2u)) & 0xFul);
        const threadgroup float* row = lut_tg + (m4 << 4);
        w0 = decode_h4_tg_4(row, pw.x);
        w1 = decode_h4_tg_4(row, pw.x >> 16);
        w2 = decode_h4_tg_4(row, pw.y);
        w3 = decode_h4_tg_4(row, pw.y >> 16);
    }

    static QS_DEVICE QS_FORCEINLINE float h4_s1_dot16_wregs_f32(
        metal::float4 w0, metal::float4 w1, metal::float4 w2, metal::float4 w3,
        metal::float4 x0, metal::float4 x1, metal::float4 x2, metal::float4 x3
    ) {
        const float d0 = metal::dot(w0, x0) + metal::dot(w1, x1);
        const float d1 = metal::dot(w2, x2) + metal::dot(w3, x3);
        return d0 + d1;
    }

    static QS_DEVICE QS_FORCEINLINE float h4_s1_dot16_tg_f32_regs(
        uint2 pw,
        ulong m64,
        uint sub,
        const threadgroup float* lut_tg,
        metal::float4 x0,
        metal::float4 x1,
        metal::float4 x2,
        metal::float4 x3
    ) {
        metal::float4 w0, w1, w2, w3;
        decode_h4_tg_16(pw, m64, sub, lut_tg, w0, w1, w2, w3);
        return h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3);
    }

    template <typename ActPtr>
    static QS_DEVICE QS_FORCEINLINE float h4_s2_dot16(
        ActPtr x,
        metal::float4 w0,
        metal::float4 w1,
        metal::float4 w2,
        metal::float4 w3
    ) {
        metal::float4 x0, x1, x2, x3;
        load_x16_bf16(x, x0, x1, x2, x3);
        return metal::dot(w0, x0) + metal::dot(w1, x1) + metal::dot(w2, x2) + metal::dot(w3, x3);
    }

    static QS_DEVICE QS_FORCEINLINE float sigmoid_f32(float g_val) {
        return 1.0f / (1.0f + metal::exp(-g_val));
    }

    // Exact MLX 0.33.0 `Sigmoid<bfloat>` step-by-step rounding (under `.mlx_safe`).
    static QS_DEVICE QS_FORCEINLINE bfloat sigmoid_bf16(bfloat x_bf) {
        const float g = float(x_bf);
        const bfloat e = bfloat(1.0f + float(bfloat(metal::precise::exp(metal::abs(g)))));
        const bfloat sy = bfloat(metal::precise::divide(1.0f, float(e)));
        return (g < 0.0f) ? sy : bfloat(1.0f - float(sy));
    }

    static QS_DEVICE QS_FORCEINLINE bfloat swiglu_bf16_mlx(float gate_f32, float up_f32) {
        const bfloat g = static_cast<bfloat>(gate_f32);
        const bfloat u = static_cast<bfloat>(up_f32);
        const bfloat t = bfloat(float(g) * float(sigmoid_bf16(g)));
        return bfloat(float(t) * float(u));
    }

    static QS_DEVICE QS_FORCEINLINE float swiglu_f32_hint(float gate_f32, float up_f32) {
        const float gv = float(static_cast<bfloat>(gate_f32));
        const float uv = float(static_cast<bfloat>(up_f32));
        return (gv / (1.0f + metal::exp(-gv))) * uv;
    }

    static QS_DEVICE QS_FORCEINLINE float reduce_xor8(float v) {
        v += metal::simd_shuffle_xor(v, ushort(1));
        v += metal::simd_shuffle_xor(v, ushort(2));
        v += metal::simd_shuffle_xor(v, ushort(4));
        return v;
    }

    // Exact MLX `col_reduce_small` BF16 weighted sum across TOPK = 8 slots.
    static QS_DEVICE QS_FORCEINLINE bfloat col_reduce_topk8_bf16(
        const threadgroup bfloat* part,
        const device bfloat* scores_row,
        uint r_idx
    ) {
        const bfloat z = bfloat(0.0f);
        const bfloat l0 = bfloat(float(bfloat(float(part[0u * 2u + r_idx]) * float(scores_row[0]))) + float(z));
        const bfloat l1 = bfloat(float(bfloat(float(part[1u * 2u + r_idx]) * float(scores_row[1]))) + float(z));
        const bfloat l2 = bfloat(float(bfloat(float(part[2u * 2u + r_idx]) * float(scores_row[2]))) + float(z));
        const bfloat l3 = bfloat(float(bfloat(float(part[3u * 2u + r_idx]) * float(scores_row[3]))) + float(z));
        const bfloat l4 = bfloat(float(bfloat(float(part[4u * 2u + r_idx]) * float(scores_row[4]))) + float(z));
        const bfloat l5 = bfloat(float(bfloat(float(part[5u * 2u + r_idx]) * float(scores_row[5]))) + float(z));
        const bfloat l6 = bfloat(float(bfloat(float(part[6u * 2u + r_idx]) * float(scores_row[6]))) + float(z));
        const bfloat l7 = bfloat(float(bfloat(float(part[7u * 2u + r_idx]) * float(scores_row[7]))) + float(z));
        bfloat acc = l0;
        acc = bfloat(float(l1) + float(acc));
        acc = bfloat(float(l2) + float(acc));
        acc = bfloat(float(l3) + float(acc));
        acc = bfloat(float(l4) + float(acc));
        acc = bfloat(float(l5) + float(acc));
        acc = bfloat(float(l6) + float(acc));
        acc = bfloat(float(l7) + float(acc));
        return acc;
    }

    // ── Exact MLX affine Q4-G64 & Q8-G128 primitives (zero runtime udiv/sdiv) ─

    struct AffineQmvVec {
        metal::float4 v0;
        metal::float4 v1;
        metal::float4 v2;
        metal::float4 v3;
    };

    static QS_DEVICE QS_FORCEINLINE void q4_load_chunk4(
        const device bfloat* x,
        thread metal::float4& v,
        thread float& sum
    ) {
        const float x0 = float(x[0]);
        const float x1 = float(x[1]);
        const float x2 = float(x[2]);
        const float x3 = float(x[3]);
        sum += x0 + x1 + x2 + x3;
        v = metal::float4(x0, x1 / 16.0f, x2 / 256.0f, x3 / 4096.0f);
    }

    static QS_DEVICE QS_FORCEINLINE float q4_load_vec16(
        const device bfloat* x,
        thread AffineQmvVec& xv
    ) {
        float sum = 0.0f;
        q4_load_chunk4(x + 0u, xv.v0, sum);
        q4_load_chunk4(x + 4u, xv.v1, sum);
        q4_load_chunk4(x + 8u, xv.v2, sum);
        q4_load_chunk4(x + 12u, xv.v3, sum);
        return sum;
    }

    static QS_DEVICE QS_FORCEINLINE float q4_qdot16_from_u2(
        uint2 w_u2,
        const thread AffineQmvVec& xv,
        float scale,
        float bias,
        float sum
    ) {
        const uint w0 = w_u2.x & 0xFFFFu;
        const uint w1 = w_u2.x >> 16u;
        const uint w2 = w_u2.y & 0xFFFFu;
        const uint w3 = w_u2.y >> 16u;
        float accum = 0.0f;
        accum += (xv.v0.x * float(w0 & 0x000fu) + xv.v0.y * float(w0 & 0x00f0u) +
                  xv.v0.z * float(w0 & 0x0f00u) + xv.v0.w * float(w0 & 0xf000u));
        accum += (xv.v1.x * float(w1 & 0x000fu) + xv.v1.y * float(w1 & 0x00f0u) +
                  xv.v1.z * float(w1 & 0x0f00u) + xv.v1.w * float(w1 & 0xf000u));
        accum += (xv.v2.x * float(w2 & 0x000fu) + xv.v2.y * float(w2 & 0x00f0u) +
                  xv.v2.z * float(w2 & 0x0f00u) + xv.v2.w * float(w2 & 0xf000u));
        accum += (xv.v3.x * float(w3 & 0x000fu) + xv.v3.y * float(w3 & 0x00f0u) +
                  xv.v3.z * float(w3 & 0x0f00u) + xv.v3.w * float(w3 & 0xf000u));
        return scale * accum + sum * bias;
    }

    static QS_DEVICE QS_FORCEINLINE void q8_load_chunk4(
        const device bfloat* x,
        thread metal::float4& v,
        thread float& sum
    ) {
        const float x0 = float(x[0]);
        const float x1 = float(x[1]);
        const float x2 = float(x[2]);
        const float x3 = float(x[3]);
        sum += x0;
        sum += x1;
        sum += x2;
        sum += x3;
        v = metal::float4(x0, x1, x2, x3);
    }

    static QS_DEVICE QS_FORCEINLINE float q8_load_vec8(
        const device bfloat* x,
        thread AffineQmvVec& xv
    ) {
        float sum = 0.0f;
        q8_load_chunk4(x + 0u, xv.v0, sum);
        q8_load_chunk4(x + 4u, xv.v1, sum);
        return sum;
    }

    static QS_DEVICE QS_FORCEINLINE float q8_qdot8_from_u2(
        uint2 w_u2,
        const thread AffineQmvVec& xv,
        float scale,
        float bias,
        float sum
    ) {
        const uchar4 b0 = as_type<uchar4>(w_u2.x);
        const uchar4 b1 = as_type<uchar4>(w_u2.y);
        float accum = 0.0f;
        accum += xv.v0.x * float(b0.x);
        accum += xv.v0.y * float(b0.y);
        accum += xv.v0.z * float(b0.z);
        accum += xv.v0.w * float(b0.w);
        accum += xv.v1.x * float(b1.x);
        accum += xv.v1.y * float(b1.y);
        accum += xv.v1.z * float(b1.z);
        accum += xv.v1.w * float(b1.w);
        return scale * accum + sum * bias;
    }
#endif
};

} // namespace qs_moeu_detail

namespace qs_hooks {

// =============================================================================
// 1. Routed Expert Decoder Hooks (HINT8, HINT4L, oQ4e Q4-G64)
// =============================================================================
// Mid-epilogue hooks (`::qs_hooks::Fwht256RotEpilogue` for HINT8/HINT4L and
// `::qs_hooks::Bf16IdentityEpilogue` for oQ4e) are bound directly from
// `groups/quant/kernels/quant_decoder_hooks.qkh.hpp`.

/// HINT8 Block-256 Rotated INT8 Routed Expert Decoder (`[E, N, K] i8` + `[E, K/256, N] f32`).
struct MoeHint8Decoder {
    QS_STATIC_CONSTEXPR qs_u32 kPack = ::qs_moeu_detail::kPackHint8;
    QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrder = QsReductionOrder::kHint8B256Lane8F32;
    QS_STATIC_CONSTEXPR qs_u32 kDecodeS1SmemBytes = 0u;
    QS_STATIC_CONSTEXPR qs_u32 kDecodeS2SmemBytes = 64u;   // 32 B ex_tg[8] + 32 B sc_tg[8]

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_in[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void s1_gate_up_1tok(
        QS_CONST_REF(Bindings) b,
        uint exp_id,
        uint col,
        uint inter,
        uint k_dim,
        const device bfloat* x_row,
        uint lane_in_row,
        thread float& out_g,
        thread float& out_u
    ) {
        const uint nb = k_dim >> 8u;
        const uint n_tot = inter << 1u;
        const device int8_t* w_base = reinterpret_cast<const device int8_t*>(b.qs__op_w_q);
        const device float* s_base = reinterpret_cast<const device float*>(b.qs__op_w_s);
        const size_t exp_row_g = size_t(exp_id) * size_t(n_tot) + size_t(col);
        const size_t exp_row_u = exp_row_g + size_t(inter);
        const device int8_t* wg_row = w_base + exp_row_g * size_t(k_dim);
        const device int8_t* wu_row = w_base + exp_row_u * size_t(k_dim);
        const device float* sg_base = s_base + size_t(exp_id) * size_t(nb) * size_t(n_tot) + size_t(col);
        const device float* su_base = sg_base + size_t(inter);

        const uint lane_k = lane_in_row << 5u;
        const device uint4* wgp0 = reinterpret_cast<const device uint4*>(wg_row + lane_k);
        const device uint4* wup0 = reinterpret_cast<const device uint4*>(wu_row + lane_k);
        uint4 wg0_cur = wgp0[0], wg1_cur = wgp0[1];
        uint4 wu0_cur = wup0[0], wu1_cur = wup0[1];
        float sg_cur = sg_base[0];
        float su_cur = su_base[0];

        float acc_g = 0.0f;
        float acc_u = 0.0f;
        for (uint blk = 0u; blk < nb; ++blk) {
            uint4 wg0_nxt = uint4(0u), wg1_nxt = uint4(0u);
            uint4 wu0_nxt = uint4(0u), wu1_nxt = uint4(0u);
            float sg_nxt = 0.0f, su_nxt = 0.0f;
            const uint blk_nxt = blk + 1u;
            if (blk_nxt < nb) {
                const uint k_nxt = (blk_nxt << 8u) + lane_k;
                const device uint4* wgp_n = reinterpret_cast<const device uint4*>(wg_row + k_nxt);
                const device uint4* wup_n = reinterpret_cast<const device uint4*>(wu_row + k_nxt);
                wg0_nxt = wgp_n[0]; wg1_nxt = wgp_n[1];
                wu0_nxt = wup_n[0]; wu1_nxt = wup_n[1];
                const uint s_nxt = blk_nxt * n_tot;
                sg_nxt = sg_base[s_nxt];
                su_nxt = su_base[s_nxt];
            }

            const uint k_off = (blk << 8u) + lane_k;
            metal::float4 x0, x1, x2, x3;
            ::qs_moeu_detail::CommonMath::load_x16_bf16(x_row + k_off, x0, x1, x2, x3);
            const float dg0 = ::qs_moeu_detail::CommonMath::dot16_i8_u4(wg0_cur, x0, x1, x2, x3);
            const float du0 = ::qs_moeu_detail::CommonMath::dot16_i8_u4(wu0_cur, x0, x1, x2, x3);

            ::qs_moeu_detail::CommonMath::load_x16_bf16(x_row + k_off + 16u, x0, x1, x2, x3);
            const float dg1 = ::qs_moeu_detail::CommonMath::dot16_i8_u4(wg1_cur, x0, x1, x2, x3);
            const float du1 = ::qs_moeu_detail::CommonMath::dot16_i8_u4(wu1_cur, x0, x1, x2, x3);

            acc_g = metal::fma(dg0 + dg1, sg_cur, acc_g);
            acc_u = metal::fma(du0 + du1, su_cur, acc_u);

            wg0_cur = wg0_nxt; wg1_cur = wg1_nxt;
            wu0_cur = wu0_nxt; wu1_cur = wu1_nxt;
            sg_cur = sg_nxt; su_cur = su_nxt;
        }
        out_g = ::qs_moeu_detail::CommonMath::reduce_xor8(acc_g);
        out_u = ::qs_moeu_detail::CommonMath::reduce_xor8(acc_u);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float s2_routed_lane_acc(
        QS_CONST_REF(Bindings) b,
        uint exp_id,
        uint col,
        uint h_dim,
        uint inter,
        const device bfloat* act_row,
        uint lane_in_row
    ) {
        const uint nb = inter >> 8u;
        const size_t global_row = size_t(exp_id) * size_t(h_dim) + size_t(col);
        const device int8_t* w_row = reinterpret_cast<const device int8_t*>(b.qs__op_w_q) + global_row * size_t(inter);
        const device float* s_base = reinterpret_cast<const device float*>(b.qs__op_w_s) +
                                     size_t(exp_id) * size_t(nb) * size_t(h_dim) + size_t(col);
        const uint lane_k = lane_in_row << 5u;
        float acc = 0.0f;
        for (uint blk = 0u; blk < nb; ++blk) {
            const uint k_off = (blk << 8u) + lane_k;
            const device uint4* wp = reinterpret_cast<const device uint4*>(w_row + k_off);
            const uint4 w4_0 = wp[0];
            const uint4 w4_1 = wp[1];
            metal::float4 x0, x1, x2, x3;
            ::qs_moeu_detail::CommonMath::load_x16_bf16(act_row + k_off, x0, x1, x2, x3);
            const float d0 = ::qs_moeu_detail::CommonMath::dot16_i8_u4(w4_0, x0, x1, x2, x3);
            ::qs_moeu_detail::CommonMath::load_x16_bf16(act_row + k_off + 16u, x0, x1, x2, x3);
            const float d1 = ::qs_moeu_detail::CommonMath::dot16_i8_u4(w4_1, x0, x1, x2, x3);
            acc = metal::fma(d0 + d1, s_base[blk * h_dim], acc);
        }
        return acc;
    }
#endif
};

/// Level sources for HINT4's 16-weight groups. All share ONE `MoeHint4G16Decoder<LevelsT>` core; only the
/// level formula and selector load width (`kMs8Bit`: 4-bit packed `u64` vs 8-bit `u8`) vary.
/// `Hint4TableLevels`: HINT4L, the 16 x 16 table staged in threadgroup memory.
struct Hint4TableLevels {
    QS_STATIC_CONSTEXPR bool kUsesTable = true;
    QS_STATIC_CONSTEXPR bool kMs8Bit = false;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 4u;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE float dot16_s1(
        uint2 pw, ulong m64, uint sub, const threadgroup float* lut_tg,
        metal::float4 x0, metal::float4 x1, metal::float4 x2, metal::float4 x3
    ) {
        return ::qs_moeu_detail::CommonMath::h4_s1_dot16_tg_f32_regs(pw, m64, sub, lut_tg, x0, x1, x2, x3);
    }
    template <typename ActPtr>
    static QS_DEVICE QS_FORCEINLINE float dot16_s2(
        ActPtr act_row, uint k0, uint2 pw, ulong m64, uint sub, const threadgroup float* lut_tg
    ) {
        metal::float4 w0, w1, w2, w3;
        ::qs_moeu_detail::CommonMath::decode_h4_tg_16(pw, m64, sub, lut_tg, w0, w1, w2, w3);
        return ::qs_moeu_detail::CommonMath::h4_s2_dot16(act_row + k0, w0, w1, w2, w3);
    }
#endif
};

/// `Hint4HalfBitsS16D16Levels`: HINT4v2 (16s x 16d, 4.625 bpw). Delegates to `Hint4v2S16D16Params` + `HalfBitsDecode`.
struct Hint4HalfBitsS16D16Levels {
    QS_STATIC_CONSTEXPR bool kUsesTable = false;
    QS_STATIC_CONSTEXPR bool kMs8Bit = Hint4v2S16D16Params::kMs8Bit;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 4u;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE float dot16_s1(
        uint2 pw, uint sel, uint, const threadgroup float*,
        metal::float4 x0, metal::float4 x1, metal::float4 x2, metal::float4 x3
    ) {
        float s, d;
        Hint4v2S16D16Params::decode_sd(sel, s, d);
        metal::float4 w0, w1, w2, w3;
        HalfBitsDecode::decode8_scale_shift_raw(pw.x, s, d, w0, w1);
        HalfBitsDecode::decode8_scale_shift_raw(pw.y, s, d, w2, w3);
        return ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3);
    }
    template <typename ActPtr>
    static QS_DEVICE QS_FORCEINLINE float dot16_s2(
        ActPtr act_row, uint k0, uint2 pw, uchar sel, uint, const threadgroup float*
    ) {
        float s, d;
        Hint4v2S16D16Params::decode_sd(uint(sel), s, d);
        metal::float4 w0, w1, w2, w3;
        HalfBitsDecode::decode8_scale_shift_raw(pw.x, s, d, w0, w1);
        HalfBitsDecode::decode8_scale_shift_raw(pw.y, s, d, w2, w3);
        return ::qs_moeu_detail::CommonMath::h4_s2_dot16(act_row + k0, w0, w1, w2, w3);
    }
#endif
};

/// `HintV2PlaneLevels<Bits>`: width-parameterized HINT v2 (`b256-plane`) for `Bits` in `{2, 3, 5, 6}`.
/// Uses `Plane::Sel16` and `Plane::decode16_canonical` (`+0.0`-canonical for widths with `-0.0` pairs;
/// zero-overhead direct alias for HINT2 which has 0 `-0.0` pairs) matching `#301` `decode_packed`.
template <qs_u32 Bits>
struct HintV2PlaneLevels {
    typedef HalfBitsPlaneDecode<Bits> Plane;
    QS_STATIC_CONSTEXPR bool kUsesTable = false;
    QS_STATIC_CONSTEXPR bool kMs8Bit = true;
    QS_STATIC_CONSTEXPR qs_u32 kBits = Bits;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE float dot16_s1(
        typename Plane::Pack16 pw, typename Plane::Sel16 sel, uint, const threadgroup float*,
        metal::float4 x0, metal::float4 x1, metal::float4 x2, metal::float4 x3
    ) {
        metal::float4 w0, w1, w2, w3;
        Plane::decode16_canonical(pw, sel, w0, w1, w2, w3);
        return ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3);
    }
    template <typename ActPtr>
    static QS_DEVICE QS_FORCEINLINE float dot16_s2(
        ActPtr act_row, uint k0, typename Plane::Pack16 pw, typename Plane::Sel16 sel, uint, const threadgroup float*
    ) {
        metal::float4 w0, w1, w2, w3;
        Plane::decode16_canonical(pw, sel, w0, w1, w2, w3);
        return ::qs_moeu_detail::CommonMath::h4_s2_dot16(act_row + k0, w0, w1, w2, w3);
    }
#endif
};

/// HINT4 G16 packed 4-bit routed expert decoder (`[E, N, K/2] u8`, `[E, N, NB] u64` or `[E, N, K/16] u8`, `[E, N, NB] f32`),
/// one shared loop for all level sources (parameterized on `LevelsT::kBits` for `b256-plane` widths `{2, 3, 4, 5, 6}`).
template <typename LevelsT>
struct MoeHint4G16Decoder {
    using Levels = LevelsT;
    QS_STATIC_CONSTEXPR qs_u32 kPack = ::qs_moeu_detail::kPackHint4l;
    QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrder = QsReductionOrder::kHint4lG16B256F32;
    QS_STATIC_CONSTEXPR qs_u32 kDecodeS1SmemBytes = LevelsT::kUsesTable ? 1024u : 0u; // lut_tg[256]
    QS_STATIC_CONSTEXPR qs_u32 kDecodeS2SmemBytes = kDecodeS1SmemBytes + 64u; // table + 32 B ex_tg + 32 B sc_tg

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_in[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::float4 s1_gate_up_2rows(
        QS_CONST_REF(Bindings) b,
        uint exp_id,
        uint col0,
        uint inter,
        uint k_dim,
        const device bfloat* x_row,
        const threadgroup float* lut_tg,
        uint lane
    ) {
        if constexpr (LevelsT::kBits == 4u && LevelsT::kMs8Bit) {
            typedef typename ::qs_moeu_detail::Hint4MsTypes<true>::s1_t MsS1T;
            const uint nb = k_dim >> 8u;
            const uint n_tot = inter << 1u;
            const uint k_half = k_dim >> 1u;
            const size_t row_g0 = size_t(exp_id) * size_t(n_tot) + size_t(col0);
            const uint blk4 = lane >> 3u;
            const uint chunk32 = lane & 7u;
            const uint w_lane_off = (blk4 << 7u) + (chunk32 << 4u);
            const uint x_lane_off = (blk4 << 8u) + (chunk32 << 5u);
            const uint sub0 = chunk32 << 1u;
            const uint sub1 = sub0 + 1u;
            const size_t ms_stride = size_t(nb << 3u);
            const size_t u_w_off = size_t(inter) * size_t(k_half);
            const size_t u_ms_off = size_t(inter) * ms_stride;
            const size_t u_ws_off = size_t(inter) * size_t(nb);
            const device uchar* wg0_base = reinterpret_cast<const device uchar*>(b.qs__op_w_q) + row_g0 * size_t(k_half) + w_lane_off;
            const device MsS1T* msg0_base = reinterpret_cast<const device MsS1T*>(b.qs__op_w_ms) + row_g0 * ms_stride + (blk4 << 3u) + chunk32;
            const device float* wsg0_base = reinterpret_cast<const device float*>(b.qs__op_w_s) + row_g0 * size_t(nb) + blk4;

            float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
            for (uint g0 = 0u; g0 < nb; g0 += 4u) {
                const uint w_off = g0 << 7u;
                const uint ms_off = g0 << 3u;
                const uint4 pwg0 = *reinterpret_cast<const device uint4*>(wg0_base + w_off);
                const uint4 pwu0 = *reinterpret_cast<const device uint4*>(wg0_base + u_w_off + w_off);
                const uint4 pwg1 = *reinterpret_cast<const device uint4*>(wg0_base + size_t(k_half) + w_off);
                const uint4 pwu1 = *reinterpret_cast<const device uint4*>(wg0_base + u_w_off + size_t(k_half) + w_off);
                const MsS1T mg0 = msg0_base[ms_off];
                const MsS1T mu0 = msg0_base[u_ms_off + ms_off];
                const MsS1T mg1 = msg0_base[ms_stride + ms_off];
                const MsS1T mu1 = msg0_base[u_ms_off + ms_stride + ms_off];
                const float sg0 = wsg0_base[g0];
                const float su0 = wsg0_base[u_ws_off + g0];
                const float sg1 = wsg0_base[size_t(nb) + g0];
                const float su1 = wsg0_base[u_ws_off + size_t(nb) + g0];

                const device bfloat* xp = x_row + (g0 << 8u) + x_lane_off;
                metal::float4 x0, x1, x2, x3;
                ::qs_moeu_detail::CommonMath::load_x16_bf16(xp, x0, x1, x2, x3);
                const float dg0a = LevelsT::dot16_s1(pwg0.xy, uint(mg0 & 0xFFu), sub0, lut_tg, x0, x1, x2, x3);
                const float du0a = LevelsT::dot16_s1(pwu0.xy, uint(mu0 & 0xFFu), sub0, lut_tg, x0, x1, x2, x3);
                const float dg1a = LevelsT::dot16_s1(pwg1.xy, uint(mg1 & 0xFFu), sub0, lut_tg, x0, x1, x2, x3);
                const float du1a = LevelsT::dot16_s1(pwu1.xy, uint(mu1 & 0xFFu), sub0, lut_tg, x0, x1, x2, x3);

                ::qs_moeu_detail::CommonMath::load_x16_bf16(xp + 16u, x0, x1, x2, x3);
                const float dg0b = LevelsT::dot16_s1(pwg0.zw, uint(mg0 >> 8u), sub1, lut_tg, x0, x1, x2, x3);
                const float du0b = LevelsT::dot16_s1(pwu0.zw, uint(mu0 >> 8u), sub1, lut_tg, x0, x1, x2, x3);
                const float dg1b = LevelsT::dot16_s1(pwg1.zw, uint(mg1 >> 8u), sub1, lut_tg, x0, x1, x2, x3);
                const float du1b = LevelsT::dot16_s1(pwu1.zw, uint(mu1 >> 8u), sub1, lut_tg, x0, x1, x2, x3);

                ag0 = metal::fma(dg0a + dg0b, sg0, ag0);
                au0 = metal::fma(du0a + du0b, su0, au0);
                ag1 = metal::fma(dg1a + dg1b, sg1, ag1);
                au1 = metal::fma(du1a + du1b, su1, au1);
            }
            return metal::float4(metal::simd_sum(ag0), metal::simd_sum(au0), metal::simd_sum(ag1), metal::simd_sum(au1));
        } else {
            float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
            s1_gate_up_1tok(b, exp_id, col0, inter, k_dim, x_row, lut_tg, lane, g0, u0, true);
            s1_gate_up_1tok(b, exp_id, col0 + 1u, inter, k_dim, x_row, lut_tg, lane, g1, u1, true);
            return metal::float4(g0, u0, g1, u1);
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void s1_gate_up_1tok(
        QS_CONST_REF(Bindings) b,
        uint exp_id,
        uint col,
        uint inter,
        uint k_dim,
        const device bfloat* x_row,
        const threadgroup float* lut_tg,
        uint lane,
        thread float& out_g,
        thread float& out_u,
        bool no_prefetch = false
    ) {
        if constexpr (LevelsT::kBits == 4u) {
        typedef typename ::qs_moeu_detail::Hint4MsTypes<LevelsT::kMs8Bit>::s1_t MsS1T;
        const uint nb = k_dim >> 8u;
        const uint n_tot = inter << 1u;
        const uint k_half = k_dim >> 1u;
        const size_t row_g = size_t(exp_id) * size_t(n_tot) + size_t(col);
        const size_t row_u = row_g + size_t(inter);
        const device uchar* wg_row = reinterpret_cast<const device uchar*>(b.qs__op_w_q) + row_g * size_t(k_half);
        const device uchar* wu_row = reinterpret_cast<const device uchar*>(b.qs__op_w_q) + row_u * size_t(k_half);
        const size_t ms_stride = LevelsT::kMs8Bit ? size_t(nb << 3u) : size_t(nb);
        const device MsS1T* msg = reinterpret_cast<const device MsS1T*>(b.qs__op_w_ms) + row_g * ms_stride;
        const device MsS1T* msu = reinterpret_cast<const device MsS1T*>(b.qs__op_w_ms) + row_u * ms_stride;
        const device float* wsg = reinterpret_cast<const device float*>(b.qs__op_w_s) + row_g * size_t(nb);
        const device float* wsu = reinterpret_cast<const device float*>(b.qs__op_w_s) + row_u * size_t(nb);

        const uint blk4 = lane >> 3u;
        const uint chunk32 = lane & 7u;
        const uint w_lane_off = (blk4 << 7u) + (chunk32 << 4u);
        const uint x_lane_off = (blk4 << 8u) + (chunk32 << 5u);
        const uint sub0 = chunk32 << 1u;
        const uint sub1 = sub0 + 1u;

        if (LevelsT::kMs8Bit && no_prefetch) {
            // Non-prefetch `g0 += 4` loop for `s16d16` verify (`M = 2..16`, `c4` TG=(32,4,1)):
            // frees software-prefetch registers across K=2048 while preserving exact 0-ULP order.
            float acc_g = 0.0f;
            float acc_u = 0.0f;
            for (uint g0 = 0u; g0 < nb; g0 += 4u) {
                const uint g = g0 + blk4;
                const uint w_off = (g0 << 7u) + w_lane_off;
                const uint ms_off = (g << 3u) + chunk32;
                const uint4 pwg_cur = *reinterpret_cast<const device uint4*>(wg_row + w_off);
                const uint4 pwu_cur = *reinterpret_cast<const device uint4*>(wu_row + w_off);
                const MsS1T msg_cur = msg[ms_off];
                const MsS1T msu_cur = msu[ms_off];
                const float wsg_cur = wsg[g];
                const float wsu_cur = wsu[g];

                const device bfloat* xp = x_row + (g0 << 8u) + x_lane_off;
                metal::float4 x0, x1, x2, x3;
                ::qs_moeu_detail::CommonMath::load_x16_bf16(xp, x0, x1, x2, x3);
                const float dg0 = LevelsT::dot16_s1(pwg_cur.xy, uint(msg_cur & 0xFFu), sub0, lut_tg, x0, x1, x2, x3);
                const float du0 = LevelsT::dot16_s1(pwu_cur.xy, uint(msu_cur & 0xFFu), sub0, lut_tg, x0, x1, x2, x3);

                ::qs_moeu_detail::CommonMath::load_x16_bf16(xp + 16u, x0, x1, x2, x3);
                const float dg1 = LevelsT::dot16_s1(pwg_cur.zw, uint(msg_cur >> 8u), sub1, lut_tg, x0, x1, x2, x3);
                const float du1 = LevelsT::dot16_s1(pwu_cur.zw, uint(msu_cur >> 8u), sub1, lut_tg, x0, x1, x2, x3);

                acc_g = metal::fma(dg0 + dg1, wsg_cur, acc_g);
                acc_u = metal::fma(du0 + du1, wsu_cur, acc_u);
            }
            out_g = metal::simd_sum(acc_g);
            out_u = metal::simd_sum(acc_u);
        } else {
            // Exact software double-buffered prefetch matching `Hint4lMoeDecodeS1SharedFastCore`.
            uint4 pwg_cur = *reinterpret_cast<const device uint4*>(wg_row + w_lane_off);
            uint4 pwu_cur = *reinterpret_cast<const device uint4*>(wu_row + w_lane_off);
            const uint ms_init = LevelsT::kMs8Bit ? ((blk4 << 3u) + chunk32) : blk4;
            MsS1T msg_cur = msg[ms_init];
            MsS1T msu_cur = msu[ms_init];
            float wsg_cur = wsg[blk4];
            float wsu_cur = wsu[blk4];

            float acc_g = 0.0f;
            float acc_u = 0.0f;
            for (uint g0 = 0u; g0 < nb; g0 += 4u) {
                uint4 pwg_nxt = uint4(0u);
                uint4 pwu_nxt = uint4(0u);
                MsS1T msg_nxt = MsS1T(0);
                MsS1T msu_nxt = MsS1T(0);
                float wsg_nxt = 0.0f;
                float wsu_nxt = 0.0f;
                const uint g0_nxt = g0 + 4u;
                if (g0_nxt < nb) {
                    const uint g_nxt = g0_nxt + blk4;
                    const uint w_nxt = (g0_nxt << 7u) + w_lane_off;
                    const uint ms_nxt = LevelsT::kMs8Bit ? ((g_nxt << 3u) + chunk32) : g_nxt;
                    pwg_nxt = *reinterpret_cast<const device uint4*>(wg_row + w_nxt);
                    pwu_nxt = *reinterpret_cast<const device uint4*>(wu_row + w_nxt);
                    msg_nxt = msg[ms_nxt];
                    msu_nxt = msu[ms_nxt];
                    wsg_nxt = wsg[g_nxt];
                    wsu_nxt = wsu[g_nxt];
                }

                const device bfloat* xp = x_row + (g0 << 8u) + x_lane_off;
                metal::float4 x0, x1, x2, x3;
                ::qs_moeu_detail::CommonMath::load_x16_bf16(xp, x0, x1, x2, x3);
                float dg0, du0;
                if constexpr (LevelsT::kMs8Bit) {
                    dg0 = LevelsT::dot16_s1(pwg_cur.xy, uint(msg_cur & 0xFFu), sub0, lut_tg, x0, x1, x2, x3);
                    du0 = LevelsT::dot16_s1(pwu_cur.xy, uint(msu_cur & 0xFFu), sub0, lut_tg, x0, x1, x2, x3);
                } else {
                    dg0 = LevelsT::dot16_s1(pwg_cur.xy, msg_cur, sub0, lut_tg, x0, x1, x2, x3);
                    du0 = LevelsT::dot16_s1(pwu_cur.xy, msu_cur, sub0, lut_tg, x0, x1, x2, x3);
                }

                ::qs_moeu_detail::CommonMath::load_x16_bf16(xp + 16u, x0, x1, x2, x3);
                float dg1, du1;
                if constexpr (LevelsT::kMs8Bit) {
                    dg1 = LevelsT::dot16_s1(pwg_cur.zw, uint(msg_cur >> 8u), sub1, lut_tg, x0, x1, x2, x3);
                    du1 = LevelsT::dot16_s1(pwu_cur.zw, uint(msu_cur >> 8u), sub1, lut_tg, x0, x1, x2, x3);
                } else {
                    dg1 = LevelsT::dot16_s1(pwg_cur.zw, msg_cur, sub1, lut_tg, x0, x1, x2, x3);
                    du1 = LevelsT::dot16_s1(pwu_cur.zw, msu_cur, sub1, lut_tg, x0, x1, x2, x3);
                }

                acc_g = metal::fma(dg0 + dg1, wsg_cur, acc_g);
                acc_u = metal::fma(du0 + du1, wsu_cur, acc_u);

                pwg_cur = pwg_nxt;
                pwu_cur = pwu_nxt;
                msg_cur = msg_nxt;
                msu_cur = msu_nxt;
                wsg_cur = wsg_nxt;
                wsu_cur = wsu_nxt;
            }
            out_g = metal::simd_sum(acc_g);
            out_u = metal::simd_sum(acc_u);
        }
        } else {
            typedef typename LevelsT::Plane Plane;
            typedef typename Plane::Pack32 Pack32;
            typedef typename Plane::Sel32Row Sel32Row;
            typedef typename Plane::SelRow32 SelRow32;
            const uint nb = k_dim >> 8u;
            const uint n_tot = inter << 1u;
            const size_t k_row_bytes = size_t(nb) * size_t(Plane::kBlockBytes);
            const size_t row_g = size_t(exp_id) * size_t(n_tot) + size_t(col);
            const size_t row_u = row_g + size_t(inter);
            const device uchar* wg_row = reinterpret_cast<const device uchar*>(b.qs__op_w_q) + row_g * k_row_bytes;
            const device uchar* wu_row = reinterpret_cast<const device uchar*>(b.qs__op_w_q) + row_u * k_row_bytes;
            const size_t ms_row_stride = Plane::make_sel_row32_stride(nb);
            const device uchar* ms_base = reinterpret_cast<const device uchar*>(b.qs__op_w_ms);
            const SelRow32 msg_row = Plane::make_sel_row32(ms_base, row_g, ms_row_stride);
            const SelRow32 msu_row = Plane::make_sel_row32(ms_base, row_u, ms_row_stride);
            const device float* wsg = reinterpret_cast<const device float*>(b.qs__op_w_s) + row_g * size_t(nb);
            const device float* wsu = reinterpret_cast<const device float*>(b.qs__op_w_s) + row_u * size_t(nb);

            const uint blk4 = lane >> 3u;
            const uint chunk32 = lane & 7u;
            const uint x_lane_off = (blk4 << 8u) + (chunk32 << 5u);
            const uint sub0 = chunk32 << 1u;
            const uint sub1 = sub0 + 1u;

            if (no_prefetch) {
                float acc_g = 0.0f;
                float acc_u = 0.0f;
                for (uint g0 = 0u; g0 < nb; g0 += 4u) {
                    const uint g = g0 + blk4;
                    const typename Plane::Sel32Idx ms_off = Plane::make_sel32_idx(g, chunk32);
                    const Pack32 pwg_cur = Plane::load32(wg_row, g, chunk32);
                    const Pack32 pwu_cur = Plane::load32(wu_row, g, chunk32);
                    const Sel32Row msg_cur = Plane::load_sel32_row(msg_row, ms_off);
                    const Sel32Row msu_cur = Plane::load_sel32_row(msu_row, ms_off);
                    const float wsg_cur = wsg[g];
                    const float wsu_cur = wsu[g];

                    const device bfloat* xp = x_row + (g0 << 8u) + x_lane_off;
                    metal::float4 x0, x1, x2, x3;
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(xp, x0, x1, x2, x3);
                    const auto msg_w = Plane::widen_sel32_row(msg_cur);
                    const float dg0 = LevelsT::dot16_s1(Plane::sub0_of(pwg_cur), Plane::sel0_wide(msg_w), sub0, lut_tg, x0, x1, x2, x3);
                    const auto msu_w = Plane::widen_sel32_row(msu_cur);
                    const float du0 = LevelsT::dot16_s1(Plane::sub0_of(pwu_cur), Plane::sel0_wide(msu_w), sub0, lut_tg, x0, x1, x2, x3);

                    ::qs_moeu_detail::CommonMath::load_x16_bf16(xp + 16u, x0, x1, x2, x3);
                    const float dg1 = LevelsT::dot16_s1(Plane::sub1_of(pwg_cur), Plane::sel1_wide(msg_w), sub1, lut_tg, x0, x1, x2, x3);
                    const float du1 = LevelsT::dot16_s1(Plane::sub1_of(pwu_cur), Plane::sel1_wide(msu_w), sub1, lut_tg, x0, x1, x2, x3);

                    acc_g = metal::fma(dg0 + dg1, wsg_cur, acc_g);
                    acc_u = metal::fma(du0 + du1, wsu_cur, acc_u);
                }
                out_g = metal::simd_sum(acc_g);
                out_u = metal::simd_sum(acc_u);
            } else {
                Pack32 pwg_cur = Plane::load32(wg_row, blk4, chunk32);
                Pack32 pwu_cur = Plane::load32(wu_row, blk4, chunk32);
                const typename Plane::Sel32Idx ms_init = Plane::make_sel32_idx(blk4, chunk32);
                Sel32Row msg_cur = Plane::load_sel32_row(msg_row, ms_init);
                Sel32Row msu_cur = Plane::load_sel32_row(msu_row, ms_init);
                float wsg_cur = wsg[blk4];
                float wsu_cur = wsu[blk4];

                float acc_g = 0.0f;
                float acc_u = 0.0f;
                for (uint g0 = 0u; g0 < nb; g0 += 4u) {
                    Pack32 pwg_nxt = Plane::zero32();
                    Pack32 pwu_nxt = Plane::zero32();
                    Sel32Row msg_nxt = Plane::zero_sel32_row();
                    Sel32Row msu_nxt = Plane::zero_sel32_row();
                    float wsg_nxt = 0.0f;
                    float wsu_nxt = 0.0f;
                    const uint g0_nxt = g0 + 4u;
                    if (g0_nxt < nb) {
                        const uint g_nxt = g0_nxt + blk4;
                        const typename Plane::Sel32Idx ms_nxt = Plane::make_sel32_idx(g_nxt, chunk32);
                        pwg_nxt = Plane::load32(wg_row, g_nxt, chunk32);
                        pwu_nxt = Plane::load32(wu_row, g_nxt, chunk32);
                        msg_nxt = Plane::load_sel32_row(msg_row, ms_nxt);
                        msu_nxt = Plane::load_sel32_row(msu_row, ms_nxt);
                        wsg_nxt = wsg[g_nxt];
                        wsu_nxt = wsu[g_nxt];
                    }

                    const device bfloat* xp = x_row + (g0 << 8u) + x_lane_off;
                    metal::float4 x0, x1, x2, x3;
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(xp, x0, x1, x2, x3);
                    const auto msg_w = Plane::widen_sel32_row(msg_cur);
                    const float dg0 = LevelsT::dot16_s1(Plane::sub0_of(pwg_cur), Plane::sel0_wide(msg_w), sub0, lut_tg, x0, x1, x2, x3);
                    const auto msu_w = Plane::widen_sel32_row(msu_cur);
                    const float du0 = LevelsT::dot16_s1(Plane::sub0_of(pwu_cur), Plane::sel0_wide(msu_w), sub0, lut_tg, x0, x1, x2, x3);

                    ::qs_moeu_detail::CommonMath::load_x16_bf16(xp + 16u, x0, x1, x2, x3);
                    const float dg1 = LevelsT::dot16_s1(Plane::sub1_of(pwg_cur), Plane::sel1_wide(msg_w), sub1, lut_tg, x0, x1, x2, x3);
                    const float du1 = LevelsT::dot16_s1(Plane::sub1_of(pwu_cur), Plane::sel1_wide(msu_w), sub1, lut_tg, x0, x1, x2, x3);

                    acc_g = metal::fma(dg0 + dg1, wsg_cur, acc_g);
                    acc_u = metal::fma(du0 + du1, wsu_cur, acc_u);

                    pwg_cur = pwg_nxt;
                    pwu_cur = pwu_nxt;
                    msg_cur = msg_nxt;
                    msu_cur = msu_nxt;
                    wsg_cur = wsg_nxt;
                    wsu_cur = wsu_nxt;
                }
                out_g = metal::simd_sum(acc_g);
                out_u = metal::simd_sum(acc_u);
            }
        }
    }

    template <typename Bindings, typename ActPtr>
    static QS_DEVICE QS_FORCEINLINE float s2_routed_lane_acc(
        QS_CONST_REF(Bindings) b,
        uint exp_id,
        uint col,
        uint h_dim,
        uint inter,
        ActPtr act_row,
        const threadgroup float* lut_tg,
        uint half_sg,
        uint sub
    ) {
        if constexpr (LevelsT::kBits == 4u) {
        typedef typename ::qs_moeu_detail::Hint4MsTypes<LevelsT::kMs8Bit>::s2_t MsS2T;
        const uint nb = inter >> 8u;
        const size_t row = size_t(exp_id) * size_t(h_dim) + size_t(col);
        const device uchar* w_row = reinterpret_cast<const device uchar*>(b.qs__op_w_q) + row * size_t(inter >> 1u);
        const size_t ms_stride = LevelsT::kMs8Bit ? size_t(nb << 4u) : size_t(nb);
        const device MsS2T* ms_row = reinterpret_cast<const device MsS2T*>(b.qs__op_w_ms) + row * ms_stride;
        const device float* ws_row = reinterpret_cast<const device float*>(b.qs__op_w_s) + row * size_t(nb);
        if (nb == 2u) {
            const uint k0 = (half_sg << 8u) + (sub << 4u);
            const uint2 pw = *reinterpret_cast<const device uint2*>(w_row + (k0 >> 1u));
            const MsS2T ms_val = ms_row[LevelsT::kMs8Bit ? ((half_sg << 4u) + sub) : half_sg];
            return metal::fma(
                LevelsT::dot16_s2(act_row, k0, pw, ms_val, sub, lut_tg),
                ws_row[half_sg],
                0.0f
            );
        }
        float expert_acc = 0.0f;
        for (uint g = half_sg; g < nb; g += 2u) {
            const uint k0 = (g << 8u) + (sub << 4u);
            const uint2 pw = *reinterpret_cast<const device uint2*>(w_row + (k0 >> 1u));
            const MsS2T ms_val = ms_row[LevelsT::kMs8Bit ? ((g << 4u) + sub) : g];
            expert_acc = metal::fma(
                LevelsT::dot16_s2(act_row, k0, pw, ms_val, sub, lut_tg),
                ws_row[g],
                expert_acc
            );
        }
        return expert_acc;
        } else {
            typedef typename LevelsT::Plane Plane;
            const uint nb = inter >> 8u;
            const size_t row = size_t(exp_id) * size_t(h_dim) + size_t(col);
            const device uchar* w_row = reinterpret_cast<const device uchar*>(b.qs__op_w_q) + row * (size_t(nb) * size_t(Plane::kBlockBytes));
            const size_t ms_row_stride = Plane::make_sel_row16_stride(nb);
            const typename Plane::SelRow16 ms_row = Plane::make_sel_row16(reinterpret_cast<const device uchar*>(b.qs__op_w_ms), row, ms_row_stride);
            const device float* ws_row = reinterpret_cast<const device float*>(b.qs__op_w_s) + row * size_t(nb);
            if (nb == 2u) {
                const uint k0 = (half_sg << 8u) + (sub << 4u);
                const typename Plane::Pack16 pw = Plane::load16(w_row, half_sg, sub);
                const typename Plane::Sel16 sel = Plane::load_sel16_row(ms_row, half_sg, sub);
                return metal::fma(
                    LevelsT::dot16_s2(act_row, k0, pw, sel, sub, lut_tg),
                    ws_row[half_sg],
                    0.0f
                );
            }
            float expert_acc = 0.0f;
            for (uint g = half_sg; g < nb; g += 2u) {
                const uint k0 = (g << 8u) + (sub << 4u);
                const typename Plane::Pack16 pw = Plane::load16(w_row, g, sub);
                const typename Plane::Sel16 sel = Plane::load_sel16_row(ms_row, g, sub);
                expert_acc = metal::fma(
                    LevelsT::dot16_s2(act_row, k0, pw, sel, sub, lut_tg),
                    ws_row[g],
                    expert_acc
                );
            }
            return expert_acc;
        }
    }
#endif
};

// The generator declares each hook as a struct of its own, and Metal has no derived structs: a thin struct names the loop.
#define QS_DEFINE_HINT4_DECODER(NAME, LEVELS) \
struct NAME { \
    typedef MoeHint4G16Decoder<LEVELS> Impl; \
    typedef LEVELS Levels; \
    QS_STATIC_CONSTEXPR qs_u32 kPack = Impl::kPack; \
    QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrder = Impl::kReductionOrder; \
    QS_STATIC_CONSTEXPR bool kFuseMidFwht = false; \
    QS_STATIC_CONSTEXPR qs_u32 kDecodeS1SmemBytes = Impl::kDecodeS1SmemBytes; \
    QS_STATIC_CONSTEXPR qs_u32 kDecodeS2SmemBytes = Impl::kDecodeS2SmemBytes; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } \
};

QS_DEFINE_HINT4_DECODER(MoeHint4lDecoder, Hint4TableLevels)
QS_DEFINE_HINT4_DECODER(MoeHint2v2G8M5Decoder, HintV2PlaneLevels<2u>)
QS_DEFINE_HINT4_DECODER(MoeHint4v2S16D16Decoder, Hint4HalfBitsS16D16Levels)
QS_DEFINE_HINT4_DECODER(MoeHint5v2S16D16Decoder, HintV2PlaneLevels<5u>)
QS_DEFINE_HINT4_DECODER(MoeHint6v2S16D16Decoder, HintV2PlaneLevels<6u>)
QS_DEFINE_HINT4_DECODER(MoeHint3v2S16D16Decoder, HintV2PlaneLevels<3u>)

struct MoeHint4v2S16D16MidFusedDecoder {
    typedef MoeHint4G16Decoder<Hint4HalfBitsS16D16Levels> Impl;
    typedef Hint4HalfBitsS16D16Levels Levels;
    QS_STATIC_CONSTEXPR qs_u32 kPack = Impl::kPack;
    QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrder = Impl::kReductionOrder;
    QS_STATIC_CONSTEXPR bool kFuseMidFwht = true;
    QS_STATIC_CONSTEXPR qs_u32 kDecodeS1SmemBytes = 0u;
    QS_STATIC_CONSTEXPR qs_u32 kDecodeS2SmemBytes = 64u + 9216u;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
};

/// oQ4e Affine Q4-G64 Routed Expert Decoder (`[E, N, K/8] u32`, `[E, N, K/64] bf16` scales & biases).
struct MoeAffineQ4G64Decoder {
    QS_STATIC_CONSTEXPR qs_u32 kPack = ::qs_moeu_detail::kPackOq4e;
    QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrder = QsReductionOrder::kAffineG64Quad32;
    QS_STATIC_CONSTEXPR qs_u32 kDecodeS1SmemBytes = 0u;
    // Decode S2: 32 B part (8*2 bf16) + 3 * 2 * 32 * 4 B (sh_lo, sh_hi0, sh_hi1) = 800 B.
    QS_STATIC_CONSTEXPR qs_u32 kDecodeS2SmemBytes = 800u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_in[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::float4 s1_gate_up_2rows(
        QS_CONST_REF(Bindings) b,
        uint exp_id,
        uint col0,
        uint inter,
        uint k_dim,
        const device bfloat* x_row,
        uint lane
    ) {
        const size_t w_stride = size_t(k_dim >> 1u);
        const size_t g_stride = size_t(k_dim >> 6u);
        const size_t n_tot = size_t(inter << 1u);
        const size_t row_g0 = size_t(exp_id) * n_tot + size_t(col0);
        const size_t row_u0 = row_g0 + size_t(inter);
        const uint lane_w = lane << 3u; // 8 bytes = 16 Q4 weights per lane
        const uint lane_g = lane >> 2u; // 4 lanes per group of 64

        const device uint8_t* wb = reinterpret_cast<const device uint8_t*>(b.qs__op_w_q);
        const device bfloat* sb = reinterpret_cast<const device bfloat*>(b.qs__op_w_scales);
        const device bfloat* bb = reinterpret_cast<const device bfloat*>(b.qs__op_w_biases);

        const device uint8_t* wg0 = wb + row_g0 * w_stride + lane_w;
        const device uint8_t* wg1 = wg0 + w_stride;
        const device uint8_t* wu0 = wb + row_u0 * w_stride + lane_w;
        const device uint8_t* wu1 = wu0 + w_stride;

        const device bfloat* sg0 = sb + row_g0 * g_stride + lane_g;
        const device bfloat* sg1 = sg0 + g_stride;
        const device bfloat* su0 = sb + row_u0 * g_stride + lane_g;
        const device bfloat* su1 = su0 + g_stride;

        const device bfloat* bg0 = bb + row_g0 * g_stride + lane_g;
        const device bfloat* bg1 = bg0 + g_stride;
        const device bfloat* bu0 = bb + row_u0 * g_stride + lane_g;
        const device bfloat* bu1 = bu0 + g_stride;

        const device bfloat* xp = x_row + (lane << 4u);
        float rg0 = 0.0f, rg1 = 0.0f, ru0 = 0.0f, ru1 = 0.0f;
        for (uint k = 0u; k < k_dim; k += 512u) {
            ::qs_moeu_detail::CommonMath::AffineQmvVec xv;
            const float sum = ::qs_moeu_detail::CommonMath::q4_load_vec16(xp, xv);
            rg0 += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(*reinterpret_cast<const device uint2*>(wg0), xv, float(sg0[0]), float(bg0[0]), sum);
            rg1 += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(*reinterpret_cast<const device uint2*>(wg1), xv, float(sg1[0]), float(bg1[0]), sum);
            ru0 += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(*reinterpret_cast<const device uint2*>(wu0), xv, float(su0[0]), float(bu0[0]), sum);
            ru1 += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(*reinterpret_cast<const device uint2*>(wu1), xv, float(su1[0]), float(bu1[0]), sum);
            wg0 += 256u; wg1 += 256u; wu0 += 256u; wu1 += 256u;
            sg0 += 8u;   sg1 += 8u;   su0 += 8u;   su1 += 8u;
            bg0 += 8u;   bg1 += 8u;   bu0 += 8u;   bu1 += 8u;
            xp += 512u;
        }
        return metal::float4(metal::simd_sum(rg0), metal::simd_sum(rg1), metal::simd_sum(ru0), metal::simd_sum(ru1));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::float2 s2_down_2rows(
        QS_CONST_REF(Bindings) b,
        uint exp_id,
        uint out_row,
        uint h_dim,
        uint inter,
        const device bfloat* act_row,
        uint lane
    ) {
        const size_t w_stride = size_t(inter >> 1u);
        const size_t g_stride = size_t(inter >> 6u);
        const size_t row0 = size_t(exp_id) * size_t(h_dim) + size_t(out_row);
        const uint lane_w = lane << 3u;
        const uint lane_g = lane >> 2u;

        const device uint8_t* w0 = reinterpret_cast<const device uint8_t*>(b.qs__op_w_q) + row0 * w_stride + lane_w;
        const device uint8_t* w1 = w0 + w_stride;
        const device bfloat* s0 = reinterpret_cast<const device bfloat*>(b.qs__op_w_scales) + row0 * g_stride + lane_g;
        const device bfloat* s1 = s0 + g_stride;
        const device bfloat* b0 = reinterpret_cast<const device bfloat*>(b.qs__op_w_biases) + row0 * g_stride + lane_g;
        const device bfloat* b1 = b0 + g_stride;
        const device bfloat* xp = act_row + (lane << 4u);

        float r0 = 0.0f, r1 = 0.0f;
        for (uint k = 0u; k < inter; k += 512u) {
            ::qs_moeu_detail::CommonMath::AffineQmvVec xv;
            const float sum = ::qs_moeu_detail::CommonMath::q4_load_vec16(xp, xv);
            r0 += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(*reinterpret_cast<const device uint2*>(w0), xv, float(s0[0]), float(b0[0]), sum);
            r1 += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(*reinterpret_cast<const device uint2*>(w1), xv, float(s1[0]), float(b1[0]), sum);
            w0 += 256u; w1 += 256u;
            s0 += 8u;   s1 += 8u;
            b0 += 8u;   b1 += 8u;
            xp += 512u;
        }
        return metal::float2(metal::simd_sum(r0), metal::simd_sum(r1));
    }
#endif
};

// =============================================================================
// 3. Shared Expert Decoder Hooks (HINT8, HINT4L INT8, oQ4e Q8-G128)
// =============================================================================

/// HINT8 Inline Shared Expert Decoder (exact 0-ULP 16-lane `NaxInt8GemvCore` reduction order:
/// each of 8 lanes holds `l16 = l8` (`acc_lo`) and `l16 = l8 + 8` (`acc_hi`), then sums
/// `reduce_xor8(acc_lo) + reduce_xor8(acc_hi)` == exact `xor(1, 2, 4, 8)`).
struct MoeHint8SharedDecoder {
    QS_STATIC_CONSTEXPR qs_u32 kPack = ::qs_moeu_detail::kPackHint8;
    QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrder = QsReductionOrder::kHint8B256Lane16F32;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void s1_gate_up_1tok(
        QS_CONST_REF(Bindings) b,
        uint col,
        uint ns,
        uint k_dim,
        const device bfloat* x_row,
        uint lane_in_row,
        thread float& out_g,
        thread float& out_u
    ) {
        const uint nb = k_dim >> 8u;
        const uint n_tot = ns << 1u;
        const device int8_t* w_base = reinterpret_cast<const device int8_t*>(b.qs__op_w_sgu);
        const device float* s_base = reinterpret_cast<const device float*>(b.qs__op_ws_sgu);
        const device int8_t* wg_row = w_base + size_t(col) * size_t(k_dim);
        const device int8_t* wu_row = wg_row + size_t(ns) * size_t(k_dim);
        const device float* sg_base = s_base + size_t(col);
        const device float* su_base = sg_base + size_t(ns);

        const uint lane_k_lo = lane_in_row << 4u;
        const uint lane_k_hi = lane_k_lo + 128u;
        uint4 wg_lo_cur = *reinterpret_cast<const device uint4*>(wg_row + lane_k_lo);
        uint4 wg_hi_cur = *reinterpret_cast<const device uint4*>(wg_row + lane_k_hi);
        uint4 wu_lo_cur = *reinterpret_cast<const device uint4*>(wu_row + lane_k_lo);
        uint4 wu_hi_cur = *reinterpret_cast<const device uint4*>(wu_row + lane_k_hi);
        float sg_cur = sg_base[0];
        float su_cur = su_base[0];

        float acc_g_lo = 0.0f, acc_g_hi = 0.0f;
        float acc_u_lo = 0.0f, acc_u_hi = 0.0f;
        for (uint blk = 0u; blk < nb; ++blk) {
            uint4 wg_lo_nxt = uint4(0u), wg_hi_nxt = uint4(0u);
            uint4 wu_lo_nxt = uint4(0u), wu_hi_nxt = uint4(0u);
            float sg_nxt = 0.0f, su_nxt = 0.0f;
            const uint blk_nxt = blk + 1u;
            if (blk_nxt < nb) {
                const uint k_lo_nxt = (blk_nxt << 8u) + lane_k_lo;
                const uint k_hi_nxt = k_lo_nxt + 128u;
                wg_lo_nxt = *reinterpret_cast<const device uint4*>(wg_row + k_lo_nxt);
                wg_hi_nxt = *reinterpret_cast<const device uint4*>(wg_row + k_hi_nxt);
                wu_lo_nxt = *reinterpret_cast<const device uint4*>(wu_row + k_lo_nxt);
                wu_hi_nxt = *reinterpret_cast<const device uint4*>(wu_row + k_hi_nxt);
                const uint s_nxt = blk_nxt * n_tot;
                sg_nxt = sg_base[s_nxt];
                su_nxt = su_base[s_nxt];
            }

            const uint k_lo = (blk << 8u) + lane_k_lo;
            const uint k_hi = k_lo + 128u;
            metal::float4 x0, x1, x2, x3;
            ::qs_moeu_detail::CommonMath::load_x16_bf16(x_row + k_lo, x0, x1, x2, x3);
            acc_g_lo = metal::fma(::qs_moeu_detail::CommonMath::dot16_i8_u4_gemv(wg_lo_cur, x0, x1, x2, x3), sg_cur, acc_g_lo);
            acc_u_lo = metal::fma(::qs_moeu_detail::CommonMath::dot16_i8_u4_gemv(wu_lo_cur, x0, x1, x2, x3), su_cur, acc_u_lo);

            ::qs_moeu_detail::CommonMath::load_x16_bf16(x_row + k_hi, x0, x1, x2, x3);
            acc_g_hi = metal::fma(::qs_moeu_detail::CommonMath::dot16_i8_u4_gemv(wg_hi_cur, x0, x1, x2, x3), sg_cur, acc_g_hi);
            acc_u_hi = metal::fma(::qs_moeu_detail::CommonMath::dot16_i8_u4_gemv(wu_hi_cur, x0, x1, x2, x3), su_cur, acc_u_hi);

            wg_lo_cur = wg_lo_nxt; wg_hi_cur = wg_hi_nxt;
            wu_lo_cur = wu_lo_nxt; wu_hi_cur = wu_hi_nxt;
            sg_cur = sg_nxt; su_cur = su_nxt;
        }
        out_g = ::qs_moeu_detail::CommonMath::reduce_xor8(acc_g_lo) +
                ::qs_moeu_detail::CommonMath::reduce_xor8(acc_g_hi);
        out_u = ::qs_moeu_detail::CommonMath::reduce_xor8(acc_u_lo) +
                ::qs_moeu_detail::CommonMath::reduce_xor8(acc_u_hi);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float s2_shared_tot(
        QS_CONST_REF(Bindings) b,
        uint col,
        uint h_dim,
        uint ns,
        const device bfloat* act_row,
        uint lane_in_row
    ) {
        const uint nb = ns >> 8u;
        const device int8_t* w_row = reinterpret_cast<const device int8_t*>(b.qs__op_w_sdn) + size_t(col) * size_t(ns);
        const device float* s_base = reinterpret_cast<const device float*>(b.qs__op_ws_sdn) + size_t(col);
        const uint lane_k_lo = lane_in_row << 4u;
        float acc_lo = 0.0f;
        float acc_hi = 0.0f;
        for (uint blk = 0u; blk < nb; ++blk) {
            const uint k_lo = (blk << 8u) + lane_k_lo;
            const uint k_hi = k_lo + 128u;
            const uint4 w_lo = *reinterpret_cast<const device uint4*>(w_row + k_lo);
            const uint4 w_hi = *reinterpret_cast<const device uint4*>(w_row + k_hi);
            const float ws = s_base[blk * h_dim];
            metal::float4 x0, x1, x2, x3;
            ::qs_moeu_detail::CommonMath::load_x16_bf16(act_row + k_lo, x0, x1, x2, x3);
            acc_lo = metal::fma(::qs_moeu_detail::CommonMath::dot16_i8_u4_gemv(w_lo, x0, x1, x2, x3), ws, acc_lo);
            ::qs_moeu_detail::CommonMath::load_x16_bf16(act_row + k_hi, x0, x1, x2, x3);
            acc_hi = metal::fma(::qs_moeu_detail::CommonMath::dot16_i8_u4_gemv(w_hi, x0, x1, x2, x3), ws, acc_hi);
        }
        return ::qs_moeu_detail::CommonMath::reduce_xor8(acc_lo) +
               ::qs_moeu_detail::CommonMath::reduce_xor8(acc_hi);
    }
#endif
};

/// HINT4L Inline Shared Expert INT8 Decoder (exact 32-lane `Hint4lDecodeS1SharedHook` &
/// `Hint4lMoeDecodeS2WsumInlineSharedCore` arithmetic for 0-ULP parity).
struct MoeHint4lSharedI8Decoder {
    QS_STATIC_CONSTEXPR qs_u32 kPack = ::qs_moeu_detail::kPackHint4l;
    QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrder = QsReductionOrder::kHint4lSharedI8SimdSum;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::float4 s1_gate_up_2rows(
        QS_CONST_REF(Bindings) b,
        uint col0,
        uint ns,
        uint k_dim,
        const device bfloat* x_row,
        uint lane
    ) {
        const uint nb = k_dim >> 8u;
        const uint n_tot = ns << 1u;
        const uint half_sg = lane >> 4u;
        const uint sub = lane & 15u;
        const size_t u_w_off = size_t(ns) * size_t(k_dim);
        const device int8_t* wg0_base = reinterpret_cast<const device int8_t*>(b.qs__op_w_sgu) + size_t(col0) * size_t(k_dim) + (sub << 4u);
        const device float* sg0_col = reinterpret_cast<const device float*>(b.qs__op_ws_sgu) + size_t(col0);

        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        for (uint g = half_sg; g < nb; g += 2u) {
            const uint k_off = g << 8u;
            const uint s_off = g * n_tot;
            const uint4 wqg0 = *reinterpret_cast<const device uint4*>(wg0_base + k_off);
            const uint4 wqu0 = *reinterpret_cast<const device uint4*>(wg0_base + u_w_off + k_off);
            const uint4 wqg1 = *reinterpret_cast<const device uint4*>(wg0_base + size_t(k_dim) + k_off);
            const uint4 wqu1 = *reinterpret_cast<const device uint4*>(wg0_base + u_w_off + size_t(k_dim) + k_off);
            const float sg0 = sg0_col[s_off];
            const float sg1 = sg0_col[s_off + 1u];
            const float su0 = sg0_col[s_off + ns];
            const float su1 = sg0_col[s_off + ns + 1u];

            const device uint4* xu = reinterpret_cast<const device uint4*>(x_row + k_off + (sub << 4u));
            const uint4 u0 = xu[0];
            const uint4 u1 = xu[1];
            const metal::float4 x0 = metal::float4(as_type<metal::vec<bfloat, 4>>(u0.xy));
            const metal::float4 x1 = metal::float4(as_type<metal::vec<bfloat, 4>>(u0.zw));
            const metal::float4 x2 = metal::float4(as_type<metal::vec<bfloat, 4>>(u1.xy));
            const metal::float4 x3 = metal::float4(as_type<metal::vec<bfloat, 4>>(u1.zw));

            float dg0 = metal::dot(metal::float4(as_type<char4>(wqg0.x)), x0) +
                        metal::dot(metal::float4(as_type<char4>(wqg0.y)), x1);
            dg0 += metal::dot(metal::float4(as_type<char4>(wqg0.z)), x2) +
                   metal::dot(metal::float4(as_type<char4>(wqg0.w)), x3);
            ag0 = metal::fma(dg0, sg0, ag0);

            float du0 = metal::dot(metal::float4(as_type<char4>(wqu0.x)), x0) +
                        metal::dot(metal::float4(as_type<char4>(wqu0.y)), x1);
            du0 += metal::dot(metal::float4(as_type<char4>(wqu0.z)), x2) +
                   metal::dot(metal::float4(as_type<char4>(wqu0.w)), x3);
            au0 = metal::fma(du0, su0, au0);

            float dg1 = metal::dot(metal::float4(as_type<char4>(wqg1.x)), x0) +
                        metal::dot(metal::float4(as_type<char4>(wqg1.y)), x1);
            dg1 += metal::dot(metal::float4(as_type<char4>(wqg1.z)), x2) +
                   metal::dot(metal::float4(as_type<char4>(wqg1.w)), x3);
            ag1 = metal::fma(dg1, sg1, ag1);

            float du1 = metal::dot(metal::float4(as_type<char4>(wqu1.x)), x0) +
                        metal::dot(metal::float4(as_type<char4>(wqu1.y)), x1);
            du1 += metal::dot(metal::float4(as_type<char4>(wqu1.z)), x2) +
                   metal::dot(metal::float4(as_type<char4>(wqu1.w)), x3);
            au1 = metal::fma(du1, su1, au1);
        }
        return metal::float4(metal::simd_sum(ag0), metal::simd_sum(au0), metal::simd_sum(ag1), metal::simd_sum(au1));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void s1_gate_up_1tok(
        QS_CONST_REF(Bindings) b,
        uint col,
        uint ns,
        uint k_dim,
        const device bfloat* x_row,
        uint lane,
        thread float& out_g,
        thread float& out_u
    ) {
        const uint nb = k_dim >> 8u;
        const uint n_tot = ns << 1u;
        const uint half_sg = lane >> 4u;
        const uint sub = lane & 15u;
        const device int8_t* w_base = reinterpret_cast<const device int8_t*>(b.qs__op_w_sgu);
        const device float* s_base = reinterpret_cast<const device float*>(b.qs__op_ws_sgu);
        const device int8_t* wg_row = w_base + size_t(col) * size_t(k_dim);
        const device int8_t* wu_row = wg_row + size_t(ns) * size_t(k_dim);
        const device float* sg_col = s_base + size_t(col);
        const device float* su_col = sg_col + size_t(ns);

        const uint k0_init = (half_sg << 8u) + (sub << 4u);
        uint4 wqg_cur = *reinterpret_cast<const device uint4*>(wg_row + k0_init);
        uint4 wqu_cur = *reinterpret_cast<const device uint4*>(wu_row + k0_init);
        float wsg_cur = sg_col[half_sg * n_tot];
        float wsu_cur = su_col[half_sg * n_tot];

        float acc_g = 0.0f;
        float acc_u = 0.0f;
        for (uint g = half_sg; g < nb; g += 2u) {
            uint4 wqg_nxt = uint4(0u);
            uint4 wqu_nxt = uint4(0u);
            float wsg_nxt = 0.0f;
            float wsu_nxt = 0.0f;
            const uint g_nxt = g + 2u;
            if (g_nxt < nb) {
                const uint k0_nxt = (g_nxt << 8u) + (sub << 4u);
                wqg_nxt = *reinterpret_cast<const device uint4*>(wg_row + k0_nxt);
                wqu_nxt = *reinterpret_cast<const device uint4*>(wu_row + k0_nxt);
                const uint s_nxt = g_nxt * n_tot;
                wsg_nxt = sg_col[s_nxt];
                wsu_nxt = su_col[s_nxt];
            }

            const uint k0 = (g << 8u) + (sub << 4u);
            const device uint4* xu = reinterpret_cast<const device uint4*>(x_row + k0);
            const uint4 u0 = xu[0];
            const metal::float4 x0 = metal::float4(as_type<metal::vec<bfloat, 4>>(u0.xy));
            const metal::float4 x1 = metal::float4(as_type<metal::vec<bfloat, 4>>(u0.zw));
            float dg = metal::dot(metal::float4(as_type<char4>(wqg_cur.x)), x0) +
                       metal::dot(metal::float4(as_type<char4>(wqg_cur.y)), x1);
            float du = metal::dot(metal::float4(as_type<char4>(wqu_cur.x)), x0) +
                       metal::dot(metal::float4(as_type<char4>(wqu_cur.y)), x1);
            const uint4 u1 = xu[1];
            const metal::float4 x2 = metal::float4(as_type<metal::vec<bfloat, 4>>(u1.xy));
            const metal::float4 x3 = metal::float4(as_type<metal::vec<bfloat, 4>>(u1.zw));
            dg += metal::dot(metal::float4(as_type<char4>(wqg_cur.z)), x2) +
                  metal::dot(metal::float4(as_type<char4>(wqg_cur.w)), x3);
            du += metal::dot(metal::float4(as_type<char4>(wqu_cur.z)), x2) +
                  metal::dot(metal::float4(as_type<char4>(wqu_cur.w)), x3);
            acc_g = metal::fma(dg, wsg_cur, acc_g);
            acc_u = metal::fma(du, wsu_cur, acc_u);

            wqg_cur = wqg_nxt;
            wqu_cur = wqu_nxt;
            wsg_cur = wsg_nxt;
            wsu_cur = wsu_nxt;
        }
        out_g = metal::simd_sum(acc_g);
        out_u = metal::simd_sum(acc_u);
    }

    template <typename Bindings, typename ActPtr>
    static QS_DEVICE QS_FORCEINLINE float s2_shared_tot(
        QS_CONST_REF(Bindings) b,
        uint col,
        uint h_dim,
        uint ns,
        ActPtr act_row,
        uint half_sg,
        uint sub
    ) {
        const uint nb = ns >> 8u;
        const device int8_t* w_row = reinterpret_cast<const device int8_t*>(b.qs__op_w_sdn) + size_t(col) * size_t(ns);
        const device float* s_col = reinterpret_cast<const device float*>(b.qs__op_ws_sdn) + size_t(col);
        if (nb == 2u) {
            const uint k0 = (half_sg << 8u) + (sub << 4u);
            const uint4 wqs = *reinterpret_cast<const device uint4*>(w_row + k0);
            const metal::float4 w0 = metal::float4(as_type<char4>(wqs.x));
            const metal::float4 w1 = metal::float4(as_type<char4>(wqs.y));
            const metal::float4 w2 = metal::float4(as_type<char4>(wqs.z));
            const metal::float4 w3 = metal::float4(as_type<char4>(wqs.w));
            const float ws_s = s_col[half_sg * h_dim];
            const float d = ::qs_moeu_detail::CommonMath::h4_s2_dot16(act_row + k0, w0, w1, w2, w3);
            return metal::simd_sum(metal::fma(d, ws_s, 0.0f));
        }
        float sh_acc = 0.0f;
        for (uint g = half_sg; g < nb; g += 2u) {
            const uint k0 = (g << 8u) + (sub << 4u);
            const uint4 wqs = *reinterpret_cast<const device uint4*>(w_row + k0);
            const metal::float4 w0 = metal::float4(as_type<char4>(wqs.x));
            const metal::float4 w1 = metal::float4(as_type<char4>(wqs.y));
            const metal::float4 w2 = metal::float4(as_type<char4>(wqs.z));
            const metal::float4 w3 = metal::float4(as_type<char4>(wqs.w));
            const float ws_s = s_col[g * h_dim];
            const float d = ::qs_moeu_detail::CommonMath::h4_s2_dot16(act_row + k0, w0, w1, w2, w3);
            sh_acc = metal::fma(d, ws_s, sh_acc);
        }
        return metal::simd_sum(sh_acc);
    }
#endif
};

/// HINTv2 (`b256-plane`, row-major `[N, K/16]` `u8` `m_scales`, block-major `[K/256, N]` `f32` `w_s`)
/// inline Shared Expert Decoder for `Bits` in `{4, 5, 6}`. Mirrors `MoeHint4lSharedI8Decoder`'s
/// exact 32-lane double-buffered loop and `simd_sum` order with `decode16_canonical` (`+0.0f` under
/// `.mlx_safe`) for 0-ULP bit-for-bit equality against `MoeHint4lSharedI8Decoder` fed `#301`-decoded `int8`.
template <qs_u32 Bits>
struct MoeHintV2SharedDecoderBase {
    typedef HalfBitsPlaneDecode<Bits> Plane;
    QS_STATIC_CONSTEXPR qs_u32 kPack = ::qs_moeu_detail::kPackHint4l;
    QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrder = QsReductionOrder::kHint4lSharedI8SimdSum;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::float4 s1_gate_up_2rows(
        QS_CONST_REF(Bindings) b,
        uint col0,
        uint ns,
        uint k_dim,
        const device bfloat* x_row,
        uint lane
    ) {
        const uint nb = k_dim >> 8u;
        const uint n_tot = ns << 1u;
        const uint half_sg = lane >> 4u;
        const uint sub = lane & 15u;
        const size_t row_w_stride = size_t(nb) * size_t(Plane::kBlockBytes);
        const size_t row_ms_stride = size_t(nb << 4u);
        const size_t u_w_off = size_t(ns) * row_w_stride;
        const size_t u_ms_off = size_t(ns) * row_ms_stride;

        const device uchar* wg0_row = reinterpret_cast<const device uchar*>(b.qs__op_w_sgu) + size_t(col0) * row_w_stride;
        const device uchar* msg0_row = reinterpret_cast<const device uchar*>(b.qs__op_ms_sgu) + size_t(col0) * row_ms_stride;
        const device float* sg0_col = reinterpret_cast<const device float*>(b.qs__op_ws_sgu) + size_t(col0);

        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        for (uint g = half_sg; g < nb; g += 2u) {
            const typename Plane::Pack16 wg0 = Plane::load16(wg0_row, g, sub);
            const typename Plane::Pack16 wu0 = Plane::load16(wg0_row + u_w_off, g, sub);
            const typename Plane::Pack16 wg1 = Plane::load16(wg0_row + row_w_stride, g, sub);
            const typename Plane::Pack16 wu1 = Plane::load16(wg0_row + u_w_off + row_w_stride, g, sub);
            const uint ms_off = (g << 4u) + sub;
            const uchar mg0 = msg0_row[ms_off];
            const uchar mu0 = msg0_row[u_ms_off + ms_off];
            const uchar mg1 = msg0_row[row_ms_stride + ms_off];
            const uchar mu1 = msg0_row[u_ms_off + row_ms_stride + ms_off];
            const uint s_off = g * n_tot;
            const float sg0 = sg0_col[s_off];
            const float sg1 = sg0_col[s_off + 1u];
            const float su0 = sg0_col[s_off + ns];
            const float su1 = sg0_col[s_off + ns + 1u];

            const uint k0 = (g << 8u) + (sub << 4u);
            const device uint4* xu = reinterpret_cast<const device uint4*>(x_row + k0);
            const uint4 u0 = xu[0];
            const uint4 u1 = xu[1];
            const metal::float4 x0 = metal::float4(as_type<metal::vec<bfloat, 4>>(u0.xy));
            const metal::float4 x1 = metal::float4(as_type<metal::vec<bfloat, 4>>(u0.zw));
            const metal::float4 x2 = metal::float4(as_type<metal::vec<bfloat, 4>>(u1.xy));
            const metal::float4 x3 = metal::float4(as_type<metal::vec<bfloat, 4>>(u1.zw));

            metal::float4 w0, w1, w2, w3;
            Plane::decode16_canonical(wg0, mg0, w0, w1, w2, w3);
            float dg0 = metal::dot(w0, x0) + metal::dot(w1, x1);
            dg0 += metal::dot(w2, x2) + metal::dot(w3, x3);
            ag0 = metal::fma(dg0, sg0, ag0);

            Plane::decode16_canonical(wu0, mu0, w0, w1, w2, w3);
            float du0 = metal::dot(w0, x0) + metal::dot(w1, x1);
            du0 += metal::dot(w2, x2) + metal::dot(w3, x3);
            au0 = metal::fma(du0, su0, au0);

            Plane::decode16_canonical(wg1, mg1, w0, w1, w2, w3);
            float dg1 = metal::dot(w0, x0) + metal::dot(w1, x1);
            dg1 += metal::dot(w2, x2) + metal::dot(w3, x3);
            ag1 = metal::fma(dg1, sg1, ag1);

            Plane::decode16_canonical(wu1, mu1, w0, w1, w2, w3);
            float du1 = metal::dot(w0, x0) + metal::dot(w1, x1);
            du1 += metal::dot(w2, x2) + metal::dot(w3, x3);
            au1 = metal::fma(du1, su1, au1);
        }
        return metal::float4(metal::simd_sum(ag0), metal::simd_sum(au0), metal::simd_sum(ag1), metal::simd_sum(au1));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void s1_gate_up_1tok(
        QS_CONST_REF(Bindings) b,
        uint col,
        uint ns,
        uint k_dim,
        const device bfloat* x_row,
        uint lane,
        thread float& out_g,
        thread float& out_u
    ) {
        const uint nb = k_dim >> 8u;
        const uint n_tot = ns << 1u;
        const uint half_sg = lane >> 4u;
        const uint sub = lane & 15u;
        const size_t row_w_stride = size_t(nb) * size_t(Plane::kBlockBytes);
        const size_t row_ms_stride = size_t(nb << 4u);

        const device uchar* w_base = reinterpret_cast<const device uchar*>(b.qs__op_w_sgu);
        const device uchar* ms_base = reinterpret_cast<const device uchar*>(b.qs__op_ms_sgu);
        const device float* s_base = reinterpret_cast<const device float*>(b.qs__op_ws_sgu);
        const device uchar* wg_row = w_base + size_t(col) * row_w_stride;
        const device uchar* wu_row = wg_row + size_t(ns) * row_w_stride;
        const device uchar* msg_row = ms_base + size_t(col) * row_ms_stride;
        const device uchar* msu_row = msg_row + size_t(ns) * row_ms_stride;
        const device float* sg_col = s_base + size_t(col);
        const device float* su_col = sg_col + size_t(ns);

        typename Plane::Pack16 wg_cur = Plane::load16(wg_row, half_sg, sub);
        typename Plane::Pack16 wu_cur = Plane::load16(wu_row, half_sg, sub);
        const uint ms_init = (half_sg << 4u) + sub;
        uchar msg_cur = msg_row[ms_init];
        uchar msu_cur = msu_row[ms_init];
        float wsg_cur = sg_col[half_sg * n_tot];
        float wsu_cur = su_col[half_sg * n_tot];

        float acc_g = 0.0f;
        float acc_u = 0.0f;
        for (uint g = half_sg; g < nb; g += 2u) {
            typename Plane::Pack16 wg_nxt = Plane::zero16();
            typename Plane::Pack16 wu_nxt = Plane::zero16();
            uchar msg_nxt = 0u;
            uchar msu_nxt = 0u;
            float wsg_nxt = 0.0f;
            float wsu_nxt = 0.0f;
            const uint g_nxt = g + 2u;
            if (g_nxt < nb) {
                wg_nxt = Plane::load16(wg_row, g_nxt, sub);
                wu_nxt = Plane::load16(wu_row, g_nxt, sub);
                const uint ms_nxt = (g_nxt << 4u) + sub;
                msg_nxt = msg_row[ms_nxt];
                msu_nxt = msu_row[ms_nxt];
                const uint s_nxt = g_nxt * n_tot;
                wsg_nxt = sg_col[s_nxt];
                wsu_nxt = su_col[s_nxt];
            }

            const uint k0 = (g << 8u) + (sub << 4u);
            const device uint4* xu = reinterpret_cast<const device uint4*>(x_row + k0);
            const uint4 u0 = xu[0];
            const uint4 u1 = xu[1];
            const metal::float4 x0 = metal::float4(as_type<metal::vec<bfloat, 4>>(u0.xy));
            const metal::float4 x1 = metal::float4(as_type<metal::vec<bfloat, 4>>(u0.zw));
            const metal::float4 x2 = metal::float4(as_type<metal::vec<bfloat, 4>>(u1.xy));
            const metal::float4 x3 = metal::float4(as_type<metal::vec<bfloat, 4>>(u1.zw));

            metal::float4 w0, w1, w2, w3;
            Plane::decode16_canonical(wg_cur, msg_cur, w0, w1, w2, w3);
            float dg = metal::dot(w0, x0) + metal::dot(w1, x1);
            dg += metal::dot(w2, x2) + metal::dot(w3, x3);
            acc_g = metal::fma(dg, wsg_cur, acc_g);

            Plane::decode16_canonical(wu_cur, msu_cur, w0, w1, w2, w3);
            float du = metal::dot(w0, x0) + metal::dot(w1, x1);
            du += metal::dot(w2, x2) + metal::dot(w3, x3);
            acc_u = metal::fma(du, wsu_cur, acc_u);

            wg_cur = wg_nxt;
            wu_cur = wu_nxt;
            msg_cur = msg_nxt;
            msu_cur = msu_nxt;
            wsg_cur = wsg_nxt;
            wsu_cur = wsu_nxt;
        }
        out_g = metal::simd_sum(acc_g);
        out_u = metal::simd_sum(acc_u);
    }

    template <typename Bindings, typename ActPtr>
    static QS_DEVICE QS_FORCEINLINE float s2_shared_tot(
        QS_CONST_REF(Bindings) b,
        uint col,
        uint h_dim,
        uint ns,
        ActPtr act_row,
        uint half_sg,
        uint sub
    ) {
        const uint nb = ns >> 8u;
        const device uchar* w_row =
            reinterpret_cast<const device uchar*>(b.qs__op_w_sdn) + size_t(col) * size_t(nb) * size_t(Plane::kBlockBytes);
        const device uchar* ms_row =
            reinterpret_cast<const device uchar*>(b.qs__op_ms_sdn) + size_t(col) * size_t(nb << 4u);
        const device float* s_col = reinterpret_cast<const device float*>(b.qs__op_ws_sdn) + size_t(col);
        if (nb == 2u) {
            const uint k0 = (half_sg << 8u) + (sub << 4u);
            const typename Plane::Pack16 pw = Plane::load16(w_row, half_sg, sub);
            const uchar ms_val = ms_row[(half_sg << 4u) + sub];
            metal::float4 w0, w1, w2, w3;
            Plane::decode16_canonical(pw, ms_val, w0, w1, w2, w3);
            const float ws_s = s_col[half_sg * h_dim];
            const float d = ::qs_moeu_detail::CommonMath::h4_s2_dot16(act_row + k0, w0, w1, w2, w3);
            return metal::simd_sum(metal::fma(d, ws_s, 0.0f));
        }
        float sh_acc = 0.0f;
        for (uint g = half_sg; g < nb; g += 2u) {
            const uint k0 = (g << 8u) + (sub << 4u);
            const typename Plane::Pack16 pw = Plane::load16(w_row, g, sub);
            const uchar ms_val = ms_row[(g << 4u) + sub];
            metal::float4 w0, w1, w2, w3;
            Plane::decode16_canonical(pw, ms_val, w0, w1, w2, w3);
            const float ws_s = s_col[g * h_dim];
            const float d = ::qs_moeu_detail::CommonMath::h4_s2_dot16(act_row + k0, w0, w1, w2, w3);
            sh_acc = metal::fma(d, ws_s, sh_acc);
        }
        return metal::simd_sum(sh_acc);
    }
#endif
};

#define QS_DEFINE_HINT_V2_SHARED_DECODER(NAME, BITS) \
struct NAME { \
    typedef MoeHintV2SharedDecoderBase<BITS> Impl; \
    QS_STATIC_CONSTEXPR qs_u32 kPack = Impl::kPack; \
    QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrder = Impl::kReductionOrder; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) { return Impl::apply(v, ctx); } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE metal::float4 s1_gate_up_2rows( \
        QS_CONST_REF(Bindings) b, uint col0, uint ns, uint k_dim, const device bfloat* x_row, uint lane \
    ) { return Impl::s1_gate_up_2rows(b, col0, ns, k_dim, x_row, lane); } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE void s1_gate_up_1tok( \
        QS_CONST_REF(Bindings) b, uint col, uint ns, uint k_dim, const device bfloat* x_row, \
        uint lane, thread float& out_g, thread float& out_u \
    ) { Impl::s1_gate_up_1tok(b, col, ns, k_dim, x_row, lane, out_g, out_u); } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE float s2_shared_tot( \
        QS_CONST_REF(Bindings) b, uint col, uint h_dim, uint ns, const device bfloat* act_row, \
        uint half_sg, uint sub \
    ) { return Impl::s2_shared_tot(b, col, h_dim, ns, act_row, half_sg, sub); } \
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
QS_DEFINE_HINT_V2_SHARED_DECODER(MoeHint4v2S16D16SharedDecoder, 4u)
QS_DEFINE_HINT_V2_SHARED_DECODER(MoeHint5v2S16D16SharedDecoder, 5u)
QS_DEFINE_HINT_V2_SHARED_DECODER(MoeHint6v2S16D16SharedDecoder, 6u)
#else
struct MoeHint4v2S16D16SharedDecoder {
    QS_STATIC_CONSTEXPR qs_u32 kPack = ::qs_moeu_detail::kPackHint4l;
    QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrder = QsReductionOrder::kHint4lSharedI8SimdSum;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) { (void)ctx; return v; }
};
struct MoeHint5v2S16D16SharedDecoder {
    QS_STATIC_CONSTEXPR qs_u32 kPack = ::qs_moeu_detail::kPackHint4l;
    QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrder = QsReductionOrder::kHint4lSharedI8SimdSum;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) { (void)ctx; return v; }
};
struct MoeHint6v2S16D16SharedDecoder {
    QS_STATIC_CONSTEXPR qs_u32 kPack = ::qs_moeu_detail::kPackHint4l;
    QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrder = QsReductionOrder::kHint4lSharedI8SimdSum;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) { (void)ctx; return v; }
};
#endif

/// oQ4e Affine Q8-G128 Shared Expert Decoder (`sg_w_*`/`su_w_*` on S1, `sd_w_*` with
/// 2-warp K-split rebalance on S2).
struct MoeAffineQ8G128SharedDecoder {
    QS_STATIC_CONSTEXPR qs_u32 kPack = ::qs_moeu_detail::kPackOq4e;
    QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrder = QsReductionOrder::kAffineG128Quad32;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::float4 s1_gate_up_2rows(
        QS_CONST_REF(Bindings) b,
        uint col0,
        uint k_dim,
        const device bfloat* x_row,
        uint lane
    ) {
        const size_t w_stride = size_t(k_dim);
        const size_t g_stride = size_t(k_dim >> 7u);
        const uint lane_w = lane << 3u; // 8 bytes = 8 Q8 weights per lane
        const uint lane_g = lane >> 4u; // 16 lanes per group of 128

        const device uint8_t* wg0 = reinterpret_cast<const device uint8_t*>(b.qs__op_sg_w_q) + size_t(col0) * w_stride + lane_w;
        const device uint8_t* wg1 = wg0 + w_stride;
        const device uint8_t* wu0 = reinterpret_cast<const device uint8_t*>(b.qs__op_su_w_q) + size_t(col0) * w_stride + lane_w;
        const device uint8_t* wu1 = wu0 + w_stride;

        const device bfloat* sg0 = reinterpret_cast<const device bfloat*>(b.qs__op_sg_w_scales) + size_t(col0) * g_stride + lane_g;
        const device bfloat* sg1 = sg0 + g_stride;
        const device bfloat* su0 = reinterpret_cast<const device bfloat*>(b.qs__op_su_w_scales) + size_t(col0) * g_stride + lane_g;
        const device bfloat* su1 = su0 + g_stride;

        const device bfloat* bg0 = reinterpret_cast<const device bfloat*>(b.qs__op_sg_w_biases) + size_t(col0) * g_stride + lane_g;
        const device bfloat* bg1 = bg0 + g_stride;
        const device bfloat* bu0 = reinterpret_cast<const device bfloat*>(b.qs__op_su_w_biases) + size_t(col0) * g_stride + lane_g;
        const device bfloat* bu1 = bu0 + g_stride;

        const device bfloat* xp = x_row + (lane << 3u);
        float rg0 = 0.0f, rg1 = 0.0f, ru0 = 0.0f, ru1 = 0.0f;
        for (uint k = 0u; k < k_dim; k += 256u) {
            ::qs_moeu_detail::CommonMath::AffineQmvVec xv;
            const float sum = ::qs_moeu_detail::CommonMath::q8_load_vec8(xp, xv);
            rg0 += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(*reinterpret_cast<const device uint2*>(wg0), xv, float(sg0[0]), float(bg0[0]), sum);
            rg1 += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(*reinterpret_cast<const device uint2*>(wg1), xv, float(sg1[0]), float(bg1[0]), sum);
            ru0 += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(*reinterpret_cast<const device uint2*>(wu0), xv, float(su0[0]), float(bu0[0]), sum);
            ru1 += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(*reinterpret_cast<const device uint2*>(wu1), xv, float(su1[0]), float(bu1[0]), sum);
            wg0 += 256u; wg1 += 256u; wu0 += 256u; wu1 += 256u;
            sg0 += 2u;   sg1 += 2u;   su0 += 2u;   su1 += 2u;
            bg0 += 2u;   bg1 += 2u;   bu0 += 2u;   bu1 += 2u;
            xp += 256u;
        }
        return metal::float4(metal::simd_sum(rg0), metal::simd_sum(rg1), metal::simd_sum(ru0), metal::simd_sum(ru1));
    }

    // Exact MLX Q8-G64 1-row `shared_expert_gate` (`[1, K]` Q8-G64 dot -> f32) folded into S1!
    // Matches `MlxAffineQ8G64GateLoader::run_gate` (VPT = 8, GS = 64 -> 8 lanes/group, step = 256).
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float s1_gate_q8g64_1tok(
        QS_CONST_REF(Bindings) b,
        uint k_dim,
        const device bfloat* x_row,
        uint lane
    ) {
        const uint lane_w = lane << 3u;
        const uint lane_g = lane >> 3u; // 8 lanes per group of 64
        const device uint8_t* gw = reinterpret_cast<const device uint8_t*>(b.qs__op_g_w_q) + lane_w;
        const device bfloat* gs = reinterpret_cast<const device bfloat*>(b.qs__op_g_w_scales) + lane_g;
        const device bfloat* gb = reinterpret_cast<const device bfloat*>(b.qs__op_g_w_biases) + lane_g;
        const device bfloat* xp = x_row + (lane << 3u);
        float acc = 0.0f;
        for (uint k = 0u; k < k_dim; k += 256u) {
            ::qs_moeu_detail::CommonMath::AffineQmvVec xv;
            const float sum = ::qs_moeu_detail::CommonMath::q8_load_vec8(xp, xv);
            acc += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(*reinterpret_cast<const device uint2*>(gw), xv, float(gs[0]), float(gb[0]), sum);
            gw += 256u;
            gs += 4u;
            gb += 4u;
            xp += 256u;
        }
        return metal::simd_sum(acc);
    }

    // Per-lane partial accumulator over `[k_start, k_end)` WITHOUT `simd_sum`, enabling
    // 2-warp K-split across Warps 8 & 9 with 0-ULP sequential lane order on Warp 0.
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::float2 s2_down_2rows_range_lane(
        QS_CONST_REF(Bindings) b,
        uint out_row,
        uint ns,
        uint k_start,
        uint k_end,
        const device bfloat* act_row,
        uint lane
    ) {
        const size_t w_stride = size_t(ns);
        const size_t g_stride = size_t(ns >> 7u);
        const uint lane_w = lane << 3u;
        const uint lane_g = lane >> 4u;

        const device uint8_t* w0 = reinterpret_cast<const device uint8_t*>(b.qs__op_sd_w_q) + size_t(out_row) * w_stride + k_start + lane_w;
        const device uint8_t* w1 = w0 + w_stride;
        const device bfloat* s0 = reinterpret_cast<const device bfloat*>(b.qs__op_sd_w_scales) + size_t(out_row) * g_stride + (k_start >> 7u) + lane_g;
        const device bfloat* s1 = s0 + g_stride;
        const device bfloat* b0 = reinterpret_cast<const device bfloat*>(b.qs__op_sd_w_biases) + size_t(out_row) * g_stride + (k_start >> 7u) + lane_g;
        const device bfloat* b1 = b0 + g_stride;
        const device bfloat* xp = act_row + k_start + (lane << 3u);

        float r0 = 0.0f, r1 = 0.0f;
        for (uint k = k_start; k < k_end; k += 256u) {
            ::qs_moeu_detail::CommonMath::AffineQmvVec xv;
            const float sum = ::qs_moeu_detail::CommonMath::q8_load_vec8(xp, xv);
            r0 += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(*reinterpret_cast<const device uint2*>(w0), xv, float(s0[0]), float(b0[0]), sum);
            r1 += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(*reinterpret_cast<const device uint2*>(w1), xv, float(s1[0]), float(b1[0]), sum);
            w0 += 256u; w1 += 256u;
            s0 += 2u;   s1 += 2u;
            b0 += 2u;   b1 += 2u;
            xp += 256u;
        }
        return metal::float2(r0, r1);
    }
#endif
};

// =============================================================================
// 4. Output Store & Mid-FWHT Loader Hooks
// =============================================================================

struct MoeUnifiedS1ActStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_act_out[ctx.col_idx] = v;
        return v;
    }
};

struct MoeUnifiedS1Oq4eStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_act_out[ctx.col_idx] = v;
        ctx.qs__op_gate_out[0] = v;
        return v;
    }
};

struct MoeUnifiedS1SwF32Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_sw_out[ctx.col_idx] = qs_bf16_to_f32(v);
        return v;
    }
};

struct MoeUnifiedMidSwF32Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return qs_f32_to_bf16_rne(ctx.qs__op_sw_in[ctx.col_idx]);
    }
};

struct MoeUnifiedBf16OutStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_out[ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

// Unwrap `QsChain<Id, RoutedDecoder, SharedDecoder>` (`.in`) and
// `QsChain<Id, Store, MidEpilogue>` (`.store`).
template <typename T>
struct qs_moeu_in_unwrap;

template <typename Pro, typename RoutedT, typename SharedT>
struct qs_moeu_in_unwrap<::QsChain<Pro, RoutedT, SharedT>> {
    typedef RoutedT routed_t;
    typedef SharedT shared_t;
};

template <typename T>
struct qs_moeu_store_unwrap {
    typedef ::QsIdentityHook router_t;
    typedef T store_t;
    typedef ::qs_hooks::Bf16IdentityEpilogue mid_t;
};

template <typename Pro, typename StoreT, typename MidT>
struct qs_moeu_store_unwrap<::QsChain<Pro, StoreT, MidT>> {
    typedef Pro router_t;
    typedef StoreT store_t;
    typedef MidT mid_t;
};

template <typename RouterT>
struct qs_moeu_router_dispatch {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint resolve_exp_id(
        QS_CONST_REF(Bindings) b,
        uint tok,
        uint slot,
        uint pair,
        uint e_dim,
        uint lane,
        bool write_out
    ) {
        return RouterT::resolve_exp_id(b, tok, slot, pair, e_dim, lane, write_out);
    }
#endif
};

template <>
struct qs_moeu_router_dispatch<::QsIdentityHook> {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint resolve_exp_id(
        QS_CONST_REF(Bindings) b,
        uint tok,
        uint slot,
        uint pair,
        uint e_dim,
        uint lane,
        bool write_out
    ) {
        (void)tok;
        (void)slot;
        (void)e_dim;
        (void)lane;
        (void)write_out;
        return b.qs__op_inds[pair];
    }
#endif
};

// =============================================================================
// Core 1: Unified MoE Decode / Form-2 Verify Stage-1 + Inline Shared
// =============================================================================
//   - HINT4L (Form 2, `M = 1..16`): `TG = (32, 2, 1)` = 64 threads (2 cols/TG = 1 `(gate, up)` pair/SG),
//             adjacent-row grid `(M, ceilDiv(max(INTER, NS), 2), 9)` (`tok = blockIdx.x`, zero div/mod),
//             `1024 B` SMEM (`lut_tg[256]`, 1 barrier on routed TGs matching S2)
//   - HINT8  (Form 2, `M = 1..16`): `TG = (32, 2, 1)` = 64 threads (8 cols/TG = 4 `(gate, up)` pairs/SG),
//             adjacent-row grid `(M, ceilDiv(max(INTER, NS), 8), 9)` (`tok = blockIdx.x`, zero div/mod),
//             `0 B` SMEM, `0` barriers
//   - oQ4e   (Form 1, `M = 1` ONLY): `TG = (32, 2, 1)` = 64 threads (4 cols/TG = 2 `(gate, up)` pairs/SG),
//             `grid = (ceilDiv(max(INTER, NS), 4) + 1, 9, 1)`, `0 B` SMEM, `0` barriers
// Output:
//   - HINT8 / HINT4L: `sw_out` f32 (`swiglu_f32_hint`, `18 KiB * M` SLC -> followed by `MoeUnifiedMidFwht256Core`)
//   - oQ4e          : `act_out` bf16 (`swiglu_bf16_mlx` directly, 2 dispatches total!)
struct MoeUnifiedDecodeS1Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return qs_moeu_in_unwrap<typename Binding::in_t>::routed_t::kDecodeS1SmemBytes;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_impl(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        #pragma clang fp reassociate(off)
        (void)p;
        (void)smem;
        typedef typename qs_moeu_in_unwrap<typename Binding::in_t>::routed_t RoutedDecoder;
        typedef typename qs_moeu_in_unwrap<typename Binding::in_t>::shared_t SharedDecoder;
        typedef typename qs_moeu_store_unwrap<typename Binding::store_t>::router_t RouterPrologue;
        typedef typename qs_moeu_store_unwrap<typename Binding::store_t>::mid_t MidEpilogue;

        constexpr uint TOPK = 8u;
        const uint k_dim = tnx_fc_moeu_s1_k;
        const uint inter = tnx_fc_moeu_s1_inter;
        const uint ns = tnx_fc_moeu_s1_ns;
        const uint e_dim = tnx_fc_moeu_s1_e;

        const uint sgid = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();

        if constexpr (MidEpilogue::kNeedsRot) {
            // Form 2 (`HINT8` & `HINT4L`, `M = 1..16`): adjacent-row grid `(M, n_blocks, TOPK + 1)`.
            // X-fastest places all `M` tokens for `(slot, n_blk)` contiguous in 1D dispatch order
            // for L1/SLC reuse on shared & repeated routed experts, with zero integer div/mod.
            const uint m_rows = tnx_fc_moeu_s1_m;
            const uint tok = (m_rows == 1u) ? 0u : QS_BLOCK_IDX_X();
            const uint tile_x = QS_BLOCK_IDX_Y();
            const uint slot = QS_BLOCK_IDX_Z();
            const bool is_shared = (slot >= TOPK);
            const uint pair = (tok << 3u) + slot;

            const device bfloat* x_row = reinterpret_cast<const device bfloat*>(b.qs__op_x_in) +
                                         size_t(tok) * size_t(k_dim);
            device float* sw_out = reinterpret_cast<device float*>(b.qs__op_sw_out);
            const size_t dst_row_off = is_shared
                ? (size_t(m_rows << 3u) * size_t(inter) + size_t(tok) * size_t(ns))
                : (size_t(pair) * size_t(inter));
            const uint dim_lim = is_shared ? ns : inter;

            if constexpr (RoutedDecoder::kPack == ::qs_moeu_detail::kPackHint8) {
                // HINT8: TG = (32, 2, 1), 8 lanes/col -> 4 cols/SG = 8 cols/TG (`576 * M` TGs at INTER=512).
                const uint row_in_sg = lane >> 3u;
                const uint lane_in_row = lane & 7u;
                const uint col = (tile_x << 3u) + (sgid << 2u) + row_in_sg;
                if (col >= dim_lim) return;

                if (is_shared) {
                    float g_val = 0.0f, u_val = 0.0f;
                    SharedDecoder::s1_gate_up_1tok(b, col, ns, k_dim, x_row, lane_in_row, g_val, u_val);
                    if (lane_in_row == 0u) {
                        sw_out[dst_row_off + size_t(col)] = ::qs_moeu_detail::CommonMath::swiglu_f32_hint(g_val, u_val);
                    }
                } else {
                    const uint exp_id = qs_moeu_router_dispatch<RouterPrologue>::resolve_exp_id(
                        b, tok, slot, pair, e_dim, lane, (tile_x == 0u && slot == 0u && sgid == 0u)
                    );
                    if (exp_id >= e_dim) {
                        if (lane_in_row == 0u) sw_out[dst_row_off + size_t(col)] = 0.0f;
                        return;
                    }
                    float g_val = 0.0f, u_val = 0.0f;
                    RoutedDecoder::s1_gate_up_1tok(b, exp_id, col, inter, k_dim, x_row, lane_in_row, g_val, u_val);
                    if (lane_in_row == 0u) {
                        sw_out[dst_row_off + size_t(col)] = ::qs_moeu_detail::CommonMath::swiglu_f32_hint(g_val, u_val);
                    }
                }
            } else if constexpr (RoutedDecoder::Levels::kMs8Bit) {
                // HINTv2 (s16d16 / g8m5):
                // - M = 1 (FC_S1_H4_COLS == 2): TG = (32, 2, 1), 2 SGs x 2 cols/SG = 4 cols/TG (`1,152` TGs at INTER=512, matching oQ4e S1).
                // - M = 2..16 (FC_S1_H4_COLS == 4): TG = (32, 4, 1), 4 SGs x 1 col/SG = 4 cols/TG without prefetch (byte-identical).
                if (tnx_fc_moeu_s1_h4_cols == 4u) {
                    const uint col = (tile_x << 2u) + sgid;
                    if (is_shared) {
                        if (col >= dim_lim) return;
                        float g_val = 0.0f, u_val = 0.0f;
                        SharedDecoder::s1_gate_up_1tok(b, col, ns, k_dim, x_row, lane, g_val, u_val);
                        if (lane == 0u) {
                            sw_out[dst_row_off + size_t(col)] = ::qs_moeu_detail::CommonMath::swiglu_f32_hint(g_val, u_val);
                        }
                    } else {
                        if (col >= dim_lim) return;
                        const uint exp_id = qs_moeu_router_dispatch<RouterPrologue>::resolve_exp_id(
                            b, tok, slot, pair, e_dim, lane, (tile_x == 0u && slot == 0u && sgid == 0u)
                        );
                        if (exp_id >= e_dim) {
                            if (lane == 0u) sw_out[dst_row_off + size_t(col)] = 0.0f;
                            return;
                        }
                        float g_val = 0.0f, u_val = 0.0f;
                        RoutedDecoder::Impl::s1_gate_up_1tok(b, exp_id, col, inter, k_dim, x_row, nullptr, lane, g_val, u_val, true);
                        if (lane == 0u) {
                            sw_out[dst_row_off + size_t(col)] = ::qs_moeu_detail::CommonMath::swiglu_f32_hint(g_val, u_val);
                        }
                    }
                } else {
                    const uint col0 = (tile_x << 2u) + (sgid << 1u);
                    if (col0 >= dim_lim) return;
                    const bool has_pair = ((dim_lim & 1u) == 0u) || ((col0 + 1u) < dim_lim);
                    if (is_shared) {
                        if (has_pair) {
                            const metal::float4 res = SharedDecoder::s1_gate_up_2rows(b, col0, ns, k_dim, x_row, lane);
                            if (lane == 0u) {
                                sw_out[dst_row_off + size_t(col0)] = ::qs_moeu_detail::CommonMath::swiglu_f32_hint(res.x, res.y);
                                sw_out[dst_row_off + size_t(col0 + 1u)] = ::qs_moeu_detail::CommonMath::swiglu_f32_hint(res.z, res.w);
                            }
                        } else {
                            float g_val = 0.0f, u_val = 0.0f;
                            SharedDecoder::s1_gate_up_1tok(b, col0, ns, k_dim, x_row, lane, g_val, u_val);
                            if (lane == 0u) {
                                sw_out[dst_row_off + size_t(col0)] = ::qs_moeu_detail::CommonMath::swiglu_f32_hint(g_val, u_val);
                            }
                        }
                    } else {
                        const uint exp_id = qs_moeu_router_dispatch<RouterPrologue>::resolve_exp_id(
                            b, tok, slot, pair, e_dim, lane, (tile_x == 0u && slot == 0u && sgid == 0u)
                        );
                        if (exp_id >= e_dim) {
                            if (lane == 0u) {
                                sw_out[dst_row_off + size_t(col0)] = 0.0f;
                                if (has_pair) sw_out[dst_row_off + size_t(col0 + 1u)] = 0.0f;
                            }
                            return;
                        }
                        if (has_pair) {
                            const metal::float4 res = RoutedDecoder::Impl::s1_gate_up_2rows(b, exp_id, col0, inter, k_dim, x_row, nullptr, lane);
                            if (lane == 0u) {
                                sw_out[dst_row_off + size_t(col0)] = ::qs_moeu_detail::CommonMath::swiglu_f32_hint(res.x, res.y);
                                sw_out[dst_row_off + size_t(col0 + 1u)] = ::qs_moeu_detail::CommonMath::swiglu_f32_hint(res.z, res.w);
                            }
                        } else {
                            float g_val = 0.0f, u_val = 0.0f;
                            RoutedDecoder::Impl::s1_gate_up_1tok(b, exp_id, col0, inter, k_dim, x_row, nullptr, lane, g_val, u_val, true);
                            if (lane == 0u) {
                                sw_out[dst_row_off + size_t(col0)] = ::qs_moeu_detail::CommonMath::swiglu_f32_hint(g_val, u_val);
                            }
                        }
                    }
                }
            } else {
                // HINT4L: TG = (32, 2, 1), 2 cols/TG, 1024 B LUT in threadgroup memory.
                const uint col = (tile_x << 1u) + sgid;

                if (is_shared) {
                    if (col >= dim_lim) return;
                    float g_val = 0.0f, u_val = 0.0f;
                    SharedDecoder::s1_gate_up_1tok(b, col, ns, k_dim, x_row, lane, g_val, u_val);
                    if (lane == 0u) {
                        sw_out[dst_row_off + size_t(col)] = ::qs_moeu_detail::CommonMath::swiglu_f32_hint(g_val, u_val);
                    }
                } else {
                    const uint tid = (sgid << 5u) + lane;
                    threadgroup float* lut_tg = reinterpret_cast<threadgroup float*>(smem);
                    if constexpr (RoutedDecoder::Levels::kUsesTable) {
                        lut_tg[tid] = TNX_MOEU_HINT4_LUT_G16_F32[tid];
                        lut_tg[tid + 64u] = TNX_MOEU_HINT4_LUT_G16_F32[tid + 64u];
                        lut_tg[tid + 128u] = TNX_MOEU_HINT4_LUT_G16_F32[tid + 128u];
                        lut_tg[tid + 192u] = TNX_MOEU_HINT4_LUT_G16_F32[tid + 192u];
                        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                    }

                    if (col >= dim_lim) return;
                    const uint exp_id = qs_moeu_router_dispatch<RouterPrologue>::resolve_exp_id(
                        b, tok, slot, pair, e_dim, lane, (tile_x == 0u && slot == 0u && sgid == 0u)
                    );
                    if (exp_id >= e_dim) {
                        if (lane == 0u) sw_out[dst_row_off + size_t(col)] = 0.0f;
                        return;
                    }
                    float g_val = 0.0f, u_val = 0.0f;
                    RoutedDecoder::Impl::s1_gate_up_1tok(b, exp_id, col, inter, k_dim, x_row, lut_tg, lane, g_val, u_val, false);
                    if (lane == 0u) {
                        sw_out[dst_row_off + size_t(col)] = ::qs_moeu_detail::CommonMath::swiglu_f32_hint(g_val, u_val);
                    }
                }
            }
        } else {
            // oQ4e (`Bf16IdentityEpilogue`, `M = 1` ONLY): `TG = (32, 2, 1)` (2 SGs x 2 cols/SG = 4 cols/TG -> 1,153 active TGs
            // at INTER=512, matching `MlxAffineMoeDecodeGateUpCore`), 0 B SMEM, 0 barriers, folded `shared_expert_gate`!
            const uint tile_x = QS_BLOCK_IDX_X();
            const uint slot = QS_BLOCK_IDX_Y();
            const bool is_shared = (slot >= TOPK);
            const device bfloat* x_row = reinterpret_cast<const device bfloat*>(b.qs__op_x_in);
            device bfloat* act_out = reinterpret_cast<device bfloat*>(b.qs__op_act_out);
            const uint max_n = (inter > ns) ? inter : ns;
            const uint n_col_tiles = (max_n + 3u) >> 2u;
            if (tile_x == n_col_tiles) {
                // Dedicated folded `shared_expert_gate` (`[1, K]` Q8-G64 dot -> `gate_out[0]` bf16).
                if (is_shared && sgid == 0u) {
                    const float g_val = SharedDecoder::s1_gate_q8g64_1tok(b, k_dim, x_row, lane);
                    if (lane == 0u) {
                        reinterpret_cast<device bfloat*>(b.qs__op_gate_out)[0] = static_cast<bfloat>(g_val);
                    }
                }
                return;
            }
            const uint col0 = (tile_x << 2u) + (sgid << 1u);
            if (is_shared) {
                if (col0 >= ns) return;
                const metal::float4 res = SharedDecoder::s1_gate_up_2rows(b, col0, k_dim, x_row, lane);
                if (lane == 0u) {
                    device bfloat* yp = act_out + size_t(TOPK) * size_t(inter) + size_t(col0);
                    yp[0] = ::qs_moeu_detail::CommonMath::swiglu_bf16_mlx(res.x, res.z);
                    yp[1] = ::qs_moeu_detail::CommonMath::swiglu_bf16_mlx(res.y, res.w);
                }
            } else {
                if (col0 >= inter) return;
                const uint exp_id = qs_moeu_router_dispatch<RouterPrologue>::resolve_exp_id(
                    b, 0u, slot, slot, e_dim, lane, (tile_x == 0u && slot == 0u && sgid == 0u)
                );
                if (exp_id >= e_dim) {
                    if (lane == 0u) {
                        device bfloat* yp = act_out + size_t(slot) * size_t(inter) + size_t(col0);
                        yp[0] = bfloat(0.0f);
                        yp[1] = bfloat(0.0f);
                    }
                    return;
                }
                const metal::float4 res = RoutedDecoder::s1_gate_up_2rows(b, exp_id, col0, inter, k_dim, x_row, lane);
                if (lane == 0u) {
                    device bfloat* yp = act_out + size_t(slot) * size_t(inter) + size_t(col0);
                    yp[0] = ::qs_moeu_detail::CommonMath::swiglu_bf16_mlx(res.x, res.z);
                    yp[1] = ::qs_moeu_detail::CommonMath::swiglu_bf16_mlx(res.y, res.w);
                }
            }
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
        run_impl<Binding>(b, p, static_cast<QS_SHARED_PTR(qs_u8)>(nullptr) QS_METAL_MIN_PASS_ATTRS);
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
        run_impl<Binding>(b, p, smem QS_METAL_MIN_PASS_ATTRS);
    }
};

// =============================================================================
// Core 1b: Register-Only SLC-Resident Mid-FWHT256 (`M = 1..16`, HINT8 & HINT4L)
// =============================================================================
// Grid: `(ceilDiv(max(INTER, NS), 256), M * 9, 1)`, TG: `(32, 1, 1)` (1 SG = 256 floats in regs).
// ZERO SMEM (`0 B`), ZERO barriers, 0-ULP identical to `Fwht256RowCore` (`hint8_moe_swiglu_rot`).
struct MoeUnifiedMidFwht256Core {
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
        #pragma clang fp reassociate(off)
        const uint inter = tnx_fc_moeu_mid_inter;
        const uint ns = tnx_fc_moeu_mid_ns;
        const uint m_rows = p.qs__op_m_rows;
        const uint n_pairs = m_rows << 3u;
        const uint g = QS_BLOCK_IDX_X();
        const uint row = QS_BLOCK_IDX_Y();
        const uint lane = QS_HW_LANE_ID();

        const bool is_shared = (row >= n_pairs);
        const uint dim = is_shared ? ns : inter;
        const uint k0 = (g << 8u) + (lane << 3u);
        if (k0 >= dim) return;

        const size_t row_off = is_shared
            ? (size_t(n_pairs) * size_t(inter) + size_t(row - n_pairs) * size_t(ns))
            : (size_t(row) * size_t(inter));
        const device float* src = reinterpret_cast<const device float*>(b.qs__op_sw_in) + row_off + size_t(k0);
        const metal::float4 a0 = *reinterpret_cast<const device metal::float4*>(src);
        const metal::float4 a1 = *reinterpret_cast<const device metal::float4*>(src + 4u);

        device bfloat* act_out = reinterpret_cast<device bfloat*>(b.qs__op_act_out);
        ::qs_hooks::Fwht256RotEpilogue::apply_and_store8_lut(
            act_out,
            row_off,
            k0,
            lane,
            a0.x, a0.y, a0.z, a0.w,
            a1.x, a1.y, a1.z, a1.w
        );
#else
        (void)b;
        (void)p;
#endif
    }
};

// =============================================================================
// Core 2: Unified MoE Decode / Form-2 Verify Stage-2 Weighted Sum + Inline Shared
// =============================================================================
// - HINT8  (Form 2, `M = 1..16`): `TG = (32, 2, 1) = 64` (8 cols/TG), `grid = (M, ceilDiv(H, 8), 1)`, SMEM = 64 B
// - HINT4L (Form 2, `M = 1..16`): `TG = (32, 8, 1) = 256` (8 cols/TG), `grid = (M, ceilDiv(H, 8), 1)`, SMEM = 1088 B
// - oQ4e   (Form 1, `M = 1` ONLY): `TG = (32, 10, 1) = 320` (Warps 0..7 routed + Warps 8..9 K-split shared),
//                                  `grid = (ceilDiv(H, 2), 1, 1)`, SMEM = 800 B
struct MoeUnifiedDecodeS2WsumCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return qs_moeu_in_unwrap<typename Binding::in_t>::routed_t::kDecodeS2SmemBytes;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <uint kNumSgs>
    static QS_DEVICE QS_FORCEINLINE void fuse_mid_fwht_to_tg(
        const device float* sw_in,
        threadgroup bfloat* act_tg,
        uint m_rows,
        uint tok,
        uint pair_base,
        uint inter,
        uint ns,
        uint sgid,
        uint lane
    ) {
        constexpr uint TOPK = 8u;
        const uint n_r_blks = inter >> 8u;
        const uint n_s_blks = ns >> 8u;
        const uint total_r_blks = TOPK * n_r_blks;
        const uint total_blks = total_r_blks + n_s_blks;
        const bool r_is_2 = (n_r_blks == 2u);
        for (uint bidx = sgid; bidx < total_blks; bidx += kNumSgs) {
            const bool is_sh = (bidx >= total_r_blks);
            const uint g_loc = is_sh ? (bidx - total_r_blks) : (r_is_2 ? (bidx & 1u) : 0u);
            const uint slot_loc = is_sh ? 0u : (r_is_2 ? (bidx >> 1u) : bidx);
            const size_t src_row_off = is_sh
                ? (size_t(m_rows << 3u) * size_t(inter) + size_t(tok) * size_t(ns))
                : (size_t(pair_base + slot_loc) * size_t(inter));
            const size_t dst_row_off = is_sh
                ? (size_t(TOPK) * size_t(inter))
                : (size_t(slot_loc) * size_t(inter));
            const uint k0 = (g_loc << 8u) + (lane << 3u);
            const device float* src = sw_in + src_row_off + size_t(k0);
            const metal::float4 a0 = *reinterpret_cast<const device metal::float4*>(src);
            const metal::float4 a1 = *reinterpret_cast<const device metal::float4*>(src + 4u);
            ::qs_hooks::Fwht256RotEpilogue::apply_and_store8_lut(
                act_tg, dst_row_off, k0, lane,
                a0.x, a0.y, a0.z, a0.w,
                a1.x, a1.y, a1.z, a1.w
            );
        }
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_impl(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        #pragma clang fp reassociate(off)
        (void)p;
        typedef typename qs_moeu_in_unwrap<typename Binding::in_t>::routed_t RoutedDecoder;
        typedef typename qs_moeu_in_unwrap<typename Binding::in_t>::shared_t SharedDecoder;

        constexpr uint TOPK = 8u;
        const uint h_dim = tnx_fc_moeu_s2_h;
        const uint inter = tnx_fc_moeu_s2_inter;
        const uint ns = tnx_fc_moeu_s2_ns;
        const uint e_dim = tnx_fc_moeu_s2_e;

        const uint sgid = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const device bfloat* act_in = reinterpret_cast<const device bfloat*>(b.qs__op_act_in);
        const device bfloat* scores = reinterpret_cast<const device bfloat*>(b.qs__op_scores);
        const device bfloat* gate = reinterpret_cast<const device bfloat*>(b.qs__op_gate);
        device bfloat* out = reinterpret_cast<device bfloat*>(b.qs__op_out);

        if constexpr (RoutedDecoder::kPack == ::qs_moeu_detail::kPackHint8) {
            // Form 2 HINT8 (`M = 1..16`): TG = 64 (8 cols/TG), adjacent-row grid `(M, ceilDiv(H, 8), 1)`,
            // 64 B SMEM (`ex_tg[8]` + `sc_tg[8]` for token `tok`), 1 barrier, zero integer div/mod.
            const uint m_rows = tnx_fc_moeu_s2_m;
            const uint tok = (m_rows == 1u) ? 0u : QS_BLOCK_IDX_X();
            const uint col_blk = QS_BLOCK_IDX_Y();
            const uint pair_base = tok << 3u;

            const uint tid = (sgid << 5u) + lane;
            threadgroup uint* ex_tg = reinterpret_cast<threadgroup uint*>(smem);
            threadgroup float* sc_tg = reinterpret_cast<threadgroup float*>(smem + 32u);
            if (tid < TOPK) {
                ex_tg[tid] = b.qs__op_inds[pair_base + tid];
                sc_tg[tid] = float(scores[pair_base + tid]);
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            const uint row_in_sg = lane >> 3u;
            const uint lane_in_row = lane & 7u;
            const uint col = (col_blk << 3u) + (sgid << 2u) + row_in_sg;
            if (col >= h_dim) return;

            float total = 0.0f;
            for (uint s = 0u; s < TOPK; ++s) {
                const uint exp_id = ex_tg[s];
                if (exp_id >= e_dim) continue;
                const float sc = sc_tg[s];
                const float acc = RoutedDecoder::s2_routed_lane_acc(
                    b, exp_id, col, h_dim, inter, act_in + size_t(pair_base + s) * size_t(inter), lane_in_row
                );
                total = metal::fma(sc, acc, total);
            }
            total = ::qs_moeu_detail::CommonMath::reduce_xor8(total);

            const device bfloat* sh_act = act_in + size_t(m_rows << 3u) * size_t(inter) + size_t(tok) * size_t(ns);
            const float sh_tot = SharedDecoder::s2_shared_tot(
                b, col, h_dim, ns, sh_act, lane_in_row
            );
            if (lane_in_row == 0u) {
                const float sg_w = ::qs_moeu_detail::CommonMath::sigmoid_f32(float(gate[tok]));
                out[size_t(tok) * size_t(h_dim) + size_t(col)] = bfloat(total + sg_w * float(bfloat(sh_tot)));
            }
        } else if constexpr (RoutedDecoder::kPack == ::qs_moeu_detail::kPackHint4l) {
            // Form 2 HINT4L (`M = 1..16`): TG = 256 (8 cols/TG, 32 lanes/col), adjacent-row grid `(M, ceilDiv(H, 8), 1)`,
            // 1088 B SMEM (`lut_tg[256]` + `ex_tg[8]` + `sc_tg[8]` for token `tok`), 1 barrier, zero integer div/mod.
            const uint m_rows = tnx_fc_moeu_s2_m;
            const uint tok = (m_rows == 1u) ? 0u : QS_BLOCK_IDX_X();
            const uint col_blk = QS_BLOCK_IDX_Y();
            const uint pair_base = tok << 3u;

            const uint tid = (sgid << 5u) + lane;
            threadgroup float* lut_tg = reinterpret_cast<threadgroup float*>(smem);
            constexpr uint kTableBytes = RoutedDecoder::kDecodeS1SmemBytes;
            threadgroup uint* ex_tg = reinterpret_cast<threadgroup uint*>(smem + kTableBytes);
            threadgroup float* sc_tg = reinterpret_cast<threadgroup float*>(smem + kTableBytes + 32u);
            if constexpr (RoutedDecoder::Levels::kUsesTable) lut_tg[tid] = TNX_MOEU_HINT4_LUT_G16_F32[tid];
            if (tid < TOPK) {
                ex_tg[tid] = b.qs__op_inds[pair_base + tid];
                sc_tg[tid] = float(scores[pair_base + tid]);
            }
            constexpr uint kS2ColShift = 3u;
            constexpr uint kS2NumSgs = 1u << kS2ColShift;
            QS_STATIC_ASSERT(kS2NumSgs == 8u, "S2 decode grid assumes TG=256 (8 simdgroups)");
            if constexpr (RoutedDecoder::kFuseMidFwht) {
                fuse_mid_fwht_to_tg<kS2NumSgs>(
                    reinterpret_cast<const device float*>(b.qs__op_act_in),
                    reinterpret_cast<threadgroup bfloat*>(smem + 64u),
                    m_rows, tok, pair_base, inter, ns, sgid, lane
                );
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            const uint col = (col_blk << kS2ColShift) + sgid;
            if (col >= h_dim) return;
            const uint half_sg = lane >> 4u;
            const uint sub = lane & 15u;

            float sh_tot;
            float tok_acc = 0.0f;
            if constexpr (RoutedDecoder::kFuseMidFwht) {
                const threadgroup bfloat* act_tg = reinterpret_cast<const threadgroup bfloat*>(smem + 64u);
                sh_tot = SharedDecoder::s2_shared_tot(
                    b, col, h_dim, ns, act_tg + size_t(TOPK) * size_t(inter), half_sg, sub
                );
                for (uint t = 0u; t < TOPK; ++t) {
                    const uint exp_id = ex_tg[t];
                    if (exp_id >= e_dim) continue;
                    const float w_score = sc_tg[t];
                    const float expert_acc = RoutedDecoder::Impl::s2_routed_lane_acc(
                        b, exp_id, col, h_dim, inter, act_tg + size_t(t) * size_t(inter), lut_tg, half_sg, sub
                    );
                    tok_acc = metal::fma(expert_acc, w_score, tok_acc);
                }
            } else {
                const device bfloat* sh_act = act_in + size_t(m_rows << 3u) * size_t(inter) + size_t(tok) * size_t(ns);
                sh_tot = SharedDecoder::s2_shared_tot(
                    b, col, h_dim, ns, sh_act, half_sg, sub
                );
                for (uint t = 0u; t < TOPK; ++t) {
                    const uint exp_id = ex_tg[t];
                    if (exp_id >= e_dim) continue;
                    const float w_score = sc_tg[t];
                    const float expert_acc = RoutedDecoder::Impl::s2_routed_lane_acc(
                        b, exp_id, col, h_dim, inter, act_in + size_t(pair_base + t) * size_t(inter), lut_tg, half_sg, sub
                    );
                    tok_acc = metal::fma(expert_acc, w_score, tok_acc);
                }
            }
            const float total = metal::simd_sum(tok_acc);
            if (lane == 0u) {
                const float sg_w = ::qs_moeu_detail::CommonMath::sigmoid_f32(float(gate[tok]));
                out[size_t(tok) * size_t(h_dim) + size_t(col)] = bfloat(metal::fma(float(bfloat(sh_tot)), sg_w, total));
            }
        } else {
            // oQ4e: TG = 320 (10 SGs: Warps 0..7 routed Q4-G64, Warps 8..9 K-split Q8-G128 shared),
            // RPS = 2 cols/TG, 800 B SMEM, 1 barrier, 0-ULP MLX `col_reduce_topk8` + `sigmoid_bf16`.
            const uint out_row = QS_BLOCK_IDX_X() << 1u;
            if (out_row >= h_dim) return;

            threadgroup bfloat* part = reinterpret_cast<threadgroup bfloat*>(smem);
            threadgroup float* sh_lo = reinterpret_cast<threadgroup float*>(smem + 32u);
            threadgroup float* sh_hi0 = sh_lo + 64u;
            threadgroup float* sh_hi1 = sh_hi0 + 64u;

            if (sgid >= TOPK) {
                const bool is_hi = (sgid == TOPK + 1u);
                const uint n_passes = !is_hi ? 1u : ((ns == 512u) ? 1u : ((ns == 1024u) ? 2u : 0u));
                const device bfloat* sh_act = act_in + size_t(TOPK) * size_t(inter);
                for (uint pass = 0u; pass < n_passes; ++pass) {
                    const uint k0 = !is_hi ? 0u : ((ns == 512u) ? 256u : (512u + (pass << 8u)));
                    const uint k1 = !is_hi ? ((ns == 512u) ? 256u : ((ns == 1024u) ? 512u : ns)) : (k0 + 256u);
                    threadgroup float* dst = !is_hi ? sh_lo : ((pass == 0u) ? sh_hi0 : sh_hi1);
                    const metal::float2 sr = SharedDecoder::s2_down_2rows_range_lane(
                        b, out_row, ns, k0, k1, sh_act, lane
                    );
                    dst[0u * 32u + lane] = sr.x;
                    dst[1u * 32u + lane] = sr.y;
                }
            } else {
                const uint exp_id = b.qs__op_inds[sgid];
                metal::float2 rr = metal::float2(0.0f);
                if (exp_id < e_dim) {
                    rr = RoutedDecoder::s2_down_2rows(
                        b, exp_id, out_row, h_dim, inter, act_in + size_t(sgid) * size_t(inter), lane
                    );
                }
                if (lane == 0u) {
                    part[sgid * 2u + 0u] = static_cast<bfloat>(rr.x);
                    part[sgid * 2u + 1u] = static_cast<bfloat>(rr.y);
                }
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            if (sgid == 0u) {
                float sh_v0 = sh_lo[0u * 32u + lane];
                float sh_v1 = sh_lo[1u * 32u + lane];
                if (ns == 512u || ns == 1024u) {
                    sh_v0 += sh_hi0[0u * 32u + lane];
                    sh_v1 += sh_hi0[1u * 32u + lane];
                    if (ns == 1024u) {
                        sh_v0 += sh_hi1[0u * 32u + lane];
                        sh_v1 += sh_hi1[1u * 32u + lane];
                    }
                }
                const float sh_s0 = metal::simd_sum(sh_v0);
                const float sh_s1 = metal::simd_sum(sh_v1);
                if (lane < 2u) {
                    const bfloat shared_val = (lane == 0u) ? static_cast<bfloat>(sh_s0) : static_cast<bfloat>(sh_s1);
                    const bfloat acc = ::qs_moeu_detail::CommonMath::col_reduce_topk8_bf16(part, scores, lane);
                    const bfloat sg = ::qs_moeu_detail::CommonMath::sigmoid_bf16(gate[0]);
                    const bfloat sh = bfloat(float(sg) * float(shared_val));
                    out[out_row + lane] = bfloat(float(acc) + float(sh));
                }
            }
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
        run_impl<Binding>(b, p, static_cast<QS_SHARED_PTR(qs_u8)>(nullptr) QS_METAL_MIN_PASS_ATTRS);
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
        run_impl<Binding>(b, p, smem QS_METAL_MIN_PASS_ATTRS);
    }
};

} // namespace qs_cores

#endif // QS_MOE_UNIFIED_DECODE_CORE_QKH_HPP
