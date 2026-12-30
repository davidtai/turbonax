#if defined(__METAL_VERSION__) && !defined(QS__FC_PARAM_REF_PUSHED)
#define QS__FC_PARAM_REF_PUSHED 1
#pragma push_macro("QS_PARAM_REF")
#undef QS_PARAM_REF
#define QS_PARAM_REF(T) const thread T&
#endif

// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Split-4 Unified GDN Step Core (`GdnStepSplit4Core`) and Hooks.
//
// Eliminates the 16-TG / 80-core (20% chip utilization) starvation on HINT8/HINT4L `M=1` decode
// and DFlash2 branching tree verify while unifying with oQ4e's F32-state / F32-gate step in ONE
// split-DV core (`DV_SPLIT = 4`, `Grid = (4, 32, B)` = `128 TGs`, `TG = (32, 8, 1)` = `256`
// threads, 32-lane coalesced `vec<StT, 4>` state loads/stores, 0 LLVM AIR stack allocas):
//
// Comptime Hook Axes (`Binding::in_t` / `Binding::store_t`, zero runtime mode branches):
//   1. State dtype hook (`StT`):
//      - `bfloat` (HINT8/HINT4L): `vec<bfloat, 4>` loads/stores + per-step BF16 state round.
//      - `float`  (oQ4e):         `float4` loads/stores + F32 state persistence across steps.
//   2. Gate formula hook (`GateFormula`):
//      - `Bf16Hint`:    exact 0-ULP vs HINT8/HINT4L `GdnDecode1DispCore` / `GdnVerify1DispCore`
//                       (`apd > 20.0f ? apd : log1p_hint(exp(apd))`, `exp(-(ea * sp))`).
//      - `F32MlxServe`: exact `mlx-serve@6cb55125` `decode_k1.metal:64-67` / `log1p.metal:1-6`
//                       F32 gate (`msv_log1p(precise::exp(a + dt_bias))`, `exp(-(ea * sp))`).
//   3. Topology & input mode (`TL` strictly in `1..8`, zero unreachable `9..16` widths):
//      - `Mode 0 (DecodeLinear, TL in 1..8)`: precomputed `a_in`/`b_in` -> writes SLC-resident
//        `y_out [TL, 32, 128] bf16` (8..64 KiB), `conv_out [B, 3, 8192] bf16`, `state_out [B, 32, 128, 128] StT`.
//        `state_out == state_in` is in-place safe (disjoint per-TG `(dv_tile, hv_idx)` ownership).
//      - `Mode 1 (VerifyFusedAbLinear, TL in 2..8)`: fused 128-chunk binary-tree `x_in @ w_ab`,
//        read-only live `conv_state`/`state_in`, writes `y_out`, replay prework `(pk, pv, pg, conv_in)`,
//        and full-accept `(conv_out, state_out)`. Exact 0-ULP vs `GdnVerify1DispCore`.
//      - `Mode 2 (VerifyFusedAbTree, TL in 3..8)`: DFlash2 branching tree verify with `DV_SPLIT = 4`
//        (128 TGs instead of 16 TGs!), `t+1` SMEM prefetch, branch-only writes into zero-alloca SSA
//        register bank `GdnTreeKeptBank<SlotVec, TL - 2>`, read-only live `conv_state`/`state_in`,
//        writes `y_out` + replay prework `(pk, pv, pg, conv_in)`. Exact 0-ULP vs `GdnVerify1DispCore` tree!
//
// Two-dispatch architecture: Stage 1 (`GdnStepSplit4Core`, 128 TGs) writes `y_out` to SLC-resident
// scratch (`<= 64 KiB`), followed by Stage 2 (`GdnNormGateUnifiedCore<OutStore>`). Every verify row
// `t in 0..TL-1` matches sequential `M=1` decode at exact 0-ULP (row invariance).

#ifndef QS_GDN_STEP_UNIFIED_CORE_QKH_HPP
#define QS_GDN_STEP_UNIFIED_CORE_QKH_HPP

// SPDX-License-Identifier: Apache-2.0 AND MIT
// Portions adapted from Apple MLX quantized.h, Copyright © 2023-2026 Apple Inc.
// (MIT License, see LICENSE-MIT).
//
// Unified Zero-Overhead Quant Decoder & Output Epilogue Hooks (`groups/quant/`).
//
// Epic `quicksilver-ai/qwen4#208` Slice 1: Single-owner stateless tag structs in `namespace qs_hooks`
// shared across Qwen4 unified block cores (`hc`, `gdn`, `qsa`, `moe`):
//   - Compile-time Reduction Order Contract (Rule 1 as code):
//       * `QsReductionOrder` + `QsAssertRowInvariantOrder<kM1Order, kMultiRowOrder>`
//         + `QS_ASSERT_ROW_INVARIANT_ORDER(M1Decoder, MultiRowDecoder)`
//   - Weight Decoder Primitives:
//       * `Hint8RowDecoder<kGroupSize, kBlockMajorScale>` (`decode_u4_to_f4`)
//   - Output Epilogue Hooks (`OutEpilogueHook`):
//       * `Bf16IdentityEpilogue`
//       * `Fwht256RotEpilogue` (`apply_and_store8_lut`, SplitMix64 LUT + FWHT-256 -> BF16, `M = 1..16`)
//
// Static invariants:
//   - Strictly zero stack allocas by default, zero runtime `sdiv`/`srem`, zero LLVM fast-FP flags,
//     zero `qs_nonfinite_lint` hits, zero outlined calls, zero compiler warnings.
//   - Per-kernel decode/verify tile max is `QS_QUANT_MAX_DECODE_VERIFY_M = 8u` for GDN/QSA/HC;
//     outer dispatchers and MoE Form-1/Form-2 serve `M = 1..16`.

#ifndef QS_QUANT_DECODER_HOOKS_QKH_HPP
#define QS_QUANT_DECODER_HOOKS_QKH_HPP

// SPDX-License-Identifier: Apache-2.0
// Single-owner Apple Metal 4.0 Radix-2 FWHT Butterfly & Symmetric Int8 Quant Helpers.
//
// Shared across `groups/nax_int8/` (`Fwht256RowCore`, `Hint8FusedRotGemvCore`) and `groups/quant/`.
// Supports `H in {32, 64, 128, 256}` with `RR = H / 32` scalar SSA registers (zero stack allocas):
//   - `qs_fwht::butterfly_unscaled<RR, kFixedH>`: 3 local + 5 shuffle stages.
//   - `qs_fwht::apply_sign_mask8` / `apply_sign_mask2`: sign-bit flips.
//   - `qs_fwht::scale_vec8` / `scale_vec2`: 1/sqrt(H) scaling loop (single owner).
//   - `qs_fwht::absmax8_bits`: lane max-abs reduction on the bits, keeps NaN and Inf (single owner).
//   - `qs_fwht::compute_quant_scale`: symmetric `sv = max(a/127, floor)` + `inv`.
//   - `qs_fwht::pack_q8_elem` / `pack_q8_u2`: symmetric `[-127, 127]` `rint` + `clamp`.
//
// Zero threadgroup memory, zero barriers, zero stack allocas.

#ifndef QS_QUANT_FWHT_BUTTERFLY_QKH_HPP
#define QS_QUANT_FWHT_BUTTERFLY_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>

namespace qs_fwht {

QS_DEVICE QS_FORCEINLINE void apply_sign_mask2(
    uint mask2,
    thread float& v0,
    thread float& v1
) {
    v0 = as_type<float>(as_type<uint>(v0) ^ ((mask2 & 1u) << 31u));
    v1 = as_type<float>(as_type<uint>(v1) ^ (((mask2 >> 1u) & 1u) << 31u));
}

/// Negates the values whose bit is set in `mask8`. A select per value: an XOR of the shifted mask bits gives the same
/// result with 23 integer operations, which made the served 8-row quantizer 5 to 7 % slower.
QS_DEVICE QS_FORCEINLINE void apply_sign_mask8(
    uint mask8,
    thread float& v0,
    thread float& v1,
    thread float& v2,
    thread float& v3,
    thread float& v4,
    thread float& v5,
    thread float& v6,
    thread float& v7
) {
    if (mask8 & 1u) v0 = -v0;
    if (mask8 & 2u) v1 = -v1;
    if (mask8 & 4u) v2 = -v2;
    if (mask8 & 8u) v3 = -v3;
    if (mask8 & 16u) v4 = -v4;
    if (mask8 & 32u) v5 = -v5;
    if (mask8 & 64u) v6 = -v6;
    if (mask8 & 128u) v7 = -v7;
}

/// Single-owner radix-2 FWHT butterfly (`H in {32, 64, 128, 256}`, `RR = H / 32`, zero allocas).
template <int RR, int kFixedH = 0>
static QS_DEVICE QS_FORCEINLINE void butterfly_unscaled(
    thread float& v0,
    thread float& v1,
    thread float& v2,
    thread float& v3,
    thread float& v4,
    thread float& v5,
    thread float& v6,
    thread float& v7,
    qs_u32 lane,
    int h_val = kFixedH
) {
    static_assert(RR == 1 || RR == 2 || RR == 4 || RR == 8, "RR must be 1, 2, 4, or 8");
    const int H = (kFixedH > 0) ? kFixedH : h_val;

    // Local butterfly stages (bit = 1, 2, 4)
    if constexpr (RR >= 2) {
        if ((kFixedH >= 2) || (1 < H)) {
            const float t0 = v0 + v1; const float t1 = v0 - v1;
            v0 = t0; v1 = t1;
            if constexpr (RR >= 4) {
                const float t2 = v2 + v3; const float t3 = v2 - v3;
                v2 = t2; v3 = t3;
            }
            if constexpr (RR == 8) {
                const float t4 = v4 + v5; const float t5 = v4 - v5;
                const float t6 = v6 + v7; const float t7 = v6 - v7;
                v4 = t4; v5 = t5; v6 = t6; v7 = t7;
            }
        }
    }
    if constexpr (RR >= 4) {
        if ((kFixedH >= 4) || (2 < H)) {
            const float t0 = v0 + v2; const float t2 = v0 - v2;
            const float t1 = v1 + v3; const float t3 = v1 - v3;
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
            if constexpr (RR == 8) {
                const float t4 = v4 + v6; const float t6 = v4 - v6;
                const float t5 = v5 + v7; const float t7 = v5 - v7;
                v4 = t4; v5 = t5; v6 = t6; v7 = t7;
            }
        }
    }
    if constexpr (RR == 8) {
        if ((kFixedH >= 8) || (4 < H)) {
            const float t0 = v0 + v4; const float t4 = v0 - v4;
            const float t1 = v1 + v5; const float t5 = v1 - v5;
            const float t2 = v2 + v6; const float t6 = v2 - v6;
            const float t3 = v3 + v7; const float t7 = v3 - v7;
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
            v4 = t4; v5 = t5; v6 = t6; v7 = t7;
        }
    }

    // 5 simdgroup shuffle stages (lb = 1, 2, 4, 8, 16; stride = RR * lb)
    auto shuf = [&](ushort lb) __attribute__((always_inline)) {
        const bool hi = (lane & (qs_u32)lb) != 0u;
        { const float o0 = metal::simd_shuffle_xor(v0, lb); v0 = hi ? (o0 - v0) : (v0 + o0); }
        if constexpr (RR >= 2) { const float o1 = metal::simd_shuffle_xor(v1, lb); v1 = hi ? (o1 - v1) : (v1 + o1); }
        if constexpr (RR >= 4) {
            { const float o2 = metal::simd_shuffle_xor(v2, lb); v2 = hi ? (o2 - v2) : (v2 + o2); }
            { const float o3 = metal::simd_shuffle_xor(v3, lb); v3 = hi ? (o3 - v3) : (v3 + o3); }
        }
        if constexpr (RR == 8) {
            { const float o4 = metal::simd_shuffle_xor(v4, lb); v4 = hi ? (o4 - v4) : (v4 + o4); }
            { const float o5 = metal::simd_shuffle_xor(v5, lb); v5 = hi ? (o5 - v5) : (v5 + o5); }
            { const float o6 = metal::simd_shuffle_xor(v6, lb); v6 = hi ? (o6 - v6) : (v6 + o6); }
            { const float o7 = metal::simd_shuffle_xor(v7, lb); v7 = hi ? (o7 - v7) : (v7 + o7); }
        }
    };
    if ((kFixedH >= RR * 2)  || (RR * 1  < H)) shuf(1u);
    if ((kFixedH >= RR * 4)  || (RR * 2  < H)) shuf(2u);
    if ((kFixedH >= RR * 8)  || (RR * 4  < H)) shuf(4u);
    if ((kFixedH >= RR * 16) || (RR * 8  < H)) shuf(8u);
    if ((kFixedH >= RR * 32) || (RR * 16 < H)) shuf(16u);
}

template <int kFixedH>
QS_DEVICE QS_FORCEINLINE void butterfly_unscaled_r2(
    thread float& v0,
    thread float& v1,
    qs_u32 lane
) {
    float d = 0.0f;
    butterfly_unscaled<2, kFixedH>(v0, v1, d, d, d, d, d, d, lane);
}

QS_DEVICE QS_FORCEINLINE void scale_vec2(
    thread float& v0,
    thread float& v1,
    float s
) {
    v0 *= s;
    v1 *= s;
}

QS_DEVICE QS_FORCEINLINE void scale_vec8(
    thread float& v0,
    thread float& v1,
    thread float& v2,
    thread float& v3,
    thread float& v4,
    thread float& v5,
    thread float& v6,
    thread float& v7,
    float s
) {
    v0 *= s;
    v1 *= s;
    v2 *= s;
    v3 *= s;
    v4 *= s;
    v5 *= s;
    v6 *= s;
    v7 *= s;
}

/// Bits of `max |v|` over the lane's 8 values (`qs_nonfinite.h`): a NaN or an Inf in any of them wins.
/// `kRotated`: the values come out of the Hadamard rotation, which adds and subtracts every value of the block. One
/// NaN there makes all of them NaN, so the float max has nothing finite to prefer; it must not start at 0. An Inf
/// leaves only Inf and NaN. The float max takes `|v|` for free, the uint max needs a mask for each value.
template <bool kRotated>
QS_DEVICE QS_FORCEINLINE uint absmax8_bits(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7
) {
    if constexpr (kRotated) {
        float f = metal::max(metal::abs(v0), metal::abs(v1));
        f = metal::max(f, metal::abs(v2));
        f = metal::max(f, metal::abs(v3));
        f = metal::max(f, metal::abs(v4));
        f = metal::max(f, metal::abs(v5));
        f = metal::max(f, metal::abs(v6));
        f = metal::max(f, metal::abs(v7));
        return as_type<uint>(f);
    }
    uint t = qs_abs_bits_f32(v0);
    t = qs_absmax_bits_f32(t, v1);
    t = qs_absmax_bits_f32(t, v2);
    t = qs_absmax_bits_f32(t, v3);
    t = qs_absmax_bits_f32(t, v4);
    t = qs_absmax_bits_f32(t, v5);
    t = qs_absmax_bits_f32(t, v6);
    t = qs_absmax_bits_f32(t, v7);
    return t;
}

struct ScaleInv {
    float sv;
    float inv;
};

/// Single-owner symmetric int8 scale + inverse (`sv = max(a / 127, floor_s)`, `inv = num / sv`).
/// A NaN or Inf in `a` stays in `sv`; the floor must be a positive normal number.
/// When `kRecipMul == true` and `num` is an exact power of 2 (e.g. `1/sqrt(256) = 0.0625f`),
/// computes `precise::divide(1.0f, sv) * num` (bit-identical for all `sv >= 1e-20f`, avoiding a
/// general software FP division in favor of reciprocal + power-of-2 exponent adjust).
template <bool kRecipMul = false>
QS_DEVICE QS_FORCEINLINE ScaleInv compute_quant_scale(float a, float floor_s, float num) {
    ScaleInv out;
    out.sv = qs_floor_scale_f32(metal::precise::divide(a, 127.0f), floor_s);
    if constexpr (kRecipMul) {
        const float r = metal::precise::divide(1.0f, out.sv);
        out.inv = (num == 1.0f) ? r : (r * num);
    } else {
        out.inv = metal::precise::divide(num, out.sv);
    }
    return out;
}

/// Single-owner scalar symmetric `[-127, 127]` `rint` + `clamp` to `int8_t`.
QS_DEVICE QS_FORCEINLINE char pack_q8_elem(float v, float inv) {
    return char(metal::clamp(metal::rint(v * inv), -127.0f, 127.0f));
}

/// Pack 8 floats quantized by `inv` into `uint2` (`char4, char4`, symmetric `[-127, 127]`).
QS_DEVICE QS_FORCEINLINE uint2 pack_q8_u2(
    float inv,
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7
) {
    const char4 q0(
        pack_q8_elem(v0, inv),
        pack_q8_elem(v1, inv),
        pack_q8_elem(v2, inv),
        pack_q8_elem(v3, inv)
    );
    const char4 q1(
        pack_q8_elem(v4, inv),
        pack_q8_elem(v5, inv),
        pack_q8_elem(v6, inv),
        pack_q8_elem(v7, inv)
    );
    return uint2(as_type<uint>(q0), as_type<uint>(q1));
}

} // namespace qs_fwht

#endif // defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#endif // QS_QUANT_FWHT_BUTTERFLY_QKH_HPP



#if !defined(QS_KERNEL_H) && !defined(QS_HINT4_LUT_G16_DEFINED)
#error "quant_decoder_hooks.qkh.hpp requires qs_kernel.h (single owner of qs_hint4_lut_g16 and qs_nonfinite.h)"
#endif

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

// Per-kernel decode / speculative-verify tile cap for GDN/QSA/HC (`M = 1..8`; outer dispatchers
// and MoE Form-1/Form-2 serve `M = 1..16`).
#ifndef QS_QUANT_MAX_DECODE_VERIFY_M
#define QS_QUANT_MAX_DECODE_VERIFY_M 8u
#endif

namespace qs_hooks {

// ── Compile-time Reduction Order Contract (Rule 1 as code, #84/#204) ─────────

enum class QsReductionOrder : qs_u32 {
    /// 16 lanes/row, sequential `blk = 0..NB-1` `fma(dot16, ws, acc)` + `xor(1, 2, 4, 8)` sum.
    kHint8B256Lane16F32 = 0u,
    /// 32 lanes/row, `blk4/chunk32` `fma(d0 + d1, ws, acc)` + `simd_sum`.
    kHint4lG16B256F32   = 1u,
    /// 32 lanes/row, `BLOCK=256` (`VPT=8, GS=64`), sequential `scale * wdot + sum * bias` + `simd_sum`.
    kAffineG64Quad32    = 2u,
    /// 32 lanes/row, `BLOCK=256` (`VPT=8, GS=128`), sequential `scale * wdot + sum * bias` + `simd_sum`.
    kAffineG128Quad32   = 3u,
    /// 8 lanes/row, sequential `blk = 0..NB-1` `fma(d0 + d1, ws, acc)` + `xor(1, 2, 4)` sum (HINT8 MoE).
    kHint8B256Lane8F32  = 4u,
    /// 32 lanes/row, `half_sg/sub` block-256 INT8 `fma(dot16, ws, acc)` + `simd_sum` (HINT4L shared MoE).
    kHint4lSharedI8SimdSum = 5u,
    /// 32 lanes/row, 4 contiguous elements/lane (`float4`) summed `x, y, z, w` + `simd_sum` (GDN recurrence).
    kGdn32LaneFloat4SimdSum = 6u,
    /// 32 lanes/row, 4-way FMA split-KV merge / per-SG gate + epilogue reduction (QSA MergeGate / GateEpi).
    kQsaMergeGateSimd32 = 7u,
    /// 32 lanes/row, ascending-key cooperative online-softmax recurrence (QSA DenseVerifyCoop).
    kQsaDenseVerifyCoopAsc = 8u,
    /// 32 lanes/row, block-256 FWHT+RMSNorm + HINT8/HINT4L dot + `simd_sum` (HC L1 HINT8/HINT4L).
    kHcHintL1B256Simd32 = 9u,
    /// 32 lanes/row, G64 affine Q8 dot + `simd_sum` (HC L1 oQ4e).
    kHcAffineL1G64Simd32 = 10u,
    /// 32 lanes/row, `u2v` register-shuffle `xor(1, 2)` / `xor(4, 8)` reduction (HC L2 HINT8/HINT4L).
    kHcHintL2U2vXor12Xor48 = 11u,
    /// 32 lanes/row, `u2v` left-to-right sequential `c = 0..31` + `xor(4, 8)` reduction (HC L2 oQ4e).
    kHcAffineL2U2vSeq32Xor48 = 12u,
};

/// Compile-time guard enforcing identical reduction order between `M=1` decode and multi-row
/// speculative-verify instantiations of any core.
template <QsReductionOrder kM1Order, QsReductionOrder kMultiRowOrder>
struct QsAssertRowInvariantOrder {
    static_assert(
        kM1Order == kMultiRowOrder,
        "Row invariance violation (#84/#204): M=1 and multi-row verify paths must share identical kReductionOrder"
    );
    QS_STATIC_CONSTEXPR bool value = true;
};

#define QS_ASSERT_ROW_INVARIANT_ORDER(M1Decoder, MultiRowDecoder) \
    static_assert( \
        ::qs_hooks::QsAssertRowInvariantOrder< \
            M1Decoder::kReductionOrder, \
            MultiRowDecoder::kReductionOrder \
        >::value, \
        "Row invariance violation (#84/#204): M=1 and multi-row verify paths must share identical kReductionOrder" \
    )

// =============================================================================
// 1. Weight Decoder Primitive
// =============================================================================

/// HINT8 row decoder (`w_q [N, K] i8` unpacked via `decode_u4_to_f4`).
template <int kGroupSizeVal = 256, bool kBlockMajorScaleVal = true>
struct Hint8RowDecoder {
    static_assert(
        kGroupSizeVal == 32 || kGroupSizeVal == 64 || kGroupSizeVal == 128 || kGroupSizeVal == 256,
        "Hint8RowDecoder requires kGroupSize in {32, 64, 128, 256}"
    );

    QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrder = QsReductionOrder::kHint8B256Lane16F32;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE void decode_u4_to_f4(
        uint4 wq,
        thread float4& w0,
        thread float4& w1,
        thread float4& w2,
        thread float4& w3
    ) {
        w0 = float4(as_type<char4>(wq.x));
        w1 = float4(as_type<char4>(wq.y));
        w2 = float4(as_type<char4>(wq.z));
        w3 = float4(as_type<char4>(wq.w));
    }
#endif
};

using Hint8B256RowDecoder = Hint8RowDecoder<256, true>;

// =============================================================================
// 2. Output Epilogue Hooks (`OutEpilogueHook`)
// =============================================================================

/// Direct BF16 identity store (`bfloat(v)`), used by affine / oQ4e BF16 blocks.
struct Bf16IdentityEpilogue {
    QS_STATIC_CONSTEXPR bool kNeedsRot = false;
    QS_STATIC_CONSTEXPR bool kEmitsScales = false;
    QS_STATIC_CONSTEXPR bool kIsF32Out = false;
    QS_STATIC_CONSTEXPR qs_u32 kFwhtBlock = 0u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    typedef bfloat OutElemT;

    static QS_DEVICE QS_FORCEINLINE void store8(
        device bfloat* dst,
        float v0, float v1, float v2, float v3,
        float v4, float v5, float v6, float v7
    ) {
        const metal::vec<bfloat, 4> r0 = metal::vec<bfloat, 4>(bfloat(v0), bfloat(v1), bfloat(v2), bfloat(v3));
        const metal::vec<bfloat, 4> r1 = metal::vec<bfloat, 4>(bfloat(v4), bfloat(v5), bfloat(v6), bfloat(v7));
        *reinterpret_cast<device uint4*>(dst) = uint4(as_type<uint2>(r0), as_type<uint2>(r1));
    }
#endif
};

/// Fused SplitMix64 LUT sign-flip + 256-point FWHT butterfly (`* 0.0625f`) -> BF16 store.
/// Used by HINT8/HINT4L decode & verify (`M = 1..16`) block epilogues (`HC`, `GDN`, `QSA`, `MoE`).
/// Directly reuses `groups/quant/kernels/fwht_butterfly.qkh.hpp`.
struct Fwht256RotEpilogue {
    QS_STATIC_CONSTEXPR bool kNeedsRot = true;
    QS_STATIC_CONSTEXPR bool kEmitsScales = false;
    QS_STATIC_CONSTEXPR bool kIsF32Out = false;
    QS_STATIC_CONSTEXPR qs_u32 kFwhtBlock = 256u;
    QS_STATIC_CONSTEXPR float kInvSqrtH = 0.0625f;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(TNX_SIGN_LUT_H)
    typedef bfloat OutElemT;

    /// Contract-bounded `col_off <= 16384` LUT path (S20: avoids inlining the 64-bit SplitMix64 fallback).
    static QS_DEVICE QS_FORCEINLINE void apply_and_store8_lut(
        device bfloat* dst,
        size_t row_off,
        qs_u32 col_off,
        qs_u32 lane,
        float v0, float v1, float v2, float v3,
        float v4, float v5, float v6, float v7
    ) {
        const uint mask8 = tnx_sign_mask8_lut((size_t)col_off);
        ::qs_fwht::apply_sign_mask8(mask8, v0, v1, v2, v3, v4, v5, v6, v7);
        ::qs_fwht::butterfly_unscaled<8, 256>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
        ::qs_fwht::scale_vec8(v0, v1, v2, v3, v4, v5, v6, v7, as_type<float>(0x3D800000u));
        Bf16IdentityEpilogue::store8(dst + row_off + (size_t)col_off, v0, v1, v2, v3, v4, v5, v6, v7);
    }
#endif
};

} // namespace qs_hooks

#endif // QS_QUANT_DECODER_HOOKS_QKH_HPP



#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#if !defined(TNX_GDN_HK) || !defined(TNX_GDN_HV) || !defined(TNX_GDN_DK) || !defined(TNX_GDN_DV) || !defined(TNX_GDN_CONV_DIM) || !defined(TNX_GDN_CONV_TAPS) || !defined(TNX_GDN_CONV_STATE_ROWS)
#error "TNX_GDN_* constants must be defined by turbonax-fusion-gen from groups/gdn/src/graphs.zig"
#endif

static_assert(TNX_GDN_HK == 16 && TNX_GDN_HV == 32 && TNX_GDN_DK == 128 && TNX_GDN_DV == 128,
              "GdnStepSplit4Core requires HK=16, HV=32, DK=128, DV=128");
static_assert(TNX_GDN_CONV_DIM == 8192 && TNX_GDN_CONV_TAPS == 4 && TNX_GDN_CONV_STATE_ROWS == 3,
              "GdnStepSplit4Core requires C=8192, CONV_TAPS=4, CONV_STATE_ROWS=3");

namespace qs_hooks {

// Mode constants: 0 = DecodeLinear (precomputed a/b), 1 = VerifyFusedAbLinear, 2 = VerifyFusedAbTree.
// Rule 1 (`QsReductionOrder`) and Rule 2 (`QS_QUANT_MAX_DECODE_VERIFY_M == 8u`) come directly from
// Slice 1's single-owner `quant_decoder_hooks.qkh.hpp` (zero duplicate definitions).
template <bool kStateIsF32Val, bool kGateIsF32MlxServeVal, int kModeVal, int kTlVal>
struct GdnStepSplit4Loader {
    static_assert(kModeVal == 0 || kModeVal == 1 || kModeVal == 2, "GdnStepSplit4Loader kMode must be 0, 1, or 2");
    static_assert(kTlVal >= 1 && kTlVal <= int(QS_QUANT_MAX_DECODE_VERIFY_M),
                  "GdnStepSplit4Loader restricts TL strictly to 1..QS_QUANT_MAX_DECODE_VERIFY_M (1..8)");
    static_assert(kModeVal != 1 || kTlVal >= 2, "VerifyFusedAbLinear requires TL in 2..8");
    static_assert(kModeVal != 2 || kTlVal >= 3, "VerifyFusedAbTree requires TL in 3..8");

    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kHk = TNX_GDN_HK;
    QS_STATIC_CONSTEXPR int kHv = TNX_GDN_HV;
    QS_STATIC_CONSTEXPR int kConvDim = TNX_GDN_CONV_DIM;
    QS_STATIC_CONSTEXPR bool kStateIsF32 = kStateIsF32Val;
    QS_STATIC_CONSTEXPR bool kGateIsF32MlxServe = kGateIsF32MlxServeVal;
    QS_STATIC_CONSTEXPR int kMode = kModeVal;
    QS_STATIC_CONSTEXPR bool kFusedAb = (kModeVal != 0);
    QS_STATIC_CONSTEXPR bool kIsTree = (kModeVal == 2);
    QS_STATIC_CONSTEXPR int kTl = kTlVal;
    QS_STATIC_CONSTEXPR int kDvSplit = 4;
    QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrder = QsReductionOrder::kGdn32LaneFloat4SimdSum;
    QS_STATIC_CONSTEXPR int kNKSg = (kTlVal == 2) ? 4 : ((kTlVal <= 4) ? 2 : 1);
    QS_STATIC_CONSTEXPR uint kNkShift = (kTlVal == 2) ? 2u : ((kTlVal <= 4) ? 1u : 0u);

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_qkv[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx]);
    }
};

// ── Concrete Loader Hooks (HINT8/HINT4L BF16 state + Bf16Hint gate) ──
#define QS_GDN_SPLIT4_LOADER_DECL(Name_, F32St_, F32Gate_, Mode_, Tl_) \
    struct Name_ { \
        typedef GdnStepSplit4Loader<F32St_, F32Gate_, Mode_, Tl_> Impl; \
        QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrder = Impl::kReductionOrder; \
        template <typename CtxT> \
        static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } \
    }

QS_GDN_SPLIT4_LOADER_DECL(GdnStepSplit4DecBf16Tl1Loader, false, false, 0, 1);
QS_GDN_SPLIT4_LOADER_DECL(GdnStepSplit4DecBf16Tl8Loader, false, false, 0, 8);

QS_GDN_SPLIT4_LOADER_DECL(GdnStepSplit4VerLinBf16Tl2Loader, false, false, 1, 2);
QS_GDN_SPLIT4_LOADER_DECL(GdnStepSplit4VerLinBf16Tl3Loader, false, false, 1, 3);
QS_GDN_SPLIT4_LOADER_DECL(GdnStepSplit4VerLinBf16Tl4Loader, false, false, 1, 4);
QS_GDN_SPLIT4_LOADER_DECL(GdnStepSplit4VerLinBf16Tl5Loader, false, false, 1, 5);
QS_GDN_SPLIT4_LOADER_DECL(GdnStepSplit4VerLinBf16Tl6Loader, false, false, 1, 6);
QS_GDN_SPLIT4_LOADER_DECL(GdnStepSplit4VerLinBf16Tl7Loader, false, false, 1, 7);
QS_GDN_SPLIT4_LOADER_DECL(GdnStepSplit4VerLinBf16Tl8Loader, false, false, 1, 8);

QS_GDN_SPLIT4_LOADER_DECL(GdnStepSplit4VerTreeBf16Tl3Loader, false, false, 2, 3);
QS_GDN_SPLIT4_LOADER_DECL(GdnStepSplit4VerTreeBf16Tl4Loader, false, false, 2, 4);
QS_GDN_SPLIT4_LOADER_DECL(GdnStepSplit4VerTreeBf16Tl5Loader, false, false, 2, 5);
QS_GDN_SPLIT4_LOADER_DECL(GdnStepSplit4VerTreeBf16Tl6Loader, false, false, 2, 6);
QS_GDN_SPLIT4_LOADER_DECL(GdnStepSplit4VerTreeBf16Tl7Loader, false, false, 2, 7);
QS_GDN_SPLIT4_LOADER_DECL(GdnStepSplit4VerTreeBf16Tl8Loader, false, false, 2, 8);

#undef QS_GDN_SPLIT4_LOADER_DECL

// Compile-time Rule 1 guard using Slice 1's single-owner `QS_ASSERT_ROW_INVARIANT_ORDER`.
QS_ASSERT_ROW_INVARIANT_ORDER(GdnStepSplit4DecBf16Tl1Loader, GdnStepSplit4DecBf16Tl8Loader);
QS_ASSERT_ROW_INVARIANT_ORDER(GdnStepSplit4DecBf16Tl1Loader, GdnStepSplit4VerLinBf16Tl8Loader);
QS_ASSERT_ROW_INVARIANT_ORDER(GdnStepSplit4DecBf16Tl1Loader, GdnStepSplit4VerTreeBf16Tl8Loader);

// ── Concrete Store Hooks (Stage 1 writes SLC-resident `y_out` + mode-specific state/replay outputs) ──
struct GdnStepSplit4YStore {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_y_out[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx] = out;
        return out;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct GdnStepSplit4Core {
    QS_STATIC_CONSTEXPR ::qs_hooks::QsReductionOrder kM1ReductionOrder =
        ::qs_hooks::QsReductionOrder::kGdn32LaneFloat4SimdSum;
    QS_STATIC_CONSTEXPR ::qs_hooks::QsReductionOrder kVerifyReductionOrder =
        ::qs_hooks::QsReductionOrder::kGdn32LaneFloat4SimdSum;
    static_assert(
        ::qs_hooks::QsAssertRowInvariantOrder<kM1ReductionOrder, kVerifyReductionOrder>::value,
        "Rule 1: M=1 decode and TL=2..8 verify MUST share identical QsReductionOrder"
    );
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <bool Cond, typename T, typename F>
    struct CondType { typedef T type; };
    template <typename T, typename F>
    struct CondType<false, T, F> { typedef F type; };

    // Zero-alloca SSA register bank holding branch-parent snapshots for DFlash2 tree verify.
    // Because every parent index in a topological tree with `par != t - 1` satisfies
    // `0 <= par <= TL - 3`, only `MaxKept = TL - 2` (`1..6` for `TL = 3..8`) slots can ever be read.
    // Zero-initialized + branchless `select` eliminates `undef` loop-header PHIs and multi-way
    // `switch` CFGs (`N >= 4` at `TL >= 6`), which Apple Metal 4.0 / M5 AGX miscompiles.
    template <typename SlotVec, int N>
    struct TreeKeptBank {
        TreeKeptBank<SlotVec, N - 1> prev;
        SlotVec r0, r1, r2, r3;

        QS_DEVICE QS_FORCEINLINE void init_zero() {
            prev.init_zero();
            r0 = SlotVec(0);
            r1 = SlotVec(0);
            r2 = SlotVec(0);
            r3 = SlotVec(0);
        }

        QS_DEVICE QS_FORCEINLINE void store(int idx, SlotVec s0, SlotVec s1, SlotVec s2, SlotVec s3) {
            prev.store(idx, s0, s1, s2, s3);
            const bool hit = (idx == (N - 1));
            r0 = hit ? s0 : r0;
            r1 = hit ? s1 : r1;
            r2 = hit ? s2 : r2;
            r3 = hit ? s3 : r3;
        }

        QS_DEVICE QS_FORCEINLINE void load(
            int idx,
            thread SlotVec& s0,
            thread SlotVec& s1,
            thread SlotVec& s2,
            thread SlotVec& s3
        ) const {
            prev.load(idx, s0, s1, s2, s3);
            const bool hit = (idx == (N - 1));
            s0 = hit ? r0 : s0;
            s1 = hit ? r1 : s1;
            s2 = hit ? r2 : s2;
            s3 = hit ? r3 : s3;
        }
    };

    template <typename SlotVec>
    struct TreeKeptBank<SlotVec, 0> {
        QS_DEVICE QS_FORCEINLINE void init_zero() {}
        QS_DEVICE QS_FORCEINLINE void store(int, SlotVec, SlotVec, SlotVec, SlotVec) {}
        QS_DEVICE QS_FORCEINLINE void load(int, thread SlotVec&, thread SlotVec&, thread SlotVec&, thread SlotVec&) const {}
    };

    // Exact mlx-serve@6cb55125 `log1p.metal:1-6` (`0x7F7FFFFFu` == exact IEEE-754 `FLT_MAX`).
    static QS_DEVICE QS_FORCEINLINE float msv_log1p(float x) {
        const float flt_max = as_type<float>(0x7F7FFFFFu);
        const float xp1 = 1.0f + x;
        if (xp1 == flt_max) {
            return flt_max;
        }
        if (xp1 == 1.0f) {
            return x;
        }
        return x * (metal::log(xp1) / (xp1 - 1.0f));
    }

    // Gate formula hook:
    //   - `kGateIsF32MlxServe == false`: exact HINT8/HINT4L `GdnDecode1DispCore`/`GdnVerify1DispCore`
    //   - `kGateIsF32MlxServe == true`:  exact mlx-serve@6cb55125 `decode_k1.metal:64-67` / `log1p.metal:1-6`
    template <bool kGateIsF32MlxServe>
    static QS_DEVICE QS_FORCEINLINE void compute_gate(
        bfloat av,
        bfloat bv,
        bfloat a_log_v,
        bfloat dt_bias_v,
        thread float& out_g,
        thread float& out_beta
    ) {
        const float ea = metal::precise::exp(float(a_log_v));
        const bfloat abv = bfloat(metal::fabs(float(bv)));
        const bfloat by = bfloat(1) / (bfloat(1) + bfloat(metal::exp(float(abv))));
        const bfloat bsig = (bv < bfloat(0)) ? by : (bfloat(1) - by);
        const float apd = float(av) + float(dt_bias_v);
        float sp;
        if constexpr (kGateIsF32MlxServe) {
            sp = msv_log1p(metal::precise::exp(apd));
        } else {
            if (apd > 20.0f) {
                sp = apd;
            } else {
                const float ex = metal::precise::exp(apd);
                const float xp1 = 1.0f + ex;
                if (xp1 == 1.0f) {
                    sp = ex;
                } else {
                    sp = ex * (metal::log(xp1) / (xp1 - 1.0f));
                }
            }
        }
        out_g = metal::precise::exp(-(ea * sp));
        out_beta = float(bsig);
    }

    static QS_DEVICE QS_FORCEINLINE float run_sub_ab(
        const device bfloat* xr,
        const device bfloat* w_col,
        uint w_str,
        uint sub_chunk,
        uint c_idx
    ) {
        float acc = 0.0f;
        const uint k_start = c_idx * sub_chunk;
        const uint k_end = k_start + sub_chunk;
        for (uint k = k_start; k < k_end; k += 4u) {
            const metal::vec<bfloat, 4> x4 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(xr + k);
            const device bfloat* wk = w_col + k * w_str;
#pragma clang loop unroll(full)
            for (uint r = 0u; r < 4u; ++r) {
                const float xv = float(x4[r]);
                const float wv = float(wk[r * w_str]);
                acc = metal::fma(xv, wv, acc);
            }
        }
        return acc;
    }

    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> load_tap4(
        const device bfloat* conv_state_b,
        const device bfloat* qkv_b,
        uint c_dim,
        uint qs_stride,
        int w_row,
        uint ch_base
    ) {
        return (w_row < 3)
            ? *reinterpret_cast<const device metal::vec<bfloat, 4>*>(conv_state_b + uint(w_row) * c_dim + ch_base)
            : *reinterpret_cast<const device metal::vec<bfloat, 4>*>(qkv_b + uint(w_row - 3) * qs_stride + ch_base);
    }

    static QS_DEVICE QS_FORCEINLINE bfloat conv_silu_elem(
        const device bfloat* conv_w,
        uint ch_base,
        uint i,
        metal::vec<bfloat, 4> tap0,
        metal::vec<bfloat, 4> tap1,
        metal::vec<bfloat, 4> tap2,
        metal::vec<bfloat, 4> tap3
    ) {
        const metal::vec<bfloat, 4> cw = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(
            conv_w + size_t(ch_base + i) * 4u);
        float acc = 0.0f;
        acc += float(tap0[i]) * float(cw[0]);
        acc += float(tap1[i]) * float(cw[1]);
        acc += float(tap2[i]) * float(cw[2]);
        acc += float(tap3[i]) * float(cw[3]);
        const bfloat conv = bfloat(acc);
        const bfloat ac = bfloat(metal::fabs(float(conv)));
        const bfloat sy = bfloat(1) / (bfloat(1) + bfloat(metal::exp(float(ac))));
        const bfloat sig = (conv < bfloat(0)) ? sy : (bfloat(1) - sy);
        return conv * sig;
    }

    static QS_DEVICE QS_FORCEINLINE bfloat conv_silu_qk_elem(
        const device bfloat* conv_w,
        uint ch_base,
        uint i,
        metal::vec<bfloat, 4> tap0,
        metal::vec<bfloat, 4> tap1,
        metal::vec<bfloat, 4> tap2,
        metal::vec<bfloat, 4> tap3,
        thread float& sumsq
    ) {
        const bfloat act_v = conv_silu_elem(conv_w, ch_base, i, tap0, tap1, tap2, tap3);
        const float vf = float(act_v);
        sumsq += vf * vf;
        return act_v;
    }

    template <bool kStateIsF32>
    static QS_DEVICE QS_FORCEINLINE float4 load_state4(
        const device void* state_in_raw,
        uint b_idx,
        uint hv_idx,
        uint dv_base,
        uint lane,
        uint r_off
    ) {
        const size_t base =
            (((size_t(b_idx) * size_t(TNX_GDN_HV) + size_t(hv_idx)) << 7u) + size_t(dv_base + r_off)) * 128u +
            (size_t(lane) << 2u);
        if constexpr (kStateIsF32) {
            const device float* st = reinterpret_cast<const device float*>(state_in_raw);
            return *reinterpret_cast<const device float4*>(st + base);
        } else {
            const device bfloat* st = reinterpret_cast<const device bfloat*>(state_in_raw);
            const metal::vec<bfloat, 4> s4 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(st + base);
            return float4(float(s4[0]), float(s4[1]), float(s4[2]), float(s4[3]));
        }
    }

    template <bool kStateIsF32>
    static QS_DEVICE QS_FORCEINLINE void store_state4(
        device void* state_out_raw,
        uint b_idx,
        uint hv_idx,
        uint dv_base,
        uint lane,
        uint r_off,
        float4 st
    ) {
        const size_t base =
            (((size_t(b_idx) * size_t(TNX_GDN_HV) + size_t(hv_idx)) << 7u) + size_t(dv_base + r_off)) * 128u +
            (size_t(lane) << 2u);
        if constexpr (kStateIsF32) {
            device float* so = reinterpret_cast<device float*>(state_out_raw);
            *reinterpret_cast<device float4*>(so + base) = st;
        } else {
            device bfloat* so = reinterpret_cast<device bfloat*>(state_out_raw);
            *reinterpret_cast<device metal::vec<bfloat, 4>*>(so + base) =
                metal::vec<bfloat, 4>(bfloat(st.x), bfloat(st.y), bfloat(st.z), bfloat(st.w));
        }
    }

    template <bool kStateIsF32>
    static QS_DEVICE QS_FORCEINLINE bfloat step_row(
        thread float4& st,
        float vt_r,
        float4 kk,
        float4 qq,
        float g,
        float beta
    ) {
        float kv_mem = 0.0f;
        st.x = st.x * g; kv_mem += st.x * kk.x;
        st.y = st.y * g; kv_mem += st.y * kk.y;
        st.z = st.z * g; kv_mem += st.z * kk.z;
        st.w = st.w * g; kv_mem += st.w * kk.w;
        kv_mem = metal::simd_sum(kv_mem);
        const float delta = (vt_r - kv_mem) * beta;
        float out = 0.0f;
        st.x = st.x + kk.x * delta; out += st.x * qq.x;
        st.y = st.y + kk.y * delta; out += st.y * qq.y;
        st.z = st.z + kk.z * delta; out += st.z * qq.z;
        st.w = st.w + kk.w * delta; out += st.w * qq.w;
        out = metal::simd_sum(out);
        if constexpr (!kStateIsF32) {
            const metal::vec<bfloat, 4> sr = metal::vec<bfloat, 4>(bfloat(st.x), bfloat(st.y), bfloat(st.z), bfloat(st.w));
            st = float4(float(sr[0]), float(sr[1]), float(sr[2]), float(sr[3]));
        }
        return bfloat(out);
    }

    template <bool kStateIsF32>
    static QS_DEVICE QS_FORCEINLINE typename CondType<kStateIsF32, float4, uint2>::type
    pack_kept4(float4 s) {
        if constexpr (kStateIsF32) {
            return s;
        } else {
            return as_type<uint2>(metal::vec<bfloat, 4>(bfloat(s.x), bfloat(s.y), bfloat(s.z), bfloat(s.w)));
        }
    }

    template <bool kStateIsF32>
    static QS_DEVICE QS_FORCEINLINE float4 unpack_kept4(
        typename CondType<kStateIsF32, float4, uint2>::type v
    ) {
        if constexpr (kStateIsF32) {
            return v;
        } else {
            const metal::vec<bfloat, 4> bv = as_type<metal::vec<bfloat, 4>>(v);
            return float4(float(bv[0]), float(bv[1]), float(bv[2]), float(bv[3]));
        }
    }
#endif

    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        typedef typename Binding::in_t::Impl InLoader;
        constexpr qs_u32 dv_tile = qs_u32(TNX_GDN_DV / InLoader::kDvSplit); // 32
        constexpr qs_u32 row_bytes = qs_u32(TNX_GDN_DK) * 2u + qs_u32(TNX_GDN_DK) * 2u + dv_tile * 2u + 8u; // 584
        constexpr qs_u32 ab_bytes = InLoader::kFusedAb ? (8u * 2u * 4u) : 0u; // 64 or 0
        return ((qs_u32(InLoader::kTl) * row_bytes + ab_bytes + 15u) / 16u) * 16u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) qs__tg_smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        typedef typename Binding::in_t::Impl InLoader;

        constexpr uint HK = uint(InLoader::kHk); // 16
        constexpr uint HV = uint(InLoader::kHv); // 32
        constexpr uint TL = uint(InLoader::kTl); // 1..8
        constexpr uint DV_TILE = uint(TNX_GDN_DV / InLoader::kDvSplit); // 32
        constexpr uint TG_SG = 8u;
        constexpr uint ROWS_PER_SG = DV_TILE / TG_SG; // 4
        constexpr uint C_DIM = uint(TNX_GDN_CONV_DIM); // 8192
        constexpr bool STATE_F32 = InLoader::kStateIsF32;
        constexpr bool GATE_MLX = InLoader::kGateIsF32MlxServe;
        constexpr bool FUSED_AB = InLoader::kFusedAb;
        constexpr bool IS_TREE = InLoader::kIsTree;
        constexpr int N_K_SG = InLoader::kNKSg;
        constexpr uint NK_SHIFT = InLoader::kNkShift;
        static_assert(DV_TILE == 32u && ROWS_PER_SG == 4u, "GdnStepSplit4Core requires DV_TILE=32, ROWS_PER_SG=4");
        static_assert(
            ::qs_hooks::QsAssertRowInvariantOrder<
                InLoader::kReductionOrder,
                ::qs_hooks::GdnStepSplit4Loader<STATE_F32, GATE_MLX, 0, 1>::kReductionOrder
            >::value &&
            ::qs_hooks::QsAssertRowInvariantOrder<InLoader::kReductionOrder, kM1ReductionOrder>::value &&
            ::qs_hooks::QsAssertRowInvariantOrder<InLoader::kReductionOrder, kVerifyReductionOrder>::value,
            "Rule 1: GdnStepSplit4Core M=1 and TL=2..8 loaders MUST share identical QsReductionOrder"
        );

        const uint lane = QS_HW_LANE_ID();
        const uint sgid = QS_HW_WARP_ID();
        const uint dv_tile = QS_BLOCK_IDX_X();
        const uint hv_idx = QS_BLOCK_IDX_Y();
        const uint b_idx = QS_BLOCK_IDX_Z();
        const uint hk_idx = hv_idx >> 1u; // HV / HK == 2
        const uint dv_base = (dv_tile << 5u) + (sgid << 2u);

        const uint qs_stride = p.qs__op_qs_stride;

        struct StepSplit4Smem {
            bfloat q_smem[TL][128];
            bfloat k_smem[TL][128];
            bfloat v_smem[TL][DV_TILE];
            float g_smem[TL];
            float b_smem[TL];
            float red_ab[FUSED_AB ? TG_SG : 1u][FUSED_AB ? 2u : 1u];
        };
        // Exact non-fused size is `TL * 584` (ignoring trailing 4-byte placeholder when !FUSED_AB).
        static_assert(
            (FUSED_AB ? sizeof(StepSplit4Smem) : (TL * 584u)) <= smem_bytes<Binding>(),
            "StepSplit4Smem exceeds smem_bytes"
        );
        threadgroup StepSplit4Smem& smem = *reinterpret_cast<threadgroup StepSplit4Smem*>(qs__tg_smem);

        const device bfloat* qkv_b = reinterpret_cast<const device bfloat*>(b.qs__op_qkv) +
            size_t(b_idx) * size_t(TL) * size_t(qs_stride);
        const device bfloat* conv_state_b = reinterpret_cast<const device bfloat*>(b.qs__op_conv_state) +
            size_t(b_idx) * 3u * size_t(C_DIM);
        const device bfloat* conv_w = reinterpret_cast<const device bfloat*>(b.qs__op_conv_w);
        const device bfloat* a_log = reinterpret_cast<const device bfloat*>(b.qs__op_a_log);
        const device bfloat* dt_bias = reinterpret_cast<const device bfloat*>(b.qs__op_dt_bias);
        const bfloat q_scale = reinterpret_cast<const device bfloat*>(b.qs__op_q_scale)[0];
        const bfloat k_scale = reinterpret_cast<const device bfloat*>(b.qs__op_k_scale)[0];

        device bfloat* y_out_b = reinterpret_cast<device bfloat*>(b.qs__op_y_out) +
            size_t(b_idx) * size_t(TL) * size_t(HV * 128u);

        // ── Stage 0 (Verify modes only): exact 128-chunk balanced binary-tree A/B dot product ──
        if constexpr (FUSED_AB) {
            const uint k_dim = p.qs__op_k_dim;
            const device bfloat* x_in_b = reinterpret_cast<const device bfloat*>(b.qs__op_x_in) +
                size_t(b_idx) * size_t(TL) * size_t(k_dim);
            const device bfloat* w_ab = reinterpret_cast<const device bfloat*>(b.qs__op_w_ab);

            if (sgid < uint(TL) * uint(N_K_SG)) {
                const uint sg_t = sgid >> NK_SHIFT;
                const uint k_sg = sgid & (uint(N_K_SG) - 1u);
                const uint slot16 = lane & 15u;
                const uint is_b = lane >> 4u;
                const uint sub_chunk = k_dim >> 7u;
                const device bfloat* xr = x_in_b + size_t(sg_t) * size_t(k_dim);
                const uint w_str = 2u * HV;
                const device bfloat* w_col = w_ab + (hv_idx + (is_b != 0u ? HV : 0u));

                float acc = 0.0f;
                if constexpr (N_K_SG == 4) {
                    const uint c0 = ((k_sg << 4u) + slot16) << 1u;
                    const float e0 = run_sub_ab(xr, w_col, w_str, sub_chunk, c0 + 0u);
                    const float e1 = run_sub_ab(xr, w_col, w_str, sub_chunk, c0 + 1u);
                    {
#pragma clang fp reassociate(off)
                        acc = e0 + e1;
                    }
                } else if constexpr (N_K_SG == 2) {
                    const uint c0 = ((k_sg << 4u) + slot16) << 2u;
                    const float p0 = run_sub_ab(xr, w_col, w_str, sub_chunk, c0 + 0u);
                    const float p1 = run_sub_ab(xr, w_col, w_str, sub_chunk, c0 + 1u);
                    const float p2 = run_sub_ab(xr, w_col, w_str, sub_chunk, c0 + 2u);
                    const float p3 = run_sub_ab(xr, w_col, w_str, sub_chunk, c0 + 3u);
                    {
#pragma clang fp reassociate(off)
                        acc = (p0 + p1) + (p2 + p3);
                    }
                } else {
                    const uint c0 = slot16 << 3u;
                    const float p0 = run_sub_ab(xr, w_col, w_str, sub_chunk, c0 + 0u);
                    const float p1 = run_sub_ab(xr, w_col, w_str, sub_chunk, c0 + 1u);
                    const float p2 = run_sub_ab(xr, w_col, w_str, sub_chunk, c0 + 2u);
                    const float p3 = run_sub_ab(xr, w_col, w_str, sub_chunk, c0 + 3u);
                    const float p4 = run_sub_ab(xr, w_col, w_str, sub_chunk, c0 + 4u);
                    const float p5 = run_sub_ab(xr, w_col, w_str, sub_chunk, c0 + 5u);
                    const float p6 = run_sub_ab(xr, w_col, w_str, sub_chunk, c0 + 6u);
                    const float p7 = run_sub_ab(xr, w_col, w_str, sub_chunk, c0 + 7u);
                    {
#pragma clang fp reassociate(off)
                        acc = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
                    }
                }
                {
#pragma clang fp reassociate(off)
                    acc += simd_shuffle_xor(acc, ushort(1u));
                    acc += simd_shuffle_xor(acc, ushort(2u));
                    acc += simd_shuffle_xor(acc, ushort(4u));
                    acc += simd_shuffle_xor(acc, ushort(8u));
                }
                const float tot_b = simd_shuffle(acc, ushort(16u));
                if (lane == 0u) {
                    smem.red_ab[sgid][0] = acc;
                    smem.red_ab[sgid][1] = tot_b;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // ── Stage 1: Conv1d(k=4) + SiLU + Q/K RMSNorm + conv_out / replay prework ──
        // Division-free `(t, jc)` job walk across `TL * 3 <= 24` jobs (at most 3 iterations per SG).
        const bool write_hk = (dv_tile == 0u) && ((hv_idx & 1u) == 0u);

        auto run_stage1_job = [&](uint t, uint jc) __attribute__((always_inline)) {
            if (jc < 2u) {
                const uint cb = (jc == 0u) ? (hk_idx << 7u) : ((HK << 7u) + (hk_idx << 7u));
                const uint ch_base = cb + (lane << 2u);
                vec<bfloat, 4> tap0, tap1, tap2, tap3;
                if constexpr (IS_TREE) {
                    const device int* parents = b.qs__op_parents;
                    const uint pbase = TL + (t << 2u);
                    tap0 = load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, parents[pbase + 0u], ch_base);
                    tap1 = load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, parents[pbase + 1u], ch_base);
                    tap2 = load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, parents[pbase + 2u], ch_base);
                    tap3 = load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, parents[pbase + 3u], ch_base);
                } else {
                    tap0 = load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, int(t) + 0, ch_base);
                    tap1 = load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, int(t) + 1, ch_base);
                    tap2 = load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, int(t) + 2, ch_base);
                    tap3 = load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, int(t) + 3, ch_base);
                }

                if (write_hk) {
                    if constexpr (!IS_TREE) {
                        device bfloat* conv_out_b = reinterpret_cast<device bfloat*>(b.qs__op_conv_out) +
                            size_t(b_idx) * 3u * size_t(C_DIM);
                        if (t == 0u) {
                            if constexpr (TL == 1u) {
                                *reinterpret_cast<device vec<bfloat, 4>*>(conv_out_b + 0u * size_t(C_DIM) + ch_base) = tap1;
                                *reinterpret_cast<device vec<bfloat, 4>*>(conv_out_b + 1u * size_t(C_DIM) + ch_base) = tap2;
                                *reinterpret_cast<device vec<bfloat, 4>*>(conv_out_b + 2u * size_t(C_DIM) + ch_base) = tap3;
                            } else {
                                *reinterpret_cast<device vec<bfloat, 4>*>(conv_out_b + 0u * size_t(C_DIM) + ch_base) =
                                    load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, int(TL) + 0, ch_base);
                                *reinterpret_cast<device vec<bfloat, 4>*>(conv_out_b + 1u * size_t(C_DIM) + ch_base) =
                                    load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, int(TL) + 1, ch_base);
                                *reinterpret_cast<device vec<bfloat, 4>*>(conv_out_b + 2u * size_t(C_DIM) + ch_base) =
                                    load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, int(TL) + 2, ch_base);
                            }
                        }
                    }
                    if constexpr (FUSED_AB) {
                        device bfloat* conv_in_b = reinterpret_cast<device bfloat*>(b.qs__op_conv_in) +
                            size_t(b_idx) * size_t(3u + TL) * size_t(C_DIM);
                        const vec<bfloat, 4> cur_qkv = *reinterpret_cast<const device vec<bfloat, 4>*>(
                            qkv_b + t * qs_stride + ch_base);
                        *reinterpret_cast<device vec<bfloat, 4>*>(conv_in_b + (3u + t) * C_DIM + ch_base) = cur_qkv;
                        if (t < 3u) {
                            *reinterpret_cast<device vec<bfloat, 4>*>(conv_in_b + t * C_DIM + ch_base) =
                                *reinterpret_cast<const device vec<bfloat, 4>*>(conv_state_b + t * C_DIM + ch_base);
                        }
                        if constexpr (TL == 2u) {
                            if (t == 0u) {
                                *reinterpret_cast<device vec<bfloat, 4>*>(conv_in_b + 2u * C_DIM + ch_base) =
                                    *reinterpret_cast<const device vec<bfloat, 4>*>(conv_state_b + 2u * C_DIM + ch_base);
                            }
                        }
                    }
                }

                float sumsq = 0.0f;
                const bfloat act0 = conv_silu_qk_elem(conv_w, ch_base, 0u, tap0, tap1, tap2, tap3, sumsq);
                const bfloat act1 = conv_silu_qk_elem(conv_w, ch_base, 1u, tap0, tap1, tap2, tap3, sumsq);
                const bfloat act2 = conv_silu_qk_elem(conv_w, ch_base, 2u, tap0, tap1, tap2, tap3, sumsq);
                const bfloat act3 = conv_silu_qk_elem(conv_w, ch_base, 3u, tap0, tap1, tap2, tap3, sumsq);

                sumsq = simd_sum(sumsq);
                const float inv = precise::rsqrt(sumsq / 128.0f + 1e-6f);
                const bfloat scale = (jc == 0u) ? q_scale : k_scale;
                const vec<bfloat, 4> qkv_v = vec<bfloat, 4>(
                    scale * bfloat(1) * bfloat(float(act0) * inv),
                    scale * bfloat(1) * bfloat(float(act1) * inv),
                    scale * bfloat(1) * bfloat(float(act2) * inv),
                    scale * bfloat(1) * bfloat(float(act3) * inv));
                threadgroup bfloat* sm = (jc == 0u) ? smem.q_smem[t] : smem.k_smem[t];
                *reinterpret_cast<threadgroup vec<bfloat, 4>*>(sm + (lane << 2u)) = qkv_v;
                if constexpr (FUSED_AB) {
                    if (jc == 1u && write_hk) {
                        device float* pk_b = b.qs__op_pk + size_t(b_idx) * size_t(TL) * size_t(HK * 128u);
                        *reinterpret_cast<device float4*>(pk_b + ((size_t(t) * size_t(HK) + size_t(hk_idx)) << 7u) + (lane << 2u)) =
                            float4(float(qkv_v[0]), float(qkv_v[1]), float(qkv_v[2]), float(qkv_v[3]));
                    }
                }
            } else if (lane < (DV_TILE >> 2u)) {
                const uint ch_base = (2u * HK << 7u) + (hv_idx << 7u) + (dv_tile << 5u) + (lane << 2u);
                vec<bfloat, 4> tap0, tap1, tap2, tap3;
                if constexpr (IS_TREE) {
                    const device int* parents = b.qs__op_parents;
                    const uint pbase = TL + (t << 2u);
                    tap0 = load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, parents[pbase + 0u], ch_base);
                    tap1 = load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, parents[pbase + 1u], ch_base);
                    tap2 = load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, parents[pbase + 2u], ch_base);
                    tap3 = load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, parents[pbase + 3u], ch_base);
                } else {
                    tap0 = load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, int(t) + 0, ch_base);
                    tap1 = load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, int(t) + 1, ch_base);
                    tap2 = load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, int(t) + 2, ch_base);
                    tap3 = load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, int(t) + 3, ch_base);
                }

                if constexpr (!IS_TREE) {
                    device bfloat* conv_out_b = reinterpret_cast<device bfloat*>(b.qs__op_conv_out) +
                        size_t(b_idx) * 3u * size_t(C_DIM);
                    if (t == 0u) {
                        if constexpr (TL == 1u) {
                            *reinterpret_cast<device vec<bfloat, 4>*>(conv_out_b + 0u * size_t(C_DIM) + ch_base) = tap1;
                            *reinterpret_cast<device vec<bfloat, 4>*>(conv_out_b + 1u * size_t(C_DIM) + ch_base) = tap2;
                            *reinterpret_cast<device vec<bfloat, 4>*>(conv_out_b + 2u * size_t(C_DIM) + ch_base) = tap3;
                        } else {
                            *reinterpret_cast<device vec<bfloat, 4>*>(conv_out_b + 0u * size_t(C_DIM) + ch_base) =
                                load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, int(TL) + 0, ch_base);
                            *reinterpret_cast<device vec<bfloat, 4>*>(conv_out_b + 1u * size_t(C_DIM) + ch_base) =
                                load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, int(TL) + 1, ch_base);
                            *reinterpret_cast<device vec<bfloat, 4>*>(conv_out_b + 2u * size_t(C_DIM) + ch_base) =
                                load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, int(TL) + 2, ch_base);
                        }
                    }
                }
                if constexpr (FUSED_AB) {
                    device bfloat* conv_in_b = reinterpret_cast<device bfloat*>(b.qs__op_conv_in) +
                        size_t(b_idx) * size_t(3u + TL) * size_t(C_DIM);
                    const vec<bfloat, 4> cur_qkv = *reinterpret_cast<const device vec<bfloat, 4>*>(
                        qkv_b + t * qs_stride + ch_base);
                    *reinterpret_cast<device vec<bfloat, 4>*>(conv_in_b + (3u + t) * C_DIM + ch_base) = cur_qkv;
                    if (t < 3u) {
                        *reinterpret_cast<device vec<bfloat, 4>*>(conv_in_b + t * C_DIM + ch_base) =
                            *reinterpret_cast<const device vec<bfloat, 4>*>(conv_state_b + t * C_DIM + ch_base);
                    }
                    if constexpr (TL == 2u) {
                        if (t == 0u) {
                            *reinterpret_cast<device vec<bfloat, 4>*>(conv_in_b + 2u * C_DIM + ch_base) =
                                *reinterpret_cast<const device vec<bfloat, 4>*>(conv_state_b + 2u * C_DIM + ch_base);
                        }
                    }
                }

                const bfloat act0 = conv_silu_elem(conv_w, ch_base, 0u, tap0, tap1, tap2, tap3);
                const bfloat act1 = conv_silu_elem(conv_w, ch_base, 1u, tap0, tap1, tap2, tap3);
                const bfloat act2 = conv_silu_elem(conv_w, ch_base, 2u, tap0, tap1, tap2, tap3);
                const bfloat act3 = conv_silu_elem(conv_w, ch_base, 3u, tap0, tap1, tap2, tap3);
                *reinterpret_cast<threadgroup vec<bfloat, 4>*>(smem.v_smem[t] + (lane << 2u)) =
                    vec<bfloat, 4>(act0, act1, act2, act3);
                if constexpr (FUSED_AB) {
                    device float* pv_b = b.qs__op_pv + size_t(b_idx) * size_t(TL) * size_t(HV * 128u);
                    *reinterpret_cast<device float4*>(pv_b + ((size_t(t) * size_t(HV) + size_t(hv_idx)) << 7u) + (dv_tile << 5u) + (lane << 2u)) =
                        float4(float(act0), float(act1), float(act2), float(act3));
                }
            }
        };

        // Fully unrolled division-free job dispatch across `TL * 3` jobs (`TL in 1..8`, `TG_SG == 8`).
        if constexpr (TL == 1u) {
            if (sgid < 3u) run_stage1_job(0u, sgid);
        } else if constexpr (TL == 2u) {
            if (sgid < 6u) {
                const uint t = (sgid >= 3u) ? 1u : 0u;
                run_stage1_job(t, sgid - t * 3u);
            }
        } else {
            // Round 0: job = sgid (0..7)
            {
                const uint t = (sgid >= 6u) ? 2u : ((sgid >= 3u) ? 1u : 0u);
                run_stage1_job(t, sgid - t * 3u);
            }
            // Round 1: job = sgid + 8 (8..15)
            if (sgid + 8u < TL * 3u) {
                const uint job = sgid + 8u;
                const uint t = (job >= 15u) ? 5u : ((job >= 12u) ? 4u : ((job >= 9u) ? 3u : 2u));
                run_stage1_job(t, job - t * 3u);
            }
            // Round 2: job = sgid + 16 (16..23)
            if constexpr (TL * 3u > 16u) {
                if (sgid + 16u < TL * 3u) {
                    const uint job = sgid + 16u;
                    const uint t = (job >= 21u) ? 7u : ((job >= 18u) ? 6u : 5u);
                    run_stage1_job(t, job - t * 3u);
                }
            }
        }

        // ── Stage 2: Gate `g` & `beta` (overlapped on idle SG at TL=1; `sgid < TL` for TL=2..8) ──
        if constexpr (FUSED_AB) {
            if (lane == 0u && sgid < TL) {
                const uint t_ab = sgid;
                const uint base = t_ab << NK_SHIFT;
                float tot_a;
                float tot_b;
                if constexpr (N_K_SG == 4) {
#pragma clang fp reassociate(off)
                    const float va0 = smem.red_ab[base + 0u][0] + smem.red_ab[base + 1u][0];
                    const float va1 = smem.red_ab[base + 2u][0] + smem.red_ab[base + 3u][0];
                    tot_a = va0 + va1;
                    const float vb0 = smem.red_ab[base + 0u][1] + smem.red_ab[base + 1u][1];
                    const float vb1 = smem.red_ab[base + 2u][1] + smem.red_ab[base + 3u][1];
                    tot_b = vb0 + vb1;
                } else if constexpr (N_K_SG == 2) {
#pragma clang fp reassociate(off)
                    tot_a = smem.red_ab[base + 0u][0] + smem.red_ab[base + 1u][0];
                    tot_b = smem.red_ab[base + 0u][1] + smem.red_ab[base + 1u][1];
                } else {
                    tot_a = smem.red_ab[base][0];
                    tot_b = smem.red_ab[base][1];
                }
                float gf, bf;
                compute_gate<GATE_MLX>(bfloat(tot_a), bfloat(tot_b), a_log[hv_idx], dt_bias[hv_idx], gf, bf);
                smem.g_smem[t_ab] = gf;
                smem.b_smem[t_ab] = bf;
                if (dv_tile == 0u) {
                    device float* pg_b = b.qs__op_pg + size_t(b_idx) * size_t(TL) * size_t(HV * 2u);
                    pg_b[(size_t(t_ab) * size_t(HV) + size_t(hv_idx)) * 2u] = gf;
                    pg_b[(size_t(t_ab) * size_t(HV) + size_t(hv_idx)) * 2u + 1u] = bf;
                }
            }
        } else {
            // Precomputed `a_in`/`b_in`: at `TL == 1` run on idle `sgid == 3` in parallel with Q/K/V SGs!
            const uint gate_sg_cond = (TL == 1u) ? (sgid == 3u) : (sgid < TL);
            if (lane == 0u && gate_sg_cond) {
                const uint t_ab = (TL == 1u) ? 0u : sgid;
                const uint ab_stride = p.qs__op_ab_stride;
                const uint a_off = p.qs__op_a_off;
                const uint b_off = p.qs__op_b_off;
                const device bfloat* a_in_b = reinterpret_cast<const device bfloat*>(b.qs__op_a_in) +
                    size_t(b_idx) * size_t(TL) * size_t(ab_stride);
                const device bfloat* b_in_b = reinterpret_cast<const device bfloat*>(b.qs__op_b_in) +
                    size_t(b_idx) * size_t(TL) * size_t(ab_stride);
                const bfloat av = a_in_b[size_t(t_ab) * size_t(ab_stride) + size_t(a_off) + size_t(hv_idx)];
                const bfloat bv = b_in_b[size_t(t_ab) * size_t(ab_stride) + size_t(b_off) + size_t(hv_idx)];
                float gf, bf;
                compute_gate<GATE_MLX>(av, bv, a_log[hv_idx], dt_bias[hv_idx], gf, bf);
                smem.g_smem[t_ab] = gf;
                smem.b_smem[t_ab] = bf;
            }
        }

        // ── Stage 3: Prefetch 4 coalesced state rows (`16` float regs/thread), barrier, recurrence ──
        float4 st0 = load_state4<STATE_F32>(b.qs__op_state_in, b_idx, hv_idx, dv_base, lane, 0u);
        float4 st1 = load_state4<STATE_F32>(b.qs__op_state_in, b_idx, hv_idx, dv_base, lane, 1u);
        float4 st2 = load_state4<STATE_F32>(b.qs__op_state_in, b_idx, hv_idx, dv_base, lane, 2u);
        float4 st3 = load_state4<STATE_F32>(b.qs__op_state_in, b_idx, hv_idx, dv_base, lane, 3u);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if constexpr (TL == 1u) {
            // Straight-line M=1 decode path (zero loop / zero prefetch overhead, S11).
            const vec<bfloat, 4> kt = *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(smem.k_smem[0] + (lane << 2u));
            const vec<bfloat, 4> qt = *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(smem.q_smem[0] + (lane << 2u));
            const float4 kk = float4(float(kt[0]), float(kt[1]), float(kt[2]), float(kt[3]));
            const float4 qq = float4(float(qt[0]), float(qt[1]), float(qt[2]), float(qt[3]));
            const float g = smem.g_smem[0];
            const float beta = smem.b_smem[0];
            const vec<bfloat, 4> vn = *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(smem.v_smem[0] + (sgid << 2u));

            const bfloat y0 = step_row<STATE_F32>(st0, float(vn[0]), kk, qq, g, beta);
            const bfloat y1 = step_row<STATE_F32>(st1, float(vn[1]), kk, qq, g, beta);
            const bfloat y2 = step_row<STATE_F32>(st2, float(vn[2]), kk, qq, g, beta);
            const bfloat y3 = step_row<STATE_F32>(st3, float(vn[3]), kk, qq, g, beta);
            if (lane == 0u) {
                const size_t y_off = (size_t(hv_idx) << 7u) + size_t(dv_base);
                *reinterpret_cast<device vec<bfloat, 4>*>(y_out_b + y_off) = vec<bfloat, 4>(y0, y1, y2, y3);
            }
            store_state4<STATE_F32>(b.qs__op_state_out, b_idx, hv_idx, dv_base, lane, 0u, st0);
            store_state4<STATE_F32>(b.qs__op_state_out, b_idx, hv_idx, dv_base, lane, 1u, st1);
            store_state4<STATE_F32>(b.qs__op_state_out, b_idx, hv_idx, dv_base, lane, 2u, st2);
            store_state4<STATE_F32>(b.qs__op_state_out, b_idx, hv_idx, dv_base, lane, 3u, st3);
        } else if constexpr (!IS_TREE) {
            // Linear multi-token recurrence (`TL in 2..8`) with `t+1` SMEM prefetch.
            vec<bfloat, 4> kt_n = *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(smem.k_smem[0] + (lane << 2u));
            vec<bfloat, 4> qt_n = *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(smem.q_smem[0] + (lane << 2u));
            float g_n = smem.g_smem[0];
            float b_n = smem.b_smem[0];
            vec<bfloat, 4> vn_n = *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(smem.v_smem[0] + (sgid << 2u));

#pragma clang loop unroll(disable)
            for (uint t = 0u; t < TL; ++t) {
                const float4 kk = float4(float(kt_n[0]), float(kt_n[1]), float(kt_n[2]), float(kt_n[3]));
                const float4 qq = float4(float(qt_n[0]), float(qt_n[1]), float(qt_n[2]), float(qt_n[3]));
                const float g = g_n;
                const float beta = b_n;
                const vec<bfloat, 4> vn = vn_n;
                if (t + 1u < TL) {
                    kt_n = *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(smem.k_smem[t + 1u] + (lane << 2u));
                    qt_n = *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(smem.q_smem[t + 1u] + (lane << 2u));
                    g_n = smem.g_smem[t + 1u];
                    b_n = smem.b_smem[t + 1u];
                    vn_n = *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(smem.v_smem[t + 1u] + (sgid << 2u));
                }

                const bfloat y0 = step_row<STATE_F32>(st0, float(vn[0]), kk, qq, g, beta);
                const bfloat y1 = step_row<STATE_F32>(st1, float(vn[1]), kk, qq, g, beta);
                const bfloat y2 = step_row<STATE_F32>(st2, float(vn[2]), kk, qq, g, beta);
                const bfloat y3 = step_row<STATE_F32>(st3, float(vn[3]), kk, qq, g, beta);
                if (lane == 0u) {
                    const size_t y_off = ((size_t(t) * size_t(HV) + size_t(hv_idx)) << 7u) + size_t(dv_base);
                    *reinterpret_cast<device vec<bfloat, 4>*>(y_out_b + y_off) = vec<bfloat, 4>(y0, y1, y2, y3);
                }
            }

            store_state4<STATE_F32>(b.qs__op_state_out, b_idx, hv_idx, dv_base, lane, 0u, st0);
            store_state4<STATE_F32>(b.qs__op_state_out, b_idx, hv_idx, dv_base, lane, 1u, st1);
            store_state4<STATE_F32>(b.qs__op_state_out, b_idx, hv_idx, dv_base, lane, 2u, st2);
            store_state4<STATE_F32>(b.qs__op_state_out, b_idx, hv_idx, dv_base, lane, 3u, st3);
        } else {
            // DFlash2 branching-tree recurrence (`TL in 3..8`, `DV_SPLIT = 4`, 128 TGs, 0 stack allocas):
            // `t+1` SMEM prefetch + branch-only saves into SSA `TreeKeptBank<SlotVec, TL - 2>`.
            constexpr int MAX_KEPT = int(TL) - 2;
            typedef typename CondType<STATE_F32, float4, uint2>::type SlotVec;
            TreeKeptBank<SlotVec, MAX_KEPT> kept;
            kept.init_zero();
            const device int* parents = b.qs__op_parents;

            vec<bfloat, 4> kt_n = *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(smem.k_smem[0] + (lane << 2u));
            vec<bfloat, 4> qt_n = *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(smem.q_smem[0] + (lane << 2u));
            float g_n = smem.g_smem[0];
            float b_n = smem.b_smem[0];
            vec<bfloat, 4> vn_n = *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(smem.v_smem[0] + (sgid << 2u));

#pragma clang loop unroll(disable)
            for (int t = 0; t < int(TL); ++t) {
                const float4 kk = float4(float(kt_n[0]), float(kt_n[1]), float(kt_n[2]), float(kt_n[3]));
                const float4 qq = float4(float(qt_n[0]), float(qt_n[1]), float(qt_n[2]), float(qt_n[3]));
                const float g = g_n;
                const float beta = b_n;
                const vec<bfloat, 4> vn = vn_n;
                if (t + 1 < int(TL)) {
                    kt_n = *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(smem.k_smem[t + 1] + (lane << 2u));
                    qt_n = *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(smem.q_smem[t + 1] + (lane << 2u));
                    g_n = smem.g_smem[t + 1];
                    b_n = smem.b_smem[t + 1];
                    vn_n = *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(smem.v_smem[t + 1] + (sgid << 2u));
                }

                const int par = parents[t];
                if (t > 0 && par != t - 1) {
                    SlotVec s0 = SlotVec(0), s1 = SlotVec(0), s2 = SlotVec(0), s3 = SlotVec(0);
                    kept.load(par, s0, s1, s2, s3);
                    st0 = unpack_kept4<STATE_F32>(s0);
                    st1 = unpack_kept4<STATE_F32>(s1);
                    st2 = unpack_kept4<STATE_F32>(s2);
                    st3 = unpack_kept4<STATE_F32>(s3);
                }

                const bfloat y0 = step_row<STATE_F32>(st0, float(vn[0]), kk, qq, g, beta);
                const bfloat y1 = step_row<STATE_F32>(st1, float(vn[1]), kk, qq, g, beta);
                const bfloat y2 = step_row<STATE_F32>(st2, float(vn[2]), kk, qq, g, beta);
                const bfloat y3 = step_row<STATE_F32>(st3, float(vn[3]), kk, qq, g, beta);
                if (lane == 0u) {
                    const size_t y_off = ((size_t(t) * size_t(HV) + size_t(hv_idx)) << 7u) + size_t(dv_base);
                    *reinterpret_cast<device vec<bfloat, 4>*>(y_out_b + y_off) = vec<bfloat, 4>(y0, y1, y2, y3);
                }

                // Branch-only write: only save post-step state if a later non-consecutive child reads it.
                if (t < MAX_KEPT && parents[5 * int(TL) + t] != 0) {
                    kept.store(
                        t,
                        pack_kept4<STATE_F32>(st0),
                        pack_kept4<STATE_F32>(st1),
                        pack_kept4<STATE_F32>(st2),
                        pack_kept4<STATE_F32>(st3)
                    );
                }
            }
        }
#else
        (void)b;
        (void)p;
        (void)qs__tg_smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_GDN_STEP_UNIFIED_CORE_QKH_HPP


// SPDX-License-Identifier: Apache-2.0
// AUTO-GENERATED by quickgroup-fusion from Zig comptime KernelNode graph `gdn_step_split4_dec_bf16_tl8` (backend=metal).
// MathOrder selector: .fast_lossless (no precision or bit-exact claim).

#if defined(__METAL_VERSION__) && !defined(QS__FC_PARAM_REF_PUSHED)
#define QS__FC_PARAM_REF_PUSHED 1
#pragma push_macro("QS_PARAM_REF")
#undef QS_PARAM_REF
#define QS_PARAM_REF(T) const thread T&
#endif

namespace qs_hooks {
struct GdnStepSplit4DecBf16Tl8Loader;
#ifndef QS_NODE_CTX__GdnStepSplit4DecBf16Tl8Loader__DEFINED
#define QS_NODE_CTX__GdnStepSplit4DecBf16Tl8Loader__DEFINED
struct GdnStepSplit4DecBf16Tl8Loader__Ctx {
    qs_u32 row_idx;
    qs_u32 col_idx;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_qkv;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_a_in;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_b_in;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_conv_state;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_state_in;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_conv_w;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_a_log;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_dt_bias;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_q_scale;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_k_scale;
};
#endif
} // namespace qs_hooks
namespace qs_hooks {
struct GdnStepSplit4YStore;
#ifndef QS_NODE_CTX__GdnStepSplit4YStore__DEFINED
#define QS_NODE_CTX__GdnStepSplit4YStore__DEFINED
struct GdnStepSplit4YStore__Ctx {
    qs_u32 row_idx;
    qs_u32 col_idx;
    QS_GLOBAL_PTR(qs_bf16) qs__op_y_out;
    QS_GLOBAL_PTR(qs_bf16) qs__op_conv_out;
    QS_GLOBAL_PTR(qs_bf16) qs__op_state_out;
};
#endif
} // namespace qs_hooks

namespace qs_gen__gdn_step_split4_dec_bf16_tl8__metal {

struct Params {
    qs_u32 qs__op_qs_stride;
    qs_u32 qs__op_ab_stride;
    qs_u32 qs__op_a_off;
    qs_u32 qs__op_b_off;
};
QS_STATIC_ASSERT(sizeof(Params) == 16u, "Params size mismatch vs Zig HostParams");
QS_STATIC_ASSERT(alignof(Params) == 4u, "Params align mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_qs_stride) == 0u, "Params.qs_stride offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_ab_stride) == 4u, "Params.ab_stride offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_a_off) == 8u, "Params.a_off offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_b_off) == 12u, "Params.b_off offset mismatch vs Zig HostParams");

struct BindingSlots {
    QS_STATIC_CONSTEXPR qs_u32 slot__qkv = 0u;
    QS_STATIC_CONSTEXPR qs_u32 slot__a_in = 1u;
    QS_STATIC_CONSTEXPR qs_u32 slot__b_in = 2u;
    QS_STATIC_CONSTEXPR qs_u32 slot__conv_state = 3u;
    QS_STATIC_CONSTEXPR qs_u32 slot__state_in = 4u;
    QS_STATIC_CONSTEXPR qs_u32 slot__conv_w = 5u;
    QS_STATIC_CONSTEXPR qs_u32 slot__a_log = 6u;
    QS_STATIC_CONSTEXPR qs_u32 slot__dt_bias = 7u;
    QS_STATIC_CONSTEXPR qs_u32 slot__q_scale = 8u;
    QS_STATIC_CONSTEXPR qs_u32 slot__k_scale = 9u;
    QS_STATIC_CONSTEXPR qs_u32 slot__y_out = 10u;
    QS_STATIC_CONSTEXPR qs_u32 slot__conv_out = 11u;
    QS_STATIC_CONSTEXPR qs_u32 slot__state_out = 12u;
    QS_STATIC_CONSTEXPR qs_u32 slot_params = 13u;
    QS_STATIC_CONSTEXPR qs_u32 buffer_count = 13u;
};

struct FnConstSlots {
    QS_STATIC_CONSTEXPR qs_u32 fc__qs_stride = 0u;
    QS_STATIC_CONSTEXPR qs_u32 fc__ab_stride = 1u;
    QS_STATIC_CONSTEXPR qs_u32 fc__a_off = 2u;
    QS_STATIC_CONSTEXPR qs_u32 fc__b_off = 3u;
    QS_STATIC_CONSTEXPR qs_u32 count = 4u;
};

struct Bindings {
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_qkv;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_a_in;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_b_in;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_conv_state;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_state_in;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_conv_w;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_a_log;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_dt_bias;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_q_scale;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_k_scale;
    QS_GLOBAL_PTR(qs_bf16) qs__op_y_out;
    QS_GLOBAL_PTR(qs_bf16) qs__op_conv_out;
    QS_GLOBAL_PTR(qs_bf16) qs__op_state_out;
};

struct Coord {
    qs_u32 row_idx;
    qs_u32 col_idx;
    qs_u32 k_idx;
    qs_u32 batch_idx;
    qs_u32 group_idx;
    qs_u32 lane_idx;
    qs_u32 warp_idx;
    qs_u32 row_len;
    qs_u32 head_idx;
};

#ifdef QS_HOST_ABI_CHECK
// Node: gdn_step_split4_dec_bf16_tl8_loader (granularity=.row_segment)
template <typename Qs__HookT>
struct GdnStepSplit4DecBf16Tl8Loader__CheckSig {
    typedef float (*qs__expected_fn_t)(const ::qs_hooks::GdnStepSplit4DecBf16Tl8Loader__Ctx&);
    template <typename Qs__H>
    static char qs__match_apply(decltype(static_cast<qs__expected_fn_t>(&Qs__H::apply))*);
    template <typename Qs__H>
    static int qs__match_apply(...);
    QS_STATIC_CONSTEXPR bool qs__sig_ok = (sizeof(qs__match_apply<Qs__HookT>(0)) == sizeof(char));
    struct Qs__ApplyFallback { int apply; };
    template <typename Qs__H> struct Qs__ApplyProbe : Qs__H, Qs__ApplyFallback {};
    template <typename Qs__H>
    static char qs__no_apply_member(decltype(&Qs__ApplyProbe<Qs__H>::apply)*);
    template <typename Qs__H>
    static int qs__no_apply_member(...);
    QS_STATIC_CONSTEXPR bool qs__has_apply = (sizeof(qs__no_apply_member<Qs__HookT>(0)) != sizeof(char));
    QS_STATIC_CONSTEXPR bool qs__complete = (sizeof(Qs__HookT) > 0u);
    QS_STATIC_ASSERT(qs__complete, "gdn_step_split4_dec_bf16_tl8_loader: non-element HookT must be a complete type");
    QS_STATIC_ASSERT(!qs__has_apply || qs__sig_ok, "gdn_step_split4_dec_bf16_tl8_loader: non-element HookT::apply signature mismatch vs matched TypePair");
    QS_STATIC_CONSTEXPR bool ok = qs__complete && (!qs__has_apply || qs__sig_ok);
};

// Node: gdn_step_split4_dec_bf16_store (granularity=.row_segment)
template <typename Qs__HookT>
struct GdnStepSplit4YStore__CheckSig {
    typedef qs_bf16 (*qs__expected_fn_t)(float, const ::qs_hooks::GdnStepSplit4YStore__Ctx&);
    template <typename Qs__H>
    static char qs__match_apply(decltype(static_cast<qs__expected_fn_t>(&Qs__H::apply))*);
    template <typename Qs__H>
    static int qs__match_apply(...);
    QS_STATIC_CONSTEXPR bool qs__sig_ok = (sizeof(qs__match_apply<Qs__HookT>(0)) == sizeof(char));
    struct Qs__ApplyFallback { int apply; };
    template <typename Qs__H> struct Qs__ApplyProbe : Qs__H, Qs__ApplyFallback {};
    template <typename Qs__H>
    static char qs__no_apply_member(decltype(&Qs__ApplyProbe<Qs__H>::apply)*);
    template <typename Qs__H>
    static int qs__no_apply_member(...);
    QS_STATIC_CONSTEXPR bool qs__has_apply = (sizeof(qs__no_apply_member<Qs__HookT>(0)) != sizeof(char));
    QS_STATIC_CONSTEXPR bool qs__complete = (sizeof(Qs__HookT) > 0u);
    QS_STATIC_ASSERT(qs__complete, "gdn_step_split4_dec_bf16_store: non-element HookT must be a complete type");
    QS_STATIC_ASSERT(!qs__has_apply || qs__sig_ok, "gdn_step_split4_dec_bf16_store: non-element HookT::apply signature mismatch vs matched TypePair");
    QS_STATIC_CONSTEXPR bool ok = qs__complete && (!qs__has_apply || qs__sig_ok);
};

#endif // QS_HOST_ABI_CHECK

template <typename Slot__src_index, typename Slot__dst_index, typename Slot__in, typename Slot__store>
struct Inst {
    typedef Slot__src_index src_index_t;
    typedef Slot__dst_index dst_index_t;
    typedef Slot__in in_t;
    typedef Slot__store store_t;
};

typedef Inst<
    ::QsIdentityHook,
    ::QsIdentityHook,
    ::qs_hooks::GdnStepSplit4DecBf16Tl8Loader,
    ::qs_hooks::GdnStepSplit4YStore
> InstBinding;

struct Binding {
    typedef ::qs_gen__gdn_step_split4_dec_bf16_tl8__metal::Coord Coord;
    typedef ::qs_gen__gdn_step_split4_dec_bf16_tl8__metal::Bindings Bindings;
    typedef ::qs_gen__gdn_step_split4_dec_bf16_tl8__metal::Params Params;
    typedef InstBinding::src_index_t src_index_t;
    typedef InstBinding::dst_index_t dst_index_t;
    typedef InstBinding::in_t in_t;
    typedef InstBinding::store_t store_t;
    template <typename Qs__T, typename> struct qs__defer { typedef Qs__T type; };
#ifdef QS_HOST_ABI_CHECK
    template <typename Qs__Dummy = void>
    struct VerifyHooks {
        QS_STATIC_CONSTEXPR bool ok =
            GdnStepSplit4DecBf16Tl8Loader__CheckSig<typename qs__defer<::qs_hooks::GdnStepSplit4DecBf16Tl8Loader, Qs__Dummy>::type>::ok &&
            GdnStepSplit4YStore__CheckSig<typename qs__defer<::qs_hooks::GdnStepSplit4YStore, Qs__Dummy>::type>::ok;
    };
#endif // QS_HOST_ABI_CHECK
    template <typename Qs__V, typename Qs__Params = Params>
    static QS_DEVICE QS_FORCEINLINE Qs__V eval_src_index(Qs__V qs__v, QS_CONST_REF(Bindings), QS_PARAM_REF(Qs__Params), QS_CONST_REF(Coord)) {
        return qs__v;
    }
    template <typename Qs__V, typename Qs__Params = Params>
    static QS_DEVICE QS_FORCEINLINE Qs__V eval_dst_index(Qs__V qs__v, QS_CONST_REF(Bindings), QS_PARAM_REF(Qs__Params), QS_CONST_REF(Coord)) {
        return qs__v;
    }
    template <typename Qs__Params = Params>
    static QS_DEVICE QS_FORCEINLINE float eval_in(QS_CONST_REF(Bindings) qs__b, QS_PARAM_REF(Qs__Params) qs__p, QS_CONST_REF(Coord) qs__c) {
        (void)qs__b;
        (void)qs__p;
        (void)qs__c;
        ::qs_hooks::GdnStepSplit4DecBf16Tl8Loader__Ctx qs__ctx_0;
        qs__ctx_0.row_idx = qs__c.row_idx;
        qs__ctx_0.col_idx = qs__c.col_idx;
        qs__ctx_0.qs__op_qkv = qs__b.qs__op_qkv;
        qs__ctx_0.qs__op_a_in = qs__b.qs__op_a_in;
        qs__ctx_0.qs__op_b_in = qs__b.qs__op_b_in;
        qs__ctx_0.qs__op_conv_state = qs__b.qs__op_conv_state;
        qs__ctx_0.qs__op_state_in = qs__b.qs__op_state_in;
        qs__ctx_0.qs__op_conv_w = qs__b.qs__op_conv_w;
        qs__ctx_0.qs__op_a_log = qs__b.qs__op_a_log;
        qs__ctx_0.qs__op_dt_bias = qs__b.qs__op_dt_bias;
        qs__ctx_0.qs__op_q_scale = qs__b.qs__op_q_scale;
        qs__ctx_0.qs__op_k_scale = qs__b.qs__op_k_scale;
        const float qs__v_0 = qs__defer<::qs_hooks::GdnStepSplit4DecBf16Tl8Loader, Qs__Params>::type::apply(qs__ctx_0);
        return qs__v_0;
    }
    template <typename Qs__Params = Params>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 eval_store(float qs__in, QS_CONST_REF(Bindings) qs__b, QS_PARAM_REF(Qs__Params) qs__p, QS_CONST_REF(Coord) qs__c) {
        (void)qs__b;
        (void)qs__p;
        (void)qs__c;
        ::qs_hooks::GdnStepSplit4YStore__Ctx qs__ctx_0;
        qs__ctx_0.row_idx = qs__c.row_idx;
        qs__ctx_0.col_idx = qs__c.col_idx;
        qs__ctx_0.qs__op_y_out = qs__b.qs__op_y_out;
        qs__ctx_0.qs__op_conv_out = qs__b.qs__op_conv_out;
        qs__ctx_0.qs__op_state_out = qs__b.qs__op_state_out;
        const qs_bf16 qs__v_0 = qs__defer<::qs_hooks::GdnStepSplit4YStore, Qs__Params>::type::apply(qs__in, qs__ctx_0);
        return qs__v_0;
    }
    template <typename Qs__Params = Params, typename... Qs__Args>
    static QS_DEVICE QS_FORCEINLINE void call_store(QS_CONST_REF(Bindings) qs__b, QS_PARAM_REF(Qs__Params) qs__p, QS_CONST_REF(Coord) qs__c, Qs__Args... qs__args) {
        (void)qs__b;
        (void)qs__p;
        (void)qs__c;
        ::qs_hooks::GdnStepSplit4YStore__Ctx qs__ctx;
        qs__ctx.row_idx = qs__c.row_idx;
        qs__ctx.col_idx = qs__c.col_idx;
        qs__ctx.qs__op_y_out = qs__b.qs__op_y_out;
        qs__ctx.qs__op_conv_out = qs__b.qs__op_conv_out;
        qs__ctx.qs__op_state_out = qs__b.qs__op_state_out;
        qs__defer<::qs_hooks::GdnStepSplit4YStore, Qs__Params>::type::apply(qs__args..., qs__ctx);
    }
};

} // namespace qs_gen__gdn_step_split4_dec_bf16_tl8__metal

#define QS_ARGS__gdn_step_split4_dec_bf16_tl8__metal \
    QS_BUF_IN(qs_bf16, qs__op_qkv, 0), \
    QS_BUF_IN(qs_bf16, qs__op_a_in, 1), \
    QS_BUF_IN(qs_bf16, qs__op_b_in, 2), \
    QS_BUF_IN(qs_bf16, qs__op_conv_state, 3), \
    QS_BUF_IN(qs_bf16, qs__op_state_in, 4), \
    QS_BUF_IN(qs_bf16, qs__op_conv_w, 5), \
    QS_BUF_IN(qs_bf16, qs__op_a_log, 6), \
    QS_BUF_IN(qs_bf16, qs__op_dt_bias, 7), \
    QS_BUF_IN(qs_bf16, qs__op_q_scale, 8), \
    QS_BUF_IN(qs_bf16, qs__op_k_scale, 9), \
    QS_BUF_OUT(qs_bf16, qs__op_y_out, 10), \
    QS_BUF_OUT(qs_bf16, qs__op_conv_out, 11), \
    QS_BUF_OUT(qs_bf16, qs__op_state_out, 12), \
    QS_PARAM(::qs_gen__gdn_step_split4_dec_bf16_tl8__metal::Params, qs__params, 13)

#ifdef QS_HOST_ABI_CHECK
namespace qs_gen__gdn_step_split4_dec_bf16_tl8__metal {
static inline void verify_row_abi(QS_ARGS__gdn_step_split4_dec_bf16_tl8__metal) {
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__gdn_step_split4_dec_bf16_tl8__metal::Params::qs__op_qs_stride), qs_u32>::value), "qs_stride: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__gdn_step_split4_dec_bf16_tl8__metal::Params::qs__op_ab_stride), qs_u32>::value), "ab_stride: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__gdn_step_split4_dec_bf16_tl8__metal::Params::qs__op_a_off), qs_u32>::value), "a_off: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__gdn_step_split4_dec_bf16_tl8__metal::Params::qs__op_b_off), qs_u32>::value), "b_off: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_qkv), const qs_bf16*>::value), "qkv: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__gdn_step_split4_dec_bf16_tl8__metal::BindingSlots::slot__qkv == 0u, "qkv: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_qkv;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_a_in), const qs_bf16*>::value), "a_in: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__gdn_step_split4_dec_bf16_tl8__metal::BindingSlots::slot__a_in == 1u, "a_in: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_a_in;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_b_in), const qs_bf16*>::value), "b_in: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__gdn_step_split4_dec_bf16_tl8__metal::BindingSlots::slot__b_in == 2u, "b_in: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_b_in;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_conv_state), const qs_bf16*>::value), "conv_state: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__gdn_step_split4_dec_bf16_tl8__metal::BindingSlots::slot__conv_state == 3u, "conv_state: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_conv_state;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_state_in), const qs_bf16*>::value), "state_in: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__gdn_step_split4_dec_bf16_tl8__metal::BindingSlots::slot__state_in == 4u, "state_in: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_state_in;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_conv_w), const qs_bf16*>::value), "conv_w: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__gdn_step_split4_dec_bf16_tl8__metal::BindingSlots::slot__conv_w == 5u, "conv_w: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_conv_w;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_a_log), const qs_bf16*>::value), "a_log: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__gdn_step_split4_dec_bf16_tl8__metal::BindingSlots::slot__a_log == 6u, "a_log: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_a_log;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_dt_bias), const qs_bf16*>::value), "dt_bias: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__gdn_step_split4_dec_bf16_tl8__metal::BindingSlots::slot__dt_bias == 7u, "dt_bias: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_dt_bias;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_q_scale), const qs_bf16*>::value), "q_scale: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__gdn_step_split4_dec_bf16_tl8__metal::BindingSlots::slot__q_scale == 8u, "q_scale: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_q_scale;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_k_scale), const qs_bf16*>::value), "k_scale: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__gdn_step_split4_dec_bf16_tl8__metal::BindingSlots::slot__k_scale == 9u, "k_scale: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_k_scale;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_y_out), qs_bf16*>::value), "y_out: buffer_wo must be writable");
    QS_STATIC_ASSERT(::qs_gen__gdn_step_split4_dec_bf16_tl8__metal::BindingSlots::slot__y_out == 10u, "y_out: buffer_wo slot must be dense 0..N-1");
    (void)qs__op_y_out;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_conv_out), qs_bf16*>::value), "conv_out: buffer_wo must be writable");
    QS_STATIC_ASSERT(::qs_gen__gdn_step_split4_dec_bf16_tl8__metal::BindingSlots::slot__conv_out == 11u, "conv_out: buffer_wo slot must be dense 0..N-1");
    (void)qs__op_conv_out;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_state_out), qs_bf16*>::value), "state_out: buffer_wo must be writable");
    QS_STATIC_ASSERT(::qs_gen__gdn_step_split4_dec_bf16_tl8__metal::BindingSlots::slot__state_out == 12u, "state_out: buffer_wo slot must be dense 0..N-1");
    (void)qs__op_state_out;
    QS_STATIC_ASSERT(::qs_gen__gdn_step_split4_dec_bf16_tl8__metal::BindingSlots::slot_params == 13u, "Params slot must equal buffer_count");
    (void)qs__params;
}
} // namespace qs_gen__gdn_step_split4_dec_bf16_tl8__metal
#endif // QS_HOST_ABI_CHECK

// SPDX-License-Identifier: Apache-2.0
// AUTO-GENERATED portable device kernel for `gdn_step_split4_dec_bf16_tl8` (backend=metal, order=.fast_lossless).

#if defined(__METAL_VERSION__)
constant qs_u32 qs__fc__gdn_step_split4_dec_bf16_tl8__qs_stride [[function_constant(0)]];
constant qs_u32 qs__fc__gdn_step_split4_dec_bf16_tl8__ab_stride [[function_constant(1)]];
constant qs_u32 qs__fc__gdn_step_split4_dec_bf16_tl8__a_off [[function_constant(2)]];
constant qs_u32 qs__fc__gdn_step_split4_dec_bf16_tl8__b_off [[function_constant(3)]];
#endif

QS_KERNEL qs_fus__gdn_step_split4_dec_bf16_tl8(
    QS_ARGS__gdn_step_split4_dec_bf16_tl8__metal
    QS_METAL_MIN_ATTRS
) {
    ::qs_gen__gdn_step_split4_dec_bf16_tl8__metal::Bindings qs__b = { qs__op_qkv, qs__op_a_in, qs__op_b_in, qs__op_conv_state, qs__op_state_in, qs__op_conv_w, qs__op_a_log, qs__op_dt_bias, qs__op_q_scale, qs__op_k_scale, qs__op_y_out, qs__op_conv_out, qs__op_state_out };
#if defined(__METAL_VERSION__)
    const ::qs_gen__gdn_step_split4_dec_bf16_tl8__metal::Params qs__p_eff = {
        is_function_constant_defined(qs__fc__gdn_step_split4_dec_bf16_tl8__qs_stride) ? qs__fc__gdn_step_split4_dec_bf16_tl8__qs_stride : qs__params.qs__op_qs_stride,
        is_function_constant_defined(qs__fc__gdn_step_split4_dec_bf16_tl8__ab_stride) ? qs__fc__gdn_step_split4_dec_bf16_tl8__ab_stride : qs__params.qs__op_ab_stride,
        is_function_constant_defined(qs__fc__gdn_step_split4_dec_bf16_tl8__a_off) ? qs__fc__gdn_step_split4_dec_bf16_tl8__a_off : qs__params.qs__op_a_off,
        is_function_constant_defined(qs__fc__gdn_step_split4_dec_bf16_tl8__b_off) ? qs__fc__gdn_step_split4_dec_bf16_tl8__b_off : qs__params.qs__op_b_off
    };
#else
    const ::qs_gen__gdn_step_split4_dec_bf16_tl8__metal::Params& qs__p_eff = qs__params;
#endif
    QS_SHARED(qs_u8, qs__tg_smem, 4672u) __attribute__((aligned(16)));
    ::qs_cores::GdnStepSplit4Core::template run<::qs_gen__gdn_step_split4_dec_bf16_tl8__metal::Binding>(qs__b, qs__p_eff, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
}
#if defined(__METAL_VERSION__) && defined(QS__FC_PARAM_REF_PUSHED)
#pragma pop_macro("QS_PARAM_REF")
#undef QS__FC_PARAM_REF_PUSHED
#endif

