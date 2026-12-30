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

#include "quant/fwht_butterfly.qkh.hpp"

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

    static QS_DEVICE QS_FORCEINLINE void store8(
        threadgroup bfloat* dst,
        float v0, float v1, float v2, float v3,
        float v4, float v5, float v6, float v7
    ) {
        const metal::vec<bfloat, 4> r0 = metal::vec<bfloat, 4>(bfloat(v0), bfloat(v1), bfloat(v2), bfloat(v3));
        const metal::vec<bfloat, 4> r1 = metal::vec<bfloat, 4>(bfloat(v4), bfloat(v5), bfloat(v6), bfloat(v7));
        *reinterpret_cast<threadgroup uint4*>(dst) = uint4(as_type<uint2>(r0), as_type<uint2>(r1));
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
    template <bool kRollShuf = false, typename DstPtr>
    static QS_DEVICE QS_FORCEINLINE void apply_and_store8_lut(
        DstPtr dst,
        size_t row_off,
        qs_u32 col_off,
        qs_u32 lane,
        float v0, float v1, float v2, float v3,
        float v4, float v5, float v6, float v7
    ) {
        const uint mask8 = tnx_sign_mask8_lut((size_t)col_off);
        ::qs_fwht::apply_sign_mask8(mask8, v0, v1, v2, v3, v4, v5, v6, v7);
        ::qs_fwht::butterfly_unscaled<8, 256, kRollShuf>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
        ::qs_fwht::scale_vec8(v0, v1, v2, v3, v4, v5, v6, v7, as_type<float>(0x3D800000u));
        Bf16IdentityEpilogue::store8(dst + row_off + (size_t)col_off, v0, v1, v2, v3, v4, v5, v6, v7);
    }
#endif
};

} // namespace qs_hooks

#endif // QS_QUANT_DECODER_HOOKS_QKH_HPP
