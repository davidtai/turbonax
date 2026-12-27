// SPDX-License-Identifier: Apache-2.0
// Unified Zero-Overhead Quant Decoder, Activation Prep, and Output Epilogue Hooks (`groups/quant/`).
//
// Epic `quicksilver-ai/qwen4#208` Slice 1: Single-owner stateless tag structs in `namespace qs_hooks`
// so every Qwen4 block core (`hc`, `gdn`, `qsa`, `moe`, `lm_head`) swaps cleanly across ONLY the
// served pack formats (zero dead hooks, zero duplicate tables):
//   - Weight Decoders (`WeightDotHook` / `WeightVec4Decoder`, each exposing `kReductionOrder`):
//       * `Hint8RowDecoder<kGroupSize, kBlockMajorScale>` (`Hint8B256RowDecoder`, `Hint8B256RmRowDecoder`)
//       * `Hint4lRowDecoder<kBlockMajorScale>`            (`Hint4lG16RowDecoder`, `Hint4lG16BmRowDecoder`)
//       * `AffineRowDecoder<kBits, kGroupSize>`           STRICTLY served pairs:
//           - `AffineQ4G64RowDecoder`  (4b, G64: switch_mlp gate/up/down + mtp switch_mlp)
//           - `AffineQ6G64RowDecoder`  (6b, G64: lm_head 248320x2048)
//           - `AffineQ8G64RowDecoder`  (8b, G64: embed, HC, GDN, Full-Attn, PLE, MTP dense)
//           - `AffineQ8G128RowDecoder` (8b, G128: shared_expert + mtp shared_expert)
//           - `AffineQ2G64RowDecoder`  (2b, G64: load-time quantized LM-head shortlist `Q2LmHeadCore`)
//   - Compile-time Row-Invariance Guard (Rule 1 as code):
//       * `QsReductionOrder` + `QsAssertRowInvariantOrder<kM1Order, kMultiRowOrder>`
//         + `QS_ASSERT_ROW_INVARIANT_ORDER(M1Decoder, MultiRowDecoder)`
//   - Activation Prep Hooks (`ActPrepHook`):
//       * `Bf16IdentityActPrep`, `Fwht256RotActPrep`
//   - Output Epilogue Hooks (`OutEpilogueHook`):
//       * `Bf16IdentityEpilogue`
//       * `Bf16RoundedF32Epilogue` (`float(bfloat(acc))` direct F32 LM-head rounding)
//       * `Fwht256RotEpilogue`     (SplitMix64 + FWHT-256 -> BF16, decode/verify `M = 1..8`)
//       * `Fwht256QuantI8Epilogue<kBlockMajorScale, kFoldScale>` (`Fwht256QuantI8BmEpilogue`,
//         `Fwht256QuantI8RmEpilogue`: SplitMix64 + FWHT-256 + symmetric B256F INT8 quant)
//
// Single-owner reuse & retirement plan (Slices 2-5 delete legacy duplicates in the same PR):
//   - Directly reuses `groups/quant/kernels/fwht_butterfly.qkh.hpp` (`apply_sign_mask8`,
//     `butterfly_unscaled`, `scale_vec8`, `pack_q8_u2`), `qs_kernel.h` (`qs_hint4_lut_g16[256]`),
//     and `qs_nonfinite.h` (`qs_max_nan_f32`, `qs_simd_max_nan_f32`, `qs_floor_nonfinite_f32`).
//   - Slice 2 (HC):  retires split `hc_affine_q8g64_*` vs `hc_l1_fast_*` / `hc_prefill_down_*` weight/epilogue code.
//   - Slice 3 (GDN): retires 3-way `gdn_bf16_norm_gate` / `gdn_norm_gate_rot` / `gdn_norm_gate_quant` split.
//   - Slice 4 (MoE, merges Slice 1): retires duplicated `Hint4lG16TgpWeightLoader` / `Hint4lDecodeS1SharedHook`
//                    and legacy `nax_bf16` affine row-GEMV loaders as cores migrate onto this single owner.
//   - Slice 5 (QSA & LM-Head): retires `qsa_oq4e_*` / `qsa_attn_gate_mul_quant_*` forks and standalone bf16->f32 cast.
//
// Static invariants:
//   - Strictly zero stack allocas by default, zero runtime `sdiv`/`srem`, zero LLVM fast-FP flags,
//     zero `qs_nonfinite_lint` hits, zero outlined calls, zero compiler warnings.
//   - Rule 2 (no unreachable widths): decode/verify row-count templates cover `M = 1..8` ONLY.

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

// Rule 2: decode / speculative-verify kernels cover M = 1..8 only (no unreachable M = 9..16 paths).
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

/// Compile-time guard enforcing identical reduction order between `M=1` decode and `M=2..8`
/// multi-row / speculative-verify instantiations of any core.
template <QsReductionOrder kM1Order, QsReductionOrder kMultiRowOrder>
struct QsAssertRowInvariantOrder {
    static_assert(
        kM1Order == kMultiRowOrder,
        "Row invariance violation (#84/#204): M=1 and M=2..8 paths must share identical kReductionOrder"
    );
    QS_STATIC_CONSTEXPR bool value = true;
};

#define QS_ASSERT_ROW_INVARIANT_ORDER(M1Decoder, MultiRowDecoder) \
    static_assert( \
        ::qs_hooks::QsAssertRowInvariantOrder< \
            M1Decoder::kReductionOrder, \
            MultiRowDecoder::kReductionOrder \
        >::value, \
        "Row invariance violation (#84/#204): M=1 and M=2..8 paths must share identical kReductionOrder" \
    )

// ── Scalar SSA register bundles (zero C arrays, zero stack allocas) ──────────

struct QuantF8 {
    float v0, v1, v2, v3, v4, v5, v6, v7;
};

struct QuantW12 {
    float v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11;
};

// =============================================================================
// 1. Weight Decoder Hooks (`WeightDotHook` / `WeightVec4Decoder`)
// =============================================================================

/// HINT8 row decoder (`w_q [N, K] i8`, `w_s [K/GS, N]` block-major or `[N, K/GS]` row-major f32).
/// Matches `NaxInt8GemvCore`, `HcL1FastCore`, and `Hint4lDecodeS1SharedHook` dot order bit-for-bit.
template <int kGroupSizeVal = 256, bool kBlockMajorScaleVal = true>
struct Hint8RowDecoder {
    static_assert(
        kGroupSizeVal == 32 || kGroupSizeVal == 64 || kGroupSizeVal == 128 || kGroupSizeVal == 256,
        "Hint8RowDecoder requires kGroupSize in {32, 64, 128, 256}"
    );

    QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrder = QsReductionOrder::kHint8B256Lane16F32;
    QS_STATIC_CONSTEXPR int kBits = 8;
    QS_STATIC_CONSTEXPR int kGroupSize = kGroupSizeVal;
    QS_STATIC_CONSTEXPR qs_u32 kGroupShift =
        (kGroupSizeVal == 32) ? 5u :
        ((kGroupSizeVal == 64) ? 6u :
        ((kGroupSizeVal == 128) ? 7u : 8u));
    QS_STATIC_CONSTEXPR int kPackFactor = 4;
    QS_STATIC_CONSTEXPR int kBytesPerPack = 4;
    QS_STATIC_CONSTEXPR qs_u32 kQuantum = (qs_u32)kGroupSizeVal;
    QS_STATIC_CONSTEXPR bool kBlockMajorScale = kBlockMajorScaleVal;
    QS_STATIC_CONSTEXPR bool kNeedsRot = true;
    QS_STATIC_CONSTEXPR bool kHasBias = false;
    QS_STATIC_CONSTEXPR bool kHasMscales = false;
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    static QS_DEVICE QS_FORCEINLINE size_t row_bytes(size_t k_dim) {
        return k_dim;
    }

    static QS_DEVICE QS_FORCEINLINE size_t row_groups(size_t k_dim) {
        return k_dim >> kGroupShift;
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_w_q[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE uint4 load_raw16(const device int8_t* w_row, size_t k_off) {
        return *reinterpret_cast<const device uint4*>(w_row + k_off);
    }

    static QS_DEVICE QS_FORCEINLINE float4 decode_vec4(const device int8_t* ptr) {
        const uint raw = *reinterpret_cast<const device uint*>(ptr);
        return float4(as_type<char4>(raw));
    }

    static QS_DEVICE QS_FORCEINLINE float4 decode_vec4_scaled(const device int8_t* ptr, float ws) {
        return decode_vec4(ptr) * ws;
    }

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

    static QS_DEVICE QS_FORCEINLINE float dot16(
        uint4 wq,
        float4 x0,
        float4 x1,
        float4 x2,
        float4 x3
    ) {
        float4 w0, w1, w2, w3;
        decode_u4_to_f4(wq, w0, w1, w2, w3);
        return metal::dot(x0, w0) + metal::dot(x1, w1) + metal::dot(x2, w2) + metal::dot(x3, w3);
    }

    static QS_DEVICE QS_FORCEINLINE float load_scale(
        const device float* w_s,
        size_t n_row,
        size_t n_dim,
        size_t n_blocks,
        size_t blk_idx
    ) {
        if constexpr (kBlockMajorScaleVal) {
            (void)n_blocks;
            return w_s[blk_idx * n_dim + n_row];
        } else {
            (void)n_dim;
            return w_s[n_row * n_blocks + blk_idx];
        }
    }

    static QS_DEVICE QS_FORCEINLINE float fold_block(float acc, float d, float ws) {
        return metal::fma(d, ws, acc);
    }

    static QS_DEVICE QS_FORCEINLINE float dot_block16(
        const device int8_t* w_row,
        const device float* w_s,
        size_t n_row,
        size_t n_dim,
        size_t n_blocks,
        size_t blk_idx,
        qs_u32 lk,
        float4 x0,
        float4 x1,
        float4 x2,
        float4 x3,
        float acc
    ) {
        const size_t k_off = (blk_idx << kGroupShift) + ((size_t)lk << 4u);
        const uint4 wq = load_raw16(w_row, k_off);
        const float ws = load_scale(w_s, n_row, n_dim, n_blocks, blk_idx);
        return fold_block(acc, dot16(wq, x0, x1, x2, x3), ws);
    }
#endif
};

/// HINT4L-G16 row decoder (`w_q [N, K/2] u8` packed nibbles, `w_ms [N, K/256] u64` 16 x 4-bit
/// moduli, `w_s` f32 block scales). Directly reuses single-owner `qs_hint4_lut_g16[256]` from
/// `qs_kernel.h` and matches `Hint4lMoeDecodeS1SharedFastCore` dot order bit-for-bit.
template <bool kBlockMajorScaleVal = false>
struct Hint4lRowDecoder {
    QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrder = QsReductionOrder::kHint4lG16B256F32;
    QS_STATIC_CONSTEXPR int kBits = 4;
    QS_STATIC_CONSTEXPR int kGroupSize = 256;
    QS_STATIC_CONSTEXPR int kSubGroupSize = 16;
    QS_STATIC_CONSTEXPR qs_u32 kGroupShift = 8u;
    QS_STATIC_CONSTEXPR int kPackFactor = 8;
    QS_STATIC_CONSTEXPR int kBytesPerPack = 4;
    QS_STATIC_CONSTEXPR qs_u32 kQuantum = 256u;
    QS_STATIC_CONSTEXPR bool kBlockMajorScale = kBlockMajorScaleVal;
    QS_STATIC_CONSTEXPR bool kNeedsRot = true;
    QS_STATIC_CONSTEXPR bool kHasBias = false;
    QS_STATIC_CONSTEXPR bool kHasMscales = true;
    QS_STATIC_CONSTEXPR bool is_direct_tensor = false;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;

    static QS_DEVICE QS_FORCEINLINE size_t row_bytes(size_t k_dim) {
        return k_dim >> 1u;
    }

    static QS_DEVICE QS_FORCEINLINE size_t row_groups(size_t k_dim) {
        return k_dim >> 8u;
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 byte_idx = ctx.k_idx >> 1u;
        const qs_u8 packed = ctx.qs__op_w_q[byte_idx];
        const qs_u32 nib = ((ctx.k_idx & 1u) != 0u) ? ((qs_u32)packed >> 4u) : ((qs_u32)packed & 0xFu);
        const qs_u64 m64 = ctx.qs__op_w_ms[ctx.col_idx];
        const qs_u32 m4 = (qs_u32)((m64 >> (((ctx.k_idx >> 4u) & 15u) << 2u)) & 0xFull);
        return qs_hint4_lut_g16[(m4 << 4u) | nib];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE qs_u32 extract_m4(qs_u64 m64, qs_u32 sub_idx) {
        return (qs_u32)((m64 >> ((sub_idx & 15u) << 2u)) & 0xFull);
    }

    static QS_DEVICE QS_FORCEINLINE uint2 load_packed16(const device uint8_t* w_row, size_t blk_idx, qs_u32 lk) {
        const size_t byte_off = (blk_idx << 7u) + ((size_t)lk << 3u);
        return *reinterpret_cast<const device uint2*>(w_row + byte_off);
    }

    static QS_DEVICE QS_FORCEINLINE uint4 unpack_chunk16(uint2 pw, qs_u32 m4) {
        constant const int8_t* lut = qs_hint4_lut_g16 + (m4 << 4u);
        const uint a = pw.x;
        const uint d = pw.y;
        const char4 q0(
            lut[a & 0xFu],
            lut[(a >> 4u) & 0xFu],
            lut[(a >> 8u) & 0xFu],
            lut[(a >> 12u) & 0xFu]
        );
        const char4 q1(
            lut[(a >> 16u) & 0xFu],
            lut[(a >> 20u) & 0xFu],
            lut[(a >> 24u) & 0xFu],
            lut[a >> 28u]
        );
        const char4 q2(
            lut[d & 0xFu],
            lut[(d >> 4u) & 0xFu],
            lut[(d >> 8u) & 0xFu],
            lut[(d >> 12u) & 0xFu]
        );
        const char4 q3(
            lut[(d >> 16u) & 0xFu],
            lut[(d >> 20u) & 0xFu],
            lut[(d >> 24u) & 0xFu],
            lut[d >> 28u]
        );
        return uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
    }

    static QS_DEVICE QS_FORCEINLINE float4 decode_vec4(qs_u32 w16, qs_u32 m4) {
        constant const int8_t* lut = qs_hint4_lut_g16 + (m4 << 4u);
        return float4(
            float(lut[w16 & 0xFu]),
            float(lut[(w16 >> 4u) & 0xFu]),
            float(lut[(w16 >> 8u) & 0xFu]),
            float(lut[(w16 >> 12u) & 0xFu])
        );
    }

    static QS_DEVICE QS_FORCEINLINE float4 decode_vec4_scaled(qs_u32 w16, qs_u32 m4, float ws) {
        return decode_vec4(w16, m4) * ws;
    }

    static QS_DEVICE QS_FORCEINLINE float dot16(
        uint2 pw,
        qs_u32 m4,
        float4 x0,
        float4 x1,
        float4 x2,
        float4 x3
    ) {
        constant const int8_t* lut = qs_hint4_lut_g16 + (m4 << 4u);
        const uint w0 = pw.x;
        const uint w1 = pw.y;
        const float4 f0 = float4(
            float(lut[w0 & 0xFu]),
            float(lut[(w0 >> 4u) & 0xFu]),
            float(lut[(w0 >> 8u) & 0xFu]),
            float(lut[(w0 >> 12u) & 0xFu])
        );
        const float4 f1 = float4(
            float(lut[(w0 >> 16u) & 0xFu]),
            float(lut[(w0 >> 20u) & 0xFu]),
            float(lut[(w0 >> 24u) & 0xFu]),
            float(lut[w0 >> 28u])
        );
        const float4 f2 = float4(
            float(lut[w1 & 0xFu]),
            float(lut[(w1 >> 4u) & 0xFu]),
            float(lut[(w1 >> 8u) & 0xFu]),
            float(lut[(w1 >> 12u) & 0xFu])
        );
        const float4 f3 = float4(
            float(lut[(w1 >> 16u) & 0xFu]),
            float(lut[(w1 >> 20u) & 0xFu]),
            float(lut[(w1 >> 24u) & 0xFu]),
            float(lut[w1 >> 28u])
        );
        const float d0 = metal::dot(f0, x0) + metal::dot(f1, x1);
        const float d1 = metal::dot(f2, x2) + metal::dot(f3, x3);
        return d0 + d1;
    }

    static QS_DEVICE QS_FORCEINLINE float load_scale(
        const device float* w_s,
        size_t n_row,
        size_t n_dim,
        size_t n_blocks,
        size_t blk_idx
    ) {
        if constexpr (kBlockMajorScaleVal) {
            (void)n_blocks;
            return w_s[blk_idx * n_dim + n_row];
        } else {
            (void)n_dim;
            return w_s[n_row * n_blocks + blk_idx];
        }
    }

    static QS_DEVICE QS_FORCEINLINE float fold_block(float acc, float d, float ws) {
        return metal::fma(d, ws, acc);
    }

    static QS_DEVICE QS_FORCEINLINE float dot_block16(
        const device uint8_t* w_row,
        const device qs_u64* w_ms_row,
        const device float* w_s,
        size_t n_row,
        size_t n_dim,
        size_t n_blocks,
        size_t blk_idx,
        qs_u32 lk,
        float4 x0,
        float4 x1,
        float4 x2,
        float4 x3,
        float acc
    ) {
        const uint2 pw = load_packed16(w_row, blk_idx, lk);
        const qs_u32 m4 = extract_m4(w_ms_row[blk_idx], lk);
        const float ws = load_scale(w_s, n_row, n_dim, n_blocks, blk_idx);
        return fold_block(acc, dot16(pw, m4, x0, x1, x2, x3), ws);
    }
#endif
};

/// Unsigned affine quantized row decoder restricted strictly to served pack combinations:
///   `(2, 64)`, `(4, 64)`, `(6, 64)`, `(8, 64)`, and `(8, 128)`.
/// Storage contract:
///   - `w_q`:      `[N, K * kBits / 32]` `uint32_t` packed LSB-first along K
///                 (6-bit packs 4 values into 3 consecutive bytes / 16 values into 3 `uint32_t` words)
///   - `w_scales`: `[N, K / kGroupSize]` `bfloat`
///   - `w_biases`: `[N, K / kGroupSize]` `bfloat`
/// Exact bit match with `RowExactAffineQmvCore` (Q6/Q8) and unsigned affine `scale * q + bias` (Q2/Q4).
template <int kBitsVal, int kGroupSizeVal>
struct AffineRowDecoder {
    static_assert(
        (kGroupSizeVal == 64 && (kBitsVal == 2 || kBitsVal == 4 || kBitsVal == 6 || kBitsVal == 8)) ||
        (kGroupSizeVal == 128 && kBitsVal == 8),
        "AffineRowDecoder only allows served pack pairs: (2,64), (4,64), (6,64), (8,64), (8,128)"
    );

    QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrder =
        (kGroupSizeVal == 64) ? QsReductionOrder::kAffineG64Quad32 : QsReductionOrder::kAffineG128Quad32;
    QS_STATIC_CONSTEXPR int kBits = kBitsVal;
    QS_STATIC_CONSTEXPR int kGroupSize = kGroupSizeVal;
    QS_STATIC_CONSTEXPR qs_u32 kGroupShift = (kGroupSizeVal == 64) ? 6u : 7u;
    QS_STATIC_CONSTEXPR int kPackFactor = (kBitsVal == 6) ? 4 : (32 / kBitsVal);
    QS_STATIC_CONSTEXPR int kBytesPerPack = (kBitsVal == 6) ? 3 : 4;
    QS_STATIC_CONSTEXPR int kBytesPer8 = (kBitsVal == 8) ? 8 : ((kBitsVal == 6) ? 6 : ((kBitsVal == 4) ? 4 : 2));
    QS_STATIC_CONSTEXPR qs_u32 kQuantum = (qs_u32)kGroupSizeVal;
    QS_STATIC_CONSTEXPR bool kNeedsRot = false;
    QS_STATIC_CONSTEXPR bool kHasBias = true;
    QS_STATIC_CONSTEXPR bool kHasMscales = false;
    QS_STATIC_CONSTEXPR bool is_direct_tensor = false;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    static QS_DEVICE QS_FORCEINLINE size_t row_bytes(size_t k_dim) {
        if constexpr (kBitsVal == 8) {
            return k_dim;
        } else if constexpr (kBitsVal == 6) {
            return (k_dim >> 2u) * 3u;
        } else if constexpr (kBitsVal == 4) {
            return k_dim >> 1u;
        } else {
            return k_dim >> 2u;
        }
    }

    static QS_DEVICE QS_FORCEINLINE size_t row_groups(size_t k_dim) {
        return k_dim >> kGroupShift;
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_w_s[ctx.group_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    /// Vectorized 8-element BF16 activation loader (`uint4`) with format-exact pre-scaling and
    /// group sum accumulation (`sum_out`) for `dot8`.
    static QS_DEVICE QS_FORCEINLINE QuantF8 prep_x8(const device bfloat* xp, thread float& sum_out) {
        const uint4 raw = *reinterpret_cast<const device uint4*>(xp);
        const metal::vec<bfloat, 4> lo = as_type<metal::vec<bfloat, 4>>(raw.xy);
        const metal::vec<bfloat, 4> hi = as_type<metal::vec<bfloat, 4>>(raw.zw);
        QuantF8 x;
        float sum = 0.0f;
        if constexpr (kBitsVal == 8) {
            x.v0 = float(lo[0]); sum += x.v0;
            x.v1 = float(lo[1]); sum += x.v1;
            x.v2 = float(lo[2]); sum += x.v2;
            x.v3 = float(lo[3]); sum += x.v3;
            x.v4 = float(hi[0]); sum += x.v4;
            x.v5 = float(hi[1]); sum += x.v5;
            x.v6 = float(hi[2]); sum += x.v6;
            x.v7 = float(hi[3]); sum += x.v7;
        } else if constexpr (kBitsVal == 6) {
            const float a0 = float(lo[0]);
            const float a1 = float(lo[1]);
            const float a2 = float(lo[2]);
            const float a3 = float(lo[3]);
            sum += a0 + a1 + a2 + a3;
            x.v0 = a0;
            x.v1 = a1 / 64.0f;
            x.v2 = a2 / 16.0f;
            x.v3 = a3 / 4.0f;

            const float b0 = float(hi[0]);
            const float b1 = float(hi[1]);
            const float b2 = float(hi[2]);
            const float b3 = float(hi[3]);
            sum += b0 + b1 + b2 + b3;
            x.v4 = b0;
            x.v5 = b1 / 64.0f;
            x.v6 = b2 / 16.0f;
            x.v7 = b3 / 4.0f;
        } else if constexpr (kBitsVal == 4) {
            const float a0 = float(lo[0]);
            const float a1 = float(lo[1]);
            const float a2 = float(lo[2]);
            const float a3 = float(lo[3]);
            sum += a0 + a1 + a2 + a3;
            x.v0 = a0;
            x.v1 = a1 / 16.0f;
            x.v2 = a2 / 256.0f;
            x.v3 = a3 / 4096.0f;

            const float b0 = float(hi[0]);
            const float b1 = float(hi[1]);
            const float b2 = float(hi[2]);
            const float b3 = float(hi[3]);
            sum += b0 + b1 + b2 + b3;
            x.v4 = b0;
            x.v5 = b1 / 16.0f;
            x.v6 = b2 / 256.0f;
            x.v7 = b3 / 4096.0f;
        } else {
            const float a0 = float(lo[0]);
            const float a1 = float(lo[1]);
            const float a2 = float(lo[2]);
            const float a3 = float(lo[3]);
            sum += a0 + a1 + a2 + a3;
            x.v0 = a0;
            x.v1 = a1 / 4.0f;
            x.v2 = a2 / 16.0f;
            x.v3 = a3 / 64.0f;

            const float b0 = float(hi[0]);
            const float b1 = float(hi[1]);
            const float b2 = float(hi[2]);
            const float b3 = float(hi[3]);
            sum += b0 + b1 + b2 + b3;
            x.v4 = b0;
            x.v5 = b1 / 4.0f;
            x.v6 = b2 / 16.0f;
            x.v7 = b3 / 64.0f;
        }
        sum_out = sum;
        return x;
    }

    /// Vectorized 8-weight dot product against pre-scaled `QuantF8` activation + affine scale/bias.
    static QS_DEVICE QS_FORCEINLINE float dot8(
        const device uint8_t* w,
        QuantF8 x,
        float scale,
        float bias,
        float sum
    ) {
        if constexpr (kBitsVal == 8) {
            const uint2 raw = *reinterpret_cast<const device uint2*>(w);
            const uchar4 c0 = as_type<uchar4>(raw.x);
            const uchar4 c1 = as_type<uchar4>(raw.y);
            float accum = 0.0f;
            accum += x.v0 * float(c0.x);
            accum += x.v1 * float(c0.y);
            accum += x.v2 * float(c0.z);
            accum += x.v3 * float(c0.w);
            accum += x.v4 * float(c1.x);
            accum += x.v5 * float(c1.y);
            accum += x.v6 * float(c1.z);
            accum += x.v7 * float(c1.w);
            return scale * accum + sum * bias;
        } else if constexpr (kBitsVal == 6) {
            const device uint16_t* w16 = reinterpret_cast<const device uint16_t*>(w);
            const uint u0 = uint(w16[0]);
            const uint u1 = uint(w16[1]);
            const uint u2 = uint(w16[2]);
            QuantW12 wq;
            wq.v0 = float(u0 & 0x3Fu);
            wq.v1 = float(u0 & 0xC0u);
            wq.v2 = float((u0 >> 8u) & 0x0Fu);
            wq.v3 = float((u0 >> 8u) & 0xF0u);
            wq.v4 = float(u1 & 0x03u);
            wq.v5 = float(u1 & 0xFCu);
            wq.v6 = float((u1 >> 8u) & 0x3Fu);
            wq.v7 = float((u1 >> 8u) & 0xC0u);
            wq.v8 = float(u2 & 0x0Fu);
            wq.v9 = float(u2 & 0xF0u);
            wq.v10 = float((u2 >> 8u) & 0x03u);
            wq.v11 = float((u2 >> 8u) & 0xFCu);
            float accum = 0.0f;
            accum += wq.v0 * x.v0;
            accum += wq.v1 * x.v1;
            accum += wq.v2 * (x.v1 * 256.0f);
            accum += wq.v3 * x.v2;
            accum += wq.v4 * (x.v2 * 256.0f);
            accum += wq.v5 * x.v3;
            accum += wq.v6 * x.v4;
            accum += wq.v7 * x.v5;
            accum += wq.v8 * (x.v5 * 256.0f);
            accum += wq.v9 * x.v6;
            accum += wq.v10 * (x.v6 * 256.0f);
            accum += wq.v11 * x.v7;
            return scale * accum + sum * bias;
        } else if constexpr (kBitsVal == 4) {
            const uint word = *reinterpret_cast<const device uint*>(w);
            const uint lo = word & 0xFFFFu;
            const uint hi = word >> 16u;
            constexpr uint m1 = 0xFu << 4u;
            constexpr uint m2 = 0xFu << 8u;
            constexpr uint m3 = 0xFu << 12u;
            float accum = 0.0f;
            accum += (x.v0 * float(lo & 0xFu) +
                      x.v1 * float(lo & m1) +
                      x.v2 * float(lo & m2) +
                      x.v3 * float(lo & m3));
            accum += (x.v4 * float(hi & 0xFu) +
                      x.v5 * float(hi & m1) +
                      x.v6 * float(hi & m2) +
                      x.v7 * float(hi & m3));
            return scale * accum + sum * bias;
        } else {
            const uint w16 = uint(*reinterpret_cast<const device uint16_t*>(w));
            const uint lo = w16 & 0xFFu;
            const uint hi = (w16 >> 8u) & 0xFFu;
            constexpr uint m1 = 0x3u << 2u;
            constexpr uint m2 = 0x3u << 4u;
            constexpr uint m3 = 0x3u << 6u;
            float accum = 0.0f;
            accum += (x.v0 * float(lo & 0x3u) +
                      x.v1 * float(lo & m1) +
                      x.v2 * float(lo & m2) +
                      x.v3 * float(lo & m3));
            accum += (x.v4 * float(hi & 0x3u) +
                      x.v5 * float(hi & m1) +
                      x.v6 * float(hi & m2) +
                      x.v7 * float(hi & m3));
            return scale * accum + sum * bias;
        }
    }

    /// Vectorized 4-element dequantizer (`WeightVec4Decoder`) returning `float4` (`scale * q + bias`).
    static QS_DEVICE QS_FORCEINLINE float4 decode_vec4(
        const device uint8_t* w,
        float scale,
        float bias
    ) {
        if constexpr (kBitsVal == 8) {
            const uchar4 d = as_type<uchar4>(*reinterpret_cast<const device uint*>(w));
            return float4(float(d.x), float(d.y), float(d.z), float(d.w)) * scale + bias;
        } else if constexpr (kBitsVal == 6) {
            const uint b0 = uint(w[0]);
            const uint b1 = uint(w[1]);
            const uint b2 = uint(w[2]);
            const float q0 = float(b0 & 0x3Fu);
            const float q1 = float(((b0 >> 6u) & 0x03u) + ((b1 & 0x0Fu) << 2u));
            const float q2 = float(((b1 >> 4u) & 0x0Fu) + ((b2 & 0x03u) << 4u));
            const float q3 = float((b2 >> 2u) & 0x3Fu);
            return float4(q0, q1, q2, q3) * scale + bias;
        } else if constexpr (kBitsVal == 4) {
            const uint w16 = uint(*reinterpret_cast<const device uint16_t*>(w));
            const float q0 = float(w16 & 0xFu);
            const float q1 = float((w16 >> 4u) & 0xFu);
            const float q2 = float((w16 >> 8u) & 0xFu);
            const float q3 = float((w16 >> 12u) & 0xFu);
            return float4(q0, q1, q2, q3) * scale + bias;
        } else {
            const uint b0 = uint(w[0]);
            const float q0 = float(b0 & 0x3u);
            const float q1 = float((b0 >> 2u) & 0x3u);
            const float q2 = float((b0 >> 4u) & 0x3u);
            const float q3 = float((b0 >> 6u) & 0x3u);
            return float4(q0, q1, q2, q3) * scale + bias;
        }
    }

    /// Vectorized 4-element BF16 dequantizer (`scale * q + bias` rounded in `bfloat`).
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> decode_bf16x4(
        const device uint8_t* w,
        bfloat scale,
        bfloat bias
    ) {
        if constexpr (kBitsVal == 8) {
            const uchar4 d = as_type<uchar4>(*reinterpret_cast<const device uint*>(w));
            return metal::vec<bfloat, 4>(
                scale * d.x + bias,
                scale * d.y + bias,
                scale * d.z + bias,
                scale * d.w + bias
            );
        } else if constexpr (kBitsVal == 6) {
            const uint b0 = uint(w[0]);
            const uint b1 = uint(w[1]);
            const uint b2 = uint(w[2]);
            return metal::vec<bfloat, 4>(
                (b0 & 0x3Fu) * scale + bias,
                (((b0 >> 6u) & 0x03u) + ((b1 & 0x0Fu) << 2u)) * scale + bias,
                (((b1 >> 4u) & 0x0Fu) + ((b2 & 0x03u) << 4u)) * scale + bias,
                ((b2 >> 2u) & 0x3Fu) * scale + bias
            );
        } else if constexpr (kBitsVal == 4) {
            const uint w16 = uint(*reinterpret_cast<const device uint16_t*>(w));
            return metal::vec<bfloat, 4>(
                scale * uint8_t(w16 & 0xFu) + bias,
                scale * uint8_t((w16 >> 4u) & 0xFu) + bias,
                scale * uint8_t((w16 >> 8u) & 0xFu) + bias,
                scale * uint8_t((w16 >> 12u) & 0xFu) + bias
            );
        } else {
            const uint b0 = uint(w[0]);
            return metal::vec<bfloat, 4>(
                scale * uint8_t(b0 & 0x3u) + bias,
                scale * uint8_t((b0 >> 2u) & 0x3u) + bias,
                scale * uint8_t((b0 >> 4u) & 0x3u) + bias,
                scale * uint8_t((b0 >> 6u) & 0x3u) + bias
            );
        }
    }

    static QS_DEVICE QS_FORCEINLINE float dot_block8(
        const device uint8_t* w_ptr,
        const device bfloat* s_ptr,
        const device bfloat* b_ptr,
        QuantF8 x,
        float sum,
        float acc
    ) {
        return acc + dot8(w_ptr, x, float(s_ptr[0]), float(b_ptr[0]), sum);
    }
#endif
};

// Concrete non-template hook aliases for KGDAG `Node.cpp_symbol` binding (ONLY served pack formats).
using Hint8B256RowDecoder    = Hint8RowDecoder<256, true>;
using Hint8B256RmRowDecoder  = Hint8RowDecoder<256, false>;
using Hint4lG16RowDecoder    = Hint4lRowDecoder<false>;
using Hint4lG16BmRowDecoder  = Hint4lRowDecoder<true>;
using AffineQ2G64RowDecoder  = AffineRowDecoder<2, 64>;   // load-time LM-head shortlist (`Q2LmHeadCore`)
using AffineQ4G64RowDecoder  = AffineRowDecoder<4, 64>;   // `switch_mlp.*` + `mtp.layers.0.mlp.switch_mlp.*`
using AffineQ6G64RowDecoder  = AffineRowDecoder<6, 64>;   // `language_model.lm_head`
using AffineQ8G64RowDecoder  = AffineRowDecoder<8, 64>;   // embed, HC, GDN, Full-Attn, PLE, MTP dense
using AffineQ8G128RowDecoder = AffineRowDecoder<8, 128>;  // `shared_expert.*` + `mtp.layers.0.mlp.shared_expert.*`

// =============================================================================
// 2. Activation Prep Hooks (`ActPrepHook`)
// =============================================================================

/// Direct BF16 activation loader (`uint4` coalesced = 8 BF16 elements -> 8 FP32 registers).
struct Bf16IdentityActPrep {
    QS_STATIC_CONSTEXPR bool kNeedsRot = false;
    QS_STATIC_CONSTEXPR qs_u32 kFwhtBlock = 0u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_x_in[ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE void load8(
        const device bfloat* ptr,
        thread float& v0, thread float& v1, thread float& v2, thread float& v3,
        thread float& v4, thread float& v5, thread float& v6, thread float& v7
    ) {
        const uint4 raw = *reinterpret_cast<const device uint4*>(ptr);
        const metal::vec<bfloat, 4> x0 = as_type<metal::vec<bfloat, 4>>(raw.xy);
        const metal::vec<bfloat, 4> x1 = as_type<metal::vec<bfloat, 4>>(raw.zw);
        v0 = float(x0[0]); v1 = float(x0[1]); v2 = float(x0[2]); v3 = float(x0[3]);
        v4 = float(x1[0]); v5 = float(x1[1]); v6 = float(x1[2]); v7 = float(x1[3]);
    }
#endif
};

/// Fused BF16 load + SplitMix64 sign-flip + 256-point FWHT (`* 0.0625f`) activation prep hook.
/// Directly reuses `groups/quant/kernels/fwht_butterfly.qkh.hpp`.
struct Fwht256RotActPrep {
    QS_STATIC_CONSTEXPR bool kNeedsRot = true;
    QS_STATIC_CONSTEXPR qs_u32 kFwhtBlock = 256u;
    QS_STATIC_CONSTEXPR float kInvSqrtH = 0.0625f;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_x_in[ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE void load_and_rot8(
        const device bfloat* ptr,
        qs_u32 col_off,
        qs_u32 lane,
        thread float& v0, thread float& v1, thread float& v2, thread float& v3,
        thread float& v4, thread float& v5, thread float& v6, thread float& v7
    ) {
        Bf16IdentityActPrep::load8(ptr, v0, v1, v2, v3, v4, v5, v6, v7);
        const uint mask8 = tnx_sign_mask8((size_t)col_off);
        ::qs_fwht::apply_sign_mask8(mask8, v0, v1, v2, v3, v4, v5, v6, v7);
        ::qs_fwht::butterfly_unscaled<8, 256>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
        ::qs_fwht::scale_vec8(v0, v1, v2, v3, v4, v5, v6, v7, as_type<float>(0x3D800000u));
    }
#endif
};

// =============================================================================
// 3. Output Epilogue Hooks (`OutEpilogueHook`)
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

    static QS_DEVICE QS_FORCEINLINE void store1(device bfloat* dst, float v) {
        dst[0] = bfloat(v);
    }

    static QS_DEVICE QS_FORCEINLINE void store4(
        device bfloat* dst,
        float v0, float v1, float v2, float v3
    ) {
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(dst) =
            metal::vec<bfloat, 4>(bfloat(v0), bfloat(v1), bfloat(v2), bfloat(v3));
    }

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

/// BF16-rounded F32 store (`float(bfloat(v))`), used by LM-head direct F32 logit output
/// so greedy/sampling logits match BF16 rounding with zero standalone `bf16->f32` cast pass.
struct Bf16RoundedF32Epilogue {
    QS_STATIC_CONSTEXPR bool kNeedsRot = false;
    QS_STATIC_CONSTEXPR bool kEmitsScales = false;
    QS_STATIC_CONSTEXPR bool kIsF32Out = true;
    QS_STATIC_CONSTEXPR qs_u32 kFwhtBlock = 0u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        const float out = qs_bf16_to_f32(qs_f32_to_bf16_rne(v));
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    typedef float OutElemT;

    static QS_DEVICE QS_FORCEINLINE void store1(device float* dst, float v) {
        dst[0] = float(bfloat(v));
    }

    static QS_DEVICE QS_FORCEINLINE void store4(
        device float* dst,
        float v0, float v1, float v2, float v3
    ) {
        *reinterpret_cast<device float4*>(dst) = float4(
            float(bfloat(v0)),
            float(bfloat(v1)),
            float(bfloat(v2)),
            float(bfloat(v3))
        );
    }

    static QS_DEVICE QS_FORCEINLINE void store8(
        device float* dst,
        float v0, float v1, float v2, float v3,
        float v4, float v5, float v6, float v7
    ) {
        store4(dst + 0u, v0, v1, v2, v3);
        store4(dst + 4u, v4, v5, v6, v7);
    }
#endif
};

/// Fused SplitMix64 sign-flip + 256-point FWHT butterfly (`* 0.0625f`) -> BF16 store.
/// Used by HINT8/HINT4L decode & verify (`M = 1..8`) block epilogues (`HC`, `GDN`, `QSA`, `MoE`).
/// Directly reuses `groups/quant/kernels/fwht_butterfly.qkh.hpp`.
struct Fwht256RotEpilogue {
    QS_STATIC_CONSTEXPR bool kNeedsRot = true;
    QS_STATIC_CONSTEXPR bool kEmitsScales = false;
    QS_STATIC_CONSTEXPR bool kIsF32Out = false;
    QS_STATIC_CONSTEXPR qs_u32 kFwhtBlock = 256u;
    QS_STATIC_CONSTEXPR float kInvSqrtH = 0.0625f;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    typedef bfloat OutElemT;

    static QS_DEVICE QS_FORCEINLINE void transform8(
        qs_u32 col_off,
        qs_u32 lane,
        thread float& v0, thread float& v1, thread float& v2, thread float& v3,
        thread float& v4, thread float& v5, thread float& v6, thread float& v7
    ) {
        const uint mask8 = tnx_sign_mask8((size_t)col_off);
        ::qs_fwht::apply_sign_mask8(mask8, v0, v1, v2, v3, v4, v5, v6, v7);
        ::qs_fwht::butterfly_unscaled<8, 256>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
        ::qs_fwht::scale_vec8(v0, v1, v2, v3, v4, v5, v6, v7, as_type<float>(0x3D800000u));
    }

    static QS_DEVICE QS_FORCEINLINE void apply_and_store8(
        device bfloat* dst,
        size_t row_off,
        qs_u32 col_off,
        qs_u32 lane,
        float v0, float v1, float v2, float v3,
        float v4, float v5, float v6, float v7
    ) {
        transform8(col_off, lane, v0, v1, v2, v3, v4, v5, v6, v7);
        Bf16IdentityEpilogue::store8(dst + row_off + (size_t)col_off, v0, v1, v2, v3, v4, v5, v6, v7);
    }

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
        ::qs_fwht::apply_sign_mask8_neg(mask8, v0, v1, v2, v3, v4, v5, v6, v7);
        ::qs_fwht::butterfly_unscaled<8, 256>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
        ::qs_fwht::scale_vec8(v0, v1, v2, v3, v4, v5, v6, v7, as_type<float>(0x3D800000u));
        Bf16IdentityEpilogue::store8(dst + row_off + (size_t)col_off, v0, v1, v2, v3, v4, v5, v6, v7);
    }
#endif
};

/// Fused SplitMix64 sign-flip + 256-point FWHT butterfly + NaN-safe symmetric B256F INT8
/// quantization -> `(i8 uint2, f32 scale)` with exact scale floor (`floor_s`, default `1e-20f`).
/// Used by HINT8/HINT4L prefill block epilogues (`HC`, `GDN`, `QSA`, `MoE`).
/// Directly reuses single-owner `::qs_fwht::apply_sign_mask8`, `::qs_fwht::butterfly_unscaled`,
/// `::qs_fwht::scale_vec8`, and `::qs_fwht::pack_q8_u2` from `fwht_butterfly.qkh.hpp`, plus
/// `qs_nonfinite.h` (`qs_max_nan_f32`, `qs_simd_max_nan_f32`, `qs_floor_nonfinite_f32`).
template <bool kBlockMajorScaleVal = true, bool kFoldScaleVal = true>
struct Fwht256QuantI8Epilogue {
    QS_STATIC_CONSTEXPR bool kNeedsRot = true;
    QS_STATIC_CONSTEXPR bool kEmitsScales = true;
    QS_STATIC_CONSTEXPR bool kIsF32Out = false;
    QS_STATIC_CONSTEXPR bool kBlockMajorScale = kBlockMajorScaleVal;
    QS_STATIC_CONSTEXPR bool kFoldScale = kFoldScaleVal;
    QS_STATIC_CONSTEXPR qs_u32 kFwhtBlock = 256u;
    QS_STATIC_CONSTEXPR float kInvSqrtH = 0.0625f;
    QS_STATIC_CONSTEXPR float kDefaultScaleFloor = 1e-20f;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_i8 q = (qs_i8)(int)v;
        ctx.qs__op_y_q[ctx.col_idx] = q;
        return q;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    typedef int8_t OutElemT;

    static QS_DEVICE QS_FORCEINLINE float apply_and_store8(
        device int8_t* q_dst,
        device float* s_dst,
        size_t row_off,
        qs_u32 col_off,
        qs_u32 seg,
        qs_u32 m,
        qs_u32 m_rows,
        qs_u32 n_blocks,
        qs_u32 lane,
        float v0, float v1, float v2, float v3,
        float v4, float v5, float v6, float v7,
        float floor_s = 1e-20f
    ) {
        const uint mask8 = tnx_sign_mask8((size_t)col_off);
        ::qs_fwht::apply_sign_mask8(mask8, v0, v1, v2, v3, v4, v5, v6, v7);
        ::qs_fwht::butterfly_unscaled<8, 256>(v0, v1, v2, v3, v4, v5, v6, v7, lane);

        if constexpr (!kFoldScaleVal) {
            ::qs_fwht::scale_vec8(v0, v1, v2, v3, v4, v5, v6, v7, as_type<float>(0x3D800000u));
        }

        // Exact finite max-abs with NaN propagation via `qs_nonfinite.h` (0 `qs_nonfinite_lint` hits).
        float lane_max = qs_max_nan_f32(metal::precise::abs(v0), metal::precise::abs(v1));
        lane_max = qs_max_nan_f32(lane_max, metal::precise::abs(v2));
        lane_max = qs_max_nan_f32(lane_max, metal::precise::abs(v3));
        lane_max = qs_max_nan_f32(lane_max, metal::precise::abs(v4));
        lane_max = qs_max_nan_f32(lane_max, metal::precise::abs(v5));
        lane_max = qs_max_nan_f32(lane_max, metal::precise::abs(v6));
        lane_max = qs_max_nan_f32(lane_max, metal::precise::abs(v7));

        const float raw_max = qs_simd_max_nan_f32(lane_max);
        constexpr float kPostScale = kFoldScaleVal ? 0.0625f : 1.0f;
        const float a = kFoldScaleVal ? (raw_max * as_type<float>(0x3D800000u)) : raw_max;

        const float sv = qs_floor_nonfinite_f32(metal::precise::divide(a, 127.0f), floor_s);
        const float inv = metal::precise::divide(kPostScale, sv);

        *reinterpret_cast<device uint2*>(q_dst + row_off + (size_t)col_off) =
            ::qs_fwht::pack_q8_u2(inv, v0, v1, v2, v3, v4, v5, v6, v7);
        if (lane == 0u) {
            if constexpr (kBlockMajorScaleVal) {
                (void)n_blocks;
                s_dst[(size_t)seg * (size_t)m_rows + (size_t)m] = sv;
            } else {
                (void)m_rows;
                s_dst[(size_t)m * (size_t)n_blocks + (size_t)seg] = sv;
            }
        }
        return sv;
    }
#endif
};

// Concrete non-template epilogue aliases for KGDAG `Node.cpp_symbol` binding.
using Fwht256QuantI8BmEpilogue = Fwht256QuantI8Epilogue<true, true>;
using Fwht256QuantI8RmEpilogue = Fwht256QuantI8Epilogue<false, true>;

} // namespace qs_hooks

#endif // QS_QUANT_DECODER_HOOKS_QKH_HPP
