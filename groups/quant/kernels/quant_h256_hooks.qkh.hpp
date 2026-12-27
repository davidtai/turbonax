// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 FWHT Rotation & Symmetric Int8 Quantization Hooks.
//
// Zero threadgroup memory (`smem_bytes() == 0`), zero barriers, zero stack allocas.
// Delegates all radix-2 FWHT butterfly stages and symmetric int8 packing to the single owner
// `groups/quant/kernels/fwht_butterfly.qkh.hpp`.
//
// Swappable KGDAG slots shared across all quant/rot cores with zero butterfly duplication:
//   - `.in`          (`QuantBf16Vec8Loader`, `QuantF16Vec8Loader`, `QuantF32Vec8Loader`,
//                     `QuantBf16Vec2Loader`, `QuantF16Vec2Loader`, `QuantF32Vec2Loader`)
//   - `.in.epilogue` (`QuantFwht256K{512,1024,2048}Hook`, `QuantFwht256RuntimeKHook`,
//                     `QuantFwht64RuntimeKHook`, `QuantIdentityRuntimeKHook`,
//                     `QuantIdentityR2RuntimeKHook`)
//   - `.store`       (`RotOut{Bf16,F16,F32}Store`,
//                     `QuantBlockMajorStore`, `QuantBlockMajorRot{Bf16,F32}Store`,
//                     `QuantRowMajorStore`,
//                     `QuantRowRfStore`, `QuantRowRfRot{Bf16,F32}Store`, `QuantSmallMRfStore`)

#ifndef QS_QUANT_H256_HOOKS_QKH_HPP
#define QS_QUANT_H256_HOOKS_QKH_HPP

#include "quant/fwht_butterfly.qkh.hpp"

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

/// Reusable KGDAG FWHT-256 transform base parameterized by compile-time `K_DIM`.
/// Exact 0-ULP match with `src/w8a8/w8a8_quant.metal`, `src/w8a8/hint8_gemv.metal`,
/// `src/w8a8/hint8_nax_narrow.metal`, and `src/w8a8/hint8_moe_fused.metal`.
template <qs_u32 K_DIM>
struct QuantFwht256FixedKHook {
    enum : qs_u32 {
        kDim = K_DIM,
        kNumBlocks = K_DIM >> 8u,
        kH = 256u,
        kRr = 8u,
        kHasRot = 1u,
    };
    QS_STATIC_CONSTEXPR float kInvSqrtH = 0.0625f;
    static_assert((K_DIM >= 256u) && ((K_DIM & 255u) == 0u) && (K_DIM <= 16384u), "QuantFwht256FixedKHook requires 256 <= K <= 16384 and K % 256 == 0");

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        return v * tnx_splitmix_sign((size_t)ctx.col_idx);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE uint sign_mask8_for(uint col_off) {
        return tnx_sign_mask8_lut(col_off);
    }

    static QS_DEVICE QS_FORCEINLINE void apply_sign_mask8(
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
        ::qs_fwht::apply_sign_mask8(mask8, v0, v1, v2, v3, v4, v5, v6, v7);
    }

    static QS_DEVICE QS_FORCEINLINE void fwht256_unscaled(
        thread float& v0,
        thread float& v1,
        thread float& v2,
        thread float& v3,
        thread float& v4,
        thread float& v5,
        thread float& v6,
        thread float& v7,
        qs_u32 lane
    ) {
        ::qs_fwht::butterfly_unscaled<8, 256>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
    }

    static QS_DEVICE QS_FORCEINLINE void fwht256_scaled(
        thread float& v0,
        thread float& v1,
        thread float& v2,
        thread float& v3,
        thread float& v4,
        thread float& v5,
        thread float& v6,
        thread float& v7,
        qs_u32 lane
    ) {
        fwht256_unscaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);
        // Exact 1 / sqrt(256) = 0.0625f (`0x3D800000u`)
        ::qs_fwht::scale_vec8(v0, v1, v2, v3, v4, v5, v6, v7, as_type<float>(0x3D800000u));
    }
#endif
};

#define QS_DEFINE_QUANT_FWHT_HOOK(NAME, K_VAL) \
struct NAME { \
    using Impl = QuantFwht256FixedKHook<(K_VAL)>; \
    enum : qs_u32 { \
        kDim = Impl::kDim, \
        kNumBlocks = Impl::kNumBlocks, \
        kH = Impl::kH, \
        kRr = Impl::kRr, \
        kHasRot = Impl::kHasRot, \
    }; \
    QS_STATIC_CONSTEXPR float kInvSqrtH = Impl::kInvSqrtH; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) { \
        return Impl::apply(v, ctx); \
    } \
    static QS_DEVICE QS_FORCEINLINE uint sign_mask8_for(uint col_off) { \
        return Impl::sign_mask8_for(col_off); \
    } \
    static QS_DEVICE QS_FORCEINLINE void apply_sign_mask8( \
        uint mask8, \
        thread float& v0, thread float& v1, thread float& v2, thread float& v3, \
        thread float& v4, thread float& v5, thread float& v6, thread float& v7 \
    ) { \
        Impl::apply_sign_mask8(mask8, v0, v1, v2, v3, v4, v5, v6, v7); \
    } \
    static QS_DEVICE QS_FORCEINLINE void fwht256_unscaled( \
        thread float& v0, thread float& v1, thread float& v2, thread float& v3, \
        thread float& v4, thread float& v5, thread float& v6, thread float& v7, \
        qs_u32 lane \
    ) { \
        Impl::fwht256_unscaled(v0, v1, v2, v3, v4, v5, v6, v7, lane); \
    } \
    static QS_DEVICE QS_FORCEINLINE void fwht256_scaled( \
        thread float& v0, thread float& v1, thread float& v2, thread float& v3, \
        thread float& v4, thread float& v5, thread float& v6, thread float& v7, \
        qs_u32 lane \
    ) { \
        Impl::fwht256_scaled(v0, v1, v2, v3, v4, v5, v6, v7, lane); \
    } \
}

QS_DEFINE_QUANT_FWHT_HOOK(QuantFwht256K512Hook, 512u);
QS_DEFINE_QUANT_FWHT_HOOK(QuantFwht256K1024Hook, 1024u);
QS_DEFINE_QUANT_FWHT_HOOK(QuantFwht256K2048Hook, 2048u);
#undef QS_DEFINE_QUANT_FWHT_HOOK

/// Runtime-K FWHT-256 hook (`kDim == 0`, any `K >= 256` with `K % 256 == 0`).
/// Uses `tnx_sign_mask8(col_off)` (2 KiB constant LUT for `col_off < 16384`, SplitMix64 fallback beyond).
struct QuantFwht256RuntimeKHook {
    using Impl = QuantFwht256FixedKHook<256u>;
    enum : qs_u32 {
        kDim = 0u,
        kNumBlocks = 0u,
        kH = 256u,
        kRr = 8u,
        kHasRot = 1u,
    };
    QS_STATIC_CONSTEXPR float kInvSqrtH = 0.0625f;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        return Impl::apply(v, ctx);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE uint sign_mask8_for(uint col_off) {
        return tnx_sign_mask8((size_t)col_off);
    }

    static QS_DEVICE QS_FORCEINLINE void apply_sign_mask8(
        uint mask8,
        thread float& v0, thread float& v1, thread float& v2, thread float& v3,
        thread float& v4, thread float& v5, thread float& v6, thread float& v7
    ) {
        Impl::apply_sign_mask8(mask8, v0, v1, v2, v3, v4, v5, v6, v7);
    }

    static QS_DEVICE QS_FORCEINLINE void fwht256_unscaled(
        thread float& v0, thread float& v1, thread float& v2, thread float& v3,
        thread float& v4, thread float& v5, thread float& v6, thread float& v7,
        qs_u32 lane
    ) {
        Impl::fwht256_unscaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);
    }

    static QS_DEVICE QS_FORCEINLINE void fwht256_scaled(
        thread float& v0, thread float& v1, thread float& v2, thread float& v3,
        thread float& v4, thread float& v5, thread float& v6, thread float& v7,
        qs_u32 lane
    ) {
        Impl::fwht256_scaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);
    }
#endif
};

/// Runtime-K FWHT-256 hook for F3 contracts enforcing `K <= 16384` (`kDim == 0`, `K % 256 == 0`).
/// Uses direct `tnx_sign_mask8_lut(col_off)` (no dead `k >= 16384` 64-bit SplitMix64 fallback loop)
/// and predicated `apply_sign_mask8_neg`, keeping existing served `QuantFwht256RuntimeKHook` AIR untouched.
struct QuantFwht256LutRuntimeKHook {
    using Impl = QuantFwht256FixedKHook<256u>;
    enum : qs_u32 {
        kDim = 0u,
        kNumBlocks = 0u,
        kH = 256u,
        kRr = 8u,
        kHasRot = 1u,
    };
    QS_STATIC_CONSTEXPR float kInvSqrtH = 0.0625f;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        return Impl::apply(v, ctx);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE uint sign_mask8_for(uint col_off) {
        return tnx_sign_mask8_lut(col_off);
    }

    static QS_DEVICE QS_FORCEINLINE void apply_sign_mask8(
        uint mask8,
        thread float& v0, thread float& v1, thread float& v2, thread float& v3,
        thread float& v4, thread float& v5, thread float& v6, thread float& v7
    ) {
        ::qs_fwht::apply_sign_mask8_neg(mask8, v0, v1, v2, v3, v4, v5, v6, v7);
    }

    static QS_DEVICE QS_FORCEINLINE void fwht256_unscaled(
        thread float& v0, thread float& v1, thread float& v2, thread float& v3,
        thread float& v4, thread float& v5, thread float& v6, thread float& v7,
        qs_u32 lane
    ) {
        Impl::fwht256_unscaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);
    }

    static QS_DEVICE QS_FORCEINLINE void fwht256_scaled(
        thread float& v0, thread float& v1, thread float& v2, thread float& v3,
        thread float& v4, thread float& v5, thread float& v6, thread float& v7,
        qs_u32 lane
    ) {
        Impl::fwht256_scaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);
    }
#endif
};

/// Runtime-K FWHT-64 hook (`kDim == 0`, `kH == 64`, `kRr == 2`, `K <= 16384` with `K % 64 == 0`).
struct QuantFwht64RuntimeKHook {
    enum : qs_u32 {
        kDim = 0u,
        kNumBlocks = 0u,
        kH = 64u,
        kRr = 2u,
        kHasRot = 1u,
    };
    QS_STATIC_CONSTEXPR float kInvSqrtH = 0.125f;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        return v * tnx_splitmix_sign((size_t)ctx.col_idx);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE uint sign_mask2_for(uint col_off) {
        return (TNX_SIGN_BITS[col_off >> 5u] >> (col_off & 31u)) & 3u;
    }

    static QS_DEVICE QS_FORCEINLINE void apply_sign_mask2(
        uint mask2,
        thread float& v0,
        thread float& v1
    ) {
        ::qs_fwht::apply_sign_mask2(mask2, v0, v1);
    }

    static QS_DEVICE QS_FORCEINLINE void fwht64_unscaled(
        thread float& v0,
        thread float& v1,
        qs_u32 lane
    ) {
        ::qs_fwht::butterfly_unscaled_r2<64>(v0, v1, lane);
    }

    static QS_DEVICE QS_FORCEINLINE void fwht64_scaled(
        thread float& v0,
        thread float& v1,
        qs_u32 lane
    ) {
        fwht64_unscaled(v0, v1, lane);
        // Exact 1 / sqrt(64) = 0.125f (`0x3E000000u`)
        ::qs_fwht::scale_vec2(v0, v1, as_type<float>(0x3E000000u));
    }
#endif
};

/// Identity (no-rotation, `H = 0`) runtime-K hooks for `RR = 8` (`K % 256 == 0`) and `RR = 2` (`K % 64 == 0`).
template <qs_u32 RR>
struct QuantIdentityHookBase {
    enum : qs_u32 {
        kDim = 0u,
        kNumBlocks = 0u,
        kH = 0u,
        kRr = RR,
        kHasRot = 0u,
    };
    QS_STATIC_CONSTEXPR float kInvSqrtH = 1.0f;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE uint sign_mask8_for(uint col_off) { (void)col_off; return 0u; }
    static QS_DEVICE QS_FORCEINLINE uint sign_mask2_for(uint col_off) { (void)col_off; return 0u; }
    static QS_DEVICE QS_FORCEINLINE void apply_sign_mask8(
        uint mask8,
        thread float& v0, thread float& v1, thread float& v2, thread float& v3,
        thread float& v4, thread float& v5, thread float& v6, thread float& v7
    ) { (void)mask8; (void)v0; (void)v1; (void)v2; (void)v3; (void)v4; (void)v5; (void)v6; (void)v7; }
    static QS_DEVICE QS_FORCEINLINE void apply_sign_mask2(uint mask2, thread float& v0, thread float& v1) {
        (void)mask2; (void)v0; (void)v1;
    }
    static QS_DEVICE QS_FORCEINLINE void fwht256_unscaled(
        thread float& v0, thread float& v1, thread float& v2, thread float& v3,
        thread float& v4, thread float& v5, thread float& v6, thread float& v7,
        qs_u32 lane
    ) { (void)v0; (void)v1; (void)v2; (void)v3; (void)v4; (void)v5; (void)v6; (void)v7; (void)lane; }
    static QS_DEVICE QS_FORCEINLINE void fwht64_unscaled(thread float& v0, thread float& v1, qs_u32 lane) {
        (void)v0; (void)v1; (void)lane;
    }
#endif
};

#define QS_DEFINE_QUANT_IDENTITY_HOOK(NAME, RR_VAL) \
struct NAME { \
    using Impl = QuantIdentityHookBase<(RR_VAL)>; \
    enum : qs_u32 { kDim = Impl::kDim, kNumBlocks = Impl::kNumBlocks, kH = Impl::kH, kRr = Impl::kRr, kHasRot = Impl::kHasRot }; \
    QS_STATIC_CONSTEXPR float kInvSqrtH = Impl::kInvSqrtH; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) { return Impl::apply(v, ctx); } \
    static QS_DEVICE QS_FORCEINLINE uint sign_mask8_for(uint col_off) { return Impl::sign_mask8_for(col_off); } \
    static QS_DEVICE QS_FORCEINLINE uint sign_mask2_for(uint col_off) { return Impl::sign_mask2_for(col_off); } \
    static QS_DEVICE QS_FORCEINLINE void apply_sign_mask8(uint m, thread float& v0, thread float& v1, thread float& v2, thread float& v3, thread float& v4, thread float& v5, thread float& v6, thread float& v7) { Impl::apply_sign_mask8(m, v0, v1, v2, v3, v4, v5, v6, v7); } \
    static QS_DEVICE QS_FORCEINLINE void apply_sign_mask2(uint m, thread float& v0, thread float& v1) { Impl::apply_sign_mask2(m, v0, v1); } \
    static QS_DEVICE QS_FORCEINLINE void fwht256_unscaled(thread float& v0, thread float& v1, thread float& v2, thread float& v3, thread float& v4, thread float& v5, thread float& v6, thread float& v7, qs_u32 lane) { Impl::fwht256_unscaled(v0, v1, v2, v3, v4, v5, v6, v7, lane); } \
    static QS_DEVICE QS_FORCEINLINE void fwht64_unscaled(thread float& v0, thread float& v1, qs_u32 lane) { Impl::fwht64_unscaled(v0, v1, lane); } \
}

QS_DEFINE_QUANT_IDENTITY_HOOK(QuantIdentityRuntimeKHook, 8u);
QS_DEFINE_QUANT_IDENTITY_HOOK(QuantIdentityR2RuntimeKHook, 2u);
#undef QS_DEFINE_QUANT_IDENTITY_HOOK

// ── Input Loaders ──

/// Vectorized BF16 input loader (`uint4` = 8 BF16 elements = 16 B) reading from `qs__op_x`.
struct QuantBf16Vec8Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_x[(size_t)ctx.row_idx * (size_t)ctx.row_len + (size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    typedef uint4 RawT;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_raw(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        size_t col_off
    ) {
        const device bfloat* x = reinterpret_cast<const device bfloat*>(b.qs__op_x);
        return *reinterpret_cast<const device uint4*>(x + row_off + col_off);
    }

    static QS_DEVICE QS_FORCEINLINE void unpack_raw(
        uint4 raw,
        thread float& v0,
        thread float& v1,
        thread float& v2,
        thread float& v3,
        thread float& v4,
        thread float& v5,
        thread float& v6,
        thread float& v7
    ) {
        const metal::vec<bfloat, 4> x0 = as_type<metal::vec<bfloat, 4>>(raw.xy);
        const metal::vec<bfloat, 4> x1 = as_type<metal::vec<bfloat, 4>>(raw.zw);
        v0 = float(x0[0]);
        v1 = float(x0[1]);
        v2 = float(x0[2]);
        v3 = float(x0[3]);
        v4 = float(x1[0]);
        v5 = float(x1[1]);
        v6 = float(x1[2]);
        v7 = float(x1[3]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load8(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        size_t col_off,
        thread float& v0,
        thread float& v1,
        thread float& v2,
        thread float& v3,
        thread float& v4,
        thread float& v5,
        thread float& v6,
        thread float& v7
    ) {
        unpack_raw(load_raw(b, row_off, col_off), v0, v1, v2, v3, v4, v5, v6, v7);
    }
#endif
};

/// Vectorized FP16 input loader (`uint4` = 8 FP16 elements = 16 B) reading from `qs__op_x`.
struct QuantF16Vec8Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_f16_to_f32(ctx.qs__op_x[(size_t)ctx.row_idx * (size_t)ctx.row_len + (size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    typedef uint4 RawT;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_raw(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        size_t col_off
    ) {
        const device half* x = reinterpret_cast<const device half*>(b.qs__op_x);
        return *reinterpret_cast<const device uint4*>(x + row_off + col_off);
    }

    static QS_DEVICE QS_FORCEINLINE void unpack_raw(
        uint4 raw,
        thread float& v0, thread float& v1, thread float& v2, thread float& v3,
        thread float& v4, thread float& v5, thread float& v6, thread float& v7
    ) {
        const half4 x0 = as_type<half4>(raw.xy);
        const half4 x1 = as_type<half4>(raw.zw);
        v0 = float(x0[0]); v1 = float(x0[1]); v2 = float(x0[2]); v3 = float(x0[3]);
        v4 = float(x1[0]); v5 = float(x1[1]); v6 = float(x1[2]); v7 = float(x1[3]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load8(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        size_t col_off,
        thread float& v0, thread float& v1, thread float& v2, thread float& v3,
        thread float& v4, thread float& v5, thread float& v6, thread float& v7
    ) {
        unpack_raw(load_raw(b, row_off, col_off), v0, v1, v2, v3, v4, v5, v6, v7);
    }
#endif
};

/// Vectorized FP32 input loader (2 x `float4` = 8 FP32 elements = 32 B) reading from `qs__op_x`.
struct QuantF32Vec8Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x[(size_t)ctx.row_idx * (size_t)ctx.row_len + (size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    struct RawT {
        float4 lo;
        float4 hi;
    };

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE RawT load_raw(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        size_t col_off
    ) {
        const device float* x = reinterpret_cast<const device float*>(b.qs__op_x);
        RawT r;
        r.lo = *reinterpret_cast<const device float4*>(x + row_off + col_off);
        r.hi = *reinterpret_cast<const device float4*>(x + row_off + col_off + 4u);
        return r;
    }

    static QS_DEVICE QS_FORCEINLINE void unpack_raw(
        RawT raw,
        thread float& v0, thread float& v1, thread float& v2, thread float& v3,
        thread float& v4, thread float& v5, thread float& v6, thread float& v7
    ) {
        v0 = raw.lo.x; v1 = raw.lo.y; v2 = raw.lo.z; v3 = raw.lo.w;
        v4 = raw.hi.x; v5 = raw.hi.y; v6 = raw.hi.z; v7 = raw.hi.w;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load8(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        size_t col_off,
        thread float& v0, thread float& v1, thread float& v2, thread float& v3,
        thread float& v4, thread float& v5, thread float& v6, thread float& v7
    ) {
        unpack_raw(load_raw(b, row_off, col_off), v0, v1, v2, v3, v4, v5, v6, v7);
    }
#endif
};

/// Vectorized BF16 2-element input loader (`vec<bfloat, 2>` = 4 B) for `RR = 2` (`H = 64` or `H = 0`).
struct QuantBf16Vec2Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_x[(size_t)ctx.row_idx * (size_t)ctx.row_len + (size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load2(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        size_t col_off,
        thread float& v0,
        thread float& v1
    ) {
        const device bfloat* x = reinterpret_cast<const device bfloat*>(b.qs__op_x);
        const metal::vec<bfloat, 2> xv = *reinterpret_cast<const device metal::vec<bfloat, 2>*>(x + row_off + col_off);
        v0 = float(xv[0]);
        v1 = float(xv[1]);
    }
#endif
};

/// Vectorized FP16 2-element input loader (`half2` = 4 B) for `RR = 2` (`H = 64`).
struct QuantF16Vec2Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_f16_to_f32(ctx.qs__op_x[(size_t)ctx.row_idx * (size_t)ctx.row_len + (size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load2(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        size_t col_off,
        thread float& v0,
        thread float& v1
    ) {
        const device half* x = reinterpret_cast<const device half*>(b.qs__op_x);
        const half2 xv = *reinterpret_cast<const device half2*>(x + row_off + col_off);
        v0 = float(xv[0]);
        v1 = float(xv[1]);
    }
#endif
};

/// Vectorized FP32 2-element input loader (`float2` = 8 B) for `RR = 2` (`H = 64` or `H = 0`).
struct QuantF32Vec2Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x[(size_t)ctx.row_idx * (size_t)ctx.row_len + (size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load2(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        size_t col_off,
        thread float& v0,
        thread float& v1
    ) {
        const device float* x = reinterpret_cast<const device float*>(b.qs__op_x);
        const float2 xv = *reinterpret_cast<const device float2*>(x + row_off + col_off);
        v0 = xv.x;
        v1 = xv.y;
    }
#endif
};

// ── Rotation Output Stores (`Hint8RotCore`) ──

/// Vectorized BF16 store writing 8 or 2 BF16 elements to `qs__op_x_rot`.
struct RotOutBf16Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_x_rot[(size_t)ctx.row_idx * (size_t)ctx.row_len + (size_t)ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store8(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        size_t col_off,
        float v0, float v1, float v2, float v3,
        float v4, float v5, float v6, float v7
    ) {
        device bfloat* out = reinterpret_cast<device bfloat*>(b.qs__op_x_rot) + row_off + col_off;
        *reinterpret_cast<device metal::vec<bfloat, 2>*>(out + 0u) = metal::vec<bfloat, 2>(bfloat(v0), bfloat(v1));
        *reinterpret_cast<device metal::vec<bfloat, 2>*>(out + 2u) = metal::vec<bfloat, 2>(bfloat(v2), bfloat(v3));
        *reinterpret_cast<device metal::vec<bfloat, 2>*>(out + 4u) = metal::vec<bfloat, 2>(bfloat(v4), bfloat(v5));
        *reinterpret_cast<device metal::vec<bfloat, 2>*>(out + 6u) = metal::vec<bfloat, 2>(bfloat(v6), bfloat(v7));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store2(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        size_t col_off,
        float v0,
        float v1
    ) {
        device bfloat* out = reinterpret_cast<device bfloat*>(b.qs__op_x_rot) + row_off + col_off;
        *reinterpret_cast<device metal::vec<bfloat, 2>*>(out) = metal::vec<bfloat, 2>(bfloat(v0), bfloat(v1));
    }
#endif
};

/// Vectorized FP16 store writing 8 or 2 FP16 elements to `qs__op_x_rot`.
struct RotOutF16Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(float v, QS_CONST_REF(CtxT) ctx) {
#if defined(__METAL_VERSION__)
        qs_f16 out;
        out.bits = as_type<ushort>(half(v));
        ctx.qs__op_x_rot[(size_t)ctx.row_idx * (size_t)ctx.row_len + (size_t)ctx.col_idx] = out;
        return out;
#else
        (void)v;
        qs_f16 out = {};
        ctx.qs__op_x_rot[(size_t)ctx.row_idx * (size_t)ctx.row_len + (size_t)ctx.col_idx] = out;
        return out;
#endif
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store8(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        size_t col_off,
        float v0, float v1, float v2, float v3,
        float v4, float v5, float v6, float v7
    ) {
        device half* out = reinterpret_cast<device half*>(b.qs__op_x_rot) + row_off + col_off;
        *reinterpret_cast<device half4*>(out + 0u) = half4(half(v0), half(v1), half(v2), half(v3));
        *reinterpret_cast<device half4*>(out + 4u) = half4(half(v4), half(v5), half(v6), half(v7));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store2(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        size_t col_off,
        float v0,
        float v1
    ) {
        device half* out = reinterpret_cast<device half*>(b.qs__op_x_rot) + row_off + col_off;
        *reinterpret_cast<device half2*>(out) = half2(half(v0), half(v1));
    }
#endif
};

/// Vectorized FP32 store writing 8 or 2 FP32 elements to `qs__op_x_rot`.
struct RotOutF32Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE void apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_x_rot[(size_t)ctx.row_idx * (size_t)ctx.row_len + (size_t)ctx.col_idx] = v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store8(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        size_t col_off,
        float v0, float v1, float v2, float v3,
        float v4, float v5, float v6, float v7
    ) {
        device float* out = reinterpret_cast<device float*>(b.qs__op_x_rot);
        *reinterpret_cast<device float4*>(out + row_off + col_off) = float4(v0, v1, v2, v3);
        *reinterpret_cast<device float4*>(out + row_off + col_off + 4u) = float4(v4, v5, v6, v7);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store2(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        size_t col_off,
        float v0,
        float v1
    ) {
        device float* out = reinterpret_cast<device float*>(b.qs__op_x_rot);
        *reinterpret_cast<device float2*>(out + row_off + col_off) = float2(v0, v1);
    }
#endif
};

// ── Quantization Output Stores ──

/// Symmetric int8 quantization store with block-major scales `s [K / 256, M]` (`q [M, K]` int8).
/// `kRotKind`: `0` = no `x_rot`, `1` = BF16 `x_rot`, `2` = FP32 `x_rot`.
template <int kRotKind>
struct QuantBlockMajorStoreBase {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool is_row_major_scales = false;
    QS_STATIC_CONSTEXPR bool kEmitRot = (kRotKind != 0);

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE void apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_q[(size_t)ctx.row_idx * (size_t)ctx.row_len + (size_t)ctx.col_idx] = (qs_i8)v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_rot8(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        size_t col_off,
        float v0, float v1, float v2, float v3,
        float v4, float v5, float v6, float v7
    ) {
        if constexpr (kRotKind == 1) {
            const metal::vec<bfloat, 4> r0 = metal::vec<bfloat, 4>(bfloat(v0), bfloat(v1), bfloat(v2), bfloat(v3));
            const metal::vec<bfloat, 4> r1 = metal::vec<bfloat, 4>(bfloat(v4), bfloat(v5), bfloat(v6), bfloat(v7));
            device bfloat* xr = reinterpret_cast<device bfloat*>(b.qs__op_x_rot);
            *reinterpret_cast<device uint4*>(xr + row_off + col_off) =
                uint4(as_type<uint2>(r0), as_type<uint2>(r1));
        } else if constexpr (kRotKind == 2) {
            RotOutF32Store::store8(b, row_off, col_off, v0, v1, v2, v3, v4, v5, v6, v7);
        } else {
            (void)b; (void)row_off; (void)col_off; (void)v0; (void)v1; (void)v2; (void)v3; (void)v4; (void)v5; (void)v6; (void)v7;
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_q8(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        size_t col_off,
        float inv,
        float v0, float v1, float v2, float v3,
        float v4, float v5, float v6, float v7
    ) {
        device int8_t* q = reinterpret_cast<device int8_t*>(b.qs__op_q);
        *reinterpret_cast<device uint2*>(q + row_off + col_off) =
            ::qs_fwht::pack_q8_u2(inv, v0, v1, v2, v3, v4, v5, v6, v7);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_scale(
        QS_CONST_REF(Bindings) b,
        uint seg,
        uint m,
        uint m_rows,
        uint n_blocks,
        float sv
    ) {
        (void)n_blocks;
        b.qs__op_s[(size_t)seg * (size_t)m_rows + (size_t)m] = sv;
    }
#endif
};

#define QS_DEFINE_QUANT_BM_STORE(NAME, ROT_KIND) \
struct NAME { \
    using Impl = QuantBlockMajorStoreBase<(ROT_KIND)>; \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = Impl::is_direct_tensor; \
    QS_STATIC_CONSTEXPR bool is_row_major_scales = Impl::is_row_major_scales; \
    QS_STATIC_CONSTEXPR bool kEmitRot = Impl::kEmitRot; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE void apply(float v, QS_CONST_REF(CtxT) ctx) { Impl::apply(v, ctx); } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE void store_rot8(QS_CONST_REF(Bindings) b, size_t ro, size_t co, float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7) { Impl::store_rot8(b, ro, co, v0, v1, v2, v3, v4, v5, v6, v7); } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE void store_q8(QS_CONST_REF(Bindings) b, size_t ro, size_t co, float inv, float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7) { Impl::store_q8(b, ro, co, inv, v0, v1, v2, v3, v4, v5, v6, v7); } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE void store_scale(QS_CONST_REF(Bindings) b, uint seg, uint m, uint m_rows, uint n_blocks, float sv) { Impl::store_scale(b, seg, m, m_rows, n_blocks, sv); } \
}

QS_DEFINE_QUANT_BM_STORE(QuantBlockMajorStore, 0);
QS_DEFINE_QUANT_BM_STORE(QuantBlockMajorRotBf16Store, 1);
QS_DEFINE_QUANT_BM_STORE(QuantBlockMajorRotF32Store, 2);
#undef QS_DEFINE_QUANT_BM_STORE

/// Symmetric int8 quantization store with row-major scales `s [M, K / 256]` (`q [M, K]` int8).
struct QuantRowMajorStore {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool is_row_major_scales = true;
    QS_STATIC_CONSTEXPR bool kEmitRot = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE void apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_q[(size_t)ctx.row_idx * (size_t)ctx.row_len + (size_t)ctx.col_idx] = (qs_i8)v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_rot8(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        size_t col_off,
        float v0, float v1, float v2, float v3,
        float v4, float v5, float v6, float v7
    ) { (void)b; (void)row_off; (void)col_off; (void)v0; (void)v1; (void)v2; (void)v3; (void)v4; (void)v5; (void)v6; (void)v7; }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_q8(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        size_t col_off,
        float inv,
        float v0, float v1, float v2, float v3,
        float v4, float v5, float v6, float v7
    ) {
        QuantBlockMajorStore::store_q8(b, row_off, col_off, inv, v0, v1, v2, v3, v4, v5, v6, v7);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_scale(
        QS_CONST_REF(Bindings) b,
        uint seg,
        uint m,
        uint m_rows,
        uint n_blocks,
        float sv
    ) {
        (void)m_rows;
        b.qs__op_s[(size_t)m * (size_t)n_blocks + (size_t)seg] = sv;
    }
#endif
};

/// Row-scaled (`s [M]`) symmetric int8 store for `QuantRowRfCore`.
/// `kMaxNsgV`: `8` (`w8a8_quant` `B=0`) or `16` (`SmallMRf`).
/// `kRotKind`: `0` = no `x_rot`, `1` = BF16 `x_rot`, `2` = FP32 `x_rot`.
template <qs_u32 kMaxNsgV, bool kDynNsgV, int kRotKind>
struct QuantRowRfStoreBase {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool kEmitRot = (kRotKind != 0);
    enum : qs_u32 { kMaxNsg = kMaxNsgV };
    QS_STATIC_CONSTEXPR bool kDynamicNsg = kDynNsgV;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE void apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_q[(size_t)ctx.row_idx * (size_t)ctx.row_len + (size_t)ctx.col_idx] = (qs_i8)v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_rot8(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        size_t col_off,
        float v0, float v1, float v2, float v3,
        float v4, float v5, float v6, float v7
    ) {
        QuantBlockMajorStoreBase<kRotKind>::store_rot8(b, row_off, col_off, v0, v1, v2, v3, v4, v5, v6, v7);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_rot2(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        size_t col_off,
        float v0,
        float v1
    ) {
        static_assert(!kEmitRot, "QuantRowRfStoreBase::store_rot2 cannot emit rotation at RR == 2");
        (void)b; (void)row_off; (void)col_off; (void)v0; (void)v1;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_q8(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        size_t col_off,
        float inv,
        float v0, float v1, float v2, float v3,
        float v4, float v5, float v6, float v7
    ) {
        QuantBlockMajorStore::store_q8(b, row_off, col_off, inv, v0, v1, v2, v3, v4, v5, v6, v7);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_q2(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        size_t col_off,
        float inv,
        float v0,
        float v1
    ) {
        device int8_t* q = reinterpret_cast<device int8_t*>(b.qs__op_q);
        q[row_off + col_off + 0u] = ::qs_fwht::pack_q8_elem(v0, inv);
        q[row_off + col_off + 1u] = ::qs_fwht::pack_q8_elem(v1, inv);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_row_scale(
        QS_CONST_REF(Bindings) b,
        uint m,
        float sv
    ) {
        b.qs__op_s[(size_t)m] = sv;
    }
#endif
};

#define QS_DEFINE_QUANT_RF_STORE(NAME, MAX_NSG, DYN_NSG, ROT_KIND) \
struct NAME { \
    using Impl = QuantRowRfStoreBase<(MAX_NSG), (DYN_NSG), (ROT_KIND)>; \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = Impl::is_direct_tensor; \
    QS_STATIC_CONSTEXPR bool kEmitRot = Impl::kEmitRot; \
    enum : qs_u32 { kMaxNsg = Impl::kMaxNsg }; \
    QS_STATIC_CONSTEXPR bool kDynamicNsg = Impl::kDynamicNsg; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE void apply(float v, QS_CONST_REF(CtxT) ctx) { Impl::apply(v, ctx); } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE void store_rot8(QS_CONST_REF(Bindings) b, size_t ro, size_t co, float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7) { Impl::store_rot8(b, ro, co, v0, v1, v2, v3, v4, v5, v6, v7); } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE void store_rot2(QS_CONST_REF(Bindings) b, size_t ro, size_t co, float v0, float v1) { Impl::store_rot2(b, ro, co, v0, v1); } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE void store_q8(QS_CONST_REF(Bindings) b, size_t ro, size_t co, float inv, float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7) { Impl::store_q8(b, ro, co, inv, v0, v1, v2, v3, v4, v5, v6, v7); } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE void store_q2(QS_CONST_REF(Bindings) b, size_t ro, size_t co, float inv, float v0, float v1) { Impl::store_q2(b, ro, co, inv, v0, v1); } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE void store_row_scale(QS_CONST_REF(Bindings) b, uint m, float sv) { Impl::store_row_scale(b, m, sv); } \
}

QS_DEFINE_QUANT_RF_STORE(QuantRowRfStore, 8u, false, 0);
QS_DEFINE_QUANT_RF_STORE(QuantRowRfRotBf16Store, 8u, false, 1);
QS_DEFINE_QUANT_RF_STORE(QuantRowRfRotF32Store, 8u, false, 2);
QS_DEFINE_QUANT_RF_STORE(QuantSmallMRfStore, 16u, true, 0);
#undef QS_DEFINE_QUANT_RF_STORE

} // namespace qs_hooks

#endif // QS_QUANT_H256_HOOKS_QKH_HPP
