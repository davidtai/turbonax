// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 H=256 FWHT Rotation & Block-256 Symmetric Int8 Quantization Hooks.
//
// Zero threadgroup memory (`smem_bytes() == 0`), zero barriers, zero stack allocas (8 scalar SSA
// registers `v0..v7` per lane), 16-byte `uint4` loads/stores, 8-byte `uint2` int8 stores, and
// single-word constant-LUT `tnx_sign_mask8_lut` with compile-time `K` per graph (`K in {512, 1024, 2048}`):
//   - Zero 64-bit SplitMix64 fallback codegen
//   - Zero 64-bit runtime row-stride multiplies (`(size_t)m * kDim` compiles to a single shift)
//   - Branchless IEEE-754 sign-bit XOR for sign flips
//
// Swappable KGDAG slots shared across all 5 cores with zero butterfly duplication:
//   - `.in`          (`QuantBf16Vec8Loader`): 16-byte `uint4` load of 8 BF16 elements
//   - `.in.epilogue` (`QuantFwht256K512Hook` / `QuantFwht256K1024Hook` / `QuantFwht256K2048Hook`):
//                     compile-time `kDim` + SplitMix64 constant LUT + 256-point radix-2 FWHT
//   - `.store`       (`RotOutBf16Store` / `RotOutF16Store` / `RotOutF32Store` /
//                     `QuantBlockMajorStore` / `QuantRowMajorStore`)

#ifndef QS_QUANT_H256_HOOKS_QKH_HPP
#define QS_QUANT_H256_HOOKS_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>

// Fail-closed Metal function constants for Package E general quant & RF small-M cores.
// Served H=256 graphs do not reference these constants and continue compiling with FnConstants.none.
constant int  tnx_fc_q_k    [[function_constant(0)]];
constant int  tnx_fc_q_nsg  [[function_constant(1)]];
constant int  tnx_fc_q_h    [[function_constant(2)]];
constant int  tnx_fc_q_b    [[function_constant(3)]];
constant uint tnx_fc_q_invb [[function_constant(4)]];
constant int  tnx_fc_q_fast [[function_constant(5)]];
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
        kHBlk = 256u,
    };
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
        v0 = as_type<float>(as_type<uint>(v0) ^ ((mask8 & 1u) << 31u));
        v1 = as_type<float>(as_type<uint>(v1) ^ (((mask8 >> 1u) & 1u) << 31u));
        v2 = as_type<float>(as_type<uint>(v2) ^ (((mask8 >> 2u) & 1u) << 31u));
        v3 = as_type<float>(as_type<uint>(v3) ^ (((mask8 >> 3u) & 1u) << 31u));
        v4 = as_type<float>(as_type<uint>(v4) ^ (((mask8 >> 4u) & 1u) << 31u));
        v5 = as_type<float>(as_type<uint>(v5) ^ (((mask8 >> 5u) & 1u) << 31u));
        v6 = as_type<float>(as_type<uint>(v6) ^ (((mask8 >> 6u) & 1u) << 31u));
        v7 = as_type<float>(as_type<uint>(v7) ^ (((mask8 >> 7u) & 1u) << 31u));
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
        // Radix-2 FWHT-256: 3 local stages (bit = 1, 2, 4)
        {
            const float t0 = v0 + v1; const float t1 = v0 - v1;
            const float t2 = v2 + v3; const float t3 = v2 - v3;
            const float t4 = v4 + v5; const float t5 = v4 - v5;
            const float t6 = v6 + v7; const float t7 = v6 - v7;
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
            v4 = t4; v5 = t5; v6 = t6; v7 = t7;
        }
        {
            const float t0 = v0 + v2; const float t2 = v0 - v2;
            const float t1 = v1 + v3; const float t3 = v1 - v3;
            const float t4 = v4 + v6; const float t6 = v4 - v6;
            const float t5 = v5 + v7; const float t7 = v5 - v7;
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
            v4 = t4; v5 = t5; v6 = t6; v7 = t7;
        }
        {
            const float t0 = v0 + v4; const float t4 = v0 - v4;
            const float t1 = v1 + v5; const float t5 = v1 - v5;
            const float t2 = v2 + v6; const float t6 = v2 - v6;
            const float t3 = v3 + v7; const float t7 = v3 - v7;
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
            v4 = t4; v5 = t5; v6 = t6; v7 = t7;
        }

        // 5 simdgroup shuffle stages (lb = 1, 2, 4, 8, 16)
        auto shuf_stage = [&](ushort lb) __attribute__((always_inline)) {
            const bool hi = (lane & (qs_u32)lb) != 0u;
            const float o0 = metal::simd_shuffle_xor(v0, lb); v0 = hi ? (o0 - v0) : (v0 + o0);
            const float o1 = metal::simd_shuffle_xor(v1, lb); v1 = hi ? (o1 - v1) : (v1 + o1);
            const float o2 = metal::simd_shuffle_xor(v2, lb); v2 = hi ? (o2 - v2) : (v2 + o2);
            const float o3 = metal::simd_shuffle_xor(v3, lb); v3 = hi ? (o3 - v3) : (v3 + o3);
            const float o4 = metal::simd_shuffle_xor(v4, lb); v4 = hi ? (o4 - v4) : (v4 + o4);
            const float o5 = metal::simd_shuffle_xor(v5, lb); v5 = hi ? (o5 - v5) : (v5 + o5);
            const float o6 = metal::simd_shuffle_xor(v6, lb); v6 = hi ? (o6 - v6) : (v6 + o6);
            const float o7 = metal::simd_shuffle_xor(v7, lb); v7 = hi ? (o7 - v7) : (v7 + o7);
        };
        shuf_stage(1u);
        shuf_stage(2u);
        shuf_stage(4u);
        shuf_stage(8u);
        shuf_stage(16u);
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
        const float inv_s256 = as_type<float>(0x3D800000u);
        v0 *= inv_s256;
        v1 *= inv_s256;
        v2 *= inv_s256;
        v3 *= inv_s256;
        v4 *= inv_s256;
        v5 *= inv_s256;
        v6 *= inv_s256;
        v7 *= inv_s256;
    }
#endif
};

#define QS_DEFINE_QUANT_FWHT_HOOK(NAME, K_VAL) \
struct NAME { \
    using Impl = QuantFwht256FixedKHook<(K_VAL)>; \
    enum : qs_u32 { \
        kDim = Impl::kDim, \
        kNumBlocks = Impl::kNumBlocks, \
        kHBlk = 256u, \
    }; \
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
        kHBlk = 256u,
    };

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

/// Vectorized BF16 input loader (`uint4` = 8 BF16 elements = 16 B) reading from `qs__op_x`.
struct QuantBf16Vec8Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_x[(size_t)ctx.row_idx * (size_t)ctx.row_len + (size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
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

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadN(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        size_t col_off,
        qs_u32 rr,
        thread float& v0,
        thread float& v1,
        thread float& v2,
        thread float& v3
    ) {
        const device bfloat* x = reinterpret_cast<const device bfloat*>(b.qs__op_x) + row_off + col_off;
        v0 = float(x[0]);
        v1 = float(x[1]);
        if (rr >= 4u) {
            v2 = float(x[2]);
            v3 = float(x[3]);
        }
    }
#endif
};

/// Vectorized BF16 store writing 8 BF16 elements to `qs__op_x_rot`.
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
        float v0,
        float v1,
        float v2,
        float v3,
        float v4,
        float v5,
        float v6,
        float v7
    ) {
        device bfloat* out = reinterpret_cast<device bfloat*>(b.qs__op_x_rot) + row_off + col_off;
        *reinterpret_cast<device metal::vec<bfloat, 2>*>(out + 0u) = metal::vec<bfloat, 2>(bfloat(v0), bfloat(v1));
        *reinterpret_cast<device metal::vec<bfloat, 2>*>(out + 2u) = metal::vec<bfloat, 2>(bfloat(v2), bfloat(v3));
        *reinterpret_cast<device metal::vec<bfloat, 2>*>(out + 4u) = metal::vec<bfloat, 2>(bfloat(v4), bfloat(v5));
        *reinterpret_cast<device metal::vec<bfloat, 2>*>(out + 6u) = metal::vec<bfloat, 2>(bfloat(v6), bfloat(v7));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeN(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        size_t col_off,
        qs_u32 rr,
        float v0,
        float v1,
        float v2,
        float v3
    ) {
        device bfloat* out = reinterpret_cast<device bfloat*>(b.qs__op_x_rot) + row_off + col_off;
        *reinterpret_cast<device metal::vec<bfloat, 2>*>(out + 0u) = metal::vec<bfloat, 2>(bfloat(v0), bfloat(v1));
        if (rr >= 4u) {
            *reinterpret_cast<device metal::vec<bfloat, 2>*>(out + 2u) = metal::vec<bfloat, 2>(bfloat(v2), bfloat(v3));
        }
    }
#endif
};

/// Vectorized FP16 store writing 8 FP16 elements to `qs__op_x_rot`.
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
        float v0,
        float v1,
        float v2,
        float v3,
        float v4,
        float v5,
        float v6,
        float v7
    ) {
        device half* out = reinterpret_cast<device half*>(b.qs__op_x_rot) + row_off + col_off;
        *reinterpret_cast<device half4*>(out + 0u) = half4(half(v0), half(v1), half(v2), half(v3));
        *reinterpret_cast<device half4*>(out + 4u) = half4(half(v4), half(v5), half(v6), half(v7));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeN(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        size_t col_off,
        qs_u32 rr,
        float v0,
        float v1,
        float v2,
        float v3
    ) {
        device half* out = reinterpret_cast<device half*>(b.qs__op_x_rot) + row_off + col_off;
        *reinterpret_cast<device half2*>(out + 0u) = half2(half(v0), half(v1));
        if (rr >= 4u) {
            *reinterpret_cast<device half2*>(out + 2u) = half2(half(v2), half(v3));
        }
    }
#endif
};

/// Vectorized FP32 store (two `float4` = 8 FP32 elements = 32 B) writing to `qs__op_x_rot`.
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
        float v0,
        float v1,
        float v2,
        float v3,
        float v4,
        float v5,
        float v6,
        float v7
    ) {
        device float* out = reinterpret_cast<device float*>(b.qs__op_x_rot);
        *reinterpret_cast<device float4*>(out + row_off + col_off) = float4(v0, v1, v2, v3);
        *reinterpret_cast<device float4*>(out + row_off + col_off + 4u) = float4(v4, v5, v6, v7);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeN(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        size_t col_off,
        qs_u32 rr,
        float v0,
        float v1,
        float v2,
        float v3
    ) {
        device float* out = reinterpret_cast<device float*>(b.qs__op_x_rot) + row_off + col_off;
        *reinterpret_cast<device float2*>(out + 0u) = float2(v0, v1);
        if (rr >= 4u) {
            *reinterpret_cast<device float2*>(out + 2u) = float2(v2, v3);
        }
    }
#endif
};

/// Symmetric int8 quantization store with block-major scales `s [K / 256, M]` (`q [M, K]` int8).
struct QuantBlockMajorStore {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool is_row_major_scales = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE void apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_q[(size_t)ctx.row_idx * (size_t)ctx.row_len + (size_t)ctx.col_idx] = (qs_i8)v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_q8(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        size_t col_off,
        float inv,
        float v0,
        float v1,
        float v2,
        float v3,
        float v4,
        float v5,
        float v6,
        float v7
    ) {
        const char4 q0(
            char(metal::clamp(metal::rint(v0 * inv), -127.0f, 127.0f)),
            char(metal::clamp(metal::rint(v1 * inv), -127.0f, 127.0f)),
            char(metal::clamp(metal::rint(v2 * inv), -127.0f, 127.0f)),
            char(metal::clamp(metal::rint(v3 * inv), -127.0f, 127.0f))
        );
        const char4 q1(
            char(metal::clamp(metal::rint(v4 * inv), -127.0f, 127.0f)),
            char(metal::clamp(metal::rint(v5 * inv), -127.0f, 127.0f)),
            char(metal::clamp(metal::rint(v6 * inv), -127.0f, 127.0f)),
            char(metal::clamp(metal::rint(v7 * inv), -127.0f, 127.0f))
        );
        device int8_t* q = reinterpret_cast<device int8_t*>(b.qs__op_q);
        *reinterpret_cast<device uint2*>(q + row_off + col_off) =
            uint2(as_type<uint>(q0), as_type<uint>(q1));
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

/// Symmetric int8 quantization store with row-major scales `s [M, K / 256]` (`q [M, K]` int8).
struct QuantRowMajorStore {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool is_row_major_scales = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE void apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_q[(size_t)ctx.row_idx * (size_t)ctx.row_len + (size_t)ctx.col_idx] = (qs_i8)v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_q8(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        size_t col_off,
        float inv,
        float v0,
        float v1,
        float v2,
        float v3,
        float v4,
        float v5,
        float v6,
        float v7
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

// ── Package E Extended Quant/Rot Hooks (zero butterfly duplication) ──────────

/// Generalized FWHT hook for H_BLK in {64, 128} (`Hint8RotCore` STEP 1).
template <qs_u32 H_BLK, qs_u32 INVB_BITS>
struct QuantFwhtSmallHHook {
    enum : qs_u32 {
        kDim = 0u,
        kNumBlocks = 0u,
        kHBlk = H_BLK,
        kRR = H_BLK / 32u,
        kInvbBits = INVB_BITS,
    };

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        return v * tnx_splitmix_sign((size_t)ctx.col_idx);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE void apply_sign_n(
        uint col_off,
        thread float& v0, thread float& v1, thread float& v2, thread float& v3
    ) {
        const uint mask8 = tnx_sign_mask8((size_t)col_off);
        v0 = as_type<float>(as_type<uint>(v0) ^ ((mask8 & 1u) << 31u));
        v1 = as_type<float>(as_type<uint>(v1) ^ (((mask8 >> 1u) & 1u) << 31u));
        if constexpr (kRR >= 4u) {
            v2 = as_type<float>(as_type<uint>(v2) ^ (((mask8 >> 2u) & 1u) << 31u));
            v3 = as_type<float>(as_type<uint>(v3) ^ (((mask8 >> 3u) & 1u) << 31u));
        }
    }

    static QS_DEVICE QS_FORCEINLINE void fwht_scaled_n(
        thread float& v0, thread float& v1, thread float& v2, thread float& v3,
        qs_u32 lane
    ) {
        // Local butterfly stages
        {
            const float t0 = v0 + v1; const float t1 = v0 - v1;
            v0 = t0; v1 = t1;
            if constexpr (kRR >= 4u) {
                const float t2 = v2 + v3; const float t3 = v2 - v3;
                v2 = t2; v3 = t3;
            }
        }
        if constexpr (kRR >= 4u) {
            const float t0 = v0 + v2; const float t2 = v0 - v2;
            const float t1 = v1 + v3; const float t3 = v1 - v3;
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
        }
        // 5 simdgroup shuffle stages (H_BLK = RR * 32)
        auto shuf = [&](ushort lb) __attribute__((always_inline)) {
            const bool hi = (lane & (qs_u32)lb) != 0u;
            const float o0 = metal::simd_shuffle_xor(v0, lb); v0 = hi ? (o0 - v0) : (v0 + o0);
            const float o1 = metal::simd_shuffle_xor(v1, lb); v1 = hi ? (o1 - v1) : (v1 + o1);
            if constexpr (kRR >= 4u) {
                const float o2 = metal::simd_shuffle_xor(v2, lb); v2 = hi ? (o2 - v2) : (v2 + o2);
                const float o3 = metal::simd_shuffle_xor(v3, lb); v3 = hi ? (o3 - v3) : (v3 + o3);
            }
        };
        shuf(1u); shuf(2u); shuf(4u); shuf(8u); shuf(16u);
        const float c = as_type<float>(INVB_BITS);
        v0 *= c; v1 *= c;
        if constexpr (kRR >= 4u) { v2 *= c; v3 *= c; }
    }
#endif
};

struct QuantFwhtH64Hook {
    using Impl = QuantFwhtSmallHHook<64u, 0x3E000000u>; // 1/sqrt(64) = 0.125f
    enum : qs_u32 { kDim = 0u, kNumBlocks = 0u, kHBlk = 64u, kRR = 2u };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) { return Impl::apply(v, ctx); }
};
struct QuantFwhtH128Hook {
    using Impl = QuantFwhtSmallHHook<128u, 0x3DB504F3u>; // f32 nearest 1/sqrt(128)
    enum : qs_u32 { kDim = 0u, kNumBlocks = 0u, kHBlk = 128u, kRR = 4u };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) { return Impl::apply(v, ctx); }
};

/// Vectorized FP16 input loader (`uint4` = 8 FP16 elements) reading from `qs__op_x`.
struct QuantF16Vec8Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
#if defined(__METAL_VERSION__)
        return float(reinterpret_cast<const device half*>(ctx.qs__op_x)[(size_t)ctx.row_idx * (size_t)ctx.row_len + (size_t)ctx.col_idx]);
#else
        (void)ctx; return 0.0f;
#endif
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load8(
        QS_CONST_REF(Bindings) b, size_t row_off, size_t col_off,
        thread float& v0, thread float& v1, thread float& v2, thread float& v3,
        thread float& v4, thread float& v5, thread float& v6, thread float& v7
    ) {
        const device half* x = reinterpret_cast<const device half*>(b.qs__op_x);
        const uint4 raw = *reinterpret_cast<const device uint4*>(x + row_off + col_off);
        const half4 x0 = as_type<half4>(raw.xy);
        const half4 x1 = as_type<half4>(raw.zw);
        v0 = float(x0[0]); v1 = float(x0[1]); v2 = float(x0[2]); v3 = float(x0[3]);
        v4 = float(x1[0]); v5 = float(x1[1]); v6 = float(x1[2]); v7 = float(x1[3]);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadN(
        QS_CONST_REF(Bindings) b, size_t row_off, size_t col_off, qs_u32 rr,
        thread float& v0, thread float& v1, thread float& v2, thread float& v3
    ) {
        const device half* x = reinterpret_cast<const device half*>(b.qs__op_x) + row_off + col_off;
        v0 = float(x[0]); v1 = float(x[1]);
        if (rr >= 4u) { v2 = float(x[2]); v3 = float(x[3]); }
    }
#endif
};

/// Vectorized FP32 input loader (two `float4` = 8 FP32 elements) reading from `qs__op_x`.
struct QuantF32Vec8Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x[(size_t)ctx.row_idx * (size_t)ctx.row_len + (size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load8(
        QS_CONST_REF(Bindings) b, size_t row_off, size_t col_off,
        thread float& v0, thread float& v1, thread float& v2, thread float& v3,
        thread float& v4, thread float& v5, thread float& v6, thread float& v7
    ) {
        const device float* x = reinterpret_cast<const device float*>(b.qs__op_x) + row_off + col_off;
        const float4 x0 = *reinterpret_cast<const device float4*>(x);
        const float4 x1 = *reinterpret_cast<const device float4*>(x + 4u);
        v0 = x0[0]; v1 = x0[1]; v2 = x0[2]; v3 = x0[3];
        v4 = x1[0]; v5 = x1[1]; v6 = x1[2]; v7 = x1[3];
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadN(
        QS_CONST_REF(Bindings) b, size_t row_off, size_t col_off, qs_u32 rr,
        thread float& v0, thread float& v1, thread float& v2, thread float& v3
    ) {
        const device float* x = reinterpret_cast<const device float*>(b.qs__op_x) + row_off + col_off;
        v0 = x[0]; v1 = x[1];
        if (rr >= 4u) { v2 = x[2]; v3 = x[3]; }
    }
#endif
};

/// General `w8a8_quant` loader hook (`kInF32`, `kRR in {1, 2, 4, 8}`).
template <bool kInF32, int kRRVal>
struct QuantGenLoaderImpl {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool in_f32 = kInF32;
    QS_STATIC_CONSTEXPR int kRR = kRRVal;
    QS_STATIC_CONSTEXPR int kSG = kRRVal * 32;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        if constexpr (kInF32) return ctx.qs__op_x[(size_t)ctx.col_idx];
        else return qs_bf16_to_f32(ctx.qs__op_x[(size_t)ctx.col_idx]);
    }
};

struct QuantGenBf16Rr1Loader { using Impl = QuantGenLoaderImpl<false, 1>; };
struct QuantGenBf16Rr2Loader { using Impl = QuantGenLoaderImpl<false, 2>; };
struct QuantGenBf16Rr4Loader { using Impl = QuantGenLoaderImpl<false, 4>; };
struct QuantGenBf16Rr8Loader { using Impl = QuantGenLoaderImpl<false, 8>; };
struct QuantGenF32Rr1Loader { using Impl = QuantGenLoaderImpl<true, 1>; };
struct QuantGenF32Rr2Loader { using Impl = QuantGenLoaderImpl<true, 2>; };
struct QuantGenF32Rr4Loader { using Impl = QuantGenLoaderImpl<true, 4>; };
struct QuantGenF32Rr8Loader { using Impl = QuantGenLoaderImpl<true, 8>; };

/// General `w8a8_quant` store hook (`kRotKind`: 0=none, 1=bf16, 2=f32).
template <int kRotKind>
struct QuantGenStoreImpl {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR int rot_kind = kRotKind;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE void apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_q[(size_t)ctx.col_idx] = (qs_i8)v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <int RR, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_rot(
        QS_CONST_REF(Bindings) b, size_t row_off, size_t col_off,
        float v0, float v1, float v2, float v3,
        float v4, float v5, float v6, float v7
    ) {
        if constexpr (kRotKind == 0) {
            (void)b; (void)row_off; (void)col_off;
            (void)v0; (void)v1; (void)v2; (void)v3;
            (void)v4; (void)v5; (void)v6; (void)v7;
        } else if constexpr (kRotKind == 1) {
            device bfloat* out = reinterpret_cast<device bfloat*>(b.qs__op_x_rot) + row_off + col_off;
            if constexpr (RR == 8) {
                const metal::vec<bfloat, 4> r0 = metal::vec<bfloat, 4>(bfloat(v0), bfloat(v1), bfloat(v2), bfloat(v3));
                const metal::vec<bfloat, 4> r1 = metal::vec<bfloat, 4>(bfloat(v4), bfloat(v5), bfloat(v6), bfloat(v7));
                *reinterpret_cast<device uint4*>(out) = uint4(as_type<uint2>(r0), as_type<uint2>(r1));
            } else {
                out[0] = bfloat(v0);
                if constexpr (RR >= 2) out[1] = bfloat(v1);
                if constexpr (RR >= 4) { out[2] = bfloat(v2); out[3] = bfloat(v3); }
            }
        } else {
            device float* out = reinterpret_cast<device float*>(b.qs__op_x_rot) + row_off + col_off;
            if constexpr (RR == 8) {
                *reinterpret_cast<device float4*>(out) = float4(v0, v1, v2, v3);
                *reinterpret_cast<device float4*>(out + 4u) = float4(v4, v5, v6, v7);
            } else {
                out[0] = v0;
                if constexpr (RR >= 2) out[1] = v1;
                if constexpr (RR >= 4) { out[2] = v2; out[3] = v3; }
            }
        }
    }
#endif
};

struct QuantGenPlainStore { using Impl = QuantGenStoreImpl<0>; };
struct QuantGenRotBf16Store { using Impl = QuantGenStoreImpl<1>; };
struct QuantGenRotF32Store { using Impl = QuantGenStoreImpl<2>; };

} // namespace qs_hooks

#endif // QS_QUANT_H256_HOOKS_QKH_HPP
