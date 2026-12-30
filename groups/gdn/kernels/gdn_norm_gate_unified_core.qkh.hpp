// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Unified GDN Norm-Gate Core (`GdnNormGateUnifiedCore`) and Store Hooks.
//
// Single KGDAG core replacing 4 separate GDN norm-gate kernels (`GdnBf16NormGateCore`,
// `GdnNormGateRotCore`, `GdnNormGateQuantCore`, `GdnNormGateQuantGenericCore`) via
// `Binding::store_t`:
//   1. `GdnOutBf16Store` (oQ4e BF16 output):
//      - Exact 0-ULP vs `GdnBf16NormGateCore` / Stock MLX 0.33.0 `rms_norm(y, norm_w) * sigmoid(z)`
//        across all 65,536 BF16 bit patterns (including NaN -> `0x7FC0`, `|z| > 90` saturation,
//        GPU DAZ/FTZ on `0xC2AF..0xC2B1` -> `0.0`).
//      - Supports strided `z_buf` (`z_off`, `z_stride`, e.g. `z_off=8192, z_stride=12288` on joined
//        `gdn_qkvz`), eliminating 30x `stridedSliceCopyBf16` + 30 barriers/chunk on oQ4e prefill!
//      - Grid: `(ceilDiv(hv, 4), m_rows, 1)`, TG: `(32, 4, 1)` (4 heads/TG, 128 threads).
//   2. `GdnOutFwht256RotStore` (HINT8/HINT4L decode & verify rotated BF16):
//      - Exact 0-ULP vs `GdnNormGateRotCore` (`RMSNorm(128) * norm_w * sigmoid(z)` -> SplitMix64 ->
//        FWHT-256 -> `x_rot [M, HV*128] bf16`).
//      - Grid: `(hv / 2, m_rows, 1)`, TG: `(32, 1, 1)` (1 SG = 2 heads = 1 FWHT-256 block).
//   3. `GdnOutFwht256QuantI8Rps1Store` / `GdnOutFwht256QuantI8Rps4Store` (HINT8/HINT4L prefill +
//      generic runtime-shape FWHT-256 + B256F INT8 quant):
//      - Exact 0-ULP vs `GdnNormGateQuantCore` (with next-row prefetch overlapping DRAM fetch with
//        FWHT shuffles) and `GdnNormGateQuantGenericCore` on all finite inputs, while propagating
//        non-finite inputs cleanly via `qs_nonfinite.h` (zero raw `max`/`clamp`/`simd_max` calls).
//      - Grid: `(hv / 2, ceilDiv(m_rows, 8 * RowsPerSg), 1)`, TG: `(256, 1, 1)` (8 SGs/TG).
//
// Zero threadgroup memory (`smem_bytes() == 0`), zero barriers, zero private stack allocas,
// zero runtime `sdiv`/`srem`. All static model dims/strides/offsets/eps specialize cleanly via
// Metal function constants (`@import("fc_pipeline")`); `m_rows` is always runtime.

#ifndef QS_GDN_NORM_GATE_UNIFIED_CORE_QKH_HPP
#define QS_GDN_NORM_GATE_UNIFIED_CORE_QKH_HPP

#include "quant/quant_decoder_hooks.qkh.hpp"

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#if !defined(TNX_GDN_DV) || !defined(TNX_GDN_FWHT_BLOCK)
#error "TNX_GDN_{DV,FWHT_BLOCK} must be defined by turbonax-fusion-gen from groups/gdn/src/graphs.zig"
#endif

static_assert(TNX_GDN_DV == 128 && TNX_GDN_FWHT_BLOCK == 256,
              "GdnNormGateUnifiedCore requires TNX_GDN_DV == 128 and TNX_GDN_FWHT_BLOCK == 256");

namespace qs_hooks {

struct GdnNormGateUnifiedLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_y_in[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadYScalar(QS_CONST_REF(Bindings) b, size_t off) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_y_in)[off]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadZScalar(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_z_buf)[off];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadNormWScalar(QS_CONST_REF(Bindings) b, uint d) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_norm_w)[d];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> loadY4(QS_CONST_REF(Bindings) b, size_t off) {
        return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(
            reinterpret_cast<const device bfloat*>(b.qs__op_y_in) + off);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> loadZ4(QS_CONST_REF(Bindings) b, size_t off) {
        return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(
            reinterpret_cast<const device bfloat*>(b.qs__op_z_buf) + off);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> loadNormW4(QS_CONST_REF(Bindings) b, uint d) {
        return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(
            reinterpret_cast<const device bfloat*>(b.qs__op_norm_w) + size_t(d));
    }

    typedef uint4 qs_u4_a8 __attribute__((aligned(8)));

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadNormW8(
        QS_CONST_REF(Bindings) b,
        uint d_base,
        thread metal::vec<bfloat, 4>& nw0,
        thread metal::vec<bfloat, 4>& nw1
    ) {
        const device bfloat* norm_w = reinterpret_cast<const device bfloat*>(b.qs__op_norm_w);
        const uint4 nwu = *reinterpret_cast<const device qs_u4_a8*>(norm_w + d_base);
        nw0 = as_type<metal::vec<bfloat, 4>>(nwu.xy);
        nw1 = as_type<metal::vec<bfloat, 4>>(nwu.zw);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadYZ8(
        QS_CONST_REF(Bindings) b,
        uint row,
        uint hv,
        uint h,
        uint z_off_base,
        uint z_stride,
        uint d_base,
        thread metal::vec<bfloat, 4>& y0,
        thread metal::vec<bfloat, 4>& y1,
        thread metal::vec<bfloat, 4>& z0,
        thread metal::vec<bfloat, 4>& z1
    ) {
        const device bfloat* y = reinterpret_cast<const device bfloat*>(b.qs__op_y_in);
        const device bfloat* z_buf = reinterpret_cast<const device bfloat*>(b.qs__op_z_buf);
        const size_t y_off = ((size_t(row) * size_t(hv) + size_t(h)) << 7u) + size_t(d_base);
        size_t z_off = y_off;
        if (z_off_base != 0u || z_stride != (hv << 7u)) {
            z_off = size_t(row) * size_t(z_stride) + size_t(z_off_base) + (size_t(h) << 7u) + size_t(d_base);
        }
        const uint4 yu = *reinterpret_cast<const device qs_u4_a8*>(y + y_off);
        y0 = as_type<metal::vec<bfloat, 4>>(yu.xy);
        y1 = as_type<metal::vec<bfloat, 4>>(yu.zw);
        const uint4 zu = *reinterpret_cast<const device qs_u4_a8*>(z_buf + z_off);
        z0 = as_type<metal::vec<bfloat, 4>>(zu.xy);
        z1 = as_type<metal::vec<bfloat, 4>>(zu.zw);
    }
#endif
};

// Mode 0: Direct BF16 gated output (oQ4e prefill & decode/verify; 0-ULP vs GdnBf16NormGateCore).
// Directly reuses Slice 1's single-owner `Bf16IdentityEpilogue`.
struct GdnOutBf16Store {
    typedef Bf16IdentityEpilogue Epilogue;
    QS_STATIC_CONSTEXPR int kMode = 0;
    QS_STATIC_CONSTEXPR int kRowsPerSg = 1;
    QS_STATIC_CONSTEXPR bool kUseFastRsqrtExp = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        return Epilogue::apply(v, ctx);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeYScalar(QS_CONST_REF(Bindings) b, size_t off, bfloat v) {
        reinterpret_cast<device bfloat*>(b.qs__op_y_out)[off] = v;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeY4(
        QS_CONST_REF(Bindings) b,
        size_t off,
        metal::vec<bfloat, 4> v
    ) {
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(
            reinterpret_cast<device bfloat*>(b.qs__op_y_out) + off) = v;
    }
#endif
};

// Mode 1: FWHT-256 rotated BF16 output (HINT8/HINT4L decode & verify; 0-ULP vs GdnNormGateRotCore).
// Directly reuses Slice 1's single-owner `Bf16IdentityEpilogue::store8` (16-byte `uint4` store).
struct GdnOutFwht256RotStore {
    typedef Fwht256RotEpilogue Epilogue;
    QS_STATIC_CONSTEXPR int kMode = 1;
    QS_STATIC_CONSTEXPR int kRowsPerSg = 1;
    QS_STATIC_CONSTEXPR bool kUseFastRsqrtExp = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_x_rot[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void storeFwhtOut8(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        uint m,
        uint m_rows,
        uint blk,
        uint hv,
        uint col_off,
        uint lane,
        float v0,
        float v1,
        float v2,
        float v3,
        float v4,
        float v5,
        float v6,
        float v7
    ) {
        (void)p;
        (void)m_rows;
        (void)blk;
        (void)lane;
        device bfloat* x_rot = reinterpret_cast<device bfloat*>(b.qs__op_x_rot);
        const size_t out_off = (size_t(m) * size_t(hv) << 7u) + size_t(col_off);
        Bf16IdentityEpilogue::store8(x_rot + out_off, v0, v1, v2, v3, v4, v5, v6, v7);
    }
#endif
};

// Mode 2: FWHT-256 + B256F symmetric INT8 quant output (HINT8/HINT4L prefill & generic;
// 0-ULP vs GdnNormGateQuantCore & GdnNormGateQuantGenericCore on all finite inputs,
// branchless NaN-propagating max-abs via `absmax8_bits<true>` + `qs_simd_absmax_f32` + `qs_floor_scale_f32`, 0 `nonfinite_lint` hits).
template <int RowsPerSg>
struct GdnOutFwht256QuantI8StoreImpl {
    static_assert(RowsPerSg >= 1 && RowsPerSg <= 8, "GdnOutFwht256QuantI8Store requires RowsPerSg in [1, 8]");
    QS_STATIC_CONSTEXPR int kMode = 2;
    QS_STATIC_CONSTEXPR int kRowsPerSg = RowsPerSg;
    QS_STATIC_CONSTEXPR bool kUseFastRsqrtExp = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const float r = (v >= 0.0f) ? (float)(int)(v + 0.5f) : (float)(int)(v - 0.5f);
        const float c = (r < -127.0f) ? -127.0f : ((r > 127.0f) ? 127.0f : r);
        const qs_i8 q = (qs_i8)(int)c;
        ctx.qs__op_xq[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx] = q;
        return q;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void storeFwhtOut8(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        uint m,
        uint m_rows,
        uint blk,
        uint hv,
        uint col_off,
        uint lane,
        float v0,
        float v1,
        float v2,
        float v3,
        float v4,
        float v5,
        float v6,
        float v7
    ) {
        // Rotated float max (`::qs_fwht::absmax8_bits<true>`): FWHT-256 adds and subtracts every
        // element in the block, so any NaN makes every element NaN (and any Inf leaves only
        // Inf/NaN), letting FP32 max take `|v|` for free while `qs_simd_absmax_f32` +
        // `qs_floor_scale_f32` preserve NaN and `+Inf` on the bits with 0 branches and 0 lint hits.
        const uint lane_bits = ::qs_fwht::absmax8_bits<true>(v0, v1, v2, v3, v4, v5, v6, v7);
        const float amax = qs_simd_absmax_f32(lane_bits);

        const float floor_s = as_type<float>(p.qs__op_floor_s_bits);
        const float raw_sv = metal::precise::divide(amax, 127.0f);
        const float sv = qs_floor_scale_f32(raw_sv, floor_s);
        const float inv = metal::precise::divide(1.0f, sv);

        device int8_t* xq = reinterpret_cast<device int8_t*>(b.qs__op_xq);
        device float* xs = reinterpret_cast<device float*>(b.qs__op_xs);
        const size_t out_off = (size_t(m) * size_t(hv) << 7u) + size_t(col_off);
        *reinterpret_cast<device uint2*>(xq + out_off) =
            ::qs_fwht::pack_q8_u2(inv, v0, v1, v2, v3, v4, v5, v6, v7);
        if (lane == 0u) {
            xs[size_t(blk) * size_t(m_rows) + size_t(m)] = sv;
        }
    }
#endif
};

struct GdnOutFwht256QuantI8Rps1Store {
    typedef GdnOutFwht256QuantI8StoreImpl<1> Impl;
    QS_STATIC_CONSTEXPR int kMode = Impl::kMode;
    QS_STATIC_CONSTEXPR int kRowsPerSg = Impl::kRowsPerSg;
    QS_STATIC_CONSTEXPR bool kUseFastRsqrtExp = Impl::kUseFastRsqrtExp;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(float v, QS_CONST_REF(CtxT) ctx) { return Impl::apply(v, ctx); }
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void storeFwhtOut8(
        QS_CONST_REF(Bindings) b, QS_PARAM_REF(Params) p,
        uint m, uint m_rows, uint blk, uint hv, uint col_off, uint lane,
        float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7
    ) {
        Impl::storeFwhtOut8(b, p, m, m_rows, blk, hv, col_off, lane, v0, v1, v2, v3, v4, v5, v6, v7);
    }
#endif
};

struct GdnOutFwht256QuantI8Rps4Store {
    typedef GdnOutFwht256QuantI8StoreImpl<4> Impl;
    QS_STATIC_CONSTEXPR int kMode = Impl::kMode;
    QS_STATIC_CONSTEXPR int kRowsPerSg = Impl::kRowsPerSg;
    QS_STATIC_CONSTEXPR bool kUseFastRsqrtExp = Impl::kUseFastRsqrtExp;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(float v, QS_CONST_REF(CtxT) ctx) { return Impl::apply(v, ctx); }
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void storeFwhtOut8(
        QS_CONST_REF(Bindings) b, QS_PARAM_REF(Params) p,
        uint m, uint m_rows, uint blk, uint hv, uint col_off, uint lane,
        float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7
    ) {
        Impl::storeFwhtOut8(b, p, m, m_rows, blk, hv, col_off, lane, v0, v1, v2, v3, v4, v5, v6, v7);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename StoreT>
struct qs_gdn_ngu_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_gdn_ngu_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

struct GdnNormGateUnifiedCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 0u;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    // Exact Stock MLX 0.33.0 `Sigmoid<bfloat>` under `.mlx_safe` (0-ULP across all 65,536 BF16 bits).
    static QS_DEVICE QS_FORCEINLINE bfloat sigmoid_bf16_exact(bfloat z_bf) {
        const ushort bits = as_type<ushort>(z_bf);
        const ushort abs_bits = bits & 0x7FFFu;
        const bool is_nan = abs_bits > 0x7F80u;
        const float g = float(z_bf);
        const float ax = float(as_type<bfloat>(abs_bits));
        const bfloat ex = bfloat(metal::precise::exp(ax));
        const bfloat den = bfloat(1.0f + float(ex));
        const bfloat sy = bfloat(metal::fast::divide(1.0f, float(den)));
        const bfloat res = (g < 0.0f) ? sy : bfloat(1.0f - float(sy));
        return is_nan ? as_type<bfloat>(ushort(0x7FC0u)) : res;
    }

    static QS_DEVICE QS_FORCEINLINE bfloat norm_gate_bf16(float yv, float inv_rms, bfloat nw_bf, bfloat zv_bf) {
        const bfloat y_scaled_bf = bfloat(yv * inv_rms);
        const bfloat y_norm_bf = bfloat(float(nw_bf) * float(y_scaled_bf));
        const bfloat sig_bf = sigmoid_bf16_exact(zv_bf);
        return bfloat(float(y_norm_bf) * float(sig_bf));
    }

    // Verbatim `GdnNormGateRotCore` / `GdnNormGateQuantCore` per-head RMSNorm(128) * norm_w *
    // sigmoid(z) with inline predicated SplitMix64 sign-flip (`smask` from LUT, zero SplitMix64
    // fallback loop, zero 23-op bitcast/shift/and/xor).
    template <bool kUseFastRsqrtExp>
    static QS_DEVICE QS_FORCEINLINE void fwht256_block_norm_gate_sign(
        metal::vec<bfloat, 4> y0,
        metal::vec<bfloat, 4> y1,
        metal::vec<bfloat, 4> z0,
        metal::vec<bfloat, 4> z1,
        metal::vec<bfloat, 4> nw0,
        metal::vec<bfloat, 4> nw1,
        float eps,
        uint smask,
        thread float& v0,
        thread float& v1,
        thread float& v2,
        thread float& v3,
        thread float& v4,
        thread float& v5,
        thread float& v6,
        thread float& v7
    ) {
        const float yf0 = float(y0[0]); const float yf4 = float(y1[0]);
        const float yf1 = float(y0[1]); const float yf5 = float(y1[1]);
        const float yf2 = float(y0[2]); const float yf6 = float(y1[2]);
        const float yf3 = float(y0[3]); const float yf7 = float(y1[3]);

        float sum_sq = 0.0f;
        sum_sq = metal::fma(yf0, yf0, sum_sq);
        sum_sq = metal::fma(yf4, yf4, sum_sq);
        sum_sq = metal::fma(yf1, yf1, sum_sq);
        sum_sq = metal::fma(yf5, yf5, sum_sq);
        sum_sq = metal::fma(yf2, yf2, sum_sq);
        sum_sq = metal::fma(yf6, yf6, sum_sq);
        sum_sq = metal::fma(yf3, yf3, sum_sq);
        sum_sq = metal::fma(yf7, yf7, sum_sq);

        sum_sq += metal::simd_shuffle_xor(sum_sq, ushort(1));
        sum_sq += metal::simd_shuffle_xor(sum_sq, ushort(2));
        sum_sq += metal::simd_shuffle_xor(sum_sq, ushort(4));
        sum_sq += metal::simd_shuffle_xor(sum_sq, ushort(8));

        const float inv_rms = kUseFastRsqrtExp
            ? metal::fast::rsqrt(metal::fma(sum_sq, 0.0078125f, eps))
            : metal::rsqrt(sum_sq / 128.0f + eps);

        auto lane_val = [&](float yv, bfloat nwv, bfloat zv, uint bit) __attribute__((always_inline)) -> float {
            const float n = float(bfloat(yv * inv_rms)) * float(nwv);
            const float g = kUseFastRsqrtExp
                ? metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-float(zv)))
                : (1.0f / (1.0f + metal::exp(-float(zv))));
            const float prod = float(bfloat(n * g));
            return (((smask >> bit) & 1u) != 0u) ? -prod : prod;
        };

        if constexpr (!kUseFastRsqrtExp) {
            // Decode/verify Mode 1 (`GdnOutFwht256RotStore`) & `GdnDecode1DispCore`: roll 8x
            // `metal::exp` into a loop to shrink AGX code size with 0 allocas and 0-ULP parity.
            v0 = 0.0f; v1 = 0.0f; v2 = 0.0f; v3 = 0.0f;
            v4 = 0.0f; v5 = 0.0f; v6 = 0.0f; v7 = 0.0f;
#pragma clang loop unroll(disable)
            for (uint bi = 0u; bi < 8u; ++bi) {
                const float yv = (bi < 4u)
                    ? ((bi < 2u) ? ((bi == 0u) ? yf0 : yf1) : ((bi == 2u) ? yf2 : yf3))
                    : ((bi < 6u) ? ((bi == 4u) ? yf4 : yf5) : ((bi == 6u) ? yf6 : yf7));
                const bfloat nwv = (bi < 4u)
                    ? ((bi < 2u) ? ((bi == 0u) ? nw0[0] : nw0[1]) : ((bi == 2u) ? nw0[2] : nw0[3]))
                    : ((bi < 6u) ? ((bi == 4u) ? nw1[0] : nw1[1]) : ((bi == 6u) ? nw1[2] : nw1[3]));
                const bfloat zv = (bi < 4u)
                    ? ((bi < 2u) ? ((bi == 0u) ? z0[0] : z0[1]) : ((bi == 2u) ? z0[2] : z0[3]))
                    : ((bi < 6u) ? ((bi == 4u) ? z1[0] : z1[1]) : ((bi == 6u) ? z1[2] : z1[3]));
                const float val = lane_val(yv, nwv, zv, bi);
                if (bi == 0u) v0 = val;
                else if (bi == 1u) v1 = val;
                else if (bi == 2u) v2 = val;
                else if (bi == 3u) v3 = val;
                else if (bi == 4u) v4 = val;
                else if (bi == 5u) v5 = val;
                else if (bi == 6u) v6 = val;
                else v7 = val;
            }
        } else {
            // Prefill Mode 2 (`GdnOutFwht256QuantI8Store`): preserve byte-for-byte unrolled fast path.
            v0 = lane_val(yf0, nw0[0], z0[0], 0u);
            v4 = lane_val(yf4, nw1[0], z1[0], 4u);
            v1 = lane_val(yf1, nw0[1], z0[1], 1u);
            v5 = lane_val(yf5, nw1[1], z1[1], 5u);
            v2 = lane_val(yf2, nw0[2], z0[2], 2u);
            v6 = lane_val(yf6, nw1[2], z1[2], 6u);
            v3 = lane_val(yf3, nw0[3], z0[3], 3u);
            v7 = lane_val(yf7, nw1[3], z1[3], 7u);
        }
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;
        typedef typename qs_gdn_ngu_unwrap_store<typename Binding::store_t>::type Store;

        if constexpr (Store::kMode == 0) {
            // Mode 0: Direct BF16 gated output with strided `z_buf` (`z_off`, `z_stride`).
            // Verbatim `GdnBf16NormGateCore` body; standalone `z` (`z_off == 0 && z_stride == hv*128`)
            // folds `z_off` directly to `off` under FC specialization (zero extra `mul i64` / live regs).
            // Grid: `(ceilDiv(hv, 4), m_rows, 1)`, TG: `(32, 4, 1)` (4 heads/TG).
            const uint h = (QS_BLOCK_IDX_X() << 2u) + QS_HW_WARP_ID();
            const uint m = QS_BLOCK_IDX_Y();
            const uint lane = QS_HW_LANE_ID();

            const uint m_rows = p.qs__op_m_rows;
            const uint hv = p.qs__op_hv;
            const uint head_dim = p.qs__op_head_dim;
            const uint z_off_base = p.qs__op_z_off;
            const uint z_stride = p.qs__op_z_stride;
            const float eps = as_type<float>(p.qs__op_eps_bits);
            if (m >= m_rows || h >= hv || head_dim == 0u) return;

            const size_t head_idx = size_t(m) * size_t(hv) + size_t(h);

            if (head_dim == 128u) {
                const uint d_base = lane << 2u;
                const size_t off = (head_idx << 7u) + size_t(d_base);

                // Single-pass DRAM read of `y_in`; compute `z_off` and load `z_buf` & `norm_w`
                // AFTER `inv_rms` to minimize live registers across `simd_sum`.
                const metal::vec<bfloat, 4> y4 = Loader::loadY4(b, off);
                const float4 yv = float4(float(y4[0]), float(y4[1]), float(y4[2]), float(y4[3]));

                float sum_sq = 0.0f;
                sum_sq = metal::fma(yv.x, yv.x, sum_sq);
                sum_sq = metal::fma(yv.y, yv.y, sum_sq);
                sum_sq = metal::fma(yv.z, yv.z, sum_sq);
                sum_sq = metal::fma(yv.w, yv.w, sum_sq);
                sum_sq = metal::simd_sum(sum_sq);
                const float inv_rms = metal::precise::rsqrt(sum_sq * (1.0f / 128.0f) + eps);

                size_t z_off = off;
                if (z_off_base != 0u || z_stride != (hv << 7u)) {
                    z_off = size_t(m) * size_t(z_stride) + size_t(z_off_base) + (size_t(h) << 7u) + size_t(d_base);
                }
                const metal::vec<bfloat, 4> z4 = Loader::loadZ4(b, z_off);
                const metal::vec<bfloat, 4> nw4 = Loader::loadNormW4(b, d_base);

                const metal::vec<bfloat, 4> out4(
                    norm_gate_bf16(yv.x, inv_rms, nw4[0], z4[0]),
                    norm_gate_bf16(yv.y, inv_rms, nw4[1], z4[1]),
                    norm_gate_bf16(yv.z, inv_rms, nw4[2], z4[2]),
                    norm_gate_bf16(yv.w, inv_rms, nw4[3], z4[3])
                );
                Store::storeY4(b, off, out4);
            } else {
                const size_t y_base = head_idx * size_t(head_dim);
                const size_t z_base = size_t(m) * size_t(z_stride) + size_t(z_off_base) + size_t(h) * size_t(head_dim);
                const bool vec4_aligned =
                    ((head_dim & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(b.qs__op_y_in) & 7u) == 0u);
                float sg_slot = 0.0f;
                uint g = 0u;
                for (uint base = 0u; base < head_dim; base += 128u, ++g) {
                    const uint d0 = base + (lane << 2u);
                    float lane_acc = 0.0f;
                    if (vec4_aligned && (d0 + 4u <= head_dim)) {
                        const metal::vec<bfloat, 4> y4 = Loader::loadY4(b, y_base + size_t(d0));
                        const float4 yv = float4(float(y4[0]), float(y4[1]), float(y4[2]), float(y4[3]));
                        lane_acc = metal::fma(yv.x, yv.x, lane_acc);
                        lane_acc = metal::fma(yv.y, yv.y, lane_acc);
                        lane_acc = metal::fma(yv.z, yv.z, lane_acc);
                        lane_acc = metal::fma(yv.w, yv.w, lane_acc);
                    } else {
#pragma clang loop unroll(full)
                        for (uint i = 0u; i < 4u; ++i) {
                            const uint d = d0 + i;
                            const float yv = (d < head_dim) ? Loader::loadYScalar(b, y_base + size_t(d)) : 0.0f;
                            lane_acc = metal::fma(yv, yv, lane_acc);
                        }
                    }
                    const float sg_sum = metal::simd_sum(lane_acc);
                    if (g < 32u) {
                        if (lane == g) sg_slot = sg_sum;
                    } else if (lane == 0u) {
                        sg_slot += sg_sum;
                    }
                }
                const float sum_sq = metal::simd_sum(sg_slot);
                const float inv_rms = metal::precise::rsqrt(sum_sq / float(head_dim) + eps);

                for (uint d = lane; d < head_dim; d += 32u) {
                    const float yv = Loader::loadYScalar(b, y_base + size_t(d));
                    const bfloat zv = Loader::loadZScalar(b, z_base + size_t(d));
                    const bfloat nw = Loader::loadNormWScalar(b, d);
                    Store::storeYScalar(b, y_base + size_t(d), norm_gate_bf16(yv, inv_rms, nw, zv));
                }
            }
        } else if constexpr (Store::kMode == 1) {
            // Mode 1: FWHT-256 rotated BF16 output (1 SG/TG = 32 threads, exact Grid `(hv / 2, m_rows, 1)`).
            // Verbatim `GdnNormGateRotCore` body + S20 contract-bounded `tnx_sign_mask8_lut` (OpContract
            // enforces `hv <= 128`, so `col_off + 8 <= 16384` always fits the LUT with zero fallback loop).
            const uint blk = QS_BLOCK_IDX_X();
            const uint m = QS_BLOCK_IDX_Y();
            const uint lane = QS_HW_LANE_ID();

            const uint hv = p.qs__op_hv;
            const uint half_sg = lane >> 4u;
            const uint sub = lane & 15u;
            const uint h = (blk << 1u) + half_sg;
            const uint d_base = sub << 3u;
            const uint col_off = (blk << 8u) + (lane << 3u);
            const float eps = as_type<float>(p.qs__op_eps_bits);

            metal::vec<bfloat, 4> y0, y1, z0, z1, nw0, nw1;
            Loader::loadYZ8(b, m, hv, h, p.qs__op_z_off, p.qs__op_z_stride, d_base, y0, y1, z0, z1);
            Loader::loadNormW8(b, d_base, nw0, nw1);
            const uint smask = tnx_sign_mask8_lut(size_t(col_off));

            float v0, v1, v2, v3, v4, v5, v6, v7;
            fwht256_block_norm_gate_sign<Store::kUseFastRsqrtExp>(
                y0, y1, z0, z1, nw0, nw1, eps, smask,
                v0, v1, v2, v3, v4, v5, v6, v7
            );
            ::qs_fwht::butterfly_unscaled<8, 256, true>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
            ::qs_fwht::scale_vec8(v0, v1, v2, v3, v4, v5, v6, v7, as_type<float>(0x3D800000u));
            Store::storeFwhtOut8(b, p, m, 0u, blk, hv, col_off, lane, v0, v1, v2, v3, v4, v5, v6, v7);
        } else {
            // Mode 2: FWHT-256 + B256F INT8 quant output (8 SGs/TG = 256 threads,
            // exact X Grid `hv / 2`, Y Grid `ceilDiv(m_rows, 8 * RowsPerSg)`).
            // Verbatim `GdnNormGateQuantCore` body (hoisted LUT `smask`, next-row prefetch AFTER
            // norm+gate so DRAM fetch overlaps FWHT shuffles without doubling live registers).
            constexpr uint ROWS_PER_SG = uint(Store::kRowsPerSg);
            const uint blk = QS_BLOCK_IDX_X();
            const uint sgid = QS_HW_WARP_ID();
            const uint lane = QS_HW_LANE_ID();

            const uint m_rows = p.qs__op_m_rows;
            const uint m_base = QS_BLOCK_IDX_Y() * (8u * ROWS_PER_SG) + sgid;
            if (m_base >= m_rows) return;

            const uint hv = p.qs__op_hv;
            const uint z_off_base = p.qs__op_z_off;
            const uint z_stride = p.qs__op_z_stride;
            const uint half_sg = lane >> 4u;
            const uint sub = lane & 15u;
            const uint h = (blk << 1u) + half_sg;
            const uint d_base = sub << 3u;
            const uint col_off = (blk << 8u) + (lane << 3u);
            const float eps = as_type<float>(p.qs__op_eps_bits);
            const uint smask = tnx_sign_mask8_lut(size_t(col_off));

            metal::vec<bfloat, 4> nw0, nw1;
            Loader::loadNormW8(b, d_base, nw0, nw1);

            metal::vec<bfloat, 4> y0, y1, z0, z1;
            Loader::loadYZ8(b, m_base, hv, h, z_off_base, z_stride, d_base, y0, y1, z0, z1);

            for (uint rr = 0u; rr < ROWS_PER_SG; ++rr) {
                const uint m = m_base + (rr << 3u);
                if (m >= m_rows) break;

                float v0, v1, v2, v3, v4, v5, v6, v7;
                fwht256_block_norm_gate_sign<Store::kUseFastRsqrtExp>(
                    y0, y1, z0, z1, nw0, nw1, eps, smask,
                    v0, v1, v2, v3, v4, v5, v6, v7
                );

                // Prefetch next row AFTER norm+gate (killing y0..z1) so DRAM fetch overlaps FWHT shuffles.
                bool has_nxt = false;
                metal::vec<bfloat, 4> y0_nxt = metal::vec<bfloat, 4>(bfloat(0));
                metal::vec<bfloat, 4> y1_nxt = metal::vec<bfloat, 4>(bfloat(0));
                metal::vec<bfloat, 4> z0_nxt = metal::vec<bfloat, 4>(bfloat(0));
                metal::vec<bfloat, 4> z1_nxt = metal::vec<bfloat, 4>(bfloat(0));
                if constexpr (ROWS_PER_SG > 1u) {
                    has_nxt = (rr + 1u < ROWS_PER_SG) && (m + 8u < m_rows);
                    if (has_nxt) {
                        Loader::loadYZ8(b, m + 8u, hv, h, z_off_base, z_stride, d_base, y0_nxt, y1_nxt, z0_nxt, z1_nxt);
                    }
                }

                ::qs_fwht::butterfly_unscaled<8, 256>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
                ::qs_fwht::scale_vec8(v0, v1, v2, v3, v4, v5, v6, v7, as_type<float>(0x3D800000u));
                Store::storeFwhtOut8(b, p, m, m_rows, blk, hv, col_off, lane, v0, v1, v2, v3, v4, v5, v6, v7);

                if constexpr (ROWS_PER_SG > 1u) {
                    if (has_nxt) {
                        y0 = y0_nxt;
                        y1 = y1_nxt;
                        z0 = z0_nxt;
                        z1 = z1_nxt;
                    }
                }
            }
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_GDN_NORM_GATE_UNIFIED_CORE_QKH_HPP
