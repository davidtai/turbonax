// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 3.2+ symmetric block INT8 activation/key quantization KGDAG core (`0 B` SMEM).
// Ported from `src/dit/int8_attn_quant.metal` (SageAttention recipe; mlx-serve MIT, see NOTICE):
//   - One simdgroup per `ROWS`-row block of `[B, H, L, D]` (BF16 or FP16) input with optional
//     per-channel `mean [B, H, D]`, emitting row-contiguous INT8 codes `[B, H, L, D]` and float32
//     block scales `[B * H * ceilDiv(L, ROWS)]`.
//   - Supports BOTH contiguous vectorized (`CONTIG=true, SG=8`) and strided (`CONTIG=false, SG=1`)
//     modes, `DIVIDE=true` (`v / sc`) and `DIVIDE=false` (`v * (1/sc)`), and `T in {bfloat, half}`.
//   - Zero private stack allocas (`KEEP = (ROWS == 1)`; multi-row blocks re-read from L1 cache with
//     bit-identical arithmetic and zero register spills).
// Assembled after `qs_kernel.h` by `turbonax-fusion-gen`.

#ifndef TNX_ATTN_INT8_QUANT_CORE_QKH_HPP
#define TNX_ATTN_INT8_QUANT_CORE_QKH_HPP

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#include <metal_simdgroup>

constant bool tnx_fc_i8q_contig [[function_constant(0)]];
constant uint tnx_fc_i8q_sg     [[function_constant(1)]];
constant bool tnx_fc_i8q_cs1    [[function_constant(2)]];
#endif

namespace qs_hooks {

#if defined(__METAL_VERSION__)
template <typename ElemT, int D_VAL, bool HAS_MEAN_VAL>
struct AttnInt8QuantMeanHelper {
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float4 load(QS_CONST_REF(Bindings) b, uint bh, uint lane, int c4, int u) {
        (void)b; (void)bh; (void)lane; (void)c4; (void)u;
        return float4(0.0f);
    }
};

template <typename ElemT, int D_VAL>
struct AttnInt8QuantMeanHelper<ElemT, D_VAL, true> {
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float4 load(QS_CONST_REF(Bindings) b, uint bh, uint lane, int c4, int u) {
        const device ElemT* m = reinterpret_cast<const device ElemT*>(b.qs__op_mean);
        const size_t off = (size_t)bh * (size_t)D_VAL + (size_t)lane * 4ul * (size_t)c4 + (size_t)(4 * u);
        return float4(float(m[off + 0]), float(m[off + 1]), float(m[off + 2]), float(m[off + 3]));
    }
};
#endif

template <int D_VAL, int ROWS_VAL, bool HAS_MEAN_VAL, bool DIVIDE_VAL, bool IS_F16>
struct AttnInt8QuantLoaderBase {
    QS_STATIC_CONSTEXPR int kD = D_VAL;
    QS_STATIC_CONSTEXPR int kRows = ROWS_VAL;
    QS_STATIC_CONSTEXPR bool kHasMean = HAS_MEAN_VAL;
    QS_STATIC_CONSTEXPR bool kDivide = DIVIDE_VAL;

#if defined(__METAL_VERSION__)
    using ElemT = metal::conditional_t<IS_F16, half, bfloat>;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device ElemT* x_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device ElemT*>(b.qs__op_x);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float4 load_mean4(QS_CONST_REF(Bindings) b, uint bh, uint lane, int c4, int u) {
        return AttnInt8QuantMeanHelper<ElemT, D_VAL, HAS_MEAN_VAL>::load(b, bh, lane, c4, u);
    }
#endif
};

#if defined(__METAL_VERSION__)
#define TNX_ATTN_I8Q_METAL_METHODS(DV, RV, HM, DIV, F16V) \
    using ElemT = typename AttnInt8QuantLoaderBase<(DV), (RV), (HM), (DIV), (F16V)>::ElemT; \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE const device ElemT* x_ptr(QS_CONST_REF(Bindings) b) { \
        return AttnInt8QuantLoaderBase<(DV), (RV), (HM), (DIV), (F16V)>::x_ptr(b); \
    } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE float4 load_mean4(QS_CONST_REF(Bindings) b, uint bh, uint lane, int c4, int u) { \
        return AttnInt8QuantLoaderBase<(DV), (RV), (HM), (DIV), (F16V)>::load_mean4(b, bh, lane, c4, u); \
    }
#else
#define TNX_ATTN_I8Q_METAL_METHODS(DV, RV, HM, DIV, F16V)
#endif

#define TNX_DEFINE_ATTN_I8Q_BF16_LOADER(NAME, DV, RV, HM, DIV) \
struct NAME { \
    QS_STATIC_CONSTEXPR int kD = (DV); \
    QS_STATIC_CONSTEXPR int kRows = (RV); \
    QS_STATIC_CONSTEXPR bool kHasMean = (HM); \
    QS_STATIC_CONSTEXPR bool kDivide = (DIV); \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { \
        return qs_bf16_to_f32(ctx.qs__op_x[(size_t)ctx.col_idx]); \
    } \
    TNX_ATTN_I8Q_METAL_METHODS(DV, RV, HM, DIV, false) \
};

#define TNX_DEFINE_ATTN_I8Q_F16_LOADER(NAME, DV, RV, HM, DIV) \
struct NAME { \
    QS_STATIC_CONSTEXPR int kD = (DV); \
    QS_STATIC_CONSTEXPR int kRows = (RV); \
    QS_STATIC_CONSTEXPR bool kHasMean = (HM); \
    QS_STATIC_CONSTEXPR bool kDivide = (DIV); \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { \
        return (float)(ctx.qs__op_x[(size_t)ctx.col_idx].bits); \
    } \
    TNX_ATTN_I8Q_METAL_METHODS(DV, RV, HM, DIV, true) \
};

// BF16 loaders (full v1 matrix: DiT Q/K, Inkling 2 Q/K, 256-Q8 Q/K)
TNX_DEFINE_ATTN_I8Q_BF16_LOADER(AttnInt8QuantQ1D128Bf16Loader, 128, 1, false, true)
TNX_DEFINE_ATTN_I8Q_BF16_LOADER(AttnInt8QuantK32D128MeanBf16Loader, 128, 32, true, true)
TNX_DEFINE_ATTN_I8Q_BF16_LOADER(AttnInt8QuantQ16D128MulBf16Loader, 128, 16, false, false)
TNX_DEFINE_ATTN_I8Q_BF16_LOADER(AttnInt8QuantK32D128MulBf16Loader, 128, 32, false, false)
TNX_DEFINE_ATTN_I8Q_BF16_LOADER(AttnInt8QuantQ64D256Bf16Loader, 256, 64, false, false)
TNX_DEFINE_ATTN_I8Q_BF16_LOADER(AttnInt8QuantK32D256MeanBf16Loader, 256, 32, true, false)

// FP16 loaders (full v1 matrix)
TNX_DEFINE_ATTN_I8Q_F16_LOADER(AttnInt8QuantQ1D128F16Loader, 128, 1, false, true)
TNX_DEFINE_ATTN_I8Q_F16_LOADER(AttnInt8QuantK32D128MeanF16Loader, 128, 32, true, true)
TNX_DEFINE_ATTN_I8Q_F16_LOADER(AttnInt8QuantQ16D128MulF16Loader, 128, 16, false, false)
TNX_DEFINE_ATTN_I8Q_F16_LOADER(AttnInt8QuantK32D128MulF16Loader, 128, 32, false, false)
TNX_DEFINE_ATTN_I8Q_F16_LOADER(AttnInt8QuantQ64D256F16Loader, 256, 64, false, false)
TNX_DEFINE_ATTN_I8Q_F16_LOADER(AttnInt8QuantK32D256MeanF16Loader, 256, 32, true, false)

#undef TNX_DEFINE_ATTN_I8Q_BF16_LOADER
#undef TNX_DEFINE_ATTN_I8Q_F16_LOADER
#undef TNX_ATTN_I8Q_METAL_METHODS

struct AttnInt8QuantStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_i8 q = (qs_i8)v;
        ctx.qs__op_q[(size_t)ctx.col_idx] = q;
        return q;
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int8_t* q_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device int8_t*>(b.qs__op_q);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device float* scales_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device float*>(b.qs__op_scales);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

/// Symmetric per-block INT8 quantizer (`0 B` SMEM, zero stack allocas).
/// Grid: `(ceilDiv(B * H * ceilDiv(L, ROWS), sg_per_tg), 1, 1)`, TG: `(sg_per_tg * 32, 1, 1)`.
struct AttnInt8QuantCore {
#if defined(__METAL_VERSION__)
    static QS_DEVICE QS_FORCEINLINE int64_t unpack_i64(qs_u32 lo, qs_u32 hi) {
        return (int64_t)(((uint64_t)hi << 32u) | (uint64_t)lo);
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        using namespace metal;

        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;
        typedef typename Loader::ElemT ElemT;

        constexpr int D = Loader::kD;
        constexpr int ROWS = Loader::kRows;
        constexpr bool HAS_MEAN = Loader::kHasMean;
        constexpr bool DIVIDE = Loader::kDivide;
        constexpr int C4 = D / 128;
        constexpr bool KEEP1 = (ROWS == 1);

        const uint B = p.qs__op_B;
        const uint Hx = p.qs__op_H;
        const uint L = p.qs__op_L;
        const bool contig = is_function_constant_defined(tnx_fc_i8q_contig) ? tnx_fc_i8q_contig : (p.qs__op_contig != 0u);
        const uint sg_per_tg = is_function_constant_defined(tnx_fc_i8q_sg) ? tnx_fc_i8q_sg : p.qs__op_sg_per_tg;
        const uint nb = (ROWS == 1) ? L : ((L + uint(ROWS) - 1u) / uint(ROWS));
        const uint id = QS_BLOCK_IDX_X() * sg_per_tg + QS_HW_WARP_ID();
        if (id >= B * Hx * nb) return;

        const uint lane = QS_HW_LANE_ID();
        const int64_t s0 = unpack_i64(p.qs__op_s0_lo, p.qs__op_s0_hi);
        const int64_t s1 = unpack_i64(p.qs__op_s1_lo, p.qs__op_s1_hi);
        const int64_t rs = unpack_i64(p.qs__op_s2_lo, p.qs__op_s2_hi);
        const int64_t cs = unpack_i64(p.qs__op_s3_lo, p.qs__op_s3_hi);
        const bool cs1 = is_function_constant_defined(tnx_fc_i8q_cs1) ? tnx_fc_i8q_cs1 : (cs == 1);

        const bool fast_row_id = (ROWS == 1 && !HAS_MEAN && contig);
        const uint bh = fast_row_id ? 0u : (id / nb);
        const uint blk = fast_row_id ? 0u : (id % nb);
        const int r0 = fast_row_id ? 0 : (int(blk) * ROWS);
        const int nr = (ROWS == 1) ? 1 : min(int(L) - r0, ROWS);

        const device ElemT* x = Loader::x_ptr(b);
        const uint contig_elem_off = (fast_row_id ? id : (bh * L + uint(r0))) * uint(D) + lane * uint(4 * C4);
        const device ElemT* base = contig
            ? (x + contig_elem_off)
            : (x + (int64_t)(bh / Hx) * s0 + (int64_t)(bh % Hx) * s1 + (int64_t)r0 * rs + (int64_t)lane * 4l * (int64_t)C4 * cs);

        auto load4 = [&](int t, int u) __attribute__((always_inline)) -> float4 {
            if (contig) {
                return float4(*(const device vec<ElemT, 4>*)(base + uint(t * D + 4 * u)));
            }
            if (cs1) {
                const int64_t off = (int64_t)t * rs + (int64_t)(4 * u);
                return float4(float(base[off + 0]), float(base[off + 1]), float(base[off + 2]), float(base[off + 3]));
            }
            const int64_t off = (int64_t)t * rs;
            return float4(
                float(base[off + (int64_t)(4 * u + 0) * cs]),
                float(base[off + (int64_t)(4 * u + 1) * cs]),
                float(base[off + (int64_t)(4 * u + 2) * cs]),
                float(base[off + (int64_t)(4 * u + 3) * cs]));
        };

        static_assert(C4 == 1 || C4 == 2, "AttnInt8QuantCore supports D in {128, 256}");
        const float4 m0 = Loader::load_mean4(b, bh, lane, C4, 0);
        const float4 m1 = (C4 == 2) ? Loader::load_mean4(b, bh, lane, C4, 1) : float4(0.0f);

        device int8_t* ob = contig
            ? (Store::q_ptr(b) + contig_elem_off)
            : (Store::q_ptr(b) + ((size_t)bh * (size_t)L + (size_t)r0) * (size_t)D + (size_t)lane * 4ul * (size_t)C4);

        float4 y0 = float4(0.0f);
        float4 y1 = float4(0.0f);
        float amax = 0.0f;
        if constexpr (KEEP1) {
            y0 = load4(0, 0) - m0;
            amax = max(amax, max(max(fabs(y0.x), fabs(y0.y)), max(fabs(y0.z), fabs(y0.w))));
            if constexpr (C4 == 2) {
                y1 = load4(0, 1) - m1;
                amax = max(amax, max(max(fabs(y1.x), fabs(y1.y)), max(fabs(y1.z), fabs(y1.w))));
            }
        } else {
            for (int t = 0; t < nr; ++t) {
                const float4 v0 = load4(t, 0) - m0;
                amax = max(amax, max(max(fabs(v0.x), fabs(v0.y)), max(fabs(v0.z), fabs(v0.w))));
                if constexpr (C4 == 2) {
                    const float4 v1 = load4(t, 1) - m1;
                    amax = max(amax, max(max(fabs(v1.x), fabs(v1.y)), max(fabs(v1.z), fabs(v1.w))));
                }
            }
        }
        amax = simd_max(amax);
        const float sc = max(amax, p.qs__op_eps) / 127.0f;
        const float inv = 1.0f / sc;

        if constexpr (KEEP1) {
            const float4 s0 = DIVIDE ? (y0 / sc) : (y0 * inv);
            *(device char4*)(ob + 0) = char4(clamp(int4(rint(s0)), int4(-127), int4(127)));
            if constexpr (C4 == 2) {
                const float4 s1 = DIVIDE ? (y1 / sc) : (y1 * inv);
                *(device char4*)(ob + 4) = char4(clamp(int4(rint(s1)), int4(-127), int4(127)));
            }
        } else {
            for (int t = 0; t < nr; ++t) {
                const float4 v0 = load4(t, 0) - m0;
                const float4 s0 = DIVIDE ? (v0 / sc) : (v0 * inv);
                const size_t row_off = contig ? (size_t)uint(t * D) : ((size_t)t * (size_t)D);
                *(device char4*)(ob + row_off + 0) =
                    char4(clamp(int4(rint(s0)), int4(-127), int4(127)));
                if constexpr (C4 == 2) {
                    const float4 v1 = load4(t, 1) - m1;
                    const float4 s1 = DIVIDE ? (v1 / sc) : (v1 * inv);
                    *(device char4*)(ob + row_off + 4) =
                        char4(clamp(int4(rint(s1)), int4(-127), int4(127)));
                }
            }
        }
        if (lane == 0u) Store::scales_ptr(b)[id] = sc;
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // TNX_ATTN_INT8_QUANT_CORE_QKH_HPP
