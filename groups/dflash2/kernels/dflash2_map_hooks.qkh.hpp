// SPDX-License-Identifier: Apache-2.0
// Composable C++14 / Metal 4.0 MapCore Loader Hooks for DFlash2 (`groups/dflash2/`):
//   - `Dflash2DynConvV2*Loader`: Grouped Dynamic Convolution V2 (`L38` stage=0, `L39` stage=1,
//     generic `lb_len` + served fixed-length `kFixedLb in {2, 3, 4, 8}`) on `qs_cores::MapCore`
//     + `qs_hooks::StoreBf16HwElem` (`fusion/drf04_hooks.qkh.hpp`).
//   - `Dflash2AttnMergeLoader`: Split-K Attention Merge (`L63`, `D=128`, sequential `fast::exp2`)
//     on `qs_cores::MapCore` + `qs_hooks::StoreBf16HwElem` (`fusion/drf04_hooks.qkh.hpp`).
//
// Zero standalone cores, zero static SMEM, zero stack allocas, strictly C++14 / Metal 4.0 clean.

#ifndef QS_DFLASH2_MAP_HOOKS_QKH_HPP
#define QS_DFLASH2_MAP_HOOKS_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_simdgroup>
#endif

namespace qs_hooks {

template <int kStageVal>
struct Dflash2DynConvInitAcc {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float load(QS_CONST_REF(CtxT) ctx, qs_u32 idx) {
        (void)ctx;
        (void)idx;
        return 0.0f;
    }
};

template <>
struct Dflash2DynConvInitAcc<1> {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float load(QS_CONST_REF(CtxT) ctx, qs_u32 idx) {
        return qs_f32_from_bf16_hw(ctx.qs__op_res[(qs_u64)idx]);
    }
};

template <int kFixedLbVal>
struct Dflash2DynConvBlockPos {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 compute(qs_u32 t, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        const qs_u32 lb = (qs_u32)kFixedLbVal;
        if (t < lb) return t;
        return ((lb & (lb - 1u)) == 0u) ? (t & (lb - 1u)) : (t % lb);
    }
};

template <>
struct Dflash2DynConvBlockPos<0> {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 compute(qs_u32 t, QS_CONST_REF(CtxT) ctx) {
        const qs_u32 lb = ctx.qs__op_lb_len;
        if (t < lb) return t;
        return ((lb & (lb - 1u)) == 0u) ? (t & (lb - 1u)) : (t % lb);
    }
};

template <int kStageVal, int kFixedLbVal = 0>
struct Dflash2DynConvV2Loader {
    static_assert(kStageVal == 0 || kStageVal == 1, "Dflash2DynConvV2Loader requires stage 0 or 1");
    static_assert(kFixedLbVal >= 0, "Dflash2DynConvV2Loader requires non-negative fixed lb");
    QS_STATIC_CONSTEXPR int kStage = kStageVal;
    QS_STATIC_CONSTEXPR int kFixedLb = kFixedLbVal;
    QS_STATIC_CONSTEXPR int kHidden = 2048;
    QS_STATIC_CONSTEXPR int kKs = 2;
    QS_STATIC_CONSTEXPR int kGs = 16;
    QS_STATIC_CONSTEXPR int kGroups = kHidden / kGs; // 128

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 idx = ctx.col_idx;
        const qs_u32 t = idx >> 11u;
        const qs_u32 c = idx & 2047u;
        const qs_u32 g = c >> 4u;
        const qs_u32 pos = Dflash2DynConvBlockPos<kFixedLbVal>::compute(t, ctx);

        float acc = Dflash2DynConvInitAcc<kStageVal>::load(ctx, idx);
#pragma clang loop unroll(full)
        for (int tap = 0; tap < kKs; ++tap) {
            const float v = ((int)pos >= tap)
                ? qs_f32_from_bf16_hw(ctx.qs__op_x[(qs_u64)((int)t - tap) * (qs_u64)kHidden + (qs_u64)c])
                : 0.0f;
            const float bv = qs_f32_from_bf16_hw(ctx.qs__op_base[(qs_u64)(kStageVal * kKs + tap) * (qs_u64)kHidden + (qs_u64)c]);
            const float dv = qs_f32_from_bf16_hw(ctx.qs__op_dyn_flat[(qs_u64)(((int)t * 2 + kStageVal) * kKs + tap) * (qs_u64)kGroups + (qs_u64)g]);
            acc += bv * v + dv * v;
        }
        return acc;
    }
};

struct Dflash2DynConvV2S0Loader { typedef Dflash2DynConvV2Loader<0, 0> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Dflash2DynConvV2S1Loader { typedef Dflash2DynConvV2Loader<1, 0> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Dflash2DynConvV2S0Lb2Loader { typedef Dflash2DynConvV2Loader<0, 2> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Dflash2DynConvV2S0Lb3Loader { typedef Dflash2DynConvV2Loader<0, 3> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Dflash2DynConvV2S0Lb4Loader { typedef Dflash2DynConvV2Loader<0, 4> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Dflash2DynConvV2S0Lb8Loader { typedef Dflash2DynConvV2Loader<0, 8> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Dflash2DynConvV2S1Lb2Loader { typedef Dflash2DynConvV2Loader<1, 2> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Dflash2DynConvV2S1Lb3Loader { typedef Dflash2DynConvV2Loader<1, 3> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Dflash2DynConvV2S1Lb4Loader { typedef Dflash2DynConvV2Loader<1, 4> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Dflash2DynConvV2S1Lb8Loader { typedef Dflash2DynConvV2Loader<1, 8> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };

struct Dflash2AttnMergeLoader {
    QS_STATIC_CONSTEXPR qs_u32 kHeadDim = 128u;

    static QS_DEVICE QS_FORCEINLINE float weight(float m_sp, float gmax) {
#if defined(__METAL_VERSION__)
        return metal::fast::exp2(m_sp - gmax);
#else
        return qs_exp2_f32(m_sp - gmax);
#endif
    }

    static QS_DEVICE QS_FORCEINLINE float add_split(float acc, float x, float w, float s_sp) {
        return (s_sp > 0.0f) ? acc + x * w : acc;
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
#if defined(__METAL_VERSION__)
        // TG is (128, 1, 1) and D=128 is a multiple of SIMD width 32, so all lanes in every
        // simdgroup share the exact same `row`. Broadcasting makes `ml` loads, `gmax`, `s_sp`,
        // `fast::exp2`, and `den` simdgroup-uniform scalar ops matching v1's `tgid.y`.
        const qs_u32 row = metal::simd_broadcast_first(ctx.col_idx >> 7u);
#else
        const qs_u32 row = ctx.col_idx >> 7u;
#endif
        const qs_u32 col = ctx.col_idx & 127u;
        const qs_u32 splits = ctx.qs__op_splits;
        const qs_u32 rows = ctx.qs__op_rows;

        float gmax = -1e38f;
        bool bad = false;
        for (qs_u32 sp = 0u; sp < splits; ++sp) {
            const qs_u64 ml_idx = ((qs_u64)sp * (qs_u64)rows + (qs_u64)row) * 2ull;
            const float m_sp = ctx.qs__op_ml[ml_idx];
            const float s_sp = ctx.qs__op_ml[ml_idx + 1ull];
            bad |= qs_is_nonfinite_f32(s_sp) | qs_isnan_f32(m_sp) | ((s_sp > 0.0f) & qs_is_nonfinite_f32(m_sp));
            if (s_sp > 0.0f && m_sp > gmax) {
                gmax = m_sp;
            }
        }
        // Four splits per step: their loads are issued together and none waits behind a branch on
        // another one. The sums stay in split order, and a split with `s_sp <= 0` leaves them as they are.
        float num = 0.0f;
        float den = 0.0f;
        const qs_u64 ml_step = (qs_u64)rows * 2ull;
        const qs_u64 part_step = (qs_u64)rows * 128ull;
        qs_u64 at_ml = (qs_u64)row * 2ull;
        qs_u64 at_part = (qs_u64)row * 128ull + (qs_u64)col;
        qs_u32 left = splits;
        for (; left >= 4u; left -= 4u) {
            const float p0 = ctx.qs__op_part[at_part];
            const float p1 = ctx.qs__op_part[at_part + part_step];
            const float p2 = ctx.qs__op_part[at_part + part_step * 2ull];
            const float p3 = ctx.qs__op_part[at_part + part_step * 3ull];
            const float s0 = ctx.qs__op_ml[at_ml + 1ull];
            const float s1 = ctx.qs__op_ml[at_ml + ml_step + 1ull];
            const float s2 = ctx.qs__op_ml[at_ml + ml_step * 2ull + 1ull];
            const float s3 = ctx.qs__op_ml[at_ml + ml_step * 3ull + 1ull];
            const float w0 = weight(ctx.qs__op_ml[at_ml], gmax);
            const float w1 = weight(ctx.qs__op_ml[at_ml + ml_step], gmax);
            const float w2 = weight(ctx.qs__op_ml[at_ml + ml_step * 2ull], gmax);
            const float w3 = weight(ctx.qs__op_ml[at_ml + ml_step * 3ull], gmax);
            num = add_split(num, p0, w0, s0);
            num = add_split(num, p1, w1, s1);
            num = add_split(num, p2, w2, s2);
            num = add_split(num, p3, w3, s3);
            den = add_split(den, s0, w0, s0);
            den = add_split(den, s1, w1, s1);
            den = add_split(den, s2, w2, s2);
            den = add_split(den, s3, w3, s3);
            at_ml += ml_step * 4ull;
            at_part += part_step * 4ull;
        }
        for (; left > 0u; --left) {
            const float p = ctx.qs__op_part[at_part];
            const float s_sp = ctx.qs__op_ml[at_ml + 1ull];
            const float w = weight(ctx.qs__op_ml[at_ml], gmax);
            num = add_split(num, p, w, s_sp);
            den = add_split(den, s_sp, w, s_sp);
            at_ml += ml_step;
            at_part += part_step;
        }
        // Drafter attention keeps this minimal check instead of QsSplitAttnRule: a NaN here only costs a rejected draft, never a wrong token.
        if (bad || qs_is_nonfinite_f32(den)) return qs_qnan_f32();
        return qs_safe_div_or_zero_f32(num, (den > 0.0f) ? den : 0.0f);
    }
};

} // namespace qs_hooks

#endif // QS_DFLASH2_MAP_HOOKS_QKH_HPP
