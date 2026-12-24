// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 DFlash2 Grouped Dynamic Convolution V2 Core (`L38` stage=0, `L39` stage=1).
//
// Exact 0-ULP port of `msv_q4dflash2_dyn_conv_v2` (`H=2048, KS=2, GS=16, G=128`, `STAGE in {0, 1}`):
//   - `L38` (`STAGE=0`, 4,772 calls): prep (`acc = 0.0f`)
//   - `L39` (`STAGE=1`, 4,772 calls): finish + residual (`acc = float(res[i])`)
// Zero static SMEM, zero stack allocas. Grid: `(8, L, 1)`, TG: `(256, 1, 1)`.
// Served fixed-length specializations (`kFixedLb in {2, 3, 4, 8}`) omit the scalar params binding.

#ifndef QS_DFLASH2_DYN_CONV_V2_CORE_QKH_HPP
#define QS_DFLASH2_DYN_CONV_V2_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

template <int kStageVal, int kFixedLbVal = 0>
struct Dflash2DynConvV2Loader {
    static_assert(kStageVal == 0 || kStageVal == 1, "Dflash2DynConvV2Loader requires stage 0 or 1");
    static_assert(kFixedLbVal >= 0, "Dflash2DynConvV2Loader requires non-negative fixed lb");
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kStage = kStageVal;
    QS_STATIC_CONSTEXPR int kFixedLb = kFixedLbVal;
    QS_STATIC_CONSTEXPR int kHidden = 2048;
    QS_STATIC_CONSTEXPR int kKs = 2;
    QS_STATIC_CONSTEXPR int kGs = 16;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x[(size_t)ctx.row_idx * 2048u + (size_t)ctx.col_idx];
    }
};

struct Dflash2DynConvV2S0Loader { typedef Dflash2DynConvV2Loader<0, 0> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Dflash2DynConvV2S1Loader { typedef Dflash2DynConvV2Loader<1, 0> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Dflash2DynConvV2S0Lb2Loader { typedef Dflash2DynConvV2Loader<0, 2> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Dflash2DynConvV2S0Lb3Loader { typedef Dflash2DynConvV2Loader<0, 3> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Dflash2DynConvV2S0Lb4Loader { typedef Dflash2DynConvV2Loader<0, 4> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Dflash2DynConvV2S0Lb8Loader { typedef Dflash2DynConvV2Loader<0, 8> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Dflash2DynConvV2S1Lb2Loader { typedef Dflash2DynConvV2Loader<1, 2> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Dflash2DynConvV2S1Lb3Loader { typedef Dflash2DynConvV2Loader<1, 3> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Dflash2DynConvV2S1Lb4Loader { typedef Dflash2DynConvV2Loader<1, 4> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Dflash2DynConvV2S1Lb8Loader { typedef Dflash2DynConvV2Loader<1, 8> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };

struct Dflash2DynConvV2Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y[(size_t)ctx.row_idx * 2048u + (size_t)ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct Dflash2DynConvV2Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() { return 0u; }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t::Impl InLoader;
        constexpr int STAGE = InLoader::kStage;
        constexpr uint FIXED_LB = uint(InLoader::kFixedLb);
        constexpr int H = InLoader::kHidden; // 2048
        constexpr int KS = InLoader::kKs; // 2
        constexpr int GS = InLoader::kGs; // 16
        constexpr int G = H / GS; // 128

        // 2D grid `(8, L, 1)` x TG `(256, 1, 1)` covers `H = 2048 = 8 * 256` exactly with zero sdiv/srem.
        const uint tid = uint(QS_HW_WARP_ID()) * 32u + uint(QS_HW_LANE_ID());
        const uint c = uint(QS_BLOCK_IDX_X()) * 256u + tid;
        const uint t = uint(QS_BLOCK_IDX_Y());
        const size_t i = size_t(t) * size_t(H) + size_t(c);

        uint pos = t;
        if constexpr (FIXED_LB > 0u) {
            (void)p;
            if (t >= FIXED_LB) {
                if constexpr ((FIXED_LB & (FIXED_LB - 1u)) == 0u) {
                    pos = t & (FIXED_LB - 1u);
                } else {
                    pos = t % FIXED_LB;
                }
            }
        } else {
            const uint lb = p.qs__op_lb_len;
            if (t >= lb) {
                pos = ((lb & (lb - 1u)) == 0u) ? (t & (lb - 1u)) : (t % lb);
            }
        }
        const uint g = c >> 4;

        const device bfloat* x = reinterpret_cast<const device bfloat*>(b.qs__op_x);
        const device bfloat* dyn_flat = reinterpret_cast<const device bfloat*>(b.qs__op_dyn_flat);
        const device bfloat* base = reinterpret_cast<const device bfloat*>(b.qs__op_base);
        device bfloat* y = reinterpret_cast<device bfloat*>(b.qs__op_y);

        float acc = 0.0f;
        if constexpr (STAGE == 1) {
            const device bfloat* res = reinterpret_cast<const device bfloat*>(b.qs__op_res);
            acc = float(res[i]);
        }
#pragma clang loop unroll(full)
        for (int tap = 0; tap < KS; ++tap) {
            const float v = (int(pos) >= tap) ? float(x[size_t(int(t) - tap) * size_t(H) + size_t(c)]) : 0.0f;
            const float bv = float(base[size_t(STAGE * KS + tap) * size_t(H) + size_t(c)]);
            const float dv = float(dyn_flat[size_t((int(t) * 2 + STAGE) * KS + tap) * size_t(G) + size_t(g)]);
            acc += bv * v + dv * v;
        }
        y[i] = bfloat(acc);
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_DFLASH2_DYN_CONV_V2_CORE_QKH_HPP
