// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Hyper-Connection Small-M SiLU+Quant-RF Core
// (`HcSmallMSiluQuantRfCore`, `HC_MODE == 23`, `PART_F16 == 1`).
//
// Exact 0-ULP KGDAG port of `src/qwen4/hc.metal` `HC_MODE == 23` (`PART_F16 = 1`):
//   - L245 `tnx_hc_smallm_silu_quant_rf_inj_f16`
//   - L283 `tnx_hc_smallm_silu_quant_rf_f16`
//
// 1-SG/TG (`TG = (32, 1, 1)`, `Grid = (M, 1, 1)`), zero SMEM, zero barriers, zero spills.

#ifndef QS_HC_SMALLM_SILU_QUANT_RF_CORE_QKH_HPP
#define QS_HC_SMALLM_SILU_QUANT_RF_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#if !defined(TNX_HC_COUNT) || !defined(TNX_HC_N_DOWN)
#error "TNX_HC_{COUNT,N_DOWN} must be defined by turbonax-fusion-gen from groups/hc/src/graphs.zig"
#endif

static_assert(TNX_HC_COUNT == 4 && TNX_HC_N_DOWN == 256, "HcSmallMSiluQuantRfCore serves HC=4, N_DOWN=256");

#include "hc/hc_fwht256.qkh.hpp"

namespace qs_hooks {

template <bool WithInj, int SkCnt = 0>
struct HcSmallMSiluQuantRfLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kWithInj = WithInj;
    QS_STATIC_CONSTEXPR int kSkCnt = SkCnt;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_f16_to_f32(ctx.qs__op_down_part[(size_t)ctx.row_idx * (size_t)TNX_HC_N_DOWN + (size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 loadDownPart8(QS_CONST_REF(Bindings) b, size_t off) {
        const device half* p = reinterpret_cast<const device half*>(b.qs__op_down_part);
        return *reinterpret_cast<const device uint4*>(p + off);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadInjPart(QS_CONST_REF(Bindings) b, size_t idx) {
        if constexpr (WithInj) {
            const device float* p = reinterpret_cast<const device float*>(b.qs__op_inj_part);
            return p[idx];
        } else {
            return 0.0f;
        }
    }
#endif
};

template <bool WithInj>
struct HcSmallMSiluQuantRfStore {
    QS_STATIC_CONSTEXPR bool kWithInj = WithInj;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_act_s[(size_t)ctx.row_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeActQ(QS_CONST_REF(Bindings) b, size_t off, uint2 v) {
        device int8_t* p = reinterpret_cast<device int8_t*>(b.qs__op_act_q);
        *reinterpret_cast<device uint2*>(p + off) = v;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeActS(QS_CONST_REF(Bindings) b, size_t idx, float v) {
        device float* p = reinterpret_cast<device float*>(b.qs__op_act_s);
        p[idx] = v;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeInj(QS_CONST_REF(Bindings) b, size_t idx, bfloat v) {
        if constexpr (WithInj) {
            device bfloat* p = reinterpret_cast<device bfloat*>(b.qs__op_inj);
            p[idx] = v;
        }
    }
#endif
};

struct HcSmallMSiluQuantRfNoInjLoader     { typedef HcSmallMSiluQuantRfLoader<false, 0>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcSmallMSiluQuantRfNoInjSk16Loader { typedef HcSmallMSiluQuantRfLoader<false, 16> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcSmallMSiluQuantRfInjLoader       { typedef HcSmallMSiluQuantRfLoader<true, 0>   Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcSmallMSiluQuantRfNoInjStore  { typedef HcSmallMSiluQuantRfStore<false>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };
struct HcSmallMSiluQuantRfInjStore    { typedef HcSmallMSiluQuantRfStore<true>   Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };

} // namespace qs_hooks

namespace qs_cores {

struct HcSmallMSiluQuantRfCore {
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
        typedef typename Binding::in_t::Impl Loader;
        typedef typename Binding::store_t::Impl Store;
        constexpr bool WITH_INJ = Loader::kWithInj;
        constexpr int FIXED_SK = Loader::kSkCnt;
        constexpr float FLOOR_S = 1e-20f;

        const int m_rows = int(p.qs__op_m_rows);
        const int m_idx = int(QS_BLOCK_IDX_X());
        if (m_idx >= m_rows) return;

        const uint lane = QS_HW_LANE_ID();
        const size_t col_off = size_t(lane) * 8u;
        const size_t m_stride = size_t(m_rows) * 256u;
        const size_t base = size_t(m_idx) * 256u + col_off;

        float4 d0 = float4(0.0f);
        float4 d1 = float4(0.0f);
        if constexpr (FIXED_SK == 16) {
            float4 a0 = float4(0.0f), a1 = float4(0.0f);
            float4 b0 = float4(0.0f), b1 = float4(0.0f);
            float4 c0 = float4(0.0f), c1 = float4(0.0f);
            float4 e0 = float4(0.0f), e1 = float4(0.0f);
            #pragma clang loop unroll(full)
            for (int k_i = 0; k_i < 4; ++k_i) {
                const uint4 u0 = Loader::loadDownPart8(b, size_t(k_i * 4 + 0) * m_stride + base);
                const uint4 u1 = Loader::loadDownPart8(b, size_t(k_i * 4 + 1) * m_stride + base);
                const uint4 u2 = Loader::loadDownPart8(b, size_t(k_i * 4 + 2) * m_stride + base);
                const uint4 u3 = Loader::loadDownPart8(b, size_t(k_i * 4 + 3) * m_stride + base);
                a0 += float4(as_type<half4>(u0.xy)); a1 += float4(as_type<half4>(u0.zw));
                b0 += float4(as_type<half4>(u1.xy)); b1 += float4(as_type<half4>(u1.zw));
                c0 += float4(as_type<half4>(u2.xy)); c1 += float4(as_type<half4>(u2.zw));
                e0 += float4(as_type<half4>(u3.xy)); e1 += float4(as_type<half4>(u3.zw));
            }
            d0 = (a0 + b0) + (c0 + e0);
            d1 = (a1 + b1) + (c1 + e1);
        } else {
            const int sk_cnt = int(p.qs__op_sk_cnt);
            if (sk_cnt == 16) {
            float4 a0 = float4(0.0f), a1 = float4(0.0f);
            float4 b0 = float4(0.0f), b1 = float4(0.0f);
            float4 c0 = float4(0.0f), c1 = float4(0.0f);
            float4 e0 = float4(0.0f), e1 = float4(0.0f);
            #pragma clang loop unroll(full)
            for (int k_i = 0; k_i < 4; ++k_i) {
                const uint4 u0 = Loader::loadDownPart8(b, size_t(k_i * 4 + 0) * m_stride + base);
                const uint4 u1 = Loader::loadDownPart8(b, size_t(k_i * 4 + 1) * m_stride + base);
                const uint4 u2 = Loader::loadDownPart8(b, size_t(k_i * 4 + 2) * m_stride + base);
                const uint4 u3 = Loader::loadDownPart8(b, size_t(k_i * 4 + 3) * m_stride + base);
                a0 += float4(as_type<half4>(u0.xy)); a1 += float4(as_type<half4>(u0.zw));
                b0 += float4(as_type<half4>(u1.xy)); b1 += float4(as_type<half4>(u1.zw));
                c0 += float4(as_type<half4>(u2.xy)); c1 += float4(as_type<half4>(u2.zw));
                e0 += float4(as_type<half4>(u3.xy)); e1 += float4(as_type<half4>(u3.zw));
            }
            d0 = (a0 + b0) + (c0 + e0);
            d1 = (a1 + b1) + (c1 + e1);
        } else if (sk_cnt == 8) {
            const uint4 u0 = Loader::loadDownPart8(b, 0u * m_stride + base);
            const uint4 u1 = Loader::loadDownPart8(b, 1u * m_stride + base);
            const uint4 u2 = Loader::loadDownPart8(b, 2u * m_stride + base);
            const uint4 u3 = Loader::loadDownPart8(b, 3u * m_stride + base);
            const uint4 u4 = Loader::loadDownPart8(b, 4u * m_stride + base);
            const uint4 u5 = Loader::loadDownPart8(b, 5u * m_stride + base);
            const uint4 u6 = Loader::loadDownPart8(b, 6u * m_stride + base);
            const uint4 u7 = Loader::loadDownPart8(b, 7u * m_stride + base);
            d0 = ((float4(as_type<half4>(u0.xy)) + float4(as_type<half4>(u1.xy))) +
                  (float4(as_type<half4>(u2.xy)) + float4(as_type<half4>(u3.xy)))) +
                 ((float4(as_type<half4>(u4.xy)) + float4(as_type<half4>(u5.xy))) +
                  (float4(as_type<half4>(u6.xy)) + float4(as_type<half4>(u7.xy))));
            d1 = ((float4(as_type<half4>(u0.zw)) + float4(as_type<half4>(u1.zw))) +
                  (float4(as_type<half4>(u2.zw)) + float4(as_type<half4>(u3.zw)))) +
                 ((float4(as_type<half4>(u4.zw)) + float4(as_type<half4>(u5.zw))) +
                  (float4(as_type<half4>(u6.zw)) + float4(as_type<half4>(u7.zw))));
        } else if (sk_cnt == 4) {
            const uint4 u0 = Loader::loadDownPart8(b, 0u * m_stride + base);
            const uint4 u1 = Loader::loadDownPart8(b, 1u * m_stride + base);
            const uint4 u2 = Loader::loadDownPart8(b, 2u * m_stride + base);
            const uint4 u3 = Loader::loadDownPart8(b, 3u * m_stride + base);
            d0 = ((float4(as_type<half4>(u0.xy)) + float4(as_type<half4>(u1.xy))) +
                  float4(as_type<half4>(u2.xy))) + float4(as_type<half4>(u3.xy));
            d1 = ((float4(as_type<half4>(u0.zw)) + float4(as_type<half4>(u1.zw))) +
                  float4(as_type<half4>(u2.zw))) + float4(as_type<half4>(u3.zw));
        } else {
            for (int sk_i = 0; sk_i < sk_cnt; ++sk_i) {
                const uint4 u = Loader::loadDownPart8(b, size_t(sk_i) * m_stride + base);
                d0 += float4(as_type<half4>(u.xy));
                d1 += float4(as_type<half4>(u.zw));
            }
        }
        }

        const uint smask = tnx_sign_mask8(col_off);
        float4 sw0, sw1;
        if constexpr (FIXED_SK > 0) {
            sw0 = float4(
                metal::fast::divide(d0.x, 1.0f + metal::fast::exp(-d0.x)),
                metal::fast::divide(d0.y, 1.0f + metal::fast::exp(-d0.y)),
                metal::fast::divide(d0.z, 1.0f + metal::fast::exp(-d0.z)),
                metal::fast::divide(d0.w, 1.0f + metal::fast::exp(-d0.w)));
            sw1 = float4(
                metal::fast::divide(d1.x, 1.0f + metal::fast::exp(-d1.x)),
                metal::fast::divide(d1.y, 1.0f + metal::fast::exp(-d1.y)),
                metal::fast::divide(d1.z, 1.0f + metal::fast::exp(-d1.z)),
                metal::fast::divide(d1.w, 1.0f + metal::fast::exp(-d1.w)));
        } else {
            #pragma clang loop unroll(disable)
            for (int ri = 0; ri < 4; ++ri) {
                sw0[ri] = metal::fast::divide(d0[ri], 1.0f + metal::fast::exp(-d0[ri]));
                sw1[ri] = metal::fast::divide(d1[ri], 1.0f + metal::fast::exp(-d1[ri]));
            }
        }
        float4 v0 = float4(
            ((smask & 1u) != 0u) ? -sw0.x : sw0.x,
            (((smask >> 1u) & 1u) != 0u) ? -sw0.y : sw0.y,
            (((smask >> 2u) & 1u) != 0u) ? -sw0.z : sw0.z,
            (((smask >> 3u) & 1u) != 0u) ? -sw0.w : sw0.w);
        float4 v1 = float4(
            (((smask >> 4u) & 1u) != 0u) ? -sw1.x : sw1.x,
            (((smask >> 5u) & 1u) != 0u) ? -sw1.y : sw1.y,
            (((smask >> 6u) & 1u) != 0u) ? -sw1.z : sw1.z,
            (((smask >> 7u) & 1u) != 0u) ? -sw1.w : sw1.w);
        qs_hooks::tnx_hc_fwht256_scaled_f4(v0, v1, lane);

        const float4 am = metal::fast::max(metal::fast::abs(v0), metal::fast::abs(v1));
        const float t = metal::fast::max(metal::fast::max(am.x, am.y), metal::fast::max(am.z, am.w));
        const float a = metal::simd_max(t);
        const float sv = metal::fast::max(metal::precise::divide(a, 127.0f), FLOOR_S);
        const float inv = metal::precise::divide(1.0f, sv);
        const float4 s0 = metal::fast::clamp(metal::fast::rint(v0 * inv), float4(-127.0f), float4(127.0f));
        const float4 s1 = metal::fast::clamp(metal::fast::rint(v1 * inv), float4(-127.0f), float4(127.0f));
        const char4 q0 = char4(char(s0.x), char(s0.y), char(s0.z), char(s0.w));
        const char4 q1 = char4(char(s1.x), char(s1.y), char(s1.z), char(s1.w));
        Store::storeActQ(b, base, uint2(as_type<uint>(q0), as_type<uint>(q1)));
        if (lane == 0u) Store::storeActS(b, size_t(m_idx), sv);

        if constexpr (WITH_INJ) {
            constexpr int HC = TNX_HC_COUNT;
            const size_t inj_m_stride = size_t(m_rows) * size_t(HC);
            if (int(lane) < HC) {
                const int o_i = int(lane);
                float tot_i = 0.0f;
                for (int s_i = 0; s_i < HC; ++s_i) {
                    tot_i += Loader::loadInjPart(b, size_t(s_i) * inj_m_stride + size_t(m_idx) * size_t(HC) + size_t(o_i));
                }
                const float raw_bf = float(bfloat(tot_i));
                Store::storeInj(b, size_t(m_idx) * size_t(HC) + size_t(o_i), bfloat(metal::fast::divide(2.0f, 1.0f + metal::fast::exp(-raw_bf))));
            }
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_HC_SMALLM_SILU_QUANT_RF_CORE_QKH_HPP
