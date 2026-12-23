// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Hyper-Connection Prefill SiLU+FWHT256+INT8-RF Reduce Core
// (`HcSiluQuantRfPartCore`) and hooks.
//
// Fused prefill Hyper-Connection Launch 2 (`HC_MODE == 5`, `HC_SUM_PARTIALS=1`, `PART_F16=1`,
// `HC5_FAST=0`):
//   - Reduces `down_part [sk_cnt, M, 256]` f16 in F32 (exact pairwise tree when `sk_cnt == 4`)
//   - Applies F32 SiLU (`a / (1 + fast::exp(-a))`), SplitMix64 sign, H=256 FWHT, INT8-RF quant
//     -> `(act_q [M, 256] i8, act_s [M] f32)`
//   - Optional `inj_part [sk_cnt, M, 4]` f32 reduction -> `inj [1, M, 4, 1]` bf16.
//
// Exact 0-ULP equivalence with verbatim `src/qwen4/hc.metal` (`HC_MODE == 5`,
// `tnx_hc_silu_quant_rf_part_inj_f16` L130; plus `no_inj` variant).
// Zero threadgroup memory (`smem_bytes() == 0`), zero barriers, zero private stack allocas.
//
// Swappable KGDAG slots (zero direct buffer accesses in core):
//   - `Binding::in_t`    (`HcSiluQuantRfPartLoader<WithInj>`)
//   - `Binding::store_t` (`HcSiluQuantRfPartStore<WithInj>`)
//
// Grid: `(ceilDiv(M, 4), 1, 1)` threadgroups, Threadgroup: `(128, 1, 1)` (4 rows/TG, 1 SG/row).
// Requires `qs_kernel.h` prepended at build time.

#ifndef QS_HC_SILU_QUANT_RF_PART_CORE_QKH_HPP
#define QS_HC_SILU_QUANT_RF_PART_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#if !defined(TNX_HC_COUNT)
#error "TNX_HC_COUNT must be defined by turbonax-fusion-gen from groups/hc/src/graphs.zig"
#endif

static_assert(TNX_HC_COUNT == 4, "HcSiluQuantRfPartCore serves HC == 4");

namespace qs_hooks {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
static QS_DEVICE QS_FORCEINLINE void tnx_hc5_fwht256_scaled(
    thread float& v0,
    thread float& v1,
    thread float& v2,
    thread float& v3,
    thread float& v4,
    thread float& v5,
    thread float& v6,
    thread float& v7,
    uint lane
) {
    { float p = v0, q = v1; v0 = p + q; v1 = p - q; }
    { float p = v2, q = v3; v2 = p + q; v3 = p - q; }
    { float p = v4, q = v5; v4 = p + q; v5 = p - q; }
    { float p = v6, q = v7; v6 = p + q; v7 = p - q; }
    { float p = v0, q = v2; v0 = p + q; v2 = p - q; }
    { float p = v1, q = v3; v1 = p + q; v3 = p - q; }
    { float p = v4, q = v6; v4 = p + q; v6 = p - q; }
    { float p = v5, q = v7; v5 = p + q; v7 = p - q; }
    { float p = v0, q = v4; v0 = p + q; v4 = p - q; }
    { float p = v1, q = v5; v1 = p + q; v5 = p - q; }
    { float p = v2, q = v6; v2 = p + q; v6 = p - q; }
    { float p = v3, q = v7; v3 = p + q; v7 = p - q; }
    #define TNX_HC5_XOR(lb_)                                                            \
      do {                                                                              \
        const bool neg_ = ((lane & uint(lb_)) != 0u);                                   \
        const float o0_ = metal::simd_shuffle_xor(v0, ushort(lb_)); v0 = neg_ ? (o0_ - v0) : (v0 + o0_); \
        const float o1_ = metal::simd_shuffle_xor(v1, ushort(lb_)); v1 = neg_ ? (o1_ - v1) : (v1 + o1_); \
        const float o2_ = metal::simd_shuffle_xor(v2, ushort(lb_)); v2 = neg_ ? (o2_ - v2) : (v2 + o2_); \
        const float o3_ = metal::simd_shuffle_xor(v3, ushort(lb_)); v3 = neg_ ? (o3_ - v3) : (v3 + o3_); \
        const float o4_ = metal::simd_shuffle_xor(v4, ushort(lb_)); v4 = neg_ ? (o4_ - v4) : (v4 + o4_); \
        const float o5_ = metal::simd_shuffle_xor(v5, ushort(lb_)); v5 = neg_ ? (o5_ - v5) : (v5 + o5_); \
        const float o6_ = metal::simd_shuffle_xor(v6, ushort(lb_)); v6 = neg_ ? (o6_ - v6) : (v6 + o6_); \
        const float o7_ = metal::simd_shuffle_xor(v7, ushort(lb_)); v7 = neg_ ? (o7_ - v7) : (v7 + o7_); \
      } while (0)
    TNX_HC5_XOR(1);
    TNX_HC5_XOR(2);
    TNX_HC5_XOR(4);
    TNX_HC5_XOR(8);
    TNX_HC5_XOR(16);
    #undef TNX_HC5_XOR
    const float inv_s256 = as_type<float>(0x3D800000u);
    v0 *= inv_s256; v1 *= inv_s256; v2 *= inv_s256; v3 *= inv_s256;
    v4 *= inv_s256; v5 *= inv_s256; v6 *= inv_s256; v7 *= inv_s256;
}
#endif

template <bool WithInj>
struct HcSiluQuantRfPartLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kWithInj = WithInj;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_f16_to_f32(ctx.qs__op_down_part[(size_t)ctx.row_idx * 256u + (size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadDownPartSum(
        QS_CONST_REF(Bindings) b,
        int sk_cnt,
        size_t m_stride,
        size_t base,
        thread float4& d0,
        thread float4& d1
    ) {
        const device half* down_part = reinterpret_cast<const device half*>(b.qs__op_down_part);
        if (sk_cnt == 4) {
            const uint4 u0 = *reinterpret_cast<const device uint4*>(down_part + base);
            const uint4 u1 = *reinterpret_cast<const device uint4*>(down_part + m_stride + base);
            const uint4 u2 = *reinterpret_cast<const device uint4*>(down_part + 2u * m_stride + base);
            const uint4 u3 = *reinterpret_cast<const device uint4*>(down_part + 3u * m_stride + base);
            d0 = (float4(as_type<half4>(u0.xy)) + float4(as_type<half4>(u1.xy))) +
                 (float4(as_type<half4>(u2.xy)) + float4(as_type<half4>(u3.xy)));
            d1 = (float4(as_type<half4>(u0.zw)) + float4(as_type<half4>(u1.zw))) +
                 (float4(as_type<half4>(u2.zw)) + float4(as_type<half4>(u3.zw)));
        } else if (sk_cnt == 2) {
            const uint4 u0 = *reinterpret_cast<const device uint4*>(down_part + base);
            const uint4 u1 = *reinterpret_cast<const device uint4*>(down_part + m_stride + base);
            d0 = float4(as_type<half4>(u0.xy)) + float4(as_type<half4>(u1.xy));
            d1 = float4(as_type<half4>(u0.zw)) + float4(as_type<half4>(u1.zw));
        } else {
            d0 = float4(0.0f);
            d1 = float4(0.0f);
            for (int sk = 0; sk < sk_cnt; ++sk) {
                const uint4 u = *reinterpret_cast<const device uint4*>(down_part + size_t(sk) * m_stride + base);
                d0 += float4(as_type<half4>(u.xy));
                d1 += float4(as_type<half4>(u.zw));
            }
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadInjPartSum(
        QS_CONST_REF(Bindings) b,
        int sk_cnt,
        int m_tot,
        int m_idx,
        int o
    ) {
        if constexpr (WithInj) {
            const device float* inj_part = reinterpret_cast<const device float*>(b.qs__op_inj_part);
            const size_t inj_m_stride = size_t(m_tot) * size_t(TNX_HC_COUNT);
            float tot = 0.0f;
            for (int sk = 0; sk < sk_cnt; ++sk) {
                tot += inj_part[size_t(sk) * inj_m_stride + size_t(m_idx) * size_t(TNX_HC_COUNT) + size_t(o)];
            }
            return tot;
        } else {
            return 0.0f;
        }
    }
#endif
};

template <bool WithInj>
struct HcSiluQuantRfPartStore {
    QS_STATIC_CONSTEXPR bool kWithInj = WithInj;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const float clamped = (v < -127.0f) ? -127.0f : ((v > 127.0f) ? 127.0f : v);
        const qs_i8 q = (qs_i8)(int)(clamped >= 0.0f ? (clamped + 0.5f) : (clamped - 0.5f));
        ctx.qs__op_act_q[(size_t)ctx.row_idx * 256u + (size_t)ctx.col_idx] = q;
        return q;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeAct(
        QS_CONST_REF(Bindings) b,
        size_t base,
        int m_idx,
        uint lane,
        char4 q0,
        char4 q1,
        float sv
    ) {
        device char* act_q = reinterpret_cast<device char*>(b.qs__op_act_q);
        device float* act_s = reinterpret_cast<device float*>(b.qs__op_act_s);
        *reinterpret_cast<device uint2*>(act_q + base) = uint2(as_type<uint>(q0), as_type<uint>(q1));
        if (lane == 0u) act_s[m_idx] = sv;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeInj(
        QS_CONST_REF(Bindings) b,
        int m_idx,
        int o,
        bfloat val
    ) {
        if constexpr (WithInj) {
            device bfloat* inj = reinterpret_cast<device bfloat*>(b.qs__op_inj);
            inj[size_t(m_idx) * size_t(TNX_HC_COUNT) + size_t(o)] = val;
        }
    }
#endif
};

struct HcSiluQuantRfPartNoInjLoader   { typedef HcSiluQuantRfPartLoader<false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcSiluQuantRfPartWithInjLoader { typedef HcSiluQuantRfPartLoader<true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcSiluQuantRfPartNoInjStore    { typedef HcSiluQuantRfPartStore<false>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE qs_i8 apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };
struct HcSiluQuantRfPartWithInjStore  { typedef HcSiluQuantRfPartStore<true>   Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE qs_i8 apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };

} // namespace qs_hooks

namespace qs_cores {

template <typename StoreT>
struct qs_hc5_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_hc5_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

struct HcSiluQuantRfPartCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 0u;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) params
        QS_METAL_MIN_ATTRS
    ) {
        const qs_u32 tg_x = QS_BLOCK_IDX_X();
        const qs_u32 sgid = QS_HW_WARP_ID();
        const qs_u32 lane = QS_HW_LANE_ID();
        typedef typename Binding::in_t::Impl Loader;
        typedef typename qs_hc5_unwrap_store<typename Binding::store_t>::type::Impl Store;
        static_assert(Loader::kWithInj == Store::kWithInj, "HcSiluQuantRfPartCore loader/store kWithInj mismatch");

        constexpr float FLOOR_S = 1e-20f;
        const int M = int(params.qs__op_m_rows);
        const int sk_cnt = int(params.qs__op_sk_cnt);
        const int m_idx = int(tg_x) * 4 + int(sgid);
        if (m_idx >= M) return;

        const size_t m_stride = size_t(M) * 256u;
        const size_t base = size_t(m_idx) * 256u + size_t(lane) * 8u;

        float4 d0, d1;
        Loader::loadDownPartSum(b, sk_cnt, m_stride, base, d0, d1);

        const uint smask = tnx_sign_mask8(size_t(lane) * 8u);
        const float sw0 = d0[0] / (1.0f + metal::fast::exp(-d0[0]));
        const float sw1 = d0[1] / (1.0f + metal::fast::exp(-d0[1]));
        const float sw2 = d0[2] / (1.0f + metal::fast::exp(-d0[2]));
        const float sw3 = d0[3] / (1.0f + metal::fast::exp(-d0[3]));
        const float sw4 = d1[0] / (1.0f + metal::fast::exp(-d1[0]));
        const float sw5 = d1[1] / (1.0f + metal::fast::exp(-d1[1]));
        const float sw6 = d1[2] / (1.0f + metal::fast::exp(-d1[2]));
        const float sw7 = d1[3] / (1.0f + metal::fast::exp(-d1[3]));

        float v0 = ((smask & 1u) != 0u) ? -sw0 : sw0;
        float v1 = (((smask >> 1u) & 1u) != 0u) ? -sw1 : sw1;
        float v2 = (((smask >> 2u) & 1u) != 0u) ? -sw2 : sw2;
        float v3 = (((smask >> 3u) & 1u) != 0u) ? -sw3 : sw3;
        float v4 = (((smask >> 4u) & 1u) != 0u) ? -sw4 : sw4;
        float v5 = (((smask >> 5u) & 1u) != 0u) ? -sw5 : sw5;
        float v6 = (((smask >> 6u) & 1u) != 0u) ? -sw6 : sw6;
        float v7 = (((smask >> 7u) & 1u) != 0u) ? -sw7 : sw7;

        qs_hooks::tnx_hc5_fwht256_scaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);

        float t = 0.0f;
        t = metal::max(t, metal::abs(v0));
        t = metal::max(t, metal::abs(v1));
        t = metal::max(t, metal::abs(v2));
        t = metal::max(t, metal::abs(v3));
        t = metal::max(t, metal::abs(v4));
        t = metal::max(t, metal::abs(v5));
        t = metal::max(t, metal::abs(v6));
        t = metal::max(t, metal::abs(v7));
        const float a = metal::simd_max(t);
        const float sv = metal::max(metal::precise::divide(a, 127.0f), FLOOR_S);
        const float inv = metal::precise::divide(1.0f, sv);

        const char4 q0(
            char(metal::clamp(metal::rint(v0 * inv), -127.0f, 127.0f)),
            char(metal::clamp(metal::rint(v1 * inv), -127.0f, 127.0f)),
            char(metal::clamp(metal::rint(v2 * inv), -127.0f, 127.0f)),
            char(metal::clamp(metal::rint(v3 * inv), -127.0f, 127.0f)));
        const char4 q1(
            char(metal::clamp(metal::rint(v4 * inv), -127.0f, 127.0f)),
            char(metal::clamp(metal::rint(v5 * inv), -127.0f, 127.0f)),
            char(metal::clamp(metal::rint(v6 * inv), -127.0f, 127.0f)),
            char(metal::clamp(metal::rint(v7 * inv), -127.0f, 127.0f)));

        Store::storeAct(b, base, m_idx, lane, q0, q1, sv);

        if constexpr (Loader::kWithInj) {
            if (int(lane) < TNX_HC_COUNT) {
                const int o = int(lane);
                const float tot = Loader::loadInjPartSum(b, sk_cnt, M, m_idx, o);
                const float raw_bf = float(bfloat(tot));
                Store::storeInj(b, m_idx, o, bfloat(2.0f / (1.0f + metal::fast::exp(-raw_bf))));
            }
        }
    }
#endif
};

} // namespace qs_cores

#endif // QS_HC_SILU_QUANT_RF_PART_CORE_QKH_HPP
