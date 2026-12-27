// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Hyper-Connection Small-M Norm+Quant Core (`HcSmallMNormQuantCore`).
//
// Exact 0-ULP KGDAG port of `src/qwen4/hc.metal` `HC_MODE == 21`:
//   - L280 `tnx_hc_smallm_norm_quant_inj`
//   - L281 `tnx_hc_smallm_norm_quant_write`
//   - L282 `tnx_hc_smallm_norm_quant_write_inj`
//   - plus `{no_write, no_inj}` base variant
//
// Parallel `(HC, M)` threadgroup grid (`NSG = 8`, `TG = (256, 1, 1)`):
//   optional deferred `hcWrite` -> per-stream RMSNorm (`inv_rms [M, HC] f32`)
//   -> `norm_w` -> SplitMix64 sign -> H=256 FWHT -> INT8-B256F quant (`xq`, `xs`)
//   -> optional `inj_part [HC, M, HC] f32`.

#ifndef QS_HC_SMALLM_NORM_QUANT_CORE_QKH_HPP
#define QS_HC_SMALLM_NORM_QUANT_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#if !defined(TNX_HC_COUNT) || !defined(TNX_HC_HIDDEN) || !defined(TNX_HC_EPS_BITS)
#error "TNX_HC_{COUNT,HIDDEN,EPS_BITS} must be defined by turbonax-fusion-gen from groups/hc/src/graphs.zig"
#endif

static_assert(TNX_HC_COUNT == 4, "HcSmallMNormQuantCore serves HC == 4");
static_assert(TNX_HC_HIDDEN == 2048, "HcSmallMNormQuantCore serves HIDDEN == 2048");

#include "hc/hc_fwht256.qkh.hpp"

namespace qs_hooks {

template <bool WithWrite, bool WithInj>
struct HcSmallMNormQuantLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR bool kWithWrite = WithWrite;
    QS_STATIC_CONSTEXPR bool kWithInj = WithInj;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_h_in[(size_t)ctx.row_idx * (size_t)(TNX_HC_COUNT * TNX_HC_HIDDEN) + (size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 loadHIn(QS_CONST_REF(Bindings) b, size_t off) {
        const device bfloat* p = reinterpret_cast<const device bfloat*>(b.qs__op_h_in);
        return *reinterpret_cast<const device uint4*>(p + off);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 loadPrevOut(QS_CONST_REF(Bindings) b, size_t off) {
        if constexpr (WithWrite) {
            const device bfloat* p = reinterpret_cast<const device bfloat*>(b.qs__op_prev_out);
            return *reinterpret_cast<const device uint4*>(p + off);
        } else {
            return uint4(0u);
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadPrevInj(QS_CONST_REF(Bindings) b, size_t idx) {
        if constexpr (WithWrite) {
            const device bfloat* p = reinterpret_cast<const device bfloat*>(b.qs__op_prev_inj);
            return float(p[idx]);
        } else {
            return 0.0f;
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 loadNormW(QS_CONST_REF(Bindings) b, size_t off) {
        const device bfloat* p = reinterpret_cast<const device bfloat*>(b.qs__op_norm_w);
        return *reinterpret_cast<const device uint4*>(p + off);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadInjW(
        QS_CONST_REF(Bindings) b,
        size_t off,
        thread uint4& iw0,
        thread uint4& iw1,
        thread uint4& iw2,
        thread uint4& iw3
    ) {
        if constexpr (WithInj) {
            const device bfloat* p = reinterpret_cast<const device bfloat*>(b.qs__op_inj_w);
            const device uint4* iw_ptr = reinterpret_cast<const device uint4*>(p + off * 4u);
            iw0 = iw_ptr[0];
            iw1 = iw_ptr[1];
            iw2 = iw_ptr[2];
            iw3 = iw_ptr[3];
        } else {
            iw0 = uint4(0u);
            iw1 = uint4(0u);
            iw2 = uint4(0u);
            iw3 = uint4(0u);
        }
    }
#endif
};

template <bool WithWrite, bool WithInj>
struct HcSmallMNormQuantStore {
    QS_STATIC_CONSTEXPR bool kWithWrite = WithWrite;
    QS_STATIC_CONSTEXPR bool kWithInj = WithInj;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_inv_rms[(size_t)ctx.row_idx * (size_t)TNX_HC_COUNT + (size_t)ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeHNext(QS_CONST_REF(Bindings) b, size_t off, uint4 v) {
        if constexpr (WithWrite) {
            device bfloat* p = reinterpret_cast<device bfloat*>(b.qs__op_h_next);
            *reinterpret_cast<device uint4*>(p + off) = v;
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeInvRms(QS_CONST_REF(Bindings) b, size_t idx, float v) {
        device float* p = reinterpret_cast<device float*>(b.qs__op_inv_rms);
        p[idx] = v;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeXq(QS_CONST_REF(Bindings) b, size_t off, uint2 v) {
        device int8_t* p = reinterpret_cast<device int8_t*>(b.qs__op_xq);
        *reinterpret_cast<device uint2*>(p + off) = v;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeXs(QS_CONST_REF(Bindings) b, size_t idx, float v) {
        device float* p = reinterpret_cast<device float*>(b.qs__op_xs);
        p[idx] = v;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeInjPart(QS_CONST_REF(Bindings) b, size_t idx, float v) {
        if constexpr (WithInj) {
            device float* p = reinterpret_cast<device float*>(b.qs__op_inj_part);
            p[idx] = v;
        }
    }
#endif
};

struct HcSmallMNormQuantNoWriteNoInjLoader { typedef HcSmallMNormQuantLoader<false, false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcSmallMNormQuantNoWriteInjLoader   { typedef HcSmallMNormQuantLoader<false, true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcSmallMNormQuantWriteNoInjLoader   { typedef HcSmallMNormQuantLoader<true,  false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcSmallMNormQuantWriteInjLoader     { typedef HcSmallMNormQuantLoader<true,  true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };

struct HcSmallMNormQuantNoWriteNoInjStore { typedef HcSmallMNormQuantStore<false, false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };
struct HcSmallMNormQuantNoWriteInjStore   { typedef HcSmallMNormQuantStore<false, true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };
struct HcSmallMNormQuantWriteNoInjStore   { typedef HcSmallMNormQuantStore<true,  false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };
struct HcSmallMNormQuantWriteInjStore     { typedef HcSmallMNormQuantStore<true,  true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };

} // namespace qs_hooks

namespace qs_cores {

struct HcSmallMNormQuantCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return Binding::in_t::Impl::kWithInj ? 160u : 32u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t::Impl Loader;
        typedef typename Binding::store_t::Impl Store;
        constexpr bool WITH_WRITE = Loader::kWithWrite;
        constexpr bool WITH_INJ = Loader::kWithInj;
        constexpr int HC = TNX_HC_COUNT;
        constexpr int HIDDEN = TNX_HC_HIDDEN;
        constexpr int NSG = 8;
        constexpr int NB_STREAM = HIDDEN / 256; // 8
        constexpr float FLOOR_S = 1e-20f;

        const int m_rows = int(p.qs__op_m_rows);
        const int s_idx = int(QS_BLOCK_IDX_X());
        const int m_idx = int(QS_BLOCK_IDX_Y());
        if (s_idx >= HC || m_idx >= m_rows) return;

        const uint sgid = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = sgid * 32u + lane;

        const size_t stream_off = (size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN);
        const size_t nw_off = size_t(s_idx) * size_t(HIDDEN);
        const size_t k_loc = size_t(sgid) * 256u + size_t(lane) * 8u;

        const uint4 hu = Loader::loadHIn(b, stream_off + k_loc);
        const metal::vec<bfloat, 4> h0 = as_type<metal::vec<bfloat, 4>>(hu.xy);
        const metal::vec<bfloat, 4> h1 = as_type<metal::vec<bfloat, 4>>(hu.zw);

        float4 f0, f1;
        if constexpr (WITH_WRITE) {
            const size_t out_off = size_t(m_idx) * size_t(HIDDEN);
            const float inj_s = Loader::loadPrevInj(b, size_t(m_idx) * size_t(HC) + size_t(s_idx));
            const uint4 pu = Loader::loadPrevOut(b, out_off + k_loc);
            const float4 p0 = float4(as_type<metal::vec<bfloat, 4>>(pu.xy));
            const float4 p1 = float4(as_type<metal::vec<bfloat, 4>>(pu.zw));
            const metal::vec<bfloat, 4> w0 = metal::vec<bfloat, 4>(metal::fma(p0, float4(inj_s), float4(h0)));
            const metal::vec<bfloat, 4> w1 = metal::vec<bfloat, 4>(metal::fma(p1, float4(inj_s), float4(h1)));
            Store::storeHNext(b, stream_off + k_loc, uint4(as_type<uint2>(w0), as_type<uint2>(w1)));
            f0 = float4(w0);
            f1 = float4(w1);
        } else {
            f0 = float4(h0);
            f1 = float4(h1);
        }

        const float sum_sq = metal::dot(f0, f0) + metal::dot(f1, f1);
        threadgroup float* red = reinterpret_cast<threadgroup float*>(smem_raw);
        const float ss_sg = metal::simd_sum(sum_sq);
        if (lane == 0u) red[sgid] = ss_sg;
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        float total_sq = 0.0f;
        #pragma clang loop unroll(full)
        for (int g_i = 0; g_i < NSG; ++g_i) total_sq += red[g_i];
        const float eps = as_type<float>(uint(TNX_HC_EPS_BITS));
        const float inv_rms = metal::fast::rsqrt(metal::fma(total_sq, 1.0f / float(HIDDEN), eps));
        if (tid == 0u) Store::storeInvRms(b, size_t(m_idx) * size_t(HC) + size_t(s_idx), inv_rms);

        const uint4 nwu = Loader::loadNormW(b, nw_off + k_loc);
        const metal::vec<bfloat, 4> nw0 = as_type<metal::vec<bfloat, 4>>(nwu.xy);
        const metal::vec<bfloat, 4> nw1 = as_type<metal::vec<bfloat, 4>>(nwu.zw);
        const uint smask = tnx_sign_mask8(nw_off + k_loc);

        const metal::vec<bfloat, 4> n4_0 = metal::vec<bfloat, 4>(
            bfloat(float(bfloat(f0.x * inv_rms)) * float(nw0.x)),
            bfloat(float(bfloat(f0.y * inv_rms)) * float(nw0.y)),
            bfloat(float(bfloat(f0.z * inv_rms)) * float(nw0.z)),
            bfloat(float(bfloat(f0.w * inv_rms)) * float(nw0.w)));
        const metal::vec<bfloat, 4> n4_1 = metal::vec<bfloat, 4>(
            bfloat(float(bfloat(f1.x * inv_rms)) * float(nw1.x)),
            bfloat(float(bfloat(f1.y * inv_rms)) * float(nw1.y)),
            bfloat(float(bfloat(f1.z * inv_rms)) * float(nw1.z)),
            bfloat(float(bfloat(f1.w * inv_rms)) * float(nw1.w)));
        float4 rv0 = float4(
            ((smask & 1u) != 0u) ? -float(n4_0.x) : float(n4_0.x),
            (((smask >> 1u) & 1u) != 0u) ? -float(n4_0.y) : float(n4_0.y),
            (((smask >> 2u) & 1u) != 0u) ? -float(n4_0.z) : float(n4_0.z),
            (((smask >> 3u) & 1u) != 0u) ? -float(n4_0.w) : float(n4_0.w));
        float4 rv1 = float4(
            (((smask >> 4u) & 1u) != 0u) ? -float(n4_1.x) : float(n4_1.x),
            (((smask >> 5u) & 1u) != 0u) ? -float(n4_1.y) : float(n4_1.y),
            (((smask >> 6u) & 1u) != 0u) ? -float(n4_1.z) : float(n4_1.z),
            (((smask >> 7u) & 1u) != 0u) ? -float(n4_1.w) : float(n4_1.w));

        float4 ia = float4(0.0f);
        if constexpr (WITH_INJ) {
            uint4 iw0, iw1, iw2, iw3;
            Loader::loadInjW(b, nw_off + k_loc, iw0, iw1, iw2, iw3);
            ia = metal::fma(float4(float(n4_0.x)), float4(as_type<metal::vec<bfloat, 4>>(iw0.xy)), ia);
            ia = metal::fma(float4(float(n4_0.y)), float4(as_type<metal::vec<bfloat, 4>>(iw0.zw)), ia);
            ia = metal::fma(float4(float(n4_0.z)), float4(as_type<metal::vec<bfloat, 4>>(iw1.xy)), ia);
            ia = metal::fma(float4(float(n4_0.w)), float4(as_type<metal::vec<bfloat, 4>>(iw1.zw)), ia);
            ia = metal::fma(float4(float(n4_1.x)), float4(as_type<metal::vec<bfloat, 4>>(iw2.xy)), ia);
            ia = metal::fma(float4(float(n4_1.y)), float4(as_type<metal::vec<bfloat, 4>>(iw2.zw)), ia);
            ia = metal::fma(float4(float(n4_1.z)), float4(as_type<metal::vec<bfloat, 4>>(iw3.xy)), ia);
            ia = metal::fma(float4(float(n4_1.w)), float4(as_type<metal::vec<bfloat, 4>>(iw3.zw)), ia);
        }

        qs_hooks::tnx_hc_fwht256_scaled_f4(rv0, rv1, lane);
        const float4 am0 = metal::fast::abs(rv0);
        const float4 am1 = metal::fast::abs(rv1);
        const float4 am = metal::fast::max(am0, am1);
        const float t_max = metal::fast::max(metal::fast::max(am.x, am.y), metal::fast::max(am.z, am.w));
        const float a_max = metal::simd_max(t_max);
        const float sv = metal::fast::max(metal::precise::divide(a_max, 127.0f), FLOOR_S);
        const float inv_s = metal::precise::divide(1.0f, sv);
        const float4 s0 = metal::fast::clamp(metal::fast::rint(rv0 * inv_s), float4(-127.0f), float4(127.0f));
        const float4 s1 = metal::fast::clamp(metal::fast::rint(rv1 * inv_s), float4(-127.0f), float4(127.0f));
        const char4 q0 = char4(char(s0.x), char(s0.y), char(s0.z), char(s0.w));
        const char4 q1 = char4(char(s1.x), char(s1.y), char(s1.z), char(s1.w));
        Store::storeXq(b, stream_off + k_loc, uint2(as_type<uint>(q0), as_type<uint>(q1)));
        if (lane == 0u) {
            Store::storeXs(b, size_t(s_idx * NB_STREAM + int(sgid)) * size_t(m_rows) + size_t(m_idx), sv);
        }

        if constexpr (WITH_INJ) {
            threadgroup float* red_inj = reinterpret_cast<threadgroup float*>(smem_raw + NSG * sizeof(float));
            #pragma clang loop unroll(full)
            for (int o_i = 0; o_i < HC; ++o_i) {
                const float ss_i = metal::simd_sum(ia[o_i]);
                if (lane == 0u) red_inj[int(sgid) * HC + o_i] = ss_i;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (tid < uint(HC)) {
                const int o_i = int(tid);
                float tot_inj = 0.0f;
                #pragma clang loop unroll(full)
                for (int g_i = 0; g_i < NSG; ++g_i) tot_inj += red_inj[g_i * HC + o_i];
                Store::storeInjPart(b, (size_t(s_idx) * size_t(m_rows) + size_t(m_idx)) * size_t(HC) + size_t(o_i), tot_inj);
            }
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_HC_SMALLM_NORM_QUANT_CORE_QKH_HPP
