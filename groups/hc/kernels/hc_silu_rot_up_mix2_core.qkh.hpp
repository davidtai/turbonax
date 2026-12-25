// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Hyper-Connection Legacy 2-Launch Decode L2 Core
// (`HcSiluRotUpMix2Core`, `HC_MODE == 3`, `UP_VEC=1, UP_JHS=1, NSG=8, COL_SG=1, DEC_V2=1`).
//
// Exact 0-ULP KGDAG port of `src/qwen4/hc.metal` `HC_MODE == 3`:
//   - L44  `tnx_hc_silu_rot_up_mix2_inj` (`BM=4`)
//   - L61  `tnx_hc_silu_rot_up_mix2_inj` (`BM=1`)
//   - L205 `tnx_hc_silu_rot_up_mix2` (`BM=4`)
//   - L225 `tnx_hc_silu_rot_up_mix2` (`BM=1`)
//
// Grid: `(HIDDEN / NSG, M / BM, 1) = (256, M / BM, 1)` threadgroups, TG: `(256, 1, 1)` (`NSG = 8`).

#ifndef QS_HC_SILU_ROT_UP_MIX2_CORE_QKH_HPP
#define QS_HC_SILU_ROT_UP_MIX2_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#if !defined(TNX_HC_COUNT) || !defined(TNX_HC_HIDDEN)
#error "TNX_HC_{COUNT,HIDDEN} must be defined by turbonax-fusion-gen from groups/hc/src/graphs.zig"
#endif

static_assert(TNX_HC_COUNT == 4 && TNX_HC_HIDDEN == 2048, "HcSiluRotUpMix2Core serves HC=4, HIDDEN=2048");

#include "hc/hc_fwht256.qkh.hpp"

namespace qs_hooks {

template <int Bm, bool WithInj>
struct HcSiluRotUpMix2Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR int kBm = Bm;
    QS_STATIC_CONSTEXPR bool kWithInj = WithInj;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_down_part[(size_t)ctx.row_idx * 256u + (size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadUpWeights(
        QS_CONST_REF(Bindings) b,
        size_t wrow,
        uint part,
        thread uint4& wv0,
        thread uint4& wv1,
        thread float& up_sc
    ) {
        const device int8_t* up_q = reinterpret_cast<const device int8_t*>(b.qs__op_up_q);
        const device float* up_s = reinterpret_cast<const device float*>(b.qs__op_up_s);
        const device uint4* wq4 = reinterpret_cast<const device uint4*>(up_q + wrow * 256u);
        wv0 = wq4[part];
        wv1 = wq4[8u + part];
        up_sc = (part == 0u) ? float(up_s[wrow]) : 0.0f;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadN4Elem(
        QS_CONST_REF(Bindings) b,
        int m_row,
        uint h,
        uint j,
        uint part
    ) {
        if (part != 0u) return 0.0f;
        const device bfloat* n4 = reinterpret_cast<const device bfloat*>(b.qs__op_n4);
        return float(n4[(size_t(m_row) * 4u + size_t(h)) * size_t(TNX_HC_HIDDEN) + size_t(j)]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void sumDownPartRow(
        QS_CONST_REF(Bindings) b,
        int m_row,
        int n_parts,
        uint lane,
        thread float4& dp0,
        thread float4& dp1
    ) {
        const device float* down_part = reinterpret_cast<const device float*>(b.qs__op_down_part);
        dp0 = float4(0.0f);
        dp1 = float4(0.0f);
        for (int s_i = 0; s_i < n_parts; ++s_i) {
            const size_t dp_off = (size_t(m_row) * size_t(n_parts) + size_t(s_i)) * 256u + size_t(lane) * 8u;
            dp0 += *reinterpret_cast<const device float4*>(down_part + dp_off);
            dp1 += *reinterpret_cast<const device float4*>(down_part + dp_off + 4u);
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadInjPartElem(QS_CONST_REF(Bindings) b, size_t idx) {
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
struct HcSiluRotUpMix2Store {
    QS_STATIC_CONSTEXPR bool kWithInj = WithInj;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_mixed[(size_t)ctx.row_idx * size_t(TNX_HC_HIDDEN) + (size_t)ctx.col_idx] = qs_f32_to_bf16(v);
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeMixed(QS_CONST_REF(Bindings) b, int m_row, uint j, bfloat v) {
        device bfloat* mixed = reinterpret_cast<device bfloat*>(b.qs__op_mixed);
        mixed[size_t(m_row) * size_t(TNX_HC_HIDDEN) + size_t(j)] = v;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeInj(QS_CONST_REF(Bindings) b, int m_row, int o, bfloat v) {
        if constexpr (WithInj) {
            device bfloat* inj = reinterpret_cast<device bfloat*>(b.qs__op_inj);
            inj[size_t(m_row) * 4u + size_t(o)] = v;
        }
    }
#endif
};

struct HcSiluRotUpMix2Bm1NoInjLoader { typedef HcSiluRotUpMix2Loader<1, false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcSiluRotUpMix2Bm4NoInjLoader { typedef HcSiluRotUpMix2Loader<4, false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcSiluRotUpMix2Bm1InjLoader   { typedef HcSiluRotUpMix2Loader<1, true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcSiluRotUpMix2Bm4InjLoader   { typedef HcSiluRotUpMix2Loader<4, true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };

struct HcSiluRotUpMix2NoInjStore { typedef HcSiluRotUpMix2Store<false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };
struct HcSiluRotUpMix2InjStore   { typedef HcSiluRotUpMix2Store<true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };

} // namespace qs_hooks

namespace qs_cores {

struct HcSiluRotUpMix2Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return qs_u32(Binding::in_t::Impl::kBm) * 256u * 2u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) params,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t::Impl Loader;
        typedef typename Binding::store_t::Impl Store;
        constexpr int BM = Loader::kBm;
        constexpr int NSG = 8;
        constexpr int HC = TNX_HC_COUNT;

        const uint tg_x = QS_BLOCK_IDX_X();
        const uint tg_y = QS_BLOCK_IDX_Y();
        const uint sgid = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const int m_base = int(tg_y) * BM;
        if (m_base >= int(params.qs__op_m_rows)) return;

        const uint part = lane & 7u;
        const uint h = lane >> 3;
        const uint j = tg_x * uint(NSG) + sgid;
        const size_t wrow = size_t(j) * 4u + size_t(h);

        threadgroup bfloat* act_tg = reinterpret_cast<threadgroup bfloat*>(smem_raw);

        uint4 wv0, wv1;
        float up_sc;
        Loader::loadUpWeights(b, wrow, part, wv0, wv1, up_sc);

        float4 xnv = float4(0.0f);
        xnv.x = Loader::loadN4Elem(b, m_base + 0, h, j, part);
        if constexpr (BM >= 2) xnv.y = Loader::loadN4Elem(b, m_base + 1, h, j, part);
        if constexpr (BM >= 3) xnv.z = Loader::loadN4Elem(b, m_base + 2, h, j, part);
        if constexpr (BM >= 4) xnv.w = Loader::loadN4Elem(b, m_base + 3, h, j, part);

        const int n_parts = int(params.qs__op_n_parts);
        for (int m_i = int(sgid); m_i < BM; m_i += NSG) {
            const int m_row = m_base + m_i;
            float4 dp0, dp1;
            Loader::sumDownPartRow(b, m_row, n_parts, lane, dp0, dp1);
            const metal::vec<bfloat, 4> d0_v = metal::vec<bfloat, 4>(bfloat(dp0.x), bfloat(dp0.y), bfloat(dp0.z), bfloat(dp0.w));
            const metal::vec<bfloat, 4> d1_v = metal::vec<bfloat, 4>(bfloat(dp1.x), bfloat(dp1.y), bfloat(dp1.z), bfloat(dp1.w));
            const uint smask = tnx_sign_mask8(size_t(lane) * 8u);
            const float4 f0 = float4(d0_v);
            const float4 f1 = float4(d1_v);
            const float4 sw0 = float4(
                f0.x / (1.0f + metal::fast::exp(-f0.x)),
                f0.y / (1.0f + metal::fast::exp(-f0.y)),
                f0.z / (1.0f + metal::fast::exp(-f0.z)),
                f0.w / (1.0f + metal::fast::exp(-f0.w)));
            const float4 sw1 = float4(
                f1.x / (1.0f + metal::fast::exp(-f1.x)),
                f1.y / (1.0f + metal::fast::exp(-f1.y)),
                f1.z / (1.0f + metal::fast::exp(-f1.z)),
                f1.w / (1.0f + metal::fast::exp(-f1.w)));
            float4 act0 = float4(
                ((smask & 1u) != 0u) ? -sw0.x : sw0.x,
                (((smask >> 1u) & 1u) != 0u) ? -sw0.y : sw0.y,
                (((smask >> 2u) & 1u) != 0u) ? -sw0.z : sw0.z,
                (((smask >> 3u) & 1u) != 0u) ? -sw0.w : sw0.w);
            float4 act1 = float4(
                (((smask >> 4u) & 1u) != 0u) ? -sw1.x : sw1.x,
                (((smask >> 5u) & 1u) != 0u) ? -sw1.y : sw1.y,
                (((smask >> 6u) & 1u) != 0u) ? -sw1.z : sw1.z,
                (((smask >> 7u) & 1u) != 0u) ? -sw1.w : sw1.w);
            qs_hooks::tnx_hc_fwht256_scaled_f4(act0, act1, lane);
            const metal::vec<bfloat, 4> ab0 = metal::vec<bfloat, 4>(bfloat(act0.x), bfloat(act0.y), bfloat(act0.z), bfloat(act0.w));
            const metal::vec<bfloat, 4> ab1 = metal::vec<bfloat, 4>(bfloat(act1.x), bfloat(act1.y), bfloat(act1.z), bfloat(act1.w));
            *reinterpret_cast<threadgroup uint4*>(act_tg + size_t(m_i) * 256u + size_t(lane) * 8u) =
                uint4(as_type<uint2>(ab0), as_type<uint2>(ab1));
        }

        if constexpr (Loader::kWithInj) {
            if (tg_x == 0u) {
                const int inj_dim2 = int(params.qs__op_inj_dim2);
                if (inj_dim2 == HC * 8) {
                    for (int idx = int(sgid); idx < BM * HC; idx += NSG) {
                        const int m_row = m_base + idx / HC;
                        const int o = idx % HC;
                        float p_s = 0.0f;
                        for (uint k = lane; k < uint(HC * 8); k += 32u) {
                            p_s += Loader::loadInjPartElem(b, (size_t(m_row) * size_t(HC) + size_t(o)) * size_t(HC * 8) + size_t(k));
                        }
                        const float tot = metal::simd_sum(p_s);
                        if (lane == 0u) {
                            const float raw_bf = float(bfloat(tot));
                            Store::storeInj(b, m_row, o, bfloat(2.0f / (1.0f + metal::fast::exp(-raw_bf))));
                        }
                    }
                } else {
                    const uint tid_inj = sgid * 32u + lane;
                    if (tid_inj < uint(BM * HC)) {
                        const int m_i = int(tid_inj) / HC;
                        const int o = int(tid_inj) % HC;
                        const int m_row = m_base + m_i;
                        float tot = 0.0f;
                        #pragma clang loop unroll(full)
                        for (int s_idx = 0; s_idx < HC; ++s_idx) {
                            tot += Loader::loadInjPartElem(b, (size_t(m_row) * size_t(HC) + size_t(s_idx)) * size_t(HC) + size_t(o));
                        }
                        const float raw_bf = float(bfloat(tot));
                        Store::storeInj(b, m_row, o, bfloat(2.0f / (1.0f + metal::fast::exp(-raw_bf))));
                    }
                }
            }
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        float4 acc_v = float4(0.0f);

        #define TNX_HC3_ACC_ROW(r_, k0_)                                                                 \
            do {                                                                                         \
                const threadgroup uint4* ap4_ = reinterpret_cast<const threadgroup uint4*>(act_tg + size_t(r_) * 256u + (k0_)); \
                const uint4 av0_ = ap4_[0], av1_ = ap4_[1];                                              \
                acc_v[r_] += metal::dot(w0, float4(as_type<metal::vec<bfloat, 4>>(av0_.xy))) +           \
                             metal::dot(w1, float4(as_type<metal::vec<bfloat, 4>>(av0_.zw))) +           \
                             metal::dot(w2, float4(as_type<metal::vec<bfloat, 4>>(av1_.xy))) +           \
                             metal::dot(w3, float4(as_type<metal::vec<bfloat, 4>>(av1_.zw)));            \
            } while (0)

        {
            const uint k0 = part * 16u;
            const char4 c0 = as_type<char4>(wv0.x), c1 = as_type<char4>(wv0.y);
            const char4 c2 = as_type<char4>(wv0.z), c3 = as_type<char4>(wv0.w);
            const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
            const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
            const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
            const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
            TNX_HC3_ACC_ROW(0, k0);
            if constexpr (BM >= 2) TNX_HC3_ACC_ROW(1, k0);
            if constexpr (BM >= 3) TNX_HC3_ACC_ROW(2, k0);
            if constexpr (BM >= 4) TNX_HC3_ACC_ROW(3, k0);
        }
        {
            const uint k0 = 128u + part * 16u;
            const char4 c0 = as_type<char4>(wv1.x), c1 = as_type<char4>(wv1.y);
            const char4 c2 = as_type<char4>(wv1.z), c3 = as_type<char4>(wv1.w);
            const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
            const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
            const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
            const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
            TNX_HC3_ACC_ROW(0, k0);
            if constexpr (BM >= 2) TNX_HC3_ACC_ROW(1, k0);
            if constexpr (BM >= 3) TNX_HC3_ACC_ROW(2, k0);
            if constexpr (BM >= 4) TNX_HC3_ACC_ROW(3, k0);
        }
        #undef TNX_HC3_ACC_ROW

        #define TNX_HC3_EMIT_ROW(r_)                                                  \
            do {                                                                      \
                float a_ = acc_v[r_];                                                 \
                a_ += metal::simd_shuffle_xor(a_, ushort(1));                         \
                a_ += metal::simd_shuffle_xor(a_, ushort(2));                         \
                a_ += metal::simd_shuffle_xor(a_, ushort(4));                         \
                float mv_ = 0.0f;                                                     \
                if (part == 0u) {                                                     \
                    const float sig_ = 1.0f / (1.0f + metal::fast::exp(-(a_ * up_sc))); \
                    mv_ = sig_ * xnv[r_];                                             \
                }                                                                     \
                mv_ += metal::simd_shuffle_xor(mv_, ushort(8));                       \
                mv_ += metal::simd_shuffle_xor(mv_, ushort(16));                      \
                if (lane == 0u) {                                                     \
                    Store::storeMixed(b, m_base + (r_), j, bfloat(mv_ * 0.25f));      \
                }                                                                     \
            } while (0)

        TNX_HC3_EMIT_ROW(0);
        if constexpr (BM >= 2) TNX_HC3_EMIT_ROW(1);
        if constexpr (BM >= 3) TNX_HC3_EMIT_ROW(2);
        if constexpr (BM >= 4) TNX_HC3_EMIT_ROW(3);
        #undef TNX_HC3_EMIT_ROW
#else
        (void)b;
        (void)params;
        (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // QS_HC_SILU_ROT_UP_MIX2_CORE_QKH_HPP
