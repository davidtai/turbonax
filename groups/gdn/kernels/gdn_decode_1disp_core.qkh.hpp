// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Single-Dispatch M=1 Linear GDN Decode Core (`GdnDecode1DispCore`).
//
// Restored verbatim for `TL == 1` from `db72ef09^` (`turbonax#183` measured 2-dispatch
// `split4_tl1` `+11.3%` slower than 1-dispatch `GdnDecode1DispCore` at `TL == 1` on M5 Ultra;
// `db72ef09` removed it in the bulk legacy cleanup rather than for a defect).
//
// Fuses `GdnStepSplit4Core (TL=1)` + `GdnNormGateUnifiedCore (.fwht256_rot)` into ONE launch:
//   conv1d(k=4) + SiLU + Q/K L2-RMSNorm + a/b HINT gate + linear BF16 state recurrence
//   + per-head RMSNorm(128) * norm_w * sigmoid(z) + SplitMix64 LUT + H=256 FWHT -> x_rot [1, 4096],
//   conv_out [1, 3, 8192], state_out [1, 32, 128, 128] (in-place safe when `state_out == state_in`).
//
// Eliminates 1 dispatch, 1 `memoryBarrierBuffers()` drain, and the `y_out` scratch buffer per layer.
// Grid: `(1, HV / 2, B)` = `(1, 16, 1)` threadgroups (2 heads/TG = 1 FWHT-256 block).
// Threadgroup: `(32, 32, 1)` = 1024 threads (32 SGs, 8 DV rows/SG), `1,040 B` SMEM, 0 stack allocas.
// Exact 0-ULP vs `GdnStepSplit4Core(TL=1)` + `GdnNormGateUnifiedCore(.fwht256_rot)` under `.mlx_safe`.

#ifndef QS_GDN_DECODE_1DISP_CORE_QKH_HPP
#define QS_GDN_DECODE_1DISP_CORE_QKH_HPP

#include "quant/quant_decoder_hooks.qkh.hpp"

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#if !defined(TNX_GDN_HK) || !defined(TNX_GDN_HV) || !defined(TNX_GDN_DK) || !defined(TNX_GDN_DV) || !defined(TNX_GDN_CONV_DIM) || !defined(TNX_GDN_CONV_TAPS) || !defined(TNX_GDN_CONV_STATE_ROWS)
#error "TNX_GDN_* constants must be defined by turbonax-fusion-gen from groups/gdn/src/graphs.zig"
#endif

static_assert(TNX_GDN_HK == 16 && TNX_GDN_HV == 32 && TNX_GDN_DK == 128 && TNX_GDN_DV == 128,
              "GdnDecode1DispCore requires HK=16, HV=32, DK=128, DV=128");
static_assert(TNX_GDN_CONV_DIM == 8192 && TNX_GDN_CONV_TAPS == 4 && TNX_GDN_CONV_STATE_ROWS == 3,
              "GdnDecode1DispCore requires C=8192, CONV_TAPS=4, CONV_STATE_ROWS=3");

namespace qs_hooks {

struct GdnDecode1DispBf16Tl1Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kHk = TNX_GDN_HK;
    QS_STATIC_CONSTEXPR int kHv = TNX_GDN_HV;
    QS_STATIC_CONSTEXPR int kConvDim = TNX_GDN_CONV_DIM;
    QS_STATIC_CONSTEXPR int kTl = 1;
    QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrder = QsReductionOrder::kGdn32LaneFloat4SimdSum;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_qkv[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    typedef uint4 qs_u4_a8 __attribute__((aligned(8)));

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> loadConvTap4(
        QS_CONST_REF(Bindings) b,
        uint b_idx,
        uint qs_stride,
        int w_row,
        uint ch_base
    ) {
        if (w_row < 3) {
            const device bfloat* cs = reinterpret_cast<const device bfloat*>(b.qs__op_conv_state) +
                size_t(b_idx) * 3u * size_t(kConvDim);
            return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(cs + size_t(w_row) * size_t(kConvDim) + ch_base);
        }
        const device bfloat* qkv = reinterpret_cast<const device bfloat*>(b.qs__op_qkv) +
            size_t(b_idx) * size_t(qs_stride);
        return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(qkv + size_t(w_row - 3) * size_t(qs_stride) + ch_base);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> loadConvW4(
        QS_CONST_REF(Bindings) b,
        uint ch
    ) {
        const device bfloat* cw = reinterpret_cast<const device bfloat*>(b.qs__op_conv_w);
        return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(cw + size_t(ch) * 4u);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadQScale(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_q_scale)[0];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadKScale(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_k_scale)[0];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadAIn(
        QS_CONST_REF(Bindings) b,
        uint b_idx,
        uint ab_stride,
        uint a_off,
        uint h_ab
    ) {
        const device bfloat* a_in = reinterpret_cast<const device bfloat*>(b.qs__op_a_in) +
            size_t(b_idx) * size_t(ab_stride);
        return a_in[size_t(a_off) + h_ab];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadBIn(
        QS_CONST_REF(Bindings) b,
        uint b_idx,
        uint ab_stride,
        uint b_off,
        uint h_ab
    ) {
        const device bfloat* b_in = reinterpret_cast<const device bfloat*>(b.qs__op_b_in) +
            size_t(b_idx) * size_t(ab_stride);
        return b_in[size_t(b_off) + h_ab];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadALog(QS_CONST_REF(Bindings) b, uint h_ab) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_a_log)[h_ab]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadDtBias(QS_CONST_REF(Bindings) b, uint h_ab) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_dt_bias)[h_ab]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float4 loadState4(
        QS_CONST_REF(Bindings) b,
        uint b_idx,
        uint hv_idx,
        uint dv_row,
        uint lane
    ) {
        const size_t base =
            (((size_t(b_idx) * size_t(kHv) + size_t(hv_idx)) << 7u) + size_t(dv_row)) * 128u +
            (size_t(lane) << 2u);
        const device bfloat* st = reinterpret_cast<const device bfloat*>(b.qs__op_state_in);
        const metal::vec<bfloat, 4> s4 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(st + base);
        return float4(float(s4[0]), float(s4[1]), float(s4[2]), float(s4[3]));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadZNorm8(
        QS_CONST_REF(Bindings) b,
        uint b_idx,
        uint h,
        uint z_off_base,
        uint z_stride,
        uint d_base,
        thread metal::vec<bfloat, 4>& z0,
        thread metal::vec<bfloat, 4>& z1,
        thread metal::vec<bfloat, 4>& nw0,
        thread metal::vec<bfloat, 4>& nw1
    ) {
        const device bfloat* z_buf = reinterpret_cast<const device bfloat*>(b.qs__op_z_buf) +
            size_t(b_idx) * size_t(z_stride);
        const device bfloat* norm_w = reinterpret_cast<const device bfloat*>(b.qs__op_norm_w);
        const size_t z_off = size_t(z_off_base) + (size_t(h) << 7u) + size_t(d_base);
        const uint4 zu = *reinterpret_cast<const device qs_u4_a8*>(z_buf + z_off);
        z0 = as_type<metal::vec<bfloat, 4>>(zu.xy);
        z1 = as_type<metal::vec<bfloat, 4>>(zu.zw);
        const uint4 nwu = *reinterpret_cast<const device qs_u4_a8*>(norm_w + d_base);
        nw0 = as_type<metal::vec<bfloat, 4>>(nwu.xy);
        nw1 = as_type<metal::vec<bfloat, 4>>(nwu.zw);
    }
#endif
};

struct GdnDecode1DispBf16Store {
    typedef Fwht256RotEpilogue Epilogue;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_x_rot[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeConvOut4(
        QS_CONST_REF(Bindings) b,
        uint b_idx,
        uint r,
        uint ch_base,
        metal::vec<bfloat, 4> val
    ) {
        device bfloat* co = reinterpret_cast<device bfloat*>(b.qs__op_conv_out) +
            size_t(b_idx) * 3u * size_t(TNX_GDN_CONV_DIM);
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(co + size_t(r) * size_t(TNX_GDN_CONV_DIM) + ch_base) = val;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeState4(
        QS_CONST_REF(Bindings) b,
        uint b_idx,
        uint hv_idx,
        uint dv_row,
        uint lane,
        float4 s
    ) {
        const size_t base =
            (((size_t(b_idx) * size_t(TNX_GDN_HV) + size_t(hv_idx)) << 7u) + size_t(dv_row)) * 128u +
            (size_t(lane) << 2u);
        device bfloat* so = reinterpret_cast<device bfloat*>(b.qs__op_state_out);
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(so + base) =
            metal::vec<bfloat, 4>(bfloat(s.x), bfloat(s.y), bfloat(s.z), bfloat(s.w));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeXRot8(
        QS_CONST_REF(Bindings) b,
        uint b_idx,
        size_t k_blk,
        float v0,
        float v1,
        float v2,
        float v3,
        float v4,
        float v5,
        float v6,
        float v7
    ) {
        device bfloat* x_rot = reinterpret_cast<device bfloat*>(b.qs__op_x_rot) +
            size_t(b_idx) * size_t(TNX_GDN_HV * 128u);
        Bf16IdentityEpilogue::store8(x_rot + k_blk, v0, v1, v2, v3, v4, v5, v6, v7);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename StoreT>
struct qs_gdn_d1d_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_gdn_d1d_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

struct GdnDecode1DispCore {
    QS_STATIC_CONSTEXPR ::qs_hooks::QsReductionOrder kReductionOrder =
        ::qs_hooks::QsReductionOrder::kGdn32LaneFloat4SimdSum;

    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        // q[128] (256 B) + k[128] (256 B) + v[256] (512 B) + g[2] (8 B) + b[2] (8 B) == 1040 B.
        return qs_u32(TNX_GDN_DK) * 2u + qs_u32(TNX_GDN_DK) * 2u + qs_u32(TNX_GDN_DV) * 4u + 16u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) qs__tg_smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t InLoader;
        typedef typename qs_gdn_d1d_unwrap_store<typename Binding::store_t>::type Store;

        static_assert(InLoader::kTl == 1, "GdnDecode1DispCore serves TL == 1 only");
        static_assert(
            ::qs_hooks::QsAssertRowInvariantOrder<InLoader::kReductionOrder, kReductionOrder>::value,
            "Rule 1: GdnDecode1DispCore must match GdnStepSplit4Core QsReductionOrder"
        );

        constexpr uint HK = uint(InLoader::kHk); // 16
        constexpr uint GRP = uint(InLoader::kHv / InLoader::kHk); // 2

        const uint lane = QS_HW_LANE_ID();
        const uint sgid = QS_HW_WARP_ID();
        const uint blk = QS_BLOCK_IDX_Y();
        const uint b_idx = QS_BLOCK_IDX_Z();

        const uint qs_stride = p.qs__op_qs_stride;
        const uint ab_stride = p.qs__op_ab_stride;
        const uint a_off = p.qs__op_a_off;
        const uint b_off = p.qs__op_b_off;
        const uint z_off = p.qs__op_z_off;
        const uint z_stride = p.qs__op_z_stride;
        const float eps = as_type<float>(p.qs__op_eps_bits);

        const uint hv0 = blk << 1u;
        const uint h_local = sgid >> 4u;
        const uint hv_idx = hv0 + h_local;
        const uint dv_base = (sgid & 15u) << 3u;

        struct Decode1DispSmem {
            bfloat q_smem[128];
            bfloat k_smem[128];
            bfloat v_smem[256];
            float g_smem[2];
            float b_smem[2];
        };
        static_assert(sizeof(Decode1DispSmem) == smem_bytes<Binding>(), "Decode1DispSmem must match 1040 B");
        threadgroup Decode1DispSmem& smem = *reinterpret_cast<threadgroup Decode1DispSmem*>(qs__tg_smem);

        // Stage 1: Conv1d(k=4) + SiLU + Q/K RMSNorm + trailing conv_out write (sgid < 4).
        if (sgid < 4u) {
            const uint comp = (sgid < 2u) ? sgid : 2u;
            const uint slot = (sgid < 2u) ? 0u : (sgid - 2u);
            const uint h_head = (sgid < 2u) ? (hv0 / GRP) : (hv0 + slot);
            const uint cb = (comp == 0u)
                ? (h_head << 7u)
                : ((comp == 1u) ? ((HK << 7u) + (h_head << 7u)) : ((2u * HK << 7u) + (h_head << 7u)));
            const uint ch_base = cb + (lane << 2u);

            const metal::vec<bfloat, 4> tap0 = InLoader::loadConvTap4(b, b_idx, qs_stride, 0, ch_base);
            const metal::vec<bfloat, 4> tap1 = InLoader::loadConvTap4(b, b_idx, qs_stride, 1, ch_base);
            const metal::vec<bfloat, 4> tap2 = InLoader::loadConvTap4(b, b_idx, qs_stride, 2, ch_base);
            const metal::vec<bfloat, 4> tap3 = InLoader::loadConvTap4(b, b_idx, qs_stride, 3, ch_base);

            Store::storeConvOut4(b, b_idx, 0u, ch_base, tap1);
            Store::storeConvOut4(b, b_idx, 1u, ch_base, tap2);
            Store::storeConvOut4(b, b_idx, 2u, ch_base, tap3);

            float sumsq = 0.0f;
            auto conv_silu_lane = [&](uint i) __attribute__((always_inline)) -> bfloat {
                const metal::vec<bfloat, 4> cw = InLoader::loadConvW4(b, ch_base + i);
                float acc = 0.0f;
                acc += float(tap0[i]) * float(cw[0]);
                acc += float(tap1[i]) * float(cw[1]);
                acc += float(tap2[i]) * float(cw[2]);
                acc += float(tap3[i]) * float(cw[3]);
                const bfloat conv = bfloat(acc);
                const bfloat ac = bfloat(metal::fabs(float(conv)));
                const bfloat sy = bfloat(1) / (bfloat(1) + bfloat(metal::exp(float(ac))));
                const bfloat sig = (conv < bfloat(0)) ? sy : (bfloat(1) - sy);
                const bfloat act_v = conv * sig;
                const float vf = float(act_v);
                sumsq += vf * vf;
                return act_v;
            };
            const bfloat act0 = conv_silu_lane(0u);
            const bfloat act1 = conv_silu_lane(1u);
            const bfloat act2 = conv_silu_lane(2u);
            const bfloat act3 = conv_silu_lane(3u);

            if (comp < 2u) {
                sumsq = metal::simd_sum(sumsq);
                const float inv = metal::precise::rsqrt(sumsq / 128.0f + 1e-6f);
                const bfloat scale = (comp == 0u) ? InLoader::loadQScale(b) : InLoader::loadKScale(b);
                const metal::vec<bfloat, 4> qkv_v = metal::vec<bfloat, 4>(
                    scale * bfloat(1) * bfloat(float(act0) * inv),
                    scale * bfloat(1) * bfloat(float(act1) * inv),
                    scale * bfloat(1) * bfloat(float(act2) * inv),
                    scale * bfloat(1) * bfloat(float(act3) * inv));
                threadgroup bfloat* sm = (comp == 0u) ? smem.q_smem : smem.k_smem;
                *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(sm + (lane << 2u)) = qkv_v;
            } else {
                threadgroup bfloat* vm = smem.v_smem + (size_t(slot) << 7u);
                *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(vm + (lane << 2u)) =
                    metal::vec<bfloat, 4>(act0, act1, act2, act3);
            }
        }

        // Stage 2: A/B decay + beta overlapped with Stage 1 on idle simdgroups (sgid == 4, 5).
        // Timed in turbonax-hintopt-gdn-1disp-r1 (+2.38% vs +6.18% verbatim) and promoted via
        // whole-layer chain-r3/chain-r4 (-12.55%, ctrl +0.02%, ~-2% whole-layer win from 1-disp).
        if (lane == 0u && (sgid == 4u || sgid == 5u)) {
            const uint h_loc = sgid - 4u;
            const uint h_ab = hv0 + h_loc;
            const bfloat av = InLoader::loadAIn(b, b_idx, ab_stride, a_off, h_ab);
            const bfloat bv = InLoader::loadBIn(b, b_idx, ab_stride, b_off, h_ab);
            const float ea = metal::precise::exp(InLoader::loadALog(b, h_ab));
            const bfloat abv = bfloat(metal::fabs(float(bv)));
            const bfloat by = bfloat(1) / (bfloat(1) + bfloat(metal::exp(float(abv))));
            const bfloat bsig = (bv < bfloat(0)) ? by : (bfloat(1) - by);
            const float apd = float(av) + InLoader::loadDtBias(b, h_ab);
            float sp;
            if (apd > 20.0f) {
                sp = apd;
            } else {
                const float ex = metal::precise::exp(apd);
                const float xp1 = 1.0f + ex;
                if (xp1 == 1.0f) {
                    sp = ex;
                } else {
                    sp = ex * (metal::log(xp1) / (xp1 - 1.0f));
                }
            }
            smem.g_smem[h_loc] = metal::precise::exp(-(ea * sp));
            smem.b_smem[h_loc] = float(bsig);
        }

        // Stage 3: Prefetch 8 state rows into SSA float4 registers, barrier, linear recurrence, immediate store.
        float4 st0 = InLoader::loadState4(b, b_idx, hv_idx, dv_base + 0u, lane);
        float4 st1 = InLoader::loadState4(b, b_idx, hv_idx, dv_base + 1u, lane);
        float4 st2 = InLoader::loadState4(b, b_idx, hv_idx, dv_base + 2u, lane);
        float4 st3 = InLoader::loadState4(b, b_idx, hv_idx, dv_base + 3u, lane);
        float4 st4 = InLoader::loadState4(b, b_idx, hv_idx, dv_base + 4u, lane);
        float4 st5 = InLoader::loadState4(b, b_idx, hv_idx, dv_base + 5u, lane);
        float4 st6 = InLoader::loadState4(b, b_idx, hv_idx, dv_base + 6u, lane);
        float4 st7 = InLoader::loadState4(b, b_idx, hv_idx, dv_base + 7u, lane);

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        {
            const metal::vec<bfloat, 4> kt = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(smem.k_smem + (lane << 2u));
            const metal::vec<bfloat, 4> qt = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(smem.q_smem + (lane << 2u));
            const float4 kk = float4(float(kt[0]), float(kt[1]), float(kt[2]), float(kt[3]));
            const float4 qq = float4(float(qt[0]), float(qt[1]), float(qt[2]), float(qt[3]));
            const float g = smem.g_smem[h_local];
            const float beta = smem.b_smem[h_local];
            const metal::vec<bfloat, 4> vn0 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(smem.v_smem + (h_local << 7u) + dv_base);
            const metal::vec<bfloat, 4> vn1 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(smem.v_smem + (h_local << 7u) + dv_base + 4u);

            auto step_row_and_store = [&](thread float4& st, float vt_r, uint r_off) __attribute__((always_inline)) {
                float kv_mem = 0.0f;
                st.x = st.x * g; kv_mem += st.x * kk.x;
                st.y = st.y * g; kv_mem += st.y * kk.y;
                st.z = st.z * g; kv_mem += st.z * kk.z;
                st.w = st.w * g; kv_mem += st.w * kk.w;
                kv_mem = metal::simd_sum(kv_mem);
                const float delta = (vt_r - kv_mem) * beta;
                float out = 0.0f;
                st.x = st.x + kk.x * delta; out += st.x * qq.x;
                st.y = st.y + kk.y * delta; out += st.y * qq.y;
                st.z = st.z + kk.z * delta; out += st.z * qq.z;
                st.w = st.w + kk.w * delta; out += st.w * qq.w;
                out = metal::simd_sum(out);
                if (lane == 0u) smem.v_smem[(h_local << 7u) + dv_base + r_off] = bfloat(out);
                Store::storeState4(b, b_idx, hv_idx, dv_base + r_off, lane, st);
            };

            step_row_and_store(st0, float(vn0[0]), 0u);
            step_row_and_store(st1, float(vn0[1]), 1u);
            step_row_and_store(st2, float(vn0[2]), 2u);
            step_row_and_store(st3, float(vn0[3]), 3u);
            step_row_and_store(st4, float(vn1[0]), 4u);
            step_row_and_store(st5, float(vn1[1]), 5u);
            step_row_and_store(st6, float(vn1[2]), 6u);
            step_row_and_store(st7, float(vn1[3]), 7u);
        }

        // Stage 4: Barrier + fused per-head RMSNorm(128) * norm_w * sigmoid(z) + SplitMix64 LUT + FWHT-256 -> x_rot
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (sgid == 0u) {
            const uint half_sg = lane >> 4u;
            const uint sub = lane & 15u;
            const uint h = (blk << 1u) + half_sg;
            const uint d_base = sub << 3u;

            const size_t y_tg_off = (size_t(half_sg) << 7u) + size_t(d_base);
            const metal::vec<bfloat, 4> y0 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(smem.v_smem + y_tg_off);
            const metal::vec<bfloat, 4> y1 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(smem.v_smem + y_tg_off + 4u);
            metal::vec<bfloat, 4> z0, z1, nw0, nw1;
            InLoader::loadZNorm8(b, b_idx, h, z_off, z_stride, d_base, z0, z1, nw0, nw1);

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

            const float inv_rms = metal::rsqrt(sum_sq / 128.0f + eps);
            const size_t k_blk = (size_t(blk) << 8u) + (size_t(lane) << 3u);
            const uint smask = tnx_sign_mask8_lut(k_blk);

            auto lane_val = [&](float yv, bfloat nwv, bfloat zv, uint bit) __attribute__((always_inline)) -> float {
                const float n = float(bfloat(yv * inv_rms)) * float(nwv);
                const float g_sig = 1.0f / (1.0f + metal::exp(-float(zv)));
                const float prod = float(bfloat(n * g_sig));
                return (((smask >> bit) & 1u) != 0u) ? -prod : prod;
            };

            float v0 = lane_val(yf0, nw0[0], z0[0], 0u);
            float v4 = lane_val(yf4, nw1[0], z1[0], 4u);
            float v1 = lane_val(yf1, nw0[1], z0[1], 1u);
            float v5 = lane_val(yf5, nw1[1], z1[1], 5u);
            float v2 = lane_val(yf2, nw0[2], z0[2], 2u);
            float v6 = lane_val(yf6, nw1[2], z1[2], 6u);
            float v3 = lane_val(yf3, nw0[3], z0[3], 3u);
            float v7 = lane_val(yf7, nw1[3], z1[3], 7u);

            ::qs_fwht::butterfly_unscaled<8, 256>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
            ::qs_fwht::scale_vec8(v0, v1, v2, v3, v4, v5, v6, v7, as_type<float>(0x3D800000u));
            Store::storeXRot8(b, b_idx, k_blk, v0, v1, v2, v3, v4, v5, v6, v7);
        }
#else
        (void)b;
        (void)p;
        (void)qs__tg_smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_GDN_DECODE_1DISP_CORE_QKH_HPP
