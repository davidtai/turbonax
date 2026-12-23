// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Hyper-Connection Decode L1 Fast Core (`HcL1FastCore`) and hooks.
//
// Fused decode/small-batch Hyper-Connection Launch 1 (`HC_MODE == 18`, `FAST3 == 0`):
//   optional deferred `hcWrite` (`h_next = bf16(h_in + prev_out * prev_inj)`)
//   + per-stream RMSNorm (`inv_rms = rsqrt(sum_sq / HIDDEN + eps)`)
//   + `n4 = bf16(bf16(x * inv_rms) * norm_w)`
//   + SplitMix64 sign + H=256 FWHT (`smem.rot_s`)
//   + pre-issued `down_q` (`uint4`) / `down_s` (`f32`) GEMV -> `down_part [M, HC, N_DOWN]` f32
//   + optional `inj_part [M, HC, HC]` f32 (on the 4 dedicated stream TGs).
//
// Exact 0-ULP equivalence with verbatim `src/qwen4/hc.metal` (`HC_MODE == 18`,
// `tnx_hc_l1_fast` and `tnx_hc_l1_fast_write`, `HC=4, HIDDEN=2048, N_DOWN=256, BM=1, NSG=8,
// EPS_BITS=897988541, WITH_INJ in {0, 1}, FAST3=0, ROW_PAR in {0, 1}`): covers all 8 recorded
// served rows (L4, L58, L82, L106, L197, L218, L295, L748; 53,601 calls).
//
// Swappable KGDAG slots (zero direct buffer accesses in core):
//   - `Binding::in_t`    (`HcL1Loader<WithWrite, WithInj, RowPar>`):
//                         pre-loads `down_q`/`down_s`/`norm_w`/`inj_w` and streams `h_in` + optional `prev_out`/`prev_inj`
//   - `Binding::store_t` (`HcL1Store<WithWrite, WithInj>`):
//                         writes `down_part`, `n4`, `inj_part`, and optional `h_next`
//
// Grid:
//   - `RowPar == 0`: `(132, M, 1)` threadgroups, Threadgroup: `(256, 1, 1)`
//   - `RowPar == 1`: `(M, 132, 1)` threadgroups, Threadgroup: `(256, 1, 1)`
// Requires `qs_kernel.h` and `SIGN_LUT_HEADER` (`tnx_sign_mask8`) prepended at build time.

#ifndef QS_HC_L1_FAST_CORE_QKH_HPP
#define QS_HC_L1_FAST_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#if !defined(TNX_HC_COUNT) || !defined(TNX_HC_HIDDEN) || !defined(TNX_HC_N_DOWN) || !defined(TNX_HC_EPS_BITS)
#error "TNX_HC_{COUNT,HIDDEN,N_DOWN,EPS_BITS} must be defined by turbonax-fusion-gen from groups/hc/src/graphs.zig"
#endif

static_assert(TNX_HC_COUNT == 4, "HcL1FastCore serves HC == 4");
static_assert(TNX_HC_HIDDEN == 2048, "HcL1FastCore serves HIDDEN == 2048");
static_assert(TNX_HC_N_DOWN == 256, "HcL1FastCore serves N_DOWN == 256");

namespace qs_hooks {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
static QS_DEVICE QS_FORCEINLINE void tnx_hc_fwht256_scaled(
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
    // Stage 1: stride 1 within thread
    { float p = v0, q = v1; v0 = p + q; v1 = p - q; }
    { float p = v2, q = v3; v2 = p + q; v3 = p - q; }
    { float p = v4, q = v5; v4 = p + q; v5 = p - q; }
    { float p = v6, q = v7; v6 = p + q; v7 = p - q; }
    // Stage 2: stride 2 within thread
    { float p = v0, q = v2; v0 = p + q; v2 = p - q; }
    { float p = v1, q = v3; v1 = p + q; v3 = p - q; }
    { float p = v4, q = v6; v4 = p + q; v6 = p - q; }
    { float p = v5, q = v7; v5 = p + q; v7 = p - q; }
    // Stage 3: stride 4 within thread
    { float p = v0, q = v4; v0 = p + q; v4 = p - q; }
    { float p = v1, q = v5; v1 = p + q; v5 = p - q; }
    { float p = v2, q = v6; v2 = p + q; v6 = p - q; }
    { float p = v3, q = v7; v3 = p + q; v7 = p - q; }
    // Stages 4..8: simd_shuffle_xor across 32 lanes (lb = 1, 2, 4, 8, 16)
    #define TNX_HC_XOR_STAGE(lb_)                                                        \
      do {                                                                               \
        const bool neg_ = ((lane & uint(lb_)) != 0u);                                    \
        const float o0_ = metal::simd_shuffle_xor(v0, ushort(lb_)); v0 = neg_ ? (o0_ - v0) : (v0 + o0_); \
        const float o1_ = metal::simd_shuffle_xor(v1, ushort(lb_)); v1 = neg_ ? (o1_ - v1) : (v1 + o1_); \
        const float o2_ = metal::simd_shuffle_xor(v2, ushort(lb_)); v2 = neg_ ? (o2_ - v2) : (v2 + o2_); \
        const float o3_ = metal::simd_shuffle_xor(v3, ushort(lb_)); v3 = neg_ ? (o3_ - v3) : (v3 + o3_); \
        const float o4_ = metal::simd_shuffle_xor(v4, ushort(lb_)); v4 = neg_ ? (o4_ - v4) : (v4 + o4_); \
        const float o5_ = metal::simd_shuffle_xor(v5, ushort(lb_)); v5 = neg_ ? (o5_ - v5) : (v5 + o5_); \
        const float o6_ = metal::simd_shuffle_xor(v6, ushort(lb_)); v6 = neg_ ? (o6_ - v6) : (v6 + o6_); \
        const float o7_ = metal::simd_shuffle_xor(v7, ushort(lb_)); v7 = neg_ ? (o7_ - v7) : (v7 + o7_); \
      } while (0)
    TNX_HC_XOR_STAGE(1);
    TNX_HC_XOR_STAGE(2);
    TNX_HC_XOR_STAGE(4);
    TNX_HC_XOR_STAGE(8);
    TNX_HC_XOR_STAGE(16);
    #undef TNX_HC_XOR_STAGE
    const float inv_s256 = as_type<float>(0x3D800000u);
    v0 *= inv_s256; v1 *= inv_s256; v2 *= inv_s256; v3 *= inv_s256;
    v4 *= inv_s256; v5 *= inv_s256; v6 *= inv_s256; v7 *= inv_s256;
}
#endif

template <bool WithWrite, bool WithInj, bool RowPar>
struct HcL1Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR bool kWithWrite = WithWrite;
    QS_STATIC_CONSTEXPR bool kWithInj = WithInj;
    QS_STATIC_CONSTEXPR bool kRowPar = RowPar;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_h_in[(size_t)ctx.row_idx * (size_t)(TNX_HC_COUNT * TNX_HC_HIDDEN) + (size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadDownWeights(
        QS_CONST_REF(Bindings) b,
        int s_idx,
        int n,
        uint half_sg,
        uint sub,
        thread uint4& wq0,
        thread uint4& wq1,
        thread uint4& wq2,
        thread uint4& wq3,
        thread float& ds0,
        thread float& ds1,
        thread float& ds2,
        thread float& ds3
    ) {
        const device int8_t* down_q = reinterpret_cast<const device int8_t*>(b.qs__op_down_q);
        const device float* down_s = reinterpret_cast<const device float*>(b.qs__op_down_s);
        const size_t ds_base = size_t(s_idx) * 8u;
        const device int8_t* w_row = down_q + size_t(n) * size_t(TNX_HC_COUNT * TNX_HC_HIDDEN) + size_t(s_idx) * size_t(TNX_HC_HIDDEN);
        {
            const uint g_loc = 0u + half_sg;
            wq0 = *reinterpret_cast<const device uint4*>(w_row + g_loc * 256u + sub * 16u);
            ds0 = down_s[(ds_base + size_t(g_loc)) * size_t(TNX_HC_N_DOWN) + size_t(n)];
        }
        {
            const uint g_loc = 2u + half_sg;
            wq1 = *reinterpret_cast<const device uint4*>(w_row + g_loc * 256u + sub * 16u);
            ds1 = down_s[(ds_base + size_t(g_loc)) * size_t(TNX_HC_N_DOWN) + size_t(n)];
        }
        {
            const uint g_loc = 4u + half_sg;
            wq2 = *reinterpret_cast<const device uint4*>(w_row + g_loc * 256u + sub * 16u);
            ds2 = down_s[(ds_base + size_t(g_loc)) * size_t(TNX_HC_N_DOWN) + size_t(n)];
        }
        {
            const uint g_loc = 6u + half_sg;
            wq3 = *reinterpret_cast<const device uint4*>(w_row + g_loc * 256u + sub * 16u);
            ds3 = down_s[(ds_base + size_t(g_loc)) * size_t(TNX_HC_N_DOWN) + size_t(n)];
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 loadNormW(
        QS_CONST_REF(Bindings) b,
        size_t nw_off,
        size_t k_local
    ) {
        const device bfloat* norm_w = reinterpret_cast<const device bfloat*>(b.qs__op_norm_w);
        return *reinterpret_cast<const device uint4*>(norm_w + nw_off + k_local);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadInjW(
        QS_CONST_REF(Bindings) b,
        size_t nw_off,
        size_t k_local,
        thread uint4& iw0,
        thread uint4& iw1,
        thread uint4& iw2,
        thread uint4& iw3
    ) {
        if constexpr (WithInj) {
            const device bfloat* inj_w = reinterpret_cast<const device bfloat*>(b.qs__op_inj_w);
            const device uint4* iw4 = reinterpret_cast<const device uint4*>(inj_w + (nw_off + k_local) * 4u);
            iw0 = iw4[0];
            iw1 = iw4[1];
            iw2 = iw4[2];
            iw3 = iw4[3];
        } else {
            iw0 = uint4(0); iw1 = uint4(0); iw2 = uint4(0); iw3 = uint4(0);
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 loadHAndMaybeWrite(
        QS_CONST_REF(Bindings) b,
        int m_idx,
        int s_idx,
        size_t stream_off,
        size_t k_local,
        thread float& sum_sq
    ) {
        const device bfloat* h_in = reinterpret_cast<const device bfloat*>(b.qs__op_h_in);
        const uint4 hu = *reinterpret_cast<const device uint4*>(h_in + stream_off + k_local);
        const metal::vec<bfloat, 4> h0 = as_type<metal::vec<bfloat, 4>>(hu.xy);
        const metal::vec<bfloat, 4> h1 = as_type<metal::vec<bfloat, 4>>(hu.zw);
        if constexpr (WithWrite) {
            const device bfloat* prev_out = reinterpret_cast<const device bfloat*>(b.qs__op_prev_out);
            const device bfloat* prev_inj = reinterpret_cast<const device bfloat*>(b.qs__op_prev_inj);
            const size_t out_off = size_t(m_idx) * size_t(TNX_HC_HIDDEN);
            const float inj_s = float(prev_inj[size_t(m_idx) * size_t(TNX_HC_COUNT) + size_t(s_idx)]);
            const uint4 pu = *reinterpret_cast<const device uint4*>(prev_out + out_off + k_local);
            const metal::vec<bfloat, 4> p0 = as_type<metal::vec<bfloat, 4>>(pu.xy);
            const metal::vec<bfloat, 4> p1 = as_type<metal::vec<bfloat, 4>>(pu.zw);
            metal::vec<bfloat, 4> w0;
            metal::vec<bfloat, 4> w1;
            #pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
                const bfloat bf0 = bfloat(float(h0[r]) + float(p0[r]) * inj_s);
                const bfloat bf1 = bfloat(float(h1[r]) + float(p1[r]) * inj_s);
                w0[r] = bf0;
                w1[r] = bf1;
                sum_sq = metal::fma(float(bf0), float(bf0), sum_sq);
                sum_sq = metal::fma(float(bf1), float(bf1), sum_sq);
            }
            return uint4(as_type<uint2>(w0), as_type<uint2>(w1));
        } else {
            #pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
                const float v0 = float(h0[r]);
                const float v1 = float(h1[r]);
                sum_sq = metal::fma(v0, v0, sum_sq);
                sum_sq = metal::fma(v1, v1, sum_sq);
            }
            return hu;
        }
    }
#endif
};

struct HcL1NoWriteNoInjRow0Loader   { typedef HcL1Loader<false, false, false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcL1NoWriteNoInjRow1Loader   { typedef HcL1Loader<false, false, true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcL1NoWriteWithInjRow0Loader { typedef HcL1Loader<false, true,  false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcL1NoWriteWithInjRow1Loader { typedef HcL1Loader<false, true,  true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcL1WriteNoInjRow0Loader     { typedef HcL1Loader<true,  false, false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcL1WriteNoInjRow1Loader     { typedef HcL1Loader<true,  false, true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcL1WriteWithInjRow0Loader   { typedef HcL1Loader<true,  true,  false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcL1WriteWithInjRow1Loader   { typedef HcL1Loader<true,  true,  true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };

template <bool WithWrite, bool WithInj>
struct HcL1Store {
    QS_STATIC_CONSTEXPR bool kWithWrite = WithWrite;
    QS_STATIC_CONSTEXPR bool kWithInj = WithInj;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_down_part[(size_t)ctx.row_idx * (size_t)(TNX_HC_COUNT * TNX_HC_N_DOWN) + (size_t)ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeDownPart(
        QS_CONST_REF(Bindings) b,
        int m_idx,
        int s_idx,
        int n,
        float val
    ) {
        device float* down_part = reinterpret_cast<device float*>(b.qs__op_down_part);
        down_part[(size_t(m_idx) * size_t(TNX_HC_COUNT) + size_t(s_idx)) * size_t(TNX_HC_N_DOWN) + size_t(n)] = val;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeInjPart(
        QS_CONST_REF(Bindings) b,
        int m_idx,
        int s_idx,
        int o,
        float val
    ) {
        device float* inj_part = reinterpret_cast<device float*>(b.qs__op_inj_part);
        inj_part[(size_t(m_idx) * size_t(TNX_HC_COUNT) + size_t(s_idx)) * size_t(TNX_HC_COUNT) + size_t(o)] = val;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeStreamOutputs(
        QS_CONST_REF(Bindings) b,
        size_t stream_off,
        size_t k_local,
        uint4 x_reg,
        uint4 n4_reg
    ) {
        if constexpr (WithWrite) {
            device bfloat* h_next = reinterpret_cast<device bfloat*>(b.qs__op_h_next);
            *reinterpret_cast<device uint4*>(h_next + stream_off + k_local) = x_reg;
        }
        device bfloat* n4 = reinterpret_cast<device bfloat*>(b.qs__op_n4);
        *reinterpret_cast<device uint4*>(n4 + stream_off + k_local) = n4_reg;
    }
#endif
};

struct HcL1NoWriteNoInjStore   { typedef HcL1Store<false, false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };
struct HcL1NoWriteWithInjStore { typedef HcL1Store<false, true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };
struct HcL1WriteNoInjStore     { typedef HcL1Store<true,  false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };
struct HcL1WriteWithInjStore   { typedef HcL1Store<true,  true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };

} // namespace qs_hooks

namespace qs_cores {

template <typename StoreT>
struct qs_hc_l1_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_hc_l1_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

struct HcL1FastCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 4160u; // red[16] f32 (64 B) + union{ rot_s[2048] bf16 (4096 B), red_inj[64] f32 (256 B) }
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) params,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
        const qs_u32 tg_x_in = QS_BLOCK_IDX_X();
        const qs_u32 tg_y_in = QS_BLOCK_IDX_Y();
        const qs_u32 sgid = QS_HW_WARP_ID();
        const qs_u32 lane = QS_HW_LANE_ID();
        typedef typename Binding::in_t::Impl Loader;
        typedef typename qs_hc_l1_unwrap_store<typename Binding::store_t>::type::Impl Store;

        constexpr int HC = TNX_HC_COUNT;         // 4
        constexpr int HIDDEN = TNX_HC_HIDDEN;    // 2048
        constexpr int N_DOWN = TNX_HC_N_DOWN;    // 256
        constexpr int NSG = 8;
        constexpr int N_RG = N_DOWN / NSG;       // 32

        const int tg_x = Loader::kRowPar ? int(tg_y_in) : int(tg_x_in);
        const int m_idx = Loader::kRowPar ? int(tg_x_in) : int(tg_y_in);
        const int m_tot = int(params.qs__op_m_rows);
        if (tg_x >= HC * (N_RG + 1) || m_idx >= m_tot) return;

        const uint tid = sgid * 32u + lane;
        const float eps = as_type<float>(uint(TNX_HC_EPS_BITS));
        const bool is_down = (tg_x >= HC);
        const int d_idx = tg_x - HC;
        const int s_idx = is_down ? (d_idx % HC) : tg_x;
        const int rg = is_down ? (d_idx / HC) : 0;
        const size_t nw_off = size_t(s_idx) * size_t(HIDDEN);
        const size_t stream_off = (size_t(m_idx) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN);
        const size_t k_local = size_t(sgid) * 256u + size_t(lane) * 8u;

        threadgroup float* red = reinterpret_cast<threadgroup float*>(smem_raw);
        threadgroup bfloat* rot_s = reinterpret_cast<threadgroup bfloat*>(smem_raw + 64u);
        threadgroup float* red_inj = reinterpret_cast<threadgroup float*>(smem_raw + 64u);

        if (is_down) {
            const uint half_sg = lane >> 4;
            const uint sub = lane & 15u;
            const int n = rg * NSG + int(sgid);

            // Pre-issue ALL down_q uint4 + down_s + norm_w BEFORE RMSNorm/FWHT256 (matching v1 load-first schedule).
            uint4 wq0, wq1, wq2, wq3;
            float ds0, ds1, ds2, ds3;
            Loader::loadDownWeights(b, s_idx, n, half_sg, sub, wq0, wq1, wq2, wq3, ds0, ds1, ds2, ds3);
            const uint4 nw_pre = Loader::loadNormW(b, nw_off, k_local);
            const uint smask = tnx_sign_mask8(nw_off + k_local);

            float sum_sq = 0.0f;
            const uint4 x_reg = Loader::loadHAndMaybeWrite(b, m_idx, s_idx, stream_off, k_local, sum_sq);

            sum_sq = metal::simd_sum(sum_sq);
            if (lane == 0u) red[sgid] = sum_sq;
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            float total_sq = 0.0f;
            #pragma clang loop unroll(full)
            for (int i = 0; i < NSG; ++i) total_sq += red[i];
            const float inv_rms = metal::rsqrt(total_sq / float(HIDDEN) + eps);

            const metal::vec<bfloat, 4> x0 = as_type<metal::vec<bfloat, 4>>(x_reg.xy);
            const metal::vec<bfloat, 4> x1 = as_type<metal::vec<bfloat, 4>>(x_reg.zw);
            const metal::vec<bfloat, 4> nw0 = as_type<metal::vec<bfloat, 4>>(nw_pre.xy);
            const metal::vec<bfloat, 4> nw1 = as_type<metal::vec<bfloat, 4>>(nw_pre.zw);

            const bfloat bf0 = bfloat(float(bfloat(float(x0[0]) * inv_rms)) * float(nw0[0]));
            const bfloat bf1 = bfloat(float(bfloat(float(x0[1]) * inv_rms)) * float(nw0[1]));
            const bfloat bf2 = bfloat(float(bfloat(float(x0[2]) * inv_rms)) * float(nw0[2]));
            const bfloat bf3 = bfloat(float(bfloat(float(x0[3]) * inv_rms)) * float(nw0[3]));
            const bfloat bf4 = bfloat(float(bfloat(float(x1[0]) * inv_rms)) * float(nw1[0]));
            const bfloat bf5 = bfloat(float(bfloat(float(x1[1]) * inv_rms)) * float(nw1[1]));
            const bfloat bf6 = bfloat(float(bfloat(float(x1[2]) * inv_rms)) * float(nw1[2]));
            const bfloat bf7 = bfloat(float(bfloat(float(x1[3]) * inv_rms)) * float(nw1[3]));

            float r0 = ((smask & 1u) != 0u) ? -float(bf0) : float(bf0);
            float r1 = (((smask >> 1u) & 1u) != 0u) ? -float(bf1) : float(bf1);
            float r2 = (((smask >> 2u) & 1u) != 0u) ? -float(bf2) : float(bf2);
            float r3 = (((smask >> 3u) & 1u) != 0u) ? -float(bf3) : float(bf3);
            float r4 = (((smask >> 4u) & 1u) != 0u) ? -float(bf4) : float(bf4);
            float r5 = (((smask >> 5u) & 1u) != 0u) ? -float(bf5) : float(bf5);
            float r6 = (((smask >> 6u) & 1u) != 0u) ? -float(bf6) : float(bf6);
            float r7 = (((smask >> 7u) & 1u) != 0u) ? -float(bf7) : float(bf7);

            qs_hooks::tnx_hc_fwht256_scaled(r0, r1, r2, r3, r4, r5, r6, r7, lane);
            const metal::vec<bfloat, 4> rb0 = metal::vec<bfloat, 4>(bfloat(r0), bfloat(r1), bfloat(r2), bfloat(r3));
            const metal::vec<bfloat, 4> rb1 = metal::vec<bfloat, 4>(bfloat(r4), bfloat(r5), bfloat(r6), bfloat(r7));
            *reinterpret_cast<threadgroup uint4*>(rot_s + k_local) = uint4(as_type<uint2>(rb0), as_type<uint2>(rb1));

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            float acc = 0.0f;
            #define TNX_HC_L1_DOT_STEP(step_, wq_, ds_)                                             \
              do {                                                                                  \
                const uint k_rot_ = (uint(step_) * 2u + half_sg) * 256u + sub * 16u;                \
                const threadgroup uint4* rp4_ = reinterpret_cast<const threadgroup uint4*>(rot_s + k_rot_); \
                const uint4 rv0_ = rp4_[0];                                                         \
                const uint4 rv1_ = rp4_[1];                                                         \
                const float4 rr0_ = float4(as_type<metal::vec<bfloat, 4>>(rv0_.xy));                \
                const float4 rr1_ = float4(as_type<metal::vec<bfloat, 4>>(rv0_.zw));                \
                const float4 rr2_ = float4(as_type<metal::vec<bfloat, 4>>(rv1_.xy));                \
                const float4 rr3_ = float4(as_type<metal::vec<bfloat, 4>>(rv1_.zw));                \
                const char4 c0_ = as_type<char4>((wq_).x);                                          \
                const char4 c1_ = as_type<char4>((wq_).y);                                          \
                const char4 c2_ = as_type<char4>((wq_).z);                                          \
                const char4 c3_ = as_type<char4>((wq_).w);                                          \
                const float4 w0_ = float4(float(c0_.x), float(c0_.y), float(c0_.z), float(c0_.w));  \
                const float4 w1_ = float4(float(c1_.x), float(c1_.y), float(c1_.z), float(c1_.w));  \
                const float4 w2_ = float4(float(c2_.x), float(c2_.y), float(c2_.z), float(c2_.w));  \
                const float4 w3_ = float4(float(c3_.x), float(c3_.y), float(c3_.z), float(c3_.w));  \
                const float d_ = metal::dot(w0_, rr0_) + metal::dot(w1_, rr1_) +                    \
                                 metal::dot(w2_, rr2_) + metal::dot(w3_, rr3_);                     \
                acc = metal::fma(d_, (ds_), acc);                                                   \
              } while (0)
            TNX_HC_L1_DOT_STEP(0, wq0, ds0);
            TNX_HC_L1_DOT_STEP(1, wq1, ds1);
            TNX_HC_L1_DOT_STEP(2, wq2, ds2);
            TNX_HC_L1_DOT_STEP(3, wq3, ds3);
            #undef TNX_HC_L1_DOT_STEP

            const float out_dp = metal::simd_sum(acc);
            if (lane == 0u) {
                Store::storeDownPart(b, m_idx, s_idx, n, out_dp);
            }
        } else {
            // Dedicated 1 TG per stream for optional h_next, n4, and inj_part.
            const uint4 nw_pre = Loader::loadNormW(b, nw_off, k_local);
            uint4 iw0, iw1, iw2, iw3;
            Loader::loadInjW(b, nw_off, k_local, iw0, iw1, iw2, iw3);

            float sum_sq = 0.0f;
            const uint4 x_reg = Loader::loadHAndMaybeWrite(b, m_idx, s_idx, stream_off, k_local, sum_sq);

            sum_sq = metal::simd_sum(sum_sq);
            if (lane == 0u) red[sgid] = sum_sq;
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            float total_sq = 0.0f;
            #pragma clang loop unroll(full)
            for (int i = 0; i < NSG; ++i) total_sq += red[i];
            const float inv_rms = metal::rsqrt(total_sq / float(HIDDEN) + eps);

            const metal::vec<bfloat, 4> x0 = as_type<metal::vec<bfloat, 4>>(x_reg.xy);
            const metal::vec<bfloat, 4> x1 = as_type<metal::vec<bfloat, 4>>(x_reg.zw);
            const metal::vec<bfloat, 4> nw0 = as_type<metal::vec<bfloat, 4>>(nw_pre.xy);
            const metal::vec<bfloat, 4> nw1 = as_type<metal::vec<bfloat, 4>>(nw_pre.zw);
            metal::vec<bfloat, 4> out0;
            metal::vec<bfloat, 4> out1;
            #pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
                out0[r] = bfloat(float(bfloat(float(x0[r]) * inv_rms)) * float(nw0[r]));
                out1[r] = bfloat(float(bfloat(float(x1[r]) * inv_rms)) * float(nw1[r]));
            }
            const uint4 n4_reg = uint4(as_type<uint2>(out0), as_type<uint2>(out1));

            if constexpr (Loader::kWithInj) {
                float4 ia = float4(0.0f);
                ia = metal::fma(float4(float(out0[0])), float4(as_type<metal::vec<bfloat, 4>>(iw0.xy)), ia);
                ia = metal::fma(float4(float(out0[1])), float4(as_type<metal::vec<bfloat, 4>>(iw0.zw)), ia);
                ia = metal::fma(float4(float(out0[2])), float4(as_type<metal::vec<bfloat, 4>>(iw1.xy)), ia);
                ia = metal::fma(float4(float(out0[3])), float4(as_type<metal::vec<bfloat, 4>>(iw1.zw)), ia);
                ia = metal::fma(float4(float(out1[0])), float4(as_type<metal::vec<bfloat, 4>>(iw2.xy)), ia);
                ia = metal::fma(float4(float(out1[1])), float4(as_type<metal::vec<bfloat, 4>>(iw2.zw)), ia);
                ia = metal::fma(float4(float(out1[2])), float4(as_type<metal::vec<bfloat, 4>>(iw3.xy)), ia);
                ia = metal::fma(float4(float(out1[3])), float4(as_type<metal::vec<bfloat, 4>>(iw3.zw)), ia);

                const float s0 = metal::simd_sum(ia[0]);
                const float s1 = metal::simd_sum(ia[1]);
                const float s2 = metal::simd_sum(ia[2]);
                const float s3 = metal::simd_sum(ia[3]);
                if (lane == 0u) {
                    red_inj[int(sgid) * 4 + 0] = s0;
                    red_inj[int(sgid) * 4 + 1] = s1;
                    red_inj[int(sgid) * 4 + 2] = s2;
                    red_inj[int(sgid) * 4 + 3] = s3;
                }
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                if (tid < 4u) {
                    const int o = int(tid);
                    float tot = 0.0f;
                    #pragma clang loop unroll(full)
                    for (int g = 0; g < NSG; ++g) tot += red_inj[g * 4 + o];
                    Store::storeInjPart(b, m_idx, s_idx, o, tot);
                }
            } else if (tid < 4u) {
                Store::storeInjPart(b, m_idx, s_idx, int(tid), 0.0f);
            }

            Store::storeStreamOutputs(b, stream_off, k_local, x_reg, n4_reg);
        }
    }
#endif
};

} // namespace qs_cores

#endif // QS_HC_L1_FAST_CORE_QKH_HPP
