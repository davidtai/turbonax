// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Hyper-Connection Legacy 2-Launch Decode L1 Core
// (`HcNormRotDownCore`, `HC_MODE == 8`, `DEC_V2=1, L1_V3=0, NSG=4, ROWS_SG=2, KSPLIT=1`).
//
// Exact 0-ULP KGDAG port of `src/qwen4/hc.metal` `HC_MODE == 8`:
//   - L144 `tnx_hc_norm_rot_down_write` (`BM=2`)
//   - L196 `tnx_hc_norm_rot_down_write` (`BM=1`)
//   - L346 `tnx_hc_norm_rot_down` (`BM=2`)
//   - L749 `tnx_hc_norm_rot_down` (`BM=1`)
//
// Grid: `(132, M / BM, 1)` threadgroups, TG: `(128, 1, 1)` (`NSG = 4`).

#ifndef QS_HC_NORM_ROT_DOWN_CORE_QKH_HPP
#define QS_HC_NORM_ROT_DOWN_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#if !defined(TNX_HC_COUNT) || !defined(TNX_HC_HIDDEN) || !defined(TNX_HC_N_DOWN) || !defined(TNX_HC_EPS_BITS)
#error "TNX_HC_{COUNT,HIDDEN,N_DOWN,EPS_BITS} must be defined by turbonax-fusion-gen from groups/hc/src/graphs.zig"
#endif

static_assert(TNX_HC_COUNT == 4 && TNX_HC_HIDDEN == 2048 && TNX_HC_N_DOWN == 256, "HcNormRotDownCore serves HC=4, HIDDEN=2048, N_DOWN=256");

#include "hc/hc_fwht256.qkh.hpp"

namespace qs_hooks {

template <int Bm, bool WithWrite>
struct HcNormRotDownLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR int kBm = Bm;
    QS_STATIC_CONSTEXPR bool kWithWrite = WithWrite;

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
    static QS_DEVICE QS_FORCEINLINE const device int8_t* downQRowPtr(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device int8_t*>(b.qs__op_down_q) + off;
    }

    static QS_DEVICE QS_FORCEINLINE uint4 loadDownQPtr(const device int8_t* row_p, uint k_off) {
        return *reinterpret_cast<const device uint4*>(row_p + k_off);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadDownS(QS_CONST_REF(Bindings) b, size_t idx) {
        const device float* p = reinterpret_cast<const device float*>(b.qs__op_down_s);
        return p[idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadInjW(
        QS_CONST_REF(Bindings) b,
        size_t off,
        thread uint4& iv0,
        thread uint4& iv1,
        thread uint4& iv2,
        thread uint4& iv3
    ) {
        const device bfloat* p = reinterpret_cast<const device bfloat*>(b.qs__op_inj_w);
        const device uint4* iw4 = reinterpret_cast<const device uint4*>(p + off * 4u);
        iv0 = iw4[0];
        iv1 = iw4[1];
        iv2 = iw4[2];
        iv3 = iw4[3];
    }
#endif
};

template <bool WithWrite>
struct HcNormRotDownStore {
    QS_STATIC_CONSTEXPR bool kWithWrite = WithWrite;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_down_part[(size_t)ctx.row_idx * (size_t)TNX_HC_N_DOWN + (size_t)ctx.col_idx] = v;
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
    static QS_DEVICE QS_FORCEINLINE void storeN4(QS_CONST_REF(Bindings) b, size_t off, uint4 v) {
        device bfloat* p = reinterpret_cast<device bfloat*>(b.qs__op_n4);
        *reinterpret_cast<device uint4*>(p + off) = v;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeDownPart(QS_CONST_REF(Bindings) b, size_t idx, float v) {
        device float* p = reinterpret_cast<device float*>(b.qs__op_down_part);
        p[idx] = v;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeInjPart(QS_CONST_REF(Bindings) b, size_t idx, float v) {
        device float* p = reinterpret_cast<device float*>(b.qs__op_inj_part);
        p[idx] = v;
    }
#endif
};

struct HcNormRotDownBm1NoWriteLoader { typedef HcNormRotDownLoader<1, false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcNormRotDownBm2NoWriteLoader { typedef HcNormRotDownLoader<2, false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcNormRotDownBm1WriteLoader   { typedef HcNormRotDownLoader<1, true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcNormRotDownBm2WriteLoader   { typedef HcNormRotDownLoader<2, true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };

struct HcNormRotDownNoWriteStore { typedef HcNormRotDownStore<false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };
struct HcNormRotDownWriteStore   { typedef HcNormRotDownStore<true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };

} // namespace qs_hooks

namespace qs_cores {

struct HcNormRotDownCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        constexpr qs_u32 bm = qs_u32(Binding::in_t::Impl::kBm);
        return bm * 4u * 4u + bm * qs_u32(TNX_HC_HIDDEN) * 2u;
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
        constexpr int BM = Loader::kBm;
        constexpr bool WITH_WRITE = Loader::kWithWrite;
        constexpr int HC = TNX_HC_COUNT;
        constexpr int HIDDEN = TNX_HC_HIDDEN;
        constexpr int N_DOWN = TNX_HC_N_DOWN;
        constexpr int NSG = 4;
        constexpr int ROWS_SG = 2;
        constexpr int NB_STREAM = HIDDEN / 256; // 8
        constexpr int MAX_C = NB_STREAM / NSG;  // 2
        constexpr int N_RG = N_DOWN / (NSG * ROWS_SG); // 32
        constexpr int N_PAIRS = NB_STREAM / 2;  // 4

        const int tg_x = int(QS_BLOCK_IDX_X());
        const int m_base = int(QS_BLOCK_IDX_Y()) * BM;
        if (tg_x >= HC * (N_RG + 1) || m_base >= int(p.qs__op_m_rows)) return;

        const uint sgid = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = sgid * 32u + lane;
        const float eps = as_type<float>(uint(TNX_HC_EPS_BITS));

        const bool is_down = (tg_x >= HC);
        const int d_idx = tg_x - HC;
        const int s_idx = is_down ? (d_idx / N_RG) : tg_x;
        const int rg = is_down ? (d_idx % N_RG) : N_RG;
        const size_t nw_off = size_t(s_idx) * size_t(HIDDEN);

        threadgroup float* red = reinterpret_cast<threadgroup float*>(smem_raw);

        if (is_down) {
            const uint half_sg = lane >> 4;
            const uint sub = lane & 15u;
            const size_t ds_base = size_t(s_idx) * size_t(NB_STREAM);
            const int n_a = rg * (ROWS_SG * NSG) + int(sgid) * ROWS_SG;
            const int n_b = n_a + 1;
            const device int8_t* w_row_a_p = Loader::downQRowPtr(b, size_t(n_a) * size_t(HC * HIDDEN) + size_t(s_idx) * size_t(HIDDEN));
            const device int8_t* w_row_b_p = w_row_a_p + size_t(HC * HIDDEN);

            const uint k_init = half_sg * 256u + sub * 16u;
            uint4 wqa_cur = Loader::loadDownQPtr(w_row_a_p, k_init);
            uint4 wqb_cur = Loader::loadDownQPtr(w_row_b_p, k_init);
            float dsa_cur = Loader::loadDownS(b, (ds_base + size_t(half_sg)) * size_t(N_DOWN) + size_t(n_a));
            float dsb_cur = Loader::loadDownS(b, (ds_base + size_t(half_sg)) * size_t(N_DOWN) + size_t(n_b));

            threadgroup bfloat* rot_s = reinterpret_cast<threadgroup bfloat*>(smem_raw + BM * NSG * sizeof(float));
            float2 sum_sq = float2(0.0f);

            #define TNX_HC8_DOWN_LOAD_ROW(bm_i_, k_local_)                                                 \
                do {                                                                                       \
                    const int m_idx_ = m_base + (bm_i_);                                                   \
                    const size_t stream_off_ = (size_t(m_idx_) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN); \
                    const uint4 hu_ = Loader::loadHIn(b, stream_off_ + (k_local_));                        \
                    const metal::vec<bfloat, 4> h0_ = as_type<metal::vec<bfloat, 4>>(hu_.xy);              \
                    const metal::vec<bfloat, 4> h1_ = as_type<metal::vec<bfloat, 4>>(hu_.zw);              \
                    if constexpr (WITH_WRITE) {                                                            \
                        const size_t out_off_ = size_t(m_idx_) * size_t(HIDDEN);                           \
                        const float inj_s_ = Loader::loadPrevInj(b, size_t(m_idx_) * size_t(HC) + size_t(s_idx)); \
                        const uint4 pu_ = Loader::loadPrevOut(b, out_off_ + (k_local_));                   \
                        const metal::vec<bfloat, 4> p0_ = as_type<metal::vec<bfloat, 4>>(pu_.xy);          \
                        const metal::vec<bfloat, 4> p1_ = as_type<metal::vec<bfloat, 4>>(pu_.zw);          \
                        const metal::vec<bfloat, 4> w0_ = metal::vec<bfloat, 4>(                           \
                            bfloat(float(h0_.x) + float(p0_.x) * inj_s_),                                  \
                            bfloat(float(h0_.y) + float(p0_.y) * inj_s_),                                  \
                            bfloat(float(h0_.z) + float(p0_.z) * inj_s_),                                  \
                            bfloat(float(h0_.w) + float(p0_.w) * inj_s_));                                 \
                        const metal::vec<bfloat, 4> w1_ = metal::vec<bfloat, 4>(                           \
                            bfloat(float(h1_.x) + float(p1_.x) * inj_s_),                                  \
                            bfloat(float(h1_.y) + float(p1_.y) * inj_s_),                                  \
                            bfloat(float(h1_.z) + float(p1_.z) * inj_s_),                                  \
                            bfloat(float(h1_.w) + float(p1_.w) * inj_s_));                                 \
                        sum_sq[bm_i_] = metal::fma(float(w0_.x), float(w0_.x), sum_sq[bm_i_]);             \
                        sum_sq[bm_i_] = metal::fma(float(w1_.x), float(w1_.x), sum_sq[bm_i_]);             \
                        sum_sq[bm_i_] = metal::fma(float(w0_.y), float(w0_.y), sum_sq[bm_i_]);             \
                        sum_sq[bm_i_] = metal::fma(float(w1_.y), float(w1_.y), sum_sq[bm_i_]);             \
                        sum_sq[bm_i_] = metal::fma(float(w0_.z), float(w0_.z), sum_sq[bm_i_]);             \
                        sum_sq[bm_i_] = metal::fma(float(w1_.z), float(w1_.z), sum_sq[bm_i_]);             \
                        sum_sq[bm_i_] = metal::fma(float(w0_.w), float(w0_.w), sum_sq[bm_i_]);             \
                        sum_sq[bm_i_] = metal::fma(float(w1_.w), float(w1_.w), sum_sq[bm_i_]);             \
                        *reinterpret_cast<threadgroup uint4*>(rot_s + size_t(bm_i_) * size_t(HIDDEN) + (k_local_)) = \
                            uint4(as_type<uint2>(w0_), as_type<uint2>(w1_));                               \
                    } else {                                                                               \
                        sum_sq[bm_i_] = metal::fma(float(h0_.x), float(h0_.x), sum_sq[bm_i_]);             \
                        sum_sq[bm_i_] = metal::fma(float(h1_.x), float(h1_.x), sum_sq[bm_i_]);             \
                        sum_sq[bm_i_] = metal::fma(float(h0_.y), float(h0_.y), sum_sq[bm_i_]);             \
                        sum_sq[bm_i_] = metal::fma(float(h1_.y), float(h1_.y), sum_sq[bm_i_]);             \
                        sum_sq[bm_i_] = metal::fma(float(h0_.z), float(h0_.z), sum_sq[bm_i_]);             \
                        sum_sq[bm_i_] = metal::fma(float(h1_.z), float(h1_.z), sum_sq[bm_i_]);             \
                        sum_sq[bm_i_] = metal::fma(float(h0_.w), float(h0_.w), sum_sq[bm_i_]);             \
                        sum_sq[bm_i_] = metal::fma(float(h1_.w), float(h1_.w), sum_sq[bm_i_]);             \
                        *reinterpret_cast<threadgroup uint4*>(rot_s + size_t(bm_i_) * size_t(HIDDEN) + (k_local_)) = hu_; \
                    }                                                                                      \
                } while (0)

            {
                const size_t k_local0 = size_t(sgid) * 256u + size_t(lane) * 8u;
                TNX_HC8_DOWN_LOAD_ROW(0, k_local0);
                if constexpr (BM == 2) TNX_HC8_DOWN_LOAD_ROW(1, k_local0);
            }
            {
                const size_t k_local1 = size_t(NSG + int(sgid)) * 256u + size_t(lane) * 8u;
                TNX_HC8_DOWN_LOAD_ROW(0, k_local1);
                if constexpr (BM == 2) TNX_HC8_DOWN_LOAD_ROW(1, k_local1);
            }
            #undef TNX_HC8_DOWN_LOAD_ROW

            {
                const float ss0 = metal::simd_sum(sum_sq.x);
                if (lane == 0u) red[0 * NSG + int(sgid)] = ss0;
                if constexpr (BM == 2) {
                    const float ss1 = metal::simd_sum(sum_sq.y);
                    if (lane == 0u) red[1 * NSG + int(sgid)] = ss1;
                }
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            float2 inv_rms_v = float2(0.0f);
            {
                const float total_sq0 = ((red[0] + red[1]) + red[2]) + red[3];
                inv_rms_v.x = metal::rsqrt(total_sq0 / float(HIDDEN) + eps);
                if constexpr (BM == 2) {
                    const float total_sq1 = ((red[NSG + 0] + red[NSG + 1]) + red[NSG + 2]) + red[NSG + 3];
                    inv_rms_v.y = metal::rsqrt(total_sq1 / float(HIDDEN) + eps);
                }
            }

            #define TNX_HC8_DOWN_ROT_ROW(bm_i_, k_local_, nw0_, nw1_, smask_)                              \
                do {                                                                                       \
                    const uint4 xu_ = *reinterpret_cast<const threadgroup uint4*>(rot_s + size_t(bm_i_) * size_t(HIDDEN) + (k_local_)); \
                    const metal::vec<bfloat, 4> x0_ = as_type<metal::vec<bfloat, 4>>(xu_.xy);              \
                    const metal::vec<bfloat, 4> x1_ = as_type<metal::vec<bfloat, 4>>(xu_.zw);              \
                    const float ir_ = inv_rms_v[bm_i_];                                                    \
                    const bfloat b00_ = bfloat(float(bfloat(float(x0_.x) * ir_)) * float((nw0_).x));       \
                    const bfloat b01_ = bfloat(float(bfloat(float(x0_.y) * ir_)) * float((nw0_).y));       \
                    const bfloat b02_ = bfloat(float(bfloat(float(x0_.z) * ir_)) * float((nw0_).z));       \
                    const bfloat b03_ = bfloat(float(bfloat(float(x0_.w) * ir_)) * float((nw0_).w));       \
                    const bfloat b10_ = bfloat(float(bfloat(float(x1_.x) * ir_)) * float((nw1_).x));       \
                    const bfloat b11_ = bfloat(float(bfloat(float(x1_.y) * ir_)) * float((nw1_).y));       \
                    const bfloat b12_ = bfloat(float(bfloat(float(x1_.z) * ir_)) * float((nw1_).z));       \
                    const bfloat b13_ = bfloat(float(bfloat(float(x1_.w) * ir_)) * float((nw1_).w));       \
                    float4 rv0_ = float4(                                                                  \
                        (((smask_) & 1u) != 0u) ? -float(b00_) : float(b00_),                              \
                        ((((smask_) >> 1u) & 1u) != 0u) ? -float(b01_) : float(b01_),                      \
                        ((((smask_) >> 2u) & 1u) != 0u) ? -float(b02_) : float(b02_),                      \
                        ((((smask_) >> 3u) & 1u) != 0u) ? -float(b03_) : float(b03_));                     \
                    float4 rv1_ = float4(                                                                  \
                        ((((smask_) >> 4u) & 1u) != 0u) ? -float(b10_) : float(b10_),                      \
                        ((((smask_) >> 5u) & 1u) != 0u) ? -float(b11_) : float(b11_),                      \
                        ((((smask_) >> 6u) & 1u) != 0u) ? -float(b12_) : float(b12_),                      \
                        ((((smask_) >> 7u) & 1u) != 0u) ? -float(b13_) : float(b13_));                     \
                    qs_hooks::tnx_hc_fwht256_scaled_f4(rv0_, rv1_, lane);                                  \
                    const metal::vec<bfloat, 4> rb0_ = metal::vec<bfloat, 4>(bfloat(rv0_.x), bfloat(rv0_.y), bfloat(rv0_.z), bfloat(rv0_.w)); \
                    const metal::vec<bfloat, 4> rb1_ = metal::vec<bfloat, 4>(bfloat(rv1_.x), bfloat(rv1_.y), bfloat(rv1_.z), bfloat(rv1_.w)); \
                    *reinterpret_cast<threadgroup uint4*>(rot_s + size_t(bm_i_) * size_t(HIDDEN) + (k_local_)) = \
                        uint4(as_type<uint2>(rb0_), as_type<uint2>(rb1_));                                 \
                } while (0)

            #pragma clang loop unroll(full)
            for (int c = 0; c < MAX_C; ++c) {
                const int blk = c * NSG + int(sgid);
                const size_t k_local = size_t(blk) * 256u + size_t(lane) * 8u;
                const uint4 nwu = Loader::loadNormW(b, nw_off + k_local);
                const metal::vec<bfloat, 4> nw0 = as_type<metal::vec<bfloat, 4>>(nwu.xy);
                const metal::vec<bfloat, 4> nw1 = as_type<metal::vec<bfloat, 4>>(nwu.zw);
                const uint smask = tnx_sign_mask8(nw_off + k_local);
                TNX_HC8_DOWN_ROT_ROW(0, k_local, nw0, nw1, smask);
                if constexpr (BM == 2) TNX_HC8_DOWN_ROT_ROW(1, k_local, nw0, nw1, smask);
            }
            #undef TNX_HC8_DOWN_ROT_ROW
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            float2 acc_a = float2(0.0f);
            float2 acc_b = float2(0.0f);

            for (int step = 0; step < N_PAIRS; ++step) {
                uint4 wqa_nxt = uint4(0u);
                uint4 wqb_nxt = uint4(0u);
                float dsa_nxt = 0.0f;
                float dsb_nxt = 0.0f;
                if (step + 1 < N_PAIRS) {
                    const uint g_nxt = uint(step + 1) * 2u + half_sg;
                    const uint k_nxt = g_nxt * 256u + sub * 16u;
                    wqa_nxt = Loader::loadDownQPtr(w_row_a_p, k_nxt);
                    wqb_nxt = Loader::loadDownQPtr(w_row_b_p, k_nxt);
                    const size_t ds_off = (ds_base + size_t(g_nxt)) * size_t(N_DOWN) + size_t(n_a);
                    dsa_nxt = Loader::loadDownS(b, ds_off);
                    dsb_nxt = Loader::loadDownS(b, ds_off + 1u);
                }
                const uint k_rot = (uint(step) * 2u + half_sg) * 256u + sub * 16u;
                const char4 ca0 = as_type<char4>(wqa_cur.x), ca1 = as_type<char4>(wqa_cur.y), ca2 = as_type<char4>(wqa_cur.z), ca3 = as_type<char4>(wqa_cur.w);
                const char4 cb0 = as_type<char4>(wqb_cur.x), cb1 = as_type<char4>(wqb_cur.y), cb2 = as_type<char4>(wqb_cur.z), cb3 = as_type<char4>(wqb_cur.w);
                const float4 wa0 = float4(float(ca0.x), float(ca0.y), float(ca0.z), float(ca0.w));
                const float4 wa1 = float4(float(ca1.x), float(ca1.y), float(ca1.z), float(ca1.w));
                const float4 wa2 = float4(float(ca2.x), float(ca2.y), float(ca2.z), float(ca2.w));
                const float4 wa3 = float4(float(ca3.x), float(ca3.y), float(ca3.z), float(ca3.w));
                const float4 wb0 = float4(float(cb0.x), float(cb0.y), float(cb0.z), float(cb0.w));
                const float4 wb1 = float4(float(cb1.x), float(cb1.y), float(cb1.z), float(cb1.w));
                const float4 wb2 = float4(float(cb2.x), float(cb2.y), float(cb2.z), float(cb2.w));
                const float4 wb3 = float4(float(cb3.x), float(cb3.y), float(cb3.z), float(cb3.w));
                #define TNX_HC8_DOT_ROW(bm_i_)                                                             \
                    do {                                                                                   \
                        const threadgroup uint4* rp4_ = reinterpret_cast<const threadgroup uint4*>(rot_s + size_t(bm_i_) * size_t(HIDDEN) + k_rot); \
                        const uint4 rv0_ = rp4_[0];                                                        \
                        const uint4 rv1_ = rp4_[1];                                                        \
                        const float4 r0_ = float4(as_type<metal::vec<bfloat, 4>>(rv0_.xy));                \
                        const float4 r1_ = float4(as_type<metal::vec<bfloat, 4>>(rv0_.zw));                \
                        const float4 r2_ = float4(as_type<metal::vec<bfloat, 4>>(rv1_.xy));                \
                        const float4 r3_ = float4(as_type<metal::vec<bfloat, 4>>(rv1_.zw));                \
                        const float da_ = metal::dot(wa0, r0_) + metal::dot(wa1, r1_) + metal::dot(wa2, r2_) + metal::dot(wa3, r3_); \
                        const float db_ = metal::dot(wb0, r0_) + metal::dot(wb1, r1_) + metal::dot(wb2, r2_) + metal::dot(wb3, r3_); \
                        acc_a[bm_i_] = metal::fma(da_, dsa_cur, acc_a[bm_i_]);                             \
                        acc_b[bm_i_] = metal::fma(db_, dsb_cur, acc_b[bm_i_]);                             \
                    } while (0)
                TNX_HC8_DOT_ROW(0);
                if constexpr (BM == 2) TNX_HC8_DOT_ROW(1);
                #undef TNX_HC8_DOT_ROW
                wqa_cur = wqa_nxt;
                wqb_cur = wqb_nxt;
                dsa_cur = dsa_nxt;
                dsb_cur = dsb_nxt;
            }

            {
                const float tot_a0 = metal::simd_sum(acc_a.x);
                const float tot_b0 = metal::simd_sum(acc_b.x);
                if (lane == 0u) {
                    const size_t base_dp0 = (size_t(m_base) * size_t(HC) + size_t(s_idx)) * size_t(N_DOWN);
                    Store::storeDownPart(b, base_dp0 + size_t(n_a), tot_a0);
                    Store::storeDownPart(b, base_dp0 + size_t(n_b), tot_b0);
                }
                if constexpr (BM == 2) {
                    const float tot_a1 = metal::simd_sum(acc_a.y);
                    const float tot_b1 = metal::simd_sum(acc_b.y);
                    if (lane == 0u) {
                        const size_t base_dp1 = (size_t(m_base + 1) * size_t(HC) + size_t(s_idx)) * size_t(N_DOWN);
                        Store::storeDownPart(b, base_dp1 + size_t(n_a), tot_a1);
                        Store::storeDownPart(b, base_dp1 + size_t(n_b), tot_b1);
                    }
                }
            }
        } else {
            threadgroup float* red_inj = reinterpret_cast<threadgroup float*>(smem_raw + BM * NSG * sizeof(float));
            uint4 x_bf00 = uint4(0u), x_bf01 = uint4(0u);
            uint4 x_bf10 = uint4(0u), x_bf11 = uint4(0u);
            float2 sum_sq = float2(0.0f);

            #define TNX_HC8_NORM_LOAD_ROW(bm_i_, k_local_, dst_u4_)                                        \
                do {                                                                                       \
                    const int m_idx_ = m_base + (bm_i_);                                                   \
                    const size_t stream_off_ = (size_t(m_idx_) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN); \
                    const uint4 hu_ = Loader::loadHIn(b, stream_off_ + (k_local_));                        \
                    const metal::vec<bfloat, 4> h0_ = as_type<metal::vec<bfloat, 4>>(hu_.xy);              \
                    const metal::vec<bfloat, 4> h1_ = as_type<metal::vec<bfloat, 4>>(hu_.zw);              \
                    if constexpr (WITH_WRITE) {                                                            \
                        const size_t out_off_ = size_t(m_idx_) * size_t(HIDDEN);                           \
                        const float inj_s_ = Loader::loadPrevInj(b, size_t(m_idx_) * size_t(HC) + size_t(s_idx)); \
                        const uint4 pu_ = Loader::loadPrevOut(b, out_off_ + (k_local_));                   \
                        const metal::vec<bfloat, 4> p0_ = as_type<metal::vec<bfloat, 4>>(pu_.xy);          \
                        const metal::vec<bfloat, 4> p1_ = as_type<metal::vec<bfloat, 4>>(pu_.zw);          \
                        const metal::vec<bfloat, 4> w0_ = metal::vec<bfloat, 4>(                           \
                            bfloat(float(h0_.x) + float(p0_.x) * inj_s_),                                  \
                            bfloat(float(h0_.y) + float(p0_.y) * inj_s_),                                  \
                            bfloat(float(h0_.z) + float(p0_.z) * inj_s_),                                  \
                            bfloat(float(h0_.w) + float(p0_.w) * inj_s_));                                 \
                        const metal::vec<bfloat, 4> w1_ = metal::vec<bfloat, 4>(                           \
                            bfloat(float(h1_.x) + float(p1_.x) * inj_s_),                                  \
                            bfloat(float(h1_.y) + float(p1_.y) * inj_s_),                                  \
                            bfloat(float(h1_.z) + float(p1_.z) * inj_s_),                                  \
                            bfloat(float(h1_.w) + float(p1_.w) * inj_s_));                                 \
                        sum_sq[bm_i_] = metal::fma(float(w0_.x), float(w0_.x), sum_sq[bm_i_]);             \
                        sum_sq[bm_i_] = metal::fma(float(w1_.x), float(w1_.x), sum_sq[bm_i_]);             \
                        sum_sq[bm_i_] = metal::fma(float(w0_.y), float(w0_.y), sum_sq[bm_i_]);             \
                        sum_sq[bm_i_] = metal::fma(float(w1_.y), float(w1_.y), sum_sq[bm_i_]);             \
                        sum_sq[bm_i_] = metal::fma(float(w0_.z), float(w0_.z), sum_sq[bm_i_]);             \
                        sum_sq[bm_i_] = metal::fma(float(w1_.z), float(w1_.z), sum_sq[bm_i_]);             \
                        sum_sq[bm_i_] = metal::fma(float(w0_.w), float(w0_.w), sum_sq[bm_i_]);             \
                        sum_sq[bm_i_] = metal::fma(float(w1_.w), float(w1_.w), sum_sq[bm_i_]);             \
                        const uint4 wu_ = uint4(as_type<uint2>(w0_), as_type<uint2>(w1_));                 \
                        Store::storeHNext(b, stream_off_ + (k_local_), wu_);                               \
                        (dst_u4_) = wu_;                                                                   \
                    } else {                                                                               \
                        sum_sq[bm_i_] = metal::fma(float(h0_.x), float(h0_.x), sum_sq[bm_i_]);             \
                        sum_sq[bm_i_] = metal::fma(float(h1_.x), float(h1_.x), sum_sq[bm_i_]);             \
                        sum_sq[bm_i_] = metal::fma(float(h0_.y), float(h0_.y), sum_sq[bm_i_]);             \
                        sum_sq[bm_i_] = metal::fma(float(h1_.y), float(h1_.y), sum_sq[bm_i_]);             \
                        sum_sq[bm_i_] = metal::fma(float(h0_.z), float(h0_.z), sum_sq[bm_i_]);             \
                        sum_sq[bm_i_] = metal::fma(float(h1_.z), float(h1_.z), sum_sq[bm_i_]);             \
                        sum_sq[bm_i_] = metal::fma(float(h0_.w), float(h0_.w), sum_sq[bm_i_]);             \
                        sum_sq[bm_i_] = metal::fma(float(h1_.w), float(h1_.w), sum_sq[bm_i_]);             \
                        (dst_u4_) = hu_;                                                                   \
                    }                                                                                      \
                } while (0)

            {
                const size_t k_local0 = size_t(sgid) * 256u + size_t(lane) * 8u;
                TNX_HC8_NORM_LOAD_ROW(0, k_local0, x_bf00);
                if constexpr (BM == 2) TNX_HC8_NORM_LOAD_ROW(1, k_local0, x_bf10);
            }
            {
                const size_t k_local1 = size_t(NSG + int(sgid)) * 256u + size_t(lane) * 8u;
                TNX_HC8_NORM_LOAD_ROW(0, k_local1, x_bf01);
                if constexpr (BM == 2) TNX_HC8_NORM_LOAD_ROW(1, k_local1, x_bf11);
            }
            #undef TNX_HC8_NORM_LOAD_ROW

            {
                const float ss0 = metal::simd_sum(sum_sq.x);
                if (lane == 0u) red[0 * NSG + int(sgid)] = ss0;
                if constexpr (BM == 2) {
                    const float ss1 = metal::simd_sum(sum_sq.y);
                    if (lane == 0u) red[1 * NSG + int(sgid)] = ss1;
                }
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            float2 inv_rms_v = float2(0.0f);
            {
                const float total_sq0 = ((red[0] + red[1]) + red[2]) + red[3];
                inv_rms_v.x = metal::rsqrt(total_sq0 / float(HIDDEN) + eps);
                if constexpr (BM == 2) {
                    const float total_sq1 = ((red[NSG + 0] + red[NSG + 1]) + red[NSG + 2]) + red[NSG + 3];
                    inv_rms_v.y = metal::rsqrt(total_sq1 / float(HIDDEN) + eps);
                }
            }

            float4 inj_acc0 = float4(0.0f);
            float4 inj_acc1 = float4(0.0f);

            #define TNX_HC8_NORM_STORE_ROW(bm_i_, k_local_, xu_val_, inj_dst_, nw0_, nw1_, iv0_, iv1_, iv2_, iv3_) \
                do {                                                                                       \
                    const int m_idx_ = m_base + (bm_i_);                                                   \
                    const size_t stream_off_ = (size_t(m_idx_) * size_t(HC) + size_t(s_idx)) * size_t(HIDDEN); \
                    const metal::vec<bfloat, 4> x0_ = as_type<metal::vec<bfloat, 4>>((xu_val_).xy);        \
                    const metal::vec<bfloat, 4> x1_ = as_type<metal::vec<bfloat, 4>>((xu_val_).zw);        \
                    const float ir_ = inv_rms_v[bm_i_];                                                    \
                    const metal::vec<bfloat, 4> out0_ = metal::vec<bfloat, 4>(                             \
                        bfloat(float(bfloat(float(x0_.x) * ir_)) * float((nw0_).x)),                       \
                        bfloat(float(bfloat(float(x0_.y) * ir_)) * float((nw0_).y)),                       \
                        bfloat(float(bfloat(float(x0_.z) * ir_)) * float((nw0_).z)),                       \
                        bfloat(float(bfloat(float(x0_.w) * ir_)) * float((nw0_).w)));                      \
                    const metal::vec<bfloat, 4> out1_ = metal::vec<bfloat, 4>(                             \
                        bfloat(float(bfloat(float(x1_.x) * ir_)) * float((nw1_).x)),                       \
                        bfloat(float(bfloat(float(x1_.y) * ir_)) * float((nw1_).y)),                       \
                        bfloat(float(bfloat(float(x1_.z) * ir_)) * float((nw1_).z)),                       \
                        bfloat(float(bfloat(float(x1_.w) * ir_)) * float((nw1_).w)));                      \
                    (inj_dst_) = metal::fma(float4(float(out0_.x)), float4(as_type<metal::vec<bfloat, 4>>((iv0_).xy)), (inj_dst_)); \
                    (inj_dst_) = metal::fma(float4(float(out1_.x)), float4(as_type<metal::vec<bfloat, 4>>((iv2_).xy)), (inj_dst_)); \
                    (inj_dst_) = metal::fma(float4(float(out0_.y)), float4(as_type<metal::vec<bfloat, 4>>((iv0_).zw)), (inj_dst_)); \
                    (inj_dst_) = metal::fma(float4(float(out1_.y)), float4(as_type<metal::vec<bfloat, 4>>((iv2_).zw)), (inj_dst_)); \
                    (inj_dst_) = metal::fma(float4(float(out0_.z)), float4(as_type<metal::vec<bfloat, 4>>((iv1_).xy)), (inj_dst_)); \
                    (inj_dst_) = metal::fma(float4(float(out1_.z)), float4(as_type<metal::vec<bfloat, 4>>((iv3_).xy)), (inj_dst_)); \
                    (inj_dst_) = metal::fma(float4(float(out0_.w)), float4(as_type<metal::vec<bfloat, 4>>((iv1_).zw)), (inj_dst_)); \
                    (inj_dst_) = metal::fma(float4(float(out1_.w)), float4(as_type<metal::vec<bfloat, 4>>((iv3_).zw)), (inj_dst_)); \
                    Store::storeN4(b, stream_off_ + (k_local_), uint4(as_type<uint2>(out0_), as_type<uint2>(out1_))); \
                } while (0)

            {
                const size_t k_local0 = size_t(sgid) * 256u + size_t(lane) * 8u;
                const uint4 nwu0 = Loader::loadNormW(b, nw_off + k_local0);
                const metal::vec<bfloat, 4> nw0 = as_type<metal::vec<bfloat, 4>>(nwu0.xy);
                const metal::vec<bfloat, 4> nw1 = as_type<metal::vec<bfloat, 4>>(nwu0.zw);
                uint4 iv0, iv1, iv2, iv3;
                Loader::loadInjW(b, nw_off + k_local0, iv0, iv1, iv2, iv3);
                TNX_HC8_NORM_STORE_ROW(0, k_local0, x_bf00, inj_acc0, nw0, nw1, iv0, iv1, iv2, iv3);
                if constexpr (BM == 2) TNX_HC8_NORM_STORE_ROW(1, k_local0, x_bf10, inj_acc1, nw0, nw1, iv0, iv1, iv2, iv3);
            }
            {
                const size_t k_local1 = size_t(NSG + int(sgid)) * 256u + size_t(lane) * 8u;
                const uint4 nwu1 = Loader::loadNormW(b, nw_off + k_local1);
                const metal::vec<bfloat, 4> nw0 = as_type<metal::vec<bfloat, 4>>(nwu1.xy);
                const metal::vec<bfloat, 4> nw1 = as_type<metal::vec<bfloat, 4>>(nwu1.zw);
                uint4 iv0, iv1, iv2, iv3;
                Loader::loadInjW(b, nw_off + k_local1, iv0, iv1, iv2, iv3);
                TNX_HC8_NORM_STORE_ROW(0, k_local1, x_bf01, inj_acc0, nw0, nw1, iv0, iv1, iv2, iv3);
                if constexpr (BM == 2) TNX_HC8_NORM_STORE_ROW(1, k_local1, x_bf11, inj_acc1, nw0, nw1, iv0, iv1, iv2, iv3);
            }
            #undef TNX_HC8_NORM_STORE_ROW

            #pragma clang loop unroll(full)
            for (int o = 0; o < HC; ++o) {
                const float ss0 = metal::simd_sum(inj_acc0[o]);
                if (lane == 0u) red_inj[(0 * NSG + int(sgid)) * HC + o] = ss0;
                if constexpr (BM == 2) {
                    const float ss1 = metal::simd_sum(inj_acc1[o]);
                    if (lane == 0u) red_inj[(1 * NSG + int(sgid)) * HC + o] = ss1;
                }
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (tid < uint(BM * HC)) {
                const int bi = int(tid) / HC;
                const int o = int(tid) % HC;
                float tot = 0.0f;
                #pragma clang loop unroll(full)
                for (int g = 0; g < NSG; ++g) tot += red_inj[(bi * NSG + g) * HC + o];
                Store::storeInjPart(b, (size_t(m_base + bi) * size_t(HC) + size_t(s_idx)) * size_t(HC) + size_t(o), tot);
            }
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_HC_NORM_ROT_DOWN_CORE_QKH_HPP
