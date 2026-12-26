// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Q2-G64 LM-Head + HINT8 Top-32 Rerank Cores (`groups/nax_int8/`).
//
// Exact 0-ULP ports of `src/w8a8/hint8_decode.metal` (`HINT8_STEP == 14, 15, 17`):
//   1. `Hint8ToQ2G64Core`      (`L750`): `tnx_hint8_to_q2_g64`, 0 B SMEM, TG `(256, 1, 1)`
//   2. `Q2G64NaxSmallMCore`    (`L116`, `L126`, `L291`, `L292`): `Q2_WIDE_NAX_SMALLM`, 9,216 B SMEM, TG `(128, 1, 1)`
//   3. `Q2G64GemvTop32Core`    (`L173`, `L177`, `L260`, `L261`, ...): `BM=1..3, STAGE_X=1, SUM64_TG=1`, TG `(256, 1, 1)`
//   4. `Q2Top32RerankBlkCore`  (`L115`, `L124`, `L153`, `L155`): `IS_ROW_MODE=0`, `lse` (k=32) & `nolse_k16` (k=16), TG `(256, 1, 1)`
// Zero user stack allocas across all 11 generated shaders.

#ifndef QS_Q2_LM_HEAD_CORE_QKH_HPP
#define QS_Q2_LM_HEAD_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

namespace qs_hooks {

// ── 1. Hint8ToQ2G64 loader / store ──
struct Hint8ToQ2G64Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_wq[(size_t)ctx.row_idx * 2048u + (size_t)ctx.col_idx];
    }
};

struct Hint8ToQ2G64Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u8 apply(qs_u8 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_wq_q2[(size_t)ctx.row_idx * 512u + (size_t)ctx.col_idx] = v;
        return v;
    }
};

// ── 2. Q2G64NaxSmallM loaders / stores ──
template <bool kNeedLseVal>
struct Q2G64NaxSmallMLoaderBase {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kIsExt = false;
    QS_STATIC_CONSTEXPR int kBnSg = 16;
    QS_STATIC_CONSTEXPR bool kNeedLse = kNeedLseVal;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * 2048u + (size_t)ctx.col_idx];
    }
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int k_dim(QS_PARAM_REF(Params) p) { return int(p.qs__op_k_dim); }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int vocab(QS_PARAM_REF(Params) p) { return int(p.qs__op_vocab); }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int num_tgs(QS_PARAM_REF(Params) p) { return int(p.qs__op_num_tgs); }
    static QS_DEVICE QS_FORCEINLINE constexpr int topk_p1() { return 4; }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE bool has_mask(QS_PARAM_REF(Params) p) { return p.qs__op_has_mask != 0u; }
    static QS_DEVICE QS_FORCEINLINE constexpr bool topk1() { return false; }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE float round_score(float sc, QS_PARAM_REF(Params)) { return float(bfloat(sc)); }
#endif
};

struct Q2G64NaxSmallMLse0Loader { typedef Q2G64NaxSmallMLoaderBase<false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2G64NaxSmallMLse1Loader { typedef Q2G64NaxSmallMLoaderBase<true> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };

struct Q2G64Pass1Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_out_v[(size_t)ctx.row_idx * 4u + (size_t)ctx.col_idx] = v;
        return v;
    }
};

// ── 3. Q2G64GemvTop32 loaders (BM = 1..3 x LSE = 0..1) ──
template <int kBmVal, bool kNeedLseVal>
struct Q2G64GemvTop32LoaderBase {
    static_assert(kBmVal >= 1 && kBmVal <= 3, "Q2G64GemvTop32 supports BM in 1..3");
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kIsExt = false;
    QS_STATIC_CONSTEXPR int kBm = kBmVal;
    QS_STATIC_CONSTEXPR bool kWideRegW = false;
    QS_STATIC_CONSTEXPR bool kNeedLse = kNeedLseVal;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * 2048u + (size_t)ctx.col_idx];
    }
};

struct Q2G64GemvBm1Lse0Loader { typedef Q2G64GemvTop32LoaderBase<1, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2G64GemvBm1Lse1Loader { typedef Q2G64GemvTop32LoaderBase<1, true> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2G64GemvBm2Lse0Loader { typedef Q2G64GemvTop32LoaderBase<2, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2G64GemvBm2Lse1Loader { typedef Q2G64GemvTop32LoaderBase<2, true> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2G64GemvBm3Lse0Loader { typedef Q2G64GemvTop32LoaderBase<3, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2G64GemvBm3Lse1Loader { typedef Q2G64GemvTop32LoaderBase<3, true> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };

// ── 4. Q2Top32RerankBlk loaders / stores ──
template <bool kNeedLseVal, int kRerankKVal, bool kIsBf16Val = false>
struct Q2Top32RerankBlkLoaderBase {
    static_assert(kRerankKVal == 16 || kRerankKVal == 32, "RERANK_K must be 16 or 32");
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kIsExt = false;
    QS_STATIC_CONSTEXPR bool kNeedLse = kNeedLseVal;
    QS_STATIC_CONSTEXPR bool kReturnTopK = false;
    QS_STATIC_CONSTEXPR int kRerankK = kRerankKVal;
    QS_STATIC_CONSTEXPR bool kIsBf16 = kIsBf16Val;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * 2048u + (size_t)ctx.col_idx];
    }
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int vocab(QS_PARAM_REF(Params) p) { return int(p.qs__op_vocab); }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int num_tgs(QS_PARAM_REF(Params) p) { return int(p.qs__op_num_tgs); }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int n_tot(QS_PARAM_REF(Params) p) { return int(p.qs__op_n_tot); }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int k_dim(QS_PARAM_REF(Params) p) { return int(p.qs__op_k_dim); }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int topk(QS_PARAM_REF(Params) p) { return int(p.qs__op_topk); }
    static QS_DEVICE QS_FORCEINLINE constexpr int topk_p1() { return 4; }
    static QS_DEVICE QS_FORCEINLINE constexpr bool is_row() { return false; }
    static QS_DEVICE QS_FORCEINLINE constexpr uint rerank_k() { return uint(kRerankKVal); }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE float round_score(float sc, QS_PARAM_REF(Params)) { return float(bfloat(sc)); }
#endif
};

struct Q2Top32RerankBlkLseLoader { typedef Q2Top32RerankBlkLoaderBase<true, 32, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2Top32RerankBlkNoLseK16Loader { typedef Q2Top32RerankBlkLoaderBase<false, 16, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2Top32RerankBlkLseBf16Loader { typedef Q2Top32RerankBlkLoaderBase<true, 32, true> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) { return ctx.qs__op_x_rot[(size_t)ctx.row_idx * 2048u + (size_t)ctx.col_idx]; } };
struct Q2Top32RerankBlkNoLseK16Bf16Loader { typedef Q2Top32RerankBlkLoaderBase<false, 16, true> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) { return ctx.qs__op_x_rot[(size_t)ctx.row_idx * 2048u + (size_t)ctx.col_idx]; } };

struct Q2Top32RerankStore {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(qs_i32 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_top_ids[(size_t)ctx.row_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

// =============================================================================
// Core 1: Hint8ToQ2G64Core (`L750`, HINT8_STEP == 14)
// =============================================================================
struct Hint8ToQ2G64Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() { return 0u; }


    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        const int N = int(p.qs__op_n_rows);
        const int K = int(p.qs__op_k_dim);
        const int n_g64 = K / 64;
        const size_t total_g = size_t(N) * size_t(n_g64);
        const size_t idx = size_t(QS_BLOCK_IDX_X()) * 256u + size_t(uint(QS_HW_WARP_ID()) * 32u + uint(QS_HW_LANE_ID()));
        if (idx >= total_g) return;

        const int n = int(idx / size_t(n_g64));
        const int g64 = int(idx % size_t(n_g64));
        const device uint4* win = reinterpret_cast<const device uint4*>(
            b.qs__op_wq + size_t(n) * size_t(K) + size_t(g64) * 64u);
        const uint4 v0 = win[0];
        const uint4 v1 = win[1];
        const uint4 v2 = win[2];
        const uint4 v3 = win[3];

        int cmin = 127;
        int cmax = -128;
#define Q2_MINMAX_U32(W_)                                                                      \
        do {                                                                                   \
            const char4 c_ = as_type<char4>((W_));                                             \
            cmin = min(cmin, min(min(int(c_.x), int(c_.y)), min(int(c_.z), int(c_.w))));       \
            cmax = max(cmax, max(max(int(c_.x), int(c_.y)), max(int(c_.z), int(c_.w))));       \
        } while (0)
#define Q2_MINMAX_U4(V_) \
        do { Q2_MINMAX_U32((V_).x); Q2_MINMAX_U32((V_).y); Q2_MINMAX_U32((V_).z); Q2_MINMAX_U32((V_).w); } while (0)
        Q2_MINMAX_U4(v0);
        Q2_MINMAX_U4(v1);
        Q2_MINMAX_U4(v2);
        Q2_MINMAX_U4(v3);
#undef Q2_MINMAX_U4
#undef Q2_MINMAX_U32

        const float s_blk = float(b.qs__op_ws[size_t(g64 >> 2) * size_t(N) + size_t(n)]);
        const float w0 = float(cmin) * s_blk;
        const float w1 = float(cmax) * s_blk;
        const float w_min = min(w0, w1);
        const float w_max = max(w0, w1);
        const float span = w_max - w_min;
        const half qs_h = half((span > 0.0f) ? (span / 3.0f) : 0.0f);
        const half qb_h = half(w_min);
        reinterpret_cast<device half*>(b.qs__op_ws_q2)[idx] = qs_h;
        reinterpret_cast<device half*>(b.qs__op_wb_q2)[idx] = qb_h;

        const float qs_f = float(qs_h);
        const float qb_f = float(qb_h);
        const float inv_s = (qs_f > 0.0f) ? (1.0f / qs_f) : 0.0f;

#define Q2_PACK_BYTE(W_)                                                                            \
        (uint(clamp(int(rint((float(as_type<char4>((W_)).x) * s_blk - qb_f) * inv_s)), 0, 3))       \
        | (uint(clamp(int(rint((float(as_type<char4>((W_)).y) * s_blk - qb_f) * inv_s)), 0, 3)) << 2) \
        | (uint(clamp(int(rint((float(as_type<char4>((W_)).z) * s_blk - qb_f) * inv_s)), 0, 3)) << 4) \
        | (uint(clamp(int(rint((float(as_type<char4>((W_)).w) * s_blk - qb_f) * inv_s)), 0, 3)) << 6))
#define Q2_PACK_U4(V_) \
        (Q2_PACK_BYTE((V_).x) | (Q2_PACK_BYTE((V_).y) << 8) | (Q2_PACK_BYTE((V_).z) << 16) | (Q2_PACK_BYTE((V_).w) << 24))
        const uint p0 = Q2_PACK_U4(v0);
        const uint p1 = Q2_PACK_U4(v1);
        const uint p2 = Q2_PACK_U4(v2);
        const uint p3 = Q2_PACK_U4(v3);
#undef Q2_PACK_U4
#undef Q2_PACK_BYTE
        *reinterpret_cast<device uint4*>(
            b.qs__op_wq_q2 + size_t(n) * size_t(K / 4) + size_t(g64) * 16u) =
            uint4(p0, p1, p2, p3);
#else
        (void)b;
        (void)p;
#endif
    }
};

// =============================================================================
// Core 2: Q2G64NaxSmallMCore (`L116`/`L126`/`L291`/`L292` served + F5b Q2_WIDE_NAX)
// =============================================================================
struct Q2G64NaxSmallMCore {
    QS_STATIC_CONSTEXPR qs_u32 kSmemBytes = 4u * 16u * 72u * 2u; // 9,216 B

    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        typedef typename Binding::in_t::Impl Loader;
        return (Loader::kBnSg == 16) ? kSmemBytes : 18432u;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE int q2_imin(int a, int b) { return a < b ? a : b; }
    static QS_DEVICE QS_FORCEINLINE int q2_imax(int a, int b) { return a > b ? a : b; }
    static QS_DEVICE QS_FORCEINLINE bool q2_isfinite(float x) {
        return (as_type<uint>(x) & 0x7f800000u) != 0x7f800000u;
    }
    template <bool kIsExt, typename Fn>
    static QS_DEVICE QS_FORCEINLINE void q2_for_kr(int top_k_p1, Fn fn) {
        if constexpr (!kIsExt) {
#pragma clang loop unroll(full)
            for (int kr = 0; kr < 4; ++kr) fn(kr);
        } else {
            for (int kr = 0; kr < top_k_p1; ++kr) fn(kr);
        }
    }

    template <typename Loader, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void q2_nax_reduce_scores_tile(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        const threadgroup float* scores_all,
        int m_base,
        int rows_t,
        int n0,
        int tgid,
        uint sgi,
        uint lane,
        int VOCAB,
        int NUM_TGS,
        bool has_mask
    ) {
        using namespace metal;
        constexpr bool kIsExt = Loader::kIsExt;
        constexpr int BN_SG = Loader::kBnSg;
        constexpr bool NEED_LSE = Loader::kNeedLse;
        constexpr int NSG = 4;
        constexpr int N_CHUNKS = (BN_SG == 16) ? 2 : NSG;
        const int TOP_K_P1 = Loader::topk_p1();
        const bool topk1 = Loader::topk1();

        for (int r = int(sgi); r < rows_t; r += NSG) {
            const int m_row = m_base + r;
            const size_t ms_idx = size_t(m_row) * size_t(NUM_TGS) + size_t(tgid);
            if (topk1) {
                float best_v = -INFINITY;
                int best_i = VOCAB;
#pragma clang loop unroll(full)
                for (int ch = 0; ch < N_CHUNKS; ++ch) {
                    const int sg_c = (BN_SG == 16) ? (ch * 2 + int(lane >> 4u)) : ch;
                    const int local_col = (BN_SG == 16) ? int(lane & 15u) : int(lane);
                    const int col_n = n0 + ch * 32 + int(lane);
                    if (col_n < VOCAB) {
                        bool is_masked = false;
                        if (has_mask) is_masked = (b.qs__op_mask[col_n] != 0u);
                        if (!is_masked) {
                            const float sc = scores_all[sg_c * (16 * BN_SG) + r * BN_SG + local_col];
                            const float cval = Loader::round_score(sc, p);
                            if (q2_isfinite(cval)) {
                                if (cval > best_v || (cval == best_v && col_n < best_i)) {
                                    best_v = cval;
                                    best_i = col_n;
                                }
                            }
                        }
                    }
                }
                const float pmax = simd_max(best_v);
                const uint pidu = simd_min((best_v == pmax) ? uint(best_i) : 0xFFFFFFFFu);
                if (lane == 0u) {
                    b.qs__op_out_v[ms_idx] = pmax;
                    b.qs__op_out_i[ms_idx] = q2_isfinite(pmax) ? int(pidu) : VOCAB;
                }
            } else {
                float top_v = -INFINITY;
                int top_i = VOCAB;
                float acc_max = -INFINITY;
                float acc_sum = 0.0f;
#pragma clang loop unroll(full)
                for (int ch = 0; ch < N_CHUNKS; ++ch) {
                    const int sg_c = (BN_SG == 16) ? (ch * 2 + int(lane >> 4u)) : ch;
                    const int local_col = (BN_SG == 16) ? int(lane & 15u) : int(lane);
                    const int col_n = n0 + ch * 32 + int(lane);
                    float val = -INFINITY;
                    int idx = VOCAB;
                    if (col_n < VOCAB) {
                        bool is_masked = false;
                        if (has_mask) is_masked = (b.qs__op_mask[col_n] != 0u);
                        if (!is_masked) {
                            const float sc = scores_all[sg_c * (16 * BN_SG) + r * BN_SG + local_col];
                            const float cval = Loader::round_score(sc, p);
                            if (q2_isfinite(cval)) {
                                val = cval;
                                idx = col_n;
                            }
                        }
                    }
                    if constexpr (NEED_LSE) {
                        const float lmax = simd_max(val);
                        const float lsum = simd_sum((q2_isfinite(val) && q2_isfinite(lmax)) ? exp(val - lmax) : 0.0f);
                        if (q2_isfinite(lmax) && lsum > 0.0f) {
                            if (acc_max == -INFINITY) {
                                acc_max = lmax;
                                acc_sum = lsum;
                            } else if (lmax > acc_max) {
                                acc_sum = acc_sum * exp(acc_max - lmax) + lsum;
                                acc_max = lmax;
                            } else {
                                acc_sum += lsum * exp(lmax - acc_max);
                            }
                        }
                    }
                    if (ch == 0) {
                        q2_for_kr<kIsExt>(TOP_K_P1, [&](int kr) __attribute__((always_inline)) {
                            const float bval = simd_max(val);
                            const uint bidu = simd_min((val == bval) ? uint(idx) : 0xFFFFFFFFu);
                            const uint win = simd_min((val == bval && uint(idx) == bidu) ? lane : 64u);
                            if (lane == uint(kr)) {
                                top_v = bval;
                                top_i = q2_isfinite(bval) ? int(bidu) : VOCAB;
                            }
                            if (lane == win) { val = -INFINITY; idx = VOCAB; }
                        });
                    } else {
                        const float thresh_v = simd_shuffle(top_v, ushort(TOP_K_P1 - 1));
                        const int thresh_i = simd_shuffle(top_i, ushort(TOP_K_P1 - 1));
                        const float cmax = simd_max(val);
                        const uint cidu = simd_min((val == cmax) ? uint(idx) : 0xFFFFFFFFu);
                        if (cmax > thresh_v || (cmax == thresh_v && cidu < uint(thresh_i))) {
                            float mv = (lane < uint(TOP_K_P1)) ? top_v : -INFINITY;
                            int mi = (lane < uint(TOP_K_P1)) ? top_i : VOCAB;
                            q2_for_kr<kIsExt>(TOP_K_P1, [&](int kr) __attribute__((always_inline)) {
                                const float bval = simd_max(val);
                                const uint bidu = simd_min((val == bval) ? uint(idx) : 0xFFFFFFFFu);
                                const uint win = simd_min((val == bval && uint(idx) == bidu) ? lane : 64u);
                                if (lane == uint(TOP_K_P1 + kr)) {
                                    mv = bval;
                                    mi = q2_isfinite(bval) ? int(bidu) : VOCAB;
                                }
                                if (lane == win) { val = -INFINITY; idx = VOCAB; }
                            });
                            q2_for_kr<kIsExt>(TOP_K_P1, [&](int kr) __attribute__((always_inline)) {
                                const float bval = simd_max(mv);
                                const uint bidu = simd_min((mv == bval) ? uint(mi) : 0xFFFFFFFFu);
                                const uint win = simd_min((mv == bval && uint(mi) == bidu) ? lane : 64u);
                                if (lane == uint(kr)) {
                                    top_v = bval;
                                    top_i = q2_isfinite(bval) ? int(bidu) : VOCAB;
                                }
                                if (lane == win) { mv = -INFINITY; mi = VOCAB; }
                            });
                        }
                    }
                }
                if constexpr (NEED_LSE) {
                    if (lane == 0u) {
                        b.qs__op_out_max[ms_idx] = acc_max;
                        b.qs__op_out_sum[ms_idx] = acc_sum;
                    }
                }
                if (lane < uint(TOP_K_P1)) {
                    const size_t base_k = ms_idx * size_t(TOP_K_P1);
                    b.qs__op_out_v[base_k + size_t(lane)] = top_v;
                    b.qs__op_out_i[base_k + size_t(lane)] = q2_isfinite(top_v) ? top_i : VOCAB;
                }
            }
        }
    }
#endif

    template <typename Loader, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_m16_tile(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        const device half* x_p0,
        const device uchar* w_row,
        const device half* ws_q2,
        const device half* wb_q2,
        size_t sb_row_off,
        threadgroup half* w_sg,
        threadgroup half* w_dst,
        threadgroup float* scores_all,
        threadgroup float* scores_sg,
        bool live_row,
        int m_base,
        int rows_t,
        int K,
        int ng64,
        int n0,
        int tgid,
        uint sgi,
        uint lane,
        int VOCAB,
        int NUM_TGS,
        bool has_mask
    ) {
        using namespace metal;
        using namespace mpp::tensor_ops;
        constexpr int BN_SG = Loader::kBnSg;
        constexpr int BK = 64;
        constexpr int W_STRIDE = 72;
        const ushort4 q2_mask_h = ushort4(0x6400u);
        const half4 q2_bias_h = half4(1024.0h);

        constexpr auto mm_desc = matmul2d_descriptor(
            16, BN_SG, BK, false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<mm_desc, metal::execution_simdgroup> gemm_op;
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tA_ref(
            const_cast<device half*>(x_p0), dextents<int32_t, 2>(BK, rows_t), array<int32_t, 2>({1, K}));
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(
            w_sg, dextents<int32_t, 2>(BK, BN_SG), array<int32_t, 2>({1, W_STRIDE}));
        auto c0 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
        TNX_FOR_HELD_V(c0, ci0) c0[ci0] = 0.0f;

        uint2 pw_cur = live_row ? *reinterpret_cast<const device uint2*>(w_row) : uint2(0);
        half qs_cur = live_row ? ws_q2[sb_row_off] : 0.0h;
        half qb_cur = live_row ? wb_q2[sb_row_off] : 0.0h;

        for (int g = 0; g < ng64; ++g) {
            uint2 pw_nxt = uint2(0);
            half qs_nxt = 0.0h;
            half qb_nxt = 0.0h;
            const int g_nxt = g + 1;
            if (g_nxt < ng64 && live_row) {
                pw_nxt = *reinterpret_cast<const device uint2*>(w_row + size_t(g_nxt) * 16u);
                qs_nxt = ws_q2[sb_row_off + size_t(g_nxt)];
                qb_nxt = wb_q2[sb_row_off + size_t(g_nxt)];
            }

            if (live_row) {
                const half4 qs4 = half4(qs_cur);
                const half4 qb4 = half4(qb_cur);
                half4 h0, h1, h2, h3;
                const uint uv0 = pw_cur.x;
                const ushort4 a00 = ushort4(uv0, uv0 >> 2, uv0 >> 4, uv0 >> 6) & ushort4(3u);
                const ushort4 a01 = ushort4(uv0 >> 8, uv0 >> 10, uv0 >> 12, uv0 >> 14) & ushort4(3u);
                const ushort4 a02 = ushort4(uv0 >> 16, uv0 >> 18, uv0 >> 20, uv0 >> 22) & ushort4(3u);
                const ushort4 a03 = ushort4(uv0 >> 24, uv0 >> 26, uv0 >> 28, uv0 >> 30) & ushort4(3u);
                h0 = as_type<half4>(a00 | q2_mask_h) - q2_bias_h;
                h1 = as_type<half4>(a01 | q2_mask_h) - q2_bias_h;
                h2 = as_type<half4>(a02 | q2_mask_h) - q2_bias_h;
                h3 = as_type<half4>(a03 | q2_mask_h) - q2_bias_h;
                *reinterpret_cast<threadgroup uint4*>(w_dst + 0)  = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
                *reinterpret_cast<threadgroup uint4*>(w_dst + 8)  = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
                const uint uv1 = pw_cur.y;
                const ushort4 a10 = ushort4(uv1, uv1 >> 2, uv1 >> 4, uv1 >> 6) & ushort4(3u);
                const ushort4 a11 = ushort4(uv1 >> 8, uv1 >> 10, uv1 >> 12, uv1 >> 14) & ushort4(3u);
                const ushort4 a12 = ushort4(uv1 >> 16, uv1 >> 18, uv1 >> 20, uv1 >> 22) & ushort4(3u);
                const ushort4 a13 = ushort4(uv1 >> 24, uv1 >> 26, uv1 >> 28, uv1 >> 30) & ushort4(3u);
                h0 = as_type<half4>(a10 | q2_mask_h) - q2_bias_h;
                h1 = as_type<half4>(a11 | q2_mask_h) - q2_bias_h;
                h2 = as_type<half4>(a12 | q2_mask_h) - q2_bias_h;
                h3 = as_type<half4>(a13 | q2_mask_h) - q2_bias_h;
                *reinterpret_cast<threadgroup uint4*>(w_dst + 16) = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
                *reinterpret_cast<threadgroup uint4*>(w_dst + 24) = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
            } else {
#pragma clang loop unroll(full)
                for (int u = 0; u < 4; ++u) {
                    *reinterpret_cast<threadgroup uint4*>(w_dst + u * 8) = uint4(0);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const size_t k_off = size_t(g) * 64u;
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tA0(
                const_cast<device half*>(x_p0 + k_off), dextents<int32_t, 2>(BK, rows_t), array<int32_t, 2>({1, K}));
            gemm_op.run(tA0, tB, c0);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            pw_cur = pw_nxt;
            qs_cur = qs_nxt;
            qb_cur = qb_nxt;
        }
        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(
            scores_sg, dextents<int32_t, 2>(BN_SG, 16), array<int32_t, 2>({1, BN_SG}));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c0.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        q2_nax_reduce_scores_tile<Loader>(b, p, scores_all, m_base, rows_t, n0, tgid, sgi, lane, VOCAB, NUM_TGS, has_mask);
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        using namespace mpp::tensor_ops;
        typedef typename Binding::in_t::Impl Loader;
        constexpr bool kIsExt = Loader::kIsExt;
        constexpr int BN_SG = Loader::kBnSg;
        constexpr int NSG = 4;
        constexpr int BN = NSG * BN_SG;
        constexpr int BK = 64;
        constexpr int W_STRIDE = 72;

        const int M = int(p.qs__op_m_rows);
        const int rows_init = min(16, M);
        const int K = Loader::k_dim(p);
        const int ng64 = K / 64;
        const int VOCAB = Loader::vocab(p);
        const int NUM_TGS = Loader::num_tgs(p);
        const bool has_mask = Loader::has_mask(p);
        const uint sgi = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        const int row_in_sg = (BN_SG == 16) ? int(lane >> 1u) : int(lane);
        const int half_k = (BN_SG == 16) ? int(lane & 1u) : 0;
        const int tgid = int(QS_BLOCK_IDX_X());
        const int n0 = tgid * BN;
        const int n_sg = n0 + int(sgi) * BN_SG;
        const int n_row = n_sg + row_in_sg;
        const bool live_row = (n_row < VOCAB);

        threadgroup half* w_sg = reinterpret_cast<threadgroup half*>(smem_raw) + int(sgi) * (BN_SG * W_STRIDE);
        threadgroup half* w_dst = w_sg + row_in_sg * W_STRIDE + half_k * 32;
        threadgroup float* scores_all = reinterpret_cast<threadgroup float*>(smem_raw);
        threadgroup float* scores_sg = scores_all + int(sgi) * (16 * BN_SG);

        const ushort4 q2_mask_h = ushort4(0x6400u);
        const half4 q2_bias_h = half4(1024.0h);
#define Q2_NAX_DECODE16(u_, h0_, h1_, h2_, h3_)                                           \
        do {                                                                              \
            const uint uv_ = (u_);                                                        \
            const ushort4 a0_ = ushort4(uv_, uv_ >> 2, uv_ >> 4, uv_ >> 6) & ushort4(3u); \
            const ushort4 a1_ = ushort4(uv_ >> 8, uv_ >> 10, uv_ >> 12, uv_ >> 14) & ushort4(3u); \
            const ushort4 a2_ = ushort4(uv_ >> 16, uv_ >> 18, uv_ >> 20, uv_ >> 22) & ushort4(3u); \
            const ushort4 a3_ = ushort4(uv_ >> 24, uv_ >> 26, uv_ >> 28, uv_ >> 30) & ushort4(3u); \
            (h0_) = as_type<half4>(a0_ | q2_mask_h) - q2_bias_h;                          \
            (h1_) = as_type<half4>(a1_ | q2_mask_h) - q2_bias_h;                          \
            (h2_) = as_type<half4>(a2_ | q2_mask_h) - q2_bias_h;                          \
            (h3_) = as_type<half4>(a3_ | q2_mask_h) - q2_bias_h;                          \
        } while (0)

        const device uchar* w_row = live_row ? (b.qs__op_wq_q2 + size_t(n_row) * size_t(K / 4) + size_t(half_k) * 8u) : nullptr;
        const device half* ws_q2 = reinterpret_cast<const device half*>(b.qs__op_ws_q2);
        const device half* wb_q2 = reinterpret_cast<const device half*>(b.qs__op_wb_q2);
        const size_t sb_row_off = live_row ? (size_t(n_row) * size_t(ng64)) : 0u;
        const device half* x_all = reinterpret_cast<const device half*>(b.qs__op_x_rot);

        if constexpr (kIsExt && BN_SG == 32) {
            // Q2_WIDE_NAX 4-tile M-chunk weight reuse (up to 64 rows per w_sg decode, M up to 1024)
            constexpr auto mm_desc = matmul2d_descriptor(
                16, BN_SG, BK, false, true, false,
                matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<mm_desc, metal::execution_simdgroup> gemm_op;
            tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(
                w_sg, dextents<int32_t, 2>(BK, BN_SG), array<int32_t, 2>({1, W_STRIDE}));
            tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(
                scores_sg, dextents<int32_t, 2>(BN_SG, 16), array<int32_t, 2>({1, BN_SG}));
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tA_ref(
                const_cast<device half*>(x_all), dextents<int32_t, 2>(BK, q2_imin(16, M)), array<int32_t, 2>({1, K}));
            auto c0 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
            auto c1 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
            auto c2 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
            auto c3 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();

            for (int m_chunk = 0; m_chunk < M; m_chunk += 64) {
                const int rows_chunk = q2_imin(64, M - m_chunk);
                const int n_tiles = (rows_chunk + 15) / 16;
                const int rows0 = q2_imin(16, rows_chunk);
                const int rows1 = q2_imax(0, q2_imin(16, rows_chunk - 16));
                const int rows2 = q2_imax(0, q2_imin(16, rows_chunk - 32));
                const int rows3 = q2_imax(0, q2_imin(16, rows_chunk - 48));

                TNX_FOR_HELD_V(c0, ci0) c0[ci0] = 0.0f;
                if (n_tiles > 1) { TNX_FOR_HELD_V(c1, ci1) c1[ci1] = 0.0f; }
                if (n_tiles > 2) { TNX_FOR_HELD_V(c2, ci2) c2[ci2] = 0.0f; }
                if (n_tiles > 3) { TNX_FOR_HELD_V(c3, ci3) c3[ci3] = 0.0f; }

                const device half* x_p0 = x_all + size_t(m_chunk) * size_t(K);
                const device half* x_p1 = x_p0 + size_t(16) * size_t(K);
                const device half* x_p2 = x_p0 + size_t(32) * size_t(K);
                const device half* x_p3 = x_p0 + size_t(48) * size_t(K);

                half qs_cur = live_row ? ws_q2[sb_row_off] : 0.0h;
                half qb_cur = live_row ? wb_q2[sb_row_off] : 0.0h;
                uint4 pw4_cur = live_row ? *reinterpret_cast<const device uint4*>(w_row) : uint4(0);

                for (int g = 0; g < ng64; ++g) {
                    const int g_nxt = g + 1;
                    half qs_nxt = 0.0h, qb_nxt = 0.0h;
                    uint4 pw4_nxt = uint4(0);
                    if (g_nxt < ng64 && live_row) {
                        qs_nxt = ws_q2[sb_row_off + size_t(g_nxt)];
                        qb_nxt = wb_q2[sb_row_off + size_t(g_nxt)];
                        pw4_nxt = *reinterpret_cast<const device uint4*>(w_row + size_t(g_nxt) * 16u);
                    }
                    if (live_row) {
                        const half4 qs4 = half4(qs_cur);
                        const half4 qb4 = half4(qb_cur);
                        half4 h0, h1, h2, h3;
                        Q2_NAX_DECODE16(pw4_cur.x, h0, h1, h2, h3);
                        *reinterpret_cast<threadgroup uint4*>(w_dst + 0)  = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
                        *reinterpret_cast<threadgroup uint4*>(w_dst + 8)  = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
                        Q2_NAX_DECODE16(pw4_cur.y, h0, h1, h2, h3);
                        *reinterpret_cast<threadgroup uint4*>(w_dst + 16) = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
                        *reinterpret_cast<threadgroup uint4*>(w_dst + 24) = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
                        Q2_NAX_DECODE16(pw4_cur.z, h0, h1, h2, h3);
                        *reinterpret_cast<threadgroup uint4*>(w_dst + 32) = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
                        *reinterpret_cast<threadgroup uint4*>(w_dst + 40) = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
                        Q2_NAX_DECODE16(pw4_cur.w, h0, h1, h2, h3);
                        *reinterpret_cast<threadgroup uint4*>(w_dst + 48) = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
                        *reinterpret_cast<threadgroup uint4*>(w_dst + 56) = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
                    } else {
#pragma clang loop unroll(full)
                        for (int u = 0; u < 8; ++u) {
                            *reinterpret_cast<threadgroup uint4*>(w_dst + u * 8) = uint4(0);
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    const size_t k_off = size_t(g) * 64u;
                    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA0(
                        const_cast<device half*>(x_p0 + k_off), dextents<int32_t, 2>(BK, rows0), array<int32_t, 2>({1, K}));
                    gemm_op.run(tA0, tB, c0);
                    if (n_tiles > 1) {
                        tensor<device half, dextents<int32_t, 2>, tensor_inline> tA1(
                            const_cast<device half*>(x_p1 + k_off), dextents<int32_t, 2>(BK, rows1), array<int32_t, 2>({1, K}));
                        gemm_op.run(tA1, tB, c1);
                    }
                    if (n_tiles > 2) {
                        tensor<device half, dextents<int32_t, 2>, tensor_inline> tA2(
                            const_cast<device half*>(x_p2 + k_off), dextents<int32_t, 2>(BK, rows2), array<int32_t, 2>({1, K}));
                        gemm_op.run(tA2, tB, c2);
                    }
                    if (n_tiles > 3) {
                        tensor<device half, dextents<int32_t, 2>, tensor_inline> tA3(
                            const_cast<device half*>(x_p3 + k_off), dextents<int32_t, 2>(BK, rows3), array<int32_t, 2>({1, K}));
                        gemm_op.run(tA3, tB, c3);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    qs_cur = qs_nxt; qb_cur = qb_nxt;
                    pw4_cur = pw4_nxt;
                }

                for (int t = 0; t < n_tiles; ++t) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (t == 0) c0.store(tS);
                    else if (t == 1) c1.store(tS);
                    else if (t == 2) c2.store(tS);
                    else c3.store(tS);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const int m_t = m_chunk + t * 16;
                    const int rows_t = q2_imin(16, M - m_t);
                    q2_nax_reduce_scores_tile<Loader>(b, p, scores_all, m_t, rows_t, n0, tgid, sgi, lane, VOCAB, NUM_TGS, has_mask);
                }
                if (m_chunk + 64 < M) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        } else if constexpr (kIsExt) {
            for (int m_base = 0; m_base < M; m_base += 16) {
                if (m_base > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
                run_m16_tile<Loader>(
                    b, p, x_all + size_t(m_base) * size_t(K), w_row, ws_q2, wb_q2, sb_row_off,
                    w_sg, w_dst, scores_all, scores_sg, live_row, m_base, q2_imin(16, M - m_base),
                    K, ng64, n0, tgid, sgi, lane, VOCAB, NUM_TGS, has_mask);
            }
        } else {
            run_m16_tile<Loader>(
                b, p, x_all, w_row, ws_q2, wb_q2, sb_row_off,
                w_sg, w_dst, scores_all, scores_sg, live_row, 0, rows_init,
                K, ng64, n0, tgid, sgi, lane, VOCAB, NUM_TGS, has_mask);
        }
#undef Q2_NAX_DECODE16
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

// =============================================================================
// Core 3: Q2G64GemvTop32Core (`L173`/`L177`/`L260`/`L261` served BM=1..3 sx1_sg1
//         AND F5b STEP 15 SIMT GEMV + WideGemv, 100% scalarized -> 0 allocas!)
// =============================================================================
struct Q2G64GemvTop32Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        typedef typename Binding::in_t::Impl Loader;
        if constexpr (Loader::kIsExt) {
            if constexpr (Loader::kWideRegW) {
                return Loader::kNeedLse ? 27648u : 26624u;
            } else {
                return qs_u32(Loader::kBm) * 384u;
            }
        } else {
            constexpr qs_u32 BM = qs_u32(Loader::kBm);
            return BM * (512u * 8u + 32u * 4u + 2u * 32u * 4u); // BM * 4480 B
        }
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE int q2_imin(int a, int b) { return a < b ? a : b; }
    static QS_DEVICE QS_FORCEINLINE bool q2_isfinite(float x) {
        return (as_type<uint>(x) & 0x7f800000u) != 0x7f800000u;
    }
    static QS_DEVICE QS_FORCEINLINE float q2_simd_fmax(float v) {
        using namespace metal;
        float ov;
        ov = simd_shuffle_xor(v, ushort(1));  v = (ov > v) ? ov : v;
        ov = simd_shuffle_xor(v, ushort(2));  v = (ov > v) ? ov : v;
        ov = simd_shuffle_xor(v, ushort(4));  v = (ov > v) ? ov : v;
        ov = simd_shuffle_xor(v, ushort(8));  v = (ov > v) ? ov : v;
        ov = simd_shuffle_xor(v, ushort(16)); v = (ov > v) ? ov : v;
        return v;
    }
    static QS_DEVICE QS_FORCEINLINE uint q2_simd_umin(uint v) {
        using namespace metal;
        uint ov;
        ov = simd_shuffle_xor(v, ushort(1));  v = (ov < v) ? ov : v;
        ov = simd_shuffle_xor(v, ushort(2));  v = (ov < v) ? ov : v;
        ov = simd_shuffle_xor(v, ushort(4));  v = (ov < v) ? ov : v;
        ov = simd_shuffle_xor(v, ushort(8));  v = (ov < v) ? ov : v;
        ov = simd_shuffle_xor(v, ushort(16)); v = (ov < v) ? ov : v;
        return v;
    }
    static QS_DEVICE QS_FORCEINLINE void q2_simt_decode16(
        uint uv,
        thread metal::half4& h0, thread metal::half4& h1,
        thread metal::half4& h2, thread metal::half4& h3
    ) {
        using namespace metal;
        const ushort4 q2_mask_h = ushort4(0x6400u);
        const half4 q2_bias_h = half4(1024.0h);
        const ushort4 a0 = ushort4(uv, uv >> 2, uv >> 4, uv >> 6) & ushort4(3u);
        const ushort4 a1 = ushort4(uv >> 8, uv >> 10, uv >> 12, uv >> 14) & ushort4(3u);
        const ushort4 a2 = ushort4(uv >> 16, uv >> 18, uv >> 20, uv >> 22) & ushort4(3u);
        const ushort4 a3 = ushort4(uv >> 24, uv >> 26, uv >> 28, uv >> 30) & ushort4(3u);
        h0 = as_type<half4>(a0 | q2_mask_h) - q2_bias_h;
        h1 = as_type<half4>(a1 | q2_mask_h) - q2_bias_h;
        h2 = as_type<half4>(a2 | q2_mask_h) - q2_bias_h;
        h3 = as_type<half4>(a3 | q2_mask_h) - q2_bias_h;
    }
    static QS_DEVICE QS_FORCEINLINE float q2_simt_dot32_dev(
        const device metal::half4* xp,
        metal::half4 h0, metal::half4 h1, metal::half4 h2, metal::half4 h3,
        metal::half4 h4, metal::half4 h5, metal::half4 h6, metal::half4 h7,
        bool want_sum, thread float& sum_out
    ) {
        using namespace metal;
        const half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
        half4 ha = h0 * x0;
        ha = fma(h1, x1, ha); ha = fma(h2, x2, ha); ha = fma(h3, x3, ha);
        ha = fma(h4, x4, ha); ha = fma(h5, x5, ha); ha = fma(h6, x6, ha);
        ha = fma(h7, x7, ha);
        if (want_sum) {
            const half4 xs = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
            sum_out = (float(xs.x) + float(xs.y)) + (float(xs.z) + float(xs.w));
        }
        return (float(ha.x) + float(ha.y)) + (float(ha.z) + float(ha.w));
    }
    static QS_DEVICE QS_FORCEINLINE void q2_simt_bitonic_merge(
        int pass, uint lane, float v, int id, thread float& top_v, thread int& top_i
    ) {
        using namespace metal;
        if (pass == 0) {
            for (uint kb = 2u; kb <= 32u; kb <<= 1) {
                for (uint jb = kb >> 1; jb > 0u; jb >>= 1) {
                    const float ov = simd_shuffle_xor(v, ushort(jb));
                    const int oi = simd_shuffle_xor(id, ushort(jb));
                    const bool want_hi = ((lane & kb) == 0u) ^ ((lane & jb) != 0u);
                    const bool o_gt = (ov > v) || (ov == v && oi < id);
                    if (o_gt == want_hi) { v = ov; id = oi; }
                }
            }
            top_v = v;
            top_i = id;
        } else {
            for (uint kb = 2u; kb <= 32u; kb <<= 1) {
                for (uint jb = kb >> 1; jb > 0u; jb >>= 1) {
                    const float ov = simd_shuffle_xor(v, ushort(jb));
                    const int oi = simd_shuffle_xor(id, ushort(jb));
                    const bool want_hi = ((lane & kb) != 0u) ^ ((lane & jb) != 0u);
                    const bool o_gt = (ov > v) || (ov == v && oi < id);
                    if (o_gt == want_hi) { v = ov; id = oi; }
                }
            }
            float mv = top_v;
            int mi = top_i;
            if (v > mv || (v == mv && id < mi)) { mv = v; mi = id; }
            for (uint jb = 16u; jb > 0u; jb >>= 1) {
                const float ov = simd_shuffle_xor(mv, ushort(jb));
                const int oi = simd_shuffle_xor(mi, ushort(jb));
                const bool want_hi = ((lane & jb) == 0u);
                const bool o_gt = (ov > mv) || (ov == mv && oi < mi);
                if (o_gt == want_hi) { mv = ov; mi = oi; }
            }
            top_v = mv;
            top_i = mi;
        }
    }

    /// 100% scalarized extended STEP 15 SIMT GEMV (`TM=1/8`, `M=1..1024`, `TOP_K_P1=1..32`)
    /// & WideGemv (`WIDE_REG_W`, `TM=8`, `M=17..128`, `K<=2048`, `TOP_K_P1=1..8`) -> 0 stack allocas!
    template <typename Loader, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_gemv_ext(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw,
        int tgid,
        uint sgi,
        uint lane
    ) {
        using namespace metal;
        constexpr int TM = Loader::kBm;
        constexpr bool WIDE_REG_W = Loader::kWideRegW;
        constexpr bool NEED_LSE = Loader::kNeedLse;
        constexpr int NSG = 8, LPR = 8, ROWS_SG = 4, ROWS_PASS = 32, N_PASSES = 4, BN = 128;

        const int M = int(p.qs__op_m_rows);
        const int K = Loader::k_dim();
        const int ng64 = K / 64;
        const int VOCAB = Loader::vocab();
        const int NUM_TGS = Loader::num_tgs();
        const int TOP_K_P1 = Loader::topk_p1();
        const bool has_mask = Loader::has_mask();
        const bool sum64_tg = Loader::sum64_tg();
        const bool topk1 = Loader::topk1();

        const uint tid = sgi * 32u + lane;
        const int row_in_sg = int(lane) / LPR;
        const int lk = int(lane) & (LPR - 1);
        const int n0 = tgid * BN;
        const int tg_row32 = int(sgi) * ROWS_SG + row_in_sg;

        const device half* x_rot = reinterpret_cast<const device half*>(b.qs__op_x_rot);
        const device half* ws_q2 = reinterpret_cast<const device half*>(b.qs__op_ws_q2);
        const device half* wb_q2 = reinterpret_cast<const device half*>(b.qs__op_wb_q2);

        if constexpr (WIDE_REG_W) {
            constexpr int WIDE_CAP = 128;
            constexpr int MAX_TOPK = 8;
            threadgroup float* x_sum64 = reinterpret_cast<threadgroup float*>(smem_raw);
            threadgroup float* tg_v = x_sum64 + WIDE_CAP * 32;
            threadgroup int* tg_i = reinterpret_cast<threadgroup int*>(tg_v + TM * ROWS_PASS);
            threadgroup float* run_v = reinterpret_cast<threadgroup float*>(tg_i + TM * ROWS_PASS);
            threadgroup int* run_i = reinterpret_cast<threadgroup int*>(run_v + WIDE_CAP * MAX_TOPK);
            threadgroup float* run_max = reinterpret_cast<threadgroup float*>(run_i + WIDE_CAP * MAX_TOPK);
            threadgroup float* run_sum = run_max + WIDE_CAP;

            {
                const int k_base = int(tid) * 8;
                const int g64 = int(tid >> 3);
                const int sub = int(tid & 7u);
                const bool valid_k = (k_base < K);
                for (int m = 0; m < M; ++m) {
                    float s8 = 0.0f;
                    if (valid_k) {
                        const device half4* xr = reinterpret_cast<const device half4*>(x_rot + size_t(m) * size_t(K) + size_t(k_base));
                        const half4 x0 = xr[0], x1 = xr[1];
                        s8 = (float(x0.x) + float(x0.y) + float(x0.z) + float(x0.w))
                           + (float(x1.x) + float(x1.y) + float(x1.z) + float(x1.w));
                    }
                    s8 += simd_shuffle_xor(s8, ushort(1));
                    s8 += simd_shuffle_xor(s8, ushort(2));
                    s8 += simd_shuffle_xor(s8, ushort(4));
                    if (sub == 0 && g64 < ng64) x_sum64[m * 32 + g64] = s8;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            for (int pass = 0; pass < N_PASSES; ++pass) {
                const int n = n0 + pass * ROWS_PASS + tg_row32;
                const bool live_n = (n < VOCAB);
                const int n_safe = q2_imin(n, VOCAB - 1);
                const device uchar* w_row = b.qs__op_wq_q2 + size_t(n_safe) * size_t(K / 4);
                const device half* ws_row = ws_q2 + size_t(n_safe) * size_t(ng64);
                const device half* wb_row = wb_q2 + size_t(n_safe) * size_t(ng64);

                typename Loader::Reg4 reg4;
                auto load_reg = [&](int it, thread uint4* pw, thread half* qs, thread half* qb) __attribute__((always_inline)) {
                    const int g = lk + it * LPR;
                    if (g < ng64) {
                        *pw = *reinterpret_cast<const device uint4*>(w_row + size_t(g) * 16u);
                        *qs = ws_row[g];
                        *qb = wb_row[g];
                    } else {
                        *pw = uint4(0); *qs = 0.0h; *qb = 0.0h;
                    }
                };
                load_reg(0, &reg4.pw0, &reg4.qs0, &reg4.qb0);
                load_reg(1, &reg4.pw1, &reg4.qs1, &reg4.qb1);
                load_reg(2, &reg4.pw2, &reg4.qs2, &reg4.qb2);
                load_reg(3, &reg4.pw3, &reg4.qs3, &reg4.qb3);

                bool masked = false;
                if (lk == 0 && live_n && has_mask) masked = (b.qs__op_mask[n] != 0u);
                const bool active = (lk == 0) && live_n && !masked;

                for (int m_base = 0; m_base < M; m_base += TM) {
                    typename Loader::template Bank<int> m_idx;
                    typename Loader::template Bank<float> acc;
                    Loader::unroll_tm([&](auto ic) __attribute__((always_inline)) {
                        constexpr int ml = decltype(ic)::value;
                        m_idx.template at<ml>() = q2_imin(m_base + ml, M - 1);
                        acc.template at<ml>() = 0.0f;
                    });

                    auto step_reg = [&](int it, uint4 pw, half qs, half qb) __attribute__((always_inline)) {
                        const int g = lk + it * LPR;
                        if (g < ng64) {
                            const float qs_f = float(qs);
                            const float qb_f = float(qb);
                            half4 h0, h1, h2, h3, h4, h5, h6, h7;
                            q2_simt_decode16(pw.x, h0, h1, h2, h3);
                            q2_simt_decode16(pw.y, h4, h5, h6, h7);
                            typename Loader::template Bank<float> d_grp;
                            float dummy_s = 0.0f;
                            Loader::unroll_tm([&](auto ic) __attribute__((always_inline)) {
                                constexpr int ml = decltype(ic)::value;
                                const device half4* xp = reinterpret_cast<const device half4*>(x_rot + size_t(m_idx.template at<ml>()) * size_t(K) + size_t(g) * 64u);
                                d_grp.template at<ml>() = q2_simt_dot32_dev(xp, h0, h1, h2, h3, h4, h5, h6, h7, false, dummy_s);
                            });
                            q2_simt_decode16(pw.z, h0, h1, h2, h3);
                            q2_simt_decode16(pw.w, h4, h5, h6, h7);
                            Loader::unroll_tm([&](auto ic) __attribute__((always_inline)) {
                                constexpr int ml = decltype(ic)::value;
                                const int mi = m_idx.template at<ml>();
                                const device half4* xp = reinterpret_cast<const device half4*>(x_rot + size_t(mi) * size_t(K) + size_t(g) * 64u + 32u);
                                const float d = d_grp.template at<ml>() + q2_simt_dot32_dev(xp, h0, h1, h2, h3, h4, h5, h6, h7, false, dummy_s);
                                const float sx = x_sum64[mi * 32 + g];
                                acc.template at<ml>() = fma(d, qs_f, fma(sx, qb_f, acc.template at<ml>()));
                            });
                        }
                    };
                    step_reg(0, reg4.pw0, reg4.qs0, reg4.qb0);
                    step_reg(1, reg4.pw1, reg4.qs1, reg4.qb1);
                    step_reg(2, reg4.pw2, reg4.qs2, reg4.qb2);
                    step_reg(3, reg4.pw3, reg4.qs3, reg4.qb3);

                    Loader::unroll_tm([&](auto ic) __attribute__((always_inline)) {
                        constexpr int ml = decltype(ic)::value;
                        thread float& a = acc.template at<ml>();
                        a += simd_shuffle_xor(a, ushort(1));
                        a += simd_shuffle_xor(a, ushort(2));
                        a += simd_shuffle_xor(a, ushort(4));
                    });

                    if (lk == 0) {
                        Loader::unroll_tm([&](auto ic) __attribute__((always_inline)) {
                            constexpr int ml = decltype(ic)::value;
                            float val = -INFINITY;
                            int idx = VOCAB;
                            if (active) {
                                const float cval = Loader::round_score(acc.template at<ml>(), p);
                                if (q2_isfinite(cval)) { val = cval; idx = n; }
                            }
                            tg_v[ml * ROWS_PASS + tg_row32] = val;
                            tg_i[ml * ROWS_PASS + tg_row32] = idx;
                        });
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    const int m_sg = m_base + int(sgi);
                    if (m_sg < M) {
                        float v = tg_v[int(sgi) * ROWS_PASS + int(lane)];
                        int id = tg_i[int(sgi) * ROWS_PASS + int(lane)];
                        if (topk1) {
                            const float pmax = q2_simd_fmax(v);
                            const uint pidu = q2_simd_umin((v == pmax) ? uint(id) : 0xFFFFFFFFu);
                            if (lane == 0u) {
                                const int pid = q2_isfinite(pmax) ? int(pidu) : VOCAB;
                                if (pass == 0) {
                                    run_v[m_sg] = pmax;
                                    run_i[m_sg] = pid;
                                } else {
                                    const float prev_v = run_v[m_sg];
                                    const int prev_i = run_i[m_sg];
                                    if (pmax > prev_v || (pmax == prev_v && pid < prev_i)) {
                                        run_v[m_sg] = pmax;
                                        run_i[m_sg] = pid;
                                    }
                                }
                            }
                        } else {
                            if constexpr (NEED_LSE) {
                                const float pmax = q2_simd_fmax(v);
                                const float psum = simd_sum((q2_isfinite(v) && q2_isfinite(pmax)) ? exp(v - pmax) : 0.0f);
                                if (lane == 0u) {
                                    if (pass == 0) {
                                        run_max[m_sg] = (q2_isfinite(pmax) && psum > 0.0f) ? pmax : -INFINITY;
                                        run_sum[m_sg] = (q2_isfinite(pmax) && psum > 0.0f) ? psum : 0.0f;
                                    } else if (q2_isfinite(pmax) && psum > 0.0f) {
                                        const float prev_m = run_max[m_sg];
                                        const float prev_s = run_sum[m_sg];
                                        if (prev_m == -INFINITY) {
                                            run_max[m_sg] = pmax; run_sum[m_sg] = psum;
                                        } else if (pmax > prev_m) {
                                            run_sum[m_sg] = prev_s * exp(prev_m - pmax) + psum;
                                            run_max[m_sg] = pmax;
                                        } else {
                                            run_sum[m_sg] = prev_s + psum * exp(pmax - prev_m);
                                        }
                                    }
                                }
                            }
                            const int run_base = m_sg * TOP_K_P1;
                            if (pass == 0) {
                                for (int r = 0; r < TOP_K_P1; ++r) {
                                    const float best = q2_simd_fmax(v);
                                    const uint best_idu = q2_simd_umin((v == best) ? uint(id) : 0xFFFFFFFFu);
                                    const uint win = q2_simd_umin((v == best && uint(id) == best_idu) ? lane : 64u);
                                    if (lane == 0u) {
                                        run_v[run_base + r] = best;
                                        run_i[run_base + r] = q2_isfinite(best) ? int(best_idu) : VOCAB;
                                    }
                                    if (lane == win) { v = -INFINITY; id = VOCAB; }
                                }
                            } else {
                                const float thresh_v = run_v[run_base + (TOP_K_P1 - 1)];
                                const int thresh_i = run_i[run_base + (TOP_K_P1 - 1)];
                                const float pass_max = q2_simd_fmax(v);
                                const uint pass_idu = q2_simd_umin((v == pass_max) ? uint(id) : 0xFFFFFFFFu);
                                if (pass_max > thresh_v || (pass_max == thresh_v && pass_idu < uint(thresh_i))) {
                                    float mv = (lane < uint(TOP_K_P1)) ? run_v[run_base + int(lane)] : -INFINITY;
                                    int mi = (lane < uint(TOP_K_P1)) ? run_i[run_base + int(lane)] : VOCAB;
                                    for (int r = 0; r < TOP_K_P1; ++r) {
                                        const float best = q2_simd_fmax(v);
                                        const uint best_idu = q2_simd_umin((v == best) ? uint(id) : 0xFFFFFFFFu);
                                        const uint win = q2_simd_umin((v == best && uint(id) == best_idu) ? lane : 64u);
                                        if (lane == uint(TOP_K_P1 + r)) {
                                            mv = best; mi = q2_isfinite(best) ? int(best_idu) : VOCAB;
                                        }
                                        if (lane == win) { v = -INFINITY; id = VOCAB; }
                                    }
                                    for (int r = 0; r < TOP_K_P1; ++r) {
                                        const float best = q2_simd_fmax(mv);
                                        const uint best_idu = q2_simd_umin((mv == best) ? uint(mi) : 0xFFFFFFFFu);
                                        const uint win = q2_simd_umin((mv == best && uint(mi) == best_idu) ? lane : 64u);
                                        if (lane == 0u) {
                                            run_v[run_base + r] = best;
                                            run_i[run_base + r] = q2_isfinite(best) ? int(best_idu) : VOCAB;
                                        }
                                        if (lane == win) { mv = -INFINITY; mi = VOCAB; }
                                    }
                                }
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            for (int m = int(sgi); m < M; m += NSG) {
                const size_t ms_idx = size_t(m) * size_t(NUM_TGS) + size_t(tgid);
                if (topk1) {
                    if (lane == 0u) {
                        b.qs__op_out_v[ms_idx] = run_v[m];
                        b.qs__op_out_i[ms_idx] = run_i[m];
                    }
                } else {
                    if constexpr (NEED_LSE) {
                        if (lane == 0u) {
                            b.qs__op_out_max[ms_idx] = run_max[m];
                            b.qs__op_out_sum[ms_idx] = run_sum[m];
                        }
                    }
                    if (lane < uint(TOP_K_P1)) {
                        const size_t base_k = ms_idx * size_t(TOP_K_P1);
                        b.qs__op_out_v[base_k + size_t(lane)] = run_v[m * TOP_K_P1 + int(lane)];
                        b.qs__op_out_i[base_k + size_t(lane)] = run_i[m * TOP_K_P1 + int(lane)];
                    }
                }
            }
        } else {
            // Scalarized `!WIDE_REG_W` (`TM=1` for M=1, `TM=8` for M=2..1024, SUM64_TG=0|1, STAGE_X=0, 0 allocas)
            threadgroup float* x_sum64 = reinterpret_cast<threadgroup float*>(smem_raw);
            threadgroup float* tg_v = x_sum64 + TM * 32;
            threadgroup int* tg_i = reinterpret_cast<threadgroup int*>(tg_v + TM * ROWS_PASS);

            const int m_limit = (TM == 1) ? 1 : M;
            for (int m_base = 0; m_base < m_limit; m_base += TM) {
                if (m_base > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
                typename Loader::template Bank<int> m_idx;
                Loader::unroll_tm([&](auto ic) __attribute__((always_inline)) {
                    constexpr int ml = decltype(ic)::value;
                    m_idx.template at<ml>() = q2_imin(m_base + ml, M - 1);
                });

                if (sum64_tg) {
                    const int k_base = int(tid) * 8;
                    const int g64 = int(tid >> 3);
                    const int sub = int(tid & 7u);
                    const bool valid_k = (k_base < K);
                    Loader::unroll_tm([&](auto ic) __attribute__((always_inline)) {
                        constexpr int ml = decltype(ic)::value;
                        float s8 = 0.0f;
                        if (valid_k) {
                            const device half4* xr = reinterpret_cast<const device half4*>(x_rot + size_t(m_idx.template at<ml>()) * size_t(K) + size_t(k_base));
                            const half4 x0 = xr[0], x1 = xr[1];
                            s8 = (float(x0.x) + float(x0.y) + float(x0.z) + float(x0.w))
                               + (float(x1.x) + float(x1.y) + float(x1.z) + float(x1.w));
                        }
                        s8 += simd_shuffle_xor(s8, ushort(1));
                        s8 += simd_shuffle_xor(s8, ushort(2));
                        s8 += simd_shuffle_xor(s8, ushort(4));
                        if (sub == 0 && g64 < ng64) x_sum64[ml * 32 + g64] = s8;
                    });
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                typename Loader::template Bank<float> best_v;
                typename Loader::template Bank<int> best_i;
                Loader::unroll_tm([&](auto ic) __attribute__((always_inline)) {
                    constexpr int ml = decltype(ic)::value;
                    best_v.template at<ml>() = -INFINITY;
                    best_i.template at<ml>() = VOCAB;
                });
                float acc_max = -INFINITY;
                float acc_sum = 0.0f;
                float top_v = -INFINITY;
                int top_i = VOCAB;

                for (int pass = 0; pass < N_PASSES; ++pass) {
                    const int n = n0 + pass * ROWS_PASS + tg_row32;
                    const bool live_n = (n < VOCAB);
                    const int n_safe = q2_imin(n, VOCAB - 1);
                    const device uchar* w_row = b.qs__op_wq_q2 + size_t(n_safe) * size_t(K / 4);
                    const device half* ws_row = ws_q2 + size_t(n_safe) * size_t(ng64);
                    const device half* wb_row = wb_q2 + size_t(n_safe) * size_t(ng64);

                    typename Loader::template Bank<float> acc;
                    Loader::unroll_tm([&](auto ic) __attribute__((always_inline)) {
                        acc.template at<decltype(ic)::value>() = 0.0f;
                    });

                    if (lk < ng64) {
                        uint4 pw_cur = *reinterpret_cast<const device uint4*>(w_row + size_t(lk) * 16u);
                        half qs_cur = ws_row[lk];
                        half qb_cur = wb_row[lk];
                        for (int g = lk; g < ng64; g += LPR) {
                            uint4 pw_nxt = uint4(0);
                            half qs_nxt = 0.0h, qb_nxt = 0.0h;
                            const int g_nxt = g + LPR;
                            if (g_nxt < ng64) {
                                pw_nxt = *reinterpret_cast<const device uint4*>(w_row + size_t(g_nxt) * 16u);
                                qs_nxt = ws_row[g_nxt];
                                qb_nxt = wb_row[g_nxt];
                            }
                            const float qs_f = float(qs_cur);
                            const float qb_f = float(qb_cur);

                            half4 h0, h1, h2, h3, h4, h5, h6, h7;
                            q2_simt_decode16(pw_cur.x, h0, h1, h2, h3);
                            q2_simt_decode16(pw_cur.y, h4, h5, h6, h7);
                            typename Loader::template Bank<float> d_grp;
                            typename Loader::template Bank<float> s_grp;
                            Loader::unroll_tm([&](auto ic) __attribute__((always_inline)) {
                                constexpr int ml = decltype(ic)::value;
                                const device half4* xp = reinterpret_cast<const device half4*>(x_rot + size_t(m_idx.template at<ml>()) * size_t(K) + size_t(g) * 64u);
                                s_grp.template at<ml>() = 0.0f;
                                d_grp.template at<ml>() = q2_simt_dot32_dev(xp, h0, h1, h2, h3, h4, h5, h6, h7, !sum64_tg, s_grp.template at<ml>());
                            });
                            q2_simt_decode16(pw_cur.z, h0, h1, h2, h3);
                            q2_simt_decode16(pw_cur.w, h4, h5, h6, h7);
                            Loader::unroll_tm([&](auto ic) __attribute__((always_inline)) {
                                constexpr int ml = decltype(ic)::value;
                                const device half4* xp = reinterpret_cast<const device half4*>(x_rot + size_t(m_idx.template at<ml>()) * size_t(K) + size_t(g) * 64u + 32u);
                                float s_hi = 0.0f;
                                const float d = d_grp.template at<ml>() + q2_simt_dot32_dev(xp, h0, h1, h2, h3, h4, h5, h6, h7, !sum64_tg, s_hi);
                                const float sx = sum64_tg ? x_sum64[ml * 32 + g] : (s_grp.template at<ml>() + s_hi);
                                acc.template at<ml>() = fma(d, qs_f, fma(sx, qb_f, acc.template at<ml>()));
                            });
                            pw_cur = pw_nxt; qs_cur = qs_nxt; qb_cur = qb_nxt;
                        }
                    }

                    Loader::unroll_tm([&](auto ic) __attribute__((always_inline)) {
                        thread float& a = acc.template at<decltype(ic)::value>();
                        a += simd_shuffle_xor(a, ushort(1));
                        a += simd_shuffle_xor(a, ushort(2));
                        a += simd_shuffle_xor(a, ushort(4));
                    });

                    bool masked = false;
                    if (lk == 0 && live_n && has_mask) masked = (b.qs__op_mask[n] != 0u);
                    const bool active = (lk == 0) && live_n && !masked;

                    if (topk1) {
                        if (lk == 0) {
                            Loader::unroll_tm([&](auto ic) __attribute__((always_inline)) {
                                constexpr int ml = decltype(ic)::value;
                                if (active) {
                                    const float cval = Loader::round_score(acc.template at<ml>(), p);
                                    if (q2_isfinite(cval)) {
                                        thread float& bv = best_v.template at<ml>();
                                        thread int& bi = best_i.template at<ml>();
                                        if (cval > bv || (cval == bv && n < bi)) { bv = cval; bi = n; }
                                    }
                                }
                            });
                        }
                    } else {
                        if (lk == 0) {
                            Loader::unroll_tm([&](auto ic) __attribute__((always_inline)) {
                                constexpr int ml = decltype(ic)::value;
                                float val = -INFINITY;
                                int idx = VOCAB;
                                if (active) {
                                    const float cval = Loader::round_score(acc.template at<ml>(), p);
                                    if (q2_isfinite(cval)) { val = cval; idx = n; }
                                }
                                tg_v[ml * ROWS_PASS + tg_row32] = val;
                                tg_i[ml * ROWS_PASS + tg_row32] = idx;
                            });
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        const int m_sg = m_base + int(sgi);
                        if (int(sgi) < TM && m_sg < M) {
                            const float v = tg_v[int(sgi) * ROWS_PASS + int(lane)];
                            const int id = tg_i[int(sgi) * ROWS_PASS + int(lane)];
                            if constexpr (NEED_LSE) {
                                const float pmax = q2_simd_fmax(v);
                                const float psum = simd_sum((q2_isfinite(v) && q2_isfinite(pmax)) ? exp(v - pmax) : 0.0f);
                                if (q2_isfinite(pmax) && psum > 0.0f) {
                                    if (acc_max == -INFINITY) {
                                        acc_max = pmax; acc_sum = psum;
                                    } else if (pmax > acc_max) {
                                        acc_sum = acc_sum * exp(acc_max - pmax) + psum;
                                        acc_max = pmax;
                                    } else {
                                        acc_sum += psum * exp(pmax - acc_max);
                                    }
                                }
                            }
                            q2_simt_bitonic_merge(pass, lane, v, id, top_v, top_i);
                        }
                        if (pass + 1 < N_PASSES) threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }

                if (topk1) {
                    Loader::unroll_tm([&](auto ic) __attribute__((always_inline)) {
                        constexpr int ml = decltype(ic)::value;
                        float bv = best_v.template at<ml>();
                        int bi = best_i.template at<ml>();
                        const float ov8 = simd_shuffle_xor(bv, ushort(8));
                        const int oi8 = simd_shuffle_xor(bi, ushort(8));
                        if (ov8 > bv || (ov8 == bv && oi8 < bi)) { bv = ov8; bi = oi8; }
                        const float ov16 = simd_shuffle_xor(bv, ushort(16));
                        const int oi16 = simd_shuffle_xor(bi, ushort(16));
                        if (ov16 > bv || (ov16 == bv && oi16 < bi)) { bv = ov16; bi = oi16; }
                        if (lane == 0u) {
                            tg_v[ml * NSG + int(sgi)] = bv;
                            tg_i[ml * NSG + int(sgi)] = bi;
                        }
                    });
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const int m_sg = m_base + int(sgi);
                    if (int(sgi) < TM && m_sg < M) {
                        float bv = (lane < uint(NSG)) ? tg_v[int(sgi) * NSG + int(lane)] : -INFINITY;
                        int bi = (lane < uint(NSG)) ? tg_i[int(sgi) * NSG + int(lane)] : VOCAB;
#pragma clang loop unroll(full)
                        for (ushort off = 1u; off < ushort(NSG); off <<= 1) {
                            const float ov = simd_shuffle_xor(bv, off);
                            const int oi = simd_shuffle_xor(bi, off);
                            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                        }
                        if (lane == 0u) {
                            const size_t ms_idx = size_t(m_sg) * size_t(NUM_TGS) + size_t(tgid);
                            b.qs__op_out_v[ms_idx] = bv;
                            b.qs__op_out_i[ms_idx] = q2_isfinite(bv) ? bi : VOCAB;
                        }
                    }
                } else {
                    const int m_sg = m_base + int(sgi);
                    if (int(sgi) < TM && m_sg < M) {
                        const size_t ms_idx = size_t(m_sg) * size_t(NUM_TGS) + size_t(tgid);
                        if constexpr (NEED_LSE) {
                            if (lane == 0u) {
                                b.qs__op_out_max[ms_idx] = acc_max;
                                b.qs__op_out_sum[ms_idx] = acc_sum;
                            }
                        }
                        if (lane < uint(TOP_K_P1)) {
                            const size_t base_k = ms_idx * size_t(TOP_K_P1);
                            b.qs__op_out_v[base_k + size_t(lane)] = top_v;
                            b.qs__op_out_i[base_k + size_t(lane)] = q2_isfinite(top_v) ? top_i : VOCAB;
                        }
                    }
                }
            }
        }
    }
#endif


    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        typedef typename Binding::in_t::Impl Loader;
        if constexpr (Loader::kIsExt) {
            run_gemv_ext<Loader>(b, p, smem_raw, int(QS_BLOCK_IDX_X()), uint(QS_HW_WARP_ID()), uint(QS_HW_LANE_ID()));
        } else {
        constexpr int BM = Binding::in_t::Impl::kBm;
        constexpr bool NEED_LSE = Binding::in_t::Impl::kNeedLse;
        constexpr int NSG = 8;
        constexpr int LPR = 8;
        constexpr int ROWS_SG = 32 / LPR; // 4
        constexpr int ROWS_PASS = NSG * ROWS_SG; // 32
        constexpr int N_PASSES = 4;
        constexpr int BN = ROWS_PASS * N_PASSES; // 128
        constexpr int TOP_K_P1 = 4;

        const int K = int(p.qs__op_k_dim);
        const int ng64 = K / 64;
        const int VOCAB = int(p.qs__op_vocab);
        const int NUM_TGS = int(p.qs__op_num_tgs);
        const bool has_mask = (p.qs__op_has_mask != 0u);

        const uint sgi = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        const uint tid = uint(QS_HW_WARP_ID()) * 32u + uint(QS_HW_LANE_ID());
        const int row_in_sg = int(lane) / LPR;
        const int lk = int(lane) & (LPR - 1);
        const int tgid = int(QS_BLOCK_IDX_X());
        const int n0 = tgid * BN;

        struct GemvSmem {
            half4 x_tg[BM * 512];
            float x_sum64[BM * 32];
            float tg_v[BM * ROWS_PASS];
            int tg_i[BM * ROWS_PASS];
        };
        threadgroup GemvSmem& sm = *reinterpret_cast<threadgroup GemvSmem*>(smem_raw);
        const device half* x_rot = reinterpret_cast<const device half*>(b.qs__op_x_rot);
        const device half* ws_q2 = reinterpret_cast<const device half*>(b.qs__op_ws_q2);
        const device half* wb_q2 = reinterpret_cast<const device half*>(b.qs__op_wb_q2);

        {
            const int k_base = int(tid) * 8;
            const int g64 = int(tid >> 3);
            const int sub = int(tid & 7u);
            const bool valid_k = (k_base < K);
#pragma clang loop unroll(full)
            for (int m = 0; m < BM; ++m) {
                float s8 = 0.0f;
                if (valid_k) {
                    const device half4* xr = reinterpret_cast<const device half4*>(
                        x_rot + size_t(m) * size_t(K) + size_t(k_base));
                    const half4 x0 = xr[0];
                    const half4 x1 = xr[1];
                    sm.x_tg[size_t(m) * 512u + size_t(tid) * 2u + 0u] = x0;
                    sm.x_tg[size_t(m) * 512u + size_t(tid) * 2u + 1u] = x1;
                    s8 = (float(x0.x) + float(x0.y) + float(x0.z) + float(x0.w))
                       + (float(x1.x) + float(x1.y) + float(x1.z) + float(x1.w));
                }
                s8 += simd_shuffle_xor(s8, ushort(1));
                s8 += simd_shuffle_xor(s8, ushort(2));
                s8 += simd_shuffle_xor(s8, ushort(4));
                if (sub == 0 && g64 < ng64) {
                    sm.x_sum64[m * 32 + g64] = s8;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const ushort4 q2_mask_h = ushort4(0x6400u);
        const half4 q2_bias_h = half4(1024.0h);
#define Q2_DECODE16(u_, h0_, h1_, h2_, h3_)                                               \
        do {                                                                              \
            const uint uv_ = (u_);                                                        \
            const ushort4 a0_ = ushort4(uv_, uv_ >> 2, uv_ >> 4, uv_ >> 6) & ushort4(3u); \
            const ushort4 a1_ = ushort4(uv_ >> 8, uv_ >> 10, uv_ >> 12, uv_ >> 14) & ushort4(3u); \
            const ushort4 a2_ = ushort4(uv_ >> 16, uv_ >> 18, uv_ >> 20, uv_ >> 22) & ushort4(3u); \
            const ushort4 a3_ = ushort4(uv_ >> 24, uv_ >> 26, uv_ >> 28, uv_ >> 30) & ushort4(3u); \
            (h0_) = as_type<half4>(a0_ | q2_mask_h) - q2_bias_h;                          \
            (h1_) = as_type<half4>(a1_ | q2_mask_h) - q2_bias_h;                          \
            (h2_) = as_type<half4>(a2_ | q2_mask_h) - q2_bias_h;                          \
            (h3_) = as_type<half4>(a3_ | q2_mask_h) - q2_bias_h;                          \
        } while (0)

        // Since BM <= 3 < NSG (8), M_SLOTS == 1 (scalar SSA, zero array indexing).
        float acc_max_0 = -INFINITY;
        float acc_sum_0 = 0.0f;
        float top_v_0 = -INFINITY;
        int top_i_0 = VOCAB;

        for (int pass = 0; pass < N_PASSES; ++pass) {
            const int n = n0 + pass * ROWS_PASS + int(sgi) * ROWS_SG + row_in_sg;
            const bool live_n = (n < VOCAB);
            const int n_safe = min(n, VOCAB - 1);

            const device uchar* w_row = b.qs__op_wq_q2 + size_t(n_safe) * size_t(K / 4);
            const device half* ws_row = ws_q2 + size_t(n_safe) * size_t(ng64);
            const device half* wb_row = wb_q2 + size_t(n_safe) * size_t(ng64);

            float acc0 = 0.0f;
            float acc1 = 0.0f;
            float acc2 = 0.0f;

#define Q2_GEMV_LO(M_, D_)                                                         \
            do {                                                                   \
                const threadgroup half4* xp_ = &sm.x_tg[size_t(M_) * 512u + size_t(g) * 16u]; \
                half4 ha_ = h0 * xp_[0];                                           \
                ha_ = fma(h1, xp_[1], ha_);                                        \
                ha_ = fma(h2, xp_[2], ha_);                                        \
                ha_ = fma(h3, xp_[3], ha_);                                        \
                ha_ = fma(h4, xp_[4], ha_);                                        \
                ha_ = fma(h5, xp_[5], ha_);                                        \
                ha_ = fma(h6, xp_[6], ha_);                                        \
                ha_ = fma(h7, xp_[7], ha_);                                        \
                (D_) = (float(ha_.x) + float(ha_.y)) + (float(ha_.z) + float(ha_.w)); \
            } while (0)
#define Q2_GEMV_HI(M_, D_, ACC_)                                                   \
            do {                                                                   \
                const threadgroup half4* xp_ = &sm.x_tg[size_t(M_) * 512u + size_t(g) * 16u + 8u]; \
                half4 ha_ = h0 * xp_[0];                                           \
                ha_ = fma(h1, xp_[1], ha_);                                        \
                ha_ = fma(h2, xp_[2], ha_);                                        \
                ha_ = fma(h3, xp_[3], ha_);                                        \
                ha_ = fma(h4, xp_[4], ha_);                                        \
                ha_ = fma(h5, xp_[5], ha_);                                        \
                ha_ = fma(h6, xp_[6], ha_);                                        \
                ha_ = fma(h7, xp_[7], ha_);                                        \
                const float d_ = (D_) + ((float(ha_.x) + float(ha_.y)) + (float(ha_.z) + float(ha_.w))); \
                const float sx_ = sm.x_sum64[(M_) * 32 + g];                       \
                (ACC_) = fma(d_, qs_f, fma(sx_, qb_f, (ACC_)));                    \
            } while (0)

            if (lk < ng64) {
                uint4 pw_cur = *reinterpret_cast<const device uint4*>(w_row + size_t(lk) * 16u);
                half qs_cur = ws_row[lk];
                half qb_cur = wb_row[lk];
                for (int g = lk; g < ng64; g += LPR) {
                    uint4 pw_nxt = uint4(0);
                    half qs_nxt = 0.0h;
                    half qb_nxt = 0.0h;
                    const int g_nxt = g + LPR;
                    if (g_nxt < ng64) {
                        pw_nxt = *reinterpret_cast<const device uint4*>(w_row + size_t(g_nxt) * 16u);
                        qs_nxt = ws_row[g_nxt];
                        qb_nxt = wb_row[g_nxt];
                    }
                    const float qs_f = float(qs_cur);
                    const float qb_f = float(qb_cur);

                    half4 h0, h1, h2, h3, h4, h5, h6, h7;
                    Q2_DECODE16(pw_cur.x, h0, h1, h2, h3);
                    Q2_DECODE16(pw_cur.y, h4, h5, h6, h7);
                    float d_grp0 = 0.0f, d_grp1 = 0.0f, d_grp2 = 0.0f;
                    Q2_GEMV_LO(0, d_grp0);
                    if constexpr (BM > 1) Q2_GEMV_LO(1, d_grp1);
                    if constexpr (BM > 2) Q2_GEMV_LO(2, d_grp2);

                    Q2_DECODE16(pw_cur.z, h0, h1, h2, h3);
                    Q2_DECODE16(pw_cur.w, h4, h5, h6, h7);
                    Q2_GEMV_HI(0, d_grp0, acc0);
                    if constexpr (BM > 1) Q2_GEMV_HI(1, d_grp1, acc1);
                    if constexpr (BM > 2) Q2_GEMV_HI(2, d_grp2, acc2);

                    pw_cur = pw_nxt;
                    qs_cur = qs_nxt;
                    qb_cur = qb_nxt;
                }
            }
#undef Q2_GEMV_LO
#undef Q2_GEMV_HI

            acc0 += simd_shuffle_xor(acc0, ushort(1));
            acc0 += simd_shuffle_xor(acc0, ushort(2));
            acc0 += simd_shuffle_xor(acc0, ushort(4));
            if constexpr (BM > 1) {
                acc1 += simd_shuffle_xor(acc1, ushort(1));
                acc1 += simd_shuffle_xor(acc1, ushort(2));
                acc1 += simd_shuffle_xor(acc1, ushort(4));
            }
            if constexpr (BM > 2) {
                acc2 += simd_shuffle_xor(acc2, ushort(1));
                acc2 += simd_shuffle_xor(acc2, ushort(2));
                acc2 += simd_shuffle_xor(acc2, ushort(4));
            }

            bool masked = false;
            if (lk == 0 && live_n) {
                if (has_mask) masked = (b.qs__op_mask[n] != 0u);
            }
            const bool active = (lk == 0) && live_n && !masked;
            const int tg_row32 = int(sgi) * ROWS_SG + row_in_sg;
            if (lk == 0) {
#define Q2_GEMV_STORE_TG(M_, ACC_)                                     \
                do {                                                   \
                    float val_ = -INFINITY;                            \
                    int idx_ = VOCAB;                                  \
                    if (active) {                                      \
                        const float cval_ = float(bfloat((ACC_)));     \
                        if (isfinite(cval_)) { val_ = cval_; idx_ = n; } \
                    }                                                  \
                    sm.tg_v[(M_) * ROWS_PASS + tg_row32] = val_;       \
                    sm.tg_i[(M_) * ROWS_PASS + tg_row32] = idx_;       \
                } while (0)
                Q2_GEMV_STORE_TG(0, acc0);
                if constexpr (BM > 1) Q2_GEMV_STORE_TG(1, acc1);
                if constexpr (BM > 2) Q2_GEMV_STORE_TG(2, acc2);
#undef Q2_GEMV_STORE_TG
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (int(sgi) < BM) {
                const int m = int(sgi);
                float v = sm.tg_v[m * ROWS_PASS + int(lane)];
                int id = sm.tg_i[m * ROWS_PASS + int(lane)];
                if constexpr (NEED_LSE) {
                    const float pmax = simd_max(v);
                    const float psum = simd_sum((isfinite(v) && isfinite(pmax)) ? exp(v - pmax) : 0.0f);
                    if (isfinite(pmax) && psum > 0.0f) {
                        if (acc_max_0 == -INFINITY) {
                            acc_max_0 = pmax;
                            acc_sum_0 = psum;
                        } else if (pmax > acc_max_0) {
                            acc_sum_0 = acc_sum_0 * exp(acc_max_0 - pmax) + psum;
                            acc_max_0 = pmax;
                        } else {
                            acc_sum_0 += psum * exp(pmax - acc_max_0);
                        }
                    }
                }
                if (pass == 0) {
                    for (uint kb = 2u; kb <= 32u; kb <<= 1) {
                        for (uint jb = kb >> 1; jb > 0u; jb >>= 1) {
                            const float ov = simd_shuffle_xor(v, ushort(jb));
                            const int oi = simd_shuffle_xor(id, ushort(jb));
                            const bool want_hi = ((lane & kb) == 0u) ^ ((lane & jb) != 0u);
                            const bool o_gt = (ov > v) || (ov == v && oi < id);
                            if (o_gt == want_hi) { v = ov; id = oi; }
                        }
                    }
                    top_v_0 = v;
                    top_i_0 = id;
                } else {
                    for (uint kb = 2u; kb <= 32u; kb <<= 1) {
                        for (uint jb = kb >> 1; jb > 0u; jb >>= 1) {
                            const float ov = simd_shuffle_xor(v, ushort(jb));
                            const int oi = simd_shuffle_xor(id, ushort(jb));
                            const bool want_hi = ((lane & kb) != 0u) ^ ((lane & jb) != 0u);
                            const bool o_gt = (ov > v) || (ov == v && oi < id);
                            if (o_gt == want_hi) { v = ov; id = oi; }
                        }
                    }
                    float mv = top_v_0;
                    int mi = top_i_0;
                    if (v > mv || (v == mv && id < mi)) { mv = v; mi = id; }
                    for (uint jb = 16u; jb > 0u; jb >>= 1) {
                        const float ov = simd_shuffle_xor(mv, ushort(jb));
                        const int oi = simd_shuffle_xor(mi, ushort(jb));
                        const bool want_hi = ((lane & jb) == 0u);
                        const bool o_gt = (ov > mv) || (ov == mv && oi < mi);
                        if (o_gt == want_hi) { mv = ov; mi = oi; }
                    }
                    top_v_0 = mv;
                    top_i_0 = mi;
                }
            }
            if (pass + 1 < N_PASSES) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
#undef Q2_DECODE16

        if (int(sgi) < BM) {
            const size_t ms_idx = size_t(sgi) * size_t(NUM_TGS) + size_t(tgid);
            if constexpr (NEED_LSE) {
                if (lane == 0u) {
                    b.qs__op_out_max[ms_idx] = acc_max_0;
                    b.qs__op_out_sum[ms_idx] = acc_sum_0;
                }
            }
            if (lane < uint(TOP_K_P1)) {
                const size_t base_k = ms_idx * size_t(TOP_K_P1);
                b.qs__op_out_v[base_k + size_t(lane)] = top_v_0;
                b.qs__op_out_i[base_k + size_t(lane)] = isfinite(top_v_0) ? top_i_0 : VOCAB;
            }
        }
        }
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

// =============================================================================
// Core 4: Q2Top32RerankBlkCore (`L115`/`L124`/`L153`/`L155` served + F5b f16)
// =============================================================================
struct Q2Top32RerankBlkCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        typedef typename Binding::in_t::Impl Loader;
        if constexpr (Loader::kIsExt) {
            return Loader::kNeedLse ? 2512u : 2304u;
        } else {
            return Loader::kNeedLse ? 2512u : 1152u;
        }
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Loader, uint TOPK32, typename RerankLseSmem, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_rerank_body(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
        using namespace metal;
        constexpr bool NEED_LSE = Loader::kNeedLse;
        constexpr bool RETURN_TOPK = Loader::kReturnTopK;
        constexpr bool IS_BF16 = Loader::kIsBf16;
        constexpr uint TG_SIZE = 256u;
        constexpr uint SIMD_SIZE = 32u;
        constexpr uint NSIMD = TG_SIZE / SIMD_SIZE; // 8
        constexpr uint PB = (NSIMD * TOPK32) / SIMD_SIZE; // 8 or 4

        const int VOCAB = Loader::vocab(p);
        const int NUM_TGS = Loader::num_tgs(p);
        const int N_TOT = Loader::n_tot(p);
        const int K = Loader::k_dim(p);
        const int TOPK = Loader::topk(p);
        const int TOP_K_P1 = Loader::topk_p1();
        const bool is_row = Loader::is_row();
        const uint m = uint(QS_BLOCK_IDX_Y());
        const uint sgi = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        const uint tid = sgi * 32u + lane;
        const size_t row_off = size_t(m) * size_t(NUM_TGS);

        threadgroup float* sc_v = reinterpret_cast<threadgroup float*>(smem_raw);
        threadgroup int* sc_i = reinterpret_cast<threadgroup int*>(sc_v + NSIMD * TOPK32);
        threadgroup int* tg_cand_ids = sc_i + NSIMD * TOPK32;
        threadgroup float* tg_h8_v = reinterpret_cast<threadgroup float*>(tg_cand_ids + TOPK32);

        if constexpr (NEED_LSE) {
            threadgroup RerankLseSmem& sml = *reinterpret_cast<threadgroup RerankLseSmem*>(smem_raw);
            float cur_m = -INFINITY;
            float cur_s = 0.0f;
            for (uint col = tid; col < uint(NUM_TGS); col += TG_SIZE) {
                const size_t ms_idx = row_off + size_t(col);
                const float bm = b.qs__op_out_max[ms_idx];
                const float bs = b.qs__op_out_sum[ms_idx];
                if (isfinite(bm) && isfinite(bs) && bs > 0.0f) {
                    if (cur_m == -INFINITY) {
                        cur_m = bm;
                        cur_s = bs;
                    } else if (bm > cur_m) {
                        cur_s = cur_s * exp(cur_m - bm) + bs;
                        cur_m = bm;
                    } else {
                        cur_s += bs * exp(bm - cur_m);
                    }
                }
            }
            const float sg_m = simd_max(cur_m);
            const float sg_s = simd_sum((isfinite(cur_m) && isfinite(sg_m)) ? (cur_s * exp(cur_m - sg_m)) : 0.0f);
            if (lane == 0u) {
                sml.tg_m[sgi] = sg_m;
                sml.tg_s[sgi] = sg_s;
            }
        }

        // 2. Stride over Pass 1 candidates keeping sorted top-8 in scalar SSA registers (0 allocas).
        float lv0 = -INFINITY, lv1 = -INFINITY, lv2 = -INFINITY, lv3 = -INFINITY;
        float lv4 = -INFINITY, lv5 = -INFINITY, lv6 = -INFINITY, lv7 = -INFINITY;
        int li0 = VOCAB, li1 = VOCAB, li2 = VOCAB, li3 = VOCAB;
        int li4 = VOCAB, li5 = VOCAB, li6 = VOCAB, li7 = VOCAB;
        const size_t cand_base = row_off * size_t(TOP_K_P1);
        const uint total_cands = uint(NUM_TGS) * uint(TOP_K_P1);
#define Q2_INS_SLOT(LV_, LI_)                                              \
        do {                                                               \
            const bool gt_ = (cv > (LV_)) || (cv == (LV_) && ci < (LI_));  \
            const float tv_ = (LV_);                                       \
            const int ti_ = (LI_);                                         \
            (LV_) = gt_ ? cv : tv_;                                        \
            (LI_) = gt_ ? ci : ti_;                                        \
            cv = gt_ ? tv_ : cv;                                           \
            ci = gt_ ? ti_ : ci;                                           \
        } while (0)
        for (uint i = tid; i < total_cands; i += TG_SIZE) {
            const float fv = b.qs__op_out_v[cand_base + size_t(i)];
            const int iv = b.qs__op_out_i[cand_base + size_t(i)];
            if (isfinite(fv) && iv >= 0 && iv < VOCAB) {
                if (fv > lv7 || (fv == lv7 && iv < li7)) {
                    float cv = fv;
                    int ci = iv;
                    Q2_INS_SLOT(lv0, li0); Q2_INS_SLOT(lv1, li1);
                    Q2_INS_SLOT(lv2, li2); Q2_INS_SLOT(lv3, li3);
                    Q2_INS_SLOT(lv4, li4); Q2_INS_SLOT(lv5, li5);
                    Q2_INS_SLOT(lv6, li6); Q2_INS_SLOT(lv7, li7);
                }
            }
        }
#undef Q2_INS_SLOT

        // 3. Per-simdgroup top-TOPK32 extraction into TG memory.
        for (uint r = 0; r < TOPK32; ++r) {
            const float best = simd_max(lv0);
            const uint best_idu = simd_min((lv0 == best) ? uint(li0) : 0xFFFFFFFFu);
            const uint win = simd_min((lv0 == best && uint(li0) == best_idu) ? lane : 64u);
            if (lane == 0u) {
                sc_v[sgi * TOPK32 + r] = best;
                sc_i[sgi * TOPK32 + r] = isfinite(best) ? int(best_idu) : VOCAB;
            }
            if (lane == win) {
                lv0 = lv1; li0 = li1; lv1 = lv2; li1 = li2;
                lv2 = lv3; li2 = li3; lv3 = lv4; li3 = li4;
                lv4 = lv5; li4 = li5; lv5 = lv6; li5 = li6;
                lv6 = lv7; li6 = li7; lv7 = -INFINITY; li7 = VOCAB;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi == 0u) {
            float v2_0 = sc_v[0u * SIMD_SIZE + lane], v2_1 = sc_v[1u * SIMD_SIZE + lane];
            float v2_2 = sc_v[2u * SIMD_SIZE + lane], v2_3 = sc_v[3u * SIMD_SIZE + lane];
            float v2_4 = (PB > 4u) ? sc_v[4u * SIMD_SIZE + lane] : -INFINITY;
            float v2_5 = (PB > 5u) ? sc_v[5u * SIMD_SIZE + lane] : -INFINITY;
            float v2_6 = (PB > 6u) ? sc_v[6u * SIMD_SIZE + lane] : -INFINITY;
            float v2_7 = (PB > 7u) ? sc_v[7u * SIMD_SIZE + lane] : -INFINITY;
            int i2_0 = sc_i[0u * SIMD_SIZE + lane], i2_1 = sc_i[1u * SIMD_SIZE + lane];
            int i2_2 = sc_i[2u * SIMD_SIZE + lane], i2_3 = sc_i[3u * SIMD_SIZE + lane];
            int i2_4 = (PB > 4u) ? sc_i[4u * SIMD_SIZE + lane] : VOCAB;
            int i2_5 = (PB > 5u) ? sc_i[5u * SIMD_SIZE + lane] : VOCAB;
            int i2_6 = (PB > 6u) ? sc_i[6u * SIMD_SIZE + lane] : VOCAB;
            int i2_7 = (PB > 7u) ? sc_i[7u * SIMD_SIZE + lane] : VOCAB;

            uint tk2 = 0u;
            float bv2 = -INFINITY;
            int bi2 = VOCAB;
            uint bs2 = 0xFFFFFFFFu;
#define Q2_PICK_PB(T_, V_, I_)                                                           \
            do {                                                                         \
                if ((T_) < PB && ((tk2 & (1u << (T_))) == 0u)) {                         \
                    if ((V_) > bv2 || ((V_) == bv2 && (I_) < bi2)) {                     \
                        bv2 = (V_); bi2 = (I_); bs2 = (T_);                              \
                    }                                                                    \
                }                                                                        \
            } while (0)
            Q2_PICK_PB(0u, v2_0, i2_0); Q2_PICK_PB(1u, v2_1, i2_1);
            Q2_PICK_PB(2u, v2_2, i2_2); Q2_PICK_PB(3u, v2_3, i2_3);
            if constexpr (PB > 4u) {
                Q2_PICK_PB(4u, v2_4, i2_4); Q2_PICK_PB(5u, v2_5, i2_5);
                Q2_PICK_PB(6u, v2_6, i2_6); Q2_PICK_PB(7u, v2_7, i2_7);
            }
            for (uint r = 0; r < TOPK32; ++r) {
                const float best = simd_max(bv2);
                const uint best_idu = simd_min((bv2 == best) ? uint(bi2) : 0xFFFFFFFFu);
                if (bs2 != 0xFFFFFFFFu && bv2 == best && uint(bi2) == best_idu) {
                    tk2 |= (1u << bs2);
                    bv2 = -INFINITY; bi2 = VOCAB; bs2 = 0xFFFFFFFFu;
                    Q2_PICK_PB(0u, v2_0, i2_0); Q2_PICK_PB(1u, v2_1, i2_1);
                    Q2_PICK_PB(2u, v2_2, i2_2); Q2_PICK_PB(3u, v2_3, i2_3);
                    if constexpr (PB > 4u) {
                        Q2_PICK_PB(4u, v2_4, i2_4); Q2_PICK_PB(5u, v2_5, i2_5);
                        Q2_PICK_PB(6u, v2_6, i2_6); Q2_PICK_PB(7u, v2_7, i2_7);
                    }
                }
                if (lane == 0u) {
                    const bool valid = isfinite(best) && (best_idu < uint(VOCAB));
                    tg_cand_ids[r] = valid ? int(best_idu) : VOCAB;
                    if constexpr (NEED_LSE) {
                        threadgroup RerankLseSmem& sml = *reinterpret_cast<threadgroup RerankLseSmem*>(smem_raw);
                        sml.tg_cand_q2[r] = valid ? best : -INFINITY;
                    }
                }
            }
#undef Q2_PICK_PB
        } else if constexpr (NEED_LSE) {
            if (sgi == 1u) {
                threadgroup RerankLseSmem& sml = *reinterpret_cast<threadgroup RerankLseSmem*>(smem_raw);
                const float tm = (lane < NSIMD) ? sml.tg_m[lane] : -INFINITY;
                const float ts = (lane < NSIMD) ? sml.tg_s[lane] : 0.0f;
                const float gm = simd_max(tm);
                const float gs = simd_sum((isfinite(tm) && isfinite(gm)) ? (ts * exp(tm - gm)) : 0.0f);
                if (lane == 0u) {
                    sml.tg_q2_gmax = gm;
                    sml.tg_q2_gsum = gs;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if constexpr (NEED_LSE) {
            if (sgi == 0u) {
                threadgroup RerankLseSmem& sml = *reinterpret_cast<threadgroup RerankLseSmem*>(smem_raw);
                const float q2v = sml.tg_cand_q2[lane];
                const float q2gm = sml.tg_q2_gmax;
                const float s32_q2 = simd_sum((isfinite(q2v) && isfinite(q2gm)) ? exp(q2v - q2gm) : 0.0f);
                if (lane == 0u) {
                    sml.tg_tail_q2 = max(0.0f, sml.tg_q2_gsum - s32_q2);
                }
            }
        }

        // Exact HINT8 evaluation of TOPK32 candidate rows.
        constexpr int LPR = 16;
        constexpr int ROWS_SG = 2;
        const int nb = K / 256;
        const int row_in_sg = int(lane) / LPR;
        const int lk = int(lane) & (LPR - 1);

        constexpr int N_PASSES = int(TOPK32 / 16u);
        for (int pass = 0; pass < N_PASSES; ++pass) {
            const int r = pass * 16 + int(sgi) * ROWS_SG + row_in_sg;
            const int cand_id = tg_cand_ids[r];
            if (cand_id < VOCAB) {
                const device int8_t* w_row = b.qs__op_wq + size_t(cand_id) * size_t(K);
                float acc = 0.0f;
                for (int blk = 0; blk < nb; ++blk) {
                    const int k = blk * 256 + lk * 16;
                    const uint4 w4 = *reinterpret_cast<const device uint4*>(w_row + k);
                    const char4 c0 = as_type<char4>(w4.x);
                    const char4 c1 = as_type<char4>(w4.y);
                    const char4 c2 = as_type<char4>(w4.z);
                    const char4 c3 = as_type<char4>(w4.w);
                    const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
                    const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
                    const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
                    const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
                    float d;
                    if constexpr (IS_BF16) {
                        const device bfloat* x_rot_bf = reinterpret_cast<const device bfloat*>(b.qs__op_x_rot);
                        const device metal::vec<bfloat, 4>* xp = reinterpret_cast<const device metal::vec<bfloat, 4>*>(
                            x_rot_bf + size_t(m) * size_t(K) + size_t(k));
                        d = dot(float4(xp[0]), w0) + dot(float4(xp[1]), w1)
                          + dot(float4(xp[2]), w2) + dot(float4(xp[3]), w3);
                    } else {
                        const device half* x_rot = reinterpret_cast<const device half*>(b.qs__op_x_rot);
                        const device half4* xp = reinterpret_cast<const device half4*>(
                            x_rot + size_t(m) * size_t(K) + size_t(k));
                        d = dot(float4(xp[0]), w0) + dot(float4(xp[1]), w1)
                          + dot(float4(xp[2]), w2) + dot(float4(xp[3]), w3);
                    }
                    if (is_row) {
                        acc += d;
                    } else {
                        const float ws_cur = float(b.qs__op_ws[size_t(blk) * size_t(N_TOT) + size_t(cand_id)]);
                        acc = fma(d, ws_cur, acc);
                    }
                }
#pragma clang loop unroll(full)
                for (ushort off = 1; off < ushort(LPR); off <<= 1) {
                    acc += simd_shuffle_xor(acc, off);
                }
                if (lk == 0) {
                    const float raw_acc = is_row ? (acc * float(b.qs__op_ws[cand_id])) : acc;
                    const float cval = Loader::round_score(raw_acc, p);
                    tg_h8_v[r] = isfinite(cval) ? cval : -INFINITY;
                }
            } else {
                if (lk == 0) tg_h8_v[r] = -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi != 0u) return;

        float v = (lane < TOPK32) ? tg_h8_v[lane] : -INFINITY;
        int id = (lane < TOPK32) ? tg_cand_ids[lane] : VOCAB;
        if constexpr (NEED_LSE) {
            threadgroup RerankLseSmem& sml = *reinterpret_cast<threadgroup RerankLseSmem*>(smem_raw);
            const float h8_max = simd_max(v);
            const float s32_h8 = simd_sum((isfinite(v) && isfinite(h8_max)) ? exp(v - h8_max) : 0.0f);
            const float q2_gm = sml.tg_q2_gmax;
            const float tail_rel = (isfinite(q2_gm) && isfinite(h8_max)) ? (sml.tg_tail_q2 * exp(q2_gm - h8_max)) : 0.0f;
            const float z_tot = s32_h8 + tail_rel;
            const float lse = (h8_max > -INFINITY && z_tot > 0.0f) ? (h8_max + log(z_tot)) : 0.0f;

            for (int r = 0; r < TOPK; ++r) {
                const float best = simd_max(v);
                const uint best_idu = simd_min((v == best) ? uint(id) : 0xFFFFFFFFu);
                const uint win = simd_min((v == best && uint(id) == best_idu) ? lane : 64u);
                if (lane == 0u) {
                    const size_t out_at = size_t(m) * size_t(TOPK) + size_t(r);
                    b.qs__op_top_ids[out_at] = (best > -INFINITY && h8_max > -INFINITY && best_idu < uint(VOCAB)) ? int(best_idu) : 0;
                    b.qs__op_top_lps[out_at] = (best > -INFINITY && h8_max > -INFINITY) ? (best - lse) : -INFINITY;
                }
                if (lane == win) { v = -INFINITY; id = VOCAB; }
            }
        } else if constexpr (RETURN_TOPK) {
            for (int r = 0; r < TOPK; ++r) {
                const float best = simd_max(v);
                const uint best_idu = simd_min((v == best) ? uint(id) : 0xFFFFFFFFu);
                const uint win = simd_min((v == best && uint(id) == best_idu) ? lane : 64u);
                if (lane == 0u) {
                    const size_t out_at = size_t(m) * size_t(TOPK) + size_t(r);
                    b.qs__op_top_ids[out_at] = (best > -INFINITY && best_idu < uint(VOCAB)) ? int(best_idu) : 0;
                    b.qs__op_top_lps[out_at] = (best > -INFINITY) ? best : -INFINITY;
                }
                if (lane == win) { v = -INFINITY; id = VOCAB; }
            }
        } else {
            const float best = simd_max(v);
            const uint best_idu = simd_min((v == best) ? uint(id) : 0xFFFFFFFFu);
            if (lane == 0u) {
                b.qs__op_top_ids[m] = (isfinite(best) && best_idu < uint(VOCAB)) ? int(best_idu) : 0;
            }
        }
    }
#endif


    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t::Impl Loader;
        constexpr uint NSIMD = 8u;
        struct RerankLseSmem {
            float sc_v[NSIMD * 32];
            int sc_i[NSIMD * 32];
            int tg_cand_ids[32];
            float tg_h8_v[32];
            float tg_cand_q2[32];
            float tg_m[NSIMD];
            float tg_s[NSIMD];
            float tg_q2_gmax;
            float tg_q2_gsum;
            float tg_tail_q2;
            float pad;
        };
        struct RerankNoLseK16Smem {
            float sc_v[NSIMD * 16];
            int sc_i[NSIMD * 16];
            int tg_cand_ids[16];
            float tg_h8_v[16];
        };
        static_assert(sizeof(RerankLseSmem) == 2512u, "RerankLseSmem size");
        static_assert(sizeof(RerankNoLseK16Smem) == 1152u, "RerankNoLseK16Smem size");
        if constexpr (Loader::kIsExt && !Loader::kNeedLse && !Loader::kReturnTopK) {
            if (Loader::rerank_k() == 16u) {
                run_rerank_body<Loader, 16u, RerankLseSmem>(b, p, smem_raw QS_METAL_MIN_PASS_ATTRS);
            } else {
                run_rerank_body<Loader, 32u, RerankLseSmem>(b, p, smem_raw QS_METAL_MIN_PASS_ATTRS);
            }
        } else {
            run_rerank_body<Loader, uint(Loader::kRerankK), RerankLseSmem>(b, p, smem_raw QS_METAL_MIN_PASS_ATTRS);
        }
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // QS_Q2_LM_HEAD_CORE_QKH_HPP
