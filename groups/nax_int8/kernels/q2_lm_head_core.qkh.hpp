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

#include "nax_int8/nax_int8_pkg_e_common.qkh.hpp"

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
    QS_STATIC_CONSTEXPR bool kIsW2A8 = false;
    QS_STATIC_CONSTEXPR int kBnSg = 16;
    QS_STATIC_CONSTEXPR bool kNeedLse = kNeedLseVal;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * 2048u + (size_t)ctx.col_idx];
    }
};

struct Q2G64NaxSmallMLse0Loader { typedef Q2G64NaxSmallMLoaderBase<false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2G64NaxSmallMLse1Loader { typedef Q2G64NaxSmallMLoaderBase<true> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };

// Package E extended STEP 15 loaders (W2A16 + W2A8, BN=64 & BN=128, M=1..1024)
template <bool kIsW2A8Val, int kBnSgVal, bool kNeedLseVal>
struct Q2NaxExtLoaderBase {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kIsExt = true;
    QS_STATIC_CONSTEXPR bool kIsW2A8 = kIsW2A8Val;
    QS_STATIC_CONSTEXPR int kBnSg = kBnSgVal;
    QS_STATIC_CONSTEXPR bool kNeedLse = kNeedLseVal;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        if constexpr (kIsW2A8Val) return (float)ctx.qs__op_xq[ctx.col_idx];
        else return qs_f16_to_f32(ctx.qs__op_x_rot[ctx.col_idx]);
    }
};
struct Q2NaxExtW2A16Bn64NoLseLoader { typedef Q2NaxExtLoaderBase<false, 16, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2NaxExtW2A16Bn64LseLoader { typedef Q2NaxExtLoaderBase<false, 16, true> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2NaxExtW2A16Bn128NoLseLoader { typedef Q2NaxExtLoaderBase<false, 32, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2NaxExtW2A16Bn128LseLoader { typedef Q2NaxExtLoaderBase<false, 32, true> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2NaxExtW2A8Bn64NoLseLoader { typedef Q2NaxExtLoaderBase<true, 16, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2NaxExtW2A8Bn64LseLoader { typedef Q2NaxExtLoaderBase<true, 16, true> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2NaxExtW2A8Bn128NoLseLoader { typedef Q2NaxExtLoaderBase<true, 32, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2NaxExtW2A8Bn128LseLoader { typedef Q2NaxExtLoaderBase<true, 32, true> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };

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
    QS_STATIC_CONSTEXPR int kBm = kBmVal;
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
    QS_STATIC_CONSTEXPR int kRerankK = kRerankKVal;
    QS_STATIC_CONSTEXPR bool kIsBf16 = kIsBf16Val;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * 2048u + (size_t)ctx.col_idx];
    }
};

struct Q2Top32RerankBlkLseLoader { typedef Q2Top32RerankBlkLoaderBase<true, 32, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2Top32RerankBlkNoLseK16Loader { typedef Q2Top32RerankBlkLoaderBase<false, 16, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2Top32RerankBlkLseBf16Loader { typedef Q2Top32RerankBlkLoaderBase<true, 32, true> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) { return ctx.qs__op_x_rot[(size_t)ctx.row_idx * 2048u + (size_t)ctx.col_idx]; } };
struct Q2Top32RerankBlkNoLseK16Bf16Loader { typedef Q2Top32RerankBlkLoaderBase<false, 16, true> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) { return ctx.qs__op_x_rot[(size_t)ctx.row_idx * 2048u + (size_t)ctx.col_idx]; } };

// Package E extended STEP 17 loaders (all 8 v1 modes x f16/bf16/f32 x_rot)
template <int kXDt, bool kNeedLseVal, bool kReturnTopKVal>
struct Q2RerankExtLoaderBase {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kIsExt = true;
    QS_STATIC_CONSTEXPR int kXDtCode = kXDt; // 0=f16, 1=bf16, 2=f32
    QS_STATIC_CONSTEXPR bool kNeedLse = kNeedLseVal;
    QS_STATIC_CONSTEXPR bool kReturnTopK = kReturnTopKVal;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        if constexpr (kXDt == 0) return qs_f16_to_f32(ctx.qs__op_x_rot[ctx.col_idx]);
        else if constexpr (kXDt == 1) return qs_bf16_to_f32(ctx.qs__op_x_rot[ctx.col_idx]);
        else return ctx.qs__op_x_rot[ctx.col_idx];
    }
};
struct Q2RerankExtF16LseLoader { typedef Q2RerankExtLoaderBase<0, true, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2RerankExtF16TopKLoader { typedef Q2RerankExtLoaderBase<0, false, true> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2RerankExtF16GreedyLoader { typedef Q2RerankExtLoaderBase<0, false, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2RerankExtBf16LseLoader { typedef Q2RerankExtLoaderBase<1, true, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2RerankExtBf16TopKLoader { typedef Q2RerankExtLoaderBase<1, false, true> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2RerankExtBf16GreedyLoader { typedef Q2RerankExtLoaderBase<1, false, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2RerankExtF32LseLoader { typedef Q2RerankExtLoaderBase<2, true, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2RerankExtF32TopKLoader { typedef Q2RerankExtLoaderBase<2, false, true> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2RerankExtF32GreedyLoader { typedef Q2RerankExtLoaderBase<2, false, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };

struct Q2Top32RerankExtStore {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_i32 o = (qs_i32)v;
        ctx.qs__op_top_ids[(size_t)ctx.row_idx] = o;
        return o;
    }
};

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

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
template <int CAP, typename C>
static QS_DEVICE QS_FORCEINLINE ulong q2_ext_held_mask(thread C& c, thread bool& over) {
    static_assert(CAP <= 64, "one bit an element");
    over = over || short(c.get_capacity()) > CAP;
    ulong m = 0;
#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; i++) m |= (i < short(c.get_capacity()) && c.is_valid_element(i)) ? (1ul << i) : 0ul;
    return m;
}
#endif

// =============================================================================
// Core 2: Q2G64NaxSmallMCore (`L116`/`L126`/`L291`/`L292`, Q2_WIDE_NAX_SMALLM)
// =============================================================================
struct Q2G64NaxSmallMCore {
    QS_STATIC_CONSTEXPR qs_u32 kSmemBytes = 4u * 16u * 72u * 2u; // 9,216 B

    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        if constexpr (Binding::in_t::Impl::kIsExt) {
            if constexpr (Binding::in_t::Impl::kIsW2A8) {
                return (Binding::in_t::Impl::kBnSg == 16) ? 5376u : 10752u;
            } else {
                return (Binding::in_t::Impl::kBnSg == 16) ? 9216u : 18432u;
            }
        } else {
            return kSmemBytes;
        }
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <int BN_SG, bool NEED_LSE, typename Bindings, typename Params>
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
        bool any_over
    ) {
        using namespace metal;
        constexpr int NSG = 4;
        constexpr int N_CHUNKS = (BN_SG == 16) ? 2 : NSG;
        const int VOCAB = int(tnx_fc_lmh_vocab);
        const int NUM_TGS = int(tnx_fc_lmh_num_tgs);
        const int TOP_K_P1 = int(tnx_fc_lmh_topk_p1);
        const bool has_mask = (tnx_fc_lmh_has_mask != 0u);
        const uint out_dt_code = tnx_fc_lmh_out_dt;
        const bool topk1 = (!NEED_LSE) && (tnx_fc_lmh_topk1 != 0u);
        const uint cap_bits = p.qs__op_softcap_bits;
        const uint inv_cap_bits = p.qs__op_inv_softcap_bits;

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
                            const float cval = qs_hooks::tnx_lmh_round_cap(sc, out_dt_code, cap_bits, inv_cap_bits);
                            if (isfinite(cval)) {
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
                    b.qs__op_out_v[ms_idx] = any_over ? as_type<float>(0x7fc00000u) : pmax;
                    b.qs__op_out_i[ms_idx] = (!any_over && isfinite(pmax)) ? int(pidu) : VOCAB;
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
                            const float cval = qs_hooks::tnx_lmh_round_cap(sc, out_dt_code, cap_bits, inv_cap_bits);
                            if (isfinite(cval)) {
                                val = cval;
                                idx = col_n;
                            }
                        }
                    }
                    if constexpr (NEED_LSE) {
                        const float lmax = simd_max(val);
                        const float lsum = simd_sum((isfinite(val) && isfinite(lmax)) ? exp(val - lmax) : 0.0f);
                        if (isfinite(lmax) && lsum > 0.0f) {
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
                        for (int kr = 0; kr < TOP_K_P1; ++kr) {
                            const float bval = simd_max(val);
                            const uint bidu = simd_min((val == bval) ? uint(idx) : 0xFFFFFFFFu);
                            const uint win = simd_min((val == bval && uint(idx) == bidu) ? lane : 64u);
                            if (lane == uint(kr)) {
                                top_v = bval;
                                top_i = isfinite(bval) ? int(bidu) : VOCAB;
                            }
                            if (lane == win) { val = -INFINITY; idx = VOCAB; }
                        }
                    } else {
                        const float thresh_v = simd_shuffle(top_v, ushort(TOP_K_P1 - 1));
                        const int thresh_i = simd_shuffle(top_i, ushort(TOP_K_P1 - 1));
                        const float cmax = simd_max(val);
                        const uint cidu = simd_min((val == cmax) ? uint(idx) : 0xFFFFFFFFu);
                        if (cmax > thresh_v || (cmax == thresh_v && cidu < uint(thresh_i))) {
                            float mv = (lane < uint(TOP_K_P1)) ? top_v : -INFINITY;
                            int mi = (lane < uint(TOP_K_P1)) ? top_i : VOCAB;
                            for (int kr = 0; kr < TOP_K_P1; ++kr) {
                                const float bval = simd_max(val);
                                const uint bidu = simd_min((val == bval) ? uint(idx) : 0xFFFFFFFFu);
                                const uint win = simd_min((val == bval && uint(idx) == bidu) ? lane : 64u);
                                if (lane == uint(TOP_K_P1 + kr)) {
                                    mv = bval;
                                    mi = isfinite(bval) ? int(bidu) : VOCAB;
                                }
                                if (lane == win) { val = -INFINITY; idx = VOCAB; }
                            }
                            for (int kr = 0; kr < TOP_K_P1; ++kr) {
                                const float bval = simd_max(mv);
                                const uint bidu = simd_min((mv == bval) ? uint(mi) : 0xFFFFFFFFu);
                                const uint win = simd_min((mv == bval && uint(mi) == bidu) ? lane : 64u);
                                if (lane == uint(kr)) {
                                    top_v = bval;
                                    top_i = isfinite(bval) ? int(bidu) : VOCAB;
                                }
                                if (lane == win) { mv = -INFINITY; mi = VOCAB; }
                            }
                        }
                    }
                }
                if constexpr (NEED_LSE) {
                    if (lane == 0u) {
                        b.qs__op_out_max[ms_idx] = any_over ? as_type<float>(0x7fc00000u) : acc_max;
                        b.qs__op_out_sum[ms_idx] = any_over ? as_type<float>(0x7fc00000u) : acc_sum;
                    }
                }
                if (lane < uint(TOP_K_P1)) {
                    const size_t base_k = ms_idx * size_t(TOP_K_P1);
                    b.qs__op_out_v[base_k + size_t(lane)] = any_over ? as_type<float>(0x7fc00000u) : top_v;
                    b.qs__op_out_i[base_k + size_t(lane)] = (!any_over && isfinite(top_v)) ? top_i : VOCAB;
                }
            }
        }
    }

    template <bool kIsW2A8, int BN_SG, bool NEED_LSE, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_ext(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw,
        int tgid,
        uint sgi,
        uint lane
    ) {
        using namespace metal;
        using namespace mpp::tensor_ops;
        constexpr int NSG = 4;
        constexpr int BN = NSG * BN_SG;
        constexpr int BK = 64;

        const int M = int(p.qs__op_m_rows);
        const int K = int(tnx_fc_n8g_k);
        const int ng64 = K / 64;
        const int VOCAB = int(tnx_fc_lmh_vocab);
        const int n0 = tgid * BN;
        const int n_sg = n0 + int(sgi) * BN_SG;

        const device half* ws_q2 = reinterpret_cast<const device half*>(b.qs__op_ws_q2);
        const device half* wb_q2 = reinterpret_cast<const device half*>(b.qs__op_wb_q2);

        if constexpr (!kIsW2A8) {
            constexpr int W_STRIDE = 72;
            const int row_in_sg = (BN_SG == 16) ? int(lane >> 1u) : int(lane);
            const int half_k = (BN_SG == 16) ? int(lane & 1u) : 0;
            const int n_row = n_sg + row_in_sg;
            const bool live_row = (n_row < VOCAB);

            threadgroup half* w_sg = reinterpret_cast<threadgroup half*>(smem_raw) + int(sgi) * (BN_SG * W_STRIDE);
            threadgroup half* w_dst = w_sg + row_in_sg * W_STRIDE + half_k * 32;
            threadgroup float* scores_all = reinterpret_cast<threadgroup float*>(smem_raw);
            threadgroup float* scores_sg = scores_all + int(sgi) * (16 * BN_SG);

            const ushort4 q2_mask_h = ushort4(0x6400u);
            const half4 q2_bias_h = half4(1024.0h);
#define Q2_EXT_DECODE16(u_, h0_, h1_, h2_, h3_)                                               \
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
            const size_t sb_row_off = live_row ? (size_t(n_row) * size_t(ng64)) : 0u;
            const device half* x_all = reinterpret_cast<const device half*>(b.qs__op_x_rot);

            constexpr auto mm_desc = matmul2d_descriptor(
                16, BN_SG, BK, false, true, false,
                matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<mm_desc, metal::execution_simdgroup> gemm_op;
            tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(
                w_sg, dextents<int32_t, 2>(BK, BN_SG), array<int32_t, 2>({1, W_STRIDE}));
            tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(
                scores_sg, dextents<int32_t, 2>(BN_SG, 16), array<int32_t, 2>({1, BN_SG}));

            for (int m_base = 0; m_base < M; m_base += 16) {
                if (m_base > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
                const int rows_t = min(16, M - m_base);
                const device half* x_p0 = x_all + size_t(m_base) * size_t(K);
                tensor<device half, dextents<int32_t, 2>, tensor_inline> tA_ref(
                    const_cast<device half*>(x_p0), dextents<int32_t, 2>(BK, rows_t), array<int32_t, 2>({1, K}));
                auto c0 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
                TNX_FOR_HELD_V(c0, ci0) c0[ci0] = 0.0f;

                for (int g = 0; g < ng64; ++g) {
                    if (live_row) {
                        const half4 qs4 = half4(ws_q2[sb_row_off + size_t(g)]);
                        const half4 qb4 = half4(wb_q2[sb_row_off + size_t(g)]);
                        half4 h0, h1, h2, h3;
                        if constexpr (BN_SG == 16) {
                            const uint2 pw = *reinterpret_cast<const device uint2*>(w_row + size_t(g) * 16u);
                            Q2_EXT_DECODE16(pw.x, h0, h1, h2, h3);
                            *reinterpret_cast<threadgroup uint4*>(w_dst + 0)  = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
                            *reinterpret_cast<threadgroup uint4*>(w_dst + 8)  = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
                            Q2_EXT_DECODE16(pw.y, h0, h1, h2, h3);
                            *reinterpret_cast<threadgroup uint4*>(w_dst + 16) = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
                            *reinterpret_cast<threadgroup uint4*>(w_dst + 24) = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
                        } else {
                            const uint4 pw = *reinterpret_cast<const device uint4*>(w_row + size_t(g) * 16u);
                            Q2_EXT_DECODE16(pw.x, h0, h1, h2, h3);
                            *reinterpret_cast<threadgroup uint4*>(w_dst + 0)  = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
                            *reinterpret_cast<threadgroup uint4*>(w_dst + 8)  = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
                            Q2_EXT_DECODE16(pw.y, h0, h1, h2, h3);
                            *reinterpret_cast<threadgroup uint4*>(w_dst + 16) = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
                            *reinterpret_cast<threadgroup uint4*>(w_dst + 24) = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
                            Q2_EXT_DECODE16(pw.z, h0, h1, h2, h3);
                            *reinterpret_cast<threadgroup uint4*>(w_dst + 32) = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
                            *reinterpret_cast<threadgroup uint4*>(w_dst + 40) = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
                            Q2_EXT_DECODE16(pw.w, h0, h1, h2, h3);
                            *reinterpret_cast<threadgroup uint4*>(w_dst + 48) = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
                            *reinterpret_cast<threadgroup uint4*>(w_dst + 56) = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
                        }
                    } else {
                        constexpr int NU4 = (BN_SG == 16) ? 4 : 8;
#pragma clang loop unroll(full)
                        for (int u = 0; u < NU4; ++u) {
                            *reinterpret_cast<threadgroup uint4*>(w_dst + u * 8) = uint4(0);
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    const size_t k_off = size_t(g) * 64u;
                    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA0(
                        const_cast<device half*>(x_p0 + k_off), dextents<int32_t, 2>(BK, rows_t), array<int32_t, 2>({1, K}));
                    gemm_op.run(tA0, tB, c0);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                c0.store(tS);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                q2_nax_reduce_scores_tile<BN_SG, NEED_LSE>(b, p, scores_all, m_base, rows_t, n0, tgid, sgi, lane, false);
            }
#undef Q2_EXT_DECODE16
        } else {
            // W2A8 INT8-NAX Q2-G64 Pass 1 (`Q2_WIDE_NAX_I8` BN=128 / `Q2_WIDE_NAX_I8_M128` BN=64)
            constexpr int W_STRIDE = 80;
            constexpr int CAP = (16 * BN_SG) / 32;
            constexpr int W_TG_U4 = NSG * BN_SG * (W_STRIDE / 16);
            const int row_in_sg = (BN_SG == 16) ? int(lane >> 1u) : int(lane);
            const int half_k = (BN_SG == 16) ? int(lane & 1u) : 0;
            const bool is_sb_lane = (BN_SG == 16) ? (half_k == 0) : true;
            const int n_row = n_sg + row_in_sg;
            const bool live_row = (n_row < VOCAB);

            threadgroup uint4* tg_sram = reinterpret_cast<threadgroup uint4*>(smem_raw);
            threadgroup int8_t* w_sg = reinterpret_cast<threadgroup int8_t*>(tg_sram) + int(sgi) * (BN_SG * W_STRIDE);
            threadgroup int8_t* w_dst = w_sg + row_in_sg * W_STRIDE + half_k * 32;
            threadgroup half2* sb_sg = reinterpret_cast<threadgroup half2*>(tg_sram + W_TG_U4) + int(sgi) * BN_SG;
            threadgroup float* scores_all = reinterpret_cast<threadgroup float*>(tg_sram);
            threadgroup float* scores_sg = scores_all + int(sgi) * (16 * BN_SG);

#define Q2_I8_EXT_UNPACK4(b_)                                                                 \
            ((((((uint(b_) & 0x33u) * 0x2002u) & 0x00060006u) |                               \
               (((uint(b_) & 0xCCu) * 0x00080080u) & 0x06000600u)) + 0x7D7D7D7Du) ^ 0x80808080u)
#define Q2_I8_EXT_UNPACK16(u_)                                                                \
            uint4(Q2_I8_EXT_UNPACK4((u_) & 0xFFu), Q2_I8_EXT_UNPACK4(((u_) >> 8) & 0xFFu),    \
                  Q2_I8_EXT_UNPACK4(((u_) >> 16) & 0xFFu), Q2_I8_EXT_UNPACK4(((u_) >> 24) & 0xFFu))

            const device uchar* w_row = live_row ? (b.qs__op_wq_q2 + size_t(n_row) * size_t(K / 4) + size_t(half_k) * 8u) : nullptr;
            const size_t sb_row_off = live_row ? (size_t(n_row) * size_t(ng64)) : 0u;
            const device float2* xs_sum_f2 = reinterpret_cast<const device float2*>(b.qs__op_xs_sum);

            constexpr auto mm_desc = matmul2d_descriptor(
                16, BN_SG, BK, false, true, false,
                matmul2d_descriptor::mode::multiply);
            matmul2d<mm_desc, metal::execution_simdgroup> gemm_op;
            tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA_ref(
                const_cast<device int8_t*>(b.qs__op_xq), dextents<int32_t, 2>(BK, min(16, M)), array<int32_t, 2>({1, K}));
            tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(
                w_sg, dextents<int32_t, 2>(BK, BN_SG), array<int32_t, 2>({1, W_STRIDE}));
            auto ct_d = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), int32_t>();

            bool over = false;
            const ulong hm = q2_ext_held_mask<CAP>(ct_d, over);
            const bool all_held = (hm == TNX_FULL_MASK(CAP));
            const bool any_over = simd_any(over);

            float acc[CAP];
            for (int m_base = 0; m_base < M; m_base += 16) {
                if (m_base > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
                const int rows_t = min(16, M - m_base);
#pragma clang loop unroll(full)
                for (short i = 0; i < CAP; ++i) acc[i] = 0.0f;

                for (int g = 0; g < ng64; ++g) {
                    if (live_row) {
                        if constexpr (BN_SG == 16) {
                            const uint2 pw = *reinterpret_cast<const device uint2*>(w_row + size_t(g) * 16u);
                            *reinterpret_cast<threadgroup uint4*>(w_dst + 0) = Q2_I8_EXT_UNPACK16(pw.x);
                            *reinterpret_cast<threadgroup uint4*>(w_dst + 16) = Q2_I8_EXT_UNPACK16(pw.y);
                        } else {
                            const uint4 pw = *reinterpret_cast<const device uint4*>(w_row + size_t(g) * 16u);
                            *reinterpret_cast<threadgroup uint4*>(w_dst + 0) = Q2_I8_EXT_UNPACK16(pw.x);
                            *reinterpret_cast<threadgroup uint4*>(w_dst + 16) = Q2_I8_EXT_UNPACK16(pw.y);
                            *reinterpret_cast<threadgroup uint4*>(w_dst + 32) = Q2_I8_EXT_UNPACK16(pw.z);
                            *reinterpret_cast<threadgroup uint4*>(w_dst + 48) = Q2_I8_EXT_UNPACK16(pw.w);
                        }
                        if (is_sb_lane) {
                            const half qs = ws_q2[sb_row_off + size_t(g)];
                            const half qb = wb_q2[sb_row_off + size_t(g)];
                            sb_sg[row_in_sg] = half2(qs, half(metal::fma(1.5f, float(qs), float(qb))));
                        }
                    } else {
                        constexpr int NU4 = (BN_SG == 16) ? 2 : 4;
#pragma clang loop unroll(full)
                        for (int u = 0; u < NU4; ++u) {
                            *reinterpret_cast<threadgroup uint4*>(w_dst + u * 16) = uint4(0);
                        }
                        if (is_sb_lane) sb_sg[row_in_sg] = half2(0.0h, 0.0h);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    const size_t k_off = size_t(g) * 64u;
                    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA0(
                        const_cast<device int8_t*>(b.qs__op_xq) + size_t(m_base) * size_t(K) + k_off,
                        dextents<int32_t, 2>(BK, rows_t),
                        array<int32_t, 2>({1, K}));
                    gemm_op.run(tA0, tB, ct_d);

                    const device float2* xs_base = xs_sum_f2 + size_t(g) * size_t(M) + size_t(m_base);
                    if (all_held) {
#pragma clang loop unroll(full)
                        TNX_FOR_ALL_IN(CAP, ct_d, i_, r_, c_) {
                            const float2 xs_ = (r_ < rows_t) ? xs_base[r_] : float2(0.0f);
                            const half2 sb_ = sb_sg[c_];
                            acc[i_] = fma(float(ct_d[i_]), xs_.x * float(sb_.x), fma(xs_.y, float(sb_.y), acc[i_]));
                        }
                    } else {
#pragma clang loop unroll(full)
                        TNX_FOR_HELD_IN(hm, CAP, ct_d, i_, r_, c_) {
                            const float2 xs_ = (r_ < rows_t) ? xs_base[r_] : float2(0.0f);
                            const half2 sb_ = sb_sg[c_];
                            acc[i_] = fma(float(ct_d[i_]), xs_.x * float(sb_.x), fma(xs_.y, float(sb_.y), acc[i_]));
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }

                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (over) {
                    TNX_FOR_HELD(ct_d, i_, r_, c_) {
                        scores_sg[r_ * BN_SG + c_] = as_type<float>(0x7fc00000u);
                    }
                } else if (all_held) {
#pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(CAP, ct_d, i_, r_, c_) { scores_sg[r_ * BN_SG + c_] = acc[i_]; }
                } else {
#pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(hm, CAP, ct_d, i_, r_, c_) { scores_sg[r_ * BN_SG + c_] = acc[i_]; }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                q2_nax_reduce_scores_tile<BN_SG, NEED_LSE>(b, p, scores_all, m_base, rows_t, n0, tgid, sgi, lane, any_over);
            }
#undef Q2_I8_EXT_UNPACK16
#undef Q2_I8_EXT_UNPACK4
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
        if constexpr (Binding::in_t::Impl::kIsExt) {
            run_ext<Binding::in_t::Impl::kIsW2A8, Binding::in_t::Impl::kBnSg, Binding::in_t::Impl::kNeedLse>(
                b, p, smem_raw, int(QS_BLOCK_IDX_X()), uint(QS_HW_WARP_ID()), uint(QS_HW_LANE_ID()));
            return;
        } else {
        using namespace metal;
        constexpr bool NEED_LSE = Binding::in_t::Impl::kNeedLse;
        constexpr int NSG = 4;
        constexpr int BN_SG = 16;
        constexpr int BN = NSG * BN_SG; // 64
        constexpr int BK = 64;
        constexpr int W_STRIDE = 72;
        constexpr int TOP_K_P1 = 4;

        const int M = int(p.qs__op_m_rows);
        const int rows0 = min(16, M);
        const int K = int(p.qs__op_k_dim);
        const int ng64 = K / 64;
        const int VOCAB = int(p.qs__op_vocab);
        const int NUM_TGS = int(p.qs__op_num_tgs);
        const bool has_mask = (p.qs__op_has_mask != 0u);
        const uint sgi = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        const int row_in_sg = int(lane >> 1);
        const int half_k = int(lane & 1u);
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

        constexpr auto mm_desc = matmul2d_descriptor(
            16, BN_SG, BK, false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<mm_desc, metal::execution_simdgroup> gemm_op;

        const device half* x_p0 = reinterpret_cast<const device half*>(b.qs__op_x_rot);
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tA_ref(
            const_cast<device half*>(x_p0),
            dextents<int32_t, 2>(BK, rows0),
            array<int32_t, 2>({1, K}));
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(
            w_sg,
            dextents<int32_t, 2>(BK, BN_SG),
            array<int32_t, 2>({1, W_STRIDE}));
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
                Q2_NAX_DECODE16(pw_cur.x, h0, h1, h2, h3);
                *reinterpret_cast<threadgroup uint4*>(w_dst + 0)  = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
                *reinterpret_cast<threadgroup uint4*>(w_dst + 8)  = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
                Q2_NAX_DECODE16(pw_cur.y, h0, h1, h2, h3);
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
                const_cast<device half*>(x_p0 + k_off),
                dextents<int32_t, 2>(BK, rows0),
                array<int32_t, 2>({1, K}));
            gemm_op.run(tA0, tB, c0);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            pw_cur = pw_nxt;
            qs_cur = qs_nxt;
            qb_cur = qb_nxt;
        }
#undef Q2_NAX_DECODE16

        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(
            scores_sg,
            dextents<int32_t, 2>(BN_SG, 16),
            array<int32_t, 2>({1, BN_SG}));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c0.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int r = int(sgi); r < rows0; r += NSG) {
            const size_t ms_idx = size_t(r) * size_t(NUM_TGS) + size_t(tgid);
            float top_v = -INFINITY;
            int top_i = VOCAB;
            float acc_max = -INFINITY;
            float acc_sum = 0.0f;
#pragma clang loop unroll(full)
            for (int c32 = 0; c32 < 2; ++c32) {
                const int sg_c = c32 * 2 + int(lane >> 4);
                const int local_col = int(lane & 15u);
                const int col_n = n0 + c32 * 32 + int(lane);
                float val = -INFINITY;
                int idx = VOCAB;
                if (col_n < VOCAB) {
                    bool is_masked = false;
                    if (has_mask) is_masked = (b.qs__op_mask[col_n] != 0u);
                    if (!is_masked) {
                        const float cval = float(bfloat(scores_all[sg_c * (16 * BN_SG) + r * BN_SG + local_col]));
                        if (isfinite(cval)) {
                            val = cval;
                            idx = col_n;
                        }
                    }
                }
                if constexpr (NEED_LSE) {
                    const float lmax = simd_max(val);
                    const float lsum = simd_sum((isfinite(val) && isfinite(lmax)) ? exp(val - lmax) : 0.0f);
                    if (isfinite(lmax) && lsum > 0.0f) {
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
                if (c32 == 0) {
#pragma clang loop unroll(full)
                    for (int kr = 0; kr < TOP_K_P1; ++kr) {
                        const float bval = simd_max(val);
                        const uint bidu = simd_min((val == bval) ? uint(idx) : 0xFFFFFFFFu);
                        const uint win = simd_min((val == bval && uint(idx) == bidu) ? lane : 64u);
                        if (lane == uint(kr)) {
                            top_v = bval;
                            top_i = isfinite(bval) ? int(bidu) : VOCAB;
                        }
                        if (lane == win) {
                            val = -INFINITY;
                            idx = VOCAB;
                        }
                    }
                } else {
                    const float thresh_v = simd_shuffle(top_v, ushort(TOP_K_P1 - 1));
                    const int thresh_i = simd_shuffle(top_i, ushort(TOP_K_P1 - 1));
                    const float cmax = simd_max(val);
                    const uint cidu = simd_min((val == cmax) ? uint(idx) : 0xFFFFFFFFu);
                    if (cmax > thresh_v || (cmax == thresh_v && cidu < uint(thresh_i))) {
                        float mv = (lane < uint(TOP_K_P1)) ? top_v : -INFINITY;
                        int mi = (lane < uint(TOP_K_P1)) ? top_i : VOCAB;
#pragma clang loop unroll(full)
                        for (int kr = 0; kr < TOP_K_P1; ++kr) {
                            const float bval = simd_max(val);
                            const uint bidu = simd_min((val == bval) ? uint(idx) : 0xFFFFFFFFu);
                            const uint win = simd_min((val == bval && uint(idx) == bidu) ? lane : 64u);
                            if (lane == uint(TOP_K_P1 + kr)) {
                                mv = bval;
                                mi = isfinite(bval) ? int(bidu) : VOCAB;
                            }
                            if (lane == win) {
                                val = -INFINITY;
                                idx = VOCAB;
                            }
                        }
#pragma clang loop unroll(full)
                        for (int kr = 0; kr < TOP_K_P1; ++kr) {
                            const float bval = simd_max(mv);
                            const uint bidu = simd_min((mv == bval) ? uint(mi) : 0xFFFFFFFFu);
                            const uint win = simd_min((mv == bval && uint(mi) == bidu) ? lane : 64u);
                            if (lane == uint(kr)) {
                                top_v = bval;
                                top_i = isfinite(bval) ? int(bidu) : VOCAB;
                            }
                            if (lane == win) {
                                mv = -INFINITY;
                                mi = VOCAB;
                            }
                        }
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
                b.qs__op_out_i[base_k + size_t(lane)] = isfinite(top_v) ? top_i : VOCAB;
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
// Core 3: Q2G64GemvTop32Core (`L173`/`L177`/`L260`/`L261`, BM=1..3, sx1_sg1)
// =============================================================================
struct Q2G64GemvTop32Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        constexpr qs_u32 BM = qs_u32(Binding::in_t::Impl::kBm);
        return BM * (512u * 8u + 32u * 4u + 2u * 32u * 4u); // BM * 4480 B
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
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

// =============================================================================
// Core 4: Q2Top32RerankBlkCore (`L115`/`L124`/`L153`/`L155`, HINT8_STEP == 17)
// =============================================================================
struct Q2Top32RerankBlkCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        if constexpr (Binding::in_t::Impl::kIsExt) {
            return Binding::in_t::Impl::kNeedLse ? 2512u : 2304u;
        } else {
            return Binding::in_t::Impl::kNeedLse ? 2512u : 1152u;
        }
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename XT, bool NEED_LSE, bool RETURN_TOPK, uint TOPK32, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_rerank_ext(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw,
        uint m,
        uint sgi,
        uint lane
    ) {
        using namespace metal;
        constexpr uint TG_SIZE = 256u;
        constexpr uint SIMD_SIZE = 32u;
        constexpr uint NSIMD = TG_SIZE / SIMD_SIZE; // 8
        constexpr uint PB = (NSIMD * TOPK32) / SIMD_SIZE; // 8 or 4

        const int VOCAB = int(tnx_fc_lmh_vocab);
        const int NUM_TGS = int(tnx_fc_lmh_num_tgs);
        const int N_TOT = int(tnx_fc_n8g_n);
        const int K = int(tnx_fc_n8g_k);
        const int TOPK = int(tnx_fc_lmh_topk);
        const int TOP_K_P1 = int(tnx_fc_lmh_topk_p1);
        const bool is_row = (tnx_fc_n8g_row != 0u);
        const uint out_dt_code = tnx_fc_lmh_out_dt;
        const uint cap_bits = p.qs__op_softcap_bits;
        const uint inv_cap_bits = p.qs__op_inv_softcap_bits;

        const uint tid = sgi * 32u + lane;
        const size_t row_off = size_t(m) * size_t(NUM_TGS);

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

        // Exact v1 K_LOC=8 per-thread sorted top-8 in scalar SSA registers (0 allocas).
        float lv0 = -INFINITY, lv1 = -INFINITY, lv2 = -INFINITY, lv3 = -INFINITY;
        float lv4 = -INFINITY, lv5 = -INFINITY, lv6 = -INFINITY, lv7 = -INFINITY;
        int li0 = VOCAB, li1 = VOCAB, li2 = VOCAB, li3 = VOCAB;
        int li4 = VOCAB, li5 = VOCAB, li6 = VOCAB, li7 = VOCAB;
        const size_t cand_base = row_off * size_t(TOP_K_P1);
        const uint total_cands = uint(NUM_TGS) * uint(TOP_K_P1);
#define Q2E_INS_SLOT(LV_, LI_)                                             \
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
                    Q2E_INS_SLOT(lv0, li0); Q2E_INS_SLOT(lv1, li1);
                    Q2E_INS_SLOT(lv2, li2); Q2E_INS_SLOT(lv3, li3);
                    Q2E_INS_SLOT(lv4, li4); Q2E_INS_SLOT(lv5, li5);
                    Q2E_INS_SLOT(lv6, li6); Q2E_INS_SLOT(lv7, li7);
                }
            }
        }
#undef Q2E_INS_SLOT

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
#define Q2E_PICK_PB(T_, V_, I_)                                                          \
            do {                                                                         \
                if ((T_) < PB && ((tk2 & (1u << (T_))) == 0u)) {                         \
                    if ((V_) > bv2 || ((V_) == bv2 && (I_) < bi2)) {                     \
                        bv2 = (V_); bi2 = (I_); bs2 = (T_);                              \
                    }                                                                    \
                }                                                                        \
            } while (0)
            Q2E_PICK_PB(0u, v2_0, i2_0); Q2E_PICK_PB(1u, v2_1, i2_1);
            Q2E_PICK_PB(2u, v2_2, i2_2); Q2E_PICK_PB(3u, v2_3, i2_3);
            if constexpr (PB > 4u) {
                Q2E_PICK_PB(4u, v2_4, i2_4); Q2E_PICK_PB(5u, v2_5, i2_5);
                Q2E_PICK_PB(6u, v2_6, i2_6); Q2E_PICK_PB(7u, v2_7, i2_7);
            }
            for (uint r = 0; r < TOPK32; ++r) {
                const float best = simd_max(bv2);
                const uint best_idu = simd_min((bv2 == best) ? uint(bi2) : 0xFFFFFFFFu);
                if (bs2 != 0xFFFFFFFFu && bv2 == best && uint(bi2) == best_idu) {
                    tk2 |= (1u << bs2);
                    bv2 = -INFINITY; bi2 = VOCAB; bs2 = 0xFFFFFFFFu;
                    Q2E_PICK_PB(0u, v2_0, i2_0); Q2E_PICK_PB(1u, v2_1, i2_1);
                    Q2E_PICK_PB(2u, v2_2, i2_2); Q2E_PICK_PB(3u, v2_3, i2_3);
                    if constexpr (PB > 4u) {
                        Q2E_PICK_PB(4u, v2_4, i2_4); Q2E_PICK_PB(5u, v2_5, i2_5);
                        Q2E_PICK_PB(6u, v2_6, i2_6); Q2E_PICK_PB(7u, v2_7, i2_7);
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
#undef Q2E_PICK_PB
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

        // Exact HINT8 evaluation of TOPK32 candidate rows using single-owner `tnx_h8_dot_x16_w4`.
        constexpr int LPR = 16;
        constexpr int ROWS_SG = 2;
        const int nb = K / 256;
        const int row_in_sg = int(lane) / LPR;
        const int lk = int(lane) & (LPR - 1);
        const device XT* x_rot_m = reinterpret_cast<const device XT*>(b.qs__op_x_rot) + size_t(m) * size_t(K);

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
                    const float d = qs_hooks::tnx_h8_dot_x16_w4<XT>(x_rot_m + size_t(k), w4);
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
                    const float cval = qs_hooks::tnx_lmh_round_cap(raw_acc, out_dt_code, cap_bits, inv_cap_bits);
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
        if constexpr (Binding::in_t::Impl::kIsExt) {
            constexpr int kXDt = Binding::in_t::Impl::kXDtCode;
            constexpr bool kLse = Binding::in_t::Impl::kNeedLse;
            constexpr bool kTopK = Binding::in_t::Impl::kReturnTopK;
            const uint m = uint(QS_BLOCK_IDX_Y());
            const uint sgi = uint(QS_HW_WARP_ID());
            const uint lane = uint(QS_HW_LANE_ID());
            if constexpr (kLse || kTopK) {
                if constexpr (kXDt == 0) run_rerank_ext<half, kLse, kTopK, 32u>(b, p, smem_raw, m, sgi, lane);
                else if constexpr (kXDt == 1) run_rerank_ext<bfloat, kLse, kTopK, 32u>(b, p, smem_raw, m, sgi, lane);
                else run_rerank_ext<float, kLse, kTopK, 32u>(b, p, smem_raw, m, sgi, lane);
            } else {
                if (tnx_fc_lmh_rerank_k == 16u) {
                    if constexpr (kXDt == 0) run_rerank_ext<half, false, false, 16u>(b, p, smem_raw, m, sgi, lane);
                    else if constexpr (kXDt == 1) run_rerank_ext<bfloat, false, false, 16u>(b, p, smem_raw, m, sgi, lane);
                    else run_rerank_ext<float, false, false, 16u>(b, p, smem_raw, m, sgi, lane);
                } else {
                    if constexpr (kXDt == 0) run_rerank_ext<half, false, false, 32u>(b, p, smem_raw, m, sgi, lane);
                    else if constexpr (kXDt == 1) run_rerank_ext<bfloat, false, false, 32u>(b, p, smem_raw, m, sgi, lane);
                    else run_rerank_ext<float, false, false, 32u>(b, p, smem_raw, m, sgi, lane);
                }
            }
            return;
        } else {
        using namespace metal;
        constexpr bool NEED_LSE = Binding::in_t::Impl::kNeedLse;
        constexpr uint TOPK32 = uint(Binding::in_t::Impl::kRerankK); // 32 or 16
        constexpr bool IS_BF16 = Binding::in_t::Impl::kIsBf16;
        constexpr uint TG_SIZE = 256u;
        constexpr uint SIMD_SIZE = 32u;
        constexpr uint NSIMD = TG_SIZE / SIMD_SIZE; // 8
        constexpr uint PB = (NSIMD * TOPK32) / SIMD_SIZE; // 8 or 4
        constexpr int TOP_K_P1 = 4;

        const int VOCAB = int(p.qs__op_vocab);
        const int NUM_TGS = int(p.qs__op_num_tgs);
        const int N_TOT = int(p.qs__op_n_tot);
        const int K = int(p.qs__op_k_dim);
        const int TOPK = int(p.qs__op_topk);
        const uint m = uint(QS_BLOCK_IDX_Y());
        const uint tid = uint(QS_HW_WARP_ID()) * 32u + uint(QS_HW_LANE_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        const uint sgi = uint(QS_HW_WARP_ID());
        const size_t row_off = size_t(m) * size_t(NUM_TGS);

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

        // Exact HINT8 block-256 evaluation of the TOPK32 candidate rows.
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
                    const float ws_cur = float(b.qs__op_ws[size_t(blk) * size_t(N_TOT) + size_t(cand_id)]);
                    acc = fma(d, ws_cur, acc);
                }
#pragma clang loop unroll(full)
                for (ushort off = 1; off < ushort(LPR); off <<= 1) {
                    acc += simd_shuffle_xor(acc, off);
                }
                if (lk == 0) {
                    const float cval = float(bfloat(acc));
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
                if (lane == win) {
                    v = -INFINITY;
                    id = VOCAB;
                }
            }
        } else {
            const float best = simd_max(v);
            const uint best_idu = simd_min((v == best) ? uint(id) : 0xFFFFFFFFu);
            if (lane == 0u) {
                b.qs__op_top_ids[m] = (isfinite(best) && best_idu < uint(VOCAB)) ? int(best_idu) : 0;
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

} // namespace qs_cores

#endif // QS_Q2_LM_HEAD_CORE_QKH_HPP
