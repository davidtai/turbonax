// SPDX-License-Identifier: Apache-2.0
// Extended Q2-G64 LM-head loaders for Package E F5b (`groups/nax_int8/`):
//   - 4x `Q2G64NaxSmallMCore` extended W2A16 NAX (`bn64`/`bn128` x `lse`/`nolse`, M=1..1024)
//   - 6x `Q2G64GemvTop32Core` extended SIMT GEMV & WideGemv (`tm1`/`tm8`/`widereg` x `lse`/`nolse`, 0 allocas)
//   - 3x `Q2Top32RerankBlkCore` extended `f16` rerank (`greedy`, `topk_nolse`, `topk_lse`)
//
// Function constants (`tnx_fc_lmh_*`, `tnx_fc_n8g_*`) are declared ONLY via this header
// and `nax_int8_f5b_common.qkh.hpp`, so the 11 served fixed-shape Q2 LM-head graphs in
// `q2_lm_head_core.qkh.hpp` never see any function constant declarations.

#ifndef QS_NAX_INT8_F5B_Q2_EXT_QKH_HPP
#define QS_NAX_INT8_F5B_Q2_EXT_QKH_HPP

#include "nax_int8/nax_int8_f5b_common.qkh.hpp"

namespace qs_hooks {

// ── 1. Extended STEP 15 Q2-G64 W2A16 NAX loaders (4 graphs: bn64/bn128 x lse/nolse) ──
template <int kBnSgVal, bool kNeedLseVal>
struct Q2G64NaxExtLoaderBase {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kIsExt = true;
    QS_STATIC_CONSTEXPR int kBnSg = kBnSgVal;
    QS_STATIC_CONSTEXPR bool kNeedLse = kNeedLseVal;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * 2048u + (size_t)ctx.col_idx];
    }
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int k_dim(QS_PARAM_REF(Params)) { return int(tnx_fc_n8g_k); }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int vocab(QS_PARAM_REF(Params)) { return int(tnx_fc_lmh_vocab); }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int num_tgs(QS_PARAM_REF(Params)) { return int(tnx_fc_lmh_num_tgs); }
    static QS_DEVICE QS_FORCEINLINE int topk_p1() { return int(tnx_fc_lmh_topk_p1); }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE bool has_mask(QS_PARAM_REF(Params)) { return tnx_fc_lmh_has_mask != 0u; }
    static QS_DEVICE QS_FORCEINLINE bool topk1() {
        if constexpr (kNeedLseVal) return false;
        else return tnx_fc_lmh_topk1 != 0u;
    }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE float round_score(float sc, QS_PARAM_REF(Params) p) {
        return tnx_lmh_round_cap(sc, tnx_fc_lmh_out_dt, p.qs__op_softcap_bits, p.qs__op_inv_softcap_bits);
    }
#endif
};

struct Q2NaxExtBn64NoLseLoader  { typedef Q2G64NaxExtLoaderBase<16, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2NaxExtBn64LseLoader    { typedef Q2G64NaxExtLoaderBase<16, true>  Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2NaxExtBn128NoLseLoader { typedef Q2G64NaxExtLoaderBase<32, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2NaxExtBn128LseLoader   { typedef Q2G64NaxExtLoaderBase<32, true>  Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };

// ── 2. Extended STEP 15 Q2-G64 SIMT GEMV & WideGemv loaders (6 graphs, 0 allocas) ──
template <int kTmVal, bool kWideRegWVal, bool kNeedLseVal>
struct Q2G64GemvExtLoaderBase {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kIsExt = true;
    QS_STATIC_CONSTEXPR int kBm = kTmVal;
    QS_STATIC_CONSTEXPR bool kWideRegW = kWideRegWVal;
    QS_STATIC_CONSTEXPR bool kNeedLse = kNeedLseVal;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * 2048u + (size_t)ctx.col_idx];
    }
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename T> using Bank = Q2SsaBank<kTmVal, T>;
    typedef Q2Reg4 Reg4;
    template <typename Fn> static QS_DEVICE QS_FORCEINLINE void unroll_tm(Fn fn) { q2_unroll_tm<kTmVal>(fn); }
    static QS_DEVICE QS_FORCEINLINE int k_dim() { return int(tnx_fc_n8g_k); }
    static QS_DEVICE QS_FORCEINLINE int vocab() { return int(tnx_fc_lmh_vocab); }
    static QS_DEVICE QS_FORCEINLINE int num_tgs() { return int(tnx_fc_lmh_num_tgs); }
    static QS_DEVICE QS_FORCEINLINE int topk_p1() { return int(tnx_fc_lmh_topk_p1); }
    static QS_DEVICE QS_FORCEINLINE bool has_mask() { return tnx_fc_lmh_has_mask != 0u; }
    static QS_DEVICE QS_FORCEINLINE bool sum64_tg() {
        if constexpr (kWideRegWVal) return true;
        else return tnx_fc_n8g_sum64 != 0u;
    }
    static QS_DEVICE QS_FORCEINLINE bool topk1() {
        if constexpr (kNeedLseVal) return false;
        else return tnx_fc_lmh_topk1 != 0u;
    }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE float round_score(float sc, QS_PARAM_REF(Params) p) {
        return tnx_lmh_round_cap(sc, tnx_fc_lmh_out_dt, p.qs__op_softcap_bits, p.qs__op_inv_softcap_bits);
    }
#endif
};

struct Q2GemvExtTm1NoLseLoader     { typedef Q2G64GemvExtLoaderBase<1, false, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2GemvExtTm1LseLoader       { typedef Q2G64GemvExtLoaderBase<1, false, true>  Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2GemvExtTm8NoLseLoader     { typedef Q2G64GemvExtLoaderBase<8, false, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2GemvExtTm8LseLoader       { typedef Q2G64GemvExtLoaderBase<8, false, true>  Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2GemvExtWideRegNoLseLoader { typedef Q2G64GemvExtLoaderBase<8, true,  false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2GemvExtWideRegLseLoader   { typedef Q2G64GemvExtLoaderBase<8, true,  true>  Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };

// ── 3. Extended STEP 17 Q2-G64 rerank loaders (3 caller-backed f16 graphs) ──
template <bool kNeedLseVal, bool kReturnTopKVal>
struct Q2RerankExtF16LoaderBase {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kIsExt = true;
    QS_STATIC_CONSTEXPR bool kNeedLse = kNeedLseVal;
    QS_STATIC_CONSTEXPR bool kReturnTopK = kReturnTopKVal;
    QS_STATIC_CONSTEXPR int kRerankK = 32;
    QS_STATIC_CONSTEXPR bool kIsBf16 = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * 2048u + (size_t)ctx.col_idx];
    }
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int vocab(QS_PARAM_REF(Params)) { return int(tnx_fc_lmh_vocab); }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int num_tgs(QS_PARAM_REF(Params)) { return int(tnx_fc_lmh_num_tgs); }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int n_tot(QS_PARAM_REF(Params)) { return int(tnx_fc_n8g_n); }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int k_dim(QS_PARAM_REF(Params)) { return int(tnx_fc_n8g_k); }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int topk(QS_PARAM_REF(Params)) { return int(tnx_fc_lmh_topk); }
    static QS_DEVICE QS_FORCEINLINE int topk_p1() { return int(tnx_fc_lmh_topk_p1); }
    static QS_DEVICE QS_FORCEINLINE bool is_row() { return tnx_fc_n8g_row != 0u; }
    static QS_DEVICE QS_FORCEINLINE uint rerank_k() { return tnx_fc_lmh_rerank_k; }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE float round_score(float sc, QS_PARAM_REF(Params) p) {
        return tnx_lmh_round_cap(sc, tnx_fc_lmh_out_dt, p.qs__op_softcap_bits, p.qs__op_inv_softcap_bits);
    }
#endif
};

struct Q2RerankExtF16GreedyLoader    { typedef Q2RerankExtF16LoaderBase<false, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2RerankExtF16TopKNoLseLoader { typedef Q2RerankExtF16LoaderBase<false, true>  Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2RerankExtF16TopKLseLoader   { typedef Q2RerankExtF16LoaderBase<true,  true>  Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };

} // namespace qs_hooks

#endif // QS_NAX_INT8_F5B_Q2_EXT_QKH_HPP
