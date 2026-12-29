// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2026 Apple Inc.
// Adapted from Apple MLX steel/attn/kernels/steel_attention_nax.h (MIT, see LICENSE-MIT and NOTICE)
// via oMLX (https://github.com/jundot/omlx, Apache-2.0) and `src/attention/nax_attention.metal`.
// Composable Apple Metal 4.0 NAX Dense SDPA KGDAG core (`DK in {128, 192}`, `DV=128`, `WN in {1, 2}`, `T in {bf16, f16}`).
// Static threadgroup SRAM: 0 B at WN=1, 8,192 B at WN=2.
// Assembled after `qs_kernel.h`, `attn_tiles.qkh.hpp`, and `attn_score_hooks.qkh.hpp` by `turbonax-fusion-gen`.

#ifndef TNX_ATTN_DENSE_NAX_CORE_QKH_HPP
#define TNX_ATTN_DENSE_NAX_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

constant bool tnx_fc_dense_do_causal  [[function_constant(0)]];
constant bool tnx_fc_dense_has_sinks  [[function_constant(1)]];
constant bool tnx_fc_dense_first_pass [[function_constant(2)]];
constant bool tnx_fc_dense_last_pass  [[function_constant(3)]];
constant bool tnx_fc_dense_align_q    [[function_constant(4)]];
constant bool tnx_fc_dense_align_k    [[function_constant(5)]];
constant bool tnx_fc_dense_has_window [[function_constant(6)]];
#endif

#include "common/split_attn_nonfinite.qkh.hpp"

namespace qs_hooks {

template <int DK_VAL, int DV_VAL, int WM_VAL, int WN_VAL, bool IS_F16>
struct AttnDenseNaxLoaderBase {
    QS_STATIC_CONSTEXPR int kDK = DK_VAL;
    QS_STATIC_CONSTEXPR int kDV = DV_VAL;
    QS_STATIC_CONSTEXPR int kWM = WM_VAL;
    QS_STATIC_CONSTEXPR int kWN = WN_VAL;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    using ElemT = metal::conditional_t<IS_F16, half, bfloat>;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device ElemT* q_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device ElemT*>(b.qs__op_q);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device ElemT* k_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device ElemT*>(b.qs__op_k);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device ElemT* v_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device ElemT*>(b.qs__op_v);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device ElemT* sinks_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device ElemT*>(b.qs__op_sinks);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* state_in_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_state_in);
    }
#endif
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#define TNX_ATTN_DENSE_METAL_METHODS(DKV, DVV, WMV, WNV, F16V) \
    using ElemT = typename AttnDenseNaxLoaderBase<(DKV), (DVV), (WMV), (WNV), (F16V)>::ElemT; \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE const device ElemT* q_ptr(QS_CONST_REF(Bindings) b) { \
        return AttnDenseNaxLoaderBase<(DKV), (DVV), (WMV), (WNV), (F16V)>::q_ptr(b); \
    } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE const device ElemT* k_ptr(QS_CONST_REF(Bindings) b) { \
        return AttnDenseNaxLoaderBase<(DKV), (DVV), (WMV), (WNV), (F16V)>::k_ptr(b); \
    } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE const device ElemT* v_ptr(QS_CONST_REF(Bindings) b) { \
        return AttnDenseNaxLoaderBase<(DKV), (DVV), (WMV), (WNV), (F16V)>::v_ptr(b); \
    } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE const device ElemT* sinks_ptr(QS_CONST_REF(Bindings) b) { \
        return AttnDenseNaxLoaderBase<(DKV), (DVV), (WMV), (WNV), (F16V)>::sinks_ptr(b); \
    } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE const device float* state_in_ptr(QS_CONST_REF(Bindings) b) { \
        return AttnDenseNaxLoaderBase<(DKV), (DVV), (WMV), (WNV), (F16V)>::state_in_ptr(b); \
    }
#else
#define TNX_ATTN_DENSE_METAL_METHODS(DKV, DVV, WMV, WNV, F16V)
#endif

#define TNX_DEFINE_ATTN_DENSE_BF16_LOADER(NAME, DKV, DVV, WMV, WNV) \
struct NAME { \
    QS_STATIC_CONSTEXPR int kDK = (DKV); \
    QS_STATIC_CONSTEXPR int kDV = (DVV); \
    QS_STATIC_CONSTEXPR int kWM = (WMV); \
    QS_STATIC_CONSTEXPR int kWN = (WNV); \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 x, QS_CONST_REF(CtxT) ctx) { \
        (void)x; \
        return ctx.qs__op_q[(size_t)ctx.col_idx]; \
    } \
    TNX_ATTN_DENSE_METAL_METHODS(DKV, DVV, WMV, WNV, false) \
};

#define TNX_DEFINE_ATTN_DENSE_F16_LOADER(NAME, DKV, DVV, WMV, WNV) \
struct NAME { \
    QS_STATIC_CONSTEXPR int kDK = (DKV); \
    QS_STATIC_CONSTEXPR int kDV = (DVV); \
    QS_STATIC_CONSTEXPR int kWM = (WMV); \
    QS_STATIC_CONSTEXPR int kWN = (WNV); \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(qs_f16 x, QS_CONST_REF(CtxT) ctx) { \
        (void)x; \
        return ctx.qs__op_q[(size_t)ctx.col_idx]; \
    } \
    TNX_ATTN_DENSE_METAL_METHODS(DKV, DVV, WMV, WNV, true) \
};

TNX_DEFINE_ATTN_DENSE_BF16_LOADER(AttnDenseNaxDk128Dv128Wn1Bf16Loader, 128, 128, 4, 1)
TNX_DEFINE_ATTN_DENSE_BF16_LOADER(AttnDenseNaxDk128Dv128Wn2Bf16Loader, 128, 128, 2, 2)
TNX_DEFINE_ATTN_DENSE_BF16_LOADER(AttnDenseNaxDk192Dv128Wn1Bf16Loader, 192, 128, 4, 1)
TNX_DEFINE_ATTN_DENSE_BF16_LOADER(AttnDenseNaxDk192Dv128Wn2Bf16Loader, 192, 128, 2, 2)

TNX_DEFINE_ATTN_DENSE_F16_LOADER(AttnDenseNaxDk128Dv128Wn1F16Loader, 128, 128, 4, 1)
TNX_DEFINE_ATTN_DENSE_F16_LOADER(AttnDenseNaxDk128Dv128Wn2F16Loader, 128, 128, 2, 2)
TNX_DEFINE_ATTN_DENSE_F16_LOADER(AttnDenseNaxDk192Dv128Wn1F16Loader, 192, 128, 4, 1)
TNX_DEFINE_ATTN_DENSE_F16_LOADER(AttnDenseNaxDk192Dv128Wn2F16Loader, 192, 128, 2, 2)

#undef TNX_DEFINE_ATTN_DENSE_BF16_LOADER
#undef TNX_DEFINE_ATTN_DENSE_F16_LOADER
#undef TNX_ATTN_DENSE_METAL_METHODS

struct AttnDenseNaxBf16Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_out[(size_t)ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* out_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device bfloat*>(b.qs__op_out);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device float* state_out_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device float*>(b.qs__op_state_out);
    }
#endif
};

struct AttnDenseNaxF16Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        qs_f16 out;
        out.bits = (qs_u16)(v != 0.0f);
        ctx.qs__op_out[(size_t)ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device half* out_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device half*>(b.qs__op_out);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device float* state_out_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device float*>(b.qs__op_state_out);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

/// Single composable NAX BF16 dense SDPA core parameterized via `Binding::in_t`
/// (`QsChain<AttnNaxTilePrologue, Loader, CausalWindowScoreHook>`) and `Binding::store_t`.
/// Grid: `(NQ, H, B)`, TG: `(128, 1, 1)`.
struct AttnDenseNaxCore {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Binding, typename Bindings, typename Params, typename LaneT>
    static QS_DEVICE QS_FORCEINLINE void run_impl(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw,
        uint3 qs_tgid3,
        LaneT qs_lane,
        LaneT qs_sgi
    ) {
        using namespace metal;

        typedef typename Binding::in_t::prologue_t TileOps;
        typedef typename Binding::in_t::node_t Loader;
        typedef typename Binding::in_t::epilogue_t ScoreHook;
        typedef typename Binding::store_t Store;
        typedef typename Loader::ElemT ElemT;

        typedef typename TileOps::Exp2SubOp Exp2SubOpT;
        typedef typename TileOps::SumOp SumOpT;
        typedef typename TileOps::MulOp MulOpT;

        constexpr int DK = Loader::kDK;
        constexpr int DV = Loader::kDV;
        constexpr int WM = Loader::kWM;
        constexpr int WN = Loader::kWN;
        constexpr short kU = 16;
        constexpr int BQ = WM * kU;
        constexpr int BK = 32;
        constexpr int TQ = 1;
        constexpr int TD = DK / kU / WN;
        constexpr int TDV = DV / kU / WN;
        constexpr short TK = BK / kU;

        static_assert(WN == 1 || WN == 2, "Head dims split over 1 or 2 simdgroups");
        static_assert(TD * kU * WN == DK, "DK must split evenly over WN * 16");
        static_assert(TDV * kU * WN == DV, "DV must split evenly over WN * 16");
        static_assert(TDV % 2 == 0, "P@V accumulates output fragments in pairs");

        const uint simd_group_id = QS_HW_WARP_ID();
        const uint simd_lane_id = QS_HW_LANE_ID();
        const uint3 tid = qs_tgid3;

        const bool do_causal  = tnx_fc_dense_do_causal;
        const bool has_sinks  = tnx_fc_dense_has_sinks;
        const bool first_pass = tnx_fc_dense_first_pass;
        const bool last_pass  = tnx_fc_dense_last_pass;
        const bool align_Q    = tnx_fc_dense_align_q;
        const bool align_K    = tnx_fc_dense_align_k;
        const bool has_window = tnx_fc_dense_has_window;
        const int eff_window  = has_window ? p.qs__op_window : 0;

        constexpr bool kUseLazyGrouped = (WN == 2 && DK > 128);
        const device ElemT* Q;
        const device ElemT* K;
        const device ElemT* V;
        const device ElemT* sinks;
        const device float* state_in;
        device ElemT* O;
        device float* state_out;
        threadgroup float* xchg;
        const ulong3 tidl{tid.x, tid.y, tid.z};
        int64_t q_str2_hoist = 0;
        int64_t k_str2_hoist = 0;
        int64_t v_str2_hoist = 0;
        int64_t o_str2_hoist = 0;
        if constexpr (kUseLazyGrouped) {
            // Grouped pointer adds + lazy lo/hi stride unpacks avoid holding 64-bit strides
            // live across the kb loop (measured -0.99% on dk192_wn2 / -0.97% on dk256_wn2).
            Q = Loader::q_ptr(b) + (tidl.z * TileOps::unpack_i64(p.qs__op_q_str0_lo, p.qs__op_q_str0_hi) +
                                    tidl.y * TileOps::unpack_i64(p.qs__op_q_str1_lo, p.qs__op_q_str1_hi) +
                                    tidl.x * BQ * TileOps::unpack_i64(p.qs__op_q_str2_lo, p.qs__op_q_str2_hi));
            const ulong kv_head_idx = ulong(int(tid.y) / p.qs__op_gqa_factor);
            K = Loader::k_ptr(b) + (tidl.z * TileOps::unpack_i64(p.qs__op_k_str0_lo, p.qs__op_k_str0_hi) +
                                    kv_head_idx * TileOps::unpack_i64(p.qs__op_k_str1_lo, p.qs__op_k_str1_hi));
            V = Loader::v_ptr(b) + (tidl.z * TileOps::unpack_i64(p.qs__op_v_str0_lo, p.qs__op_v_str0_hi) +
                                    kv_head_idx * TileOps::unpack_i64(p.qs__op_v_str1_lo, p.qs__op_v_str1_hi));
            sinks = Loader::sinks_ptr(b);
            state_in = Loader::state_in_ptr(b);
            O = Store::out_ptr(b) + (tidl.z * TileOps::unpack_i64(p.qs__op_o_str0_lo, p.qs__op_o_str0_hi) +
                                     tidl.y * TileOps::unpack_i64(p.qs__op_o_str1_lo, p.qs__op_o_str1_hi) +
                                     tidl.x * BQ * TileOps::unpack_i64(p.qs__op_o_str2_lo, p.qs__op_o_str2_hi));
            state_out = Store::state_out_ptr(b);
            xchg = reinterpret_cast<threadgroup float*>(smem_raw);
        } else {
            const int64_t q_str0 = TileOps::unpack_i64(p.qs__op_q_str0_lo, p.qs__op_q_str0_hi);
            const int64_t q_str1 = TileOps::unpack_i64(p.qs__op_q_str1_lo, p.qs__op_q_str1_hi);
            q_str2_hoist = TileOps::unpack_i64(p.qs__op_q_str2_lo, p.qs__op_q_str2_hi);
            const int64_t k_str0 = TileOps::unpack_i64(p.qs__op_k_str0_lo, p.qs__op_k_str0_hi);
            const int64_t k_str1 = TileOps::unpack_i64(p.qs__op_k_str1_lo, p.qs__op_k_str1_hi);
            k_str2_hoist = TileOps::unpack_i64(p.qs__op_k_str2_lo, p.qs__op_k_str2_hi);
            const int64_t v_str0 = TileOps::unpack_i64(p.qs__op_v_str0_lo, p.qs__op_v_str0_hi);
            const int64_t v_str1 = TileOps::unpack_i64(p.qs__op_v_str1_lo, p.qs__op_v_str1_hi);
            v_str2_hoist = TileOps::unpack_i64(p.qs__op_v_str2_lo, p.qs__op_v_str2_hi);
            const int64_t o_str0 = TileOps::unpack_i64(p.qs__op_o_str0_lo, p.qs__op_o_str0_hi);
            const int64_t o_str1 = TileOps::unpack_i64(p.qs__op_o_str1_lo, p.qs__op_o_str1_hi);
            o_str2_hoist = TileOps::unpack_i64(p.qs__op_o_str2_lo, p.qs__op_o_str2_hi);
            Q = Loader::q_ptr(b) + tidl.z * q_str0 + tidl.y * q_str1 + tidl.x * BQ * q_str2_hoist;
            const ulong kv_head_idx = ulong(int(tid.y) / p.qs__op_gqa_factor);
            K = Loader::k_ptr(b) + tidl.z * k_str0 + kv_head_idx * k_str1;
            V = Loader::v_ptr(b) + tidl.z * v_str0 + kv_head_idx * v_str1;
            sinks = Loader::sinks_ptr(b);
            state_in = Loader::state_in_ptr(b);
            O = Store::out_ptr(b) + tidl.z * o_str0 + tidl.y * o_str1 + tidl.x * BQ * o_str2_hoist;
            state_out = Store::state_out_ptr(b);
            xchg = reinterpret_cast<threadgroup float*>(smem_raw);
        }

        const float scale2 = p.qs__op_scale * QS_LOG2E_F;

        using otile_t = typename TileOps::template Tile<float, TQ, TDV>;
        otile_t Otile;
        Otile.clear();

        const short row_group = short(simd_group_id / WN);
        const short d_part = short(simd_group_id % WN);
        const short tm = kU * TQ * row_group;
        const int q_ld_tm = kUseLazyGrouped ? int(TileOps::unpack_i64(p.qs__op_q_str2_lo, p.qs__op_q_str2_hi)) : int(q_str2_hoist);
        Q += tm * q_ld_tm + d_part * (DK / WN);
        K += d_part * (DK / WN);
        V += d_part * (DV / WN);
        O += d_part * (DV / WN);

        const short2 simd_coord = otile_t::NAXFrag_t::get_coord();
        const short sm = simd_coord.y;
        const short sn = simd_coord.x;
        constexpr short kRowsPT = otile_t::kRowsPerThread;

        metal::vec<float, kRowsPT> max_score;
        metal::vec<float, kRowsPT> sum_score{0.0f};

        constexpr int kSW = DV + 2;
        const int64_t srow0 = (int64_t(tid.z) * p.qs__op_H + tid.y) * (int64_t(p.qs__op_NQ) * BQ) +
                              int64_t(tid.x) * BQ + tm;

        if (first_pass) {
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < kRowsPT; ++i) {
                max_score[i] = TileOps::neg_inf();
            }
            if (has_sinks) {
                const float sv = QS_LOG2E_F * float(sinks[tidl.y]);
                _Pragma("clang loop unroll(full)")
                for (short i = 0; i < kRowsPT; ++i) {
                    max_score[i] = sv;
                    sum_score[i] = 1.0f;
                }
            }
        } else {
            Otile.load(state_in + srow0 * kSW + d_part * (DV / WN), kSW);
            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < kRowsPT; ++i) {
                const int64_t r = srow0 + sm + i * otile_t::kFragRowsJump;
                max_score[i] = state_in[r * kSW + DV];
                sum_score[i] = state_in[r * kSW + DV + 1];
            }
        }

        int kb_lim = p.qs__op_NK;
        int kb_min_causal = p.qs__op_NK;
        if (do_causal) {
            const int q_max = int(tid.x + 1u) * BQ + p.qs__op_qL_off;
            kb_lim = min(p.qs__op_NK, (q_max + BK - 1) / BK);
            const int q_min = max(0, int(tid.x) * BQ + p.qs__op_qL_off);
            kb_min_causal = q_min / BK;
        }
        const int kb_min_window =
            has_window ? (max(0, int(tid.x) * BQ + p.qs__op_qL_off - eff_window + 1) / BK) : 0;

        const bool is_last_q = int(tid.x) == p.qs__op_NQ_aligned;
        const short lim_rows_q = short(p.qs__op_qL_rem - tm);
        const short lim_rows_k = short(p.qs__op_kL_rem);

        const int kb_lo = max(p.qs__op_kb_begin, kb_min_window);
        const int kb_hi = min(kb_lim, p.qs__op_kb_end);
        const int64_t k_str2_kb = kUseLazyGrouped ? TileOps::unpack_i64(p.qs__op_k_str2_lo, p.qs__op_k_str2_hi) : k_str2_hoist;
        const int64_t v_str2_kb = kUseLazyGrouped ? TileOps::unpack_i64(p.qs__op_v_str2_lo, p.qs__op_v_str2_hi) : v_str2_hoist;
        K += int64_t(kb_lo) * BK * k_str2_kb;
        V += int64_t(kb_lo) * BK * v_str2_kb;

        const int q_ld = kUseLazyGrouped ? int(TileOps::unpack_i64(p.qs__op_q_str2_lo, p.qs__op_q_str2_hi)) : int(q_str2_hoist);
        const int k_ld = kUseLazyGrouped ? int(TileOps::unpack_i64(p.qs__op_k_str2_lo, p.qs__op_k_str2_hi)) : int(k_str2_hoist);
        const int v_ld = kUseLazyGrouped ? int(TileOps::unpack_i64(p.qs__op_v_str2_lo, p.qs__op_v_str2_hi)) : int(v_str2_hoist);

        typename TileOps::template Tile<ElemT, TQ, TD> Qreg;
        if (!align_Q && is_last_q) {
            Qreg.load_rows(Q, q_ld, lim_rows_q);
        } else {
            Qreg.load(Q, q_ld);
        }

        for (int kb = kb_lo; kb < kb_hi; ++kb) {
            const bool is_last_k = (kb == p.qs__op_NK_aligned);

            using stile_t = typename TileOps::template Tile<float, TQ, TK>;
            stile_t Stile;
            Stile.clear();

            _Pragma("clang loop unroll(full)")
            for (short iq = 0; iq < TQ; ++iq) {
                _Pragma("clang loop unroll(full)")
                for (short ik = 0; ik < TK; ik += 2) {
                    // Keep forced inlining on WN=1 (v2: -3.9% / -1.2% on M5 Ultra);
                    // omit always_inline on WN=2 (v3 Cand A: +0.01% level on dk128_dv128_wn2).
                    #define QS_ATTN_QK_STEP_BODY {                                                   \
                        typename TileOps::template Tile<ElemT, 1, 1> Qtile;                         \
                        typename TileOps::template Tile<ElemT, 2, 1> Ktile;                         \
                        const int k_off = ik * kU * k_ld + id * kU;                                  \
                        Qtile.frag_at(0, 0) = Qreg.frag_at(iq, id);                                  \
                        if (!align_K && is_last_k) {                                                 \
                            Ktile.load_rows(K + k_off, k_ld, short(lim_rows_k - ik * kU));           \
                        } else {                                                                     \
                            Ktile.load(K + k_off, k_ld);                                             \
                        }                                                                            \
                        stile_t::NAXFrag_t::mma(                                                     \
                            Stile.frag_at(iq, ik),                                                   \
                            Stile.frag_at(iq, ik + 1),                                               \
                            Qtile.frag_at(0, 0),                                                     \
                            metal::false_type{},                                                     \
                            Ktile.frag_at(0, 0),                                                     \
                            Ktile.frag_at(1, 0),                                                     \
                            metal::true_type{});                                                     \
                    }
                    if constexpr (WN == 2) {
                        auto qk_step = [&](short id) __attribute__((always_inline)) QS_ATTN_QK_STEP_BODY;
                        _Pragma("clang loop unroll(full)")
                        for (short id = 0; id < TD; ++id) qk_step(id);
                    } else {
                        auto qk_step = [&](short id) __attribute__((always_inline)) QS_ATTN_QK_STEP_BODY;
                        #pragma clang loop unroll_count(4)
                        for (short id = 0; id < TD; ++id) qk_step(id);
                    }
                    #undef QS_ATTN_QK_STEP_BODY

                    if constexpr (WN == 2) {
                        constexpr short kEPF = stile_t::NAXFrag_t::kElemsPerFrag;
                        threadgroup float* slot = xchg + (row_group * WN + d_part) * (2 * kEPF * 32);
                        const threadgroup float* peer = xchg + (row_group * WN + (1 - d_part)) * (2 * kEPF * 32);
                        thread auto& s0 = Stile.frag_at(iq, ik);
                        thread auto& s1 = Stile.frag_at(iq, ik + 1);
                        const short base = short(simd_lane_id) * (2 * kEPF);
                        _Pragma("clang loop unroll(full)")
                        for (short i = 0; i < kEPF; ++i) {
                            slot[base + i] = s0[i];
                            slot[base + kEPF + i] = s1[i];
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        _Pragma("clang loop unroll(full)")
                        for (short i = 0; i < kEPF; ++i) {
                            s0[i] += peer[base + i];
                            s1[i] += peer[base + kEPF + i];
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }

            _Pragma("clang loop unroll(full)")
            for (short ii = 0; ii < stile_t::kElemsPerTile; ++ii) {
                Stile.elems()[ii] *= scale2;
            }

            if (!align_K && is_last_k) {
                const float neg_inf = TileOps::neg_inf();
                _Pragma("clang loop unroll(full)")
                for (short iq = 0; iq < TQ; ++iq) {
                    _Pragma("clang loop unroll(full)")
                    for (short ik = 0; ik < TK; ++ik) {
                        const short col_pos = ik * kU + sn;
                        thread auto& fg = Stile.frag_at(iq, ik);
                        _Pragma("clang loop unroll(full)")
                        for (short ii = 0; ii < stile_t::kFragThrRows; ++ii) {
                            _Pragma("clang loop unroll(full)")
                            for (short jj = 0; jj < stile_t::kFragThrCols; ++jj) {
                                const short loc = ii * stile_t::kFragThrCols + jj;
                                fg[loc] = ((col_pos + jj) < p.qs__op_kL_rem) ? fg[loc] : neg_inf;
                            }
                        }
                    }
                }
            }

            if ((do_causal && kb >= kb_min_causal) || has_window) {
                const int base_row = int(tid.x) * BQ + p.qs__op_qL_off + tm;
                const int base_col = kb * BK;
                _Pragma("clang loop unroll(full)")
                for (short iq = 0; iq < TQ; ++iq) {
                    _Pragma("clang loop unroll(full)")
                    for (short ik = 0; ik < TK; ++ik) {
                        thread auto& fg = Stile.frag_at(iq, ik);
                        _Pragma("clang loop unroll(full)")
                        for (short ii = 0; ii < stile_t::kFragThrRows; ++ii) {
                            _Pragma("clang loop unroll(full)")
                            for (short jj = 0; jj < stile_t::kFragThrCols; ++jj) {
                                const int r = base_row + iq * kU + ii * stile_t::kFragRowsJump + sm;
                                const int c = base_col + ik * kU + jj + sn;
                                const short loc = ii * stile_t::kFragThrCols + jj;
                                if (do_causal) {
                                    fg[loc] = ScoreHook::mask_score(fg[loc], r, c, eff_window);
                                } else if (has_window && c <= r - eff_window) {
                                    fg[loc] = TileOps::neg_inf();
                                }
                            }
                        }
                    }
                }
            }

            metal::vec<float, kRowsPT> new_max = max_score;
            metal::vec<float, kRowsPT> factor;

            _Pragma("clang loop unroll(full)")
            for (short iq = 0; iq < TQ; ++iq) {
                _Pragma("clang loop unroll(full)")
                for (short ii = 0; ii < stile_t::kFragThrRows; ++ii) {
                    const short loc0 = ii * stile_t::kFragThrCols;
                    float m = Stile.frag_at(iq, 0)[loc0];
                    _Pragma("clang loop unroll(full)")
                    for (short ik = 0; ik < TK; ++ik) {
                        _Pragma("clang loop unroll(full)")
                        for (short jj = 0; jj < stile_t::kFragThrCols; ++jj) {
                            m = metal::max(m, Stile.frag_at(iq, ik)[loc0 + jj]);
                        }
                    }
                    m = metal::max(m, simd_shuffle_xor(m, ushort(1)));
                    m = metal::max(m, simd_shuffle_xor(m, ushort(8)));
                    const short r = iq * stile_t::kFragThrRows + ii;
                    new_max[r] = metal::max(new_max[r], m);
                }
            }

            Stile.template row_bin_op<Exp2SubOpT>(new_max);

            _Pragma("clang loop unroll(full)")
            for (short i = 0; i < kRowsPT; ++i) {
                if (new_max[i] <= -1e30f) {
                    factor[i] = 1.0f;
                } else {
                    factor[i] = metal::fast::exp2(max_score[i] - new_max[i]);
                    max_score[i] = new_max[i];
                }
                sum_score[i] = sum_score[i] * factor[i];
            }

            Stile.template row_reduce<SumOpT>(sum_score);
            Otile.template row_bin_op<MulOpT>(factor);

            simdgroup_barrier(mem_flags::mem_none);

            _Pragma("clang loop unroll(full)")
            for (short iq = 0; iq < TQ; ++iq) {
                _Pragma("clang loop unroll(full)")
                for (short id = 0; id < TDV; id += 2) {
                    if constexpr (DV == 128 && WN == 1) {
                        if (id == 4) threadgroup_barrier(mem_flags::mem_none);
                    }
                    _Pragma("clang loop unroll(full)")
                    for (short ik = 0; ik < TK; ++ik) {
                        typename TileOps::template Tile<ElemT, 1, 2> Vtile;
                        const int v_off = ik * kU * v_ld + id * kU;
                        if (!align_K && is_last_k) {
                            Vtile.load_rows(V + v_off, v_ld, short(lim_rows_k - ik * kU));
                        } else {
                            Vtile.load(V + v_off, v_ld);
                        }
                        otile_t::NAXFrag_t::mma(
                            Otile.frag_at(iq, id),
                            Otile.frag_at(iq, id + 1),
                            Stile.frag_at(iq, ik),
                            metal::false_type{},
                            Vtile.frag_at(0, 0),
                            Vtile.frag_at(0, 1),
                            metal::false_type{});
                    }
                }
            }

            K += BK * k_ld;
            V += BK * v_ld;
        }

        threadgroup_barrier(mem_flags::mem_none);

        const device ElemT* Q_full_row0 = Q - d_part * (DK / WN);
        const int k_pass_start = kb_lo * BK;
        const int k_pass_end = (kb_hi > p.qs__op_NK_aligned && !align_K)
            ? (p.qs__op_NK_aligned * BK + p.qs__op_kL_rem)
            : (kb_hi * BK);
        auto row_any_visible = [&](short r_local) __attribute__((always_inline)) -> bool {
            const bool q_ok = align_Q || !is_last_q || (r_local < lim_rows_q);
            if (!q_ok) return false;
            const int q_pos = int(tid.x) * BQ + tm + int(r_local) + p.qs__op_qL_off;
            const int vis_hi = (do_causal && q_pos + 1 < k_pass_end) ? (q_pos + 1) : k_pass_end;
            const int vis_lo = (has_window && q_pos - eff_window + 1 > k_pass_start) ? (q_pos - eff_window + 1) : k_pass_start;
            return vis_lo < vis_hi;
        };

        if (!last_pass) {
            Otile.store(state_out + srow0 * kSW + d_part * (DV / WN), kSW);
            if (sn == 0 && d_part == 0) {
                _Pragma("clang loop unroll(full)")
                for (short i = 0; i < kRowsPT; ++i) {
                    const short r_local = sm + i * otile_t::kFragRowsJump;
                    const int64_t r = srow0 + r_local;
                    const bool vis = row_any_visible(r_local);
                    const device ElemT* q_row_ptr = vis ? (Q_full_row0 + int64_t(r_local) * q_ld) : Q_full_row0;
                    const ::qs_hooks::QsSplitAttnRule::MlPair ml =
                        ::qs_hooks::QsSplitAttnRule::canonical_ml_qrow(
                            ::qs_hooks::QsSplitAttnRule::reduced_ml(max_score[i], sum_score[i]),
                            vis, q_row_ptr, DK);
                    state_out[r * kSW + DV] = ml.m;
                    state_out[r * kSW + DV + 1] = ml.l;
                }
            }
            return;
        }

        metal::vec<float, kRowsPT> rcp;
        _Pragma("clang loop unroll(full)")
        for (short i = 0; i < kRowsPT; ++i) {
            const short r_local = sm + i * otile_t::kFragRowsJump;
            const bool vis = row_any_visible(r_local);
            const device ElemT* q_row_ptr = vis ? (Q_full_row0 + int64_t(r_local) * q_ld) : Q_full_row0;
            rcp[i] = ::qs_hooks::QsSplitAttnRule::finish_rcp_qrow(
                ::qs_hooks::QsSplitAttnRule::reduced_ml(max_score[i], sum_score[i]),
                vis, q_row_ptr, DK);
        }
        Otile.template row_bin_op<MulOpT>(rcp);

        const int o_ld_out = kUseLazyGrouped ? int(TileOps::unpack_i64(p.qs__op_o_str2_lo, p.qs__op_o_str2_hi)) : int(o_str2_hoist);
        O += tm * o_ld_out;
        if (!align_Q && is_last_q) {
            if (lim_rows_q <= 0) return;
            Otile.store_rows(O, o_ld_out, lim_rows_q);
        } else {
            Otile.store(O, o_ld_out);
        }
    }
#endif

    // Overload for WN=1 (0 B static threadgroup memory, `.minimal` profile).
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        run_impl<Binding>(b, p, nullptr QS_METAL_MIN_PASS_ATTRS);
#else
        (void)b;
        (void)p;
#endif
    }

    // Overload for WN=2 with `.minimal_u16` (8,192 B static threadgroup memory; DK > 128).
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_U16_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        run_impl<Binding>(b, p, smem_raw QS_METAL_MIN_U16_PASS_ATTRS);
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    // Metal overload for WN=2 with `.minimal` (8,192 B SMEM; dk128_dv128_wn2 kept byte-identical to v3).
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
        run_impl<Binding>(b, p, smem_raw QS_METAL_MIN_PASS_ATTRS);
    }
#endif
};

} // namespace qs_cores

#endif // TNX_ATTN_DENSE_NAX_CORE_QKH_HPP
