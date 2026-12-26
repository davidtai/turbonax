// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2024-2026 Apple Inc.
// Adapted from Apple MLX steel/attn/kernels/steel_attention_nax.h (MIT, see LICENSE-MIT and NOTICE)
// via oMLX (https://github.com/jundot/omlx, Apache-2.0) and `src/attention/nax_attention_256q8_entry.metal`.
// Composable Apple Metal 4.0 NAX 256-Q8 SDPA KGDAG core (`DK=DV=256`, `WM=4`, `WN=2`, `QT=int8`, `T in {bf16, f16}`).
// Static threadgroup SRAM: 16,384 B at WM=4, WN=2.
// Assembled after `qs_kernel.h`, `attn_tiles.qkh.hpp`, and `attn_score_hooks.qkh.hpp` by `turbonax-fusion-gen`.

#ifndef TNX_ATTN_DENSE_NAX_256Q8_CORE_QKH_HPP
#define TNX_ATTN_DENSE_NAX_256Q8_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

constant bool tnx_fc_256q8_do_causal  [[function_constant(0)]];
constant bool tnx_fc_256q8_has_sinks  [[function_constant(1)]];
constant bool tnx_fc_256q8_first_pass [[function_constant(2)]];
constant bool tnx_fc_256q8_last_pass  [[function_constant(3)]];
constant bool tnx_fc_256q8_align_q    [[function_constant(4)]];
constant bool tnx_fc_256q8_align_k    [[function_constant(5)]];
constant bool tnx_fc_256q8_has_window [[function_constant(6)]];
#endif

namespace qs_hooks {

template <int WM_VAL, bool IS_F16>
struct AttnDenseNax256Q8LoaderBase {
    QS_STATIC_CONSTEXPR int kDK = 256;
    QS_STATIC_CONSTEXPR int kDV = 256;
    QS_STATIC_CONSTEXPR int kWM = WM_VAL;
    QS_STATIC_CONSTEXPR int kWN = 2;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(qs_i8 x, QS_CONST_REF(CtxT) ctx) {
        (void)x;
        return ctx.qs__op_qi[(size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    using ElemT = metal::conditional_t<IS_F16, half, bfloat>;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* qi_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device int8_t*>(b.qs__op_qi);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* ki_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device int8_t*>(b.qs__op_ki);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* qs_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_qs);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* ks_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_ks);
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
#define TNX_ATTN_256Q8_METAL_METHODS(WMV, F16V) \
    using ElemT = typename AttnDenseNax256Q8LoaderBase<(WMV), (F16V)>::ElemT; \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE const device int8_t* qi_ptr(QS_CONST_REF(Bindings) b) { \
        return AttnDenseNax256Q8LoaderBase<(WMV), (F16V)>::qi_ptr(b); \
    } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE const device int8_t* ki_ptr(QS_CONST_REF(Bindings) b) { \
        return AttnDenseNax256Q8LoaderBase<(WMV), (F16V)>::ki_ptr(b); \
    } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE const device float* qs_ptr(QS_CONST_REF(Bindings) b) { \
        return AttnDenseNax256Q8LoaderBase<(WMV), (F16V)>::qs_ptr(b); \
    } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE const device float* ks_ptr(QS_CONST_REF(Bindings) b) { \
        return AttnDenseNax256Q8LoaderBase<(WMV), (F16V)>::ks_ptr(b); \
    } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE const device ElemT* v_ptr(QS_CONST_REF(Bindings) b) { \
        return AttnDenseNax256Q8LoaderBase<(WMV), (F16V)>::v_ptr(b); \
    } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE const device ElemT* sinks_ptr(QS_CONST_REF(Bindings) b) { \
        return AttnDenseNax256Q8LoaderBase<(WMV), (F16V)>::sinks_ptr(b); \
    } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE const device float* state_in_ptr(QS_CONST_REF(Bindings) b) { \
        return AttnDenseNax256Q8LoaderBase<(WMV), (F16V)>::state_in_ptr(b); \
    }
#else
#define TNX_ATTN_256Q8_METAL_METHODS(WMV, F16V)
#endif

#define TNX_DEFINE_ATTN_256Q8_LOADER(NAME, WMV, F16V) \
struct NAME { \
    QS_STATIC_CONSTEXPR int kDK = 256; \
    QS_STATIC_CONSTEXPR int kDV = 256; \
    QS_STATIC_CONSTEXPR int kWM = (WMV); \
    QS_STATIC_CONSTEXPR int kWN = 2; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(qs_i8 x, QS_CONST_REF(CtxT) ctx) { \
        return AttnDenseNax256Q8LoaderBase<(WMV), (F16V)>::apply(x, ctx); \
    } \
    TNX_ATTN_256Q8_METAL_METHODS(WMV, F16V) \
};

TNX_DEFINE_ATTN_256Q8_LOADER(AttnDenseNax256Q8Wm4Bf16Loader, 4, false)
TNX_DEFINE_ATTN_256Q8_LOADER(AttnDenseNax256Q8Wm4F16Loader, 4, true)
#undef TNX_DEFINE_ATTN_256Q8_LOADER
#undef TNX_ATTN_256Q8_METAL_METHODS

struct AttnDenseNax256Q8Bf16Store {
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

struct AttnDenseNax256Q8F16Store {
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

/// Single composable NAX 256-Q8 SDPA core (`q8_qk_bf16_v`, `DK=DV=256`, `WN=2`).
/// `Binding::in_t` = `QsChain<AttnNaxTileI8Prologue, AttnDenseNax256Q8Wm{4,2}Loader, CausalWindowScoreI8Hook>`.
/// Grid: `(NQ, H, B)`, TG: `(32 * WM * 2, 1, 1)` (`256` at `WM=4`, `128` at `WM=2`).
struct AttnDenseNax256Q8Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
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

        static_assert(DK == 256 && DV == 256 && WN == 2, "AttnDenseNax256Q8Core requires DK=DV=256, WN=2");
        static_assert(WM * 2 * 16 * 32 * sizeof(float) <= 16384u, "AttnDenseNax256Q8Core static SMEM exceeds 16 KiB");

        const uint simd_group_id = QS_HW_WARP_ID();
        const uint simd_lane_id = QS_HW_LANE_ID();
        const uint3 tid = qs_tgid3;

        const bool do_causal  = is_function_constant_defined(tnx_fc_256q8_do_causal)  ? tnx_fc_256q8_do_causal  : ((p.qs__op_flags & 1u) != 0u);
        const bool has_sinks  = is_function_constant_defined(tnx_fc_256q8_has_sinks)  ? tnx_fc_256q8_has_sinks  : ((p.qs__op_flags & 2u) != 0u);
        const bool first_pass = is_function_constant_defined(tnx_fc_256q8_first_pass) ? tnx_fc_256q8_first_pass : ((p.qs__op_flags & 4u) != 0u);
        const bool last_pass  = is_function_constant_defined(tnx_fc_256q8_last_pass)  ? tnx_fc_256q8_last_pass  : ((p.qs__op_flags & 8u) != 0u);
        const bool align_Q    = is_function_constant_defined(tnx_fc_256q8_align_q)    ? tnx_fc_256q8_align_q    : ((p.qs__op_flags & 16u) != 0u);
        const bool align_K    = is_function_constant_defined(tnx_fc_256q8_align_k)    ? tnx_fc_256q8_align_k    : ((p.qs__op_flags & 32u) != 0u);
        const bool has_window = is_function_constant_defined(tnx_fc_256q8_has_window) ? tnx_fc_256q8_has_window : (p.qs__op_window > 0);
        const int eff_window  = has_window ? p.qs__op_window : 0;

        const int64_t v_str0 = TileOps::unpack_i64(p.qs__op_v_str0_lo, p.qs__op_v_str0_hi);
        const int64_t v_str1 = TileOps::unpack_i64(p.qs__op_v_str1_lo, p.qs__op_v_str1_hi);
        const int64_t v_str2 = TileOps::unpack_i64(p.qs__op_v_str2_lo, p.qs__op_v_str2_hi);
        const int64_t o_str0 = TileOps::unpack_i64(p.qs__op_o_str0_lo, p.qs__op_o_str0_hi);
        const int64_t o_str1 = TileOps::unpack_i64(p.qs__op_o_str1_lo, p.qs__op_o_str1_hi);
        const int64_t o_str2 = TileOps::unpack_i64(p.qs__op_o_str2_lo, p.qs__op_o_str2_hi);

        const ulong3 tidl{tid.x, tid.y, tid.z};
        const ulong kv_head_idx = ulong(int(tid.y) / p.qs__op_gqa_factor);
        const device ElemT* V = Loader::v_ptr(b) + tidl.z * v_str0 + kv_head_idx * v_str1;
        const device ElemT* sinks = Loader::sinks_ptr(b);
        const device float* state_in = Loader::state_in_ptr(b);
        device ElemT* O = Store::out_ptr(b) + tidl.z * o_str0 + tidl.y * o_str1 + tidl.x * BQ * o_str2;
        device float* state_out = Store::state_out_ptr(b);
        threadgroup float* xchg = reinterpret_cast<threadgroup float*>(smem_raw);

        const float scale2 = p.qs__op_scale * QS_LOG2E_F;

        using otile_t = typename TileOps::template Tile<float, TQ, TDV>;
        otile_t Otile;
        Otile.clear();

        const short row_group = short(simd_group_id / WN);
        const short d_part = short(simd_group_id % WN);
        const short tm = kU * TQ * row_group;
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
        V += int64_t(kb_lo) * BK * v_str2;

        const int q_ld = DK;
        const int k_ld = DK;
        const int v_ld = int(v_str2);

        const device int8_t* Qp = Loader::qi_ptr(b) +
            ((int64_t(tid.z) * p.qs__op_H + tid.y) * p.qs__op_qL + int64_t(tid.x) * BQ + tm) * DK + d_part * (DK / WN);
        const device int8_t* Kp = Loader::ki_ptr(b) +
            ((int64_t(tid.z) * (p.qs__op_H / p.qs__op_gqa_factor) + int64_t(kv_head_idx)) * p.qs__op_kL + int64_t(kb_lo) * BK) * DK + d_part * (DK / WN);
        const device float* q_scale = Loader::qs_ptr(b);
        const device float* k_scale = Loader::ks_ptr(b);
        const int64_t ks_row = (int64_t(tid.z) * (p.qs__op_H / p.qs__op_gqa_factor) + int64_t(kv_head_idx)) * p.qs__op_NK;
        const float q_s = q_scale[(int64_t(tid.z) * p.qs__op_H + tid.y) * p.qs__op_NQ + tid.x];

        typename TileOps::template Tile<int8_t, TQ, TD> Qreg;
        if (!align_Q && is_last_q) {
            Qreg.load_rows(Qp, q_ld, lim_rows_q);
        } else {
            Qreg.load(Qp, q_ld);
        }

        for (int kb = kb_lo; kb < kb_hi; ++kb) {
            const bool is_last_k = (kb == p.qs__op_NK_aligned);

            using stile_t = typename TileOps::template Tile<float, TQ, TK>;
            stile_t Stile;
            Stile.clear();
            typename TileOps::template Tile<int, TQ, TK> Si;
            Si.clear();
            const float qk_s = q_s * k_scale[ks_row + kb];

            _Pragma("clang loop unroll(full)")
            for (short iq = 0; iq < TQ; ++iq) {
                _Pragma("clang loop unroll(full)")
                for (short ik = 0; ik < TK; ik += 2) {
                    _Pragma("clang loop unroll(full)")
                    for (short id = 0; id < TD; ++id) {
                        typename TileOps::template Tile<int8_t, 1, 1> Qtile;
                        typename TileOps::template Tile<int8_t, 2, 1> Ktile;
                        const int k_off = ik * kU * k_ld + id * kU;
                        Qtile.frag_at(0, 0) = Qreg.frag_at(iq, id);
                        if (!align_K && is_last_k) {
                            Ktile.load_rows(Kp + k_off, k_ld, short(lim_rows_k - ik * kU));
                        } else {
                            Ktile.load(Kp + k_off, k_ld);
                        }
                        stile_t::NAXFrag_t::mma(
                            Si.frag_at(iq, ik),
                            Si.frag_at(iq, ik + 1),
                            Qtile.frag_at(0, 0),
                            metal::false_type{},
                            Ktile.frag_at(0, 0),
                            Ktile.frag_at(1, 0),
                            metal::true_type{});
                    }

                    constexpr short kEPF = stile_t::NAXFrag_t::kElemsPerFrag;
                    _Pragma("clang loop unroll(full)")
                    for (short i = 0; i < kEPF; ++i) {
                        Stile.frag_at(iq, ik)[i] = float(Si.frag_at(iq, ik)[i]) * qk_s;
                        Stile.frag_at(iq, ik + 1)[i] = float(Si.frag_at(iq, ik + 1)[i]) * qk_s;
                    }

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

            Kp += BK * k_ld;
            V += BK * v_ld;
        }

        threadgroup_barrier(mem_flags::mem_none);

        if (!last_pass) {
            Otile.store(state_out + srow0 * kSW + d_part * (DV / WN), kSW);
            if (sn == 0 && d_part == 0) {
                _Pragma("clang loop unroll(full)")
                for (short i = 0; i < kRowsPT; ++i) {
                    const int64_t r = srow0 + sm + i * otile_t::kFragRowsJump;
                    state_out[r * kSW + DV] = max_score[i];
                    state_out[r * kSW + DV + 1] = sum_score[i];
                }
            }
            return;
        }

        metal::vec<float, kRowsPT> rcp;
        _Pragma("clang loop unroll(full)")
        for (short i = 0; i < kRowsPT; ++i) {
            rcp[i] = (sum_score[i] > 0.0f) ? (1.0f / sum_score[i]) : 0.0f;
        }
        Otile.template row_bin_op<MulOpT>(rcp);

        O += tm * int(o_str2);
        if (!align_Q && is_last_q) {
            if (lim_rows_q <= 0) return;
            Otile.store_rows(O, int(o_str2), lim_rows_q);
        } else {
            Otile.store(O, int(o_str2));
        }
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // TNX_ATTN_DENSE_NAX_256Q8_CORE_QKH_HPP
