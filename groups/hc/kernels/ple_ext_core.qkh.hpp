// SPDX-License-Identifier: Apache-2.0
// Extended PLE loaders and Layer-2 core (`turbonax_hc`) for the 12 shipped-caller
// extended modes (`plugins/qwen4_hint8/src/mtp.zig`):
//   - Mode 2 out-only / row-map / fork-tree loaders for `PleDilatedConvAddCore` (6 graphs).
//   - Mode 6 batched conv-state commit & path-pack `PleCommitBatchCore` (6 graphs).
//
// Function constants (`tnx_fc_ple_*`, slots 3..6) are declared ONLY in this header so
// the 5 served fixed-shape PLE graphs (`hc/ple_core.qkh.hpp`) never see any function
// constant declarations and keep byte-identical AIR.

#ifndef TURBONAX_HC_PLE_EXT_CORE_QKH_HPP
#define TURBONAX_HC_PLE_EXT_CORE_QKH_HPP

#include "hc/ple_core.qkh.hpp"

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
constant int tnx_fc_ple_c_tot     [[function_constant(3)]];
constant int tnx_fc_ple_state_len [[function_constant(4)]];
constant int tnx_fc_ple_k_size    [[function_constant(5)]];
constant int tnx_fc_ple_dilation  [[function_constant(6)]];
#endif

namespace qs_hooks {

// ── DilatedConv Mode 2 Extended Loaders (6 shipped: out-only/row-map/fork) ──

template <bool kPrev, bool kMap, bool kFork>
struct PleC2ExtLoaderImpl {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kDynamicShapes = true;
    QS_STATIC_CONSTEXPR qs_u32 kFixedK = 0u;
    QS_STATIC_CONSTEXPR bool kHasPrev = kPrev;
    QS_STATIC_CONSTEXPR bool kRowMap = kMap;
    QS_STATIC_CONSTEXPR bool kSkipNewState = true;
    QS_STATIC_CONSTEXPR bool kForkTree = kFork;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_gvn[(size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE qs_u32 c_tot() { return qs_u32(tnx_fc_ple_c_tot); }
    static QS_DEVICE QS_FORCEINLINE qs_u32 state_len() { return qs_u32(tnx_fc_ple_state_len); }
    static QS_DEVICE QS_FORCEINLINE qs_u32 k_size() { return qs_u32(tnx_fc_ple_k_size); }
    static QS_DEVICE QS_FORCEINLINE qs_u32 dilation() { return qs_u32(tnx_fc_ple_dilation); }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> loadPrev(QS_CONST_REF(Bindings) b, size_t off) {
        if constexpr (kPrev) {
            return *(const device metal::vec<bfloat, 4>*)(b.qs__op_prev_state + off);
        } else {
            (void)b;
            (void)off;
            return metal::vec<bfloat, 4>(bfloat(0.0f));
        }
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_u32 mapRow(QS_CONST_REF(Bindings) b, qs_u32 b_idx) {
        if constexpr (kMap) {
            return qs_u32(b.qs__op_row_map[b_idx]);
        } else {
            (void)b;
            return b_idx;
        }
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_u32 forkBaseT(QS_CONST_REF(Bindings) b, qs_u32 b_idx, qs_u32 t) {
        if constexpr (kFork) {
            const int rm = int(b.qs__op_lane_modes[b_idx]);
            const int lane_mode = (rm == 1 || rm == 2) ? rm : 0;
            return (t == 0u) ? 0u : ((t == 1u) ? 1u : ((t == 2u) ? ((lane_mode == 2) ? 1u : 2u) : ((lane_mode == 0) ? 3u : 1u)));
        } else {
            (void)b;
            (void)b_idx;
            return t;
        }
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> loadTap(
        QS_CONST_REF(Bindings) b,
        qs_u32 b_idx,
        qs_u32 s_row,
        qs_u32 s_len,
        qs_u32 c_tot_v,
        qs_u32 state_len_v,
        qs_u32 k_size_v,
        qs_u32 dilation_v,
        qs_u32 c0,
        qs_u32 t,
        qs_u32 dr,
        qs_u32 k
    ) {
        if constexpr (kFork) {
            if (k == k_size_v - 1u) {
                return *(const device metal::vec<bfloat, 4>*)(b.qs__op_gvn + ((size_t)b_idx * (size_t)s_len + (size_t)t) * (size_t)c_tot_v + (size_t)c0);
            }
        }
        const qs_u32 base_t = kFork ? dr : t;
        const qs_u32 idx = base_t + k * dilation_v;
        if (idx < state_len_v) {
            return loadPrev(b, ((size_t)s_row * (size_t)state_len_v + (size_t)idx) * (size_t)c_tot_v + (size_t)c0);
        }
        const qs_u32 g_t = idx - state_len_v;
        return *(const device metal::vec<bfloat, 4>*)(b.qs__op_gvn + ((size_t)b_idx * (size_t)s_len + (size_t)g_t) * (size_t)c_tot_v + (size_t)c0);
    }
#endif
};

struct PleC2NoPrevNoMapLinLoader { using Impl = PleC2ExtLoaderImpl<false, false, false>; };
struct PleC2PrevNoMapLinLoader { using Impl = PleC2ExtLoaderImpl<true, false, false>; };
struct PleC2PrevMapLinLoader { using Impl = PleC2ExtLoaderImpl<true, true, false>; };
struct PleC2NoPrevNoMapForkLoader { using Impl = PleC2ExtLoaderImpl<false, false, true>; };
struct PleC2PrevNoMapForkLoader { using Impl = PleC2ExtLoaderImpl<true, false, true>; };
struct PleC2PrevMapForkLoader { using Impl = PleC2ExtLoaderImpl<true, true, true>; };

// ── CommitBatch Mode 6 Loaders (6 shipped: np_nm/p_nm/p_m x lin/pack) ────────

template <bool kPrev, bool kMap, bool kPack>
struct PleC6LoaderImpl {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kHasPrev = kPrev;
    QS_STATIC_CONSTEXPR bool kRowMap = kMap;
    QS_STATIC_CONSTEXPR bool kPathPack = kPack;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_gvn[(size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> loadPrev(QS_CONST_REF(Bindings) b, size_t off) {
        if constexpr (kPrev) {
            return *(const device metal::vec<bfloat, 4>*)(b.qs__op_prev_conv + off);
        } else {
            (void)b;
            (void)off;
            return metal::vec<bfloat, 4>(bfloat(0.0f));
        }
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_u32 mapRow(QS_CONST_REF(Bindings) b, qs_u32 b_idx) {
        if constexpr (kMap) {
            return qs_u32(b.qs__op_row_map[b_idx]);
        } else {
            (void)b;
            return b_idx;
        }
    }
#endif
};

struct PleC6NoPrevNoMapLinLoader { using Impl = PleC6LoaderImpl<false, false, false>; };
struct PleC6PrevNoMapLinLoader { using Impl = PleC6LoaderImpl<true, false, false>; };
struct PleC6PrevMapLinLoader { using Impl = PleC6LoaderImpl<true, true, false>; };
struct PleC6NoPrevNoMapPackLoader { using Impl = PleC6LoaderImpl<false, false, true>; };
struct PleC6PrevNoMapPackLoader { using Impl = PleC6LoaderImpl<true, false, true>; };
struct PleC6PrevMapPackLoader { using Impl = PleC6LoaderImpl<true, true, true>; };

} // namespace qs_hooks

namespace qs_cores {

// ── PleCommitBatchCore (`PLE_MODE == 6`, batched conv-state commit) ──────────

struct PleCommitBatchCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 0u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        typedef typename qs_ple_unwrap<typename Binding::in_t>::type Loader;

        const qs_u32 c_tot = qs_u32(tnx_fc_ple_c_tot);
        const qs_u32 state_len = qs_u32(tnx_fc_ple_state_len);
        const qs_u32 tid = QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID();
        const qs_u32 c0 = (QS_BLOCK_IDX_X() * 256u + tid) * 4u;
        if (c0 >= c_tot) return;

        const qs_u32 t = QS_BLOCK_IDX_Y();
        if (t >= state_len) return;
        const qs_u32 b_idx = QS_BLOCK_IDX_Z();
        const qs_u32 s_row = Loader::mapRow(b, b_idx);
        const int w_len = int(p.qs__op_w_len);

        int L_safe = 0;
        int pack = 0;
        (void)pack;
        if constexpr (Loader::kPathPack) {
            pack = int(b.qs__op_path_lens[b_idx]);
            const int raw_l = int(uint(pack) & 7u);
            const int lim_l = (w_len < 4) ? w_len : 4;
            L_safe = (raw_l < 0) ? 0 : ((raw_l > lim_l) ? lim_l : raw_l);
        } else {
            const int raw_l = int(b.qs__op_path_lens[b_idx]);
            L_safe = (raw_l < 0) ? 0 : ((raw_l > w_len) ? w_len : raw_l);
        }
        const int src_idx = L_safe + int(t);
        vec<bfloat, 4> sv;
        if (src_idx < int(state_len)) {
            sv = Loader::loadPrev(b, ((size_t)s_row * (size_t)state_len + (size_t)src_idx) * (size_t)c_tot + (size_t)c0);
        } else {
            int g_t = src_idx - int(state_len);
            if constexpr (Loader::kPathPack) {
                const int raw_g = int((uint(pack) >> (4u + 2u * uint(src_idx - int(state_len)))) & 3u);
                const int max_g = w_len - 1;
                g_t = (raw_g < max_g) ? raw_g : max_g;
            }
            sv = *(const device vec<bfloat, 4>*)(b.qs__op_gvn + ((size_t)b_idx * (size_t)w_len + (size_t)g_t) * (size_t)c_tot + (size_t)c0);
        }
        *(device vec<bfloat, 4>*)(b.qs__op_next_conv + ((size_t)s_row * (size_t)state_len + (size_t)t) * (size_t)c_tot + (size_t)c0) = sv;
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // TURBONAX_HC_PLE_EXT_CORE_QKH_HPP
