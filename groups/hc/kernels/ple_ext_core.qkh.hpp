// SPDX-License-Identifier: Apache-2.0
// Extended PLE loaders and Layer-2 cores (`turbonax_hc`) for the 17 caller-backed
// extended modes (`plugins/qwen4_hint8/src/{ple,mtp}.zig`):
//   - Mode 1 unjoined & Mode 3 V2 loaders/stores for `PleGateNormJoinedCore` (3 graphs).
//   - Mode 2 out-only / row-map / fork-tree loaders for `PleDilatedConvAddCore` (6 graphs).
//   - Mode 4 standalone sliding-window V2 conv `PleDilatedConvV2Core`, K_SIZE in 2..4 (2 graphs).
//   - Mode 6 batched conv-state commit & path-pack `PleCommitBatchCore` (6 graphs).
//
// Function constants (`tnx_fc_ple_*`, slots 0..6) are declared ONLY in this header so
// the 5 served fixed-shape PLE graphs (`hc/ple_core.qkh.hpp`) never see any function
// constant declarations and keep byte-identical AIR.

#ifndef TURBONAX_HC_PLE_EXT_CORE_QKH_HPP
#define TURBONAX_HC_PLE_EXT_CORE_QKH_HPP

#include "hc/ple_core.qkh.hpp"

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
constant int  tnx_fc_ple_hc        [[function_constant(0)]];
constant int  tnx_fc_ple_hidden    [[function_constant(1)]];
constant uint tnx_fc_ple_eps_bits  [[function_constant(2)]];
constant int  tnx_fc_ple_c_tot     [[function_constant(3)]];
constant int  tnx_fc_ple_state_len [[function_constant(4)]];
constant int  tnx_fc_ple_k_size    [[function_constant(5)]];
constant int  tnx_fc_ple_dilation  [[function_constant(6)]];
#endif

namespace qs_hooks {

// ── GateNorm Extended Loaders & V2 Store (Mode 1 unjoined, Mode 3 V2) ────────

template <bool kJoined, bool kWrite>
struct PleGateNormExtLoaderImpl {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kDynamicShapes = true;
    QS_STATIC_CONSTEXPR bool kHasJoined = kJoined;
    QS_STATIC_CONSTEXPR bool kHasWrite = kWrite;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_stream_in[(size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE qs_u32 hc() { return qs_u32(tnx_fc_ple_hc); }
    static QS_DEVICE QS_FORCEINLINE qs_u32 hidden() { return qs_u32(tnx_fc_ple_hidden); }
    static QS_DEVICE QS_FORCEINLINE uint eps_bits() { return tnx_fc_ple_eps_bits; }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device qs_bf16* keyBase(QS_CONST_REF(Bindings) b) {
        if constexpr (kJoined) {
            return b.qs__op_j_out;
        } else {
            return b.qs__op_key_in;
        }
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device qs_bf16* valBase(QS_CONST_REF(Bindings) b) {
        if constexpr (kJoined) {
            return b.qs__op_j_out;
        } else {
            return b.qs__op_val_in;
        }
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadPrevInj(QS_CONST_REF(Bindings) b, size_t idx) {
        if constexpr (kWrite) {
            return qs_bf16_to_f32(b.qs__op_prev_inj[idx]);
        } else {
            (void)b;
            (void)idx;
            return 0.0f;
        }
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> applyWrite(QS_CONST_REF(Bindings) b, size_t po_off, metal::vec<bfloat, 4> s, float pinj_s) {
        if constexpr (kWrite) {
            const metal::vec<bfloat, 4> po = *(const device metal::vec<bfloat, 4>*)(b.qs__op_prev_out + po_off);
            return metal::vec<bfloat, 4>(metal::fma(float4(po), float4(pinj_s), float4(s)));
        } else {
            (void)b;
            (void)po_off;
            (void)pinj_s;
            return s;
        }
    }
#endif
};

struct PleGnSepC1Loader { using Impl = PleGateNormExtLoaderImpl<false, false>; };
struct PleGnV2NoWriteC1Loader { using Impl = PleGateNormExtLoaderImpl<true, false>; };
struct PleGnV2WriteC1Loader { using Impl = PleGateNormExtLoaderImpl<true, true>; };

struct PleGateNormV2Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeGvPair(
        QS_CONST_REF(Bindings) b,
        size_t stream_off,
        size_t k_loc,
        metal::vec<bfloat, 4> gv0,
        metal::vec<bfloat, 4> gv1,
        const thread float4& qf0,
        const thread float4& qf1
    ) {
        metal::vec<bfloat, 4> sgv0, sgv1;
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
            sgv0[r] = bfloat(qf0[r] + float(gv0[r]));
            sgv1[r] = bfloat(qf1[r] + float(gv1[r]));
        }
        *(device metal::vec<bfloat, 4>*)(b.qs__op_stream_gv + stream_off + k_loc) = sgv0;
        *(device metal::vec<bfloat, 4>*)(b.qs__op_stream_gv + stream_off + k_loc + 4ul) = sgv1;
    }
#endif
};

// ── DilatedConv Mode 2 Extended Loaders (6 served: out-only/row-map/fork) ────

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

// ── DilatedConv Mode 4 V2 Loaders (2 served: np/p, K_SIZE in 2..4) ───────────

template <bool kPrev>
struct PleC4LoaderImpl {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kHasPrev = kPrev;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_gvn[(size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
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
#endif
};

struct PleC4NoPrevK4Loader { using Impl = PleC4LoaderImpl<false>; };
struct PleC4PrevK4Loader { using Impl = PleC4LoaderImpl<true>; };

// ── CommitBatch Mode 6 Loaders (6 served: np_nm/p_nm/p_m x lin/pack) ─────────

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

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
struct PleConvWRegK4 {
    float4 w0 = float4(0.0f);
    float4 w1 = float4(0.0f);
    float4 w2 = float4(0.0f);
    float4 w3 = float4(0.0f);

    template <typename Bindings>
    QS_DEVICE QS_FORCEINLINE void preload(QS_CONST_REF(Bindings) b, qs_u32 c0, qs_u32 k_size) {
        const device bfloat* cw = reinterpret_cast<const device bfloat*>(b.qs__op_conv_w);
        const device bfloat* p0 = cw + ((size_t)c0 + 0ul) * (size_t)k_size;
        const device bfloat* p1 = cw + ((size_t)c0 + 1ul) * (size_t)k_size;
        const device bfloat* p2 = cw + ((size_t)c0 + 2ul) * (size_t)k_size;
        const device bfloat* p3 = cw + ((size_t)c0 + 3ul) * (size_t)k_size;
#pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            if (qs_u32(k) < k_size) {
                w0[k] = float(p0[k]);
                w1[k] = float(p1[k]);
                w2[k] = float(p2[k]);
                w3[k] = float(p3[k]);
            }
        }
    }

    QS_DEVICE QS_FORCEINLINE float4 tap(int k) const {
        return float4(w0[k], w1[k], w2[k], w3[k]);
    }
};

struct PleSlideWinK4 {
    metal::vec<bfloat, 4> w0 = metal::vec<bfloat, 4>(bfloat(0.0f));
    metal::vec<bfloat, 4> w1 = metal::vec<bfloat, 4>(bfloat(0.0f));
    metal::vec<bfloat, 4> w2 = metal::vec<bfloat, 4>(bfloat(0.0f));

    QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> get(int idx) const {
        if (idx == 0) return w0;
        if (idx == 1) return w1;
        return w2;
    }

    QS_DEVICE QS_FORCEINLINE void set(int idx, metal::vec<bfloat, 4> val) {
        if (idx == 0) w0 = val;
        else if (idx == 1) w1 = val;
        else w2 = val;
    }

    QS_DEVICE QS_FORCEINLINE void shift(qs_u32 k_size, metal::vec<bfloat, 4> cur) {
#pragma clang loop unroll(full)
        for (int k = 0; k < 3; ++k) {
            if (qs_u32(k) + 2u < k_size) {
                set(k, get(k + 1));
            } else if (qs_u32(k) + 2u == k_size) {
                set(k, cur);
            }
        }
    }
};
#endif

// ── 4. PleDilatedConvV2Core (`PLE_MODE == 4`, K_SIZE in 2..4) ────────────────

struct PleDilatedConvV2Core {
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
        const qs_u32 k_size = qs_u32(tnx_fc_ple_k_size);
        const qs_u32 dilation = qs_u32(tnx_fc_ple_dilation);

        const qs_u32 tid = QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID();
        const qs_u32 c0 = (QS_BLOCK_IDX_X() * 256u + tid) * 4u;
        if (c0 >= c_tot) return;

        const qs_u32 gy = QS_BLOCK_IDX_Y();
        const qs_u32 d_rem = gy % dilation;
        const qs_u32 blk = gy / dilation;
        const qs_u32 t_start = blk * ((qs_u32)TNX_PLE_T_TILE * dilation) + d_rem;
        const qs_u32 b_idx = QS_BLOCK_IDX_Z();
        const qs_u32 s_len = p.qs__op_seq_len;
        if (t_start >= s_len) return;

        // Preload conv weights once into SSA registers before the T_TILE loop (matches v1).
        PleConvWRegK4 cw_reg;
        cw_reg.preload(b, c0, k_size);

        PleSlideWinK4 win;
#pragma clang loop unroll(full)
        for (int k = 0; k < 3; ++k) {
            if (qs_u32(k) < k_size - 1u) {
                const qs_u32 idx = t_start + qs_u32(k) * dilation;
                vec<bfloat, 4> v;
                if (idx < state_len) {
                    v = Loader::loadPrev(b, ((size_t)b_idx * (size_t)state_len + (size_t)idx) * (size_t)c_tot + (size_t)c0);
                } else {
                    const qs_u32 g_t = idx - state_len;
                    v = *(const device vec<bfloat, 4>*)(b.qs__op_gvn + ((size_t)b_idx * (size_t)s_len + (size_t)g_t) * (size_t)c_tot + (size_t)c0);
                }
                win.set(k, v);
            }
        }

        for (qs_u32 step = 0u; step < (qs_u32)TNX_PLE_T_TILE; ++step) {
            const qs_u32 t = t_start + step * dilation;
            if (t >= s_len) break;
            const size_t row_off = ((size_t)b_idx * (size_t)s_len + (size_t)t) * (size_t)c_tot + (size_t)c0;
            const vec<bfloat, 4> cur = *(const device vec<bfloat, 4>*)(b.qs__op_gvn + row_off);
            float4 acc = float4(0.0f);
#pragma clang loop unroll(full)
            for (int k = 0; k < 4; ++k) {
                if (qs_u32(k) < k_size) {
                    const vec<bfloat, 4> xv = (qs_u32(k) == k_size - 1u) ? cur : win.get(k);
                    const float4 w = cw_reg.tap(k);
                    acc[0] = metal::fma(float(xv[0]), w[0], acc[0]);
                    acc[1] = metal::fma(float(xv[1]), w[1], acc[1]);
                    acc[2] = metal::fma(float(xv[2]), w[2], acc[2]);
                    acc[3] = metal::fma(float(xv[3]), w[3], acc[3]);
                }
            }

            const vec<bfloat, 4> sgv4 = *(const device vec<bfloat, 4>*)(b.qs__op_stream_gv + row_off);
            vec<bfloat, 4> res4;
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
                const bfloat c_act = PleMath::silu_bf16(acc[r]);
                res4[r] = bfloat(float(sgv4[r]) + float(c_act));
            }
            *(device vec<bfloat, 4>*)(b.qs__op_out + row_off) = res4;

            if (t >= s_len - state_len) {
                const size_t ns_off = ((size_t)b_idx * (size_t)state_len + (size_t)(t - (s_len - state_len))) * (size_t)c_tot + (size_t)c0;
                *(device vec<bfloat, 4>*)(b.qs__op_new_state + ns_off) = cur;
            }
            win.shift(k_size, cur);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

// ── 5. PleCommitBatchCore (`PLE_MODE == 6`, batched conv-state commit) ───────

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
