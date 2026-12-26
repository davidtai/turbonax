// SPDX-License-Identifier: Apache-2.0
// Composable Metal 4.0 Per-Layer Embedding (PLE) Layer-2 cores (`turbonax_hc`).
//
// Single-owner bodies for served Qwen4 PLE rows (`1,218 / 1,218` calls) and the shared
// GateNorm / DilatedConv cores reused by `hc/ple_ext_core.qkh.hpp`:
//   1. `PleGateNormJoinedCore`    (`PLE_MODE 1` joined/unjoined, `PLE_MODE 3` V2 write={0,1}).
//   2. `PleDilatedConvAddCore`    (`PLE_MODE 2` served + out-only/row-map/fork-tree).
//   3. `PleGateNormConvAddV2Core` (`PLE_MODE 5` served L311 & L753, untouched).
//
// Function constants for extended PLE modes live exclusively in `hc/ple_ext_core.qkh.hpp`
// so the 5 served fixed-shape graphs never declare any function constants.
// All local state lives in scalar/vector SSA registers (zero stack allocas).

#ifndef TURBONAX_HC_PLE_CORE_QKH_HPP
#define TURBONAX_HC_PLE_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#ifndef TNX_PLE_K_SIZE
#define TNX_PLE_K_SIZE 4
#endif
#ifndef TNX_PLE_DILATION
#define TNX_PLE_DILATION 3
#endif
#ifndef TNX_PLE_STATE_LEN
#define TNX_PLE_STATE_LEN 9
#endif
#ifndef TNX_PLE_T_TILE
#define TNX_PLE_T_TILE 32
#endif
#ifndef TNX_PLE_NSG
#define TNX_PLE_NSG 8
#endif

namespace qs_hooks {

// ── GateNorm Loaders & Stores (Mode 1 joined/unjoined, Mode 3 V2) ────────────

struct PleGateNormJoinedLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kDynamicShapes = false;
    QS_STATIC_CONSTEXPR bool kHasJoined = true;
    QS_STATIC_CONSTEXPR bool kHasWrite = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_j_out[(size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE constexpr qs_u32 hc() { return (qs_u32)TNX_HC_COUNT; }
    static QS_DEVICE QS_FORCEINLINE constexpr qs_u32 hidden() { return (qs_u32)TNX_HC_HIDDEN; }
    static QS_DEVICE QS_FORCEINLINE constexpr uint eps_bits() { return (uint)TNX_HC_EPS_BITS; }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device qs_bf16* keyBase(QS_CONST_REF(Bindings) b) {
        return b.qs__op_j_out;
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device qs_bf16* valBase(QS_CONST_REF(Bindings) b) {
        return b.qs__op_j_out;
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadPrevInj(QS_CONST_REF(Bindings), size_t) { return 0.0f; }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> applyWrite(QS_CONST_REF(Bindings), size_t, metal::vec<bfloat, 4> s, float) { return s; }
#endif
};

struct PleGateNormJoinedStore {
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
        const thread float4&,
        const thread float4&
    ) {
        *(device metal::vec<bfloat, 4>*)(b.qs__op_gv + stream_off + k_loc) = gv0;
        *(device metal::vec<bfloat, 4>*)(b.qs__op_gv + stream_off + k_loc + 4ul) = gv1;
    }
#endif
};

// ── DilatedConv Mode 2 Served Loaders & Store ────────────────────────────────

template <bool kPrev>
struct PleDilatedConvAddServedLoaderImpl {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kDynamicShapes = false;
    QS_STATIC_CONSTEXPR qs_u32 kFixedK = (qs_u32)TNX_PLE_K_SIZE;
    QS_STATIC_CONSTEXPR bool kHasPrev = kPrev;
    QS_STATIC_CONSTEXPR bool kRowMap = false;
    QS_STATIC_CONSTEXPR bool kSkipNewState = false;
    QS_STATIC_CONSTEXPR bool kForkTree = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_gvn[(size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE constexpr qs_u32 c_tot() { return (qs_u32)(TNX_HC_COUNT * TNX_HC_HIDDEN); }
    static QS_DEVICE QS_FORCEINLINE constexpr qs_u32 state_len() { return (qs_u32)TNX_PLE_STATE_LEN; }
    static QS_DEVICE QS_FORCEINLINE constexpr qs_u32 k_size() { return (qs_u32)TNX_PLE_K_SIZE; }
    static QS_DEVICE QS_FORCEINLINE constexpr qs_u32 dilation() { return (qs_u32)TNX_PLE_DILATION; }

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
    static QS_DEVICE QS_FORCEINLINE qs_u32 mapRow(QS_CONST_REF(Bindings), qs_u32 b_idx) { return b_idx; }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_u32 forkBaseT(QS_CONST_REF(Bindings), qs_u32, qs_u32 t) { return t; }
#endif
};

struct PleDilatedConvAddPrevLoader { using Impl = PleDilatedConvAddServedLoaderImpl<true>; };
struct PleDilatedConvAddNoPrevLoader { using Impl = PleDilatedConvAddServedLoaderImpl<false>; };

struct PleDilatedConvAddStore {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }
};

// ── Served Mode 5 V2 Loaders & Store (untouched) ─────────────────────────────

struct PleV2NoWriteLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kHasWrite = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_j_out[(size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadPrevInj(QS_CONST_REF(Bindings), size_t) { return 0.0f; }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> applyWrite(QS_CONST_REF(Bindings), size_t, metal::vec<bfloat, 4> s, float) { return s; }
#endif
};

struct PleV2WriteLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kHasWrite = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_j_out[(size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadPrevInj(QS_CONST_REF(Bindings) b, size_t idx) {
        return qs_bf16_to_f32(b.qs__op_prev_inj[idx]);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> applyWrite(QS_CONST_REF(Bindings) b, size_t po_off, metal::vec<bfloat, 4> s, float pinj_s) {
        const metal::vec<bfloat, 4> po = *(const device metal::vec<bfloat, 4>*)(b.qs__op_prev_out + po_off);
        return metal::vec<bfloat, 4>(metal::fma(float4(po), float4(pinj_s), float4(s)));
    }
#endif
};

struct PleV2Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

template <typename...>
struct qs_ple_void { using type = void; };

template <typename T, typename = void>
struct qs_ple_unwrap { using type = T; };

template <typename T>
struct qs_ple_unwrap<T, typename qs_ple_void<typename T::Impl>::type> {
    using type = typename T::Impl;
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
// Single-owner shared PLE helpers (scoped inside structs so sibling graphs never trigger
// `-Wunneeded-internal-declaration`).
struct PleMath {
    static QS_DEVICE QS_FORCEINLINE bfloat silu_bf16(float acc_r) {
        const float c_f = float(bfloat(acc_r));
        const bfloat sig_bf = bfloat(1.0f / (1.0f + metal::exp(-c_f)));
        return bfloat(c_f * float(sig_bf));
    }
};

template <qs_u32 kFixedK>
struct PleConvWeightCache {
    template <typename Bindings>
    QS_DEVICE QS_FORCEINLINE void preload(QS_CONST_REF(Bindings), qs_u32) {}

    template <int R, typename Bindings>
    QS_DEVICE QS_FORCEINLINE float tap(QS_CONST_REF(Bindings) b, qs_u32 c0, qs_u32 k_size, qs_u32 k) const {
        return qs_bf16_to_f32(b.qs__op_conv_w[((size_t)c0 + (size_t)R) * (size_t)k_size + (size_t)k]);
    }
};

template <>
struct PleConvWeightCache<4u> {
    float4 cw0;
    float4 cw1;
    float4 cw2;
    float4 cw3;

    template <typename Bindings>
    QS_DEVICE QS_FORCEINLINE void preload(QS_CONST_REF(Bindings) b, qs_u32 c0) {
        cw0 = float4(*(const device metal::vec<bfloat, 4>*)(b.qs__op_conv_w + ((size_t)c0 + 0ul) * 4ul));
        cw1 = float4(*(const device metal::vec<bfloat, 4>*)(b.qs__op_conv_w + ((size_t)c0 + 1ul) * 4ul));
        cw2 = float4(*(const device metal::vec<bfloat, 4>*)(b.qs__op_conv_w + ((size_t)c0 + 2ul) * 4ul));
        cw3 = float4(*(const device metal::vec<bfloat, 4>*)(b.qs__op_conv_w + ((size_t)c0 + 3ul) * 4ul));
    }

    template <int R, typename Bindings>
    QS_DEVICE QS_FORCEINLINE float tap(QS_CONST_REF(Bindings), qs_u32, qs_u32, qs_u32 k) const {
        if constexpr (R == 0) return cw0[k];
        else if constexpr (R == 1) return cw1[k];
        else if constexpr (R == 2) return cw2[k];
        else return cw3[k];
    }
};
#endif

// ── 1. PleGateNormJoinedCore (`PLE_MODE 1` joined/unjoined & `PLE_MODE 3` V2) ──

struct PleGateNormJoinedCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 128u;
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
        typedef typename qs_ple_unwrap<typename Binding::in_t>::type Loader;
        typedef typename Binding::store_t Store;
        static_assert(TNX_PLE_NSG == 8, "PleGateNormJoinedCore requires NSG == 8");
        if constexpr (!Loader::kDynamicShapes) {
            static_assert(TNX_HC_COUNT == 4, "PleGateNormJoinedCore requires HC == 4");
            static_assert(TNX_HC_HIDDEN == 2048, "PleGateNormJoinedCore requires HIDDEN == 2048");
        }

        const qs_u32 hc_cnt = Loader::hc();
        const qs_u32 hidden = Loader::hidden();
        const qs_u32 nb_stream = hidden / 256u;
        const float eps = as_type<float>(Loader::eps_bits());

        const qs_u32 s_idx = QS_BLOCK_IDX_X();
        const qs_u32 m_idx = QS_BLOCK_IDX_Y();
        if (s_idx >= hc_cnt || m_idx >= p.qs__op_m_rows) return;

        const qs_u32 sgid = QS_HW_WARP_ID();
        const qs_u32 lane = QS_HW_LANE_ID();
        const size_t k_loc = (size_t)sgid * 256ul + (size_t)lane * 8ul;
        const size_t stream_off = ((size_t)m_idx * (size_t)hc_cnt + (size_t)s_idx) * (size_t)hidden;
        const size_t nw_off = (size_t)s_idx * (size_t)hidden;
        const size_t j_row = (size_t)m_idx * (size_t)((hc_cnt + 1u) * hidden);
        const size_t key_off = Loader::kHasJoined
            ? (j_row + (size_t)s_idx * (size_t)hidden)
            : stream_off;
        const size_t val_off = Loader::kHasJoined
            ? (j_row + (size_t)hc_cnt * (size_t)hidden)
            : ((size_t)m_idx * (size_t)hidden);

        threadgroup float* red_k = (threadgroup float*)smem_raw;
        threadgroup float* red_q = red_k + TNX_PLE_NSG;
        threadgroup float* red_dot = red_q + TNX_PLE_NSG;
        threadgroup float* red_gv = red_dot + TNX_PLE_NSG;

        const bool live = !Loader::kDynamicShapes || (sgid < nb_stream);

        float4 kf0 = float4(0.0f), kf1 = float4(0.0f);
        float4 qf0 = float4(0.0f), qf1 = float4(0.0f);
        float sum_sq_k = 0.0f;
        float sum_sq_q = 0.0f;
        if (live) {
            const vec<bfloat, 4> k0 = *(const device vec<bfloat, 4>*)(Loader::keyBase(b) + key_off + k_loc);
            const vec<bfloat, 4> k1 = *(const device vec<bfloat, 4>*)(Loader::keyBase(b) + key_off + k_loc + 4ul);
            vec<bfloat, 4> s0 = *(const device vec<bfloat, 4>*)(b.qs__op_stream_in + stream_off + k_loc);
            vec<bfloat, 4> s1 = *(const device vec<bfloat, 4>*)(b.qs__op_stream_in + stream_off + k_loc + 4ul);
            if constexpr (Loader::kHasWrite) {
                const float pinj_s = Loader::loadPrevInj(b, (size_t)m_idx * (size_t)hc_cnt + (size_t)s_idx);
                const size_t po_off = (size_t)m_idx * (size_t)hidden;
                s0 = Loader::applyWrite(b, po_off + k_loc, s0, pinj_s);
                s1 = Loader::applyWrite(b, po_off + k_loc + 4ul, s1, pinj_s);
            }
            kf0 = float4(k0);
            kf1 = float4(k1);
            qf0 = float4(s0);
            qf1 = float4(s1);
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
                sum_sq_k = metal::fma(kf0[r], kf0[r], sum_sq_k);
                sum_sq_k = metal::fma(kf1[r], kf1[r], sum_sq_k);
                sum_sq_q = metal::fma(qf0[r], qf0[r], sum_sq_q);
                sum_sq_q = metal::fma(qf1[r], qf1[r], sum_sq_q);
            }
        }

        sum_sq_k = simd_sum(sum_sq_k);
        sum_sq_q = simd_sum(sum_sq_q);
        if (lane == 0u) {
            red_k[sgid] = sum_sq_k;
            red_q[sgid] = sum_sq_q;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tot_k = 0.0f;
        float tot_q = 0.0f;
#pragma clang loop unroll(full)
        for (int i = 0; i < TNX_PLE_NSG; ++i) {
            tot_k += red_k[i];
            tot_q += red_q[i];
        }
        const float inv_rms_k = metal::rsqrt(tot_k / float(hidden) + eps);
        const float inv_rms_q = metal::rsqrt(tot_q / float(hidden) + eps);

        float kq_dot = 0.0f;
        if (live) {
            const vec<bfloat, 4> nkw0 = *(const device vec<bfloat, 4>*)(b.qs__op_norm_key + nw_off + k_loc);
            const vec<bfloat, 4> nkw1 = *(const device vec<bfloat, 4>*)(b.qs__op_norm_key + nw_off + k_loc + 4ul);
            const vec<bfloat, 4> nqw0 = *(const device vec<bfloat, 4>*)(b.qs__op_norm_query + nw_off + k_loc);
            const vec<bfloat, 4> nqw1 = *(const device vec<bfloat, 4>*)(b.qs__op_norm_query + nw_off + k_loc + 4ul);
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
                const bfloat kk0 = bfloat(float(bfloat(kf0[r] * inv_rms_k)) * float(nkw0[r]));
                const bfloat kk1 = bfloat(float(bfloat(kf1[r] * inv_rms_k)) * float(nkw1[r]));
                const bfloat qq0 = bfloat(float(bfloat(qf0[r] * inv_rms_q)) * float(nqw0[r]));
                const bfloat qq1 = bfloat(float(bfloat(qf1[r] * inv_rms_q)) * float(nqw1[r]));
                kq_dot += float(bfloat(float(kk0) * float(qq0)));
                kq_dot += float(bfloat(float(kk1) * float(qq1)));
            }
        }

        kq_dot = simd_sum(kq_dot);
        if (lane == 0u) red_dot[sgid] = kq_dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tot_dot = 0.0f;
#pragma clang loop unroll(full)
        for (int i = 0; i < TNX_PLE_NSG; ++i) tot_dot += red_dot[i];

        const float gate_sc = float(bfloat(tot_dot)) * (1.0f / metal::sqrt(float(hidden)));
        const float g_abs = metal::max(metal::abs(gate_sc), 1e-6f);
        const float g_sgn = (gate_sc > 0.0f) ? 1.0f : ((gate_sc < 0.0f) ? -1.0f : 0.0f);
        const float g_signed = metal::sqrt(g_abs) * g_sgn;
        const float g_sig = float(bfloat(1.0f / (1.0f + metal::exp(-g_signed))));

        float sum_sq_gv = 0.0f;
        vec<bfloat, 4> gv1;
        vec<bfloat, 4> gv0;
        if (live) {
            const vec<bfloat, 4> v0 = *(const device vec<bfloat, 4>*)(Loader::valBase(b) + val_off + k_loc);
            const vec<bfloat, 4> v1 = *(const device vec<bfloat, 4>*)(Loader::valBase(b) + val_off + k_loc + 4ul);
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
                const bfloat b0 = bfloat(g_sig * float(v0[r]));
                const bfloat b1 = bfloat(g_sig * float(v1[r]));
                gv0[r] = b0;
                gv1[r] = b1;
                sum_sq_gv = metal::fma(float(b0), float(b0), sum_sq_gv);
                sum_sq_gv = metal::fma(float(b1), float(b1), sum_sq_gv);
            }
            Store::storeGvPair(b, stream_off, k_loc, gv0, gv1, qf0, qf1);
        }

        sum_sq_gv = simd_sum(sum_sq_gv);
        if (lane == 0u) red_gv[sgid] = sum_sq_gv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tot_gv = 0.0f;
#pragma clang loop unroll(full)
        for (int i = 0; i < TNX_PLE_NSG; ++i) tot_gv += red_gv[i];
        const float inv_rms_gv = metal::rsqrt(tot_gv / float(hidden) + eps);

        if (live) {
            const vec<bfloat, 4> ncw0 = *(const device vec<bfloat, 4>*)(b.qs__op_norm_conv + nw_off + k_loc);
            const vec<bfloat, 4> ncw1 = *(const device vec<bfloat, 4>*)(b.qs__op_norm_conv + nw_off + k_loc + 4ul);
            vec<bfloat, 4> out0;
            vec<bfloat, 4> out1;
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
                out0[r] = bfloat(float(bfloat(float(gv0[r]) * inv_rms_gv)) * float(ncw0[r]));
                out1[r] = bfloat(float(bfloat(float(gv1[r]) * inv_rms_gv)) * float(ncw1[r]));
            }
            *(device vec<bfloat, 4>*)(b.qs__op_gvn + stream_off + k_loc) = out0;
            *(device vec<bfloat, 4>*)(b.qs__op_gvn + stream_off + k_loc + 4ul) = out1;
        }
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

// ── 2. PleDilatedConvAddCore (`PLE_MODE 2`: served + out-only/row-map/fork) ──

struct PleDilatedConvAddCore {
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
        if constexpr (!Loader::kDynamicShapes) {
            static_assert(TNX_HC_COUNT * TNX_HC_HIDDEN == 8192, "PleDilatedConvAddCore requires C_TOT == 8192");
            static_assert(TNX_PLE_K_SIZE == 4, "PleDilatedConvAddCore requires K_SIZE == 4");
            static_assert(TNX_PLE_DILATION == 3, "PleDilatedConvAddCore requires DILATION == 3");
            static_assert(TNX_PLE_STATE_LEN == 9, "PleDilatedConvAddCore requires STATE_LEN == 9");
        }

        const qs_u32 c_tot = Loader::c_tot();
        const qs_u32 state_len = Loader::state_len();
        const qs_u32 k_size = Loader::k_size();
        const qs_u32 dilation = Loader::dilation();

        const qs_u32 tid = QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID();
        const qs_u32 c0 = (QS_BLOCK_IDX_X() * 256u + tid) * 4u;
        if (c0 >= c_tot) return;

        const qs_u32 t = QS_BLOCK_IDX_Y();
        qs_u32 b_idx = 0u;
        if constexpr (Loader::kDynamicShapes) {
            b_idx = QS_BLOCK_IDX_Z();
        }
        const qs_u32 s_row = Loader::mapRow(b, b_idx);
        const qs_u32 s_len = p.qs__op_seq_len;

        if (t < s_len) {
            PleConvWeightCache<Loader::kFixedK> wcache;
            wcache.preload(b, c0);
            const qs_u32 dr = Loader::forkBaseT(b, b_idx, t);

            float4 acc = float4(0.0f);
            if constexpr (Loader::kFixedK > 0u) {
#pragma clang loop unroll(full)
                for (qs_u32 k = 0u; k < Loader::kFixedK; ++k) {
                    vec<bfloat, 4> xv;
                    if constexpr (!Loader::kDynamicShapes) {
                        const qs_u32 idx = t + k * dilation;
                        if (idx < state_len) {
                            xv = Loader::loadPrev(b, (size_t)idx * (size_t)c_tot + (size_t)c0);
                        } else {
                            const qs_u32 g_t = idx - state_len;
                            xv = *(const device vec<bfloat, 4>*)(b.qs__op_gvn + (size_t)g_t * (size_t)c_tot + (size_t)c0);
                        }
                    } else {
                        xv = Loader::loadTap(b, b_idx, s_row, s_len, c_tot, state_len, k_size, dilation, c0, t, dr, k);
                    }
                    acc[0] = metal::fma(float(xv[0]), wcache.template tap<0>(b, c0, k_size, k), acc[0]);
                    acc[1] = metal::fma(float(xv[1]), wcache.template tap<1>(b, c0, k_size, k), acc[1]);
                    acc[2] = metal::fma(float(xv[2]), wcache.template tap<2>(b, c0, k_size, k), acc[2]);
                    acc[3] = metal::fma(float(xv[3]), wcache.template tap<3>(b, c0, k_size, k), acc[3]);
                }
            } else {
                for (qs_u32 k = 0u; k < k_size; ++k) {
                    const vec<bfloat, 4> xv = Loader::loadTap(b, b_idx, s_row, s_len, c_tot, state_len, k_size, dilation, c0, t, dr, k);
                    acc[0] = metal::fma(float(xv[0]), wcache.template tap<0>(b, c0, k_size, k), acc[0]);
                    acc[1] = metal::fma(float(xv[1]), wcache.template tap<1>(b, c0, k_size, k), acc[1]);
                    acc[2] = metal::fma(float(xv[2]), wcache.template tap<2>(b, c0, k_size, k), acc[2]);
                    acc[3] = metal::fma(float(xv[3]), wcache.template tap<3>(b, c0, k_size, k), acc[3]);
                }
            }

            const size_t row_off = ((size_t)b_idx * (size_t)s_len + (size_t)t) * (size_t)c_tot + (size_t)c0;
            const vec<bfloat, 4> gv4 = *(const device vec<bfloat, 4>*)(b.qs__op_gv + row_off);
            const vec<bfloat, 4> st4 = *(const device vec<bfloat, 4>*)(b.qs__op_stream_in + row_off);
            vec<bfloat, 4> res4;
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
                const bfloat c_act = PleMath::silu_bf16(acc[r]);
                const bfloat addend = bfloat(float(gv4[r]) + float(c_act));
                res4[r] = bfloat(float(st4[r]) + float(addend));
            }
            *(device vec<bfloat, 4>*)(b.qs__op_out + row_off) = res4;
        }

        if constexpr (!Loader::kSkipNewState) {
            if (t < state_len) {
                const qs_u32 src_idx = s_len + t;
                vec<bfloat, 4> sv;
                if (src_idx < state_len) {
                    sv = Loader::loadPrev(b, ((size_t)s_row * (size_t)state_len + (size_t)src_idx) * (size_t)c_tot + (size_t)c0);
                } else {
                    const qs_u32 g_t = src_idx - state_len;
                    sv = *(const device vec<bfloat, 4>*)(b.qs__op_gvn + ((size_t)b_idx * (size_t)s_len + (size_t)g_t) * (size_t)c_tot + (size_t)c0);
                }
                *(device vec<bfloat, 4>*)(b.qs__op_new_state + ((size_t)b_idx * (size_t)state_len + (size_t)t) * (size_t)c_tot + (size_t)c0) = sv;
            }
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

// ── 3. PleGateNormConvAddV2Core (`PLE_MODE == 5`, L311 & L753) ───────────────

struct PleGateNormConvAddV2Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 128u;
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
        typedef typename Binding::in_t Loader;
        static_assert(TNX_HC_COUNT == 4, "PleGateNormConvAddV2Core requires HC == 4");
        static_assert(TNX_HC_HIDDEN == 2048, "PleGateNormConvAddV2Core requires HIDDEN == 2048");
        static_assert(TNX_PLE_NSG == 8, "PleGateNormConvAddV2Core requires NSG == 8");
        static_assert(TNX_PLE_K_SIZE == 4, "PleGateNormConvAddV2Core requires K_SIZE == 4");
        static_assert(TNX_PLE_DILATION == 3, "PleGateNormConvAddV2Core requires DILATION == 3");
        static_assert(TNX_PLE_STATE_LEN == 9, "PleGateNormConvAddV2Core requires STATE_LEN == 9");
        static_assert(TNX_PLE_T_TILE == 32, "PleGateNormConvAddV2Core requires T_TILE == 32");

        constexpr qs_u32 C_TOT = (qs_u32)(TNX_HC_COUNT * TNX_HC_HIDDEN);
        const qs_u32 s_idx = QS_BLOCK_IDX_X();
        if (s_idx >= (qs_u32)TNX_HC_COUNT) return;

        const qs_u32 gy = QS_BLOCK_IDX_Y();
        const qs_u32 d_rem = gy % (qs_u32)TNX_PLE_DILATION;
        const qs_u32 blk = gy / (qs_u32)TNX_PLE_DILATION;
        const qs_u32 t_start = blk * (qs_u32)(TNX_PLE_T_TILE * TNX_PLE_DILATION) + d_rem;
        const qs_u32 s_len = p.qs__op_seq_len;
        if (t_start >= s_len) return;

        const qs_u32 sgid = QS_HW_WARP_ID();
        const qs_u32 lane = QS_HW_LANE_ID();
        const float eps = as_type<float>((uint)TNX_HC_EPS_BITS);
        const float inv_sqrt_h = 1.0f / metal::sqrt(float(TNX_HC_HIDDEN));
        const size_t nw_off = (size_t)s_idx * (size_t)TNX_HC_HIDDEN;
        const size_t k_loc = (size_t)sgid * 256ul + (size_t)lane * 8ul;
        const size_t st_base = (size_t)s_idx * (size_t)TNX_HC_HIDDEN;

        threadgroup float* red_k = (threadgroup float*)smem_raw;
        threadgroup float* red_q = red_k + TNX_PLE_NSG;
        threadgroup float* red_dot = red_q + TNX_PLE_NSG;
        threadgroup float* red_gv = red_dot + TNX_PLE_NSG;

        const vec<bfloat, 4> nkw0 = *(const device vec<bfloat, 4>*)(b.qs__op_norm_key + nw_off + k_loc);
        const vec<bfloat, 4> nkw1 = *(const device vec<bfloat, 4>*)(b.qs__op_norm_key + nw_off + k_loc + 4ul);
        const vec<bfloat, 4> nqw0 = *(const device vec<bfloat, 4>*)(b.qs__op_norm_query + nw_off + k_loc);
        const vec<bfloat, 4> nqw1 = *(const device vec<bfloat, 4>*)(b.qs__op_norm_query + nw_off + k_loc + 4ul);
        const vec<bfloat, 4> ncw0 = *(const device vec<bfloat, 4>*)(b.qs__op_norm_conv + nw_off + k_loc);
        const vec<bfloat, 4> ncw1 = *(const device vec<bfloat, 4>*)(b.qs__op_norm_conv + nw_off + k_loc + 4ul);

        const size_t c_base = nw_off + k_loc;
        const float4 cw0_0 = float4(*(const device vec<bfloat, 4>*)(b.qs__op_conv_w + (c_base + 0ul) * 4ul));
        const float4 cw0_1 = float4(*(const device vec<bfloat, 4>*)(b.qs__op_conv_w + (c_base + 1ul) * 4ul));
        const float4 cw0_2 = float4(*(const device vec<bfloat, 4>*)(b.qs__op_conv_w + (c_base + 2ul) * 4ul));
        const float4 cw0_3 = float4(*(const device vec<bfloat, 4>*)(b.qs__op_conv_w + (c_base + 3ul) * 4ul));
        const float4 cw1_0 = float4(*(const device vec<bfloat, 4>*)(b.qs__op_conv_w + (c_base + 4ul) * 4ul));
        const float4 cw1_1 = float4(*(const device vec<bfloat, 4>*)(b.qs__op_conv_w + (c_base + 5ul) * 4ul));
        const float4 cw1_2 = float4(*(const device vec<bfloat, 4>*)(b.qs__op_conv_w + (c_base + 6ul) * 4ul));
        const float4 cw1_3 = float4(*(const device vec<bfloat, 4>*)(b.qs__op_conv_w + (c_base + 7ul) * 4ul));

        // 3-slot sliding register window (`K_SIZE - 1 == 3`), shifted on every warmup & emit step
        // to avoid runtime array indexing and keep zero stack allocas.
        vec<bfloat, 4> win0_0 = vec<bfloat, 4>(bfloat(0.0f));
        vec<bfloat, 4> win0_1 = vec<bfloat, 4>(bfloat(0.0f));
        vec<bfloat, 4> win0_2 = vec<bfloat, 4>(bfloat(0.0f));
        vec<bfloat, 4> win1_0 = vec<bfloat, 4>(bfloat(0.0f));
        vec<bfloat, 4> win1_1 = vec<bfloat, 4>(bfloat(0.0f));
        vec<bfloat, 4> win1_2 = vec<bfloat, 4>(bfloat(0.0f));

        for (qs_u32 u = 0u; u < (qs_u32)((TNX_PLE_K_SIZE - 1) + TNX_PLE_T_TILE); ++u) {
            const qs_u32 idx = t_start + u * (qs_u32)TNX_PLE_DILATION;
            const bool is_warmup = (u < (qs_u32)(TNX_PLE_K_SIZE - 1));
            if (is_warmup && idx < (qs_u32)TNX_PLE_STATE_LEN) {
                win0_0 = win0_1;
                win0_1 = win0_2;
                win0_2 = vec<bfloat, 4>(bfloat(0.0f));
                win1_0 = win1_1;
                win1_1 = win1_2;
                win1_2 = vec<bfloat, 4>(bfloat(0.0f));
                continue;
            }

            const qs_u32 t_row = idx - (qs_u32)TNX_PLE_STATE_LEN;
            if (t_row >= s_len) break;

            const size_t stream_off = ((size_t)t_row * (size_t)TNX_HC_COUNT + (size_t)s_idx) * (size_t)TNX_HC_HIDDEN;
            const size_t j_row = (size_t)t_row * (size_t)((TNX_HC_COUNT + 1) * TNX_HC_HIDDEN);
            const size_t key_off = j_row + (size_t)s_idx * (size_t)TNX_HC_HIDDEN;
            const size_t val_off = j_row + (size_t)TNX_HC_COUNT * (size_t)TNX_HC_HIDDEN;

            const vec<bfloat, 4> k0 = *(const device vec<bfloat, 4>*)(b.qs__op_j_out + key_off + k_loc);
            const vec<bfloat, 4> k1 = *(const device vec<bfloat, 4>*)(b.qs__op_j_out + key_off + k_loc + 4ul);
            const vec<bfloat, 4> s0 = *(const device vec<bfloat, 4>*)(b.qs__op_stream_in + stream_off + k_loc);
            const vec<bfloat, 4> s1 = *(const device vec<bfloat, 4>*)(b.qs__op_stream_in + stream_off + k_loc + 4ul);

            vec<bfloat, 4> cur_s0 = s0;
            vec<bfloat, 4> cur_s1 = s1;
            if (Loader::kHasWrite) {
                const float pinj_s = Loader::loadPrevInj(b, (size_t)t_row * (size_t)TNX_HC_COUNT + (size_t)s_idx);
                const size_t po_off = (size_t)t_row * (size_t)TNX_HC_HIDDEN;
                cur_s0 = Loader::applyWrite(b, po_off + k_loc, s0, pinj_s);
                cur_s1 = Loader::applyWrite(b, po_off + k_loc + 4ul, s1, pinj_s);
            }

            const float4 kf0 = float4(k0);
            const float4 kf1 = float4(k1);
            const float4 qf0 = float4(cur_s0);
            const float4 qf1 = float4(cur_s1);

            float sum_sq_k = 0.0f;
            float sum_sq_q = 0.0f;
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
                sum_sq_k = metal::fma(kf0[r], kf0[r], sum_sq_k);
                sum_sq_k = metal::fma(kf1[r], kf1[r], sum_sq_k);
                sum_sq_q = metal::fma(qf0[r], qf0[r], sum_sq_q);
                sum_sq_q = metal::fma(qf1[r], qf1[r], sum_sq_q);
            }

            sum_sq_k = simd_sum(sum_sq_k);
            sum_sq_q = simd_sum(sum_sq_q);
            if (lane == 0u) {
                red_k[sgid] = sum_sq_k;
                red_q[sgid] = sum_sq_q;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float tot_k = 0.0f;
            float tot_q = 0.0f;
#pragma clang loop unroll(full)
            for (int i = 0; i < TNX_PLE_NSG; ++i) {
                tot_k += red_k[i];
                tot_q += red_q[i];
            }
            const float inv_rms_k = metal::rsqrt(tot_k / float(TNX_HC_HIDDEN) + eps);
            const float inv_rms_q = metal::rsqrt(tot_q / float(TNX_HC_HIDDEN) + eps);

            float kq_dot = 0.0f;
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
                const bfloat kk0 = bfloat(float(bfloat(kf0[r] * inv_rms_k)) * float(nkw0[r]));
                const bfloat kk1 = bfloat(float(bfloat(kf1[r] * inv_rms_k)) * float(nkw1[r]));
                const bfloat qq0 = bfloat(float(bfloat(qf0[r] * inv_rms_q)) * float(nqw0[r]));
                const bfloat qq1 = bfloat(float(bfloat(qf1[r] * inv_rms_q)) * float(nqw1[r]));
                kq_dot += float(bfloat(float(kk0) * float(qq0)));
                kq_dot += float(bfloat(float(kk1) * float(qq1)));
            }

            kq_dot = simd_sum(kq_dot);
            if (lane == 0u) red_dot[sgid] = kq_dot;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float tot_dot = 0.0f;
#pragma clang loop unroll(full)
            for (int i = 0; i < TNX_PLE_NSG; ++i) tot_dot += red_dot[i];

            const float gate_sc = float(bfloat(tot_dot)) * inv_sqrt_h;
            const float g_abs = metal::max(metal::abs(gate_sc), 1e-6f);
            const float g_sgn = (gate_sc > 0.0f) ? 1.0f : ((gate_sc < 0.0f) ? -1.0f : 0.0f);
            const float g_signed = metal::sqrt(g_abs) * g_sgn;
            const float g_sig = float(bfloat(1.0f / (1.0f + metal::exp(-g_signed))));

            const vec<bfloat, 4> v0 = *(const device vec<bfloat, 4>*)(b.qs__op_j_out + val_off + k_loc);
            const vec<bfloat, 4> v1 = *(const device vec<bfloat, 4>*)(b.qs__op_j_out + val_off + k_loc + 4ul);

            vec<bfloat, 4> gv0;
            vec<bfloat, 4> gv1;
            vec<bfloat, 4> sgv0 = vec<bfloat, 4>(bfloat(0.0f));
            vec<bfloat, 4> sgv1 = vec<bfloat, 4>(bfloat(0.0f));
            float sum_sq_gv = 0.0f;
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
                gv0[r] = bfloat(g_sig * float(v0[r]));
                gv1[r] = bfloat(g_sig * float(v1[r]));
                if (!is_warmup) {
                    sgv0[r] = bfloat(qf0[r] + float(gv0[r]));
                    sgv1[r] = bfloat(qf1[r] + float(gv1[r]));
                }
                sum_sq_gv = metal::fma(float(gv0[r]), float(gv0[r]), sum_sq_gv);
                sum_sq_gv = metal::fma(float(gv1[r]), float(gv1[r]), sum_sq_gv);
            }

            sum_sq_gv = simd_sum(sum_sq_gv);
            if (lane == 0u) red_gv[sgid] = sum_sq_gv;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float tot_gv = 0.0f;
#pragma clang loop unroll(full)
            for (int i = 0; i < TNX_PLE_NSG; ++i) tot_gv += red_gv[i];
            const float inv_rms_gv = metal::rsqrt(tot_gv / float(TNX_HC_HIDDEN) + eps);

            vec<bfloat, 4> cur0;
            vec<bfloat, 4> cur1;
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
                cur0[r] = bfloat(float(bfloat(float(gv0[r]) * inv_rms_gv)) * float(ncw0[r]));
                cur1[r] = bfloat(float(bfloat(float(gv1[r]) * inv_rms_gv)) * float(ncw1[r]));
            }

            if (is_warmup) {
                win0_0 = win0_1;
                win0_1 = win0_2;
                win0_2 = cur0;
                win1_0 = win1_1;
                win1_1 = win1_2;
                win1_2 = cur1;
                continue;
            }

            float4 acc0 = float4(0.0f);
            float4 acc1 = float4(0.0f);
            acc0[0] = metal::fma(float(win0_0[0]), cw0_0[0], acc0[0]);
            acc0[1] = metal::fma(float(win0_0[1]), cw0_1[0], acc0[1]);
            acc0[2] = metal::fma(float(win0_0[2]), cw0_2[0], acc0[2]);
            acc0[3] = metal::fma(float(win0_0[3]), cw0_3[0], acc0[3]);
            acc1[0] = metal::fma(float(win1_0[0]), cw1_0[0], acc1[0]);
            acc1[1] = metal::fma(float(win1_0[1]), cw1_1[0], acc1[1]);
            acc1[2] = metal::fma(float(win1_0[2]), cw1_2[0], acc1[2]);
            acc1[3] = metal::fma(float(win1_0[3]), cw1_3[0], acc1[3]);

            acc0[0] = metal::fma(float(win0_1[0]), cw0_0[1], acc0[0]);
            acc0[1] = metal::fma(float(win0_1[1]), cw0_1[1], acc0[1]);
            acc0[2] = metal::fma(float(win0_1[2]), cw0_2[1], acc0[2]);
            acc0[3] = metal::fma(float(win0_1[3]), cw0_3[1], acc0[3]);
            acc1[0] = metal::fma(float(win1_1[0]), cw1_0[1], acc1[0]);
            acc1[1] = metal::fma(float(win1_1[1]), cw1_1[1], acc1[1]);
            acc1[2] = metal::fma(float(win1_1[2]), cw1_2[1], acc1[2]);
            acc1[3] = metal::fma(float(win1_1[3]), cw1_3[1], acc1[3]);

            acc0[0] = metal::fma(float(win0_2[0]), cw0_0[2], acc0[0]);
            acc0[1] = metal::fma(float(win0_2[1]), cw0_1[2], acc0[1]);
            acc0[2] = metal::fma(float(win0_2[2]), cw0_2[2], acc0[2]);
            acc0[3] = metal::fma(float(win0_2[3]), cw0_3[2], acc0[3]);
            acc1[0] = metal::fma(float(win1_2[0]), cw1_0[2], acc1[0]);
            acc1[1] = metal::fma(float(win1_2[1]), cw1_1[2], acc1[1]);
            acc1[2] = metal::fma(float(win1_2[2]), cw1_2[2], acc1[2]);
            acc1[3] = metal::fma(float(win1_2[3]), cw1_3[2], acc1[3]);

            acc0[0] = metal::fma(float(cur0[0]), cw0_0[3], acc0[0]);
            acc0[1] = metal::fma(float(cur0[1]), cw0_1[3], acc0[1]);
            acc0[2] = metal::fma(float(cur0[2]), cw0_2[3], acc0[2]);
            acc0[3] = metal::fma(float(cur0[3]), cw0_3[3], acc0[3]);
            acc1[0] = metal::fma(float(cur1[0]), cw1_0[3], acc1[0]);
            acc1[1] = metal::fma(float(cur1[1]), cw1_1[3], acc1[1]);
            acc1[2] = metal::fma(float(cur1[2]), cw1_2[3], acc1[2]);
            acc1[3] = metal::fma(float(cur1[3]), cw1_3[3], acc1[3]);

            vec<bfloat, 4> res0;
            vec<bfloat, 4> res1;
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
                const float c_f0 = float(bfloat(acc0[r]));
                const bfloat sig_bf0 = bfloat(1.0f / (1.0f + metal::exp(-c_f0)));
                const bfloat c_act0 = bfloat(c_f0 * float(sig_bf0));
                res0[r] = bfloat(float(sgv0[r]) + float(c_act0));

                const float c_f1 = float(bfloat(acc1[r]));
                const bfloat sig_bf1 = bfloat(1.0f / (1.0f + metal::exp(-c_f1)));
                const bfloat c_act1 = bfloat(c_f1 * float(sig_bf1));
                res1[r] = bfloat(float(sgv1[r]) + float(c_act1));
            }

            *(device vec<bfloat, 4>*)(b.qs__op_out + stream_off + k_loc) = res0;
            *(device vec<bfloat, 4>*)(b.qs__op_out + stream_off + k_loc + 4ul) = res1;

            if (t_row >= s_len - (qs_u32)TNX_PLE_STATE_LEN) {
                const size_t ns_off = st_base + (size_t)(t_row - (s_len - (qs_u32)TNX_PLE_STATE_LEN)) * (size_t)C_TOT + k_loc;
                *(device vec<bfloat, 4>*)(b.qs__op_new_state + ns_off) = cur0;
                *(device vec<bfloat, 4>*)(b.qs__op_new_state + ns_off + 4ul) = cur1;
            }

            win0_0 = win0_1;
            win0_1 = win0_2;
            win0_2 = cur0;
            win1_0 = win1_1;
            win1_1 = win1_2;
            win1_2 = cur1;
        }
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // TURBONAX_HC_PLE_CORE_QKH_HPP
