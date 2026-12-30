// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 QSA Small-S Split-KV Merge Core (`QsaSmallSMergeCore`).
//
// Exact 0-ULP port of `tnx_qsa_small_s_merge` (`L49`, `QSA_KERNEL == 10`, 3,590 served calls):
//   Merges split-KV partial accumulators `pacc [16, qL, NS, 256]` f32 and `(m, l)` pairs
//   `pml [16, qL, NS, 2]` f32 into `out [1, 16, qL, 256]` bf16.
//
// Uses 528 B SMEM (`float wts[128]` + `float zsum[1]` padded to 16 B) for `NS <= 128`,
// and scalar 4-way accumulators (`a0..a3`) for exact 0-ULP reduction order with zero stack allocas.
// Grid: `(1, qL, 16)`, Threadgroup: `(256, 1, 1)`.

#ifndef TURBONAX_QSA_SMALL_S_MERGE_CORE_QKH_HPP
#define TURBONAX_QSA_SMALL_S_MERGE_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#include "common/split_attn_nonfinite.qkh.hpp"

namespace qs_hooks {

struct QsaSmallSMergeLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_pacc[(size_t)ctx.col_idx];
    }
};

struct QsaSmallSMergeStore {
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

struct QsaSmallSMergeCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 528u;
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
        constexpr int BD = 256;
        const int d = int((QS_HW_WARP_ID() << 5) | QS_HW_LANE_ID());
        const int s = int(QS_BLOCK_IDX_Y());
        const int hq = int(QS_BLOCK_IDX_Z());
        const int qL = int(p.qs__op_q_len);
        const int NS = int(p.qs__op_n_splits);
        if (s >= qL || hq >= 16) return;

        const device float* pacc = b.qs__op_pacc;
        const device float* pml = b.qs__op_pml;
        device bfloat* out = reinterpret_cast<device bfloat*>(b.qs__op_out);

        const long pbase = ((long)hq * (long)qL + (long)s) * (long)NS;

        if (NS <= 128) {
            threadgroup float* wts = reinterpret_cast<threadgroup float*>(smem_raw);
            threadgroup float* zsum = wts + 128;
            const ushort lane = ushort(QS_HW_LANE_ID());
            if (QS_HW_WARP_ID() == 0u) {
                const int j0 = int(lane) + 0;
                const int j1 = int(lane) + 32;
                const int j2 = int(lane) + 64;
                const int j3 = int(lane) + 96;
                const float m0 = (j0 < NS) ? pml[(pbase + j0) * 2] : -INFINITY;
                const float l0 = (j0 < NS) ? pml[(pbase + j0) * 2 + 1] : 0.0f;
                const float m1 = (j1 < NS) ? pml[(pbase + j1) * 2] : -INFINITY;
                const float l1 = (j1 < NS) ? pml[(pbase + j1) * 2 + 1] : 0.0f;
                const float m2 = (j2 < NS) ? pml[(pbase + j2) * 2] : -INFINITY;
                const float l2 = (j2 < NS) ? pml[(pbase + j2) * 2 + 1] : 0.0f;
                const float m3 = (j3 < NS) ? pml[(pbase + j3) * 2] : -INFINITY;
                const float l3 = (j3 < NS) ? pml[(pbase + j3) * 2 + 1] : 0.0f;

                float M = -INFINITY;
                if (l0 > 0.0f) M = max(M, m0);
                if (l1 > 0.0f) M = max(M, m1);
                if (l2 > 0.0f) M = max(M, m2);
                if (l3 > 0.0f) M = max(M, m3);
                M = simd_max(M);

                const float w0 = (l0 > 0.0f) ? exp2(m0 - M) : 0.0f;
                const float w1 = (l1 > 0.0f) ? exp2(m1 - M) : 0.0f;
                const float w2 = (l2 > 0.0f) ? exp2(m2 - M) : 0.0f;
                const float w3 = (l3 > 0.0f) ? exp2(m3 - M) : 0.0f;
                // Mark empty splits (`l == 0.0f` only, never `w == 0` or `l == NaN`) with `-1.0f`
                // so stale `pacc` slices on empty splits never poison valid rows while active
                // splits with underflowed weight still propagate `0 * Inf = NaN` (F4).
                if (j0 < NS) wts[j0] = (l0 == 0.0f) ? -1.0f : w0;
                if (j1 < NS) wts[j1] = (l1 == 0.0f) ? -1.0f : w1;
                if (j2 < NS) wts[j2] = (l2 == 0.0f) ? -1.0f : w2;
                if (j3 < NS) wts[j3] = (l3 == 0.0f) ? -1.0f : w3;

                const bool m_ok =
                    ::qs_hooks::QsSplitAttnRule::ml_ok(m0, l0) &
                    ::qs_hooks::QsSplitAttnRule::ml_ok(m1, l1) &
                    ::qs_hooks::QsSplitAttnRule::ml_ok(m2, l2) &
                    ::qs_hooks::QsSplitAttnRule::ml_ok(m3, l3);
                float Z = 0.0f;
                Z += w0 * l0;
                Z += w1 * l1;
                Z += w2 * l2;
                Z += w3 * l3;
                Z = simd_sum(m_ok ? Z : qs_qnan_f32());
                const bool any_empty = simd_any(
                    (j0 < NS && l0 == 0.0f) ||
                    (j1 < NS && l1 == 0.0f) ||
                    (j2 < NS && l2 == 0.0f) ||
                    (j3 < NS && l3 == 0.0f));
                if (lane == 0u) {
                    zsum[0] = ::qs_hooks::QsSplitAttnRule::merge_denom(Z, true);
                    zsum[1] = any_empty ? 1.0f : 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const device float* pa = pacc + pbase * BD + d;
            float a0 = 0.0f;
            float a1 = 0.0f;
            float a2 = 0.0f;
            float a3 = 0.0f;
            int j = 0;
            if (zsum[1] == 0.0f) {
                for (; j + 3 < NS; j += 4) {
                    a0 = fma(wts[j + 0], pa[(long)(j + 0) * BD], a0);
                    a1 = fma(wts[j + 1], pa[(long)(j + 1) * BD], a1);
                    a2 = fma(wts[j + 2], pa[(long)(j + 2) * BD], a2);
                    a3 = fma(wts[j + 3], pa[(long)(j + 3) * BD], a3);
                }
                if (j < NS) { a0 = fma(wts[j], pa[(long)j * BD], a0); ++j; }
                if (j < NS) { a1 = fma(wts[j], pa[(long)j * BD], a1); ++j; }
                if (j < NS) { a2 = fma(wts[j], pa[(long)j * BD], a2); }
            } else {
                for (; j + 3 < NS; j += 4) {
                    const float w0 = wts[j + 0];
                    const float w1 = wts[j + 1];
                    const float w2 = wts[j + 2];
                    const float w3 = wts[j + 3];
                    if (w0 >= 0.0f) a0 = fma(w0, pa[(long)(j + 0) * BD], a0);
                    if (w1 >= 0.0f) a1 = fma(w1, pa[(long)(j + 1) * BD], a1);
                    if (w2 >= 0.0f) a2 = fma(w2, pa[(long)(j + 2) * BD], a2);
                    if (w3 >= 0.0f) a3 = fma(w3, pa[(long)(j + 3) * BD], a3);
                }
                if (j < NS) { const float w = wts[j]; if (w >= 0.0f) a0 = fma(w, pa[(long)j * BD], a0); ++j; }
                if (j < NS) { const float w = wts[j]; if (w >= 0.0f) a1 = fma(w, pa[(long)j * BD], a1); ++j; }
                if (j < NS) { const float w = wts[j]; if (w >= 0.0f) a2 = fma(w, pa[(long)j * BD], a2); }
            }
            const float denom = zsum[0];
            out[((long)hq * (long)qL + (long)s) * BD + d] =
                bfloat(::qs_hooks::QsSplitAttnRule::finish((a0 + a1) + (a2 + a3), denom));
            return;
        }

        float M = -INFINITY;
        bool all_ok = true;
        for (int j = 0; j < NS; ++j) {
            const float mj = pml[(pbase + j) * 2];
            const float lj = pml[(pbase + j) * 2 + 1];
            all_ok &= ::qs_hooks::QsSplitAttnRule::ml_ok(mj, lj);
            if (lj > 0.0f && mj > M) M = mj;
        }
        float Z = 0.0f;
        float acc = 0.0f;
        for (int j = 0; j < NS; ++j) {
            const float lj = pml[(pbase + j) * 2 + 1];
            const float w = (lj > 0.0f) ? exp2(pml[(pbase + j) * 2] - M) : 0.0f;
            Z += w * lj;
            if (lj != 0.0f) {
                acc += w * pacc[(pbase + j) * BD + d];
            }
        }
        const float denom = ::qs_hooks::QsSplitAttnRule::merge_denom(Z, all_ok);
        out[((long)hq * (long)qL + (long)s) * BD + d] =
            bfloat(::qs_hooks::QsSplitAttnRule::finish(acc, denom));
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // TURBONAX_QSA_SMALL_S_MERGE_CORE_QKH_HPP
