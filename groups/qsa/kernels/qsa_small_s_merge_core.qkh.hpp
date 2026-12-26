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
                bool bad = false;
                if (j0 < NS) bad |= qs_is_nonfinite_f32(l0) | qs_isnan_f32(m0) | ((l0 > 0.0f) & qs_is_nonfinite_f32(m0));
                if (j1 < NS) bad |= qs_is_nonfinite_f32(l1) | qs_isnan_f32(m1) | ((l1 > 0.0f) & qs_is_nonfinite_f32(m1));
                if (j2 < NS) bad |= qs_is_nonfinite_f32(l2) | qs_isnan_f32(m2) | ((l2 > 0.0f) & qs_is_nonfinite_f32(m2));
                if (j3 < NS) bad |= qs_is_nonfinite_f32(l3) | qs_isnan_f32(m3) | ((l3 > 0.0f) & qs_is_nonfinite_f32(m3));
                if (l0 > 0.0f && m0 > M) M = m0;
                if (l1 > 0.0f && m1 > M) M = m1;
                if (l2 > 0.0f && m2 > M) M = m2;
                if (l3 > 0.0f && m3 > M) M = m3;
                const bool any_bad = simd_any(bad);
                M = qs_simd_max_nan_f32(M);

                const float w0 = (l0 > 0.0f) ? exp2(m0 - M) : 0.0f;
                const float w1 = (l1 > 0.0f) ? exp2(m1 - M) : 0.0f;
                const float w2 = (l2 > 0.0f) ? exp2(m2 - M) : 0.0f;
                const float w3 = (l3 > 0.0f) ? exp2(m3 - M) : 0.0f;
                if (j0 < NS) wts[j0] = w0;
                if (j1 < NS) wts[j1] = w1;
                if (j2 < NS) wts[j2] = w2;
                if (j3 < NS) wts[j3] = w3;

                float Z = 0.0f;
                Z += w0 * l0;
                Z += w1 * l1;
                Z += w2 * l2;
                Z += w3 * l3;
                Z = simd_sum(Z);
                if (lane == 0u) zsum[0] = (any_bad || qs_is_nonfinite_f32(Z)) ? qs_qnan_f32() : Z;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const device float* pa = pacc + pbase * BD + d;
            float a0 = 0.0f;
            float a1 = 0.0f;
            float a2 = 0.0f;
            float a3 = 0.0f;
            int j = 0;
            for (; j + 3 < NS; j += 4) {
                a0 = fma(wts[j + 0], pa[(long)(j + 0) * BD], a0);
                a1 = fma(wts[j + 1], pa[(long)(j + 1) * BD], a1);
                a2 = fma(wts[j + 2], pa[(long)(j + 2) * BD], a2);
                a3 = fma(wts[j + 3], pa[(long)(j + 3) * BD], a3);
            }
            if (j < NS) { a0 = fma(wts[j], pa[(long)j * BD], a0); ++j; }
            if (j < NS) { a1 = fma(wts[j], pa[(long)j * BD], a1); ++j; }
            if (j < NS) { a2 = fma(wts[j], pa[(long)j * BD], a2); }
            const float denom = zsum[0];
            const float num = (a0 + a1) + (a2 + a3);
            out[((long)hq * (long)qL + (long)s) * BD + d] = bfloat(
                qs_is_nonfinite_f32(denom)
                    ? qs_qnan_f32()
                    : qs_safe_div_or_zero_f32(num, (denom > 0.0f) ? denom : 0.0f));
            return;
        }

        float M = -INFINITY;
        bool bad = false;
        for (int j = 0; j < NS; ++j) {
            const float mj = pml[(pbase + j) * 2];
            const float lj = pml[(pbase + j) * 2 + 1];
            bad |= qs_is_nonfinite_f32(lj) | qs_isnan_f32(mj) | ((lj > 0.0f) & qs_is_nonfinite_f32(mj));
            if (lj > 0.0f && mj > M) M = mj;
        }
        float Z = 0.0f;
        float acc = 0.0f;
        for (int j = 0; j < NS; ++j) {
            const float lj = pml[(pbase + j) * 2 + 1];
            if (lj <= 0.0f) continue;
            const float w = exp2(pml[(pbase + j) * 2] - M);
            Z += w * lj;
            acc += w * pacc[(pbase + j) * BD + d];
        }
        out[((long)hq * (long)qL + (long)s) * BD + d] = bfloat(
            (bad || qs_is_nonfinite_f32(Z))
                ? qs_qnan_f32()
                : qs_safe_div_or_zero_f32(acc, (Z > 0.0f) ? Z : 0.0f));
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // TURBONAX_QSA_SMALL_S_MERGE_CORE_QKH_HPP
