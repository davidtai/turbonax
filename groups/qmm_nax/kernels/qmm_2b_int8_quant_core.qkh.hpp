// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 128-Group Activation INT8 Quantizer Core (`Qmm2bInt8QuantCore`).
//
// Quantizes `x_in [m_live, K]` (`half` or `bfloat`) into per-128-group signed int8 codes
// in the 4x4 transposed 16-block K order expected by `Qmm2bInt8GemmCore`, plus per-group
// f32 scales (`ascale = max(amax / 127.0f, 1e-20f)`) and code sums (`rsum = sum(xq)`).
// Rows in `[m_live, m_pad)` quantize as zeros.
//
// Bit-identical to TurboNAX v1 `src/qmm/qmm_int8_quant.metal`.
// Zero threadgroup memory, zero stack allocas.

#ifndef QS_QMM_2B_INT8_QUANT_CORE_QKH_HPP
#define QS_QMM_2B_INT8_QUANT_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct Qmm2bQuantF16Loader {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    using elem_t = half;
#endif
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return 0.0f;
    }
};

struct Qmm2bQuantBf16Loader {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    using elem_t = bfloat;
#endif
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return 0.0f;
    }
};

struct Qmm2bQuantStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct Qmm2bInt8QuantCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using T = typename Binding::in_t::elem_t;

        const uint m_live = p.qs__op_m_live;
        const int K = int(p.qs__op_k_dim);
        const int Kg = K >> 7;
        const uint g = QS_BLOCK_IDX_X();
        const uint row = QS_BLOCK_IDX_Y();
        const uint lane = QS_HW_LANE_ID();

        const device T* x = reinterpret_cast<const device T*>(b.qs__op_x_in);
        device int8_t* xq = reinterpret_cast<device int8_t*>(b.qs__op_xq_out);
        device float* ascale = reinterpret_cast<device float*>(b.qs__op_ascale_out);
        device float* rsum = reinterpret_cast<device float*>(b.qs__op_rsum_out);

        const bool live = row < m_live;
        const device T* xr = x + size_t(live ? row : 0u) * size_t(K) + size_t(g) * 128u;

        const float v0 = live ? float(xr[lane * 4u + 0u]) : 0.0f;
        const float v1 = live ? float(xr[lane * 4u + 1u]) : 0.0f;
        const float v2 = live ? float(xr[lane * 4u + 2u]) : 0.0f;
        const float v3 = live ? float(xr[lane * 4u + 3u]) : 0.0f;

        float a = metal::max(metal::max(metal::abs(v0), metal::abs(v1)),
                             metal::max(metal::abs(v2), metal::abs(v3)));
        a = metal::simd_max(a);
        const float sc = metal::max(a / 127.0f, 1.0e-20f);

        const float q0 = metal::clamp(metal::rint(v0 / sc), -127.0f, 127.0f);
        const float q1 = metal::clamp(metal::rint(v1 / sc), -127.0f, 127.0f);
        const float q2 = metal::clamp(metal::rint(v2 / sc), -127.0f, 127.0f);
        const float q3 = metal::clamp(metal::rint(v3 / sc), -127.0f, 127.0f);

        const size_t base = size_t(row) * size_t(K) + size_t(g) * 128u;
        const uint p0 = lane * 4u + 0u;
        const uint p1 = lane * 4u + 1u;
        const uint p2 = lane * 4u + 2u;
        const uint p3 = lane * 4u + 3u;
        xq[base + (p0 & ~15u) + (p0 & 3u) * 4u + ((p0 >> 2) & 3u)] = static_cast<int8_t>(q0);
        xq[base + (p1 & ~15u) + (p1 & 3u) * 4u + ((p1 >> 2) & 3u)] = static_cast<int8_t>(q1);
        xq[base + (p2 & ~15u) + (p2 & 3u) * 4u + ((p2 >> 2) & 3u)] = static_cast<int8_t>(q2);
        xq[base + (p3 & ~15u) + (p3 & 3u) * 4u + ((p3 >> 2) & 3u)] = static_cast<int8_t>(q3);

        const float rs = metal::simd_sum(((0.0f + q0) + q1) + q2 + q3);
        if (lane == 0u) {
            const size_t gi = size_t(row) * size_t(Kg) + size_t(g);
            ascale[gi] = sc;
            rsum[gi] = rs;
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QMM_2B_INT8_QUANT_CORE_QKH_HPP
