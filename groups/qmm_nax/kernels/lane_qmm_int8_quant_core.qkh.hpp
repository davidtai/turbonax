// SPDX-License-Identifier: Apache-2.0 AND MIT
// Portions adapted from Apple MLX mlx/backend/metal/kernels/quantized_nax.h,
// Copyright (c) 2023-2026 Apple Inc. (MIT License, see LICENSE-MIT and NOTICE).
//
// Composable Apple Metal 4.0 64-Group Activation INT8 Quantizer Core (`LaneQmmInt8QuantCore`).
//
// Quantizes `X[m_live, K]` (`bfloat16`) in 64-element groups into signed `int8` codes
// (`XQ[m_pad, K]`, even-first per 8 values for 4-bit weights or contiguous for 6/8-bit)
// and per-row f32 group scales & dequantized sums (`XS[m_pad, 2 * K / 64]`). Rows in
// `[m_live, m_pad)` quantize as zeros.
//
// Bit-identical to TurboNAX v1 `src/qmm/lane_qmm_int8_quant.metal`.
// Zero threadgroup memory, zero stack allocas.

#ifndef QS_LANE_QMM_INT8_QUANT_CORE_QKH_HPP
#define QS_LANE_QMM_INT8_QUANT_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
constant int  tnx_fc_lq_k    [[function_constant(17)]];
constant uint tnx_fc_lq_tg_x [[function_constant(18)]];
#endif

namespace qs_hooks {

struct LaneInt8QuantB4Loader {
    QS_STATIC_CONSTEXPR bool kEvenOdd = true;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return 0.0f;
    }
};

struct LaneInt8QuantB68Loader {
    QS_STATIC_CONSTEXPR bool kEvenOdd = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return 0.0f;
    }
};

struct LaneInt8QuantStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct LaneQmmInt8QuantCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        constexpr bool EVEN_ODD = Binding::in_t::kEvenOdd;
        constexpr short LANES = 8;

        const uint simd_lid = QS_HW_LANE_ID();
        const uint gid_x = QS_BLOCK_IDX_X() * tnx_fc_lq_tg_x + QS_HW_WARP_ID() * 32u + simd_lid;
        const int row = int(QS_BLOCK_IDX_Y());
        const int m_live = int(p.qs__op_m_live);
        const int K = tnx_fc_lq_k;
        const int KG = K >> 6;
        const int k = int(gid_x) * 8;
        const bool valid = k < K;
        const int64_t offset = int64_t(row) * K + k;

        const device bfloat* X = reinterpret_cast<const device bfloat*>(b.qs__op_x_in);
        device uint2* XQ_u2 = reinterpret_cast<device uint2*>(b.qs__op_xq_out);
        device float* XS = reinterpret_cast<device float*>(b.qs__op_xs_out);

        const metal::vec<bfloat, 8> v = (valid && row < m_live)
            ? *reinterpret_cast<const device metal::vec<bfloat, 8>*>(X + offset)
            : metal::vec<bfloat, 8>(0);

        float amax = 0.0f;
        #pragma clang loop unroll(full)
        for (short j = 0; j < 8; ++j) {
            amax = metal::max(amax, metal::abs(float(v[j])));
        }
        #pragma clang loop unroll(full)
        for (short o = 1; o < LANES; o *= 2) {
            amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(o)));
        }

        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        char4 lo, hi;
        int qsum = 0;
        #pragma clang loop unroll(full)
        for (short j = 0; j < 4; ++j) {
            const short l = EVEN_ODD ? (2 * j) : j;
            const short h = EVEN_ODD ? (2 * j + 1) : (4 + j);
            lo[j] = static_cast<char>(metal::rint(float(v[l]) * inv));
            hi[j] = static_cast<char>(metal::rint(float(v[h]) * inv));
            qsum += int(lo[j]) + int(hi[j]);
        }
        #pragma clang loop unroll(full)
        for (short o = 1; o < LANES; o *= 2) {
            qsum += metal::simd_shuffle_xor(qsum, ushort(o));
        }

        if (!valid) return;

        XQ_u2[offset >> 3] = uint2(as_type<uint>(lo), as_type<uint>(hi));
        if ((simd_lid & 7u) == 0u) {
            const float scale = amax / 127.0f;
            const int g = k >> 6;
            device float* xs = XS + int64_t(row) * 2 * KG;
            xs[g] = scale;
            xs[KG + g] = scale * float(qsum);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_LANE_QMM_INT8_QUANT_CORE_QKH_HPP
