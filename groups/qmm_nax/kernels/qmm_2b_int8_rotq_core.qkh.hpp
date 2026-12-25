// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Fused 1024-Block RHT + 128-Group INT8 Quantizer Core
// (`Qmm2bInt8RotqCore`).
//
// Computes `H_1024(signs * x_in)` rounded through `T` (`half` or `bfloat`), then quantizes
// its eight 128-groups in place into 4x4-transposed `int8` codes (`xq_out`), f32 group
// scales (`ascale_out`), and f32 code sums (`rsum_out`). Rows in `[m_live, m_pad)` become
// zeros.
//
// Bit-identical to TurboNAX v1 `src/qmm/qmm_int8_rotq.metal`.
// Threadgroup memory: 4,096 B (`1024 * sizeof(float)`). Zero stack allocas.

#ifndef QS_QMM_2B_INT8_ROTQ_CORE_QKH_HPP
#define QS_QMM_2B_INT8_ROTQ_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct Qmm2bRotqF16Loader {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    using elem_t = half;
#endif
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return 0.0f;
    }
};

struct Qmm2bRotqBf16Loader {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    using elem_t = bfloat;
#endif
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return 0.0f;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct Qmm2bInt8RotqCore {
    QS_STATIC_CONSTEXPR int kSmemBytes = 1024 * 4; // 4,096 B

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE void wht_step(thread float& a, thread float& b) {
        const float s = a + b;
        const float d = a - b;
        a = s;
        b = d;
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) qs_smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using T = typename Binding::in_t::elem_t;
        constexpr uint S = 4u;
        constexpr uint P = 8u;

        threadgroup float* tg = reinterpret_cast<threadgroup float*>(qs_smem);
        const uint m_live = p.qs__op_m_live;
        const int K = int(p.qs__op_k_dim);
        const int Kg = K >> 7;
        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        const uint col = QS_BLOCK_IDX_X() * 1024u;
        const uint row = QS_BLOCK_IDX_Y();
        const bool live = row < m_live;

        const device T* x = reinterpret_cast<const device T*>(b.qs__op_x_in);
        const device float* signs = reinterpret_cast<const device float*>(b.qs__op_signs);
        device int8_t* xq = reinterpret_cast<device int8_t*>(b.qs__op_xq_out);
        device float* ascale = reinterpret_cast<device float*>(b.qs__op_ascale_out);
        device float* rsum = reinterpret_cast<device float*>(b.qs__op_rsum_out);

        const device T* xr = x + size_t(live ? row : 0u) * size_t(K) + size_t(col);
        const uint i0 = (sg * P + 0u) * 32u + lane;
        const uint i1 = (sg * P + 1u) * 32u + lane;
        const uint i2 = (sg * P + 2u) * 32u + lane;
        const uint i3 = (sg * P + 3u) * 32u + lane;
        const uint i4 = (sg * P + 4u) * 32u + lane;
        const uint i5 = (sg * P + 5u) * 32u + lane;
        const uint i6 = (sg * P + 6u) * 32u + lane;
        const uint i7 = (sg * P + 7u) * 32u + lane;

        float v0 = live ? float(xr[i0]) * signs[col + i0] : 0.0f;
        float v1 = live ? float(xr[i1]) * signs[col + i1] : 0.0f;
        float v2 = live ? float(xr[i2]) * signs[col + i2] : 0.0f;
        float v3 = live ? float(xr[i3]) * signs[col + i3] : 0.0f;
        float v4 = live ? float(xr[i4]) * signs[col + i4] : 0.0f;
        float v5 = live ? float(xr[i5]) * signs[col + i5] : 0.0f;
        float v6 = live ? float(xr[i6]) * signs[col + i6] : 0.0f;
        float v7 = live ? float(xr[i7]) * signs[col + i7] : 0.0f;

        // 8-point WHT across p = 0..7 (h = 1, 2, 4).
        wht_step(v0, v1); wht_step(v2, v3); wht_step(v4, v5); wht_step(v6, v7);
        wht_step(v0, v2); wht_step(v1, v3); wht_step(v4, v6); wht_step(v5, v7);
        wht_step(v0, v4); wht_step(v1, v5); wht_step(v2, v6); wht_step(v3, v7);

        // 32-point WHT across simdgroup lanes.
        #pragma clang loop unroll(full)
        for (uint m = 1u; m < 32u; m <<= 1) {
            const float sgn = (lane & m) ? -1.0f : 1.0f;
            v0 = metal::fma(sgn, v0, metal::simd_shuffle_xor(v0, ushort(m)));
            v1 = metal::fma(sgn, v1, metal::simd_shuffle_xor(v1, ushort(m)));
            v2 = metal::fma(sgn, v2, metal::simd_shuffle_xor(v2, ushort(m)));
            v3 = metal::fma(sgn, v3, metal::simd_shuffle_xor(v3, ushort(m)));
            v4 = metal::fma(sgn, v4, metal::simd_shuffle_xor(v4, ushort(m)));
            v5 = metal::fma(sgn, v5, metal::simd_shuffle_xor(v5, ushort(m)));
            v6 = metal::fma(sgn, v6, metal::simd_shuffle_xor(v6, ushort(m)));
            v7 = metal::fma(sgn, v7, metal::simd_shuffle_xor(v7, ushort(m)));
        }

        tg[i0] = v0; tg[i1] = v1; tg[i2] = v2; tg[i3] = v3;
        tg[i4] = v4; tg[i5] = v5; tg[i6] = v6; tg[i7] = v7;
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const float scale = metal::rsqrt(1024.0f);

        // 4-point WHT across simdgroups for t = 0, 1.
        const uint p_a = sg;
        float w0a = tg[(0u * P + p_a) * 32u + lane];
        float w1a = tg[(1u * P + p_a) * 32u + lane];
        float w2a = tg[(2u * P + p_a) * 32u + lane];
        float w3a = tg[(3u * P + p_a) * 32u + lane];
        const float a0a = w0a + w1a, a1a = w0a - w1a, a2a = w2a + w3a, a3a = w2a - w3a;
        const float o00 = float(static_cast<T>((a0a + a2a) * scale));
        const float o01 = float(static_cast<T>((a1a + a3a) * scale));
        const float o02 = float(static_cast<T>((a0a - a2a) * scale));
        const float o03 = float(static_cast<T>((a1a - a3a) * scale));

        const uint p_b = sg + S;
        float w0b = tg[(0u * P + p_b) * 32u + lane];
        float w1b = tg[(1u * P + p_b) * 32u + lane];
        float w2b = tg[(2u * P + p_b) * 32u + lane];
        float w3b = tg[(3u * P + p_b) * 32u + lane];
        const float a0b = w0b + w1b, a1b = w0b - w1b, a2b = w2b + w3b, a3b = w2b - w3b;
        const float o10 = float(static_cast<T>((a0b + a2b) * scale));
        const float o11 = float(static_cast<T>((a1b + a3b) * scale));
        const float o12 = float(static_cast<T>((a0b - a2b) * scale));
        const float o13 = float(static_cast<T>((a1b - a3b) * scale));

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        tg[(0u * P + p_a) * 32u + lane] = o00;
        tg[(1u * P + p_a) * 32u + lane] = o01;
        tg[(2u * P + p_a) * 32u + lane] = o02;
        tg[(3u * P + p_a) * 32u + lane] = o03;
        tg[(0u * P + p_b) * 32u + lane] = o10;
        tg[(1u * P + p_b) * 32u + lane] = o11;
        tg[(2u * P + p_b) * 32u + lane] = o12;
        tg[(3u * P + p_b) * 32u + lane] = o13;
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint gg = 0u; gg < 2u; ++gg) {
            const uint gl = sg * 2u + gg;
            const float e0 = tg[gl * 128u + lane * 4u + 0u];
            const float e1 = tg[gl * 128u + lane * 4u + 1u];
            const float e2 = tg[gl * 128u + lane * 4u + 2u];
            const float e3 = tg[gl * 128u + lane * 4u + 3u];
            float a = metal::max(metal::max(metal::abs(e0), metal::abs(e1)),
                                 metal::max(metal::abs(e2), metal::abs(e3)));
            a = metal::simd_max(a);
            const float sc = metal::max(a / 127.0f, 1.0e-20f);

            const float q0 = metal::clamp(metal::rint(e0 / sc), -127.0f, 127.0f);
            const float q1 = metal::clamp(metal::rint(e1 / sc), -127.0f, 127.0f);
            const float q2 = metal::clamp(metal::rint(e2 / sc), -127.0f, 127.0f);
            const float q3 = metal::clamp(metal::rint(e3 / sc), -127.0f, 127.0f);

            const size_t gb = size_t(row) * size_t(K) + size_t(col) + size_t(gl) * 128u;
            const uint q_p0 = lane * 4u + 0u;
            const uint q_p1 = lane * 4u + 1u;
            const uint q_p2 = lane * 4u + 2u;
            const uint q_p3 = lane * 4u + 3u;
            xq[gb + (q_p0 & ~15u) + (q_p0 & 3u) * 4u + ((q_p0 >> 2) & 3u)] = static_cast<int8_t>(q0);
            xq[gb + (q_p1 & ~15u) + (q_p1 & 3u) * 4u + ((q_p1 >> 2) & 3u)] = static_cast<int8_t>(q1);
            xq[gb + (q_p2 & ~15u) + (q_p2 & 3u) * 4u + ((q_p2 >> 2) & 3u)] = static_cast<int8_t>(q2);
            xq[gb + (q_p3 & ~15u) + (q_p3 & 3u) * 4u + ((q_p3 >> 2) & 3u)] = static_cast<int8_t>(q3);

            const float rs = metal::simd_sum(((0.0f + q0) + q1) + q2 + q3);
            if (lane == 0u) {
                const size_t gi = size_t(row) * size_t(Kg) + size_t(col >> 7) + size_t(gl);
                ascale[gi] = sc;
                rsum[gi] = rs;
            }
        }
#else
        (void)b;
        (void)p;
        (void)qs_smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QMM_2B_INT8_ROTQ_CORE_QKH_HPP
