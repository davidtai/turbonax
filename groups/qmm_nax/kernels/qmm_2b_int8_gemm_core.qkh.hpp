// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Lossy 2-Bit Group-128 INT8-Activation NAX GEMM Core
// (`Qmm2bInt8GemmCore`).
//
// Computes `y[m_pad, N] = xq[m_pad, K] @ dequant_2b_g128(w_q, scales_t, biases_t)^T`
// using 4 simdgroups per threadgroup, each running one 32x32x128 int8 `matmul2d` per
// 128-group with register-staged 2-bit -> int8 code unpacking (matching the 4x4 K
// transpose applied by `Qmm2bInt8QuantCore` / `Qmm2bInt8RotqCore`).
//
// Zero-overhead KGDAG decomposition:
//   - `in` slot (`Loader`): compile-time `(ScaleT, kNeg)` trait struct (`half`/`bfloat`
//     transposed scales/biases, ternary `bias == -scale` fast epilogue `kNeg`).
//   - `store` slot (`Store`): output element type (`half` or `bfloat`).
//   - Runtime parameters carry `(m_pad, n_dim, k_dim, full_n)` (`m_pad % 32 == 0`,
//     `k_dim % 128 == 0`, `full_n = (n_dim % 128 == 0)`).
//
// Bit-identical to TurboNAX v1 `src/qmm/qmm_int8.metal`.
// Zero threadgroup memory, zero stack allocas (writes `bT` elements directly without `&bT`).

#ifndef QS_QMM_2B_INT8_GEMM_CORE_QKH_HPP
#define QS_QMM_2B_INT8_GEMM_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#define QS_DEFINE_QMM2B_GEMM_LOADER(Name, ScaleType, NegVal) \
    struct Name { \
        QS_STATIC_CONSTEXPR bool kNeg = NegVal; \
        using scale_t = ScaleType; \
        template <typename CtxT> \
        static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { \
            (void)ctx; \
            return 0.0f; \
        } \
    }
#else
#define QS_DEFINE_QMM2B_GEMM_LOADER(Name, ScaleType, NegVal) \
    struct Name { \
        QS_STATIC_CONSTEXPR bool kNeg = NegVal; \
        template <typename CtxT> \
        static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { \
            (void)ctx; \
            return 0.0f; \
        } \
    }
#endif

QS_DEFINE_QMM2B_GEMM_LOADER(Qmm2bGemmStF16GenLoader, half, false);
QS_DEFINE_QMM2B_GEMM_LOADER(Qmm2bGemmStF16NegLoader, half, true);
QS_DEFINE_QMM2B_GEMM_LOADER(Qmm2bGemmStBf16GenLoader, bfloat, false);
QS_DEFINE_QMM2B_GEMM_LOADER(Qmm2bGemmStBf16NegLoader, bfloat, true);

#undef QS_DEFINE_QMM2B_GEMM_LOADER

struct Qmm2bGemmStoreF16 {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    using out_t = half;
#endif
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }
};

struct Qmm2bGemmStoreBf16 {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    using out_t = bfloat;
#endif
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct Qmm2bInt8GemmCore {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename BT>
    static QS_DEVICE QS_FORCEINLINE void write_word4(thread BT& bT, short word_idx, uint32_t v) {
        const char4 bytes = as_type<char4>(v);
        bT[word_idx * 4 + 0] = bytes.x;
        bT[word_idx * 4 + 1] = bytes.y;
        bT[word_idx * 4 + 2] = bytes.z;
        bT[word_idx * 4 + 3] = bytes.w;
    }

    template <bool NEG, typename CT>
    static QS_DEVICE QS_FORCEINLINE float4 accum_quad(
        float4 acc,
        thread const CT& cT,
        short base_i,
        float4 sv,
        float4 bv,
        float av,
        float rv
    ) {
        const float4 c = float4(
            float(cT[base_i + 0]),
            float(cT[base_i + 1]),
            float(cT[base_i + 2]),
            float(cT[base_i + 3]));
        if constexpr (NEG) {
            return metal::fma(sv, metal::fma(float4(av), c, float4(-rv)), acc);
        } else {
            const float4 t = metal::fma(sv, c, bv * rv);
            return metal::fma(float4(av), t, acc);
        }
    }

    template <typename T>
    static QS_DEVICE QS_FORCEINLINE void store_quad(
        device T* y,
        int mm,
        int nn,
        int N,
        bool full_n,
        float4 v
    ) {
        if (full_n) {
            *reinterpret_cast<device metal::vec<T, 4>*>(y + size_t(mm) * size_t(N) + size_t(nn)) =
                metal::vec<T, 4>(T(v.x), T(v.y), T(v.z), T(v.w));
        } else {
            if (nn + 0 < N) y[size_t(mm) * size_t(N) + size_t(nn + 0)] = static_cast<T>(v.x);
            if (nn + 1 < N) y[size_t(mm) * size_t(N) + size_t(nn + 1)] = static_cast<T>(v.y);
            if (nn + 2 < N) y[size_t(mm) * size_t(N) + size_t(nn + 2)] = static_cast<T>(v.z);
            if (nn + 3 < N) y[size_t(mm) * size_t(N) + size_t(nn + 3)] = static_cast<T>(v.w);
        }
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace mpp::tensor_ops;
        using Loader = typename Binding::in_t;
        using Store = typename Binding::store_t;
        using ST = typename Loader::scale_t;
        using T = typename Store::out_t;
        constexpr bool NEG = Loader::kNeg;

        const int m_pad = int(p.qs__op_m_pad);
        const int N = int(p.qs__op_n_dim);
        const int K = int(p.qs__op_k_dim);
        const bool full_n = (p.qs__op_full_n != 0u);
        const int Kg = K >> 7;
        const size_t k_w = size_t(K >> 4);

        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        const int ms = int(QS_BLOCK_IDX_Y()) * 32;
        const int ns = int(QS_BLOCK_IDX_X()) * 128 + 32 * int(sg);

        const device int8_t* xq = reinterpret_cast<const device int8_t*>(b.qs__op_xq_in);
        const device uint32_t* w = reinterpret_cast<const device uint32_t*>(b.qs__op_w_q);
        const device ST* scales = reinterpret_cast<const device ST*>(b.qs__op_scales_t);
        const device ST* biases = reinterpret_cast<const device ST*>(b.qs__op_biases_t);
        const device float* ascale = reinterpret_cast<const device float*>(b.qs__op_ascale_in);
        const device float* rsum = reinterpret_cast<const device float*>(b.qs__op_rsum_in);
        device T* y = reinterpret_cast<device T*>(b.qs__op_y_out);

        constexpr auto desc = matmul2d_descriptor(
            32, 32, 128, false, true, false,
            matmul2d_descriptor::mode::multiply);
        matmul2d<desc, metal::execution_simdgroup> op;

        metal::tensor<device int8_t, metal::dextents<int, 2>, metal::tensor_inline> A(
            const_cast<device int8_t*>(xq),
            metal::dextents<int, 2>(K, m_pad));
        auto bT = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        auto tA0 = A.template slice<128, 32>(0, ms);
        auto cT = op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(tA0)>,
            metal::remove_addrspace_t<decltype(bT)>, int32_t>();

        const int fm = int(((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u));
        const int fn = int((((lane >> 3) & 1u) * 2u + (lane & 1u)) * 4u);
        const int nb = ns + fn;
        const int mb = ms + fm;

        // 8 float4 accumulators matching i = 0..31 in chunks of 4:
        //   idx 0: i=0..3   (nh=0, mh=0 -> mm=mb+0,  nn=nb+0)
        //   idx 1: i=4..7   (nh=0, mh=1 -> mm=mb+8,  nn=nb+0)
        //   idx 2: i=8..11  (nh=1, mh=0 -> mm=mb+0,  nn=nb+16)
        //   idx 3: i=12..15 (nh=1, mh=1 -> mm=mb+8,  nn=nb+16)
        //   idx 4: i=16..19 (nh=0, mh=2 -> mm=mb+16, nn=nb+0)
        //   idx 5: i=20..23 (nh=0, mh=3 -> mm=mb+24, nn=nb+0)
        //   idx 6: i=24..27 (nh=1, mh=2 -> mm=mb+16, nn=nb+16)
        //   idx 7: i=28..31 (nh=1, mh=3 -> mm=mb+24, nn=nb+16)
        float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f), acc3 = float4(0.0f);
        float4 acc4 = float4(0.0f), acc5 = float4(0.0f), acc6 = float4(0.0f), acc7 = float4(0.0f);

        const int nl = int(((lane >> 1) & 3u) + 4u * ((lane >> 4) & 1u));
        const uint sh = 2u * ((lane & 1u) + 2u * ((lane >> 3) & 1u));
        const device uint4* wc0 = reinterpret_cast<const device uint4*>(w + size_t(metal::min(ns + nl + 0, N - 1)) * k_w);
        const device uint4* wc1 = reinterpret_cast<const device uint4*>(w + size_t(metal::min(ns + nl + 8, N - 1)) * k_w);
        const device uint4* wc2 = reinterpret_cast<const device uint4*>(w + size_t(metal::min(ns + nl + 16, N - 1)) * k_w);
        const device uint4* wc3 = reinterpret_cast<const device uint4*>(w + size_t(metal::min(ns + nl + 24, N - 1)) * k_w);

        const size_t mr0 = size_t(mb + 0) * size_t(Kg);
        const size_t mr1 = size_t(mb + 8) * size_t(Kg);
        const size_t mr2 = size_t(mb + 16) * size_t(Kg);
        const size_t mr3 = size_t(mb + 24) * size_t(Kg);

        for (int g = 0; g < Kg; ++g) {
            const uint4 lo0 = wc0[2 * g + 0], hi0 = wc0[2 * g + 1];
            const uint4 lo1 = wc1[2 * g + 0], hi1 = wc1[2 * g + 1];
            const uint4 lo2 = wc2[2 * g + 0], hi2 = wc2[2 * g + 1];
            const uint4 lo3 = wc3[2 * g + 0], hi3 = wc3[2 * g + 1];

            write_word4(bT,  0, (lo0.x >> sh) & 0x03030303u);
            write_word4(bT,  4, (lo0.y >> sh) & 0x03030303u);
            write_word4(bT,  8, (lo0.z >> sh) & 0x03030303u);
            write_word4(bT, 12, (lo0.w >> sh) & 0x03030303u);
            write_word4(bT, 16, (hi0.x >> sh) & 0x03030303u);
            write_word4(bT, 20, (hi0.y >> sh) & 0x03030303u);
            write_word4(bT, 24, (hi0.z >> sh) & 0x03030303u);
            write_word4(bT, 28, (hi0.w >> sh) & 0x03030303u);

            write_word4(bT,  1, (lo1.x >> sh) & 0x03030303u);
            write_word4(bT,  5, (lo1.y >> sh) & 0x03030303u);
            write_word4(bT,  9, (lo1.z >> sh) & 0x03030303u);
            write_word4(bT, 13, (lo1.w >> sh) & 0x03030303u);
            write_word4(bT, 17, (hi1.x >> sh) & 0x03030303u);
            write_word4(bT, 21, (hi1.y >> sh) & 0x03030303u);
            write_word4(bT, 25, (hi1.z >> sh) & 0x03030303u);
            write_word4(bT, 29, (hi1.w >> sh) & 0x03030303u);

            write_word4(bT,  2, (lo2.x >> sh) & 0x03030303u);
            write_word4(bT,  6, (lo2.y >> sh) & 0x03030303u);
            write_word4(bT, 10, (lo2.z >> sh) & 0x03030303u);
            write_word4(bT, 14, (lo2.w >> sh) & 0x03030303u);
            write_word4(bT, 18, (hi2.x >> sh) & 0x03030303u);
            write_word4(bT, 22, (hi2.y >> sh) & 0x03030303u);
            write_word4(bT, 26, (hi2.z >> sh) & 0x03030303u);
            write_word4(bT, 30, (hi2.w >> sh) & 0x03030303u);

            write_word4(bT,  3, (lo3.x >> sh) & 0x03030303u);
            write_word4(bT,  7, (lo3.y >> sh) & 0x03030303u);
            write_word4(bT, 11, (lo3.z >> sh) & 0x03030303u);
            write_word4(bT, 15, (lo3.w >> sh) & 0x03030303u);
            write_word4(bT, 19, (hi3.x >> sh) & 0x03030303u);
            write_word4(bT, 23, (hi3.y >> sh) & 0x03030303u);
            write_word4(bT, 27, (hi3.z >> sh) & 0x03030303u);
            write_word4(bT, 31, (hi3.w >> sh) & 0x03030303u);

            auto tA = A.template slice<128, 32>(g * 128, ms);
            op.run(tA, bT, cT);

            float4 sv0, sv1, bv0, bv1;
            const size_t g_off = size_t(g) * size_t(N);
            if (full_n) {
                sv0 = float4(*reinterpret_cast<const device metal::vec<ST, 4>*>(scales + g_off + size_t(nb)));
                sv1 = float4(*reinterpret_cast<const device metal::vec<ST, 4>*>(scales + g_off + size_t(nb + 16)));
                if constexpr (NEG) {
                    bv0 = float4(0.0f);
                    bv1 = float4(0.0f);
                } else {
                    bv0 = float4(*reinterpret_cast<const device metal::vec<ST, 4>*>(biases + g_off + size_t(nb)));
                    bv1 = float4(*reinterpret_cast<const device metal::vec<ST, 4>*>(biases + g_off + size_t(nb + 16)));
                }
            } else {
                const size_t e00 = g_off + size_t(metal::min(nb + 0, N - 1));
                const size_t e01 = g_off + size_t(metal::min(nb + 1, N - 1));
                const size_t e02 = g_off + size_t(metal::min(nb + 2, N - 1));
                const size_t e03 = g_off + size_t(metal::min(nb + 3, N - 1));
                const size_t e10 = g_off + size_t(metal::min(nb + 16, N - 1));
                const size_t e11 = g_off + size_t(metal::min(nb + 17, N - 1));
                const size_t e12 = g_off + size_t(metal::min(nb + 18, N - 1));
                const size_t e13 = g_off + size_t(metal::min(nb + 19, N - 1));
                sv0 = float4(float(scales[e00]), float(scales[e01]), float(scales[e02]), float(scales[e03]));
                sv1 = float4(float(scales[e10]), float(scales[e11]), float(scales[e12]), float(scales[e13]));
                if constexpr (NEG) {
                    bv0 = float4(0.0f);
                    bv1 = float4(0.0f);
                } else {
                    bv0 = float4(float(biases[e00]), float(biases[e01]), float(biases[e02]), float(biases[e03]));
                    bv1 = float4(float(biases[e10]), float(biases[e11]), float(biases[e12]), float(biases[e13]));
                }
            }

            const float av0 = ascale[mr0 + size_t(g)];
            const float av1 = ascale[mr1 + size_t(g)];
            const float av2 = ascale[mr2 + size_t(g)];
            const float av3 = ascale[mr3 + size_t(g)];
            float rv0 = rsum[mr0 + size_t(g)];
            float rv1 = rsum[mr1 + size_t(g)];
            float rv2 = rsum[mr2 + size_t(g)];
            float rv3 = rsum[mr3 + size_t(g)];
            if constexpr (NEG) {
                rv0 *= av0;
                rv1 *= av1;
                rv2 *= av2;
                rv3 *= av3;
            }

            acc0 = accum_quad<NEG>(acc0, cT,  0, sv0, bv0, av0, rv0);
            acc1 = accum_quad<NEG>(acc1, cT,  4, sv0, bv0, av1, rv1);
            acc2 = accum_quad<NEG>(acc2, cT,  8, sv1, bv1, av0, rv0);
            acc3 = accum_quad<NEG>(acc3, cT, 12, sv1, bv1, av1, rv1);
            acc4 = accum_quad<NEG>(acc4, cT, 16, sv0, bv0, av2, rv2);
            acc5 = accum_quad<NEG>(acc5, cT, 20, sv0, bv0, av3, rv3);
            acc6 = accum_quad<NEG>(acc6, cT, 24, sv1, bv1, av2, rv2);
            acc7 = accum_quad<NEG>(acc7, cT, 28, sv1, bv1, av3, rv3);
        }

        store_quad(y, mb +  0, nb +  0, N, full_n, acc0);
        store_quad(y, mb +  8, nb +  0, N, full_n, acc1);
        store_quad(y, mb +  0, nb + 16, N, full_n, acc2);
        store_quad(y, mb +  8, nb + 16, N, full_n, acc3);
        store_quad(y, mb + 16, nb +  0, N, full_n, acc4);
        store_quad(y, mb + 24, nb +  0, N, full_n, acc5);
        store_quad(y, mb + 16, nb + 16, N, full_n, acc6);
        store_quad(y, mb + 24, nb + 16, N, full_n, acc7);
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QMM_2B_INT8_GEMM_CORE_QKH_HPP
