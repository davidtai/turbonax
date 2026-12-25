// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Narrow 2-Bit Group-128 NAX QMV Core (`QmvNax2NarrowCore`).
//
// Computes `y[M, N] = x[M, K] @ dequant_2b_g128(w_q, scales, biases)^T` in `float16` or
// `bfloat16` using 4 simdgroups per threadgroup (two 32-column halves, two SGs splitting K
// per half) with double-buffered 64-byte weight lines via `simd_shuffle` and inline
// dequantization straight into a 16x32x16 `matmul2d` cooperative tensor.
//
// Zero-overhead KGDAG decomposition:
//   - `in` slot (`Loader`): dtype + dequant-path trait (`QmvNax2F16HdqLoader`,
//     `QmvNax2F16F32dqLoader`, `QmvNax2Bf16Loader`).
//   - `store` slot (`Store`): output element dtype (`QmvNax2StoreF16`, `QmvNax2StoreBf16`).
//   - Runtime parameters carry `(m_dim, n_dim, k_dim)` (`k_dim % 128 == 0`, `n_dim % 32 == 0`).
//
// Bit-identical to TurboNAX v1 `src/qmm/qmv_nax2_narrow.metal`.
// Threadgroup memory: 4,096 B (`2 * 16 * 32 * sizeof(float)`). Zero stack allocas.

#ifndef QS_QMV_NAX2_NARROW_CORE_QKH_HPP
#define QS_QMV_NAX2_NARROW_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct QmvNax2F16HdqLoader {
    QS_STATIC_CONSTEXPR bool kHdq = true;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    using elem_t = half;
#endif
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return 0.0f;
    }
};

struct QmvNax2F16F32dqLoader {
    QS_STATIC_CONSTEXPR bool kHdq = false;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    using elem_t = half;
#endif
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return 0.0f;
    }
};

struct QmvNax2Bf16Loader {
    QS_STATIC_CONSTEXPR bool kHdq = false;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    using elem_t = bfloat;
#endif
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return 0.0f;
    }
};

struct QmvNax2StoreF16 {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    using elem_t = half;
#endif
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }
};

struct QmvNax2StoreBf16 {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    using elem_t = bfloat;
#endif
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct QmvNax2NarrowCore {
    QS_STATIC_CONSTEXPR int kSmemBytes = 2 * 16 * 32 * 4; // 4,096 B

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE uint4 load_block_line(
        const device uint32_t* w,
        int wrow,
        int k_w,
        uint ks,
        ushort wq,
        int i
    ) {
        const int gb = 2 * (int(ks) + 2 * i);
        return *(reinterpret_cast<const device uint4*>(w + size_t(wrow) * size_t(k_w) + size_t(gb) * 8u) + wq);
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
        using namespace mpp::tensor_ops;
        using Loader = typename Binding::in_t;
        using T = typename Loader::elem_t;
        constexpr bool HDQ = Loader::kHdq;
        constexpr int GS = 128;

        const int M = int(p.qs__op_m_dim);
        const int N = int(p.qs__op_n_dim);
        const int K = int(p.qs__op_k_dim);
        const int K_w = K >> 4;   // uint32 words per weight row (16 2-bit codes / word)
        const int K_g = K >> 7;   // groups of 128

        const device T* x = reinterpret_cast<const device T*>(b.qs__op_x_in);
        const device uint32_t* w = reinterpret_cast<const device uint32_t*>(b.qs__op_w_q);
        const device T* scales = reinterpret_cast<const device T*>(b.qs__op_scales);
        const device T* biases = reinterpret_cast<const device T*>(b.qs__op_biases);
        device T* y = reinterpret_cast<device T*>(b.qs__op_y_out);

        threadgroup float* red_all = reinterpret_cast<threadgroup float*>(qs_smem);
        const uint simd_lid = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        const uint cb = sg >> 1;
        const uint ks = sg & 1u;
        threadgroup float* red = red_all + cb * (16u * 32u);

        const int col0 = int(QS_BLOCK_IDX_X()) * 64 + 32 * int(cb);
        const int m0 = int(QS_BLOCK_IDX_Y()) * 16;
        const int rows = metal::min(M - m0, 16);

        // Fragment coordinates (elements 0..3 at (fm, fn..fn+3), 4..7 at (fm + 8, fn..fn+3)).
        const short qid = short(simd_lid >> 2);
        const short fm = ((qid & 4) | short((simd_lid >> 1) & 3));
        const short fn = ((qid & 2) | short(simd_lid & 1)) * 4;
        const ushort bsh = ushort(8 * (fn >> 2));

        const int wrow0 = metal::min(col0 + int(fm) + 0, N - 1);
        const int wrow1 = metal::min(col0 + int(fm) + 8, N - 1);
        const int wrow2 = metal::min(col0 + int(fm) + 16, N - 1);
        const int wrow3 = metal::min(col0 + int(fm) + 24, N - 1);

        const device T* xa0 = x + size_t(m0 + metal::min(int(fm), rows - 1)) * size_t(K) + size_t(fn);
        const device T* xa1 = x + size_t(m0 + metal::min(int(fm) + 8, rows - 1)) * size_t(K) + size_t(fn);

        constexpr auto desc = matmul2d_descriptor(
            16, 32, 16, false, true, true,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, metal::execution_simdgroup> gemm_op;
        auto ct_a = gemm_op.template get_left_input_cooperative_tensor<T, T, float>();
        auto ct_b = gemm_op.template get_right_input_cooperative_tensor<T, T, float>();
        auto ct_c = gemm_op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(ct_a)>,
            metal::remove_addrspace_t<decltype(ct_b)>, float>();
        #pragma clang loop unroll(full)
        for (short i = 0; i < 16; ++i) ct_c[i] = 0.0f;

        const ushort wq = ushort(fn >> 2);
        const ushort qlane0 = ushort((simd_lid & ~0x9u) | 0u | (0u << 3));
        const ushort qlane1 = ushort((simd_lid & ~0x9u) | 1u | (0u << 3));
        const ushort qlane2 = ushort((simd_lid & ~0x9u) | 0u | (1u << 3));
        const ushort qlane3 = ushort((simd_lid & ~0x9u) | 1u | (1u << 3));

        const int n_blocks_total = (K_g + 1) / 2;
        const int my_blocks = metal::max((n_blocks_total - int(ks) + 1) / 2, 0);

        uint4 r0_0 = uint4(0), r0_1 = uint4(0), r0_2 = uint4(0), r0_3 = uint4(0);
        uint4 r1_0 = uint4(0), r1_1 = uint4(0), r1_2 = uint4(0), r1_3 = uint4(0);
        if (0 < my_blocks) {
            r0_0 = load_block_line(w, wrow0, K_w, ks, wq, 0);
            r0_1 = load_block_line(w, wrow1, K_w, ks, wq, 0);
            r0_2 = load_block_line(w, wrow2, K_w, ks, wq, 0);
            r0_3 = load_block_line(w, wrow3, K_w, ks, wq, 0);
        }
        if (1 < my_blocks) {
            r1_0 = load_block_line(w, wrow0, K_w, ks, wq, 1);
            r1_1 = load_block_line(w, wrow1, K_w, ks, wq, 1);
            r1_2 = load_block_line(w, wrow2, K_w, ks, wq, 1);
            r1_3 = load_block_line(w, wrow3, K_w, ks, wq, 1);
        }

        for (int i = 0; i < my_blocks; ++i) {
            const int gb = 2 * (int(ks) + 2 * i);
            #pragma clang loop unroll(full)
            for (int gh = 0; gh < 2; ++gh) {
                const int g = gb + gh;
                if (g >= K_g) break;

                const size_t o0 = size_t(wrow0) * size_t(K_g) + size_t(g);
                const size_t o1 = size_t(wrow1) * size_t(K_g) + size_t(g);
                const size_t o2 = size_t(wrow2) * size_t(K_g) + size_t(g);
                const size_t o3 = size_t(wrow3) * size_t(K_g) + size_t(g);

                half2 hs0 = half2(0.0h), hs1 = half2(0.0h), hs2 = half2(0.0h), hs3 = half2(0.0h);
                half2 hb0 = half2(0.0h), hb1 = half2(0.0h), hb2 = half2(0.0h), hb3 = half2(0.0h);
                float sv0 = 0.0f, bz0 = 0.0f, sv1 = 0.0f, bz1 = 0.0f;
                float sv2 = 0.0f, bz2 = 0.0f, sv3 = 0.0f, bz3 = 0.0f;
                if constexpr (HDQ) {
                    hs0 = half2(half(scales[o0]));
                    hs1 = half2(half(scales[o1]));
                    hs2 = half2(half(scales[o2]));
                    hs3 = half2(half(scales[o3]));
                    hb0 = half2(half(biases[o0]));
                    hb1 = half2(half(biases[o1]));
                    hb2 = half2(half(biases[o2]));
                    hb3 = half2(half(biases[o3]));
                } else {
                    sv0 = float(scales[o0]); bz0 = float(biases[o0]);
                    sv1 = float(scales[o1]); bz1 = float(biases[o1]);
                    sv2 = float(scales[o2]); bz2 = float(biases[o2]);
                    sv3 = float(scales[o3]); bz3 = float(biases[o3]);
                }

                #pragma clang loop unroll(full)
                for (int st8 = 0; st8 < 8; ++st8) {
                    const int st = gh * 8 + st8;
                    const int k = g * GS + st8 * 16;
                    const ushort ql = (st >> 2) == 0 ? qlane0
                                    : (st >> 2) == 1 ? qlane1
                                    : (st >> 2) == 2 ? qlane2 : qlane3;
                    const int wi = st & 3;

                    const uint w0 = metal::simd_shuffle(r0_0[wi], ql);
                    const uint w1 = metal::simd_shuffle(r0_1[wi], ql);
                    const uint w2 = metal::simd_shuffle(r0_2[wi], ql);
                    const uint w3 = metal::simd_shuffle(r0_3[wi], ql);

                    const uint by0 = (w0 >> bsh) & 0xffu;
                    const uint by1 = (w1 >> bsh) & 0xffu;
                    const uint by2 = (w2 >> bsh) & 0xffu;
                    const uint by3 = (w3 >> bsh) & 0xffu;

                    if constexpr (HDQ) {
                        const uint u0 = by0 | (by0 << 14);
                        const half2 d0a = metal::fma(as_type<half2>((u0 & 0x00030003u) | 0x64006400u) - half2(1024.0h), hs0, hb0);
                        const half2 d0b = metal::fma(as_type<half2>(((u0 >> 4) & 0x00030003u) | 0x64006400u) - half2(1024.0h), hs0, hb0);
                        ct_b[0] = T(d0a.x); ct_b[1] = T(d0a.y); ct_b[2] = T(d0b.x); ct_b[3] = T(d0b.y);

                        const uint u1 = by1 | (by1 << 14);
                        const half2 d1a = metal::fma(as_type<half2>((u1 & 0x00030003u) | 0x64006400u) - half2(1024.0h), hs1, hb1);
                        const half2 d1b = metal::fma(as_type<half2>(((u1 >> 4) & 0x00030003u) | 0x64006400u) - half2(1024.0h), hs1, hb1);
                        ct_b[4] = T(d1a.x); ct_b[5] = T(d1a.y); ct_b[6] = T(d1b.x); ct_b[7] = T(d1b.y);

                        const uint u2 = by2 | (by2 << 14);
                        const half2 d2a = metal::fma(as_type<half2>((u2 & 0x00030003u) | 0x64006400u) - half2(1024.0h), hs2, hb2);
                        const half2 d2b = metal::fma(as_type<half2>(((u2 >> 4) & 0x00030003u) | 0x64006400u) - half2(1024.0h), hs2, hb2);
                        ct_b[8] = T(d2a.x); ct_b[9] = T(d2a.y); ct_b[10] = T(d2b.x); ct_b[11] = T(d2b.y);

                        const uint u3 = by3 | (by3 << 14);
                        const half2 d3a = metal::fma(as_type<half2>((u3 & 0x00030003u) | 0x64006400u) - half2(1024.0h), hs3, hb3);
                        const half2 d3b = metal::fma(as_type<half2>(((u3 >> 4) & 0x00030003u) | 0x64006400u) - half2(1024.0h), hs3, hb3);
                        ct_b[12] = T(d3a.x); ct_b[13] = T(d3a.y); ct_b[14] = T(d3b.x); ct_b[15] = T(d3b.y);
                    } else {
                        ct_b[0]  = T(sv0 * float(by0 & 0x03u) + bz0);
                        ct_b[1]  = T((sv0 * 0.25f) * float(by0 & 0x0cu) + bz0);
                        ct_b[2]  = T((sv0 * 0.0625f) * float(by0 & 0x30u) + bz0);
                        ct_b[3]  = T((sv0 * 0.015625f) * float(by0 & 0xc0u) + bz0);

                        ct_b[4]  = T(sv1 * float(by1 & 0x03u) + bz1);
                        ct_b[5]  = T((sv1 * 0.25f) * float(by1 & 0x0cu) + bz1);
                        ct_b[6]  = T((sv1 * 0.0625f) * float(by1 & 0x30u) + bz1);
                        ct_b[7]  = T((sv1 * 0.015625f) * float(by1 & 0xc0u) + bz1);

                        ct_b[8]  = T(sv2 * float(by2 & 0x03u) + bz2);
                        ct_b[9]  = T((sv2 * 0.25f) * float(by2 & 0x0cu) + bz2);
                        ct_b[10] = T((sv2 * 0.0625f) * float(by2 & 0x30u) + bz2);
                        ct_b[11] = T((sv2 * 0.015625f) * float(by2 & 0xc0u) + bz2);

                        ct_b[12] = T(sv3 * float(by3 & 0x03u) + bz3);
                        ct_b[13] = T((sv3 * 0.25f) * float(by3 & 0x0cu) + bz3);
                        ct_b[14] = T((sv3 * 0.0625f) * float(by3 & 0x30u) + bz3);
                        ct_b[15] = T((sv3 * 0.015625f) * float(by3 & 0xc0u) + bz3);
                    }

                    #pragma clang loop unroll(full)
                    for (int q = 0; q < 4; ++q) {
                        ct_a[q] = xa0[k + q];
                        ct_a[4 + q] = xa1[k + q];
                    }
                    gemm_op.run(ct_a, ct_b, ct_c);
                }
            }
            r0_0 = r1_0; r0_1 = r1_1; r0_2 = r1_2; r0_3 = r1_3;
            if (i + 2 < my_blocks) {
                r1_0 = load_block_line(w, wrow0, K_w, ks, wq, i + 2);
                r1_1 = load_block_line(w, wrow1, K_w, ks, wq, i + 2);
                r1_2 = load_block_line(w, wrow2, K_w, ks, wq, i + 2);
                r1_3 = load_block_line(w, wrow3, K_w, ks, wq, i + 2);
            }
        }

        metal::vec<float, 8> C0, C1;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            C0[i] = ct_c[i];
            C1[i] = ct_c[8 + i];
        }
        if (ks == 1u) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 8; ++i) {
                red[size_t(i) * 32u + simd_lid] = C0[i];
                red[size_t(8 + i) * 32u + simd_lid] = C1[i];
            }
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (ks != 0u) return;

        #pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
            C0[i] += red[size_t(i) * 32u + simd_lid];
            C1[i] += red[size_t(8 + i) * 32u + simd_lid];
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < 8; ++i) {
            const int v = int(fm) + (i / 4) * 8;
            const int c = col0 + int(fn) + (i % 4);
            if (v < rows) {
                if (c < N) y[size_t(m0 + v) * size_t(N) + size_t(c)] = static_cast<T>(C0[i]);
                if (c + 16 < N) y[size_t(m0 + v) * size_t(N) + size_t(c + 16)] = static_cast<T>(C1[i]);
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

#endif // QS_QMV_NAX2_NARROW_CORE_QKH_HPP
