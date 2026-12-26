// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Verify QMM NAX m16 Tile Core (`VqmmNaxM16Core`).
//
// Computes `y[16, N] = x[16, K] @ dequant(w_q, scales, biases)^T` over affine-quantized
// weights (`BITS in {4, 5, 6, 8}`, `GS in {32, 64, 128}`) in `bfloat` or `half`.
//
// Zero-overhead KGDAG decomposition:
//   - `in` slot (`Loader`): compile-time bit-width unpack hook (`VqmmBits{4,5,6,8}Loader`).
//   - `store` slot (`Store`): output/activation element dtype hook (`VqmmStore{Bf16,F16}`).
//   - Model-fixed `(n_dim, k_dim, gs_shift)` are bound via fail-closed Metal `[[function_constant]]`s
//     (`k_dim % 128 == 0`, `n_dim % 32 == 0`); runtime `Params` is empty.
//
// Threadgroup: 256 threads = 8 simdgroups. Each SG owns a `K / 8` slice, stages a 16x32
// dequantized B tile in shared memory, runs 16x32x16 `matmul2d` into FP32 accumulators,
// and reduces the 8 partial tiles in exact balanced binary tree order:
//   `((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7))`.
//
// Bit-identical to TurboNAX v1 `src/linear/vqmm_nax.metal`.
// Threadgroup memory: 24,576 B (`8 * (16*32*2 + 16*32*4)`). Zero stack allocas.

#ifndef QS_VQMM_NAX_M16_CORE_QKH_HPP
#define QS_VQMM_NAX_M16_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
constant int  tnx_fc_vqmm_n        [[function_constant(0)]];
constant int  tnx_fc_vqmm_k        [[function_constant(1)]];
constant uint tnx_fc_vqmm_gs_shift [[function_constant(2)]];
#endif

namespace qs_hooks {

template <int Bits>
struct VqmmBitsLoaderImpl {
    QS_STATIC_CONSTEXPR int kBits = Bits;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename T>
    static QS_DEVICE QS_FORCEINLINE void dequant_16(
        const device uchar* wp,
        float scale,
        float bias,
        uint lane,
        threadgroup T* b_sg
    ) {
        if constexpr (Bits == 4) {
            #pragma clang loop unroll(full)
            for (int pack = 0; pack < 2; ++pack) {
                const uint32_t p =
                    uint32_t(wp[pack * 4 + 0]) |
                    (uint32_t(wp[pack * 4 + 1]) << 8) |
                    (uint32_t(wp[pack * 4 + 2]) << 16) |
                    (uint32_t(wp[pack * 4 + 3]) << 24);
                #pragma clang loop unroll(full)
                for (int ki = 0; ki < 8; ++ki) {
                    const uint32_t q = (p >> (ki * 4)) & 0xFu;
                    b_sg[(pack * 8 + ki) * 32 + int(lane)] = T(float(q) * scale + bias);
                }
            }
        } else if constexpr (Bits == 5) {
            #pragma clang loop unroll(full)
            for (int pack = 0; pack < 2; ++pack) {
                const ulong p =
                    ulong(wp[pack * 5 + 0]) |
                    (ulong(wp[pack * 5 + 1]) << 8) |
                    (ulong(wp[pack * 5 + 2]) << 16) |
                    (ulong(wp[pack * 5 + 3]) << 24) |
                    (ulong(wp[pack * 5 + 4]) << 32);
                #pragma clang loop unroll(full)
                for (int ki = 0; ki < 8; ++ki) {
                    const uint32_t q = uint32_t((p >> (ki * 5)) & 0x1Ful);
                    b_sg[(pack * 8 + ki) * 32 + int(lane)] = T(float(q) * scale + bias);
                }
            }
        } else if constexpr (Bits == 6) {
            #pragma clang loop unroll(full)
            for (int pack = 0; pack < 4; ++pack) {
                const uint32_t p =
                    uint32_t(wp[pack * 3 + 0]) |
                    (uint32_t(wp[pack * 3 + 1]) << 8) |
                    (uint32_t(wp[pack * 3 + 2]) << 16);
                #pragma clang loop unroll(full)
                for (int ki = 0; ki < 4; ++ki) {
                    const uint32_t q = (p >> (ki * 6)) & 0x3Fu;
                    b_sg[(pack * 4 + ki) * 32 + int(lane)] = T(float(q) * scale + bias);
                }
            }
        } else {
            static_assert(Bits == 8, "unsupported NAX affine width");
            #pragma clang loop unroll(full)
            for (int ki = 0; ki < 16; ++ki) {
                const uint32_t q = uint32_t(wp[ki]);
                b_sg[ki * 32 + int(lane)] = T(float(q) * scale + bias);
            }
        }
    }
#endif

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return 0.0f;
    }
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#define QS_DEFINE_VQMM_BITS_LOADER(Name, BitsVal) \
    struct Name { \
        QS_STATIC_CONSTEXPR int kBits = BitsVal; \
        template <typename T> \
        static QS_DEVICE QS_FORCEINLINE void dequant_16( \
            const device uchar* wp, float scale, float bias, uint lane, threadgroup T* b_sg) { \
            VqmmBitsLoaderImpl<BitsVal>::template dequant_16<T>(wp, scale, bias, lane, b_sg); \
        } \
        template <typename CtxT> \
        static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { \
            (void)ctx; \
            return 0.0f; \
        } \
    }
#else
#define QS_DEFINE_VQMM_BITS_LOADER(Name, BitsVal) \
    struct Name { \
        QS_STATIC_CONSTEXPR int kBits = BitsVal; \
        template <typename CtxT> \
        static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { \
            (void)ctx; \
            return 0.0f; \
        } \
    }
#endif

QS_DEFINE_VQMM_BITS_LOADER(VqmmBits4Loader, 4);
QS_DEFINE_VQMM_BITS_LOADER(VqmmBits5Loader, 5);
QS_DEFINE_VQMM_BITS_LOADER(VqmmBits6Loader, 6);
QS_DEFINE_VQMM_BITS_LOADER(VqmmBits8Loader, 8);

#undef QS_DEFINE_VQMM_BITS_LOADER

struct VqmmStoreBf16 {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    using elem_t = bfloat;
#endif
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }
};

struct VqmmStoreF16 {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    using elem_t = half;
#endif
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct VqmmNaxM16Core {
    QS_STATIC_CONSTEXPR int kBM = 16;
    QS_STATIC_CONSTEXPR int kBN = 32;
    QS_STATIC_CONSTEXPR int kBK = 16;
    QS_STATIC_CONSTEXPR int kNSG = 8;
    QS_STATIC_CONSTEXPR int kSmemBytes = kNSG * (kBK * kBN * 2 + kBM * kBN * 4); // 24,576 B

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
        using Store = typename Binding::store_t;
        using T = typename Store::elem_t;

        constexpr int BITS = Loader::kBits;
        constexpr int BM = kBM;
        constexpr int BN = kBN;
        constexpr int BK = kBK;
        constexpr int NSG = kNSG;

        (void)p;
        const uint sg_id = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = sg_id * 32u + lane;
        const int n0 = int(QS_BLOCK_IDX_X()) * BN;

        const int N = tnx_fc_vqmm_n;
        const int K = tnx_fc_vqmm_k;
        const uint gs_shift = tnx_fc_vqmm_gs_shift;
        const int k_bytes = (K * BITS) >> 3;
        const int k_by_gs = K >> gs_shift;
        const int k_chunk = K >> 3;
        const int k_begin = int(sg_id) * k_chunk;
        const int k_end = k_begin + k_chunk;

        threadgroup T* b_tile_all = reinterpret_cast<threadgroup T*>(qs_smem);
        threadgroup float* partial_all = reinterpret_cast<threadgroup float*>(qs_smem + NSG * BK * BN * sizeof(T));
        threadgroup T* b_tile_sg = b_tile_all + sg_id * (BK * BN);
        threadgroup float* partial_sg = partial_all + sg_id * (BM * BN);

        const device T* x_ptr = reinterpret_cast<const device T*>(b.qs__op_x_in);
        const device uchar* w_q_ptr = reinterpret_cast<const device uchar*>(b.qs__op_w_q);
        const device T* scales_ptr = reinterpret_cast<const device T*>(b.qs__op_scales);
        const device T* biases_ptr = reinterpret_cast<const device T*>(b.qs__op_biases);
        device T* y_ptr = reinterpret_cast<device T*>(b.qs__op_y_out);

        constexpr auto desc = matmul2d_descriptor(
            BM, BN, BK, false, false, false,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, metal::execution_simdgroup> op;

        metal::tensor<device T, metal::dextents<int, 2>, metal::tensor_inline> A(
            const_cast<device T*>(x_ptr),
            metal::dextents<int, 2>{K, BM},
            metal::array<int, 2>{1, K});
        metal::tensor<threadgroup T, metal::dextents<int, 2>, metal::tensor_inline> B(
            b_tile_sg,
            metal::dextents<int, 2>{BN, BK},
            metal::array<int, 2>{1, BN});
        metal::tensor<threadgroup float, metal::dextents<int, 2>, metal::tensor_inline> C(
            partial_sg,
            metal::dextents<int, 2>{BN, BM},
            metal::array<int, 2>{1, BN});

        auto ct_c = op.template get_destination_cooperative_tensor<
            metal::tensor<device T, metal::extents<int, 16, BM>, metal::tensor_inline>,
            metal::tensor<threadgroup T, metal::extents<int, 32, 16>, metal::tensor_inline>,
            float>();
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < ct_c.get_capacity(); ++i) {
            ct_c[i] = 0.0f;
        }

        const int n_global = n0 + int(lane);
        const device uchar* w_row = w_q_ptr + int64_t(n_global) * k_bytes;
        const device T* s_row = scales_ptr + int64_t(n_global) * k_by_gs;
        const device T* b_row = biases_ptr + int64_t(n_global) * k_by_gs;

        for (int k0 = k_begin; k0 < k_end; k0 += BK) {
            const device uchar* wp = w_row + ((k0 * BITS) >> 3);
            const int g = k0 >> int(gs_shift);
            const float scale = float(s_row[g]);
            const float bias = float(b_row[g]);

            Loader::template dequant_16<T>(wp, scale, bias, lane, b_tile_sg);
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

            auto tA = A.template slice<16, BM>(k0, 0);
            auto tB = B.template slice<32, 16>(0, 0);
            op.run(tA, tB, ct_c);
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        auto tC = C.template slice<32, BM>(0, 0);
        ct_c.store(tC);
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (int off = int(tid); off < BM * BN; off += NSG * 32) {
            const float acc01 = partial_all[0 * (BM * BN) + off] + partial_all[1 * (BM * BN) + off];
            const float acc23 = partial_all[2 * (BM * BN) + off] + partial_all[3 * (BM * BN) + off];
            const float acc45 = partial_all[4 * (BM * BN) + off] + partial_all[5 * (BM * BN) + off];
            const float acc67 = partial_all[6 * (BM * BN) + off] + partial_all[7 * (BM * BN) + off];
            const float acc = (acc01 + acc23) + (acc45 + acc67);
            const int row = off / BN;
            const int col = off - row * BN;
            y_ptr[row * N + (n0 + col)] = T(acc);
        }
#else
        (void)b;
        (void)p;
        (void)qs_smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_VQMM_NAX_M16_CORE_QKH_HPP
