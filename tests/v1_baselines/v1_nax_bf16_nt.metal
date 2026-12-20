// SPDX-License-Identifier: Apache-2.0
// TurboNAX 1.x hand-written Metal 4.0 NAX BF16 dense NT GEMM baseline.
// Extracted directly from `v1-mlx-shim:src/kernels/gemm.metal` (MODE 1, INT8=0, SPLIT=1,
// BM=64, BN=64, BK=32, NSG=4, TX=bfloat, T=bfloat, TACC=float), adapted only in its
// `kernel void` signature and buffer bindings for Quicksilver `qs.Device`/`qs.Encoder` launch.
// Zero MLX dependencies.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct V1NaxBf16Params {
    uint m_dim;
    uint n_dim;
    uint k_dim;
};

kernel void v1_nax_bf16_nt(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant V1NaxBf16Params& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int NSG = 4;

    const int M = int(p.m_dim);
    const int N = int(p.n_dim);
    const int K = int(p.k_dim);
    if (M <= 0 || N <= 0 || K <= 0) return;

    const int m0 = int(tgid.y) * BM;
    const int n0 = int(tgid.x) * BN;
    if (m0 >= M || n0 >= N) return;

    const int rows = (M - m0 < BM) ? (M - m0) : BM;
    const int cols = (N - n0 < BN) ? (N - n0) : BN;

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc, execution_simdgroups<NSG>> op;

    const int k0_len = (K < BK) ? K : BK;
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA0(
        const_cast<device bfloat*>(x) + size_t(m0) * size_t(K),
        dextents<int32_t, 2>(k0_len, rows),
        array<int32_t, 2>({1, K})
    );
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB0(
        const_cast<device bfloat*>(w) + size_t(n0) * size_t(K),
        dextents<int32_t, 2>(k0_len, cols),
        array<int32_t, 2>({1, K})
    );
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int k_len = ((K - k0) < BK) ? (K - k0) : BK;
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
            const_cast<device bfloat*>(x) + size_t(m0) * size_t(K) + size_t(k0),
            dextents<int32_t, 2>(k_len, rows),
            array<int32_t, 2>({1, K})
        );
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(
            const_cast<device bfloat*>(w) + size_t(n0) * size_t(K) + size_t(k0),
            dextents<int32_t, 2>(k_len, cols),
            array<int32_t, 2>({1, K})
        );
        op.run(tA, tB, cT);
    }

    if (rows == BM && cols == BN) {
        auto dT = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), bfloat>();
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                dT[i] = bfloat(cT[i]);
            }
        }
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tC(
            y + size_t(m0) * size_t(N) + size_t(n0),
            dextents<int32_t, 2>(BN, BM),
            array<int32_t, 2>({1, N})
        );
        dT.store(tC);
    } else {
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                const auto ids = cT.get_multidimensional_index(i);
                const int col = int(ids[0]);
                const int row = int(ids[1]);
                if (row < rows && col < cols) {
                    y[size_t(m0 + row) * size_t(N) + size_t(n0 + col)] = bfloat(cT[i]);
                }
            }
        }
    }
}
