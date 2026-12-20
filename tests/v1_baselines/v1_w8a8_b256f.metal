// SPDX-License-Identifier: Apache-2.0
// TurboNAX 1.x hand-written Metal 4.0 INT8 B256F NAX GEMM baseline (`BM=64, BN=64, FB=256, NSG=4`).
// Extracted directly from `v1-mlx-shim:src/kernels/gemm.metal` (MODE 2, WROW=0, FB=256) +
// `src/w8a8/w8a8_gemm_body.metal` + `src/w8a8/w8a8_epi_plain.metal` + `src/mpp.metal` held-mask rule.
// Adapted only in its `kernel void` signature and buffer bindings for Quicksilver launch.
// Zero MLX dependencies.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct V1W8a8B256fParams {
    uint m_dim;
    uint n_dim;
    uint k_dim;
};

template <int CAP, typename C>
inline ulong v1_tnx_held_mask(thread C& c, thread bool& over) {
    static_assert(CAP <= 64, "one bit per cooperative-tensor element");
    over = over || (short(c.get_capacity()) > CAP);
    ulong m = 0ul;
#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; ++i) {
        if (i < short(c.get_capacity()) && c.is_valid_element(i)) {
            m |= (1ul << i);
        }
    }
    return m;
}

kernel void v1_w8a8_b256f(
    const device int8_t* xq [[buffer(0)]],
    const device float* xs [[buffer(1)]],
    const device int8_t* wq [[buffer(2)]],
    const device float* ws [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant V1W8a8B256fParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int FB = 256;
    constexpr int NSG = 4;
    constexpr int NT = NSG * 32;
    constexpr int CAP = (BM * BN) / NT; // 32
    constexpr int SG_B = 8;

    const int M = int(p.m_dim);
    const int N = int(p.n_dim);
    const int K = int(p.k_dim);
    if (M <= 0 || N <= 0 || K <= 0 || (K % FB) != 0) return;

    const int m0 = int(tgid.y) * BM;
    const int n0 = int(tgid.x) * BN;
    if (m0 >= M || n0 >= N) return;

    const int rows = (M - m0 < BM) ? (M - m0) : BM;
    const int cols = (N - n0 < BN) ? (N - n0) : BN;
    const int NB = K / FB;
    const int tid = int(sgid) * 32 + int(lane);

    // 64-bit tile offsets matching v1 `w8a8_gemm_body.metal` / `gemm.metal`.
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
        const_cast<device int8_t*>(xq) + size_t(m0) * size_t(K),
        dextents<int32_t, 2>(K, rows),
        array<int32_t, 2>({1, K})
    );
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
        const_cast<device int8_t*>(wq) + size_t(n0) * size_t(K),
        dextents<int32_t, 2>(K, cols),
        array<int32_t, 2>({1, K})
    );

    constexpr auto desc = matmul2d_descriptor(
        BM, BN, FB, false, true, false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<NSG>> op;
    auto a0 = tA.template slice<FB, BM>(0, 0);
    auto b0 = tB.template slice<FB, BN>(0, 0);
    auto c0 = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int32_t>();

    bool over = false;
    const ulong hm = v1_tnx_held_mask<CAP>(c0, over);
    constexpr ulong FULL_MASK = (CAP == 64) ? ~0ul : ((1ul << CAP) - 1ul);
    const bool all_held = (hm == FULL_MASK);

    // Metal 4.0: threadgroup arrays declared directly inside `kernel void`.
    threadgroup float sx[SG_B][BM];
    threadgroup float sw[SG_B][BN];

    float acc[CAP];
#pragma clang loop unroll(full)
    for (int i = 0; i < CAP; ++i) acc[i] = 0.0f;

    ushort rn_pack[CAP];
#pragma clang loop unroll(full)
    for (int i = 0; i < CAP; ++i) rn_pack[i] = 0u;
    if (all_held) {
#pragma clang loop unroll(full)
        for (short i = 0; i < CAP; ++i) {
            const auto ids = c0.get_multidimensional_index(i);
            rn_pack[i] = ushort((int(ids[1]) << 8) | int(ids[0]));
        }
    } else {
#pragma clang loop unroll(full)
        for (short i = 0; i < CAP; ++i) {
            if (((hm >> i) & 1ul) != 0ul) {
                const auto ids = c0.get_multidimensional_index(i);
                rn_pack[i] = ushort((int(ids[1]) << 8) | int(ids[0]));
            }
        }
    }

    for (int g0 = 0; g0 < NB; g0 += SG_B) {
        if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        const int cnt = ((NB - g0) < SG_B) ? (NB - g0) : SG_B;
        for (int idx = tid; idx < cnt * BM; idx += NT) {
            const int blk = idx / BM;
            const int r = idx % BM;
            const int rr = min(m0 + r, M - 1);
            sx[blk][r] = xs[size_t(g0 + blk) * size_t(M) + size_t(rr)];
        }
        for (int idx = tid; idx < cnt * BN; idx += NT) {
            const int blk = idx / BN;
            const int col = idx % BN;
            const int cc = min(n0 + col, N - 1);
            sw[blk][col] = ws[size_t(g0 + blk) * size_t(N) + size_t(cc)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int blk = 0; blk < cnt; ++blk) {
            const int g = g0 + blk;
            auto sa = tA.template slice<FB, BM>(g * FB, 0);
            auto sb = tB.template slice<FB, BN>(g * FB, 0);
            op.run(sa, sb, c0);
            const threadgroup float* sxb = sx[blk];
            const threadgroup float* swb = sw[blk];
            if (all_held) {
#pragma clang loop unroll(full)
                for (short i = 0; i < CAP; ++i) {
                    const int r = int(rn_pack[i] >> 8);
                    const int n = int(rn_pack[i] & 0xffu);
                    acc[i] = metal::fma(float(c0[i]), sxb[r] * swb[n], acc[i]);
                }
            } else {
#pragma clang loop unroll(full)
                for (short i = 0; i < CAP; ++i) {
                    if (((hm >> i) & 1ul) != 0ul) {
                        const int r = int(rn_pack[i] >> 8);
                        const int n = int(rn_pack[i] & 0xffu);
                        acc[i] = metal::fma(float(c0[i]), sxb[r] * swb[n], acc[i]);
                    }
                }
            }
        }
    }

    auto dT = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), bfloat>();
#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; ++i) {
        if (((hm >> i) & 1ul) != 0ul) dT[i] = bfloat(acc[i]);
    }
    if (over) {
        const bfloat qnan = bfloat(as_type<float>(0x7fc00000u));
        for (ushort i = 0, cap = ushort(dT.get_capacity()); i < cap; ++i) {
            if (dT.is_valid_element(i)) dT[i] = qnan;
        }
    }
    if (rows == BM && cols == BN) {
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tC(
            y + size_t(m0) * size_t(N) + size_t(n0),
            dextents<int32_t, 2>(BN, BM),
            array<int32_t, 2>({1, N})
        );
        dT.store(tC);
    } else {
        for (ushort i = 0, cap = ushort(dT.get_capacity()); i < cap; ++i) {
            if (dT.is_valid_element(i)) {
                const auto ids = dT.get_multidimensional_index(i);
                const int n = n0 + int(ids[0]);
                const int m = m0 + int(ids[1]);
                if (m < M && n < N) y[size_t(m) * size_t(N) + size_t(n)] = dT[i];
            }
        }
    }
}
