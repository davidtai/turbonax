// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Narrow 16x64 B256F Int8 NAX GEMM Core (`DenseInt8NarrowCore`).
//
// Exact 0-ULP equivalence with verbatim `src/w8a8/hint8_decode_narrow.metal` (`NARROW_OP == 1,
// IS_BLOCK == 1, WS_BLK_MAJOR == 1, BN == 64, NSG == 4, T == bfloat`):
//   - Covers recorded served row `L188` (`tnx_gemm_i8_narrow_b256f_bmaj_bn64_sg4`, 82 calls)
//     plus zero-copy block-major `xs [K/256, M]` variant via swappable `Binding::in_t`.
//   - Zero direct buffer accesses in core; TG SRAM = (NSG - 1) * 16 * 64 * 4 = 12,288 B.
//   - Zero stack allocas (uses MPP `cooperative_tensor<..., float>` accumulator).

#ifndef QS_DENSE_INT8_NARROW_CORE_QKH_HPP
#define QS_DENSE_INT8_NARROW_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

namespace qs_cores {

struct DenseInt8NarrowCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        typedef typename Binding::in_t::Impl Loader;
        return qs_u32(Loader::kNsg - 1) * qs_u32(Loader::kBm * Loader::kBn) * 4u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace mpp::tensor_ops;
        typedef typename Binding::in_t::Impl Loader;
        typedef typename Binding::store_t Store;

        constexpr int BM = Loader::kBm;     // 16
        constexpr int BN = Loader::kBn;     // 64
        constexpr int NSG = Loader::kNsg;   // 4
        constexpr int TILE_ELEMS = BM * BN; // 1024
        constexpr int CAP = TILE_ELEMS / 32; // 32
        static_assert(BM == 16 && BN == 64 && NSG == 4, "DenseInt8NarrowCore serves 16x64 NSG=4");

        const int m_rows = int(p.qs__op_m_rows);
        const int n_cols = int(p.qs__op_n_cols);
        const int k_dim = int(p.qs__op_k_dim);
        const int tm_tot = (m_rows + 15) / 16;
        const int tg_id = int(QS_BLOCK_IDX_X());
        const int tm = tg_id % tm_tot;
        const int tn = tg_id / tm_tot;
        const int m0 = tm * 16;
        const int n0 = tn * BN;
        if (m0 >= m_rows || n0 >= n_cols) return;

        const uint sg = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const short qid = short(lane >> 2);
        const short fm = short((qid & 4) | ((lane >> 1) & 3));
        const short fn = short(((qid & 2) | (lane & 1)) * 4);

        const int xr0 = m0 + int(fm);
        const int xr1 = xr0 + 8;
        const bool live0 = xr0 < m_rows;
        const bool live1 = xr1 < m_rows;
        const device int8_t* xq = Loader::xq_ptr(b);
        const device int8_t* pa = xq + size_t(live0 ? xr0 : 0) * size_t(k_dim) + fn;
        const device int8_t* pb = xq + size_t(live1 ? xr1 : 0) * size_t(k_dim) + fn;
        device int8_t* wq = Loader::wq_ptr(b);

        constexpr auto mm_desc = matmul2d_descriptor(
            16, BN, 32, false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<mm_desc, metal::execution_simdgroup> mm;
        using b_extents = extents<int, 32, BN>;
        using b_tensor = tensor<device int8_t, b_extents, tensor_inline>;
        auto ct_a = mm.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
        auto ct_c = mm.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(ct_a)>, b_tensor, int>();

        bool over = false;
        const ulong hm = ::qs_hooks::qs_dense_i8_held_mask<CAP>(ct_c, over);
        const bool all_held = (hm == TNX_FULL_MASK(CAP));

#pragma clang loop unroll(full)
        TNX_FOR_HELD_IN_V(hm, CAP, idx_) ct_c[idx_] = 0;

        const int nb = k_dim / 256;
        const int per = (nb + NSG - 1) / NSG;
        const int g0 = int(sg) * per;
        const int g1 = metal::min(nb, g0 + per);

        auto acc = mm.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(ct_a)>, b_tensor, float>();
        if (all_held) {
#pragma clang loop unroll(full)
            for (short idx_ = 0; idx_ < CAP; ++idx_) acc[idx_] = 0.0f;
        } else {
#pragma clang loop unroll(full)
            TNX_FOR_HELD_IN_V(hm, CAP, idx_) acc[idx_] = 0.0f;
        }

        for (int g = g0; g < g1; ++g) {
            for (int st = 0; st < 8; ++st) {
                const int k = g * 256 + st * 32;
                const uint a_lo0 = live0 ? *(const device uint*)(pa + k) : 0u;
                const uint a_hi0 = live0 ? *(const device uint*)(pa + k + 16) : 0u;
                const uint a_lo1 = live1 ? *(const device uint*)(pb + k) : 0u;
                const uint a_hi1 = live1 ? *(const device uint*)(pb + k + 16) : 0u;
                const char4 c_lo0 = as_type<char4>(a_lo0);
                const char4 c_hi0 = as_type<char4>(a_hi0);
                const char4 c_lo1 = as_type<char4>(a_lo1);
                const char4 c_hi1 = as_type<char4>(a_hi1);
#pragma clang loop unroll(full)
                for (short c = 0; c < 4; ++c) {
                    ct_a[c] = c_lo0[c];
                    ct_a[4 + c] = c_lo1[c];
                    ct_a[8 + c] = c_hi0[c];
                    ct_a[12 + c] = c_hi1[c];
                }
                b_tensor tB(wq + size_t(n0) * size_t(k_dim) + k, b_extents(), array<int, 2>{1, k_dim});
                mm.run(ct_a, tB, ct_c);
            }
            if (all_held) {
#pragma clang loop unroll(full)
                TNX_FOR_ALL_IN(CAP, ct_c, idx_, row_, col_) {
                    const float xsv = Loader::load_xs(b, g, m0 + row_, m_rows, nb);
                    const float wsv = Loader::load_ws(b, g, n0 + col_, n_cols);
                    // DenseInt8NarrowCore B256F scale fold
                    acc[idx_] = metal::fma(float(ct_c[idx_]), xsv * wsv, acc[idx_]);
                    ct_c[idx_] = 0;
                }
            } else {
#pragma clang loop unroll(full)
                TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
                    const float xsv = Loader::load_xs(b, g, m0 + row_, m_rows, nb);
                    const float wsv = Loader::load_ws(b, g, n0 + col_, n_cols);
                    acc[idx_] = metal::fma(float(ct_c[idx_]), xsv * wsv, acc[idx_]);
                    ct_c[idx_] = 0;
                }
            }
        }

        threadgroup float* red = reinterpret_cast<threadgroup float*>(smem_raw);
        if (sg > 0u) {
#pragma clang loop unroll(full)
            TNX_FOR_HELD_IN_V(hm, CAP, idx_) {
                red[size_t(sg - 1u) * TILE_ELEMS + size_t(idx_) * 32u + lane] = acc[idx_];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0u) return;
#pragma clang loop unroll(full)
        for (int s = 1; s < NSG; ++s) {
#pragma clang loop unroll(full)
            TNX_FOR_HELD_IN_V(hm, CAP, idx_) {
                acc[idx_] = acc[idx_] + red[size_t(s - 1) * TILE_ELEMS + size_t(idx_) * 32u + lane];
            }
        }

        Store::template store_tile<CAP>(b, ct_c, hm, all_held, over, acc, m0, n0, m_rows, n_cols);
#else
        (void)b; (void)p; (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // QS_DENSE_INT8_NARROW_CORE_QKH_HPP
