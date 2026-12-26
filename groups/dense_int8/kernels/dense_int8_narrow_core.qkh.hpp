// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Narrow 16x64 B256F Int8 NAX GEMM Core (`DenseInt8NarrowCore`).
//
// Exact 0-ULP equivalence with verbatim `src/w8a8/hint8_decode_narrow.metal` (`NARROW_OP == 1,
// IS_BLOCK == 1, WS_BLK_MAJOR == 1, BN == 64, NSG == 4, T == bfloat`):
//   - Covers recorded served row `L188` (`tnx_gemm_i8_narrow_b256f_bmaj_bn64_sg4`, 82 calls)
//     plus zero-copy block-major `xs [K/256, M]` variant via swappable `Binding::in_t`.
//   - Zero direct buffer accesses in core; TG SRAM = (NSG - 1) * 16 * 64 * 4 = 12,288 B.
//   - Scale-fold accumulator is `qs_hooks::qs_dense_i8_acc<CAP>` (`float[CAP]`, as v1).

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
        if constexpr (Loader::kBm > 16) {
            return 0u;
        } else {
            return qs_u32(Loader::kNsg - 1) * qs_u32(Loader::kBm * Loader::kBn) * 4u;
        }
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
        run<Binding>(b, p, static_cast<QS_SHARED_PTR(qs_u8)>(nullptr) QS_METAL_MIN_PASS_ATTRS);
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

        constexpr int BM = Loader::kBm;
        constexpr int BN = Loader::kBn;
        constexpr int NSG = Loader::kNsg;

        if constexpr (!Loader::kIsExt) {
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

        ::qs_hooks::qs_dense_i8_acc<CAP> acc;
        ::qs_hooks::qs_dense_i8_acc_zero<CAP>(acc);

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
        } else {
            // Extended Package E path (`BM in {16, 32, 64}`, `BN in {32, 64, 128}`, RF + B256F, Single + Multi3)
            const int m_rows = int(p.qs__op_m_rows);
            const int n_cols = int(p.qs__op_n_cols);
            const int k_dim = int(p.qs__op_k_dim);
            const int tm_tot = (m_rows + BM - 1) / BM;
            const int tg_id = int(QS_BLOCK_IDX_X());
            const int tm = tg_id % tm_tot;
            const int tn = tg_id / tm_tot;
            const int m0 = tm * BM;
            const int n0 = tn * BN;
            if (m0 >= m_rows || n0 >= n_cols) return;

            int xs_seg = 0;
            if constexpr (Loader::kMulti3) {
                const int n0_s = int(p.qs__op_n0_split);
                const int n01_s = int(p.qs__op_n01_split);
                xs_seg = (n0 < n0_s) ? 0 : ((n0 < n01_s) ? 1 : 2);
            }
            const device int8_t* xq = Loader::xq_ptr_for(b, xs_seg);
            device int8_t* wq = Loader::wq_ptr(b);

            if constexpr (BM > 16) {
                constexpr int CAP = (BM * BN) / (NSG * 32);
                static_assert(CAP <= 64, "BM > 16 narrow tile CAP must fit 64-bit held mask");
                (void)smem_raw;
                const int rows = metal::min(BM, m_rows - m0);
                const int cols = metal::min(BN, n_cols - n0);
                tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
                    const_cast<device int8_t*>(xq) + size_t(m0) * size_t(k_dim),
                    dextents<int32_t, 2>(k_dim, rows),
                    array<int32_t, 2>({1, k_dim})
                );
                tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
                    wq + size_t(n0) * size_t(k_dim),
                    dextents<int32_t, 2>(k_dim, cols),
                    array<int32_t, 2>({1, k_dim})
                );

                if (tnx_fc_di8_is_block) {
                    const int nb = k_dim / 256;
                    constexpr auto mm_desc = matmul2d_descriptor(BM, BN, 256, false, true, false, matmul2d_descriptor::mode::multiply);
                    matmul2d<mm_desc, execution_simdgroups<NSG>> mm;
                    auto a0 = tA.template slice<256, BM>(0, 0);
                    auto b0 = tB.template slice<256, BN>(0, 0);
                    auto ct_c = mm.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int32_t>();
                    bool over = false;
                    const ulong hm = ::qs_hooks::qs_dense_i8_held_mask<CAP>(ct_c, over);
                    const bool all_held = (hm == TNX_FULL_MASK(CAP));
                    ::qs_hooks::qs_dense_i8_acc<CAP> acc;
                    ::qs_hooks::qs_dense_i8_acc_zero<CAP>(acc);
                    for (int g = 0; g < nb; ++g) {
                        auto sa = tA.template slice<256, BM>(g * 256, 0);
                        auto sb = tB.template slice<256, BN>(g * 256, 0);
                        mm.run(sa, sb, ct_c);
                        if (all_held) {
#pragma clang loop unroll(full)
                            TNX_FOR_ALL_IN(CAP, ct_c, idx_, row_, col_) {
                                const float xsv = Loader::load_xs_blk(b, xs_seg, g, m0 + row_, m_rows, nb);
                                const float wsv = Loader::load_ws_blk(b, g, n0 + col_, n_cols, nb);
                                acc[idx_] = metal::fma(float(ct_c[idx_]), xsv * wsv, acc[idx_]);
                            }
                        } else {
#pragma clang loop unroll(full)
                            TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
                                const float xsv = Loader::load_xs_blk(b, xs_seg, g, m0 + row_, m_rows, nb);
                                const float wsv = Loader::load_ws_blk(b, g, n0 + col_, n_cols, nb);
                                acc[idx_] = metal::fma(float(ct_c[idx_]), xsv * wsv, acc[idx_]);
                            }
                        }
                    }
                    Store::template store_tile<CAP>(b, ct_c, hm, all_held, over, acc, m0, n0, m_rows, n_cols);
                } else {
                    // RF (!IS_BLOCK) for BM > 16: matches `hint8_nax_narrow.metal:192-252` verbatim
                    typedef typename Store::OutT OutT;
                    constexpr auto mm_desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
                    matmul2d<mm_desc, execution_simdgroups<NSG>> mm;
                    auto ct_c = mm.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
                    bool over = false;
                    const ulong hm = ::qs_hooks::qs_dense_i8_held_mask<CAP>(ct_c, over);
                    const bool all_held = (hm == TNX_FULL_MASK(CAP));
                    mm.run(tA, tB, ct_c);
                    device OutT* y = reinterpret_cast<device OutT*>(b.qs__op_y);
                    if (rows == BM && cols == BN) {
                        auto dT = mm.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), OutT>();
                        if (all_held) {
#pragma clang loop unroll(full)
                            TNX_FOR_ALL_IN(CAP, ct_c, idx_, row_, col_) {
                                dT[idx_] = OutT((float(ct_c[idx_]) * Loader::read_xs_idx(b, xs_seg, size_t(m0 + row_))) * float(b.qs__op_ws[n0 + col_]));
                            }
                        } else {
#pragma clang loop unroll(full)
                            TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
                                dT[idx_] = OutT((float(ct_c[idx_]) * Loader::read_xs_idx(b, xs_seg, size_t(m0 + row_))) * float(b.qs__op_ws[n0 + col_]));
                            }
                        }
                        if (over) TNX_FOR_HELD_V(dT, idx_) dT[idx_] = OutT(TNX_NAN);
                        tensor<device OutT, dextents<int32_t, 2>, tensor_inline> D(
                            y + size_t(m0) * size_t(n_cols) + size_t(n0),
                            dextents<int32_t, 2>(n_cols - n0, m_rows - m0),
                            array<int32_t, 2>({1, n_cols})
                        );
                        auto dS = D.template slice<BN, BM>(0, 0);
                        dT.store(dS);
                    } else if (over) {
                        TNX_FOR_HELD(ct_c, idx_, row_, col_) {
                            if (m0 + row_ < m_rows && n0 + col_ < n_cols) y[size_t(m0 + row_) * size_t(n_cols) + size_t(n0 + col_)] = OutT(TNX_NAN);
                        }
                    } else if (all_held) {
#pragma clang loop unroll(full)
                        TNX_FOR_ALL_IN(CAP, ct_c, idx_, row_, col_) {
                            if (m0 + row_ < m_rows && n0 + col_ < n_cols) {
                                y[size_t(m0 + row_) * size_t(n_cols) + size_t(n0 + col_)] = OutT((float(ct_c[idx_]) * Loader::read_xs_idx(b, xs_seg, size_t(m0 + row_))) * float(b.qs__op_ws[n0 + col_]));
                            }
                        }
                    } else {
#pragma clang loop unroll(full)
                        TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
                            if (m0 + row_ < m_rows && n0 + col_ < n_cols) {
                                y[size_t(m0 + row_) * size_t(n_cols) + size_t(n0 + col_)] = OutT((float(ct_c[idx_]) * Loader::read_xs_idx(b, xs_seg, size_t(m0 + row_))) * float(b.qs__op_ws[n0 + col_]));
                            }
                        }
                    }
                }
            } else {
                // BM == 16 (`BN in {32, 64, 128}`, `NSG` via `tnx_fc_di8_nsg`)
                constexpr int TILE_ELEMS = 16 * BN;
                constexpr int CAP = TILE_ELEMS / 32;
                const int nsg_run = tnx_fc_di8_nsg;
                const uint sg = QS_HW_WARP_ID();
                const uint lane = QS_HW_LANE_ID();
                const short qid = short(lane >> 2);
                const short fm = short((qid & 4) | ((lane >> 1) & 3));
                const short fn = short(((qid & 2) | (lane & 1)) * 4);

                const int xr0 = m0 + int(fm);
                const int xr1 = xr0 + 8;
                const bool live0 = xr0 < m_rows;
                const bool live1 = xr1 < m_rows;
                const device int8_t* pa = xq + size_t(live0 ? xr0 : 0) * size_t(k_dim) + fn;
                const device int8_t* pb = xq + size_t(live1 ? xr1 : 0) * size_t(k_dim) + fn;

                constexpr auto mm_desc = matmul2d_descriptor(16, BN, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
                matmul2d<mm_desc, metal::execution_simdgroup> mm;
                using b_extents = extents<int, 32, BN>;
                using b_tensor = tensor<device int8_t, b_extents, tensor_inline>;
                auto ct_a = mm.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
                auto ct_c = mm.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, b_tensor, int>();

                bool over = false;
                const ulong hm = ::qs_hooks::qs_dense_i8_held_mask<CAP>(ct_c, over);
                const bool all_held = (hm == TNX_FULL_MASK(CAP));
#pragma clang loop unroll(full)
                TNX_FOR_HELD_IN_V(hm, CAP, idx_) ct_c[idx_] = 0;
                ::qs_hooks::qs_dense_i8_acc<CAP> acc;
                ::qs_hooks::qs_dense_i8_acc_zero<CAP>(acc);

                if (tnx_fc_di8_is_block) {
                    const int nb = k_dim / 256;
                    const int per = (nb + nsg_run - 1) / nsg_run;
                    const int g0 = int(sg) * per;
                    const int g1 = metal::min(nb, g0 + per);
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
                                ct_a[c] = c_lo0[c]; ct_a[4 + c] = c_lo1[c];
                                ct_a[8 + c] = c_hi0[c]; ct_a[12 + c] = c_hi1[c];
                            }
                            b_tensor tB(wq + size_t(n0) * size_t(k_dim) + k, b_extents(), array<int, 2>{1, k_dim});
                            mm.run(ct_a, tB, ct_c);
                        }
                        if (all_held) {
#pragma clang loop unroll(full)
                            TNX_FOR_ALL_IN(CAP, ct_c, idx_, row_, col_) {
                                const float xsv = Loader::load_xs_blk(b, xs_seg, g, m0 + row_, m_rows, nb);
                                const float wsv = Loader::load_ws_blk(b, g, n0 + col_, n_cols, nb);
                                acc[idx_] = metal::fma(float(ct_c[idx_]), xsv * wsv, acc[idx_]);
                                ct_c[idx_] = 0;
                            }
                        } else {
#pragma clang loop unroll(full)
                            TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
                                const float xsv = Loader::load_xs_blk(b, xs_seg, g, m0 + row_, m_rows, nb);
                                const float wsv = Loader::load_ws_blk(b, g, n0 + col_, n_cols, nb);
                                acc[idx_] = metal::fma(float(ct_c[idx_]), xsv * wsv, acc[idx_]);
                                ct_c[idx_] = 0;
                            }
                        }
                    }
                    if (nsg_run > 1) {
                        threadgroup float* red = reinterpret_cast<threadgroup float*>(smem_raw);
                        if (sg > 0u) {
#pragma clang loop unroll(full)
                            TNX_FOR_HELD_IN_V(hm, CAP, idx_) red[size_t(sg - 1u) * TILE_ELEMS + size_t(idx_) * 32u + lane] = acc[idx_];
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (sg != 0u) return;
                        for (int s = 1; s < nsg_run; ++s) {
#pragma clang loop unroll(full)
                            TNX_FOR_HELD_IN_V(hm, CAP, idx_) acc[idx_] = acc[idx_] + red[size_t(s - 1) * TILE_ELEMS + size_t(idx_) * 32u + lane];
                        }
                    }
                    Store::template store_tile<CAP>(b, ct_c, hm, all_held, over, acc, m0, n0, m_rows, n_cols);
                } else {
                    // RF (!IS_BLOCK) for BM == 16: exact int32 cross-SG reduction
                    const int nsteps = k_dim / 32;
                    const int per = nsteps / nsg_run;
                    const int s0 = int(sg) * per;
                    const int s1 = s0 + per;
                    for (int st = s0; st < s1; ++st) {
                        const int k = st * 32;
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
                            ct_a[c] = c_lo0[c]; ct_a[4 + c] = c_lo1[c];
                            ct_a[8 + c] = c_hi0[c]; ct_a[12 + c] = c_hi1[c];
                        }
                        b_tensor tB(wq + size_t(n0) * size_t(k_dim) + k, b_extents(), array<int, 2>{1, k_dim});
                        mm.run(ct_a, tB, ct_c);
                    }
                    if (nsg_run > 1) {
                        threadgroup int32_t* red = reinterpret_cast<threadgroup int32_t*>(smem_raw);
                        if (sg > 0u) {
#pragma clang loop unroll(full)
                            TNX_FOR_HELD_IN_V(hm, CAP, idx_) red[size_t(sg - 1u) * TILE_ELEMS + size_t(idx_) * 32u + lane] = ct_c[idx_];
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (sg != 0u) return;
                        for (int s = 1; s < nsg_run; ++s) {
#pragma clang loop unroll(full)
                            TNX_FOR_HELD_IN_V(hm, CAP, idx_) ct_c[idx_] += red[size_t(s - 1) * TILE_ELEMS + size_t(idx_) * 32u + lane];
                        }
                    }
                    if (all_held) {
#pragma clang loop unroll(full)
                        TNX_FOR_ALL_IN(CAP, ct_c, idx_, row_, col_) {
                            if (m0 + row_ < m_rows && n0 + col_ < n_cols) {
                                acc[idx_] = (float(ct_c[idx_]) * Loader::read_xs_idx(b, xs_seg, size_t(m0 + row_))) * float(b.qs__op_ws[n0 + col_]);
                            }
                        }
                    } else {
#pragma clang loop unroll(full)
                        TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
                            if (m0 + row_ < m_rows && n0 + col_ < n_cols) {
                                acc[idx_] = (float(ct_c[idx_]) * Loader::read_xs_idx(b, xs_seg, size_t(m0 + row_))) * float(b.qs__op_ws[n0 + col_]);
                            }
                        }
                    }
                    Store::template store_tile<CAP>(b, ct_c, hm, all_held, over, acc, m0, n0, m_rows, n_cols);
                }
            }
        }
#else
        (void)b; (void)p; (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // QS_DENSE_INT8_NARROW_CORE_QKH_HPP
