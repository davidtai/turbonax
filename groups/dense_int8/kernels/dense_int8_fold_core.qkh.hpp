// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Dense B256F Block-Fold Int8 NAX GEMM Core (`DenseInt8FoldCore`).
//
// Exact 0-ULP equivalence with verbatim `src/kernels/gemm.metal` (`MODE == 2, INT8 == 1,
// FB == 256, WROW == 0, SPLIT == 1, MODE2_PIPE == 0, NO_DEAD_TG == 0, T == bfloat`):
//   - Covers all 16 recorded served `turbonax_gemm_fold_m2_*` rows across 4 swizzle schedules:
//       1. `128x64_sg8_s3`    (L139, L140, L180, L227, L354, L364, L777)
//       2. `64x128_sg8_s3_2d` (L214, L216, L276, L781)
//       3. `64x128_sg8_s4_2d` (L228)
//       4. `64x128_sg8_s0`    (L312, L778, L779, L780)
//   - Zero direct buffer accesses in core: delegates swizzle/tile coords, device tensor pointers,
//     scale staging, and cooperative-tensor/edge output stores to `Binding::in_t` and `Binding::store_t`.
//   - Scale-fold accumulator is `qs_hooks::qs_dense_i8_acc<CAP>` (`float[CAP]`, as v1).

#ifndef QS_DENSE_INT8_FOLD_CORE_QKH_HPP
#define QS_DENSE_INT8_FOLD_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

namespace qs_cores {

struct DenseInt8FoldCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        typedef typename Binding::in_t::Impl Loader;
        if constexpr (Loader::kWrow) {
            return qs_u32(Loader::kSgB) * qs_u32(Loader::kBm) * 4u;
        } else {
            return qs_u32(Loader::kSgB) * qs_u32(Loader::kBm + Loader::kBn) * 4u;
        }
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <int BM, int BN, int FB, int NB, int CAP, typename Store, typename Bindings, typename OpT, typename TA, typename TB>
    static QS_DEVICE QS_FORCEINLINE void run_body(
        QS_CONST_REF(Bindings) b,
        thread OpT& op,
        thread TA& tA,
        thread TB& tB,
        threadgroup float* sx,
        threadgroup float* sw,
        int m0,
        int n0,
        int rows,
        int cols,
        int m_rows,
        int n_cols
    ) {
        auto a0 = tA.template slice<FB, BM>(0, 0);
        auto b0 = tB.template slice<FB, BN>(0, 0);
        auto c0 = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int32_t>();

        bool over = false;
        const ulong hm = ::qs_hooks::qs_dense_i8_held_mask<CAP>(c0, over);
        const bool all_held = (hm == TNX_FULL_MASK(CAP));

        ::qs_hooks::qs_dense_i8_acc<CAP> acc;
        ::qs_hooks::qs_dense_i8_acc_zero<CAP>(acc);

        if (all_held) {
            for (int bi = 0; bi < NB; ++bi) {
                auto sa = tA.template slice<FB, BM>(bi * FB, 0);
                auto sb = tB.template slice<FB, BN>(bi * FB, 0);
                op.run(sa, sb, c0);
                const threadgroup float* sxb = sx + bi * BM;
                const threadgroup float* swb = sw + bi * BN;
#pragma clang loop unroll(full)
                TNX_FOR_ALL_IN(CAP, c0, i_, r_, n_) {
                    // DenseInt8FoldCore B256F scale fold
                    acc[i_] = metal::fma(float(c0[i_]), sxb[r_] * swb[n_], acc[i_]);
                }
            }
        } else {
            for (int bi = 0; bi < NB; ++bi) {
                auto sa = tA.template slice<FB, BM>(bi * FB, 0);
                auto sb = tB.template slice<FB, BN>(bi * FB, 0);
                op.run(sa, sb, c0);
                const threadgroup float* sxb = sx + bi * BM;
                const threadgroup float* swb = sw + bi * BN;
#pragma clang loop unroll(full)
                TNX_FOR_HELD_IN(hm, CAP, c0, i_, r_, n_) {
                    acc[i_] = metal::fma(float(c0[i_]), sxb[r_] * swb[n_], acc[i_]);
                }
            }
        }

        Store::template store_tile<BM, BN, CAP>(b, op, a0, b0, hm, all_held, over, acc, m0, n0, rows, cols, m_rows, n_cols);
    }

    template <int BM, int BN, int FB, int NB, int CAP, typename Store, typename Bindings, typename OpT, typename TA, typename TB>
    static QS_DEVICE QS_FORCEINLINE void run_body_split(
        QS_CONST_REF(Bindings) b,
        thread OpT& op,
        thread TA& tA,
        thread TB& tB,
        threadgroup float* sx,
        threadgroup float* sw,
        int ks,
        int m0,
        int n0,
        int rows,
        int cols,
        int m_rows,
        int n_cols
    ) {
        auto a0 = tA.template slice<FB, BM>(0, 0);
        auto b0 = tB.template slice<FB, BN>(0, 0);
        auto c0 = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int32_t>();

        bool over = false;
        const ulong hm = ::qs_hooks::qs_dense_i8_held_mask<CAP>(c0, over);
        const bool all_held = (hm == TNX_FULL_MASK(CAP));

        ::qs_hooks::qs_dense_i8_acc<CAP> acc;
        ::qs_hooks::qs_dense_i8_acc_zero<CAP>(acc);

        if (all_held) {
            for (int bi = 0; bi < NB; ++bi) {
                auto sa = tA.template slice<FB, BM>(bi * FB, 0);
                auto sb = tB.template slice<FB, BN>(bi * FB, 0);
                op.run(sa, sb, c0);
                const threadgroup float* sxb = sx + bi * BM;
                const threadgroup float* swb = sw + bi * BN;
#pragma clang loop unroll(full)
                TNX_FOR_ALL_IN(CAP, c0, i_, r_, n_) {
                    acc[i_] = metal::fma(float(c0[i_]), sxb[r_] * swb[n_], acc[i_]);
                }
            }
        } else {
            for (int bi = 0; bi < NB; ++bi) {
                auto sa = tA.template slice<FB, BM>(bi * FB, 0);
                auto sb = tB.template slice<FB, BN>(bi * FB, 0);
                op.run(sa, sb, c0);
                const threadgroup float* sxb = sx + bi * BM;
                const threadgroup float* swb = sw + bi * BN;
#pragma clang loop unroll(full)
                TNX_FOR_HELD_IN(hm, CAP, c0, i_, r_, n_) {
                    acc[i_] = metal::fma(float(c0[i_]), sxb[r_] * swb[n_], acc[i_]);
                }
            }
        }

        Store::template store_tile_split<BM, BN, CAP>(b, op, a0, b0, hm, all_held, over, acc, ks, m0, n0, rows, cols, m_rows, n_cols);
    }

    template <int BM, int BN, int NSG, int FB, bool WROW, bool SPLIT_GT1, typename Store, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void run_ext_fb(
        QS_CONST_REF(Bindings) b,
        threadgroup float* sx,
        threadgroup float* sw,
        thread ::qs_hooks::qs_dense_i8_acc<(BM * BN) / (NSG * 32)>& acc,
        int ks, int m0, int n0, int rows, int cols,
        int m_rows, int n_cols, int k_dim, int kl, int tid
    ) {
        using namespace mpp::tensor_ops;
        constexpr int NT = NSG * 32;
        constexpr int CAP = (BM * BN) / NT;
        const int nb = kl / FB;
        const int sg_b = (nb <= 16) ? nb : 8;
        const size_t kb0 = size_t(ks) * size_t(nb);

        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
            const_cast<device int8_t*>(reinterpret_cast<const device int8_t*>(b.qs__op_x)) + size_t(m0) * size_t(k_dim) + size_t(ks) * size_t(kl),
            dextents<int32_t, 2>(kl, rows),
            array<int32_t, 2>({1, k_dim})
        );
        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
            const_cast<device int8_t*>(reinterpret_cast<const device int8_t*>(b.qs__op_w)) + size_t(n0) * size_t(k_dim) + size_t(ks) * size_t(kl),
            dextents<int32_t, 2>(kl, cols),
            array<int32_t, 2>({1, k_dim})
        );
        constexpr auto desc = matmul2d_descriptor(BM, BN, FB, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<NSG>> op;
        auto a0 = tA.template slice<FB, BM>(0, 0);
        auto b0 = tB.template slice<FB, BN>(0, 0);
        auto c0 = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int32_t>();

        bool over = false;
        const ulong hm = ::qs_hooks::qs_dense_i8_held_mask<CAP>(c0, over);
        const bool all_held = (hm == TNX_FULL_MASK(CAP));

        ::qs_hooks::qs_dense_i8_acc_zero<CAP>(acc);

        if (tnx_fc_di8_mode2_pipe && CAP <= 32) {
            auto c1 = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int32_t>();
            auto fold_ct = [&](thread decltype(c0)& ct, int bi) __attribute__((always_inline)) {
                const threadgroup float* sxb = sx + bi * BM;
                const threadgroup float* swb = WROW ? sxb : (sw + bi * BN);
                if (all_held) {
#pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(CAP, ct, i_, r_, n_) {
                        const float s = WROW ? sxb[r_] : (sxb[r_] * swb[n_]);
                        acc[i_] = metal::fma(float(ct[i_]), s, acc[i_]);
                    }
                } else {
#pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(hm, CAP, ct, i_, r_, n_) {
                        const float s = WROW ? sxb[r_] : (sxb[r_] * swb[n_]);
                        acc[i_] = metal::fma(float(ct[i_]), s, acc[i_]);
                    }
                }
            };
            for (int g0 = 0; g0 < nb; g0 += sg_b) {
                if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
                const int cnt = metal::min(sg_b, nb - g0);
                for (int idx = tid; idx < cnt * BM; idx += NT) {
                    const int bi = idx / BM;
                    const int r = idx % BM;
                    sx[bi * BM + r] = float(b.qs__op_xs[(kb0 + size_t(g0 + bi)) * size_t(m_rows) + size_t(metal::min(m0 + r, m_rows - 1))]);
                }
                if constexpr (!WROW) {
                    for (int idx = tid; idx < cnt * BN; idx += NT) {
                        const int bi = idx / BN;
                        const int col = idx % BN;
                        sw[bi * BN + col] = float(b.qs__op_ws[(kb0 + size_t(g0 + bi)) * size_t(n_cols) + size_t(metal::min(n0 + col, n_cols - 1))]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                {
                    auto sa0 = tA.template slice<FB, BM>(g0 * FB, 0);
                    auto sb0 = tB.template slice<FB, BN>(g0 * FB, 0);
                    op.run(sa0, sb0, c0);
                }
                for (int bi = 1; bi < cnt; ++bi) {
                    const int g = g0 + bi;
                    auto sa = tA.template slice<FB, BM>(g * FB, 0);
                    auto sb = tB.template slice<FB, BN>(g * FB, 0);
                    if ((bi & 1) != 0) {
                        op.run(sa, sb, c1);
                        fold_ct(c0, bi - 1);
                    } else {
                        op.run(sa, sb, c0);
                        fold_ct(c1, bi - 1);
                    }
                }
                if (((cnt - 1) & 1) != 0) fold_ct(c1, cnt - 1);
                else fold_ct(c0, cnt - 1);
            }
        } else {
            for (int g0 = 0; g0 < nb; g0 += sg_b) {
                if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
                const int cnt = metal::min(sg_b, nb - g0);
                for (int idx = tid; idx < cnt * BM; idx += NT) {
                    const int bi = idx / BM;
                    const int r = idx % BM;
                    sx[bi * BM + r] = float(b.qs__op_xs[(kb0 + size_t(g0 + bi)) * size_t(m_rows) + size_t(metal::min(m0 + r, m_rows - 1))]);
                }
                if constexpr (!WROW) {
                    for (int idx = tid; idx < cnt * BN; idx += NT) {
                        const int bi = idx / BN;
                        const int col = idx % BN;
                        sw[bi * BN + col] = float(b.qs__op_ws[(kb0 + size_t(g0 + bi)) * size_t(n_cols) + size_t(metal::min(n0 + col, n_cols - 1))]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int bi = 0; bi < cnt; ++bi) {
                    const int g = g0 + bi;
                    auto sa = tA.template slice<FB, BM>(g * FB, 0);
                    auto sb = tB.template slice<FB, BN>(g * FB, 0);
                    op.run(sa, sb, c0);
                    const threadgroup float* sxb = sx + bi * BM;
                    const threadgroup float* swb = WROW ? sxb : (sw + bi * BN);
                    if (all_held) {
#pragma clang loop unroll(full)
                        TNX_FOR_ALL_IN(CAP, c0, i_, r_, n_) {
                            const float s = WROW ? sxb[r_] : (sxb[r_] * swb[n_]);
                            acc[i_] = metal::fma(float(c0[i_]), s, acc[i_]);
                        }
                    } else {
#pragma clang loop unroll(full)
                        TNX_FOR_HELD_IN(hm, CAP, c0, i_, r_, n_) {
                            const float s = WROW ? sxb[r_] : (sxb[r_] * swb[n_]);
                            acc[i_] = metal::fma(float(c0[i_]), s, acc[i_]);
                        }
                    }
                }
            }
        }

        if constexpr (SPLIT_GT1) {
            Store::template store_tile_split<BM, BN, CAP>(b, op, a0, b0, hm, all_held, over, acc, ks, m0, n0, rows, cols, m_rows, n_cols);
        } else {
            Store::template store_tile<BM, BN, CAP>(b, op, a0, b0, hm, all_held, over, acc, m0, n0, rows, cols, m_rows, n_cols);
        }
    }
#endif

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
        constexpr int K_DIM = Loader::kK;
        constexpr int SPLIT = Loader::kSplit;
        constexpr int KL = Loader::kKl;
        constexpr int FB = Loader::kFb;     // 256
        constexpr int NB = Loader::kNb;     // KL / 256 (always even: 2, 4, 8, 16)
        constexpr int SG_B = Loader::kSgB;  // == NB
        constexpr int NT = NSG * 32;
        constexpr int CAP = (BM * BN) / NT; // 32
        static_assert(CAP <= 64, "DenseInt8FoldCore CAP must fit 64-bit held mask");
        static_assert(NB >= 2 && (NB % 2) == 0, "DenseInt8FoldCore NB must be even >= 2");
        static_assert(DenseInt8FoldCore::template smem_bytes<Binding>() <= 32768u, "DenseInt8FoldCore SMEM > 32 KiB");

        const int m_rows = int(p.qs__op_m_rows);
        const int n_cols = int(p.qs__op_n_cols);
        (void)p.qs__op_k_dim;

        if constexpr (Loader::kIsExt) {
            int ks = 0, tm = 0, tn = 0;
            if (!::qs_hooks::qs_di8_decode_tile_fc(int(QS_BLOCK_IDX_X()), m_rows, n_cols, BM, BN, ks, tm, tn)) return;
            const int m0 = tm * BM;
            const int n0 = tn * BN;
            const int rows = metal::min(BM, m_rows - m0);
            const int cols = metal::min(BN, n_cols - n0);
            const int tid = int(QS_HW_WARP_ID()) * 32 + int(QS_HW_LANE_ID());
            const int k_dim = tnx_fc_di8_k;
            const int kl = k_dim / tnx_fc_di8_split;
            threadgroup float* sx = reinterpret_cast<threadgroup float*>(smem_raw);
            threadgroup float* sw = sx + SG_B * BM;
            ::qs_hooks::qs_dense_i8_acc<CAP> acc;
            if (tnx_fc_di8_fb == 32) {
                run_ext_fb<BM, BN, NSG, 32, Loader::kWrow, Loader::kSplitGt1, Store>(b, sx, sw, acc, ks, m0, n0, rows, cols, m_rows, n_cols, k_dim, kl, tid);
            } else if (tnx_fc_di8_fb == 64) {
                run_ext_fb<BM, BN, NSG, 64, Loader::kWrow, Loader::kSplitGt1, Store>(b, sx, sw, acc, ks, m0, n0, rows, cols, m_rows, n_cols, k_dim, kl, tid);
            } else if (tnx_fc_di8_fb == 128) {
                run_ext_fb<BM, BN, NSG, 128, Loader::kWrow, Loader::kSplitGt1, Store>(b, sx, sw, acc, ks, m0, n0, rows, cols, m_rows, n_cols, k_dim, kl, tid);
            } else {
                run_ext_fb<BM, BN, NSG, 256, Loader::kWrow, Loader::kSplitGt1, Store>(b, sx, sw, acc, ks, m0, n0, rows, cols, m_rows, n_cols, k_dim, kl, tid);
            }
        } else if constexpr (SPLIT == 1) {
            int tm = 0;
            int tn = 0;
            if (!Loader::decode_tile(int(QS_BLOCK_IDX_X()), m_rows, n_cols, tm, tn)) return;

            const int m0 = tm * BM;
            const int n0 = tn * BN;
            const int rows = metal::min(BM, m_rows - m0);
            const int cols = metal::min(BN, n_cols - n0);
            const int tid = int(QS_HW_WARP_ID()) * 32 + int(QS_HW_LANE_ID());

            threadgroup float* sx = reinterpret_cast<threadgroup float*>(smem_raw);
            threadgroup float* sw = sx + SG_B * BM;

            // Single prologue stage (SG_B == NB for all served K in {512, 1024, 2048, 4096}), 0 in-loop barriers.
            Loader::stage_scales(b, tid, m0, n0, m_rows, n_cols, sx, sw);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            constexpr auto desc = matmul2d_descriptor(
                BM, BN, FB, false, true, false,
                matmul2d_descriptor::mode::multiply
            );
            matmul2d<desc, execution_simdgroups<NSG>> op;

            if (rows == BM && cols == BN) {
                tensor<device int8_t, extents<int32_t, K_DIM, BM>, tensor_inline> tA(
                    Loader::x_tile_ptr(b, m0),
                    extents<int32_t, K_DIM, BM>(),
                    array<int32_t, 2>({1, K_DIM})
                );
                tensor<device int8_t, extents<int32_t, K_DIM, BN>, tensor_inline> tB(
                    Loader::w_tile_ptr(b, n0),
                    extents<int32_t, K_DIM, BN>(),
                    array<int32_t, 2>({1, K_DIM})
                );
                run_body<BM, BN, FB, NB, CAP, Store>(b, op, tA, tB, sx, sw, m0, n0, BM, BN, m_rows, n_cols);
            } else {
                tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
                    Loader::x_tile_ptr(b, m0),
                    dextents<int32_t, 2>(K_DIM, rows),
                    array<int32_t, 2>({1, K_DIM})
                );
                tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
                    Loader::w_tile_ptr(b, n0),
                    dextents<int32_t, 2>(K_DIM, cols),
                    array<int32_t, 2>({1, K_DIM})
                );
                run_body<BM, BN, FB, NB, CAP, Store>(b, op, tA, tB, sx, sw, m0, n0, rows, cols, m_rows, n_cols);
            }
        } else {
            int ks = 0;
            int tm = 0;
            int tn = 0;
            if (!Loader::decode_tile_split(int(QS_BLOCK_IDX_X()), m_rows, n_cols, ks, tm, tn)) return;

            const int m0 = tm * BM;
            const int n0 = tn * BN;
            const int rows = metal::min(BM, m_rows - m0);
            const int cols = metal::min(BN, n_cols - n0);
            const int tid = int(QS_HW_WARP_ID()) * 32 + int(QS_HW_LANE_ID());

            threadgroup float* sx = reinterpret_cast<threadgroup float*>(smem_raw);
            threadgroup float* sw = sx + SG_B * BM;

            Loader::stage_scales_split(b, tid, ks, m0, n0, m_rows, n_cols, sx, sw);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            constexpr auto desc = matmul2d_descriptor(
                BM, BN, FB, false, true, false,
                matmul2d_descriptor::mode::multiply
            );
            matmul2d<desc, execution_simdgroups<NSG>> op;

            if (rows == BM && cols == BN) {
                tensor<device int8_t, extents<int32_t, KL, BM>, tensor_inline> tA(
                    Loader::x_tile_ptr_split(b, m0, ks),
                    extents<int32_t, KL, BM>(),
                    array<int32_t, 2>({1, K_DIM})
                );
                tensor<device int8_t, extents<int32_t, KL, BN>, tensor_inline> tB(
                    Loader::w_tile_ptr_split(b, n0, ks),
                    extents<int32_t, KL, BN>(),
                    array<int32_t, 2>({1, K_DIM})
                );
                run_body_split<BM, BN, FB, NB, CAP, Store>(b, op, tA, tB, sx, sw, ks, m0, n0, BM, BN, m_rows, n_cols);
            } else {
                tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
                    Loader::x_tile_ptr_split(b, m0, ks),
                    dextents<int32_t, 2>(KL, rows),
                    array<int32_t, 2>({1, K_DIM})
                );
                tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
                    Loader::w_tile_ptr_split(b, n0, ks),
                    dextents<int32_t, 2>(KL, cols),
                    array<int32_t, 2>({1, K_DIM})
                );
                run_body_split<BM, BN, FB, NB, CAP, Store>(b, op, tA, tB, sx, sw, ks, m0, n0, rows, cols, m_rows, n_cols);
            }
        }
#else
        (void)b; (void)p; (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // QS_DENSE_INT8_FOLD_CORE_QKH_HPP
