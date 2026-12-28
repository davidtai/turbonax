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
//   - With `T == float`: DeepSeek's LM head and draft head (K 5120 and 7168) on schedules 1 and 4.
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
        return qs_u32(Loader::kSgB) * qs_u32(Loader::kBm + Loader::kBn) * 4u;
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

        Store::Impl::template store_tile<BM, BN, CAP>(b, op, a0, b0, hm, all_held, over, acc, m0, n0, rows, cols, m_rows, n_cols);
    }

    /// `run_body` for more blocks than TG SRAM holds scales for: stages and folds `kSgB` blocks at a time.
    /// A separate body because sharing the loops with `run_body` changes the compiled code of the K <= 4096 graphs.
    template <int BM, int BN, int FB, int CAP, typename Loader, typename Store, typename Bindings, typename OpT, typename TA, typename TB>
    static QS_DEVICE QS_FORCEINLINE void run_body_chunked(
        QS_CONST_REF(Bindings) b,
        thread OpT& op,
        thread TA& tA,
        thread TB& tB,
        threadgroup float* sx,
        threadgroup float* sw,
        uint tid,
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

        for (int g0 = 0; g0 < Loader::kNb; g0 += Loader::kSgB) {
            const int left = Loader::kNb - g0;
            const int cnt = (left < Loader::kSgB) ? left : Loader::kSgB;
            if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            Loader::stage_scales_chunk(b, tid, g0, cnt, m0, n0, m_rows, n_cols, sx, sw);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (all_held) {
                for (int bi = 0; bi < cnt; ++bi) {
                    auto sa = tA.template slice<FB, BM>((g0 + bi) * FB, 0);
                    auto sb = tB.template slice<FB, BN>((g0 + bi) * FB, 0);
                    op.run(sa, sb, c0);
                    const threadgroup float* sxb = sx + bi * BM;
                    const threadgroup float* swb = sw + bi * BN;
#pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(CAP, c0, i_, r_, n_) {
                        acc[i_] = metal::fma(float(c0[i_]), sxb[r_] * swb[n_], acc[i_]);
                    }
                }
            } else {
                for (int bi = 0; bi < cnt; ++bi) {
                    auto sa = tA.template slice<FB, BM>((g0 + bi) * FB, 0);
                    auto sb = tB.template slice<FB, BN>((g0 + bi) * FB, 0);
                    op.run(sa, sb, c0);
                    const threadgroup float* sxb = sx + bi * BM;
                    const threadgroup float* swb = sw + bi * BN;
#pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(hm, CAP, c0, i_, r_, n_) {
                        acc[i_] = metal::fma(float(c0[i_]), sxb[r_] * swb[n_], acc[i_]);
                    }
                }
            }
        }

        Store::Impl::template store_tile<BM, BN, CAP>(b, op, a0, b0, hm, all_held, over, acc, m0, n0, rows, cols, m_rows, n_cols);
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
        constexpr int NB = Loader::kNb;     // KL / 256 (always even)
        constexpr int SG_B = Loader::kSgB;  // blocks whose scales TG SRAM holds
        constexpr int NT = NSG * 32;
        constexpr int CAP = (BM * BN) / NT; // 32
        static_assert(CAP <= 64, "DenseInt8FoldCore CAP must fit 64-bit held mask");
        static_assert(NB >= 2 && (NB % 2) == 0, "DenseInt8FoldCore NB must be even >= 2");
        static_assert(DenseInt8FoldCore::template smem_bytes<Binding>() <= 32768u, "DenseInt8FoldCore SMEM > 32 KiB");

        const int m_rows = int(p.qs__op_m_rows);
        const int n_cols = int(p.qs__op_n_cols);
        (void)p.qs__op_k_dim;

        if constexpr (SPLIT == 1) {
            int tm = 0;
            int tn = 0;
            if (!Loader::decode_tile(int(QS_BLOCK_IDX_X()), m_rows, n_cols, tm, tn)) return;

            const int m0 = tm * BM;
            const int n0 = tn * BN;
            const int rows = metal::min(BM, m_rows - m0);
            const int cols = metal::min(BN, n_cols - n0);
            const uint tid = QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID();

            threadgroup float* sx = reinterpret_cast<threadgroup float*>(smem_raw);
            threadgroup float* sw = sx + SG_B * BM;

            // K <= 4096: one prologue stage, 0 in-loop barriers. Above that, `run_body_chunked` stages chunk by chunk.
            if constexpr (SG_B == NB) {
                Loader::stage_scales(b, tid, m0, n0, m_rows, n_cols, sx, sw);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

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
                if constexpr (SG_B == NB) {
                    run_body<BM, BN, FB, NB, CAP, Store>(b, op, tA, tB, sx, sw, m0, n0, BM, BN, m_rows, n_cols);
                } else {
                    run_body_chunked<BM, BN, FB, CAP, Loader, Store>(b, op, tA, tB, sx, sw, tid, m0, n0, BM, BN, m_rows, n_cols);
                }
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
                if constexpr (SG_B == NB) {
                    run_body<BM, BN, FB, NB, CAP, Store>(b, op, tA, tB, sx, sw, m0, n0, rows, cols, m_rows, n_cols);
                } else {
                    run_body_chunked<BM, BN, FB, CAP, Loader, Store>(b, op, tA, tB, sx, sw, tid, m0, n0, rows, cols, m_rows, n_cols);
                }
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
            const uint tid = QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID();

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
