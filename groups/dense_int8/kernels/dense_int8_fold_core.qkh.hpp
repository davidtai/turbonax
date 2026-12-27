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

namespace qs_hooks {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Threadgroup-staged block-scale reader for `DenseInt8FoldCore::run_fold_tile`.
template <int BM_V, int BN_V>
struct TgStagedFoldScaleSrc {
    struct Ctx {
        const threadgroup float* sx;
        const threadgroup float* sw;
    };
    struct Block {
        const threadgroup float* sxb;
        const threadgroup float* swb;
    };

    static QS_DEVICE QS_FORCEINLINE Block prepare_block(Ctx ctx, int bi) {
        return { ctx.sx + bi * BM_V, ctx.sw + bi * BN_V };
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float scale(
        QS_CONST_REF(Bindings),
        Block blk,
        int r,
        int col,
        int,
        int,
        int,
        int,
        int
    ) {
        return blk.sxb[r] * blk.swb[col];
    }
};
#endif

} // namespace qs_hooks

namespace qs_cores {

struct DenseInt8FoldCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        typedef typename Binding::in_t::Impl Loader;
        return qs_u32(Loader::kSgB) * qs_u32(Loader::kBm + Loader::kBn) * 4u;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    /// Single unified block-fold NAX GEMM body shared by:
    ///   - Served `DenseInt8FoldCore` (`kStaticNb > 0`, `kDynamicStage == false`, `TgStagedFoldScaleSrc`)
    ///   - `DenseInt8FoldExtCore` (`kStaticNb == 0`, `kDynamicStage == true`, `TgStagedFoldScaleSrc` + optional `c0`/`c1` pipe)
    ///   - `DenseInt8NarrowExtCore` BM=32/64 B256F (`kStaticNb == 0`, `kDynamicStage == false`, direct `ScaleSrc`, 0 SMEM)
    template <
        int BM, int BN, int NSG, int FB, bool SPLIT_GT1,
        int kStaticNb, bool kDynamicStage,
        typename ScaleSrc, typename Store,
        typename Bindings, typename OpT, typename TA, typename TB
    >
    static QS_DEVICE QS_FORCEINLINE void run_fold_tile(
        QS_CONST_REF(Bindings) b,
        thread OpT& op,
        thread TA& tA,
        thread TB& tB,
        typename ScaleSrc::Ctx scale_ctx,
        threadgroup float* sx,
        threadgroup float* sw,
        int ks,
        int m0,
        int n0,
        int rows,
        int cols,
        int m_rows,
        int n_cols,
        int nb_dyn,
        int tid,
        bool use_pipe
    ) {
        using namespace mpp::tensor_ops;
        constexpr int NT = NSG * 32;
        constexpr int CAP = (BM * BN) / NT;

        auto a0 = tA.template slice<FB, BM>(0, 0);
        auto b0 = tB.template slice<FB, BN>(0, 0);
        auto c0 = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int32_t>();

        bool over = false;
        const ulong hm = ::qs_hooks::qs_dense_i8_held_mask<CAP>(c0, over);
        const bool all_held = (hm == TNX_FULL_MASK(CAP));

        ::qs_hooks::qs_dense_i8_acc<CAP> acc;
        ::qs_hooks::qs_dense_i8_acc_zero<CAP>(acc);

        if constexpr (!kDynamicStage && kStaticNb > 0) {
            (void)sx;
            (void)sw;
            (void)ks;
            (void)nb_dyn;
            (void)tid;
            (void)use_pipe;
            if (all_held) {
                for (int bi = 0; bi < kStaticNb; ++bi) {
                    auto sa = tA.template slice<FB, BM>(bi * FB, 0);
                    auto sb = tB.template slice<FB, BN>(bi * FB, 0);
                    op.run(sa, sb, c0);
                    const typename ScaleSrc::Block blk = ScaleSrc::prepare_block(scale_ctx, bi);
#pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(CAP, c0, i_, r_, n_) {
                        // DenseInt8FoldCore B256F scale fold
                        acc[i_] = metal::fma(float(c0[i_]), ScaleSrc::scale(b, blk, r_, n_, m0, n0, m_rows, n_cols, kStaticNb), acc[i_]);
                    }
                }
            } else {
                for (int bi = 0; bi < kStaticNb; ++bi) {
                    auto sa = tA.template slice<FB, BM>(bi * FB, 0);
                    auto sb = tB.template slice<FB, BN>(bi * FB, 0);
                    op.run(sa, sb, c0);
                    const typename ScaleSrc::Block blk = ScaleSrc::prepare_block(scale_ctx, bi);
#pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(hm, CAP, c0, i_, r_, n_) {
                        acc[i_] = metal::fma(float(c0[i_]), ScaleSrc::scale(b, blk, r_, n_, m0, n0, m_rows, n_cols, kStaticNb), acc[i_]);
                    }
                }
            }
        } else if constexpr (!kDynamicStage) {
            (void)sx;
            (void)sw;
            (void)ks;
            (void)tid;
            (void)use_pipe;
            for (int g = 0; g < nb_dyn; ++g) {
                auto sa = tA.template slice<FB, BM>(g * FB, 0);
                auto sb = tB.template slice<FB, BN>(g * FB, 0);
                op.run(sa, sb, c0);
                const typename ScaleSrc::Block blk = ScaleSrc::prepare_block(scale_ctx, g);
                if (all_held) {
#pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(CAP, c0, i_, r_, n_) {
                        const float s = ScaleSrc::scale(b, blk, r_, n_, m0, n0, m_rows, n_cols, nb_dyn);
                        acc[i_] = metal::fma(float(c0[i_]), s, acc[i_]);
                    }
                } else {
#pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(hm, CAP, c0, i_, r_, n_) {
                        const float s = ScaleSrc::scale(b, blk, r_, n_, m0, n0, m_rows, n_cols, nb_dyn);
                        acc[i_] = metal::fma(float(c0[i_]), s, acc[i_]);
                    }
                }
            }
        } else {
            const int nb = nb_dyn;
            const int sg_b = (nb <= 16) ? nb : 8;
            const size_t kb0 = size_t(ks) * size_t(nb);
            auto stage_chunk = [&](int g0, int cnt) __attribute__((always_inline)) {
                if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int idx = tid; idx < cnt * BM; idx += NT) {
                    const int bi = idx / BM;
                    const int r = idx % BM;
                    const int mr = (m0 + r < m_rows) ? (m0 + r) : (m_rows - 1);
                    sx[bi * BM + r] = float(b.qs__op_xs[(kb0 + size_t(g0 + bi)) * size_t(m_rows) + size_t(mr)]);
                }
                for (int idx = tid; idx < cnt * BN; idx += NT) {
                    const int bi = idx / BN;
                    const int col = idx % BN;
                    const int nc = (n0 + col < n_cols) ? (n0 + col) : (n_cols - 1);
                    sw[bi * BN + col] = float(b.qs__op_ws[(kb0 + size_t(g0 + bi)) * size_t(n_cols) + size_t(nc)]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            };
            auto fold_ct = [&](thread decltype(c0)& ct, int bi) __attribute__((always_inline)) {
                const typename ScaleSrc::Block blk = ScaleSrc::prepare_block(scale_ctx, bi);
                if (all_held) {
#pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(CAP, ct, i_, r_, n_) {
                        const float s = ScaleSrc::scale(b, blk, r_, n_, m0, n0, m_rows, n_cols, nb);
                        acc[i_] = metal::fma(float(ct[i_]), s, acc[i_]);
                    }
                } else {
#pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(hm, CAP, ct, i_, r_, n_) {
                        const float s = ScaleSrc::scale(b, blk, r_, n_, m0, n0, m_rows, n_cols, nb);
                        acc[i_] = metal::fma(float(ct[i_]), s, acc[i_]);
                    }
                }
            };
            auto run_unpiped = [&]() __attribute__((always_inline)) {
                for (int g0 = 0; g0 < nb; g0 += sg_b) {
                    const int cnt = (sg_b < (nb - g0)) ? sg_b : (nb - g0);
                    stage_chunk(g0, cnt);
                    for (int bi = 0; bi < cnt; ++bi) {
                        const int g = g0 + bi;
                        auto sa = tA.template slice<FB, BM>(g * FB, 0);
                        auto sb = tB.template slice<FB, BN>(g * FB, 0);
                        op.run(sa, sb, c0);
                        fold_ct(c0, bi);
                    }
                }
            };
            if constexpr (CAP <= 32) {
                if (use_pipe) {
                    auto c1 = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int32_t>();
                    for (int g0 = 0; g0 < nb; g0 += sg_b) {
                        const int cnt = (sg_b < (nb - g0)) ? sg_b : (nb - g0);
                        stage_chunk(g0, cnt);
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
                    run_unpiped();
                }
            } else {
                (void)use_pipe;
                run_unpiped();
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
        typedef ::qs_hooks::TgStagedFoldScaleSrc<BM, BN> ScaleSrc;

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
            typename ScaleSrc::Ctx sctx = { sx, sw };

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
                run_fold_tile<BM, BN, NSG, FB, false, NB, false, ScaleSrc, Store>(
                    b, op, tA, tB, sctx, sx, sw, 0, m0, n0, BM, BN, m_rows, n_cols, NB, tid, false);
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
                run_fold_tile<BM, BN, NSG, FB, false, NB, false, ScaleSrc, Store>(
                    b, op, tA, tB, sctx, sx, sw, 0, m0, n0, rows, cols, m_rows, n_cols, NB, tid, false);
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
            typename ScaleSrc::Ctx sctx = { sx, sw };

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
                run_fold_tile<BM, BN, NSG, FB, true, NB, false, ScaleSrc, Store>(
                    b, op, tA, tB, sctx, sx, sw, ks, m0, n0, BM, BN, m_rows, n_cols, NB, tid, false);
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
                run_fold_tile<BM, BN, NSG, FB, true, NB, false, ScaleSrc, Store>(
                    b, op, tA, tB, sctx, sx, sw, ks, m0, n0, rows, cols, m_rows, n_cols, NB, tid, false);
            }
        }
#else
        (void)b; (void)p; (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // QS_DENSE_INT8_FOLD_CORE_QKH_HPP
