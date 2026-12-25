// SPDX-License-Identifier: Apache-2.0
// Portable Apple Metal 4.0 NAX MPP INT8 MatmulCore template for quickgroup-nax-int8.
// Drives LIN-02 (narrow M=1..32), LIN-03 (W8A16 bf16 x int8), LIN-04 (gemmI8Block MODE 2 WROW=0/1,
// MODE2_PIPE double-buffered cooperative tensors, SPLIT=1 & X7 TwoStage SPLIT>1), and MOE-11
// (paired gate/up X10 + B256F X6 + SwiGLU/FWHT256/Quant X1) via compile-time Binding slot policies
// (`Binding::act_t`, `Binding::weight_t`, `Binding::k_fold_t`, `Binding::store_t`).
// Requires `qs_kernel.h` to be concatenated/included before this unit.

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

namespace qs_cores {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
template <int CAP, typename C>
static QS_DEVICE QS_FORCEINLINE ulong qs_mpp_held_mask(thread C& c, thread bool& over) {
    QS_STATIC_ASSERT(CAP <= 64, "one bit per cooperative-tensor element");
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

template <typename StoreT>
struct qs_unwrap_store {
    typedef StoreT type;
};
template <typename Pro, typename Mid, typename Epi>
struct qs_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};
#endif

template <bool PairedN, bool NarrowM16>
struct NaxMatmulDispatch;

// ── Single-weight NAX Int8 GEMM (LIN-04: WROW=0, WROW=1, MODE2_PIPE, SPLIT=1 / SPLIT>1) ──
template <>
struct NaxMatmulDispatch<false, false> {
    template <typename Binding>
    static constexpr qs_u32 eff_sg_b() {
        return (Binding::Tile::COMPTIME_K > 0u &&
                ((Binding::Tile::COMPTIME_K / Binding::Tile::SPLIT_K) / Binding::Tile::FG) < Binding::Tile::SG_B)
            ? ((Binding::Tile::COMPTIME_K / Binding::Tile::SPLIT_K) / Binding::Tile::FG)
            : Binding::Tile::SG_B;
    }

    template <typename Binding>
    static constexpr qs_u32 scale_smem_bytes() {
        return Binding::k_fold_t::uses_smem
            ? ((eff_sg_b<Binding>() * (Binding::Tile::BM + (Binding::k_fold_t::uses_w_scales ? Binding::Tile::BN : 0u)) * 4u + 15u) & ~15u)
            : 16u;
    }

    template <typename Binding>
    static constexpr qs_u32 tgp_staging_smem_bytes() {
        return Binding::weight_t::uses_tgp_staging
            ? ((2u * (Binding::Tile::BM + Binding::Tile::BN) * (Binding::weight_t::tgp_bk + 16u) + 15u) & ~15u)
            : 0u;
    }

    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return scale_smem_bytes<Binding>() + tgp_staging_smem_bytes<Binding>();
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace mpp::tensor_ops;
        typedef typename Binding::Tile T;
        typedef typename Binding::act_t ActLoader;
        typedef typename Binding::weight_t WeightLoader;
        typedef typename Binding::k_fold_t KFold;
        typedef typename qs_unwrap_store<typename Binding::store_t>::type Store;

        QS_STATIC_ASSERT(ActLoader::is_direct_tensor && !ActLoader::uses_tgp_staging,
                         "NaxMatmulDispatch<false, false> requires direct ActLoader");
        QS_STATIC_ASSERT((WeightLoader::is_direct_tensor != WeightLoader::uses_tgp_staging) && (WeightLoader::k_quantum == T::FG),
                         "NaxMatmulDispatch<false, false> requires direct or TGP-staged WeightLoader with k_quantum == FG");

        constexpr qs_u32 BM = T::BM;
        constexpr qs_u32 BN = T::BN;
        constexpr qs_u32 FG = T::FG;
        constexpr qs_u32 NSG = T::NSG;
        constexpr qs_u32 NT = NSG * 32u;
        constexpr qs_u32 CAP = (BM * BN) / NT;
        constexpr qs_u32 SG_B = eff_sg_b<Binding>();
        constexpr qs_u32 SPLIT = T::SPLIT_K;
        constexpr qs_u32 SWZ = T::SWZ;
        constexpr qs_u32 CN = T::COMPTIME_N;
        constexpr qs_u32 CK = T::COMPTIME_K;
        constexpr bool USE_PIPE = T::MODE2_PIPE && (CAP <= 32u);

        const int M = (int)p.qs__op_m_dim;
        const int N = (CN > 0u) ? (int)CN : (int)p.qs__op_n_dim;
        const int K = (CK > 0u) ? (int)CK : (int)p.qs__op_k_dim;
        if (M <= 0 || N <= 0 || K <= 0) return;
        int m0 = 0;
        int n0 = 0;
        int ks = 0;
        if constexpr (SWZ > 0u) {
            const qs_u32 uTM = ((qs_u32)M + BM - 1u) / BM;
            const qs_u32 uTN = (CN > 0u) ? ((CN + BN - 1u) / BN) : (((qs_u32)N + BN - 1u) / BN);
            const qs_u32 tg_flat = QS_BLOCK_IDX_X();
            qs_u32 t = tg_flat;
            if constexpr (SPLIT > 1u) {
                const qs_u32 per_slice = uTM * uTN;
                ks = (int)(tg_flat / per_slice);
                t = tg_flat % per_slice;
            }
            constexpr qs_u32 GRP_MAX = 1u << SWZ;
            const qs_u32 GRP = (GRP_MAX < uTM) ? GRP_MAX : uTM;
            const qs_u32 full_m_tiles = (uTM / GRP) * GRP * uTN;
            qs_u32 tm_base = 0u;
            qs_u32 band_h = 0u;
            qs_u32 t_band = 0u;
            if (t < full_m_tiles) {
                const qs_u32 row_band = t / (GRP * uTN);
                tm_base = row_band * GRP;
                band_h = GRP;
                t_band = t - row_band * (GRP * uTN);
            } else {
                tm_base = (uTM / GRP) * GRP;
                band_h = uTM - tm_base;
                t_band = t - full_m_tiles;
            }
            const qs_u32 GC = (GRP_MAX < uTN) ? GRP_MAX : uTN;
            const qs_u32 BC_FULL = uTN / GC;
            const qs_u32 full_n_tiles = band_h * (BC_FULL * GC);
            qs_u32 tn_base = 0u;
            qs_u32 w_idx = 0u;
            if (t_band < full_n_tiles) {
                const qs_u32 col_blk = t_band / (band_h * GC);
                tn_base = col_blk * GC;
                w_idx = t_band - col_blk * (band_h * GC);
            } else {
                tn_base = BC_FULL * GC;
                w_idx = t_band - full_n_tiles;
            }
            const qs_u32 tm = tm_base + (w_idx % band_h);
            const qs_u32 tn = tn_base + (w_idx / band_h);
            m0 = (int)(tm * BM);
            n0 = (int)(tn * BN);
        } else {
            m0 = (int)QS_BLOCK_IDX_Y() * (int)BM;
            n0 = (int)QS_BLOCK_IDX_X() * (int)BN;
            if constexpr (SPLIT > 1u) ks = (int)qs_tgid3.z;
        }
        if (m0 >= M || n0 >= N || ks >= (int)SPLIT) return;

        const int rows = (M - m0 < (int)BM) ? (M - m0) : (int)BM;
        const int cols = (N - n0 < (int)BN) ? (N - n0) : (int)BN;
        const int KL = (CK > 0u) ? (int)(CK / SPLIT) : ((SPLIT == 1u) ? K : (int)((qs_u32)K / SPLIT));
        const int NB = (CK > 0u) ? (int)((CK / SPLIT) / FG) : (int)((qs_u32)KL / FG);
        const int tid = (int)(QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID());
        const size_t kb0 = (SPLIT == 1u) ? 0ul : ((size_t)ks * (size_t)NB);
        const size_t k_slice_off = (size_t)ks * (size_t)KL;

        if constexpr (WeightLoader::uses_tgp_staging) {
            constexpr qs_u32 BK = WeightLoader::tgp_bk;
            constexpr qs_u32 BK_PAD = BK + 16u;
            constexpr qs_u32 STEPS = FG / BK;
            QS_STATIC_ASSERT(BK >= 32u && (BK % 16u) == 0u && (FG % BK) == 0u,
                             "TGP-staged WeightLoader requires tgp_bk >= 32, multiple of 16, dividing FG");
            QS_STATIC_ASSERT(smem_bytes<Binding>() <= 16384u,
                             "TGP-staged NAX matmul must keep static threadgroup memory <= 16 KiB");

            threadgroup float* sx = reinterpret_cast<threadgroup float*>(smem);
            threadgroup float* sw = KFold::uses_w_scales ? (sx + SG_B * BM) : sx;
            threadgroup int8_t* a_tg0 = reinterpret_cast<threadgroup int8_t*>(smem + scale_smem_bytes<Binding>());
            threadgroup int8_t* a_tg1 = a_tg0 + (BM * BK_PAD);
            threadgroup int8_t* w_tg0 = a_tg1 + (BM * BK_PAD);
            threadgroup int8_t* w_tg1 = w_tg0 + (BN * BK_PAD);

            using a_tgp_tensor = metal::tensor<threadgroup int8_t, metal::extents<int, (int)BK, (int)BM>, metal::tensor_inline>;
            using b_tgp_tensor = metal::tensor<threadgroup int8_t, metal::extents<int, (int)BK, (int)BN>, metal::tensor_inline>;
            constexpr auto desc_m = matmul2d_descriptor((int)BM, (int)BN, (int)BK, false, true, false, matmul2d_descriptor::mode::multiply);
            constexpr auto desc_a = matmul2d_descriptor((int)BM, (int)BN, (int)BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc_m, execution_simdgroups<(int)NSG>> op_m;
            matmul2d<desc_a, execution_simdgroups<(int)NSG>> op_a;

            a_tgp_tensor a0(a_tg0, metal::extents<int, (int)BK, (int)BM>(), metal::array<int, 2>({1, (int)BK_PAD}));
            b_tgp_tensor b0(w_tg0, metal::extents<int, (int)BK, (int)BN>(), metal::array<int, 2>({1, (int)BK_PAD}));
            auto c0 = op_m.template get_destination_cooperative_tensor<a_tgp_tensor, b_tgp_tensor, int32_t>();

            bool over = false;
            const ulong hm = qs_mpp_held_mask<(int)CAP>(c0, over);
            const ulong full_mask = (CAP == 64u) ? ~0ul : ((1ul << CAP) - 1ul);
            const bool all_held = (hm == full_mask);

            float acc[CAP];
#pragma clang loop unroll(full)
            for (qs_u32 i = 0u; i < CAP; ++i) acc[i] = 0.0f;

            ushort rn_pack[CAP];
#pragma clang loop unroll(full)
            for (qs_u32 i = 0u; i < CAP; ++i) rn_pack[i] = 0u;
            if (all_held) {
#pragma clang loop unroll(full)
                for (short i = 0; i < (short)CAP; ++i) {
                    const auto ids = c0.get_multidimensional_index(i);
                    rn_pack[i] = ushort((((int)ids[1]) << 8) | ((int)ids[0]));
                }
            } else {
#pragma clang loop unroll(full)
                for (short i = 0; i < (short)CAP; ++i) {
                    if (((hm >> i) & 1ul) != 0ul) {
                        const auto ids = c0.get_multidimensional_index(i);
                        rn_pack[i] = ushort((((int)ids[1]) << 8) | ((int)ids[0]));
                    }
                }
            }

            const size_t nb_total = (CK > 0u) ? (size_t)(CK / FG) : (size_t)((qs_u32)K / FG);
            const int nsl_total = NB * (int)STEPS;
            if (nsl_total > 0) {
                if constexpr (KFold::uses_smem) {
                    const int cnt0 = (NB < (int)SG_B) ? NB : (int)SG_B;
                    if constexpr (WeightLoader::has_inline_w_scales) {
                        KFold::template stage_scales_inline<BM, BN, SG_B, NT>(b, M, N, nb_total, sx, sw, tid, kb0, 0, cnt0, m0, n0);
                    } else {
                        KFold::template stage_scales<BM, BN, SG_B, NT>(b, M, N, sx, sw, tid, kb0, 0, cnt0, m0, n0);
                    }
                }
                ActLoader::template stage_tgp<BM, BK, BK_PAD, NT>(b, a_tg0, tid, m0, k_slice_off, M, K);
                WeightLoader::template stage_tgp<BN, BK, BK_PAD, NT>(b, p, w_tg0, tid, n0, k_slice_off, N, K);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (int g0 = 0; g0 < NB; g0 += (int)SG_B) {
                    const int rem = NB - g0;
                    const int cnt = (rem < (int)SG_B) ? rem : (int)SG_B;
                    if (g0 > 0) {
                        if constexpr (KFold::uses_smem) {
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if constexpr (WeightLoader::has_inline_w_scales) {
                                KFold::template stage_scales_inline<BM, BN, SG_B, NT>(b, M, N, nb_total, sx, sw, tid, kb0, g0, cnt, m0, n0);
                            } else {
                                KFold::template stage_scales<BM, BN, SG_B, NT>(b, M, N, sx, sw, tid, kb0, g0, cnt, m0, n0);
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }
                    }
                    for (int blk = 0; blk < cnt; ++blk) {
                        const int g = g0 + blk;
                        for (int st = 0; st < (int)STEPS; ++st) {
                            const int sl = g * (int)STEPS + st;
                            threadgroup int8_t* a_cur = ((sl & 1) == 0) ? a_tg0 : a_tg1;
                            threadgroup int8_t* a_nxt = ((sl & 1) == 0) ? a_tg1 : a_tg0;
                            threadgroup int8_t* w_cur = ((sl & 1) == 0) ? w_tg0 : w_tg1;
                            threadgroup int8_t* w_nxt = ((sl & 1) == 0) ? w_tg1 : w_tg0;
                            a_tgp_tensor sA(a_cur, metal::extents<int, (int)BK, (int)BM>(), metal::array<int, 2>({1, (int)BK_PAD}));
                            b_tgp_tensor sB(w_cur, metal::extents<int, (int)BK, (int)BN>(), metal::array<int, 2>({1, (int)BK_PAD}));
                            if (st == 0) {
                                op_m.run(sA, sB, c0);
                            } else {
                                op_a.run(sA, sB, c0);
                            }
                            if (sl + 1 < nsl_total) {
                                const size_t k_nxt = k_slice_off + (size_t)(sl + 1) * (size_t)BK;
                                ActLoader::template stage_tgp<BM, BK, BK_PAD, NT>(b, a_nxt, tid, m0, k_nxt, M, K);
                                WeightLoader::template stage_tgp<BN, BK, BK_PAD, NT>(b, p, w_nxt, tid, n0, k_nxt, N, K);
                                threadgroup_barrier(mem_flags::mem_threadgroup);
                            }
                        }
                        if constexpr (KFold::uses_smem) {
                            const threadgroup float* sxb = sx + blk * (int)BM;
                            const threadgroup float* swb = KFold::uses_w_scales ? (sw + blk * (int)BN) : sxb;
                            if (all_held) {
#pragma clang loop unroll(full)
                                for (short i = 0; i < (short)CAP; ++i) {
                                    acc[i] = KFold::fold_elem(acc[i], float(c0[i]), sxb, swb, (int)(rn_pack[i] >> 8), (int)(rn_pack[i] & 0xffu));
                                }
                            } else {
#pragma clang loop unroll(full)
                                for (short i = 0; i < (short)CAP; ++i) {
                                    if (((hm >> i) & 1ul) != 0ul) {
                                        acc[i] = KFold::fold_elem(acc[i], float(c0[i]), sxb, swb, (int)(rn_pack[i] >> 8), (int)(rn_pack[i] & 0xffu));
                                    }
                                }
                            }
                        } else {
                            if (all_held) {
#pragma clang loop unroll(full)
                                for (short i = 0; i < (short)CAP; ++i) {
                                    const float sv = KFold::load_scale_prod(b, p, m0 + (int)(rn_pack[i] >> 8), n0 + (int)(rn_pack[i] & 0xffu), kb0 + (size_t)g, nb_total);
                                    acc[i] = metal::fma(float(c0[i]), sv, acc[i]);
                                }
                            } else {
#pragma clang loop unroll(full)
                                for (short i = 0; i < (short)CAP; ++i) {
                                    if (((hm >> i) & 1ul) != 0ul) {
                                        const float sv = KFold::load_scale_prod(b, p, m0 + (int)(rn_pack[i] >> 8), n0 + (int)(rn_pack[i] & 0xffu), kb0 + (size_t)g, nb_total);
                                        acc[i] = metal::fma(float(c0[i]), sv, acc[i]);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            Store::template store_tile<BM, BN, CAP>(op_m, a0, b0, acc, rn_pack, hm, all_held, over, b, M, N, m0, n0, rows, cols, ks);
        } else {
        auto tA = ActLoader::make_tensor(b, m0, k_slice_off, rows, KL, K);
        auto tB = WeightLoader::make_tensor(b, n0, k_slice_off, cols, KL, K);

        constexpr auto desc = matmul2d_descriptor((int)BM, (int)BN, (int)FG, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<(int)NSG>> op;
        auto a0 = tA.template slice<(int)FG, (int)BM>(0, 0);
        auto b0 = tB.template slice<(int)FG, (int)BN>(0, 0);
        auto c0 = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int32_t>();

        bool over = false;
        const ulong hm = qs_mpp_held_mask<(int)CAP>(c0, over);
        const ulong full_mask = (CAP == 64u) ? ~0ul : ((1ul << CAP) - 1ul);
        const bool all_held = (hm == full_mask);

        float acc[CAP];
#pragma clang loop unroll(full)
        for (qs_u32 i = 0u; i < CAP; ++i) acc[i] = 0.0f;

        threadgroup float* sx = reinterpret_cast<threadgroup float*>(smem);
        threadgroup float* sw = KFold::uses_w_scales ? (sx + SG_B * BM) : sx;

        // Precompute compact (row, col) coordinates once for MODE2_PIPE inner-loop FMA.
        ushort rn_pack[CAP];
#pragma clang loop unroll(full)
        for (qs_u32 i = 0u; i < CAP; ++i) rn_pack[i] = 0u;
        if (all_held) {
#pragma clang loop unroll(full)
            for (short i = 0; i < (short)CAP; ++i) {
                const auto ids = c0.get_multidimensional_index(i);
                rn_pack[i] = ushort((((int)ids[1]) << 8) | ((int)ids[0]));
            }
        } else {
#pragma clang loop unroll(full)
            for (short i = 0; i < (short)CAP; ++i) {
                if (((hm >> i) & 1ul) != 0ul) {
                    const auto ids = c0.get_multidimensional_index(i);
                    rn_pack[i] = ushort((((int)ids[1]) << 8) | ((int)ids[0]));
                }
            }
        }

        if constexpr (USE_PIPE) {
            auto c1 = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int32_t>();
            for (int g0 = 0; g0 < NB; g0 += (int)SG_B) {
                if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
                const int rem = NB - g0;
                const int cnt = (rem < (int)SG_B) ? rem : (int)SG_B;
                KFold::template stage_scales<BM, BN, SG_B, NT>(b, M, N, sx, sw, tid, kb0, g0, cnt, m0, n0);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                {
                    auto sa0 = tA.template slice<(int)FG, (int)BM>(g0 * (int)FG, 0);
                    auto sb0 = tB.template slice<(int)FG, (int)BN>(g0 * (int)FG, 0);
                    op.run(sa0, sb0, c0);
                }
                for (int blk = 1; blk < cnt; ++blk) {
                    const int g = g0 + blk;
                    auto sa = tA.template slice<(int)FG, (int)BM>(g * (int)FG, 0);
                    auto sb = tB.template slice<(int)FG, (int)BN>(g * (int)FG, 0);
                    const threadgroup float* sxb = sx + (blk - 1) * (int)BM;
                    const threadgroup float* swb = KFold::uses_w_scales ? (sw + (blk - 1) * (int)BN) : sxb;
                    if ((blk & 1) != 0) {
                        op.run(sa, sb, c1);
                        if (all_held) {
#pragma clang loop unroll(full)
                            for (short i = 0; i < (short)CAP; ++i) {
                                acc[i] = KFold::fold_elem(acc[i], float(c0[i]), sxb, swb, (int)(rn_pack[i] >> 8), (int)(rn_pack[i] & 0xffu));
                            }
                        } else {
#pragma clang loop unroll(full)
                            for (short i = 0; i < (short)CAP; ++i) {
                                if (((hm >> i) & 1ul) != 0ul) {
                                    acc[i] = KFold::fold_elem(acc[i], float(c0[i]), sxb, swb, (int)(rn_pack[i] >> 8), (int)(rn_pack[i] & 0xffu));
                                }
                            }
                        }
                    } else {
                        op.run(sa, sb, c0);
                        if (all_held) {
#pragma clang loop unroll(full)
                            for (short i = 0; i < (short)CAP; ++i) {
                                acc[i] = KFold::fold_elem(acc[i], float(c1[i]), sxb, swb, (int)(rn_pack[i] >> 8), (int)(rn_pack[i] & 0xffu));
                            }
                        } else {
#pragma clang loop unroll(full)
                            for (short i = 0; i < (short)CAP; ++i) {
                                if (((hm >> i) & 1ul) != 0ul) {
                                    acc[i] = KFold::fold_elem(acc[i], float(c1[i]), sxb, swb, (int)(rn_pack[i] >> 8), (int)(rn_pack[i] & 0xffu));
                                }
                            }
                        }
                    }
                }
                {
                    const int last = cnt - 1;
                    const threadgroup float* sxb = sx + last * (int)BM;
                    const threadgroup float* swb = KFold::uses_w_scales ? (sw + last * (int)BN) : sxb;
                    if ((last & 1) != 0) {
                        if (all_held) {
#pragma clang loop unroll(full)
                            for (short i = 0; i < (short)CAP; ++i) {
                                acc[i] = KFold::fold_elem(acc[i], float(c1[i]), sxb, swb, (int)(rn_pack[i] >> 8), (int)(rn_pack[i] & 0xffu));
                            }
                        } else {
#pragma clang loop unroll(full)
                            for (short i = 0; i < (short)CAP; ++i) {
                                if (((hm >> i) & 1ul) != 0ul) {
                                    acc[i] = KFold::fold_elem(acc[i], float(c1[i]), sxb, swb, (int)(rn_pack[i] >> 8), (int)(rn_pack[i] & 0xffu));
                                }
                            }
                        }
                    } else {
                        if (all_held) {
#pragma clang loop unroll(full)
                            for (short i = 0; i < (short)CAP; ++i) {
                                acc[i] = KFold::fold_elem(acc[i], float(c0[i]), sxb, swb, (int)(rn_pack[i] >> 8), (int)(rn_pack[i] & 0xffu));
                            }
                        } else {
#pragma clang loop unroll(full)
                            for (short i = 0; i < (short)CAP; ++i) {
                                if (((hm >> i) & 1ul) != 0ul) {
                                    acc[i] = KFold::fold_elem(acc[i], float(c0[i]), sxb, swb, (int)(rn_pack[i] >> 8), (int)(rn_pack[i] & 0xffu));
                                }
                            }
                        }
                    }
                }
            }
        } else if constexpr (!KFold::uses_smem) {
            (void)smem;
            (void)sx;
            (void)sw;
            const size_t nb_total = (CK > 0u) ? (size_t)(CK / FG) : (size_t)((qs_u32)K / FG);
            for (int g = 0; g < NB; ++g) {
                auto sa = tA.template slice<(int)FG, (int)BM>(g * (int)FG, 0);
                auto sb = tB.template slice<(int)FG, (int)BN>(g * (int)FG, 0);
                op.run(sa, sb, c0);
                if (all_held) {
#pragma clang loop unroll(full)
                    for (short i = 0; i < (short)CAP; ++i) {
                        const float sv = KFold::load_scale_prod(b, p, m0 + (int)(rn_pack[i] >> 8), n0 + (int)(rn_pack[i] & 0xffu), kb0 + (size_t)g, nb_total);
                        acc[i] = metal::fma(float(c0[i]), sv, acc[i]);
                    }
                } else {
#pragma clang loop unroll(full)
                    for (short i = 0; i < (short)CAP; ++i) {
                        if (((hm >> i) & 1ul) != 0ul) {
                            const float sv = KFold::load_scale_prod(b, p, m0 + (int)(rn_pack[i] >> 8), n0 + (int)(rn_pack[i] & 0xffu), kb0 + (size_t)g, nb_total);
                            acc[i] = metal::fma(float(c0[i]), sv, acc[i]);
                        }
                    }
                }
            }
        } else {
            for (int g0 = 0; g0 < NB; g0 += (int)SG_B) {
                if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
                const int rem = NB - g0;
                const int cnt = (rem < (int)SG_B) ? rem : (int)SG_B;
                KFold::template stage_scales<BM, BN, SG_B, NT>(b, M, N, sx, sw, tid, kb0, g0, cnt, m0, n0);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int blk = 0; blk < cnt; ++blk) {
                    const int g = g0 + blk;
                    auto sa = tA.template slice<(int)FG, (int)BM>(g * (int)FG, 0);
                    auto sb = tB.template slice<(int)FG, (int)BN>(g * (int)FG, 0);
                    op.run(sa, sb, c0);
                    const threadgroup float* sxb = sx + blk * (int)BM;
                    const threadgroup float* swb = KFold::uses_w_scales ? (sw + blk * (int)BN) : sxb;
                    if (all_held) {
#pragma clang loop unroll(full)
                        for (short i = 0; i < (short)CAP; ++i) {
                            acc[i] = KFold::fold_elem(acc[i], float(c0[i]), sxb, swb, (int)(rn_pack[i] >> 8), (int)(rn_pack[i] & 0xffu));
                        }
                    } else {
#pragma clang loop unroll(full)
                        for (short i = 0; i < (short)CAP; ++i) {
                            if (((hm >> i) & 1ul) != 0ul) {
                                acc[i] = KFold::fold_elem(acc[i], float(c0[i]), sxb, swb, (int)(rn_pack[i] >> 8), (int)(rn_pack[i] & 0xffu));
                            }
                        }
                    }
                }
            }
        }

        Store::template store_tile<BM, BN, CAP>(op, a0, b0, acc, rn_pack, hm, all_held, over, b, M, N, m0, n0, rows, cols, ks);
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

// ── Paired Gate/Up NAX Int8 GEMM (MOE-11: X10 paired N + X6 B256F fold + X1 SwiGLU/FWHT256/Quant) ──
template <>
struct NaxMatmulDispatch<true, false> {
    template <typename Binding>
    static constexpr qs_u32 eff_sg_b() {
        return (Binding::Tile::COMPTIME_K > 0u &&
                (Binding::Tile::COMPTIME_K / Binding::Tile::FG) < Binding::Tile::SG_B)
            ? (Binding::Tile::COMPTIME_K / Binding::Tile::FG)
            : Binding::Tile::SG_B;
    }

    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return (((eff_sg_b<Binding>() * (Binding::Tile::BM + 2u * Binding::Tile::BN) * 4u) >
                 (((Binding::Tile::NSG < Binding::Tile::BM) ? Binding::Tile::NSG : Binding::Tile::BM) * 256u * 4u))
                    ? (eff_sg_b<Binding>() * (Binding::Tile::BM + 2u * Binding::Tile::BN) * 4u)
                    : (((Binding::Tile::NSG < Binding::Tile::BM) ? Binding::Tile::NSG : Binding::Tile::BM) * 256u * 4u));
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace mpp::tensor_ops;
        typedef typename Binding::Tile T;
        typedef typename Binding::act_t ActLoader;
        typedef typename Binding::weight_t WeightLoader;
        typedef typename Binding::k_fold_t KFold;
        typedef typename qs_unwrap_store<typename Binding::store_t>::type Store;

        QS_STATIC_ASSERT(ActLoader::is_direct_tensor && !ActLoader::uses_tgp_staging,
                         "NaxMatmulDispatch<true, false> requires direct ActLoader");
        QS_STATIC_ASSERT(WeightLoader::is_direct_tensor && !WeightLoader::uses_tgp_staging && (WeightLoader::k_quantum == T::FG),
                         "NaxMatmulDispatch<true, false> requires direct WeightLoader with k_quantum == FG");

        constexpr qs_u32 BM = T::BM;
        constexpr qs_u32 BN = T::BN;
        constexpr qs_u32 FG = T::FG;
        constexpr qs_u32 NSG = T::NSG;
        constexpr qs_u32 NT = NSG * 32u;
        constexpr qs_u32 CAP = (BM * BN) / NT;
        constexpr qs_u32 SG_B = eff_sg_b<Binding>();
        constexpr qs_u32 CN = T::COMPTIME_N;
        constexpr qs_u32 CK = T::COMPTIME_K;
        QS_STATIC_ASSERT(BN == 256u, "NaxMatmulDispatch<true> requires BN == 256");

        const qs_u32 sgid = QS_HW_WARP_ID();
        const qs_u32 lane = QS_HW_LANE_ID();
        const int tid = (int)(sgid * 32u + lane);

        const int M = (int)p.qs__op_m_dim;
        const int INTER = (CN > 0u) ? (int)CN : (int)p.qs__op_n_dim;
        const int K = (CK > 0u) ? (int)CK : (int)p.qs__op_k_dim;
        if (M <= 0 || INTER < 256 || K <= 0) return;
        const int KG = (CK > 0u) ? (int)(CK / FG) : (int)((qs_u32)K / FG);
        const qs_u32 NB_I = (CN > 0u) ? (CN >> 8u) : ((qs_u32)INTER >> 8u);
        const qs_u32 t_idx = QS_BLOCK_IDX_X();
        const int tm = (int)(t_idx / NB_I);
        const int g_inter = (int)(t_idx % NB_I);
        const int m0 = tm * (int)BM;
        const int n_base = g_inter * 256;
        const int tile_rows = (M - m0 < (int)BM) ? (M - m0) : (int)BM;
        if (m0 >= M || n_base >= INTER || tile_rows <= 0) return;

        auto tX = ActLoader::make_tensor(b, m0, (size_t)0, tile_rows, K, K);
        auto tWg = WeightLoader::make_gate_tensor(b, n_base, (int)BN, K);
        auto tWu = WeightLoader::make_up_tensor(b, INTER, n_base, (int)BN, K);

        constexpr auto desc_m = matmul2d_descriptor((int)BM, (int)BN, (int)FG, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc_m, execution_simdgroups<(int)NSG>> op_m;
        auto a0 = tX.template slice<(int)FG, (int)BM>(0, 0);
        auto b0 = tWg.template slice<(int)FG, (int)BN>(0, 0);
        auto c0 = op_m.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int>();

        bool hover = false;
        const ulong hm = qs_mpp_held_mask<(int)CAP>(c0, hover);
        const ulong full_mask = (CAP == 64u) ? ~0ul : ((1ul << CAP) - 1ul);
        const bool all_held = (hm == full_mask);

        threadgroup float* sx = reinterpret_cast<threadgroup float*>(smem);
        threadgroup float* swg = sx + SG_B * BM;
        threadgroup float* swu = swg + SG_B * BN;

        float acc_g[CAP];
        float acc_u[CAP];
#pragma clang loop unroll(full)
        for (qs_u32 i = 0u; i < CAP; ++i) {
            acc_g[i] = 0.0f;
            acc_u[i] = 0.0f;
        }

        for (int g0 = 0; g0 < KG; g0 += (int)SG_B) {
            if (g0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            const int rem = KG - g0;
            const int cnt = (rem < (int)SG_B) ? rem : (int)SG_B;
            KFold::template stage_paired_scales<BM, BN, NT>(b, M, INTER, sx, swg, swu, tid, g0, cnt, m0, n_base, true);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int blk = 0; blk < cnt; ++blk) {
                const int g = g0 + blk;
                auto sA = tX.template slice<(int)FG, (int)BM>(g * (int)FG, 0);
                auto sWg = tWg.template slice<(int)FG, (int)BN>(g * (int)FG, 0);
                op_m.run(sA, sWg, c0);
                const threadgroup float* sxb = sx + blk * (int)BM;
                const threadgroup float* swgb = swg + blk * (int)BN;
                if (all_held) {
#pragma clang loop unroll(full)
                    for (short i = 0; i < (short)CAP; ++i) {
                        const auto ids = c0.get_multidimensional_index(i);
                        acc_g[i] = KFold::fold_elem(acc_g[i], float(c0[i]), sxb, swgb, (int)ids[1], (int)ids[0]);
                    }
                } else {
#pragma clang loop unroll(full)
                    for (short i = 0; i < (short)CAP; ++i) {
                        if (((hm >> i) & 1ul) != 0ul) {
                            const auto ids = c0.get_multidimensional_index(i);
                            acc_g[i] = KFold::fold_elem(acc_g[i], float(c0[i]), sxb, swgb, (int)ids[1], (int)ids[0]);
                        }
                    }
                }

                auto sWu = tWu.template slice<(int)FG, (int)BN>(g * (int)FG, 0);
                op_m.run(sA, sWu, c0);
                const threadgroup float* swub = swu + blk * (int)BN;
                if (all_held) {
#pragma clang loop unroll(full)
                    for (short i = 0; i < (short)CAP; ++i) {
                        const auto ids = c0.get_multidimensional_index(i);
                        acc_u[i] = KFold::fold_elem(acc_u[i], float(c0[i]), sxb, swub, (int)ids[1], (int)ids[0]);
                    }
                } else {
#pragma clang loop unroll(full)
                    for (short i = 0; i < (short)CAP; ++i) {
                        if (((hm >> i) & 1ul) != 0ul) {
                            const auto ids = c0.get_multidimensional_index(i);
                            acc_u[i] = KFold::fold_elem(acc_u[i], float(c0[i]), sxb, swub, (int)ids[1], (int)ids[0]);
                        }
                    }
                }
            }
        }

        Store::template store_paired_tile<BM, NSG, CAP>(
            c0, acc_g, acc_u, hm, all_held, hover, smem, b, p, M, INTER, m0, n_base, g_inter, tile_rows, sgid, lane
        );
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

// ── Served Narrow M=1..32 NAX Int8 GEMM (LIN-02: 16xBN execution_simdgroup + 4-SG K-split TG reduce) ──
template <>
struct NaxMatmulDispatch<false, true> {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return ((((Binding::Tile::NSG > 1u) ? (Binding::Tile::NSG - 1u) : 1u) * 16u * Binding::Tile::BN * 4u) + 15u) & ~15u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace mpp::tensor_ops;
        typedef typename Binding::Tile T;
        typedef typename Binding::act_t ActLoader;
        typedef typename Binding::weight_t WeightLoader;
        typedef typename Binding::k_fold_t KFold;
        typedef typename qs_unwrap_store<typename Binding::store_t>::type Store;

        QS_STATIC_ASSERT(ActLoader::is_direct_tensor && !ActLoader::uses_tgp_staging,
                         "NaxMatmulDispatch<false, true> requires direct ActLoader");
        QS_STATIC_ASSERT(WeightLoader::is_direct_tensor && !WeightLoader::uses_tgp_staging && (WeightLoader::k_quantum == T::FG),
                         "NaxMatmulDispatch<false, true> requires direct WeightLoader with k_quantum == FG");

        constexpr qs_u32 BN = T::BN;
        constexpr qs_u32 FG = T::FG;
        constexpr qs_u32 STEPS = FG / 32u;
        constexpr qs_u32 NSG = T::NSG;
        constexpr qs_u32 CAP = (16u * BN) / 32u;
        constexpr qs_u32 TILE_ELEMS = 16u * BN;
        QS_STATIC_ASSERT(T::BM == 16u && FG == 256u,
                         "NaxMatmulDispatch<false, true> requires BM == 16 and FG == 256");

        const int M = (int)p.qs__op_m_dim;
        const int N = (int)p.qs__op_n_dim;
        const int K = (int)p.qs__op_k_dim;
        if (M <= 0 || N <= 0 || K <= 0) return;
        const int TM = (M + 15) / 16;
        const int tg_id = (int)QS_BLOCK_IDX_X();
        const int tm = tg_id % TM;
        const int tn = tg_id / TM;
        const int m0 = tm * 16;
        const int n0 = tn * (int)BN;
        if (m0 >= M || n0 + (int)BN > N) return;

        const qs_u32 sg = QS_HW_WARP_ID();
        const qs_u32 lane = QS_HW_LANE_ID();
        const short qid = short(lane >> 2);
        const short fm = short((qid & 4) | ((lane >> 1) & 3));
        const short fn = short(((qid & 2) | (lane & 1)) * 4);

        const int xr0 = m0 + int(fm);
        const int xr1 = xr0 + 8;
        const bool live0 = xr0 < M;
        const bool live1 = xr1 < M;
        const device int8_t* xq = ActLoader::data_ptr(b);
        const device int8_t* pa = xq + (size_t)(live0 ? xr0 : 0) * (size_t)K + fn;
        const device int8_t* pb = xq + (size_t)(live1 ? xr1 : 0) * (size_t)K + fn;

        constexpr auto mm_desc = matmul2d_descriptor(
            16, (int)BN, 32, false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<mm_desc, metal::execution_simdgroup> mm;
        using b_tensor = decltype(WeightLoader::template make_fixed_tensor<32, (int)BN>(b, 0, (size_t)0, 1));
        auto ct_a = mm.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
        auto ct_c = mm.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(ct_a)>, b_tensor, int>();

        bool over = false;
        const ulong hm = qs_mpp_held_mask<(int)CAP>(ct_c, over);
        const ulong full_mask = (CAP == 64u) ? ~0ul : ((1ul << CAP) - 1ul);
        const bool all_held = (hm == full_mask);

#pragma clang loop unroll(full)
        for (short idx = 0; idx < (short)CAP; ++idx) {
            if (((hm >> idx) & 1ul) != 0ul) ct_c[idx] = 0;
        }

        const int nb = (int)((qs_u32)K / FG);
        const int per = (int)(((qs_u32)nb + NSG - 1u) / NSG);
        const int g0 = (int)sg * per;
        const int g1 = (g0 + per < nb) ? (g0 + per) : nb;

        float acc[CAP];
#pragma clang loop unroll(full)
        for (short idx = 0; idx < (short)CAP; ++idx) acc[idx] = 0.0f;

        for (int g = g0; g < g1; ++g) {
            for (int st = 0; st < (int)STEPS; ++st) {
                const int k = g * (int)FG + st * 32;
                const uint a_lo0 = live0 ? *reinterpret_cast<const device uint*>(pa + k) : 0u;
                const uint a_hi0 = live0 ? *reinterpret_cast<const device uint*>(pa + k + 16) : 0u;
                const uint a_lo1 = live1 ? *reinterpret_cast<const device uint*>(pb + k) : 0u;
                const uint a_hi1 = live1 ? *reinterpret_cast<const device uint*>(pb + k + 16) : 0u;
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
                auto tB = WeightLoader::template make_fixed_tensor<32, (int)BN>(b, n0, (size_t)k, K);
                mm.run(ct_a, tB, ct_c);
            }
            if (all_held) {
#pragma clang loop unroll(full)
                for (short idx = 0; idx < (short)CAP; ++idx) {
                    const auto ids = ct_c.get_multidimensional_index(idx);
                    const float sv = KFold::load_scale_prod(b, p, m0 + (int)ids[1], n0 + (int)ids[0], (size_t)g, (size_t)nb);
                    acc[idx] = metal::fma(float(ct_c[idx]), sv, acc[idx]);
                    ct_c[idx] = 0;
                }
            } else {
#pragma clang loop unroll(full)
                for (short idx = 0; idx < (short)CAP; ++idx) {
                    if (((hm >> idx) & 1ul) != 0ul) {
                        const auto ids = ct_c.get_multidimensional_index(idx);
                        const float sv = KFold::load_scale_prod(b, p, m0 + (int)ids[1], n0 + (int)ids[0], (size_t)g, (size_t)nb);
                        acc[idx] = metal::fma(float(ct_c[idx]), sv, acc[idx]);
                        ct_c[idx] = 0;
                    }
                }
            }
        }

        if (NSG > 1u) {
            threadgroup float* red = reinterpret_cast<threadgroup float*>(smem);
            if (sg > 0u) {
#pragma clang loop unroll(full)
                for (short idx = 0; idx < (short)CAP; ++idx) {
                    if (((hm >> idx) & 1ul) != 0ul) {
                        red[(size_t)(sg - 1u) * (size_t)TILE_ELEMS + (size_t)idx * 32u + (size_t)lane] = acc[idx];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg != 0u) return;
#pragma clang loop unroll(full)
            for (int s = 1; s < (int)NSG; ++s) {
#pragma clang loop unroll(full)
                for (short idx = 0; idx < (short)CAP; ++idx) {
                    if (((hm >> idx) & 1ul) != 0ul) {
                        acc[idx] += red[(size_t)(s - 1) * (size_t)TILE_ELEMS + (size_t)idx * 32u + (size_t)lane];
                    }
                }
            }
        }

        Store::template store_tile<CAP>(ct_c, acc, hm, all_held, over, b, M, N, m0, n0);
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

struct NaxMatmulCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return NaxMatmulDispatch<Binding::Tile::PAIRED_N, (!Binding::Tile::PAIRED_N && Binding::Tile::BM == 16u)>::template smem_bytes<Binding>();
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
        NaxMatmulDispatch<Binding::Tile::PAIRED_N, (!Binding::Tile::PAIRED_N && Binding::Tile::BM == 16u)>::template run<Binding>(b, p, smem QS_METAL_MIN_PASS_ATTRS);
    }
};

// ── W8A16 NAX GEMV/GEMM (LIN-03: bf16 pre-rotated x_rot x int8 w_q + B256F w_s fold + TG split-K) ──
struct NaxW8a16Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return (((Binding::Tile::BN / 32u) * ((Binding::Tile::NSG / (Binding::Tile::BN / 32u)) > 1u ? ((Binding::Tile::NSG / (Binding::Tile::BN / 32u)) - 1u) : 1u) * 16u * 32u * 4u) + 15u) & ~15u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace mpp::tensor_ops;
        typedef typename Binding::Tile T;
        typedef typename Binding::act_t ActLoader;
        typedef typename Binding::weight_t WeightLoader;
        typedef typename Binding::k_fold_t KFold;
        typedef typename qs_unwrap_store<typename Binding::store_t>::type Store;

        QS_STATIC_ASSERT(ActLoader::is_direct_tensor && !ActLoader::uses_tgp_staging,
                         "NaxW8a16Core requires direct ActLoader");
        QS_STATIC_ASSERT(WeightLoader::is_direct_tensor && !WeightLoader::uses_tgp_staging && (WeightLoader::k_quantum == T::FG),
                         "NaxW8a16Core requires direct WeightLoader with k_quantum == FG");

        constexpr qs_u32 BM_TILE = T::BM;
        constexpr qs_u32 CB_PER_TG = T::BN / 32u;
        constexpr qs_u32 NSG = T::NSG;
        constexpr qs_u32 KS_PER_TG = NSG / CB_PER_TG;
        constexpr qs_u32 FG = T::FG;
        constexpr qs_u32 CAP = 16u;
        constexpr qs_u32 RED_STRIDE = CAP * 32u;
        QS_STATIC_ASSERT(BM_TILE == 8u || BM_TILE == 16u, "NaxW8a16Core requires BM in {8, 16}");
        QS_STATIC_ASSERT(CB_PER_TG == 1u || CB_PER_TG == 2u, "NaxW8a16Core requires BN in {32, 64}");
        QS_STATIC_ASSERT(KS_PER_TG == 2u || KS_PER_TG == 4u, "NaxW8a16Core requires KS_PER_TG in {2, 4}");

        const int M = (int)p.qs__op_m_dim;
        const int N = (int)p.qs__op_n_dim;
        const int K = (int)p.qs__op_k_dim;
        if (M <= 0 || N <= 0 || K <= 0) return;
        const int tg_col0 = (int)(QS_BLOCK_IDX_X() * (32u * CB_PER_TG));
        if (tg_col0 >= N) return;
        const int m0 = (int)(QS_BLOCK_IDX_Y() * BM_TILE);
        const int m_tile = (M - m0 < (int)BM_TILE) ? (M - m0) : (int)BM_TILE;
        if (m_tile <= 0) return;

        const qs_u32 sg = QS_HW_WARP_ID();
        const qs_u32 lane = QS_HW_LANE_ID();
        const int cb = (int)(sg / KS_PER_TG);
        const int ks = (int)(sg % KS_PER_TG);
        const int col0 = tg_col0 + cb * 32;
        const int n_live = (N - col0 > 0) ? ((N - col0 < 32) ? (N - col0) : 32) : 0;

        constexpr auto desc = matmul2d_descriptor((int)BM_TILE, 32, (int)FG, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc, metal::execution_simdgroup> gemm_op;

        const int safe_col0 = (n_live > 0) ? col0 : 0;
        const int safe_n = (n_live > 0) ? n_live : 1;

        auto tA0 = ActLoader::make_tensor(b, m0, (size_t)0, m_tile, (int)FG, K);
        auto tB0 = WeightLoader::make_tensor(b, safe_col0, (size_t)0, safe_n, (int)FG, K);
        auto ct_c = gemm_op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();

        bool over = false;
        const ulong hm = qs_mpp_held_mask<(int)CAP>(ct_c, over);
        const ulong full_mask = (CAP == 64u) ? ~0ul : ((1ul << CAP) - 1ul);
        const bool all_held = (hm == full_mask);

        float acc[CAP];
#pragma clang loop unroll(full)
        for (short i = 0; i < (short)CAP; ++i) acc[i] = 0.0f;

        const int nb = (int)((qs_u32)K / FG);
        const int per_g = (int)(((qs_u32)nb + KS_PER_TG - 1u) / KS_PER_TG);
        const int g0 = ks * per_g;
        const int g1 = (g0 + per_g < nb) ? (g0 + per_g) : nb;

        if (n_live > 0) {
            for (int g = g0; g < g1; ++g) {
                const size_t k_begin = (size_t)g * (size_t)FG;
                auto tA = ActLoader::make_tensor(b, m0, k_begin, m_tile, (int)FG, K);
                auto tB = WeightLoader::make_tensor(b, safe_col0, k_begin, safe_n, (int)FG, K);
                gemm_op.run(tA, tB, ct_c);
#pragma clang loop unroll(full)
                for (short i = 0; i < (short)CAP; ++i) {
                    if (((hm >> i) & 1ul) != 0ul) {
                        const auto ids = ct_c.get_multidimensional_index(i);
                        const int col = safe_col0 + (int)ids[0];
                        const float wsv = KFold::load_w_scale(b, g, col, N);
                        acc[i] = metal::fma(ct_c[i], wsv, acc[i]);
                    }
                }
            }
        }

        threadgroup float* red = reinterpret_cast<threadgroup float*>(smem);
        if (n_live > 0 && ks > 0) {
            const int base = (cb * ((int)KS_PER_TG - 1) + (ks - 1)) * (int)RED_STRIDE;
#pragma clang loop unroll(full)
            for (short i = 0; i < (short)CAP; ++i) {
                if (((hm >> i) & 1ul) != 0ul) {
                    red[base + (int)i * 32 + (int)lane] = acc[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks != 0 || n_live == 0) return;
#pragma clang loop unroll(full)
        for (int s = 1; s < (int)KS_PER_TG; ++s) {
            const int base = (cb * ((int)KS_PER_TG - 1) + (s - 1)) * (int)RED_STRIDE;
#pragma clang loop unroll(full)
            for (short i = 0; i < (short)CAP; ++i) {
                if (((hm >> i) & 1ul) != 0ul) {
                    acc[i] += red[base + (int)i * 32 + (int)lane];
                }
            }
        }

        Store::template store_tile<CAP>(ct_c, acc, hm, all_held, over, b, M, N, m0, col0);
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores
