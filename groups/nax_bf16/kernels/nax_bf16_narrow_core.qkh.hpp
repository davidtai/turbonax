// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 NAX MPP BF16 Narrow Small-M / Split-K Decode Core for quickgroup-nax-bf16.
// Uses BM = 16 with WM = 1 so all NSG = 4 simdgroups remain active down to M = 1, and supports
// deterministic single-pass in-threadgroup Split-K (SPLIT_K = 1 or 2) with static TGP SRAM <= 16384B.
// Plugs directly into all existing swappable WeightLoader hooks and cooperative Store epilogues.
// Requires `qs_kernel.h` to be concatenated/included before this unit.

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

namespace qs_cores {

template <typename KFoldT>
struct qs_narrow_bf16_kfold_traits {
    QS_STATIC_CONSTEXPR bool is_identity = false;
};

template <>
struct qs_narrow_bf16_kfold_traits<::QsIdentityHook> {
    QS_STATIC_CONSTEXPR bool is_identity = true;
};

template <typename StoreT>
struct qs_narrow_bf16_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_narrow_bf16_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

/// Composable BF16 narrow small-M / in-TG Split-K NAX decode core.
/// Reads `Binding::Tile`, `Binding::act_t`, `Binding::weight_t`, `Binding::k_fold_t`, and `Binding::store_t`.
/// - `SPLIT_K == 1`: `WM = 1, WN = NSG` (4 x 16-col simdgroups, zero reduction overhead).
/// - `SPLIT_K == 2`: `WM = 1, WN = NSG / 2` (2 K-slices x 2 32-col simdgroups, parallel weight fetch +
///   deterministic fixed-order reduction in reused threadgroup SRAM, zero scratch buffers, single launch).
struct NaxBf16NarrowDecodeCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return Binding::weight_t::uses_tgp_staging
            ? (((((2u * Binding::Tile::BN * Binding::weight_t::tgp_stride(Binding::Tile::FG) * 2u) >
                      ((Binding::Tile::SPLIT_K > 1u)
                          ? ((Binding::Tile::SPLIT_K - 1u) * Binding::Tile::BM * Binding::Tile::BN * 4u)
                          : 0u))
                    ? (2u * Binding::Tile::BN * Binding::weight_t::tgp_stride(Binding::Tile::FG) * 2u)
                    : ((Binding::Tile::SPLIT_K - 1u) * Binding::Tile::BM * Binding::Tile::BN * 4u)) +
                   15u) &
               ~15u)
            : ((Binding::Tile::SPLIT_K > 1u)
                ? (((Binding::Tile::SPLIT_K - 1u) * Binding::Tile::BM * Binding::Tile::BN * 4u + 15u) & ~15u)
                : 16u);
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
        typedef typename qs_narrow_bf16_unwrap_store<typename Binding::store_t>::type Store;

        constexpr qs_u32 BM = T::BM;
        constexpr qs_u32 BN = T::BN;
        constexpr qs_u32 BK = T::FG;
        constexpr qs_u32 NSG = T::NSG;
        constexpr qs_u32 NT = NSG * 32u;
        constexpr qs_u32 SPLIT_K = T::SPLIT_K;
        constexpr qs_u32 CN = T::COMPTIME_N;
        constexpr qs_u32 CK = T::COMPTIME_K;
        constexpr bool TRANSPOSE_B = T::TRANSPOSE_B;
        constexpr bool ALIGN_M = T::ALIGN_M;
        constexpr bool ALIGN_N = T::ALIGN_N;
        constexpr bool ALIGN_K = T::ALIGN_K;
        constexpr qs_u32 WM = T::WM;
        constexpr qs_u32 WN = T::WN;
        constexpr bool IS_IDENTITY_KFOLD = qs_narrow_bf16_kfold_traits<KFold>::is_identity;

        QS_STATIC_ASSERT(IS_IDENTITY_KFOLD, "NaxBf16NarrowDecodeCore requires identity k_fold");
        QS_STATIC_ASSERT(WM == 1u, "NaxBf16NarrowDecodeCore requires WM == 1 for narrow small-M tiles");
        QS_STATIC_ASSERT(SPLIT_K == 1u || SPLIT_K == 2u, "NaxBf16NarrowDecodeCore supports SPLIT_K of 1 or 2");
        QS_STATIC_ASSERT(WM * WN * SPLIT_K == NSG, "NaxBf16NarrowDecodeCore requires WM * WN * SPLIT_K == NSG");
        QS_STATIC_ASSERT((BN % WN) == 0u, "NaxBf16NarrowDecodeCore requires BN % WN == 0");
        QS_STATIC_ASSERT(smem_bytes<Binding>() <= 16384u, "NaxBf16NarrowDecodeCore static threadgroup memory must not exceed 16384 bytes");

        const int M = (int)p.qs__op_m_dim;
        const int N = (CN > 0u) ? (int)CN : (int)p.qs__op_n_dim;
        const int K = (CK > 0u) ? (int)CK : (int)p.qs__op_k_dim;
        if (M <= 0 || N <= 0 || K <= 0) return;

        const int m0 = (int)QS_BLOCK_IDX_Y() * (int)BM;
        const int n0 = (int)QS_BLOCK_IDX_X() * (int)BN;
        if (m0 >= M || n0 >= N) return;

        const int m_len = ALIGN_M ? (int)BM : (((M - m0) < (int)BM) ? (M - m0) : (int)BM);

        constexpr qs_u32 SM = BM;
        constexpr qs_u32 SN = BN / WN;

        const qs_u32 sg = QS_HW_WARP_ID();
        const qs_u32 sg_k = sg / WN;
        const qs_u32 sg_n = sg % WN;
        const int sg_n0 = n0 + (int)(sg_n * SN);
        const int sg_n_len = (sg_n0 < N) ? (((N - sg_n0) < (int)SN) ? (N - sg_n0) : (int)SN) : 0;
        const bool sg_active = (m_len > 0 && sg_n_len > 0);

        constexpr auto sg_desc = matmul2d_descriptor(
            (int)SM,
            (int)SN,
            (int)BK,
            false,
            TRANSPOSE_B,
            false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<sg_desc, metal::execution_simdgroup> sg_op;

        if constexpr (WeightLoader::is_direct_tensor) {
            (void)NT;
            const int k0_len = ALIGN_K ? (int)BK : ((K < (int)BK) ? K : (int)BK);
            const int safe_n0 = (sg_n0 < N) ? sg_n0 : 0;
            const int safe_n_len = (sg_n_len > 0) ? sg_n_len : 1;
            auto tA0 = ActLoader::make_tensor(b, m0, 0, m_len, k0_len, K);
            auto tB0 = WeightLoader::template make_tensor<TRANSPOSE_B>(b, safe_n0, 0, safe_n_len, k0_len, N, K);
            auto cT = sg_op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
            for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
                if (cT.is_valid_element(i)) {
                    cT[i] = 0.0f;
                }
            }

            if (sg_active) {
                for (int k0 = (int)(sg_k * BK); k0 < K; k0 += (int)(BK * SPLIT_K)) {
                    const int k_len = ALIGN_K ? (int)BK : (((K - k0) < (int)BK) ? (K - k0) : (int)BK);
                    auto tA = ActLoader::make_tensor(b, m0, k0, m_len, k_len, K);
                    auto tB = WeightLoader::template make_tensor<TRANSPOSE_B>(b, sg_n0, k0, sg_n_len, k_len, N, K);
                    sg_op.run(tA, tB, cT);
                }
            }

            if constexpr (SPLIT_K > 1u) {
                threadgroup float* red = reinterpret_cast<threadgroup float*>(smem);
                if (sg_k > 0u && sg_active) {
                    const size_t slice_base = (size_t)(sg_k - 1u) * (size_t)(BM * BN);
                    for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
                        if (cT.is_valid_element(i)) {
                            const auto ids = cT.get_multidimensional_index(i);
                            const int col = (int)ids[0];
                            const int row = (int)ids[1];
                            red[slice_base + (size_t)row * (size_t)BN + (size_t)(sg_n * SN + (qs_u32)col)] = cT[i];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg_k == 0u && sg_active) {
                    for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
                        if (cT.is_valid_element(i)) {
                            const auto ids = cT.get_multidimensional_index(i);
                            const int col = (int)ids[0];
                            const int row = (int)ids[1];
                            float acc = cT[i];
                            for (qs_u32 r = 1u; r < SPLIT_K; ++r) {
                                acc += red[(size_t)(r - 1u) * (size_t)(BM * BN) +
                                           (size_t)row * (size_t)BN + (size_t)(sg_n * SN + (qs_u32)col)];
                            }
                            cT[i] = acc;
                        }
                    }
                    Store::template store_coop_tile<SM, SN, ALIGN_M, ALIGN_N>(
                        sg_op, tA0, tB0, cT, b, M, N, m0, sg_n0, m_len, sg_n_len
                    );
                }
            } else {
                (void)smem;
                if (sg_active) {
                    Store::template store_coop_tile<SM, SN, ALIGN_M, ALIGN_N>(
                        sg_op, tA0, tB0, cT, b, M, N, m0, sg_n0, m_len, sg_n_len
                    );
                }
            }
        } else if constexpr (WeightLoader::uses_tgp_staging) {
            QS_STATIC_ASSERT(TRANSPOSE_B, "NaxBf16NarrowDecodeCore TGP-staged WeightLoader requires TRANSPOSE_B == true");
            if ((K % (int)WeightLoader::k_quantum) != 0) return;

            constexpr qs_u32 SMB_STRIDE = WeightLoader::tgp_stride(BK);
            QS_STATIC_ASSERT(SMB_STRIDE >= BK, "NaxBf16NarrowDecodeCore tgp_stride(BK) must be >= BK");
            threadgroup bfloat* smB0 = reinterpret_cast<threadgroup bfloat*>(smem);
            threadgroup bfloat* smB1 = smB0 + (size_t)BN * (size_t)SMB_STRIDE;
            const size_t sg_b_off = (size_t)(sg_n * SN) * (size_t)SMB_STRIDE;

            auto ct_a = sg_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
            metal::tensor<threadgroup bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tB0(
                smB0 + sg_b_off,
                metal::dextents<int32_t, 2>((int32_t)BK, (int32_t)SN),
                metal::array<int32_t, 2>({1, (int32_t)SMB_STRIDE})
            );
            auto cT = sg_op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ct_a)>,
                decltype(tB0),
                float>();
            for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
                if (cT.is_valid_element(i)) {
                    cT[i] = 0.0f;
                }
            }

            const int tid = (int)(sg * 32u + QS_HW_LANE_ID());
            auto w_state = WeightLoader::template init<BM, BN, BK, NT>(b, p, n0, N, K, tid);
            const int k_steps = K / (int)BK;

            if constexpr (SPLIT_K == 1u) {
                {
                    auto w_reg0 = WeightLoader::template fetch<BM, BN, BK, NT>(w_state, b, 0);
                    WeightLoader::template store_tgp<BM, BN, BK, SMB_STRIDE, NT>(w_state, w_reg0, smB0);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (int step = 0; step < k_steps; ++step) {
                    threadgroup bfloat* cur_smB = ((step & 1) == 0) ? smB0 : smB1;
                    threadgroup bfloat* nxt_smB = ((step & 1) == 0) ? smB1 : smB0;
                    const bool has_nxt = (step + 1 < k_steps);

                    if (has_nxt) {
                        auto w_nxt = WeightLoader::template fetch<BM, BN, BK, NT>(w_state, b, step + 1);
                        WeightLoader::template store_tgp<BM, BN, BK, SMB_STRIDE, NT>(w_state, w_nxt, nxt_smB);
                    }

                    if (sg_active) {
                        const int k0 = step * (int)BK;
                        const int k_len = ALIGN_K ? (int)BK : (((K - k0) < (int)BK) ? (K - k0) : (int)BK);
                        auto tA = ActLoader::make_tensor(b, m0, k0, m_len, k_len, K);
                        ct_a.load(tA);
                        metal::tensor<threadgroup bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tB(
                            cur_smB + sg_b_off,
                            metal::dextents<int32_t, 2>((int32_t)BK, (int32_t)SN),
                            metal::array<int32_t, 2>({1, (int32_t)SMB_STRIDE})
                        );
                        sg_op.run(ct_a, tB, cT);
                    }

                    if (has_nxt) {
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }

                if (sg_active) {
                    Store::template store_coop_tile<SM, SN, ALIGN_M, ALIGN_N>(
                        sg_op, ct_a, tB0, cT, b, M, N, m0, sg_n0, m_len, sg_n_len
                    );
                }
            } else {
                // In-TG Split-K == 2: cooperatively prefetch step0 -> smB0 and step0+1 -> smB1,
                // then execute both K-slices concurrently across simdgroups and reduce deterministically.
                for (int step0 = 0; step0 < k_steps; step0 += 2) {
                    const bool has_odd = (step0 + 1 < k_steps);
                    auto w_r0 = WeightLoader::template fetch<BM, BN, BK, NT>(w_state, b, step0);
                    auto w_r1 = has_odd
                        ? WeightLoader::template fetch<BM, BN, BK, NT>(w_state, b, step0 + 1)
                        : w_r0;
                    WeightLoader::template store_tgp<BM, BN, BK, SMB_STRIDE, NT>(w_state, w_r0, smB0);
                    if (has_odd) {
                        WeightLoader::template store_tgp<BM, BN, BK, SMB_STRIDE, NT>(w_state, w_r1, smB1);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    const int my_step = step0 + (int)sg_k;
                    if (sg_active && my_step < k_steps) {
                        const int my_k0 = my_step * (int)BK;
                        const int my_k_len = ALIGN_K ? (int)BK : (((K - my_k0) < (int)BK) ? (K - my_k0) : (int)BK);
                        auto tA = ActLoader::make_tensor(b, m0, my_k0, m_len, my_k_len, K);
                        ct_a.load(tA);
                        threadgroup bfloat* my_smB = (sg_k == 0u) ? smB0 : smB1;
                        metal::tensor<threadgroup bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tB(
                            my_smB + sg_b_off,
                            metal::dextents<int32_t, 2>((int32_t)BK, (int32_t)SN),
                            metal::array<int32_t, 2>({1, (int32_t)SMB_STRIDE})
                        );
                        sg_op.run(ct_a, tB, cT);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                // Reuse smem for deterministic Split-K reduction after all weight reads complete.
                threadgroup float* red = reinterpret_cast<threadgroup float*>(smem);
                if (sg_k > 0u && sg_active) {
                    const size_t slice_base = (size_t)(sg_k - 1u) * (size_t)(BM * BN);
                    for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
                        if (cT.is_valid_element(i)) {
                            const auto ids = cT.get_multidimensional_index(i);
                            const int col = (int)ids[0];
                            const int row = (int)ids[1];
                            red[slice_base + (size_t)row * (size_t)BN + (size_t)(sg_n * SN + (qs_u32)col)] = cT[i];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (sg_k == 0u && sg_active) {
                    for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
                        if (cT.is_valid_element(i)) {
                            const auto ids = cT.get_multidimensional_index(i);
                            const int col = (int)ids[0];
                            const int row = (int)ids[1];
                            cT[i] += red[(size_t)row * (size_t)BN + (size_t)(sg_n * SN + (qs_u32)col)];
                        }
                    }
                    Store::template store_coop_tile<SM, SN, ALIGN_M, ALIGN_N>(
                        sg_op, ct_a, tB0, cT, b, M, N, m0, sg_n0, m_len, sg_n_len
                    );
                }
            }
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores
