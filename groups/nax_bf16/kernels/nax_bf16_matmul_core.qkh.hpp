// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 NAX MPP BF16 MatmulCore and dense BF16 slot hooks for quickgroup-nax-bf16.
// Supports both direct-tensor BF16 weights (NT and NN layouts, zero threadgroup SRAM) and a
// compile-time double-buffered threadgroup-staging scaffold for swappable quantized weight loaders.
// Requires `qs_kernel.h` to be concatenated/included before this unit.

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

namespace qs_hooks {

/// Dense BF16 activation tile source loader (`.act` slot, `in_arity = 0`, `bf16 -> bf16`).
struct NaxBf16ActLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_in[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE
    metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>
    make_tensor(
        QS_CONST_REF(Bindings) b,
        int m0,
        int k0,
        int m_len,
        int k_len,
        int K
    ) {
        return metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
            const_cast<device bfloat*>(reinterpret_cast<const device bfloat*>(b.qs__op_x_in)) +
                (size_t)m0 * (size_t)K + (size_t)k0,
            metal::dextents<int32_t, 2>((int32_t)k_len, (int32_t)m_len),
            metal::array<int32_t, 2>({1, (int32_t)K})
        );
    }
#endif
};

/// Dense BF16 weight tile source loader (`.weight` slot, `in_arity = 0`, `bf16 -> bf16`).
/// Direct-tensor path: zero threadgroup SRAM, supports both NT (`[N, K]`) and NN (`[K, N]`) layouts.
struct Bf16DenseWeightLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR qs_u32 k_quantum = 16u;

    static constexpr qs_u32 tgp_stride(qs_u32 bk) {
        return bk;
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_w_in[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <bool TRANSPOSE_B, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE
    metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>
    make_tensor(
        QS_CONST_REF(Bindings) b,
        int n0,
        int k0,
        int n_len,
        int k_len,
        int N,
        int K
    ) {
        device bfloat* w_ptr = const_cast<device bfloat*>(reinterpret_cast<const device bfloat*>(b.qs__op_w_in));
        if constexpr (TRANSPOSE_B) {
            return metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
                w_ptr + (size_t)n0 * (size_t)K + (size_t)k0,
                metal::dextents<int32_t, 2>((int32_t)k_len, (int32_t)n_len),
                metal::array<int32_t, 2>({1, (int32_t)K})
            );
        } else {
            return metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
                w_ptr + (size_t)k0 * (size_t)N + (size_t)n0,
                metal::dextents<int32_t, 2>((int32_t)n_len, (int32_t)k_len),
                metal::array<int32_t, 2>({1, (int32_t)N})
            );
        }
    }
#endif
};

/// Cooperative-tensor BF16 tile store epilogue (`.store` slot, `f32 -> bf16`).
/// Uses cooperative `dT.store` on full interior tiles and predicated element stores on partial edges.
struct NaxBf16StoreBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <qs_u32 BM, qs_u32 BN, bool ALIGN_M, bool ALIGN_N, typename Op, typename TA, typename TB, typename CT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_coop_tile(
        thread Op& op,
        thread TA&,
        thread TB&,
        const thread CT& cT,
        QS_CONST_REF(Bindings) b,
        int M,
        int N,
        int m0,
        int n0,
        int m_len,
        int n_len
    ) {
        using namespace mpp::tensor_ops;
        device bfloat* y_ptr = reinterpret_cast<device bfloat*>(b.qs__op_y_out);
        if constexpr (ALIGN_M && ALIGN_N) {
            auto dT = op.template get_destination_cooperative_tensor<TA, TB, bfloat>();
            for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
                if (cT.is_valid_element(i)) {
                    dT[i] = bfloat(cT[i]);
                }
            }
            metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tC(
                y_ptr + (size_t)m0 * (size_t)N + (size_t)n0,
                metal::dextents<int32_t, 2>((int32_t)BN, (int32_t)BM),
                metal::array<int32_t, 2>({1, (int32_t)N})
            );
            dT.store(tC);
        } else {
            if (m_len == (int)BM && n_len == (int)BN) {
                auto dT = op.template get_destination_cooperative_tensor<TA, TB, bfloat>();
                for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
                    if (cT.is_valid_element(i)) {
                        dT[i] = bfloat(cT[i]);
                    }
                }
                metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tC(
                    y_ptr + (size_t)m0 * (size_t)N + (size_t)n0,
                    metal::dextents<int32_t, 2>((int32_t)BN, (int32_t)BM),
                    metal::array<int32_t, 2>({1, (int32_t)N})
                );
                dT.store(tC);
            } else {
                for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
                    if (cT.is_valid_element(i)) {
                        const auto ids = cT.get_multidimensional_index(i);
                        const int col = (int)ids[0];
                        const int row = (int)ids[1];
                        if (row < m_len && col < n_len) {
                            y_ptr[(size_t)(m0 + row) * (size_t)N + (size_t)(n0 + col)] = bfloat(cT[i]);
                        }
                    }
                }
            }
        }
        (void)M;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename KFoldT>
struct qs_bf16_kfold_traits {
    QS_STATIC_CONSTEXPR bool is_identity = false;
    QS_STATIC_CONSTEXPR bool uses_smem = KFoldT::uses_smem;
    QS_STATIC_CONSTEXPR bool uses_w_scales = KFoldT::uses_w_scales;
};

template <>
struct qs_bf16_kfold_traits<::QsIdentityHook> {
    QS_STATIC_CONSTEXPR bool is_identity = true;
    QS_STATIC_CONSTEXPR bool uses_smem = false;
    QS_STATIC_CONSTEXPR bool uses_w_scales = false;
};

template <typename StoreT>
struct qs_bf16_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_bf16_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

/// Composable BF16 x BF16 -> F32 Metal 4.0 NAX MatmulCore.
/// Reads `Binding::Tile`, `Binding::act_t`, `Binding::weight_t`, `Binding::k_fold_t`, and `Binding::store_t`.
/// - When `k_fold_t` is `::QsIdentityHook` (`k_fold == null`): accumulates directly in the NAX
///   cooperative tensor via `matmul2d_descriptor::mode::multiply_accumulate` (zero `acc[CAP]`,
///   zero scale threadgroup SRAM).
/// - Direct-tensor path (`WeightLoader::is_direct_tensor == true`): zero threadgroup SRAM,
///   supports both NT (`TRANSPOSE_B == true`) and NN (`TRANSPOSE_B == false`) via `if constexpr`.
/// - TGP-staged double-buffered path (`WeightLoader::uses_tgp_staging == true`): software-pipelined
///   2-buffer threadgroup staging for swappable quantized weight loaders, dead-code-eliminated to
///   0 bytes / 0 VGPRs when `is_direct_tensor == true`.
struct NaxBf16MatmulCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return Binding::weight_t::uses_tgp_staging
            ? ((2u * Binding::Tile::BN * Binding::weight_t::tgp_stride(Binding::Tile::FG) * 2u + 15u) & ~15u)
            : (qs_bf16_kfold_traits<typename Binding::k_fold_t>::uses_smem
                ? ((Binding::Tile::SG_B *
                    (Binding::Tile::BM +
                     (qs_bf16_kfold_traits<typename Binding::k_fold_t>::uses_w_scales ? Binding::Tile::BN : 0u)) *
                    4u + 15u) & ~15u)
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
        typedef typename qs_bf16_unwrap_store<typename Binding::store_t>::type Store;

        constexpr qs_u32 BM = T::BM;
        constexpr qs_u32 BN = T::BN;
        constexpr qs_u32 BK = T::FG;
        constexpr qs_u32 NSG = T::NSG;
        constexpr qs_u32 NT = NSG * 32u;
        constexpr qs_u32 SWZ = T::SWZ;
        constexpr qs_u32 CN = T::COMPTIME_N;
        constexpr qs_u32 CK = T::COMPTIME_K;
        constexpr bool TRANSPOSE_B = T::TRANSPOSE_B;
        constexpr bool ALIGN_M = T::ALIGN_M;
        constexpr bool ALIGN_N = T::ALIGN_N;
        constexpr bool ALIGN_K = T::ALIGN_K;
        constexpr qs_u32 WM = T::WM;
        constexpr qs_u32 WN = T::WN;
        constexpr bool IS_IDENTITY_KFOLD = qs_bf16_kfold_traits<KFold>::is_identity;

        QS_STATIC_ASSERT(IS_IDENTITY_KFOLD, "NaxBf16MatmulCore currently requires identity k_fold (k_fold == null)");
        QS_STATIC_ASSERT(WM * WN == NSG, "NaxBf16MatmulCore requires WM * WN == NSG");
        QS_STATIC_ASSERT((BM % WM) == 0u && (BN % WN) == 0u, "NaxBf16MatmulCore requires BM % WM == 0 and BN % WN == 0");

        const int M = (int)p.qs__op_m_dim;
        const int N = (CN > 0u) ? (int)CN : (int)p.qs__op_n_dim;
        const int K = (CK > 0u) ? (int)CK : (int)p.qs__op_k_dim;
        if (M <= 0 || N <= 0 || K <= 0) return;

        int m0 = 0;
        int n0 = 0;
        if constexpr (SWZ > 0u) {
            const qs_u32 uTM = ((qs_u32)M + BM - 1u) / BM;
            const qs_u32 uTN = (CN > 0u) ? ((CN + BN - 1u) / BN) : (((qs_u32)N + BN - 1u) / BN);
            const qs_u32 t = QS_BLOCK_IDX_X();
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
        }
        if (m0 >= M || n0 >= N) return;

        const int m_len = ALIGN_M ? (int)BM : (((M - m0) < (int)BM) ? (M - m0) : (int)BM);
        const int n_len = ALIGN_N ? (int)BN : (((N - n0) < (int)BN) ? (N - n0) : (int)BN);

        constexpr auto desc = matmul2d_descriptor(
            (int)BM,
            (int)BN,
            (int)BK,
            false,
            TRANSPOSE_B,
            false,
            matmul2d_descriptor::mode::multiply_accumulate
        );
        matmul2d<desc, execution_simdgroups<(int)NSG>> op;

        if constexpr (WeightLoader::is_direct_tensor) {
            (void)smem;
            (void)NT;
            const int k0_len = ALIGN_K ? (int)BK : ((K < (int)BK) ? K : (int)BK);
            auto tA0 = ActLoader::make_tensor(b, m0, 0, m_len, k0_len, K);
            auto tB0 = WeightLoader::template make_tensor<TRANSPOSE_B>(b, n0, 0, n_len, k0_len, N, K);
            auto cT = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
            for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
                if (cT.is_valid_element(i)) {
                    cT[i] = 0.0f;
                }
            }

            for (int k0 = 0; k0 < K; k0 += (int)BK) {
                const int k_len = ALIGN_K ? (int)BK : (((K - k0) < (int)BK) ? (K - k0) : (int)BK);
                auto tA = ActLoader::make_tensor(b, m0, k0, m_len, k_len, K);
                auto tB = WeightLoader::template make_tensor<TRANSPOSE_B>(b, n0, k0, n_len, k_len, N, K);
                op.run(tA, tB, cT);
            }

            Store::template store_coop_tile<BM, BN, ALIGN_M, ALIGN_N>(
                op, tA0, tB0, cT, b, M, N, m0, n0, m_len, n_len
            );
        } else if constexpr (WeightLoader::uses_tgp_staging) {
            QS_STATIC_ASSERT(TRANSPOSE_B, "NaxBf16MatmulCore TGP-staged WeightLoader requires TRANSPOSE_B == true");
            QS_STATIC_ASSERT(smem_bytes<Binding>() <= 16384u, "NaxBf16MatmulCore static threadgroup memory must not exceed 16384 bytes");
            if ((K % (int)WeightLoader::k_quantum) != 0) return;

            constexpr qs_u32 SM = BM / WM;
            constexpr qs_u32 SN = BN / WN;
            constexpr qs_u32 SMB_STRIDE = WeightLoader::tgp_stride(BK);
            QS_STATIC_ASSERT(SMB_STRIDE >= BK, "NaxBf16MatmulCore TGP-staged WeightLoader tgp_stride(BK) must be >= BK");
            threadgroup bfloat* smB0 = reinterpret_cast<threadgroup bfloat*>(smem);
            threadgroup bfloat* smB1 = smB0 + (size_t)BN * (size_t)SMB_STRIDE;

            const qs_u32 sg = QS_HW_WARP_ID();
            const qs_u32 sg_m = sg / WN;
            const qs_u32 sg_n = sg % WN;
            const int sg_m0 = m0 + (int)(sg_m * SM);
            const int sg_n0 = n0 + (int)(sg_n * SN);
            const int sg_m_len = (sg_m0 < M) ? (((M - sg_m0) < (int)SM) ? (M - sg_m0) : (int)SM) : 0;
            const int sg_n_len = (sg_n0 < N) ? (((N - sg_n0) < (int)SN) ? (N - sg_n0) : (int)SN) : 0;
            const bool sg_active = (sg_m_len > 0 && sg_n_len > 0);
            const size_t sg_b_off = (size_t)(sg_n * SN) * (size_t)SMB_STRIDE;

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
            {
                auto w_reg0 = WeightLoader::template fetch<BM, BN, BK, NT>(w_state, b, 0);
                WeightLoader::template store_tgp<BM, BN, BK, SMB_STRIDE, NT>(w_state, w_reg0, smB0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            int step = 0;
            for (int k0 = 0; k0 < K; k0 += (int)BK, ++step) {
                threadgroup bfloat* cur_smB = ((step & 1) == 0) ? smB0 : smB1;
                threadgroup bfloat* nxt_smB = ((step & 1) == 0) ? smB1 : smB0;
                const bool has_nxt = (k0 + (int)BK < K);

                if (has_nxt) {
                    auto w_nxt = WeightLoader::template fetch<BM, BN, BK, NT>(w_state, b, step + 1);
                    WeightLoader::template store_tgp<BM, BN, BK, SMB_STRIDE, NT>(w_state, w_nxt, nxt_smB);
                }

                if (sg_active) {
                    const int k_len = ALIGN_K ? (int)BK : (((K - k0) < (int)BK) ? (K - k0) : (int)BK);
                    auto tA = ActLoader::make_tensor(b, sg_m0, k0, sg_m_len, k_len, K);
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
                    sg_op, ct_a, tB0, cT, b, M, N, sg_m0, sg_n0, sg_m_len, sg_n_len
                );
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
