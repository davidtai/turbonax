// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 NAX Dense BF16 NT GEMM Core (`NaxBf16GemmCore`) and swappable hooks.
//
// Exact 0-ULP counterpart of verbatim `src/kernels/gemm.metal` (`MODE == 0, INT8 == 0,
// TX == bfloat, TACC == float, T == bfloat, SPLIT == 1, NO_DEAD_TG == 1, ORDER2D == 0`):
//   - Single MPP `matmul2d_descriptor(BM, BN, dynamic_extent, false, true, false, mode::multiply)`
//     run over the entire K dimension (zero manual K-loop overhead, zero threadgroup staging).
//   - Strict `src/mpp.metal` cooperative-tensor safety (`TNX_FOR_HELD` / `TNX_FOR_HELD_V`).
//   - `SWZ == 0` (2D grid `(ceil(N/BN), ceil(M/BM), 1)` for narrow decode `BM=16`) and
//     `SWZ > 0` (compact `NO_DEAD_TG` 1D swizzled grid `(TM * TN, 1, 1)` for prefill `BM=64`).
//
// Swappable KGDAG slots (zero direct buffer accesses in core):
//   - `Binding::act_t`    (`NaxBf16ActLoader`): builds inline device tensor for `x_in[m0..m0+rows, 0..K]`
//   - `Binding::weight_t` (`Bf16DenseWeightLoader`): builds inline device tensor for `w_in[n0..n0+cols, 0..K]`
//   - `Binding::k_fold_t` (`QsIdentityHook`): identity (BF16 dense accumulates directly in MPP f32)
//   - `Binding::store_t`  (`NaxBf16StoreBf16`): converts f32 cooperative tile -> bf16 (`dT.store` or predicated edge)
//
// Requires `qs_kernel.h` and `src/mpp.metal` to be concatenated before this unit.

#ifndef QS_NAX_BF16_GEMM_CORE_QKH_HPP
#define QS_NAX_BF16_GEMM_CORE_QKH_HPP

namespace qs_hooks {

struct NaxBf16ActLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_in[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE
    metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>
    make_tensor(QS_CONST_REF(Bindings) b, int m0, int rows, int K) {
        return metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
            const_cast<device bfloat*>(reinterpret_cast<const device bfloat*>(b.qs__op_x_in)) +
                size_t(m0) * size_t(K),
            metal::dextents<int32_t, 2>(K, rows),
            metal::array<int32_t, 2>({1, K})
        );
    }
#endif
};

struct Bf16DenseWeightLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_w_in[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE
    metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>
    make_tensor(QS_CONST_REF(Bindings) b, int n0, int cols, int K) {
        return metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline>(
            const_cast<device bfloat*>(reinterpret_cast<const device bfloat*>(b.qs__op_w_in)) +
                size_t(n0) * size_t(K),
            metal::dextents<int32_t, 2>(K, cols),
            metal::array<int32_t, 2>({1, K})
        );
    }
#endif
};

struct NaxBf16StoreBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <qs_u32 BM, qs_u32 BN, typename Op, typename TA, typename TB, typename CT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_coop_tile(
        thread Op& op,
        thread TA&,
        thread TB&,
        thread CT& cT,
        QS_CONST_REF(Bindings) b,
        int M,
        int N,
        int m0,
        int n0,
        int rows,
        int cols
    ) {
        using namespace mpp::tensor_ops;
        device bfloat* y_ptr = reinterpret_cast<device bfloat*>(b.qs__op_y_out);
        auto dT = op.template get_destination_cooperative_tensor<TA, TB, bfloat>();
        TNX_FOR_HELD_V(cT, i) dT[i] = bfloat(cT[i]);
        if (rows == (int)BM && cols == (int)BN) {
            metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tC(
                y_ptr + size_t(m0) * size_t(N) + size_t(n0),
                metal::dextents<int32_t, 2>((int32_t)BN, (int32_t)BM),
                metal::array<int32_t, 2>({1, N})
            );
            dT.store(tC);
        } else {
            TNX_FOR_HELD(dT, i, r, c) {
                const int n = n0 + c;
                const int m = m0 + r;
                if (m < M && n < N) {
                    y_ptr[size_t(m) * size_t(N) + size_t(n)] = dT[i];
                }
            }
        }
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename KFoldT>
struct qs_bf16_gemm_kfold_traits {
    QS_STATIC_CONSTEXPR bool is_identity = false;
};

template <>
struct qs_bf16_gemm_kfold_traits<::QsIdentityHook> {
    QS_STATIC_CONSTEXPR bool is_identity = true;
};

template <typename StoreT>
struct qs_bf16_gemm_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_bf16_gemm_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

struct NaxBf16GemmCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 16u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
        (void)smem;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace mpp::tensor_ops;
        typedef typename Binding::Tile T;
        typedef typename Binding::act_t ActLoader;
        typedef typename Binding::weight_t WeightLoader;
        typedef typename Binding::k_fold_t KFold;
        typedef typename qs_bf16_gemm_unwrap_store<typename Binding::store_t>::type Store;

        constexpr qs_u32 BM = T::BM;
        constexpr qs_u32 BN = T::BN;
        constexpr qs_u32 NSG = T::NSG;
        constexpr qs_u32 SWZ = T::SWZ;

        QS_STATIC_ASSERT(qs_bf16_gemm_kfold_traits<KFold>::is_identity,
                         "NaxBf16GemmCore requires identity k_fold");
        QS_STATIC_ASSERT(BM >= 16u && BN >= 16u && NSG >= 1u,
                         "NaxBf16GemmCore requires BM >= 16, BN >= 16, NSG >= 1");

        const int M = (int)p.qs__op_m_dim;
        const int N = (int)p.qs__op_n_dim;
        const int K = (int)p.qs__op_k_dim;
        if (M <= 0 || N <= 0 || K <= 0) return;

        const int TM = (M + (int)BM - 1) / (int)BM;
        const int TN = (N + (int)BN - 1) / (int)BN;
        int tm = 0;
        int tn = 0;
        if constexpr (SWZ > 0u) {
            // Exact `src/kernels/gemm.metal` NO_DEAD_TG=1, ORDER2D=0 tile swizzle.
            const int GRP = metal::min(1 << (int)SWZ, TM);
            const int t = (int)QS_BLOCK_IDX_X();
            const int full_m_tiles = (TM / GRP) * GRP * TN;
            int tm_base = 0;
            int band_h = 0;
            int t_band = 0;
            if (t < full_m_tiles) {
                const int row_band = t / (GRP * TN);
                tm_base = row_band * GRP;
                band_h = GRP;
                t_band = t % (GRP * TN);
            } else {
                tm_base = (TM / GRP) * GRP;
                band_h = TM - tm_base;
                t_band = t - full_m_tiles;
            }
            tm = tm_base + (t_band % band_h);
            tn = t_band / band_h;
        } else {
            tm = (int)QS_BLOCK_IDX_Y();
            tn = (int)QS_BLOCK_IDX_X();
        }
        if (tm >= TM || tn >= TN) return;

        const int m0 = tm * (int)BM;
        const int n0 = tn * (int)BN;
        const int rows = metal::min((int)BM, M - m0);
        const int cols = metal::min((int)BN, N - n0);

        auto tA = ActLoader::make_tensor(b, m0, rows, K);
        auto tB = WeightLoader::make_tensor(b, n0, cols, K);

        constexpr auto desc = matmul2d_descriptor(
            (int)BM,
            (int)BN,
            static_cast<int>(metal::dynamic_extent),
            false,
            true,
            false,
            matmul2d_descriptor::mode::multiply
        );
        matmul2d<desc, execution_simdgroups<(int)NSG>> op;
        auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        op.run(tA, tB, cT);

        Store::template store_coop_tile<BM, BN>(op, tA, tB, cT, b, M, N, m0, n0, rows, cols);
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_NAX_BF16_GEMM_CORE_QKH_HPP
