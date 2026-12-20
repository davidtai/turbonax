// SPDX-License-Identifier: Apache-2.0
// Swappable cooperative-tensor store epilogues for NaxBf16MatmulCore (quickgroup-nax-bf16).
// Implements the uniform `store_coop_tile` interface used by both direct-tensor BF16 paths
// (`execution_simdgroups<NSG>`) and TGP-staged quantized paths (`execution_simdgroup`),
// enabling zero-branch cross-axis composition of weight loaders and output epilogues.
// Requires `qs_kernel.h` to be concatenated/included before this unit.

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

namespace qs_hooks {

/// Cooperative-tensor residual-add BF16 store epilogue (`.store` slot, `f32 -> bf16`).
/// Computes `y_out[r, c] = bf16(acc + float(residual[r, c]))` with cooperative full-tile
/// load/store and bounds-checked edge stores on partial tiles.
struct NaxBf16ResidualAddStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const float res = qs_bf16_to_f32(ctx.qs__op_residual[ctx.col_idx]);
        const qs_bf16 out = qs_f32_to_bf16_rne(v + res);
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
        const device bfloat* res_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_residual);
        device bfloat* y_ptr = reinterpret_cast<device bfloat*>(b.qs__op_y_out);
        if constexpr (ALIGN_M && ALIGN_N) {
            auto dT = op.template get_destination_cooperative_tensor<TA, TB, bfloat>();
            metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tR(
                const_cast<device bfloat*>(res_ptr) + (size_t)m0 * (size_t)N + (size_t)n0,
                metal::dextents<int32_t, 2>((int32_t)BN, (int32_t)BM),
                metal::array<int32_t, 2>({1, (int32_t)N})
            );
            dT.load(tR);
            for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
                if (cT.is_valid_element(i)) {
                    dT[i] = bfloat(cT[i] + float(dT[i]));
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
                metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tR(
                    const_cast<device bfloat*>(res_ptr) + (size_t)m0 * (size_t)N + (size_t)n0,
                    metal::dextents<int32_t, 2>((int32_t)BN, (int32_t)BM),
                    metal::array<int32_t, 2>({1, (int32_t)N})
                );
                dT.load(tR);
                for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
                    if (cT.is_valid_element(i)) {
                        dT[i] = bfloat(cT[i] + float(dT[i]));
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
                            const size_t off = (size_t)(m0 + row) * (size_t)N + (size_t)(n0 + col);
                            y_ptr[off] = bfloat(cT[i] + float(res_ptr[off]));
                        }
                    }
                }
            }
        }
        (void)M;
    }
#endif
};

/// Cooperative-tensor column-bias BF16 store epilogue (`.store` slot, `f32 -> bf16`).
/// Computes `y_out[r, c] = bf16(acc + float(bias[c]))` with cooperative full-tile store
/// and bounds-checked edge stores on partial tiles.
struct NaxBf16BiasAddStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const float bv = qs_bf16_to_f32(ctx.qs__op_bias[ctx.col_idx]);
        const qs_bf16 out = qs_f32_to_bf16_rne(v + bv);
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
        const device bfloat* bias_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_bias);
        device bfloat* y_ptr = reinterpret_cast<device bfloat*>(b.qs__op_y_out);
        if constexpr (ALIGN_M && ALIGN_N) {
            auto dT = op.template get_destination_cooperative_tensor<TA, TB, bfloat>();
            for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
                if (cT.is_valid_element(i)) {
                    const auto ids = cT.get_multidimensional_index(i);
                    const int col = (int)ids[0];
                    dT[i] = bfloat(cT[i] + float(bias_ptr[n0 + col]));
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
                        const auto ids = cT.get_multidimensional_index(i);
                        const int col = (int)ids[0];
                        dT[i] = bfloat(cT[i] + float(bias_ptr[n0 + col]));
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
                            y_ptr[(size_t)(m0 + row) * (size_t)N + (size_t)(n0 + col)] =
                                bfloat(cT[i] + float(bias_ptr[n0 + col]));
                        }
                    }
                }
            }
        }
        (void)M;
    }
#endif
};

/// Cooperative-tensor SiLU activation BF16 store epilogue (`.store` slot, `f32 -> bf16`).
/// Computes `y_out[r, c] = bf16(acc / (1.0f + qs_exp_f32(-acc)))` with cooperative full-tile
/// store and bounds-checked edge stores on partial tiles.
struct NaxBf16SiluStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const float s = v / (1.0f + qs_exp_f32(-v));
        const qs_bf16 out = qs_f32_to_bf16_rne(s);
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
                    const float acc = cT[i];
                    dT[i] = bfloat(acc / (1.0f + qs_exp_f32(-acc)));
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
                        const float acc = cT[i];
                        dT[i] = bfloat(acc / (1.0f + qs_exp_f32(-acc)));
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
                            const float acc = cT[i];
                            y_ptr[(size_t)(m0 + row) * (size_t)N + (size_t)(n0 + col)] =
                                bfloat(acc / (1.0f + qs_exp_f32(-acc)));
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
