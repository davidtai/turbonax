// SPDX-License-Identifier: Apache-2.0
// Portable C++14 NAX INT8 Matmul epilogue hooks & X7 Split-K reduce loader for quickgroup-nax-int8.
// Covers LIN-02/LIN-03/LIN-04 (WROW=0 plain BF16, WROW=1 row-scaled BF16, SPLIT>1 f32 partials +
// reduce) and MOE-11 (fused SwiGLU + Splitmix64 sign + FWHT256 + per-256-block INT8 quantize).
// Requires `qs_kernel.h` to be concatenated/included before this unit.

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

namespace qs_hooks {

/// Plain BF16 cooperative-tensor tile store (`LIN-02` / `LIN-03` / `LIN-04` WROW=0, SPLIT=1).
struct NaxStoreBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <qs_u32 BM, qs_u32 BN, qs_u32 CAP, typename Op, typename A0, typename B0, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_tile(
        thread Op& op,
        thread A0& a0,
        thread B0& b0,
        const thread float (&acc)[CAP],
        const thread ushort (&rn_pack)[CAP],
        ulong hm,
        bool all_held,
        bool over,
        QS_CONST_REF(Bindings) b,
        int M,
        int N,
        int m0,
        int n0,
        int rows,
        int cols,
        int /*ks*/
    ) {
        using namespace mpp::tensor_ops;
        auto dT = op.template get_destination_cooperative_tensor<A0, B0, bfloat>();
#pragma clang loop unroll(full)
        for (short i = 0; i < (short)CAP; ++i) {
            if (((hm >> i) & 1ul) != 0ul) dT[i] = bfloat(acc[i]);
        }
        if (over) {
            const bfloat qnan = bfloat(as_type<float>(0x7fc00000u));
            for (ushort i = 0, cap = ushort(dT.get_capacity()); i < cap; ++i) {
                if (dT.is_valid_element(i)) dT[i] = qnan;
            }
        }
        device bfloat* y_ptr = reinterpret_cast<device bfloat*>(b.qs__op_y_out);
        if (rows == (int)BM && cols == (int)BN) {
            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tC(
                y_ptr + (size_t)m0 * (size_t)N + (size_t)n0,
                dextents<int32_t, 2>((int32_t)BN, (int32_t)BM),
                array<int32_t, 2>({1, (int32_t)N})
            );
            dT.store(tC);
        } else {
            for (ushort i = 0, cap = ushort(dT.get_capacity()); i < cap; ++i) {
                if (dT.is_valid_element(i)) {
                    const auto ids = dT.get_multidimensional_index(i);
                    const int n = n0 + (int)ids[0];
                    const int m = m0 + (int)ids[1];
                    if (m < M && n < N) y_ptr[(size_t)m * (size_t)N + (size_t)n] = dT[i];
                }
            }
        }
        (void)rn_pack;
        (void)all_held;
    }

    template <qs_u32 CAP, typename C0, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_tile(
        thread C0& ct_c,
        const thread float (&acc)[CAP],
        ulong hm,
        bool all_held,
        bool over,
        QS_CONST_REF(Bindings) b,
        int M,
        int N,
        int m0,
        int n0
    ) {
        const bfloat qnan = bfloat(as_type<float>(0x7fc00000u));
        device bfloat* y_out = reinterpret_cast<device bfloat*>(b.qs__op_y_out);
        if (over) {
            for (ushort i = 0, cap = ushort(ct_c.get_capacity()); i < cap; ++i) {
                if (ct_c.is_valid_element(i)) {
                    const auto ids = ct_c.get_multidimensional_index(i);
                    const int m = m0 + (int)ids[1];
                    const int n = n0 + (int)ids[0];
                    if (m < M && n < N) {
                        y_out[(size_t)m * (size_t)N + (size_t)n] = qnan;
                    }
                }
            }
        } else if (all_held) {
#pragma clang loop unroll(full)
            for (short i = 0; i < (short)CAP; ++i) {
                const auto ids = ct_c.get_multidimensional_index(i);
                const int m = m0 + (int)ids[1];
                const int n = n0 + (int)ids[0];
                if (m < M && n < N) {
                    y_out[(size_t)m * (size_t)N + (size_t)n] = bfloat(acc[i]);
                }
            }
        } else {
#pragma clang loop unroll(full)
            for (short i = 0; i < (short)CAP; ++i) {
                if (((hm >> i) & 1ul) != 0ul) {
                    const auto ids = ct_c.get_multidimensional_index(i);
                    const int m = m0 + (int)ids[1];
                    const int n = n0 + (int)ids[0];
                    if (m < M && n < N) {
                        y_out[(size_t)m * (size_t)N + (size_t)n] = bfloat(acc[i]);
                    }
                }
            }
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_gemv_elem(
        QS_CONST_REF(Bindings) b,
        int m,
        int n,
        int N,
        float val
    ) {
        device bfloat* y_out = reinterpret_cast<device bfloat*>(b.qs__op_y_out);
        y_out[(size_t)m * (size_t)N + (size_t)n] = bfloat(val);
    }
#endif
};

/// Row-scaled BF16 cooperative-tensor tile store (`LIN-04` WROW=1, SPLIT=1: `y = bf16(acc * w_s[n])`).
struct NaxRowScaleStoreBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v * ctx.qs__op_w_s[ctx.col_idx]);
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <qs_u32 BM, qs_u32 BN, qs_u32 CAP, typename Op, typename A0, typename B0, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_tile(
        thread Op& op,
        thread A0& a0,
        thread B0& b0,
        const thread float (&acc)[CAP],
        const thread ushort (&rn_pack)[CAP],
        ulong hm,
        bool all_held,
        bool over,
        QS_CONST_REF(Bindings) b,
        int M,
        int N,
        int m0,
        int n0,
        int rows,
        int cols,
        int /*ks*/
    ) {
        using namespace mpp::tensor_ops;
        auto dT = op.template get_destination_cooperative_tensor<A0, B0, bfloat>();
#pragma clang loop unroll(full)
        for (short i = 0; i < (short)CAP; ++i) {
            if (((hm >> i) & 1ul) != 0ul) {
                const int n_safe = metal::min(n0 + (int)(rn_pack[i] & 0xffu), N - 1);
                dT[i] = bfloat(acc[i] * b.qs__op_w_s[n_safe]);
            }
        }
        if (over) {
            const bfloat qnan = bfloat(as_type<float>(0x7fc00000u));
            for (ushort i = 0, cap = ushort(dT.get_capacity()); i < cap; ++i) {
                if (dT.is_valid_element(i)) dT[i] = qnan;
            }
        }
        device bfloat* y_ptr = reinterpret_cast<device bfloat*>(b.qs__op_y_out);
        if (rows == (int)BM && cols == (int)BN) {
            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tC(
                y_ptr + (size_t)m0 * (size_t)N + (size_t)n0,
                dextents<int32_t, 2>((int32_t)BN, (int32_t)BM),
                array<int32_t, 2>({1, (int32_t)N})
            );
            dT.store(tC);
        } else {
            for (ushort i = 0, cap = ushort(dT.get_capacity()); i < cap; ++i) {
                if (dT.is_valid_element(i)) {
                    const auto ids = dT.get_multidimensional_index(i);
                    const int n = n0 + (int)ids[0];
                    const int m = m0 + (int)ids[1];
                    if (m < M && n < N) y_ptr[(size_t)m * (size_t)N + (size_t)n] = dT[i];
                }
            }
        }
        (void)all_held;
    }
#endif
};

/// X7 Split-K Stage 1 f32 partials tile store (`y_part [SPLIT * M, N]` f32).
struct NaxStoreSplitKPartials {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y_part[ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <qs_u32 BM, qs_u32 BN, qs_u32 CAP, typename Op, typename A0, typename B0, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_tile(
        thread Op& op,
        thread A0& a0,
        thread B0& b0,
        const thread float (&acc)[CAP],
        const thread ushort (&rn_pack)[CAP],
        ulong hm,
        bool all_held,
        bool over,
        QS_CONST_REF(Bindings) b,
        int M,
        int N,
        int m0,
        int n0,
        int rows,
        int cols,
        int ks
    ) {
        using namespace mpp::tensor_ops;
        auto pT = op.template get_destination_cooperative_tensor<A0, B0, float>();
#pragma clang loop unroll(full)
        for (short i = 0; i < (short)CAP; ++i) {
            if (((hm >> i) & 1ul) != 0ul) pT[i] = acc[i];
        }
        if (over) {
            const float qnan = as_type<float>(0x7fc00000u);
            for (ushort i = 0, cap = ushort(pT.get_capacity()); i < cap; ++i) {
                if (pT.is_valid_element(i)) pT[i] = qnan;
            }
        }
        const size_t base = (size_t)ks * (size_t)M * (size_t)N;
        if (rows == (int)BM && cols == (int)BN) {
            tensor<device float, dextents<int32_t, 2>, tensor_inline> tP(
                b.qs__op_y_part + base + (size_t)m0 * (size_t)N + (size_t)n0,
                dextents<int32_t, 2>((int32_t)BN, (int32_t)BM),
                array<int32_t, 2>({1, (int32_t)N})
            );
            pT.store(tP);
        } else {
            for (ushort i = 0, cap = ushort(pT.get_capacity()); i < cap; ++i) {
                if (pT.is_valid_element(i)) {
                    const auto ids = pT.get_multidimensional_index(i);
                    const int n = n0 + (int)ids[0];
                    const int m = m0 + (int)ids[1];
                    if (m < M && n < N) b.qs__op_y_part[base + (size_t)m * (size_t)N + (size_t)n] = pT[i];
                }
            }
        }
        (void)rn_pack;
        (void)all_held;
    }
#endif
};

/// X7 Split-K Stage 2 source loader for `MapCore`: sums `s = 0..split_k-1` in exact order.
struct SplitKReduceLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        if (ctx.qs__op_split_k == 0u) return 0.0f;
        const qs_u64 total = (qs_u64)ctx.row_len;
        const qs_u64 idx = (qs_u64)ctx.col_idx;
        float acc = ctx.qs__op_part_in[idx];
        for (qs_u32 s = 1u; s < ctx.qs__op_split_k; ++s) {
            acc += ctx.qs__op_part_in[(qs_u64)s * total + idx];
        }
        return acc;
    }
};

/// `MOE-11` paired epilogue node 1 (`out = f32`, owns `act_s: f32` + `floor_s: f32`).
struct NaxSwigluFwhtScale {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_act_s[ctx.row_idx] = ctx.qs__op_floor_s;
        return v;
    }
};

/// `MOE-11` paired epilogue node 2 (`out = i8`, owns `act_q: i8`).
/// Chained after `NaxSwigluFwhtScale` so every node's writable buffer strictly matches its `out` dtype.
struct NaxSwigluFwhtQuantStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_i8 q = qs_round_rne_clamp_i8(v);
        ctx.qs__op_act_q[ctx.col_idx] = q;
        return q;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <qs_u32 BM, qs_u32 NSG, qs_u32 CAP, typename C0, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void store_paired_tile(
        thread C0& c0,
        thread float (&acc_g)[CAP],
        const thread float (&acc_u)[CAP],
        ulong hm,
        bool all_held,
        bool hover,
        threadgroup qs_u8* smem,
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        int M,
        int INTER,
        int m0,
        int n_base,
        int g_inter,
        int tile_rows,
        qs_u32 sgid,
        qs_u32 lane
    ) {
        const float qnan = as_type<float>(0x7fc00000u);
        const float floor_s = p.qs__op_floor_s;
        constexpr int OT_ROWS = (NSG < BM) ? (int)NSG : (int)BM;

#pragma clang loop unroll(full)
        for (short i = 0; i < (short)CAP; ++i) {
            const float g_val = acc_g[i];
            acc_g[i] = hover ? qnan : (metal::fast::divide(g_val, 1.0f + metal::fast::exp(-g_val)) * acc_u[i]);
        }

        threadgroup float* ot = reinterpret_cast<threadgroup float*>(smem);
        for (int h = 0; h < (int)BM / OT_ROWS; ++h) {
            if (OT_ROWS * h >= tile_rows) break;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (all_held) {
#pragma clang loop unroll(full)
                for (short i = 0; i < (short)CAP; ++i) {
                    const auto ids = c0.get_multidimensional_index(i);
                    const int r_c = (int)ids[1];
                    const int n_c = (int)ids[0];
                    const int r = r_c - OT_ROWS * h;
                    if (r >= 0 && r < OT_ROWS) {
                        ot[r * 256 + (((n_c & 7) << 5) | (n_c >> 3))] = acc_g[i];
                    }
                }
            } else {
#pragma clang loop unroll(full)
                for (short i = 0; i < (short)CAP; ++i) {
                    if (((hm >> i) & 1ul) != 0ul) {
                        const auto ids = c0.get_multidimensional_index(i);
                        const int r_c = (int)ids[1];
                        const int n_c = (int)ids[0];
                        const int r = r_c - OT_ROWS * h;
                        if (r >= 0 && r < OT_ROWS) {
                            ot[r * 256 + (((n_c & 7) << 5) | (n_c >> 3))] = acc_g[i];
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int lr = (int)sgid;
            const int row = OT_ROWS * h + lr;
            if (row < tile_rows) {
                const int k0 = n_base + (int)lane * 8;
                const qs_u32 smask = qs_fwht::splitmix_sign_mask8((qs_u64)(size_t)k0);
                float v[8];
#pragma clang loop unroll(full)
                for (int r = 0; r < 8; ++r) {
                    const float raw = ot[lr * 256 + r * 32 + (int)lane];
                    v[r] = (((smask >> (qs_u32)r) & 1u) != 0u) ? -raw : raw;
                }
                qs_fwht::fwht256_in_reg(v, lane);
                // Explicit metal::fast ops matching 1ff1b38 (FUSED_MOE_MODE == 20 quant epilogue);
                // metal::precise::divide is intentionally preserved untouched.
                float t = 0.0f;
#pragma clang loop unroll(full)
                for (int r = 0; r < 8; ++r) {
                    t = metal::fast::max(t, metal::fast::abs(v[r]));
                }
                const float a = metal::simd_max(t);
                const float sv = hover ? qnan : metal::fast::max(metal::precise::divide(a, 127.0f), floor_s);
                const float inv = metal::precise::divide(1.0f, sv);
                char4 q0, q1;
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; ++r) {
                    q0[r] = char(metal::fast::clamp(metal::fast::rint(v[r] * inv), -127.0f, 127.0f));
                    q1[r] = char(metal::fast::clamp(metal::fast::rint(v[4 + r] * inv), -127.0f, 127.0f));
                }
                const int out_row = m0 + row;
                *reinterpret_cast<device uint2*>(b.qs__op_act_q + (size_t)out_row * (size_t)INTER + (size_t)k0) =
                    uint2(as_type<uint>(q0), as_type<uint>(q1));
                if (lane == 0u) {
                    b.qs__op_act_s[(size_t)g_inter * (size_t)M + (size_t)out_row] = sv;
                }
            }
        }
    }
#endif
};

/// Residual-add BF16 cooperative-tensor tile store (`y_out[r, c] = bf16(acc + float(residual[r, c]))`).
struct NaxResidualAddStoreBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v + qs_bf16_to_f32(ctx.qs__op_residual[ctx.col_idx]));
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <qs_u32 BM, qs_u32 BN, qs_u32 CAP, typename Op, typename A0, typename B0, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_tile(
        thread Op& op,
        thread A0& a0,
        thread B0& b0,
        const thread float (&acc)[CAP],
        const thread ushort (&rn_pack)[CAP],
        ulong hm,
        bool all_held,
        bool over,
        QS_CONST_REF(Bindings) b,
        int M,
        int N,
        int m0,
        int n0,
        int rows,
        int cols,
        int /*ks*/
    ) {
        using namespace mpp::tensor_ops;
        const device bfloat* res_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_residual);
        auto dT = op.template get_destination_cooperative_tensor<A0, B0, bfloat>();
#pragma clang loop unroll(full)
        for (short i = 0; i < (short)CAP; ++i) {
            if (((hm >> i) & 1ul) != 0ul) {
                const int m = m0 + (int)(rn_pack[i] >> 8);
                const int n = n0 + (int)(rn_pack[i] & 0xffu);
                const float r_val = (m < M && n < N) ? float(res_ptr[(size_t)m * (size_t)N + (size_t)n]) : 0.0f;
                dT[i] = bfloat(acc[i] + r_val);
            }
        }
        if (over) {
            const bfloat qnan = bfloat(as_type<float>(0x7fc00000u));
            for (ushort i = 0, cap = ushort(dT.get_capacity()); i < cap; ++i) {
                if (dT.is_valid_element(i)) dT[i] = qnan;
            }
        }
        device bfloat* y_ptr = reinterpret_cast<device bfloat*>(b.qs__op_y_out);
        if (rows == (int)BM && cols == (int)BN) {
            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tC(
                y_ptr + (size_t)m0 * (size_t)N + (size_t)n0,
                dextents<int32_t, 2>((int32_t)BN, (int32_t)BM),
                array<int32_t, 2>({1, (int32_t)N})
            );
            dT.store(tC);
        } else {
            for (ushort i = 0, cap = ushort(dT.get_capacity()); i < cap; ++i) {
                if (dT.is_valid_element(i)) {
                    const auto ids = dT.get_multidimensional_index(i);
                    const int n = n0 + (int)ids[0];
                    const int m = m0 + (int)ids[1];
                    if (m < M && n < N) y_ptr[(size_t)m * (size_t)N + (size_t)n] = dT[i];
                }
            }
        }
        (void)all_held;
    }

    template <qs_u32 CAP, typename C0, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_tile(
        thread C0& ct_c,
        const thread float (&acc)[CAP],
        ulong hm,
        bool all_held,
        bool over,
        QS_CONST_REF(Bindings) b,
        int M,
        int N,
        int m0,
        int n0
    ) {
        const bfloat qnan = bfloat(as_type<float>(0x7fc00000u));
        const device bfloat* res_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_residual);
        device bfloat* y_out = reinterpret_cast<device bfloat*>(b.qs__op_y_out);
        if (over) {
            for (ushort i = 0, cap = ushort(ct_c.get_capacity()); i < cap; ++i) {
                if (ct_c.is_valid_element(i)) {
                    const auto ids = ct_c.get_multidimensional_index(i);
                    const int m = m0 + (int)ids[1];
                    const int n = n0 + (int)ids[0];
                    if (m < M && n < N) {
                        y_out[(size_t)m * (size_t)N + (size_t)n] = qnan;
                    }
                }
            }
        } else if (all_held) {
#pragma clang loop unroll(full)
            for (short i = 0; i < (short)CAP; ++i) {
                const auto ids = ct_c.get_multidimensional_index(i);
                const int m = m0 + (int)ids[1];
                const int n = n0 + (int)ids[0];
                if (m < M && n < N) {
                    const size_t off = (size_t)m * (size_t)N + (size_t)n;
                    y_out[off] = bfloat(acc[i] + float(res_ptr[off]));
                }
            }
        } else {
#pragma clang loop unroll(full)
            for (short i = 0; i < (short)CAP; ++i) {
                if (((hm >> i) & 1ul) != 0ul) {
                    const auto ids = ct_c.get_multidimensional_index(i);
                    const int m = m0 + (int)ids[1];
                    const int n = n0 + (int)ids[0];
                    if (m < M && n < N) {
                        const size_t off = (size_t)m * (size_t)N + (size_t)n;
                        y_out[off] = bfloat(acc[i] + float(res_ptr[off]));
                    }
                }
            }
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_gemv_elem(
        QS_CONST_REF(Bindings) b,
        int m,
        int n,
        int N,
        float val
    ) {
        const device bfloat* res_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_residual);
        device bfloat* y_out = reinterpret_cast<device bfloat*>(b.qs__op_y_out);
        const size_t off = (size_t)m * (size_t)N + (size_t)n;
        y_out[off] = bfloat(val + float(res_ptr[off]));
    }
#endif
};

/// Bias-add BF16 cooperative-tensor tile store (`y_out[r, c] = bf16(acc + float(bias[c]))`).
struct NaxBiasAddStoreBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v + qs_bf16_to_f32(ctx.qs__op_bias[ctx.col_idx]));
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <qs_u32 BM, qs_u32 BN, qs_u32 CAP, typename Op, typename A0, typename B0, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_tile(
        thread Op& op,
        thread A0& a0,
        thread B0& b0,
        const thread float (&acc)[CAP],
        const thread ushort (&rn_pack)[CAP],
        ulong hm,
        bool all_held,
        bool over,
        QS_CONST_REF(Bindings) b,
        int M,
        int N,
        int m0,
        int n0,
        int rows,
        int cols,
        int /*ks*/
    ) {
        using namespace mpp::tensor_ops;
        const device bfloat* bias_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_bias);
        auto dT = op.template get_destination_cooperative_tensor<A0, B0, bfloat>();
#pragma clang loop unroll(full)
        for (short i = 0; i < (short)CAP; ++i) {
            if (((hm >> i) & 1ul) != 0ul) {
                const int n_safe = metal::min(n0 + (int)(rn_pack[i] & 0xffu), N - 1);
                dT[i] = bfloat(acc[i] + float(bias_ptr[n_safe]));
            }
        }
        if (over) {
            const bfloat qnan = bfloat(as_type<float>(0x7fc00000u));
            for (ushort i = 0, cap = ushort(dT.get_capacity()); i < cap; ++i) {
                if (dT.is_valid_element(i)) dT[i] = qnan;
            }
        }
        device bfloat* y_ptr = reinterpret_cast<device bfloat*>(b.qs__op_y_out);
        if (rows == (int)BM && cols == (int)BN) {
            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tC(
                y_ptr + (size_t)m0 * (size_t)N + (size_t)n0,
                dextents<int32_t, 2>((int32_t)BN, (int32_t)BM),
                array<int32_t, 2>({1, (int32_t)N})
            );
            dT.store(tC);
        } else {
            for (ushort i = 0, cap = ushort(dT.get_capacity()); i < cap; ++i) {
                if (dT.is_valid_element(i)) {
                    const auto ids = dT.get_multidimensional_index(i);
                    const int n = n0 + (int)ids[0];
                    const int m = m0 + (int)ids[1];
                    if (m < M && n < N) y_ptr[(size_t)m * (size_t)N + (size_t)n] = dT[i];
                }
            }
        }
        (void)all_held;
    }

    template <qs_u32 CAP, typename C0, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_tile(
        thread C0& ct_c,
        const thread float (&acc)[CAP],
        ulong hm,
        bool all_held,
        bool over,
        QS_CONST_REF(Bindings) b,
        int M,
        int N,
        int m0,
        int n0
    ) {
        const bfloat qnan = bfloat(as_type<float>(0x7fc00000u));
        const device bfloat* bias_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_bias);
        device bfloat* y_out = reinterpret_cast<device bfloat*>(b.qs__op_y_out);
        if (over) {
            for (ushort i = 0, cap = ushort(ct_c.get_capacity()); i < cap; ++i) {
                if (ct_c.is_valid_element(i)) {
                    const auto ids = ct_c.get_multidimensional_index(i);
                    const int m = m0 + (int)ids[1];
                    const int n = n0 + (int)ids[0];
                    if (m < M && n < N) {
                        y_out[(size_t)m * (size_t)N + (size_t)n] = qnan;
                    }
                }
            }
        } else if (all_held) {
#pragma clang loop unroll(full)
            for (short i = 0; i < (short)CAP; ++i) {
                const auto ids = ct_c.get_multidimensional_index(i);
                const int m = m0 + (int)ids[1];
                const int n = n0 + (int)ids[0];
                if (m < M && n < N) {
                    y_out[(size_t)m * (size_t)N + (size_t)n] = bfloat(acc[i] + float(bias_ptr[n]));
                }
            }
        } else {
#pragma clang loop unroll(full)
            for (short i = 0; i < (short)CAP; ++i) {
                if (((hm >> i) & 1ul) != 0ul) {
                    const auto ids = ct_c.get_multidimensional_index(i);
                    const int m = m0 + (int)ids[1];
                    const int n = n0 + (int)ids[0];
                    if (m < M && n < N) {
                        y_out[(size_t)m * (size_t)N + (size_t)n] = bfloat(acc[i] + float(bias_ptr[n]));
                    }
                }
            }
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_gemv_elem(
        QS_CONST_REF(Bindings) b,
        int m,
        int n,
        int N,
        float val
    ) {
        const device bfloat* bias_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_bias);
        device bfloat* y_out = reinterpret_cast<device bfloat*>(b.qs__op_y_out);
        y_out[(size_t)m * (size_t)N + (size_t)n] = bfloat(val + float(bias_ptr[n]));
    }
#endif
};

} // namespace qs_hooks
