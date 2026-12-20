// SPDX-License-Identifier: Apache-2.0
// Fast 8-bit DeepSeek-V4.1 composable quantization hooks & cores:
//   - `Ds41Int8H256RfQuantCore`: SplitMix64 sign + orthonormal FWHT-256 + row-wise symmetric INT8
//     (`HINT8-RF` / `pf_int8` trunk quantizer: `q_out [M, K]` int8 + `row_scale [M]` f32).
//   - `Ds41Int8MlaIndexQuantCore`: symmetric per-row INT8 quantizer for arbitrary MLA / DSA
//     index dimensions (`src [n_rows, d_dim]` bf16 -> `q_out [n_rows, d_dim]` int8 + `s_out [n_rows]` f32).

#ifndef QS_DS41_INT8_HOOKS_QKH_HPP
#define QS_DS41_INT8_HOOKS_QKH_HPP

namespace qs_hooks {

struct Ds41Int8ActLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_in[ctx.col_idx];
    }
};

struct Ds41Int8RowScaleStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_s_out[ctx.row_idx] = v;
        return v;
    }
};

struct Ds41Int8QuantStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_i8 q = qs_fwht::quant_i8_elem(v);
        ctx.qs__op_q_out[ctx.col_idx] = q;
        return q;
    }
};

} // namespace qs_hooks

namespace qs_cores {

// Fast 8-bit DS4.1 H256 / HINT8-RF row-scale activation quantizer:
// Rotates each 256-wide block by SplitMix64 sign + orthonormal FWHT-256, then quantizes the entire
// row with a single symmetric f32 scale `s_out[m] = max(amax_row / 127.0f, floor_s)`.
// Inputs: `x_in [m_rows, k_dim]` (bf16, `k_dim % 256 == 0`).
// Outputs: `q_out [m_rows, k_dim]` (int8), `s_out [m_rows]` (f32).
// Grid: (m_rows, 1, 1), TG: (256, 1, 1) — 8 simdgroups per row.
struct Ds41Int8H256RfQuantCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        constexpr uint NSG = 8u;

        const uint row = qs_tgid3.x;
        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        const uint tid = sg * 32u + lane;

        const uint m_rows = p.qs__op_m_rows;
        const uint k_dim = p.qs__op_k_dim;
        const float floor_s = p.qs__op_floor_s;
        const uint nb = k_dim / 256u;
        if (row >= m_rows || nb == 0u) return;

        const device bfloat* x_in = reinterpret_cast<const device bfloat*>(b.qs__op_x_in);
        device int8_t* q_out = reinterpret_cast<device int8_t*>(b.qs__op_q_out);
        device float* s_out = reinterpret_cast<device float*>(b.qs__op_s_out);

        threadgroup float* sg_amax = reinterpret_cast<threadgroup float*>(smem);
        threadgroup float* shared_inv_s = reinterpret_cast<threadgroup float*>(smem + 32u);

        const size_t row_base = size_t(row) * size_t(k_dim);

        // Pass 1: find row-wide post-H256 absolute maximum across all 256-wide blocks.
        float local_amax = 0.0f;
        for (uint blk = sg; blk < nb; blk += NSG) {
            const size_t k0 = size_t(blk) * 256u + size_t(lane) * 8u;
            const vec<bfloat, 4> x0 = *(const device vec<bfloat, 4>*)(x_in + row_base + k0);
            const vec<bfloat, 4> x1 = *(const device vec<bfloat, 4>*)(x_in + row_base + k0 + 4u);
            const qs_u32 smask = qs_fwht::splitmix_sign_mask8((qs_u64)k0);
            float v[8];
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
                const float a = float(x0[r]);
                const float c = float(x1[r]);
                v[r] = (((smask >> (qs_u32)r) & 1u) != 0u) ? -a : a;
                v[4 + r] = (((smask >> (qs_u32)(4 + r)) & 1u) != 0u) ? -c : c;
            }
            qs_fwht::fwht256_in_reg(v, lane);
#pragma clang loop unroll(full)
            for (int r = 0; r < 8; ++r) {
                local_amax = metal::max(local_amax, metal::abs(v[r]));
            }
        }
        local_amax = metal::simd_max(local_amax);
        if (lane == 0u) sg_amax[sg] = local_amax;
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float row_amax = 0.0f;
            for (uint i = 0u; i < NSG; ++i) row_amax = metal::max(row_amax, sg_amax[i]);
            const float sv = metal::max(metal::precise::divide(row_amax, 127.0f), floor_s);
            s_out[row] = sv;
            *shared_inv_s = metal::precise::divide(1.0f, sv);
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        // Pass 2: quantize rotated blocks with the row scale and store int8.
        const float inv_s = *shared_inv_s;
        for (uint blk = sg; blk < nb; blk += NSG) {
            const size_t k0 = size_t(blk) * 256u + size_t(lane) * 8u;
            const vec<bfloat, 4> x0 = *(const device vec<bfloat, 4>*)(x_in + row_base + k0);
            const vec<bfloat, 4> x1 = *(const device vec<bfloat, 4>*)(x_in + row_base + k0 + 4u);
            const qs_u32 smask = qs_fwht::splitmix_sign_mask8((qs_u64)k0);
            float v[8];
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
                const float a = float(x0[r]);
                const float c = float(x1[r]);
                v[r] = (((smask >> (qs_u32)r) & 1u) != 0u) ? -a : a;
                v[4 + r] = (((smask >> (qs_u32)(4 + r)) & 1u) != 0u) ? -c : c;
            }
            qs_fwht::fwht256_in_reg(v, lane);
            char4 q0, q1;
#pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
                q0[r] = qs_fwht::quant_i8_elem(v[r] * inv_s);
                q1[r] = qs_fwht::quant_i8_elem(v[4 + r] * inv_s);
            }
            *reinterpret_cast<device uint2*>(q_out + row_base + k0) = uint2(as_type<uint>(q0), as_type<uint>(q1));
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

// Fast 8-bit DS4.1 MLA / DSA index symmetric per-row INT8 quantizer for arbitrary `d_dim % 32 == 0`.
// Inputs: `x_in [n_rows, d_dim]` (bf16).
// Outputs: `q_out [n_rows, d_dim]` (int8), `s_out [n_rows]` (f32).
// Grid: (ceil(n_rows / 4), 1, 1), TG: (128, 1, 1) — 4 simdgroups, 1 row per simdgroup.
struct Ds41Int8MlaIndexQuantCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        const uint row = qs_tgid3.x * 4u + sg;

        const uint n_rows = p.qs__op_n_rows;
        const uint d_dim = p.qs__op_d_dim;
        const float floor_s = p.qs__op_floor_s;
        if (row >= n_rows || d_dim == 0u) return;

        const device bfloat* x_in = reinterpret_cast<const device bfloat*>(b.qs__op_x_in);
        device int8_t* q_out = reinterpret_cast<device int8_t*>(b.qs__op_q_out);
        device float* s_out = reinterpret_cast<device float*>(b.qs__op_s_out);

        const size_t row_off = size_t(row) * size_t(d_dim);
        float amax = 0.0f;
        for (uint d = lane; d < d_dim; d += 32u) {
            amax = metal::max(amax, metal::abs(float(x_in[row_off + d])));
        }
        amax = metal::simd_max(amax);
        const float scale = metal::max(metal::precise::divide(amax, 127.0f), floor_s);
        const float inv_s = metal::precise::divide(1.0f, scale);
        if (lane == 0u) s_out[row] = scale;

        for (uint d = lane; d < d_dim; d += 32u) {
            q_out[row_off + d] = qs_fwht::quant_i8_elem(float(x_in[row_off + d]) * inv_s);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_DS41_INT8_HOOKS_QKH_HPP
