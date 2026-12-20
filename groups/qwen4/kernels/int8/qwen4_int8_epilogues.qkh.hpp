// SPDX-License-Identifier: Apache-2.0
// Fast 8-bit Qwen4 composable Hadamard-256 + symmetric INT8 B256F activation quantizer cores:
//   - `H256RotQuantCore`: SplitMix64 sign + orthonormal FWHT-256 + per-256-block INT8 quantizer.
//     Produces `q_out [M, K]` (int8) and `s_out [K/256, M]` (f32, B256F layout matching `nax_int8`).
//   - `Qwen4AttnGateRotQuantCore`: fused untransposed SDPA `[H, M, 256] * sigmoid(gate [M, H*256])`
//     + SplitMix64 sign + FWHT-256 + per-256-block INT8 B256F quantizer (`q_out [M, H*256]`, `s_out [H, M]`).

#ifndef QS_QWEN4_INT8_EPILOGUES_QKH_HPP
#define QS_QWEN4_INT8_EPILOGUES_QKH_HPP

namespace qs_hooks {

struct H256ActLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_in[ctx.col_idx];
    }
};

struct Qwen4AttnGateLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_attn_out[ctx.col_idx];
    }
};

// First epilogue node (`f32 -> f32`): owns `s_out` (f32 block scales).
struct H256B256fScaleStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_s_out[ctx.row_idx] = v;
        return v;
    }
};

// Chained epilogue node (`f32 -> i8`): owns `q_out` (int8 quantized rotated activations).
struct H256B256fQuantStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_i8 q = qs_fwht::quant_i8_elem(v);
        ctx.qs__op_q_out[ctx.col_idx] = q;
        return q;
    }
};

} // namespace qs_hooks

namespace qs_cores {

// Fused SplitMix64 sign + orthonormal FWHT-256 + symmetric INT8 B256F quantizer.
// Input: `x_in [m_rows, k_dim]` (bf16, `k_dim % 256 == 0`).
// Output: `q_out [m_rows, k_dim]` (int8), `s_out [k_dim / 256, m_rows]` (f32).
// Grid: (k_dim / 256, ceil(m_rows / 4), 1), TG: (128, 1, 1) — 4 simdgroups, 1 (row, blk) per SG.
struct H256RotQuantCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        const uint blk = qs_tgid3.x;
        const uint row = qs_tgid3.y * 4u + sg;

        const uint m_rows = p.qs__op_m_rows;
        const uint k_dim = p.qs__op_k_dim;
        const float floor_s = p.qs__op_floor_s;
        const uint nb = k_dim / 256u;
        if (blk >= nb || row >= m_rows) return;

        const device bfloat* x_in = reinterpret_cast<const device bfloat*>(b.qs__op_x_in);
        device int8_t* q_out = reinterpret_cast<device int8_t*>(b.qs__op_q_out);
        device float* s_out = reinterpret_cast<device float*>(b.qs__op_s_out);

        const size_t k0 = size_t(blk) * 256u + size_t(lane) * 8u;
        const size_t off = size_t(row) * size_t(k_dim) + k0;
        const vec<bfloat, 4> x0 = *(const device vec<bfloat, 4>*)(x_in + off);
        const vec<bfloat, 4> x1 = *(const device vec<bfloat, 4>*)(x_in + off + 4u);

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
        const qs_fwht::Block256QuantScale q = qs_fwht::block256_quant_scale(v, floor_s, false);

        char4 q0, q1;
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
            q0[r] = qs_fwht::quant_i8_elem(v[r] * q.inv);
            q1[r] = qs_fwht::quant_i8_elem(v[4 + r] * q.inv);
        }
        *reinterpret_cast<device uint2*>(q_out + off) = uint2(as_type<uint>(q0), as_type<uint>(q1));
        if (lane == 0u) {
            s_out[size_t(blk) * size_t(m_rows) + size_t(row)] = q.sv;
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

// Fused Qwen4 SDPA Gate-Mul + SplitMix64 sign + FWHT-256 + symmetric INT8 B256F quantizer.
// Inputs: `attn_out [h_cnt, m_rows, 256]` (bf16), `gate_in [m_rows, h_cnt * 256]` (bf16).
// Outputs: `q_out [m_rows, h_cnt * 256]` (int8), `s_out [h_cnt, m_rows]` (f32).
// Grid: (h_cnt, ceil(m_rows / 4), 1), TG: (128, 1, 1) — 4 simdgroups, 1 (head, row) per SG.
struct Qwen4AttnGateRotQuantCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        const uint h = qs_tgid3.x;
        const uint m = qs_tgid3.y * 4u + sg;

        const uint h_cnt = p.qs__op_h_cnt;
        const uint m_rows = p.qs__op_m_rows;
        const float floor_s = p.qs__op_floor_s;
        if (h >= h_cnt || m >= m_rows) return;

        const device bfloat* attn_out = reinterpret_cast<const device bfloat*>(b.qs__op_attn_out);
        const device bfloat* gate_in = reinterpret_cast<const device bfloat*>(b.qs__op_gate_in);
        device int8_t* q_out = reinterpret_cast<device int8_t*>(b.qs__op_q_out);
        device float* s_out = reinterpret_cast<device float*>(b.qs__op_s_out);

        const size_t k_local = size_t(lane) * 8u;
        const size_t k_global = size_t(h) * 256u + k_local;
        const size_t a_off = (size_t(h) * size_t(m_rows) + size_t(m)) * 256u + k_local;
        const size_t g_off = size_t(m) * size_t(h_cnt) * 256u + k_global;

        const vec<bfloat, 4> a0 = *(const device vec<bfloat, 4>*)(attn_out + a_off);
        const vec<bfloat, 4> a1 = *(const device vec<bfloat, 4>*)(attn_out + a_off + 4u);
        const vec<bfloat, 4> g0 = *(const device vec<bfloat, 4>*)(gate_in + g_off);
        const vec<bfloat, 4> g1 = *(const device vec<bfloat, 4>*)(gate_in + g_off + 4u);

        const qs_u32 smask = qs_fwht::splitmix_sign_mask8((qs_u64)k_global);
        float v[8];
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
            const float sig0 = 1.0f / (1.0f + metal::precise::exp(-float(g0[r])));
            const float sig1 = 1.0f / (1.0f + metal::precise::exp(-float(g1[r])));
            const float p0 = float(a0[r]) * sig0;
            const float p1 = float(a1[r]) * sig1;
            v[r] = (((smask >> (qs_u32)r) & 1u) != 0u) ? -p0 : p0;
            v[4 + r] = (((smask >> (qs_u32)(4 + r)) & 1u) != 0u) ? -p1 : p1;
        }

        qs_fwht::fwht256_in_reg(v, lane);
        const qs_fwht::Block256QuantScale q = qs_fwht::block256_quant_scale(v, floor_s, false);

        char4 q0, q1;
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
            q0[r] = qs_fwht::quant_i8_elem(v[r] * q.inv);
            q1[r] = qs_fwht::quant_i8_elem(v[4 + r] * q.inv);
        }
        *reinterpret_cast<device uint2*>(q_out + g_off) = uint2(as_type<uint>(q0), as_type<uint>(q1));
        if (lane == 0u) {
            s_out[size_t(h) * size_t(m_rows) + size_t(m)] = q.sv;
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_INT8_EPILOGUES_QKH_HPP
