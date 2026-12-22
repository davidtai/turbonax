// SPDX-License-Identifier: Apache-2.0
// Fast 8-bit Qwen4 composable Hadamard-256 + symmetric INT8 B256F activation quantizer core:
//   - Single unified `Fwht256BlockCore` composing swappable `Binding::in_t` loaders and
//     `Binding::store_t` epilogue chains (zero duplicated FWHT-256 loops, zero direct buffer
//     accesses inside the core):
//       * `H256ActLoader` + `H256B256fScaleStore -> H256B256fQuantStore` (`qwen4_int8_h256_rot_quant`)
//       * `Qwen4AttnGateLoader` + `H256B256fScaleStore -> H256B256fQuantStore` (`qwen4_int8_attn_gate_rot_quant`)
//       * `Qwen4StridedAttnGateLoader` + `StoreBf16Row8` / `StoreF16Row8` / `H256B256fScaleStore -> H256B256fQuantStore`

#ifndef QS_QWEN4_INT8_EPILOGUES_QKH_HPP
#define QS_QWEN4_INT8_EPILOGUES_QKH_HPP

namespace qs_hooks {

// Dense `[m_rows, k_dim]` BF16 activation loader with 2 KiB LUT SplitMix64 sign flip.
struct H256ActLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_in[ctx.col_idx];
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE bool load_signed_8(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        uint blk,
        uint row,
        uint lane,
        thread float (&v)[8],
        thread size_t& out_off,
        thread uint& scale_rows
    ) {
        const uint m_rows = p.qs__op_m_rows;
        const uint k_dim = p.qs__op_k_dim;
        const uint nb = k_dim / 256u;
        if (blk >= nb || row >= m_rows) return false;

        const device bfloat* x_in = reinterpret_cast<const device bfloat*>(b.qs__op_x_in);
        const size_t k0 = size_t(blk) * 256u + size_t(lane) * 8u;
        const size_t off = size_t(row) * size_t(k_dim) + k0;
        const vec<bfloat, 4> x0 = *(const device vec<bfloat, 4>*)(x_in + off);
        const vec<bfloat, 4> x1 = *(const device vec<bfloat, 4>*)(x_in + off + 4u);

        const qs_u32 smask = qs_tnx_sign_mask8((qs_u64)k0);
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
            const float a = float(x0[r]);
            const float c = float(x1[r]);
            v[r] = (((smask >> (qs_u32)r) & 1u) != 0u) ? -a : a;
            v[4 + r] = (((smask >> (qs_u32)(4 + r)) & 1u) != 0u) ? -c : c;
        }
        out_off = off;
        scale_rows = m_rows;
        return true;
    }
#endif
};

// Transposed SDPA `[h_cnt, m_rows, 256] * sigmoid(gate_in [m_rows, h_cnt * 256])` loader
// with 2 KiB LUT SplitMix64 sign flip.
struct Qwen4AttnGateLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_attn_out[ctx.col_idx];
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE bool load_signed_8(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        uint h,
        uint m,
        uint lane,
        thread float (&v)[8],
        thread size_t& out_off,
        thread uint& scale_rows
    ) {
        const uint h_cnt = p.qs__op_h_cnt;
        const uint m_rows = p.qs__op_m_rows;
        if (h >= h_cnt || m >= m_rows) return false;

        const device bfloat* attn_out = reinterpret_cast<const device bfloat*>(b.qs__op_attn_out);
        const device bfloat* gate_in = reinterpret_cast<const device bfloat*>(b.qs__op_gate_in);

        const size_t k_local = size_t(lane) * 8u;
        const size_t k_global = size_t(h) * 256u + k_local;
        const size_t a_off = (size_t(h) * size_t(m_rows) + size_t(m)) * 256u + k_local;
        const size_t g_off = size_t(m) * size_t(h_cnt) * 256u + k_global;

        const vec<bfloat, 4> a0 = *(const device vec<bfloat, 4>*)(attn_out + a_off);
        const vec<bfloat, 4> a1 = *(const device vec<bfloat, 4>*)(attn_out + a_off + 4u);
        const vec<bfloat, 4> g0 = *(const device vec<bfloat, 4>*)(gate_in + g_off);
        const vec<bfloat, 4> g1 = *(const device vec<bfloat, 4>*)(gate_in + g_off + 4u);

        const qs_u32 smask = qs_tnx_sign_mask8((qs_u64)k_global);
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
            const float sig0 = 1.0f / (1.0f + metal::precise::exp(-float(g0[r])));
            const float sig1 = 1.0f / (1.0f + metal::precise::exp(-float(g1[r])));
            const float p0 = float(a0[r]) * sig0;
            const float p1 = float(a1[r]) * sig1;
            v[r] = (((smask >> (qs_u32)r) & 1u) != 0u) ? -p0 : p0;
            v[4 + r] = (((smask >> (qs_u32)(4 + r)) & 1u) != 0u) ? -p1 : p1;
        }
        out_off = g_off;
        scale_rows = m_rows;
        return true;
    }
#endif
};

// Strided untransposed SDPA `[1, h_cnt, m_rows, 256] * sigmoid(q_proj[m * q_stride + h * 512 + 256 + k])`
// loader matching TurboNAX v1 `epilogue.metal` `EPI_MODE == 2` (`attnGateMulRot`) bit-for-bit (0-ULP).
struct Qwen4StridedAttnGateLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_attn_out[ctx.col_idx];
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE bool load_signed_8(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        uint h,
        uint m,
        uint lane,
        thread float (&v)[8],
        thread size_t& out_off,
        thread uint& scale_rows
    ) {
        const uint h_cnt = p.qs__op_h_cnt;
        const uint m_rows = p.qs__op_m_rows;
        const uint q_stride = p.qs__op_q_stride;
        if (h >= h_cnt || m >= m_rows) return false;

        const device bfloat* attn_out = reinterpret_cast<const device bfloat*>(b.qs__op_attn_out);
        const device bfloat* q_proj = reinterpret_cast<const device bfloat*>(b.qs__op_q_proj);

        const size_t k_local = size_t(lane) * 8u;
        const size_t k_global = size_t(h) * 256u + k_local;
        const size_t a_off = (size_t(h) * size_t(m_rows) + size_t(m)) * 256u + k_local;
        const size_t q_off = size_t(m) * size_t(q_stride) + size_t(h) * 512u + 256u + k_local;

        const vec<bfloat, 4> a0 = *(const device vec<bfloat, 4>*)(attn_out + a_off);
        const vec<bfloat, 4> a1 = *(const device vec<bfloat, 4>*)(attn_out + a_off + 4u);
        const vec<bfloat, 4> g0 = *(const device vec<bfloat, 4>*)(q_proj + q_off);
        const vec<bfloat, 4> g1 = *(const device vec<bfloat, 4>*)(q_proj + q_off + 4u);

        const qs_u32 smask = qs_tnx_sign_mask8((qs_u64)k_global);
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
            const float sig0 = 1.0f / (1.0f + metal::exp(-float(g0[r])));
            const float sig1 = 1.0f / (1.0f + metal::exp(-float(g1[r])));
            const float s0 = (((smask >> (qs_u32)r) & 1u) != 0u) ? -1.0f : 1.0f;
            const float s1 = (((smask >> (qs_u32)(4 + r)) & 1u) != 0u) ? -1.0f : 1.0f;
            v[r] = float(a0[r]) * sig0 * s0;
            v[4 + r] = float(a1[r]) * sig1 * s1;
        }
        out_off = size_t(m) * size_t(h_cnt) * 256u + k_global;
        scale_rows = m_rows;
        return true;
    }
#endif
};

// Direct BF16 store epilogue (`f32 -> bf16`) for `Fwht256BlockCore` (`EPI-01`).
struct Fwht256StoreBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
#if defined(__METAL_VERSION__)
        qs_bf16 out;
        out.bits = as_type<ushort>(bfloat(v));
        ctx.qs__op_x_rot_out[ctx.col_idx] = out;
        return out;
#else
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_x_rot_out[ctx.col_idx] = out;
        return out;
#endif
    }
};

// Direct F16 store epilogue (`f32 -> f16`) for `Fwht256BlockCore` (`EPI-01` f16 variant).
struct Fwht256StoreF16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_f16 out = qs_f16_from_f32_hw(v);
        ctx.qs__op_x_rot_out[ctx.col_idx] = out;
        return out;
    }
};

// First epilogue node (`f32 -> f32`): owns `s_out` (f32 B256F block scales `[nb, m_rows]`).
struct H256B256fScaleStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_s_out[ctx.row_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_scale(
        QS_CONST_REF(Bindings) b,
        uint blk,
        uint row,
        uint m_rows,
        float sv
    ) {
        device float* s_out = reinterpret_cast<device float*>(b.qs__op_s_out);
        s_out[size_t(blk) * size_t(m_rows) + size_t(row)] = sv;
    }
#endif
};

// Chained epilogue node (`f32 -> i8`): owns `q_out` (int8 quantized rotated activations).
struct H256B256fQuantStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_i8 q = qs_fwht::quant_i8_elem(v);
        ctx.qs__op_q_out[ctx.col_idx] = q;
        return q;
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_quant8(
        QS_CONST_REF(Bindings) b,
        size_t out_off,
        const thread float (&v)[8],
        float inv_s
    ) {
        device int8_t* q_out = reinterpret_cast<device int8_t*>(b.qs__op_q_out);
        char4 q0, q1;
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
            q0[r] = qs_fwht::quant_i8_elem(v[r] * inv_s);
            q1[r] = qs_fwht::quant_i8_elem(v[4 + r] * inv_s);
        }
        *reinterpret_cast<device uint2*>(q_out + out_off) = uint2(as_type<uint>(q0), as_type<uint>(q1));
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

// Compile-time dispatch for `Fwht256BlockCore` store epilogue chains:
// - `QsChain<Pro, ScaleHook, QuantHook>`: computes B256F quant scale, writes scale on lane 0, stores int8x8.
// - Direct store hook (`StoreBf16RowElem` / `StoreF16RowElem`): writes rotated output via `Binding::eval_store`.
template <typename StoreT>
struct Fwht256StoreDispatch {
#if defined(__METAL_VERSION__)
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void finish(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        uint /*blk*/,
        uint row,
        uint /*m_rows*/,
        uint /*lane*/,
        size_t out_off,
        const thread float (&v)[8]
    ) {
        typename Binding::Coord c{};
        c.row_idx = row;
#pragma clang loop unroll(full)
        for (uint r = 0u; r < 8u; ++r) {
            c.col_idx = (qs_u32)(out_off + (size_t)r);
            (void)Binding::eval_store(v[r], b, p, c);
        }
    }
#endif
};

template <typename Pro, typename ScaleHook, typename QuantHook>
struct Fwht256StoreDispatch<::QsChain<Pro, ScaleHook, QuantHook>> {
#if defined(__METAL_VERSION__)
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void finish(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        uint blk,
        uint row,
        uint m_rows,
        uint lane,
        size_t out_off,
        const thread float (&v)[8]
    ) {
        const qs_fwht::Block256QuantScale q = qs_fwht::block256_quant_scale(v, p.qs__op_floor_s, false);
        QuantHook::store_quant8(b, out_off, v, q.inv);
        if (lane == 0u) {
            ScaleHook::store_scale(b, blk, row, m_rows, q.sv);
        }
    }
#endif
};

// Single composable FWHT-256 block core shared across all H256 rotation & quantization graphs:
//   1. `InHook::load_signed_8(...)` loads 8 sign-flipped elements per lane into `v[8]`
//   2. `qs_fwht::fwht256_in_reg(v, lane)` performs orthonormal 256-point FWHT in registers
//   3. `Fwht256StoreDispatch<StoreT>::finish(...)` writes B256F `(q_out, s_out)` or BF16/F16 out.
// Grid: (num_blocks, ceil(m_rows / 4), 1), TG: (128, 1, 1) — 4 simdgroups, 1 (row, blk) per SG.
struct Fwht256BlockCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t InHook;
        typedef typename Binding::store_t StoreT;

        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        const uint blk = qs_tgid3.x;
        const uint row = qs_tgid3.y * 4u + sg;

        float v[8];
        size_t out_off = 0u;
        uint scale_rows = 0u;
        if (!InHook::load_signed_8(b, p, blk, row, lane, v, out_off, scale_rows)) return;

        qs_fwht::fwht256_in_reg(v, lane);
        Fwht256StoreDispatch<StoreT>::template finish<Binding>(b, p, blk, row, scale_rows, lane, out_off, v);
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_INT8_EPILOGUES_QKH_HPP
