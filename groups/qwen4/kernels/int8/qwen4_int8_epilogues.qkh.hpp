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
    template <bool kFastOps = false, typename Bindings, typename Params>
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
    template <bool kFastOps = false, typename Bindings, typename Params>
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
    template <bool kFastOps = false, typename Bindings, typename Params>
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
            const float sig0 = kFastOps
                ? metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-float(g0[r])))
                : (1.0f / (1.0f + metal::exp(-float(g0[r]))));
            const float sig1 = kFastOps
                ? metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-float(g1[r])))
                : (1.0f / (1.0f + metal::exp(-float(g1[r]))));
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

// Direct F32 store epilogue (`f32 -> f32`) for `Fwht256BlockCore` (`EPI-01` f32 variant matching v1 `epilogue.zig:1155`).
struct Fwht256StoreF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_x_rot_out[ctx.col_idx] = v;
        return v;
    }
};

// GDN per-head RMSNorm(128) * norm_w * sigmoid(z) + SplitMix64 sign loader for `Fwht256BlockCore`
// (`EPI_MODE == 1` bf16/f16 rotation AND `EPI_MODE == 3` B256F prefill quant).
struct Qwen4GdnHead128Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_y_in[ctx.col_idx];
    }

#if defined(__METAL_VERSION__)
    template <bool kFastOps = false, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE bool load_signed_8(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        uint blk,
        uint m,
        uint lane,
        thread float (&v)[8],
        thread size_t& out_off,
        thread uint& scale_rows
    ) {
        const uint hv = p.qs__op_hv;
        const uint m_rows = p.qs__op_m_rows;
        const uint n_blk = hv >> 1;
        if (blk >= n_blk || m >= m_rows) return false;

        const uint half_sg = lane >> 4;
        const uint sub = lane & 15u;
        const uint h = blk * 2u + half_sg;
        const uint d_base = sub * 8u;

        const device bfloat* y_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_y_in);
        const device bfloat* z_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_z_buf);
        const device bfloat* nw_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_norm_w);

        const size_t y_off = (size_t(m) * size_t(hv) + size_t(h)) * 128u + size_t(d_base);
        const size_t z_off = size_t(m) * size_t(p.qs__op_z_stride) + size_t(p.qs__op_z_off) + size_t(h) * 128u + size_t(d_base);

        const vec<bfloat, 4> y0 = *(const device vec<bfloat, 4>*)(y_ptr + y_off);
        const vec<bfloat, 4> y1 = *(const device vec<bfloat, 4>*)(y_ptr + y_off + 4u);
        const vec<bfloat, 4> z0 = *(const device vec<bfloat, 4>*)(z_ptr + z_off);
        const vec<bfloat, 4> z1 = *(const device vec<bfloat, 4>*)(z_ptr + z_off + 4u);
        const vec<bfloat, 4> nw0 = *(const device vec<bfloat, 4>*)(nw_ptr + d_base);
        const vec<bfloat, 4> nw1 = *(const device vec<bfloat, 4>*)(nw_ptr + d_base + 4u);

        float yf[8];
        float sum_sq = 0.0f;
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
            const float a = float(y0[r]);
            const float c = float(y1[r]);
            yf[r] = a;
            yf[4 + r] = c;
            sum_sq = metal::fma(a, a, sum_sq);
            sum_sq = metal::fma(c, c, sum_sq);
        }
        sum_sq += simd_shuffle_xor(sum_sq, ushort(1));
        sum_sq += simd_shuffle_xor(sum_sq, ushort(2));
        sum_sq += simd_shuffle_xor(sum_sq, ushort(4));
        sum_sq += simd_shuffle_xor(sum_sq, ushort(8));

        const float eps = as_type<float>(p.qs__op_eps_bits);
        const float inv_rms = kFastOps
            ? metal::fast::rsqrt(metal::fma(sum_sq, 0.0078125f, eps))
            : metal::rsqrt(sum_sq * 0.0078125f + eps);

        const size_t k_blk = size_t(blk) * 256u + size_t(lane) * 8u;
        const qs_u32 smask = qs_tnx_sign_mask8((qs_u64)k_blk);
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
            const float n0 = float(bfloat(yf[r] * inv_rms)) * float(nw0[r]);
            const float n1 = float(bfloat(yf[4 + r] * inv_rms)) * float(nw1[r]);
            const float g0 = kFastOps
                ? metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-float(z0[r])))
                : (1.0f / (1.0f + metal::exp(-float(z0[r]))));
            const float g1 = kFastOps
                ? metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-float(z1[r])))
                : (1.0f / (1.0f + metal::exp(-float(z1[r]))));
            const float p0 = float(bfloat(n0 * g0));
            const float p1 = float(bfloat(n1 * g1));
            v[r] = (((smask >> (qs_u32)r) & 1u) != 0u) ? -p0 : p0;
            v[4 + r] = (((smask >> (qs_u32)(4 + r)) & 1u) != 0u) ? -p1 : p1;
        }
        out_off = size_t(m) * size_t(hv) * 128u + k_blk;
        scale_rows = m_rows;
        return true;
    }
#endif
};

// RMSNorm + norm_w loader for `RmsNormFwht256Core` (`EPI_MODE == 9`).
struct Qwen4RmsNormRotLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_in[ctx.col_idx];
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_xw8(
        QS_CONST_REF(Bindings) b,
        size_t x_off,
        size_t w_off,
        thread float (&xf)[8],
        thread vec<bfloat, 4>& w0,
        thread vec<bfloat, 4>& w1
    ) {
        const device bfloat* x_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_x_in);
        const device bfloat* nw_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_norm_w);
        const vec<bfloat, 4> x0 = *(const device vec<bfloat, 4>*)(x_ptr + x_off);
        const vec<bfloat, 4> x1 = *(const device vec<bfloat, 4>*)(x_ptr + x_off + 4u);
        w0 = *(const device vec<bfloat, 4>*)(nw_ptr + w_off);
        w1 = *(const device vec<bfloat, 4>*)(nw_ptr + w_off + 4u);
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
            xf[r] = float(x0[r]);
            xf[4 + r] = float(x1[r]);
        }
    }
#endif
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
            q0[r] = char(metal::fast::clamp(metal::fast::rint(v[r] * inv_s), -127.0f, 127.0f));
            q1[r] = char(metal::fast::clamp(metal::fast::rint(v[4 + r] * inv_s), -127.0f, 127.0f));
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
    QS_STATIC_CONSTEXPR bool kFastOps = false;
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
    QS_STATIC_CONSTEXPR bool kFastOps = true;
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
        float amax = 0.0f;
#pragma clang loop unroll(full)
        for (int r = 0; r < 8; ++r) amax = metal::fast::max(amax, metal::fast::abs(v[r]));
        amax = metal::simd_max(amax);
        const float sv = metal::fast::max(metal::precise::divide(amax, 127.0f), p.qs__op_floor_s);
        const float inv = metal::precise::divide(1.0f, sv);
        QuantHook::store_quant8(b, out_off, v, inv);
        if (lane == 0u) {
            ScaleHook::store_scale(b, blk, row, m_rows, sv);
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
        if (!InHook::template load_signed_8<Fwht256StoreDispatch<StoreT>::kFastOps>(b, p, blk, row, lane, v, out_off, scale_rows)) return;

        qs_fwht::fwht256_in_reg(v, lane);
        Fwht256StoreDispatch<StoreT>::template finish<Binding>(b, p, blk, row, scale_rows, lane, out_off, v);
#else
        (void)b;
        (void)p;
#endif
    }
};

// Composable fused RMSNorm(norm_dim) + per-row_dim H=256 FWHT rotation core (`EPI_MODE == 9`).
// Reuses `Fwht256StoreDispatch<StoreT>` so BF16 / F16 outputs compose with zero duplicated math.
// Grid: (1, m_rows, 1), TG: (norm_dim / 8, 1, 1) (NSG = norm_dim / 256 <= 32), SMEM: 132 bytes.
struct RmsNormFwht256Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t InHook;
        typedef typename Binding::store_t StoreT;

        const uint norm_dim = p.qs__op_norm_dim;
        const uint row_dim = p.qs__op_row_dim;
        const uint m_rows = p.qs__op_m_rows;
        const uint nsg = norm_dim / 256u;
        const uint blks_per_row = row_dim / 256u;

        const uint sgid = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint m = qs_tgid3.y;
        if (m >= m_rows || sgid >= nsg) return;

        const size_t w_off = size_t(sgid) * 256u + size_t(lane) * 8u;
        const size_t x_off = size_t(m) * size_t(norm_dim) + w_off;

        float xf[8];
        vec<bfloat, 4> w0, w1;
        InHook::load_xw8(b, x_off, w_off, xf, w0, w1);

        float sum_sq = 0.0f;
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
            sum_sq = metal::fma(xf[r], xf[r], sum_sq);
            sum_sq = metal::fma(xf[4 + r], xf[4 + r], sum_sq);
        }
        sum_sq = metal::simd_sum(sum_sq);

        threadgroup float* sg_sums = reinterpret_cast<threadgroup float*>(smem);
        threadgroup float* inv_buf = reinterpret_cast<threadgroup float*>(smem + 128u);
        if (lane == 0u) sg_sums[sgid] = sum_sq;
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (sgid == 0u) {
            float tot = (lane < nsg) ? sg_sums[lane] : 0.0f;
            tot = metal::simd_sum(tot);
            if (lane == 0u) {
                const float eps = as_type<float>(p.qs__op_eps_bits);
                inv_buf[0] = metal::precise::rsqrt(tot / float(norm_dim) + eps);
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        const float inv = inv_buf[0];

        const uint row_blk = sgid % blks_per_row;
        const size_t k_local = size_t(row_blk) * 256u + size_t(lane) * 8u;
        const qs_u32 smask = qs_tnx_sign_mask8((qs_u64)k_local);

        float v[8];
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
            const float p0 = float(bfloat(w0[r] * bfloat(xf[r] * inv)));
            const float p1 = float(bfloat(w1[r] * bfloat(xf[4 + r] * inv)));
            v[r] = (((smask >> (qs_u32)r) & 1u) != 0u) ? -p0 : p0;
            v[4 + r] = (((smask >> (qs_u32)(4 + r)) & 1u) != 0u) ? -p1 : p1;
        }

        qs_fwht::fwht256_in_reg(v, lane);
        Fwht256StoreDispatch<StoreT>::template finish<Binding>(b, p, sgid, m, m_rows, lane, x_off, v);
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_INT8_EPILOGUES_QKH_HPP
