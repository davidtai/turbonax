// SPDX-License-Identifier: Apache-2.0
// BF16 Qwen4 composable post-matmul / RMSNorm / LM-head / GDN-gate epilogue hooks & cores:
//   - `qs_hooks::NaxBf16RmsNormResidualStore`: swappable cooperative-tensor `.store` hook
//     compatible with `NaxBf16MatmulCore` AND standalone `Qwen4Bf16RmsNormResidualCore`.
//   - `qs_cores::Qwen4Bf16RmsNormResidualCore`: composable Residual-Add + RMSNorm via
//     `Binding::eval_in` and `Binding::store_t`.
//   - `qs_cores::Qwen4Bf16GdnNormGateCore`: composable BF16 per-head RMSNorm * norm_w * sigmoid(z)
//     via `Binding::eval_in` and `Binding::eval_store`.

#ifndef QS_QWEN4_BF16_EPILOGUES_QKH_HPP
#define QS_QWEN4_BF16_EPILOGUES_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

namespace qs_hooks {

// Swappable cooperative-tensor residual + weighted BF16 store epilogue (`.store` slot, `f32 -> bf16`).
// Computes `y_out[r, c] = bf16((acc + float(residual[r, c])) * float(norm_w[c]))` with full-tile
// cooperative load/store and bounds-checked edge stores on partial tiles.
struct NaxBf16RmsNormResidualStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const float res = qs_bf16_to_f32(ctx.qs__op_residual_in[ctx.col_idx]);
        const float nw = qs_bf16_to_f32(ctx.qs__op_norm_w[ctx.col_idx]);
        const qs_bf16 out = qs_f32_to_bf16_rne((v + res) * nw);
        ctx.qs__op_norm_out[ctx.col_idx] = out;
        ctx.qs__op_res_out[ctx.col_idx] = qs_f32_to_bf16_rne(v + res);
        return out;
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float add_and_store_residual(
        QS_CONST_REF(Bindings) b,
        size_t off,
        float x_val
    ) {
        const device bfloat* res_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_residual_in);
        device bfloat* res_out_ptr = reinterpret_cast<device bfloat*>(b.qs__op_res_out);
        const bfloat sum_bf = bfloat(x_val + float(res_ptr[off]));
        res_out_ptr[off] = sum_bf;
        return float(sum_bf);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_normed(
        QS_CONST_REF(Bindings) b,
        size_t off,
        uint col,
        float inv_rms
    ) {
        const device bfloat* norm_w = reinterpret_cast<const device bfloat*>(b.qs__op_norm_w);
        const device bfloat* res_out_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_res_out);
        device bfloat* norm_out_ptr = reinterpret_cast<device bfloat*>(b.qs__op_norm_out);
        const float sf = float(res_out_ptr[off]);
        norm_out_ptr[off] = bfloat(sf * inv_rms * float(norm_w[col]));
    }
#endif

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
        const device bfloat* res_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_residual_in);
        const device bfloat* nw_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_norm_w);
        device bfloat* norm_ptr = reinterpret_cast<device bfloat*>(b.qs__op_norm_out);
        device bfloat* res_out_ptr = reinterpret_cast<device bfloat*>(b.qs__op_res_out);
        for (ushort i = 0, cap = ushort(cT.get_capacity()); i < cap; ++i) {
            if (cT.is_valid_element(i)) {
                const auto ids = cT.get_multidimensional_index(i);
                const int col = (int)ids[0];
                const int row = (int)ids[1];
                if ((ALIGN_M || row < m_len) && (ALIGN_N || col < n_len)) {
                    const size_t off = (size_t)(m0 + row) * (size_t)N + (size_t)(n0 + col);
                    const float sum = cT[i] + float(res_ptr[off]);
                    res_out_ptr[off] = bfloat(sum);
                    norm_ptr[off] = bfloat(sum * float(nw_ptr[n0 + col]));
                }
            }
        }
        (void)op;
        (void)M;
    }
#endif
};

struct Qwen4Bf16ActLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_in[ctx.col_idx];
    }
};

struct Qwen4Bf16GdnLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_y_in[ctx.col_idx];
    }
};

struct Qwen4Bf16GdnStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_bf16_from_f32_hw(v);
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
    }
};

} // namespace qs_hooks

namespace qs_cores {

// Composable BF16 Residual-Add + RMSNorm core:
//   res_out[m, d]  = bf16(float(Binding::eval_in(m, d)) + float(residual_in[m, d]))
//   inv_rms[m]     = rsqrt(mean_d(float(res_out[m, d])^2) + eps)
//   norm_out[m, d] = bf16(float(res_out[m, d]) * inv_rms[m] * float(norm_w[d]))
// Grid: (m_rows, 1, 1), TG: (256, 1, 1) — 8 simdgroups per row.
struct Qwen4Bf16RmsNormResidualCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::store_t Store;
        constexpr uint NSG = 8u;
        constexpr uint TGN = NSG * 32u;

        const uint m = qs_tgid3.x;
        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        const uint tid = sg * 32u + lane;

        const uint m_rows = p.qs__op_m_rows;
        const uint d_dim = p.qs__op_d_dim;
        const float eps = p.qs__op_eps;
        if (m >= m_rows || d_dim == 0u) return;

        threadgroup float* sg_red = reinterpret_cast<threadgroup float*>(smem);
        threadgroup float* shared_inv_rms = reinterpret_cast<threadgroup float*>(smem + 32u);

        const size_t row_off = size_t(m) * size_t(d_dim);
        typename Binding::Coord coord{};
        float sum_sq = 0.0f;
        for (uint d = tid; d < d_dim; d += TGN) {
            const size_t off = row_off + size_t(d);
            coord.col_idx = (qs_u32)off;
            const float xv = qs_bf16_to_f32(Binding::eval_in(b, p, coord));
            const float sf = Store::add_and_store_residual(b, off, xv);
            sum_sq = metal::fma(sf, sf, sum_sq);
        }
        sum_sq = metal::simd_sum(sum_sq);
        if (lane == 0u) sg_red[sg] = sum_sq;
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = 0.0f;
            for (uint i = 0u; i < NSG; ++i) tot += sg_red[i];
            *shared_inv_rms = metal::precise::rsqrt(tot / float(d_dim) + eps);
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const float inv_rms = *shared_inv_rms;
        for (uint d = tid; d < d_dim; d += TGN) {
            Store::store_normed(b, row_off + size_t(d), d, inv_rms);
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

// Composable BF16 Qwen4 GDN per-head RMSNorm + sigmoid gate epilogue:
//   inv_rms[m, h] = rsqrt(mean_d(float(Binding::eval_in(m, h, d))^2) + eps)
//   Binding::eval_store((yv * inv_rms * nw) * sigmoid(zv))
// Grid: (hv, m_rows, 1), TG: (32, 1, 1) — 1 simdgroup per (token, head).
struct Qwen4Bf16GdnNormGateCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        const uint h = qs_tgid3.x;
        const uint m = qs_tgid3.y;
        const uint lane = QS_HW_LANE_ID();

        const uint m_rows = p.qs__op_m_rows;
        const uint hv = p.qs__op_hv;
        const uint head_dim = p.qs__op_head_dim;
        const float eps = p.qs__op_eps;
        if (m >= m_rows || h >= hv || head_dim == 0u) return;

        const device bfloat* z_in = reinterpret_cast<const device bfloat*>(b.qs__op_z_in);
        const device bfloat* norm_w = reinterpret_cast<const device bfloat*>(b.qs__op_norm_w);

        const size_t off = (size_t(m) * size_t(hv) + size_t(h)) * size_t(head_dim);
        typename Binding::Coord coord{};
        float sum_sq = 0.0f;
        for (uint d = lane; d < head_dim; d += 32u) {
            coord.col_idx = (qs_u32)(off + size_t(d));
            const float yv = qs_bf16_to_f32(Binding::eval_in(b, p, coord));
            sum_sq = metal::fma(yv, yv, sum_sq);
        }
        sum_sq = metal::simd_sum(sum_sq);
        const float inv_rms = metal::precise::rsqrt(sum_sq / float(head_dim) + eps);

        for (uint d = lane; d < head_dim; d += 32u) {
            coord.col_idx = (qs_u32)(off + size_t(d));
            const float yv = qs_bf16_to_f32(Binding::eval_in(b, p, coord));
            const float zv = float(z_in[off + d]);
            const float nw = float(norm_w[d]);
            const float sig = 1.0f / (1.0f + metal::precise::exp(-zv));
            (void)Binding::eval_store((yv * inv_rms * nw) * sig, b, p, coord);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_BF16_EPILOGUES_QKH_HPP
