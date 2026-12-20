// SPDX-License-Identifier: Apache-2.0
// Precision-independent DeepSeek-V4.1 4x4 doubly-stochastic Sinkhorn-Knopp Hyper-Connection
// routing and 4-stream mix core (`SinkhornHc4Core`).
// Given per-row raw projections `z_in [L, 24]` (4 pre + 4 post + 16 comb), 4-stream state
// `x_in [L, 4, D]`, and branch output `y_branch [L, D]`:
//   pre[l, i]     = sigmoid(z[l, i]) + eps
//   post[l, i]    = 2 * sigmoid(z[l, 4 + i])
//   comb[l, a, b] = SinkhornKnopp_4x4(z[l, 8..24], iters, eps)
//   x_out[l, i, d] = bf16(post[l, i] * float(y_branch[l, d]) + sum_{j=0..3} comb[l, j, i] * float(x_in[l, j, d]))

#ifndef QS_DS41_SHARED_SINKHORN_HC4_QKH_HPP
#define QS_DS41_SHARED_SINKHORN_HC4_QKH_HPP

namespace qs_hooks {

struct SinkhornHc4Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_in[ctx.col_idx];
    }
};

// First epilogue node (`f32 -> f32`): owns f32 routing outputs (`pre_out`, `post_out`, `comb_out`).
struct SinkhornHc4RoutingStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_pre_out[ctx.row_idx] = v;
        ctx.qs__op_post_out[ctx.row_idx] = v;
        ctx.qs__op_comb_out[ctx.row_idx] = v;
        return v;
    }
};

// Chained epilogue node (`f32 -> bf16`): owns mixed 4-stream output `x_out [L, 4, D]`.
struct SinkhornHc4StreamStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_x_out[ctx.col_idx] = out;
        return out;
    }
};

} // namespace qs_hooks

namespace qs_cores {

// Composable DeepSeek-V4.1 Sinkhorn-Knopp 4x4 HC routing + 4-stream residual mix core.
// Grid: (l_rows, 1, 1), TG: (128, 1, 1) — 4 simdgroups per token row.
struct SinkhornHc4Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        constexpr uint HC = 4u;
        constexpr uint TGN = 128u;

        const uint l = qs_tgid3.x;
        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        const uint tid = sg * 32u + lane;

        const uint l_rows = p.qs__op_l_rows;
        const uint d_dim = p.qs__op_d_dim;
        const uint iters = p.qs__op_iters;
        const float eps = p.qs__op_eps;
        if (l >= l_rows || d_dim == 0u || iters == 0u) return;

        const device float* z_in = reinterpret_cast<const device float*>(b.qs__op_z_in);
        const device bfloat* x_in = reinterpret_cast<const device bfloat*>(b.qs__op_x_in);
        const device bfloat* y_branch = reinterpret_cast<const device bfloat*>(b.qs__op_y_branch);
        device float* pre_out = reinterpret_cast<device float*>(b.qs__op_pre_out);
        device float* post_out = reinterpret_cast<device float*>(b.qs__op_post_out);
        device float* comb_out = reinterpret_cast<device float*>(b.qs__op_comb_out);
        device bfloat* x_out = reinterpret_cast<device bfloat*>(b.qs__op_x_out);

        threadgroup float* tg_post = reinterpret_cast<threadgroup float*>(smem);
        threadgroup float* tg_comb = reinterpret_cast<threadgroup float*>(smem + 16u);

        // Simdgroup 0 computes pre, post, and 4x4 Sinkhorn-Knopp doubly-stochastic comb.
        if (sg == 0u) {
            const device float* zr = z_in + size_t(l) * 24u;
            if (lane < HC) {
                const float pre_v = 1.0f / (1.0f + metal::precise::exp(-zr[lane])) + eps;
                const float post_v = 2.0f / (1.0f + metal::precise::exp(-zr[HC + lane]));
                pre_out[size_t(l) * HC + lane] = pre_v;
                post_out[size_t(l) * HC + lane] = post_v;
                tg_post[lane] = post_v;
            }
            const bool act = lane < (HC * HC);
            const ushort row_a = act ? ushort(lane / HC) : ushort(0);
            const ushort col_b = act ? ushort(lane % HC) : ushort(0);
            float v = zr[2u * HC + uint(row_a) * HC + uint(col_b)];

            float mx = metal::simd_shuffle(v, ushort(row_a * HC));
            for (ushort k = 1u; k < HC; ++k) {
                mx = metal::max(mx, metal::simd_shuffle(v, ushort(row_a * HC + k)));
            }
            v = metal::precise::exp(v - mx);

            float sm = 0.0f;
            for (ushort k = 0u; k < HC; ++k) {
                sm += metal::simd_shuffle(v, ushort(row_a * HC + k));
            }
            v = v / sm + eps;

            const uint n_half = 2u * iters - 1u;
            for (uint t = 0u; t < n_half; ++t) {
                const bool norm_rows = ((t & 1u) != 0u);
                sm = 0.0f;
                for (ushort k = 0u; k < HC; ++k) {
                    const ushort src_lane = norm_rows ? ushort(row_a * HC + k) : ushort(k * HC + col_b);
                    sm += metal::simd_shuffle(v, src_lane);
                }
                v = v / (sm + eps);
            }
            if (act) {
                comb_out[size_t(l) * (HC * HC) + lane] = v;
                tg_comb[lane] = v;
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        float post_r[HC];
        float comb_r[HC * HC];
#pragma clang loop unroll(full)
        for (uint i = 0u; i < HC; ++i) post_r[i] = tg_post[i];
#pragma clang loop unroll(full)
        for (uint i = 0u; i < HC * HC; ++i) comb_r[i] = tg_comb[i];

        const size_t y_base = size_t(l) * size_t(d_dim);
        const size_t x_base = size_t(l) * HC * size_t(d_dim);
        for (uint d = tid; d < d_dim; d += TGN) {
            const float yv = float(y_branch[y_base + d]);
            float xv[HC];
#pragma clang loop unroll(full)
            for (uint j = 0u; j < HC; ++j) {
                xv[j] = float(x_in[x_base + size_t(j) * size_t(d_dim) + d]);
            }
#pragma clang loop unroll(full)
            for (uint i = 0u; i < HC; ++i) {
                float acc = post_r[i] * yv;
#pragma clang loop unroll(full)
                for (uint j = 0u; j < HC; ++j) {
                    acc = metal::fma(comb_r[j * HC + i], xv[j], acc);
                }
                x_out[x_base + size_t(i) * size_t(d_dim) + d] = bfloat(acc);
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

#endif // QS_DS41_SHARED_SINKHORN_HC4_QKH_HPP
