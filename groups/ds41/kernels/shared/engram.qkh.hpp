// SPDX-License-Identifier: Apache-2.0
// Precision-independent DeepSeek-V4.1 Engram hashed n-gram embedding gather and
// RMS-normalized signed-sqrt-abs sigmoid-gated residual fusion core (`EngramLookupGateCore`).
// For each token `l` in `0..l_rows-1`, stream `j` in `0..hc-1`:
//   v[l, d]     = (1 / n_slots) * sum_{s=0..n_slots-1} float(table_in[min(row_ids[l, s], table_rows - 1), d])
//   rh          = rsqrt(mean_d(x[l, j, d]^2) + eps)
//   rk          = rsqrt(mean_d(k[l, j, d]^2) + eps)
//   dot         = (sum_d (x[l, j, d] * qk_w[j, d] * k[l, j, d]) * rh * rk) / sqrt(d_dim)
//   g           = sigmoid(sign(dot) * sqrt(max(|dot|, 1e-6)))
//   out[l, j, d] = bf16(float(x[l, j, d]) + g * v[l, d])

#ifndef QS_DS41_SHARED_ENGRAM_QKH_HPP
#define QS_DS41_SHARED_ENGRAM_QKH_HPP

namespace qs_hooks {

struct EngramLookupLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_in[ctx.col_idx];
    }
};

struct EngramLookupStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_out[ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

// Composable DeepSeek-V4.1 Engram lookup + sigmoid-gated residual fusion core.
// Grid: (hc, l_rows, 1), TG: (256, 1, 1) — 8 simdgroups per (stream, token).
struct EngramLookupGateCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        constexpr uint NSG = 8u;
        constexpr uint TGN = NSG * 32u;

        const uint j = qs_tgid3.x;
        const uint l = qs_tgid3.y;
        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        const uint tid = sg * 32u + lane;

        const uint l_rows = p.qs__op_l_rows;
        const uint hc = p.qs__op_hc;
        const uint d_dim = p.qs__op_d_dim;
        const uint n_slots = p.qs__op_n_slots;
        const uint table_rows = p.qs__op_table_rows;
        const float eps = p.qs__op_eps;
        if (l >= l_rows || j >= hc || d_dim == 0u || n_slots == 0u || table_rows == 0u) return;

        const device bfloat* table_in = reinterpret_cast<const device bfloat*>(b.qs__op_table_in);
        const device uint* row_ids = reinterpret_cast<const device uint*>(b.qs__op_row_ids);
        const device bfloat* x_in = reinterpret_cast<const device bfloat*>(b.qs__op_x_in);
        const device bfloat* k_in = reinterpret_cast<const device bfloat*>(b.qs__op_k_in);
        const device float* qk_w = reinterpret_cast<const device float*>(b.qs__op_qk_w);
        device bfloat* out = reinterpret_cast<device bfloat*>(b.qs__op_out);

        threadgroup float* part0 = reinterpret_cast<threadgroup float*>(smem);
        threadgroup float* part1 = reinterpret_cast<threadgroup float*>(smem + 32u);
        threadgroup float* part2 = reinterpret_cast<threadgroup float*>(smem + 64u);
        threadgroup float* shared_gate = reinterpret_cast<threadgroup float*>(smem + 96u);

        const size_t xk_off = (size_t(l) * size_t(hc) + size_t(j)) * size_t(d_dim);
        const size_t qk_off = size_t(j) * size_t(d_dim);

        float sh = 0.0f;
        float sk = 0.0f;
        float sd = 0.0f;
        for (uint d = tid; d < d_dim; d += TGN) {
            const float hv = float(x_in[xk_off + d]);
            const float kv = float(k_in[xk_off + d]);
            const float wv = qk_w[qk_off + d];
            sh = metal::fma(hv, hv, sh);
            sk = metal::fma(kv, kv, sk);
            sd = metal::fma(hv * wv, kv, sd);
        }
        sh = metal::simd_sum(sh);
        sk = metal::simd_sum(sk);
        sd = metal::simd_sum(sd);
        if (lane == 0u) {
            part0[sg] = sh;
            part1[sg] = sk;
            part2[sg] = sd;
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float th = 0.0f;
            float tk = 0.0f;
            float td = 0.0f;
            for (uint i = 0u; i < NSG; ++i) {
                th += part0[i];
                tk += part1[i];
                td += part2[i];
            }
            const float inv_d = 1.0f / float(d_dim);
            const float rh = metal::precise::rsqrt(th * inv_d + eps);
            const float rk = metal::precise::rsqrt(tk * inv_d + eps);
            const float dot = (td * (rh * rk)) * metal::precise::rsqrt(float(d_dim));
            const float ad = metal::abs(dot);
            const float mg = metal::precise::sqrt((metal::isnan(ad) || ad > 1e-6f) ? ad : 1e-6f);
            const float signed_g = (dot < 0.0f) ? -mg : mg;
            const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(signed_g)));
            *shared_gate = (signed_g < 0.0f) ? y : (1.0f - y);
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const float g = *shared_gate;
        const float inv_slots = 1.0f / float(n_slots);
        const size_t id_base = size_t(l) * size_t(n_slots);
        for (uint d = tid; d < d_dim; d += TGN) {
            float v_sum = 0.0f;
            for (uint s = 0u; s < n_slots; ++s) {
                const uint rid = metal::min(row_ids[id_base + s], table_rows - 1u);
                v_sum += float(table_in[size_t(rid) * size_t(d_dim) + d]);
            }
            const float v_mean = v_sum * inv_slots;
            out[xk_off + d] = bfloat(metal::fma(g, v_mean, float(x_in[xk_off + d])));
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_DS41_SHARED_ENGRAM_QKH_HPP
