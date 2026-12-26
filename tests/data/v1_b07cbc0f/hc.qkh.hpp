// SPDX-License-Identifier: Apache-2.0
// Precision-independent Qwen4 4-stream Hyper-Connection (HC) residual write, per-stream RMSNorm,
// and weighted multi-stream collapse/mix core (`HcMixCore`).
// Composes `Binding::eval_in` (`HcMixLoader`) and `Binding::store_t` (`HcMixStore`).

#ifndef QS_QWEN4_SHARED_HC_QKH_HPP
#define QS_QWEN4_SHARED_HC_QKH_HPP

namespace qs_hooks {

struct HcMixLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_h_in[ctx.col_idx];
    }
};

struct HcMixStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_h_next[ctx.col_idx] = v;
        ctx.qs__op_mixed_out[ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_h_next(QS_CONST_REF(Bindings) b, size_t off, bfloat v) {
        reinterpret_cast<device bfloat*>(b.qs__op_h_next)[off] = v;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_h_next(QS_CONST_REF(Bindings) b, size_t off) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_h_next)[off]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_mixed(QS_CONST_REF(Bindings) b, size_t off, float v) {
        reinterpret_cast<device bfloat*>(b.qs__op_mixed_out)[off] = bfloat(v);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

// Composable Qwen4 multi-stream Hyper-Connection mix / residual combine core.
// Supports `hc` in `1..8`, arbitrary `hidden >= 1`.
// Grid: (m_rows, 1, 1), TG: (256, 1, 1) — 8 simdgroups per token row.
struct HcMixCore {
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
        const uint hc = p.qs__op_hc;
        const uint hidden = p.qs__op_hidden;
        const float eps = p.qs__op_eps;
        if (m >= m_rows || hc == 0u || hc > 8u || hidden == 0u) return;

        const device bfloat* branch_out = reinterpret_cast<const device bfloat*>(b.qs__op_branch_out);
        const device bfloat* inj_w = reinterpret_cast<const device bfloat*>(b.qs__op_inj_w);
        const device float* mix_w = reinterpret_cast<const device float*>(b.qs__op_mix_w);
        const device bfloat* norm_w = reinterpret_cast<const device bfloat*>(b.qs__op_norm_w);

        threadgroup float* sg_red = reinterpret_cast<threadgroup float*>(smem);
        threadgroup float* inv_rms_s = reinterpret_cast<threadgroup float*>(smem + 32u);

        const size_t branch_off = size_t(m) * size_t(hidden);
        const float inv_hidden = 1.0f / float(hidden);
        typename Binding::Coord coord{};

        // Pass 1: residual inject into each stream via `Binding::eval_in` + `Store::store_h_next`.
        for (uint s = 0u; s < hc; ++s) {
            const size_t stream_off = (size_t(m) * size_t(hc) + size_t(s)) * size_t(hidden);
            const float inj_s = float(inj_w[size_t(m) * size_t(hc) + size_t(s)]);
            float sum_sq = 0.0f;
            for (uint d = tid; d < hidden; d += TGN) {
                coord.col_idx = (qs_u32)(stream_off + size_t(d));
                const float hv = qs_bf16_to_f32(Binding::eval_in(b, p, coord));
                const float bv = float(branch_out[branch_off + d]);
                const bfloat upd = bfloat(metal::fma(bv, inj_s, hv));
                Store::store_h_next(b, stream_off + size_t(d), upd);
                const float uf = float(upd);
                sum_sq = metal::fma(uf, uf, sum_sq);
            }
            sum_sq = metal::simd_sum(sum_sq);
            if (lane == 0u) sg_red[sg] = sum_sq;
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float tot = 0.0f;
                for (uint i = 0u; i < NSG; ++i) tot += sg_red[i];
                inv_rms_s[s] = metal::precise::rsqrt(tot * inv_hidden + eps);
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        // Pass 2: weighted collapse across streams into `Store::store_mixed`.
        for (uint d = tid; d < hidden; d += TGN) {
            float acc = 0.0f;
            for (uint s = 0u; s < hc; ++s) {
                const size_t stream_off = (size_t(m) * size_t(hc) + size_t(s)) * size_t(hidden);
                const float uf = Store::load_h_next(b, stream_off + size_t(d));
                const float nw = float(norm_w[size_t(s) * size_t(hidden) + d]);
                const float mw = mix_w[size_t(m) * size_t(hc) + size_t(s)];
                const float normed = uf * inv_rms_s[s] * nw;
                acc = metal::fma(mw, normed, acc);
            }
            Store::store_mixed(b, branch_off + size_t(d), acc);
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_SHARED_HC_QKH_HPP
