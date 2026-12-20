// SPDX-License-Identifier: Apache-2.0
// Precision-independent Qwen4 Gated Delta Net (GDN) chunkwise recurrent state update core.
// Computes the exact GDN state recurrence over `t = 0..seq_len-1` per `(b, hv)` head:
//   S <- exp(g[b, t, hv]) * S
//   v_pred = k[b, t, hk]^T @ S
//   delta = beta[b, t, hv] * (v[b, t, hv] - v_pred)
//   S <- S + k[b, t, hk] outer delta
//   y[b, t, hv] = q[b, t, hk]^T @ S
// Holds each output column's full `S[:, j]` slice in registers across all `seq_len` steps,
// reading and writing `state_io [B, HV, DK, DV]` once per launch (zero intermediate DRAM traffic).

#ifndef QS_QWEN4_SHARED_GDN_CHUNK_QKH_HPP
#define QS_QWEN4_SHARED_GDN_CHUNK_QKH_HPP

namespace qs_hooks {

struct GdnChunkLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_q_in[ctx.col_idx];
    }
};

struct GdnChunkStateStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_state_io[ctx.col_idx] = v;
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
    }
};

} // namespace qs_hooks

namespace qs_cores {

// Composable Qwen4 GDN chunk recurrence core.
// Supports GQA (`hv % hk == 0`), `dk` multiple of 32 up to 256, any `dv >= 1`.
// Grid: (ceil(dv / 4), hv, b_cnt), TG: (128, 1, 1) — 4 simdgroups, 1 `dv` column per simdgroup.
struct GdnChunkInplaceCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        const uint j = qs_tgid3.x * 4u + sg;
        const uint hv_idx = qs_tgid3.y;
        const uint batch = qs_tgid3.z;

        const uint b_cnt = p.qs__op_b_cnt;
        const uint seq_len = p.qs__op_seq_len;
        const uint hk = p.qs__op_hk;
        const uint hv = p.qs__op_hv;
        const uint dk = p.qs__op_dk;
        const uint dv = p.qs__op_dv;
        if (batch >= b_cnt || hv_idx >= hv || j >= dv) return;

        const uint gqa = hv / hk;
        const uint hk_idx = hv_idx / gqa;
        const uint d_per_lane = dk / 32u;
        if (d_per_lane == 0u || d_per_lane > 8u) return;

        const device bfloat* q_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_q_in);
        const device bfloat* k_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_k_in);
        const device bfloat* v_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_v_in);
        const device float* g_ptr = reinterpret_cast<const device float*>(b.qs__op_g_in);
        const device float* beta_ptr = reinterpret_cast<const device float*>(b.qs__op_beta_in);
        device float* state_ptr = reinterpret_cast<device float*>(b.qs__op_state_io);
        device bfloat* y_ptr = reinterpret_cast<device bfloat*>(b.qs__op_y_out);

        const size_t state_head_base = (size_t(batch) * size_t(hv) + size_t(hv_idx)) * size_t(dk) * size_t(dv);
        float s_reg[8];
        for (uint r = 0u; r < d_per_lane; ++r) {
            const uint i = lane * d_per_lane + r;
            s_reg[r] = state_ptr[state_head_base + size_t(i) * size_t(dv) + size_t(j)];
        }

        const size_t qk_batch_base = size_t(batch) * size_t(seq_len) * size_t(hk) * size_t(dk);
        const size_t v_batch_base = size_t(batch) * size_t(seq_len) * size_t(hv) * size_t(dv);
        const size_t gb_batch_base = size_t(batch) * size_t(seq_len) * size_t(hv);

        for (uint t = 0u; t < seq_len; ++t) {
            const size_t gb_off = gb_batch_base + size_t(t) * size_t(hv) + size_t(hv_idx);
            const float decay = metal::precise::exp(g_ptr[gb_off]);
            const float beta = beta_ptr[gb_off];

            const size_t qk_off = qk_batch_base + (size_t(t) * size_t(hk) + size_t(hk_idx)) * size_t(dk) + size_t(lane) * size_t(d_per_lane);
            const size_t v_off = v_batch_base + (size_t(t) * size_t(hv) + size_t(hv_idx)) * size_t(dv) + size_t(j);

            float k_reg[8];
            float q_reg[8];
            float v_pred = 0.0f;
            for (uint r = 0u; r < d_per_lane; ++r) {
                const float sv = s_reg[r] * decay;
                const float kv = float(k_ptr[qk_off + r]);
                const float qv = float(q_ptr[qk_off + r]);
                s_reg[r] = sv;
                k_reg[r] = kv;
                q_reg[r] = qv;
                v_pred = metal::fma(kv, sv, v_pred);
            }
            v_pred = metal::simd_sum(v_pred);

            const float v_cur = float(v_ptr[v_off]);
            const float delta = beta * (v_cur - v_pred);

            float y_acc = 0.0f;
            for (uint r = 0u; r < d_per_lane; ++r) {
                const float sv = metal::fma(k_reg[r], delta, s_reg[r]);
                s_reg[r] = sv;
                y_acc = metal::fma(q_reg[r], sv, y_acc);
            }
            y_acc = metal::simd_sum(y_acc);
            if (lane == 0u) {
                y_ptr[v_off] = bfloat(y_acc);
            }
        }

        for (uint r = 0u; r < d_per_lane; ++r) {
            const uint i = lane * d_per_lane + r;
            state_ptr[state_head_base + size_t(i) * size_t(dv) + size_t(j)] = s_reg[r];
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_SHARED_GDN_CHUNK_QKH_HPP
