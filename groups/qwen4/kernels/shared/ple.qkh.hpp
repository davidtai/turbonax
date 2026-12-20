// SPDX-License-Identifier: Apache-2.0
// Precision-independent Qwen4 Per-Layer Embedding (PLE) causal dilated depthwise Conv1D,
// SiLU gate, residual stream addition, and rolling state tail update core (`PleConvCore`).
// Let `state_len = (k_size - 1) * dilation` and `concat = [prev_state (or 0), gvn_in]`:
//   conv[b, t, c]       = sum_{k=0..k_size-1} concat[b, t + k * dilation, c] * conv_w[c, k]
//   out[b, t, c]        = bf16(stream_in[b, t, c] + gv_in[b, t, c] + silu(conv[b, t, c]))
//   next_state[b, t, c] = concat[b, seq_len + t, c]   (for t < state_len)

#ifndef QS_QWEN4_SHARED_PLE_QKH_HPP
#define QS_QWEN4_SHARED_PLE_QKH_HPP

namespace qs_hooks {

struct PleConvLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_gvn_in[ctx.col_idx];
    }
};

struct PleConvStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_out[ctx.col_idx] = v;
        ctx.qs__op_next_state[ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

// Composable Qwen4 PLE dilated causal depthwise Conv1D + SiLU + residual combine core.
// Supports `k_size` in `1..8`, `dilation >= 1`, arbitrary `c_tot >= 1`.
// Grid: (ceil(c_tot / 128), max(seq_len, state_len), b_cnt), TG: (128, 1, 1).
struct PleConvCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        const uint tid = sg * 32u + lane;

        const uint c = qs_tgid3.x * 128u + tid;
        const uint t = qs_tgid3.y;
        const uint batch = qs_tgid3.z;

        const uint b_cnt = p.qs__op_b_cnt;
        const uint seq_len = p.qs__op_seq_len;
        const uint c_tot = p.qs__op_c_tot;
        const uint k_size = p.qs__op_k_size;
        const uint dilation = p.qs__op_dilation;
        const uint has_prev = p.qs__op_has_prev;
        if (batch >= b_cnt || c >= c_tot || k_size == 0u || k_size > 8u || dilation == 0u) return;

        const uint state_len = (k_size - 1u) * dilation;
        const device bfloat* gvn_in = reinterpret_cast<const device bfloat*>(b.qs__op_gvn_in);
        const device bfloat* prev_state = reinterpret_cast<const device bfloat*>(b.qs__op_prev_state);
        const device bfloat* conv_w = reinterpret_cast<const device bfloat*>(b.qs__op_conv_w);
        const device bfloat* gv_in = reinterpret_cast<const device bfloat*>(b.qs__op_gv_in);
        const device bfloat* stream_in = reinterpret_cast<const device bfloat*>(b.qs__op_stream_in);
        device bfloat* out = reinterpret_cast<device bfloat*>(b.qs__op_out);
        device bfloat* next_state = reinterpret_cast<device bfloat*>(b.qs__op_next_state);

        auto load_concat = [&](uint idx) -> bfloat {
            if (idx < state_len) {
                if (has_prev != 0u) {
                    return prev_state[(size_t(batch) * size_t(state_len) + size_t(idx)) * size_t(c_tot) + size_t(c)];
                }
                return bfloat(0.0f);
            }
            const uint gt = idx - state_len;
            return gvn_in[(size_t(batch) * size_t(seq_len) + size_t(gt)) * size_t(c_tot) + size_t(c)];
        };

        if (t < seq_len) {
            float acc = 0.0f;
            const size_t w_base = size_t(c) * size_t(k_size);
            for (uint k = 0u; k < k_size; ++k) {
                const float xv = float(load_concat(t + k * dilation));
                const float wv = float(conv_w[w_base + k]);
                acc = metal::fma(xv, wv, acc);
            }
            const float silu = acc / (1.0f + metal::precise::exp(-acc));
            const size_t row_off = (size_t(batch) * size_t(seq_len) + size_t(t)) * size_t(c_tot) + size_t(c);
            const float res = float(stream_in[row_off]) + float(gv_in[row_off]) + silu;
            out[row_off] = bfloat(res);
        }

        if (t < state_len) {
            const bfloat sv = load_concat(seq_len + t);
            next_state[(size_t(batch) * size_t(state_len) + size_t(t)) * size_t(c_tot) + size_t(c)] = sv;
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_SHARED_PLE_QKH_HPP
