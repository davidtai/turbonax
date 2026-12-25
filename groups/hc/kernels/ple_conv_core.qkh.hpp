// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Generic PLE Causal Dilated Depthwise Conv1D + SiLU + Residual Core (`PleConvCore`).
//
// Supports `k_size` in `2..8`, `dilation >= 1`, arbitrary `c_tot >= 1`, `seq_len >= 1`, `b_cnt >= 1`,
// and optional `prev_state` (`has_prev != 0`).
// Zero threadgroup memory (`smem_bytes() == 0`), zero barriers, zero private stack allocas.
// Grid: `(ceilDiv(c_tot, 128), max(seq_len, state_len), b_cnt)`, Threadgroup: `(128, 1, 1)`.

#ifndef QS_HC_PLE_CONV_CORE_QKH_HPP
#define QS_HC_PLE_CONV_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct PleConvLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_gvn_in[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadGvn(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_gvn_in)[off];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadPrevState(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_prev_state)[off];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadConvW(QS_CONST_REF(Bindings) b, size_t off) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_conv_w)[off]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadGv(QS_CONST_REF(Bindings) b, size_t off) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_gv_in)[off]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadStream(QS_CONST_REF(Bindings) b, size_t off) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_stream_in)[off]);
    }
#endif
};

struct PleConvStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_bf16_from_f32_hw(v);
        ctx.qs__op_out[ctx.col_idx] = out;
        ctx.qs__op_next_state[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeOut(QS_CONST_REF(Bindings) b, size_t off, bfloat v) {
        reinterpret_cast<device bfloat*>(b.qs__op_out)[off] = v;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeNextState(QS_CONST_REF(Bindings) b, size_t off, bfloat v) {
        reinterpret_cast<device bfloat*>(b.qs__op_next_state)[off] = v;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct PleConvCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 0u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        const uint tid = sg * 32u + lane;

        const uint c = QS_BLOCK_IDX_X() * 128u + tid;
        const uint t = QS_BLOCK_IDX_Y();
        const uint batch = QS_BLOCK_IDX_Z();

        const uint b_cnt = p.qs__op_b_cnt;
        const uint seq_len = p.qs__op_seq_len;
        const uint c_tot = p.qs__op_c_tot;
        const uint k_size = p.qs__op_k_size;
        const uint dilation = p.qs__op_dilation;
        const uint has_prev = p.qs__op_has_prev;
        if (batch >= b_cnt || c >= c_tot || k_size == 0u || k_size > 8u || dilation == 0u) return;

        const uint state_len = (k_size - 1u) * dilation;
        auto load_concat = [&](uint idx) __attribute__((always_inline)) -> bfloat {
            if (idx < state_len) {
                if (has_prev != 0u) {
                    return Loader::loadPrevState(b, (size_t(batch) * size_t(state_len) + size_t(idx)) * size_t(c_tot) + size_t(c));
                }
                return bfloat(0.0f);
            }
            const uint gt = idx - state_len;
            return Loader::loadGvn(b, (size_t(batch) * size_t(seq_len) + size_t(gt)) * size_t(c_tot) + size_t(c));
        };

        if (t < seq_len) {
            float acc = 0.0f;
            const size_t w_base = size_t(c) * size_t(k_size);
            for (uint k = 0u; k < k_size; ++k) {
                const float xv = float(load_concat(t + k * dilation));
                const float wv = Loader::loadConvW(b, w_base + size_t(k));
                acc = metal::fma(xv, wv, acc);
            }
            const float silu = acc / (1.0f + metal::precise::exp(-acc));
            const size_t row_off = (size_t(batch) * size_t(seq_len) + size_t(t)) * size_t(c_tot) + size_t(c);
            const float res = Loader::loadStream(b, row_off) + Loader::loadGv(b, row_off) + silu;
            Store::storeOut(b, row_off, bfloat(res));
        }

        if (t < state_len) {
            const bfloat sv = load_concat(seq_len + t);
            Store::storeNextState(b, (size_t(batch) * size_t(state_len) + size_t(t)) * size_t(c_tot) + size_t(c), sv);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_HC_PLE_CONV_CORE_QKH_HPP
