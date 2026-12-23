// SPDX-License-Identifier: Apache-2.0
// Precision-independent Qwen4 Gated Delta Net (GDN) chunkwise recurrent state update core.
// Composes `Binding::eval_in` (`GdnChunkLoader`) and `Binding::store_t` (`GdnChunkStateStore`)
// with zero direct reads/writes of hooked operands inside the core.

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
        const qs_bf16 out = qs_bf16_from_f32_hw(v);
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_state(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device float*>(b.qs__op_state_io)[off];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_state(QS_CONST_REF(Bindings) b, size_t off, float v) {
        reinterpret_cast<device float*>(b.qs__op_state_io)[off] = v;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_y(QS_CONST_REF(Bindings) b, size_t off, float v) {
        reinterpret_cast<device bfloat*>(b.qs__op_y_out)[off] = bfloat(v);
    }
#endif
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
        typedef typename Binding::store_t Store;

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

        const device bfloat* k_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_k_in);
        const device bfloat* v_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_v_in);
        const device float* g_ptr = reinterpret_cast<const device float*>(b.qs__op_g_in);
        const device float* beta_ptr = reinterpret_cast<const device float*>(b.qs__op_beta_in);

        const size_t state_head_base = (size_t(batch) * size_t(hv) + size_t(hv_idx)) * size_t(dk) * size_t(dv);
        float s_reg[8];
        for (uint r = 0u; r < d_per_lane; ++r) {
            const uint i = lane * d_per_lane + r;
            s_reg[r] = Store::load_state(b, state_head_base + size_t(j) * size_t(dk) + size_t(i));
        }

        const size_t qk_batch_base = size_t(batch) * size_t(seq_len) * size_t(hk) * size_t(dk);
        const size_t v_batch_base = size_t(batch) * size_t(seq_len) * size_t(hv) * size_t(dv);
        const size_t gb_batch_base = size_t(batch) * size_t(seq_len) * size_t(hv);
        typename Binding::Coord coord{};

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
                coord.col_idx = (qs_u32)(qk_off + size_t(r));
                const float qv = qs_bf16_to_f32(Binding::eval_in(b, p, coord));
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
                Store::store_y(b, v_off, y_acc);
            }
        }

        for (uint r = 0u; r < d_per_lane; ++r) {
            const uint i = lane * d_per_lane + r;
            Store::store_state(b, state_head_base + size_t(j) * size_t(dk) + size_t(i), s_reg[r]);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QWEN4_SHARED_GDN_CHUNK_QKH_HPP
