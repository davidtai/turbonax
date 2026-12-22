// SPDX-License-Identifier: Apache-2.0
// Generic Metal 4.0 NAX Fast 8-bit Q/K prefill attention policy hook + per-tile Q / mean-smoothed K quantizers.
// `NaxAttnInt8Dk256Wn2Policy` plugs directly into `qs_cores::NaxPrefillAttnCore` (zero duplicated softmax/PV loop).
// `NaxAttnQ8QuantCore` composes `Binding::eval_in` (`NaxAttnQ8QuantLoader`) and `Binding::eval_store` (`NaxAttnQ8QuantStore`).

#ifndef QS_ATTN_NAX_Q8_QKH_HPP
#define QS_ATTN_NAX_Q8_QKH_HPP

namespace qs_hooks {

struct NaxAttnInt8Dk256Wn2Policy {
    QS_STATIC_CONSTEXPR int kDK = 256;
    QS_STATIC_CONSTEXPR int kDV = 256;
    QS_STATIC_CONSTEXPR int kWM = 4;
    QS_STATIC_CONSTEXPR int kWN = 2;
    QS_STATIC_CONSTEXPR bool kQ8 = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_q[ctx.col_idx];
    }
};

struct NaxAttnQ8QuantLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_src[ctx.col_idx];
    }
};

struct NaxAttnQ8QuantStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(qs_i8 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_q_out[ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

// Per-tile symmetric int8 quantizer for Q [B, H, L, 256] (tile_rows = 64) or
// mean-smoothed per-block int8 quantizer for K [B, HKV, L, 256] (tile_rows = 32, subtract_mean = 1).
// Grid: (n_tiles, H, B), TG: (256, 1, 1) — 1 thread per head-dim channel d in 0..255.
struct NaxAttnQ8QuantCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        const uint d = QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID();
        if (d >= 256u) return;
        const uint tile = QS_BLOCK_IDX_X();
        const uint h = QS_BLOCK_IDX_Y();
        const uint batch = QS_BLOCK_IDX_Z();

        const uint H = p.qs__op_heads;
        const uint L = p.qs__op_seq_len;
        const uint tile_rows = p.qs__op_tile_rows;
        const uint n_tiles = (L + tile_rows - 1u) / tile_rows;
        if (tile >= n_tiles) return;

        device float* s_out = reinterpret_cast<device float*>(b.qs__op_s_out);

        const uint64_t head_base = (uint64_t(batch) * uint64_t(H) + uint64_t(h)) * uint64_t(L) * 256ull;
        typename Binding::Coord coord{};

        float mean_d = 0.0f;
        if (p.qs__op_subtract_mean != 0u) {
            float acc = 0.0f;
            for (uint t = 0u; t < L; ++t) {
                coord.col_idx = (qs_u32)(head_base + uint64_t(t) * 256ull + uint64_t(d));
                acc += qs_bf16_to_f32(Binding::eval_in(b, p, coord));
            }
            mean_d = acc / float(L);
        }

        const uint r_beg = tile * tile_rows;
        const uint r_end = metal::min(r_beg + tile_rows, L);

        float local_amax = 0.0f;
        for (uint r = r_beg; r < r_end; ++r) {
            coord.col_idx = (qs_u32)(head_base + uint64_t(r) * 256ull + uint64_t(d));
            const float val = qs_bf16_to_f32(Binding::eval_in(b, p, coord)) - mean_d;
            local_amax = metal::max(local_amax, metal::abs(val));
        }

        threadgroup float* sg_max = reinterpret_cast<threadgroup float*>(smem);
        const float wmax = metal::simd_max(local_amax);
        if (QS_HW_LANE_ID() == 0u) sg_max[QS_HW_WARP_ID()] = wmax;
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        float tile_amax = 0.0f;
        for (uint i = 0u; i < 8u; ++i) tile_amax = metal::max(tile_amax, sg_max[i]);
        const float scale = metal::max(tile_amax / 127.0f, 1e-6f);
        const float inv_scale = 1.0f / scale;

        if (d == 0u) {
            s_out[(uint64_t(batch) * uint64_t(H) + uint64_t(h)) * uint64_t(n_tiles) + uint64_t(tile)] = scale;
        }
        for (uint r = r_beg; r < r_end; ++r) {
            coord.col_idx = (qs_u32)(head_base + uint64_t(r) * 256ull + uint64_t(d));
            const float val = qs_bf16_to_f32(Binding::eval_in(b, p, coord)) - mean_d;
            const int qi = metal::clamp(int(metal::rint(val * inv_scale)), -127, 127);
            (void)Binding::eval_store(int8_t(qi), b, p, coord);
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_ATTN_NAX_Q8_QKH_HPP
