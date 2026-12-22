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
    QS_STATIC_CONSTEXPR bool kFastAlignedCausal = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_q[ctx.col_idx];
    }
};

struct NaxAttnInt8Dk256Wn2GenPolicy {
    QS_STATIC_CONSTEXPR int kDK = 256;
    QS_STATIC_CONSTEXPR int kDV = 256;
    QS_STATIC_CONSTEXPR int kWM = 4;
    QS_STATIC_CONSTEXPR int kWN = 2;
    QS_STATIC_CONSTEXPR bool kQ8 = true;
    QS_STATIC_CONSTEXPR bool kFastAlignedCausal = false;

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

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float4 load_vec4(QS_CONST_REF(Bindings) b, size_t off) {
        const device bfloat* src = reinterpret_cast<const device bfloat*>(b.qs__op_src);
        const vec<bfloat, 4> xv = *(const device vec<bfloat, 4>*)(src + off);
        return float4(float(xv[0]), float(xv[1]), float(xv[2]), float(xv[3]));
    }
#endif
};

struct NaxAttnQ8QuantStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(qs_i8 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_q_out[ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_vec4(QS_CONST_REF(Bindings) b, size_t off, char4 qv) {
        device int8_t* q_out = reinterpret_cast<device int8_t*>(b.qs__op_q_out);
        *(device char4*)(q_out + off) = qv;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

// Per-tile symmetric int8 quantizer for Q [B, H, L, 256] (tile_rows = 64) or
// mean-smoothed per-block int8 quantizer for K [B, HKV, L, 256] (tile_rows = 32, subtract_mean = 1).
// Grid: (n_tiles, H, B), TG: (256, 1, 1) — 4 row-lanes x 64 col-lanes x 4 elems/load = 256-wide coalesced vec4.
struct NaxAttnQ8QuantCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t InHook;
        typedef typename Binding::store_t StoreHook;

        const uint sg = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = sg * 32u + lane;
        const uint col_lane = tid & 63u;   // 64 lanes cover D=256 (4 elems/lane)
        const uint row_lane = tid >> 6;    // 4 row-lanes in parallel
        const uint d0 = col_lane * 4u;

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

        float4 mean_v = float4(0.0f);
        if (p.qs__op_subtract_mean != 0u) {
            // 4 row-lanes split [0, L) in parallel and reduce via smem[4][64] float4 (4096 B).
            float4 partial = float4(0.0f);
            for (uint t = row_lane; t < L; t += 4u) {
                partial += InHook::load_vec4(b, size_t(head_base + uint64_t(t) * 256ull + uint64_t(d0)));
            }
            threadgroup float4* mean_smem = reinterpret_cast<threadgroup float4*>(smem);
            mean_smem[row_lane * 64u + col_lane] = partial;
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            const float inv_l = 1.0f / float(L);
            mean_v = (mean_smem[0u * 64u + col_lane] + mean_smem[1u * 64u + col_lane] +
                      mean_smem[2u * 64u + col_lane] + mean_smem[3u * 64u + col_lane]) * inv_l;
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        const uint r_beg = tile * tile_rows;
        const uint r_end = metal::min(r_beg + tile_rows, L);
        const uint n_r = r_end - r_beg;
        const uint steps = (n_r + 3u) >> 2;

        // Register-cache up to 16 steps (64 rows / 4 row-lanes) for a single coalesced DRAM read.
        float4 cached[16];
        float local_amax = 0.0f;
        const bool keep = (steps <= 16u);
        for (uint st = 0u; st < steps; ++st) {
            const uint r = r_beg + st * 4u + row_lane;
            if (r < r_end) {
                const float4 v = InHook::load_vec4(b, size_t(head_base + uint64_t(r) * 256ull + uint64_t(d0))) - mean_v;
                if (keep) cached[st] = v;
                local_amax = metal::max(local_amax, metal::max(metal::max(metal::abs(v.x), metal::abs(v.y)),
                                                               metal::max(metal::abs(v.z), metal::abs(v.w))));
            }
        }

        threadgroup float* sg_max = reinterpret_cast<threadgroup float*>(smem);
        const float wmax = metal::simd_max(local_amax);
        if (lane == 0u) sg_max[sg] = wmax;
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        float tile_amax = sg_max[0];
        for (uint i = 1u; i < 8u; ++i) tile_amax = metal::max(tile_amax, sg_max[i]);
        const float scale = metal::max(tile_amax / 127.0f, 1e-6f);
        const float inv_scale = 1.0f / scale;

        if (tid == 0u) {
            s_out[(uint64_t(batch) * uint64_t(H) + uint64_t(h)) * uint64_t(n_tiles) + uint64_t(tile)] = scale;
        }
        for (uint st = 0u; st < steps; ++st) {
            const uint r = r_beg + st * 4u + row_lane;
            if (r < r_end) {
                const size_t off = size_t(head_base + uint64_t(r) * 256ull + uint64_t(d0));
                const float4 v = keep ? cached[st] : (InHook::load_vec4(b, off) - mean_v);
                const int4 qi = metal::clamp(int4(metal::rint(v * inv_scale)), int4(-127), int4(127));
                StoreHook::store_vec4(b, off, char4(qi));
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

#endif // QS_ATTN_NAX_Q8_QKH_HPP
