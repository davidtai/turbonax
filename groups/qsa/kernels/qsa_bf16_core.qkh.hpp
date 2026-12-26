// SPDX-License-Identifier: Apache-2.0
// Generic Metal 4.0 composable sparse / dynamic-sparse attention (QSA) BF16 prefill cores:
//   - `SparseBlockScoreCore`: block-level BF16 index scorer (`sum_h max(0, q[h] . k_pool)`).
//   - `SparseGatherSdpaPrefillCore`: gathered sparse FlashAttention prefill over selected blocks + causal
//     local tail window (online fp32 softmax, BF16 output).
// (The 5 served Qwen4 QSA cores — `QsaSelectPackedCore`, `QsaNaxScoreI8Core`, `QsaDecodePartsCore`,
// `QsaDecodeMergeCore`, `QsaTreeDecSoloMultiQCore` — live in `qsa_served.qkh.hpp`.)

#ifndef QS_ATTN_QSA_BF16_QKH_HPP
#define QS_ATTN_QSA_BF16_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

namespace qs_hooks {

struct SparseScoreBf16Policy {
    QS_STATIC_CONSTEXPR int kIdxDim = 128;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_q_idx[ctx.col_idx];
    }
};

struct SparseScoreStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_scores[ctx.col_idx] = v;
        return v;
    }
};

struct SparseGatherBf16Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_q[ctx.col_idx];
    }
};

struct SparseGatherBf16Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_out[ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

// Composable BF16 block-level index scorer.
// Computes `scores[s, blk] = sum_{h=0..h_idx-1} max(0, dot(q_idx[h, s, :], k_pool[blk, :]))`
// with optional causal block mask (`blk * blk_size > q_offset + s` -> `-INFINITY`).
// Grid: (ceil(nb / 4), s_len, 1), TG: (128, 1, 1) — 4 simdgroups, 1 block per simdgroup.
struct SparseBlockScoreCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t Policy;
        constexpr int D = Policy::kIdxDim;

        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        const uint blk = qs_tgid3.x * 4u + sg;
        const uint s = qs_tgid3.y;

        const uint nb = p.qs__op_nb;
        const uint s_len = p.qs__op_s_len;
        const uint h_idx = p.qs__op_h_idx;
        const uint blk_size = p.qs__op_blk_size;
        const uint q_offset = p.qs__op_q_offset;
        const uint is_causal = p.qs__op_is_causal;
        if (blk >= nb || s >= s_len) return;

        const uint q_pos = q_offset + s;
        if (is_causal != 0u && (blk * blk_size + blk_size - 1u) > q_pos) {
            if (lane == 0u) {
                typename Binding::Coord coord{};
                coord.col_idx = (qs_u32)(size_t(s) * size_t(nb) + size_t(blk));
                (void)Binding::eval_store(-INFINITY, b, p, coord);
            }
            return;
        }

        float total = 0.0f;
        const device bfloat* q_bf = reinterpret_cast<const device bfloat*>(b.qs__op_q_idx);
        const device bfloat* k_bf = reinterpret_cast<const device bfloat*>(b.qs__op_k_pool);
        const device bfloat* kp = k_bf + size_t(blk) * size_t(D) + size_t(lane) * 4u;
        const vec<bfloat, 4> kv = *(const device vec<bfloat, 4>*)kp;
        const float4 kf = float4(float(kv[0]), float(kv[1]), float(kv[2]), float(kv[3]));

        for (uint h = 0u; h < h_idx; ++h) {
            const device bfloat* qp = q_bf + (size_t(h) * size_t(s_len) + size_t(s)) * size_t(D) + size_t(lane) * 4u;
            const vec<bfloat, 4> qv = *(const device vec<bfloat, 4>*)qp;
            float dot = float(qv[0]) * kf.x + float(qv[1]) * kf.y +
                        float(qv[2]) * kf.z + float(qv[3]) * kf.w;
            dot = metal::simd_sum(dot);
            total += metal::max(0.0f, dot);
        }
        if (lane == 0u) {
            typename Binding::Coord coord{};
            coord.col_idx = (qs_u32)(size_t(s) * size_t(nb) + size_t(blk));
            (void)Binding::eval_store(total, b, p, coord);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

// Gathered sparse FlashAttention prefill over selected `blk_ids [s_len, ktop]` (each block = `blk_size` keys)
// plus causal local tail `[tail_beg, q_pos]`. Online fp32 softmax, BF16 output `[1, hq, s_len, d_head]`.
// Grid: (s_len, hq, 1), TG: (32, 1, 1) — 1 simdgroup per (query row, query head), D <= 256.
struct SparseGatherSdpaPrefillCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        const uint s = qs_tgid3.x;
        const uint hq = qs_tgid3.y;
        const uint lane = QS_HW_LANE_ID();

        const uint hq_cnt = p.qs__op_hq;
        const uint hkv_cnt = p.qs__op_hkv;
        const uint s_len = p.qs__op_s_len;
        const uint kv_len = p.qs__op_kv_len;
        const uint d_head = p.qs__op_d_head;
        const uint ktop = p.qs__op_ktop;
        const uint blk_size = p.qs__op_blk_size;
        const uint q_offset = p.qs__op_q_offset;
        const uint local_tail = p.qs__op_local_tail;
        const float scale_val = p.qs__op_scale;
        const uint k_s1 = p.qs__op_k_s1;
        const uint k_s2 = p.qs__op_k_s2;
        const uint v_s1 = p.qs__op_v_s1;
        const uint v_s2 = p.qs__op_v_s2;
        if (s >= s_len || hq >= hq_cnt) return;

        const uint gqa = hq_cnt / hkv_cnt;
        const uint hk = hq / gqa;
        const uint q_pos = q_offset + s;
        const uint d_per_lane = d_head / 32u;

        const device bfloat* K = reinterpret_cast<const device bfloat*>(b.qs__op_k);
        const device bfloat* V = reinterpret_cast<const device bfloat*>(b.qs__op_v);
        const device int* blk_ids = reinterpret_cast<const device int*>(b.qs__op_blk_ids);

        float q_reg[8];
        float o_reg[8];
        const size_t q_row = (size_t(hq) * size_t(s_len) + size_t(s)) * size_t(d_head) + size_t(lane) * size_t(d_per_lane);
        typename Binding::Coord coord{};
        bool poison = false;
        for (uint i = 0u; i < d_per_lane; ++i) {
            coord.col_idx = (qs_u32)(q_row + i);
            q_reg[i] = qs_bf16_to_f32(Binding::eval_in(b, p, coord));
            poison |= qs_is_nonfinite_f32(q_reg[i]);
            o_reg[i] = 0.0f;
        }
        float m = -INFINITY;
        float l = 0.0f;

        const size_t k_head_base = size_t(hk) * size_t(k_s1);
        const size_t v_head_base = size_t(hk) * size_t(v_s1);
        auto attend_key = [&](uint k_pos) __attribute__((always_inline)) {
            const size_t k_off = k_head_base + size_t(k_pos) * size_t(k_s2) + size_t(lane) * size_t(d_per_lane);
            const size_t v_off = v_head_base + size_t(k_pos) * size_t(v_s2) + size_t(lane) * size_t(d_per_lane);
            float dot = 0.0f;
            for (uint i = 0u; i < d_per_lane; ++i) {
                dot = metal::fma(q_reg[i], float(K[k_off + i]), dot);
            }
            dot = metal::simd_sum(dot) * scale_val;
            poison |= qs_is_nonfinite_f32(dot);
            const float nm = qs_max_nan_f32(m, dot);
            const float e1 = (m == -INFINITY) ? 0.0f : metal::exp(m - nm);
            const float e2 = metal::exp(dot - nm);
            l = l * e1 + e2;
            for (uint i = 0u; i < d_per_lane; ++i) {
                o_reg[i] = o_reg[i] * e1 + e2 * float(V[v_off + i]);
            }
            m = nm;
        };

        // 1. Selected top-K sparse blocks.
        const uint tail_start = (local_tail > 0u) ? ((q_pos / blk_size) * blk_size) : (kv_len);
        for (uint bi = 0u; bi < ktop; ++bi) {
            const int bid = blk_ids[size_t(s) * size_t(ktop) + size_t(bi)];
            if (bid < 0) continue;
            const uint k_beg = uint(bid) * blk_size;
            const uint k_end = metal::min(k_beg + blk_size, metal::min(q_pos + 1u, kv_len));
            for (uint kp = k_beg; kp < k_end; ++kp) {
                if (local_tail > 0u && kp >= tail_start) continue;
                attend_key(kp);
            }
        }
        // 2. Causal local tail block [tail_start, min(q_pos, kv_len - 1)].
        if (local_tail > 0u) {
            const uint t_end = metal::min(q_pos + 1u, kv_len);
            for (uint kp = tail_start; kp < t_end; ++kp) {
                attend_key(kp);
            }
        }

        if (metal::simd_any(poison)) l = qs_qnan_f32();
        const bool l_nf = qs_is_nonfinite_f32(l);
        const float inv_l = (!l_nf && l > 0.0f) ? (1.0f / l) : 0.0f;
        const size_t o_row = (size_t(hq) * size_t(s_len) + size_t(s)) * size_t(d_head) + size_t(lane) * size_t(d_per_lane);
        for (uint i = 0u; i < d_per_lane; ++i) {
            const float ov = l_nf
                ? qs_qnan_f32()
                : ((l > 0.0f) ? (o_reg[i] * inv_l) : (qs_is_nonfinite_f32(o_reg[i]) ? o_reg[i] : 0.0f));
            coord.col_idx = (qs_u32)(o_row + i);
            (void)Binding::eval_store(qs_f32_to_bf16_rne(ov), b, p, coord);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_ATTN_QSA_BF16_QKH_HPP
