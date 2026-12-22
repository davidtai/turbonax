// SPDX-License-Identifier: Apache-2.0
// Generic Metal 4.0 composable sparse / dynamic-sparse attention (QSA) cores and BF16 policy hooks:
//   - `SparseBlockScoreCore`: block-level index scorer (`sum_h max(0, q[h] . k_pool)`), parameterized
//     by `Binding::in_t` (`SparseScoreBf16Policy` here vs `SparseScoreInt8Policy` in `int8_attn.qkh.hpp`).
//   - `SparseSelectTopKCore`: deterministic radix/order-preserving top-K block selector (lowest block index
//     wins ties; `-1` sentinel for invalid slots).
//   - `SparseGatherSdpaPrefillCore`: gathered sparse FlashAttention prefill over selected blocks + causal
//     local tail window (online fp32 softmax, BF16 output).
//   - `SparseGatherSdpaDecodePartialCore` + `SparseGatherSdpaDecodeMergeCore`: split-KV sparse gathered decode.
//   - `SparseTreeDecodeBatchCore`: batched sparse+dense tree/decode partials enforcing the 30-buffer cap
//     (`kMaxLanes == 10`: 10 K + 10 V + 8 shared buffers = 28 <= 30 < 31 hardware limit).

#ifndef QS_ATTN_QSA_BF16_QKH_HPP
#define QS_ATTN_QSA_BF16_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

namespace qs_hooks {

struct SparseScoreBf16Policy {
    QS_STATIC_CONSTEXPR bool kInt8 = false;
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

struct SparseSelectLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_scores[ctx.col_idx];
    }
};

struct SparseSelectStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(qs_i32 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_ids[ctx.col_idx] = v;
        return v;
    }
};

struct SparseGatherBf16Loader {
    QS_STATIC_CONSTEXPR int kMaxTreeLanes = 10;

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

struct SparsePartialFloatStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_pacc[ctx.col_idx] = v;
        return v;
    }
};

struct SparseMergeFloatLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_pacc[ctx.col_idx];
    }
};

} // namespace qs_hooks

#if defined(__METAL_VERSION__)
namespace qs_qsa_detail {

inline uint float_to_order_u32(float x) {
    // Reject NaN as lowest possible key.
    if (metal::isnan(x)) return 0u;
    const uint u = as_type<uint>(x);
    return ((u & 0x80000000u) != 0u) ? (~u) : (u ^ 0x80000000u);
}

} // namespace qs_qsa_detail
#endif

namespace qs_cores {

// Composable block-level index scorer shared by BF16 (`SparseScoreBf16Policy`) and
// Fast 8-bit (`SparseScoreInt8Policy` in `int8_attn.qkh.hpp`).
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
        constexpr bool kInt8 = Policy::kInt8;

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
        if constexpr (kInt8) {
            const device int8_t* q_i8 = reinterpret_cast<const device int8_t*>(b.qs__op_q_idx);
            const device int8_t* k_i8 = reinterpret_cast<const device int8_t*>(b.qs__op_k_pool);
            const device float* q_sc = reinterpret_cast<const device float*>(b.qs__op_q_scale);
            const device float* k_sc = reinterpret_cast<const device float*>(b.qs__op_k_scale);
            const float ks = k_sc[blk];
            const device int8_t* kp = k_i8 + size_t(blk) * size_t(D) + size_t(lane) * 4u;
            const char4 kv = *(const device char4*)kp;

            for (uint h = 0u; h < h_idx; ++h) {
                const device int8_t* qp = q_i8 + (size_t(h) * size_t(s_len) + size_t(s)) * size_t(D) + size_t(lane) * 4u;
                const char4 qv = *(const device char4*)qp;
                int idot = int(qv.x) * int(kv.x) + int(qv.y) * int(kv.y) +
                           int(qv.z) * int(kv.z) + int(qv.w) * int(kv.w);
                idot = metal::simd_sum(idot);
                const float dot = float(idot) * q_sc[size_t(h) * size_t(s_len) + size_t(s)] * ks;
                total += metal::max(0.0f, dot);
            }
        } else {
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

// Deterministic 4-pass 8-bit radix top-K block selector:
// Highest scores selected; ties broken strictly by smallest block index; `-1` sentinel for invalid slots.
// Grid: (n_rows, 1, 1), TG: (256, 1, 1).
struct SparseSelectTopKCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        const uint row = qs_tgid3.x;
        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        const uint tid = sg * 32u + lane;
        constexpr uint TGN = 256u;
        constexpr uint NSIMD = 8u;

        const uint n_rows = p.qs__op_n_rows;
        const uint nb = p.qs__op_nb;
        const uint ktop = p.qs__op_ktop;
        if (row >= n_rows) return;

        const size_t sc_row_off = size_t(row) * size_t(nb);
        const size_t out_row_off = size_t(row) * size_t(ktop);
        auto load_score = [&](uint idx) -> float {
            typename Binding::Coord coord{};
            coord.col_idx = (qs_u32)(sc_row_off + size_t(idx));
            return Binding::eval_in(b, p, coord);
        };
        auto store_id = [&](uint pos, int val) {
            typename Binding::Coord coord{};
            coord.col_idx = (qs_u32)(out_row_off + size_t(pos));
            (void)Binding::eval_store((qs_i32)val, b, p, coord);
        };

        threadgroup atomic_uint* hist = reinterpret_cast<threadgroup atomic_uint*>(smem);
        threadgroup uint* sg_sums = reinterpret_cast<threadgroup uint*>(smem + 1024u);
        threadgroup uint* sg_eq = reinterpret_cast<threadgroup uint*>(smem + 1056u);
        threadgroup uint* shared_scalars = reinterpret_cast<threadgroup uint*>(smem + 1088u);

        // Count finite (> -INFINITY) entries first.
        uint valid_local = 0u;
        for (uint i = tid; i < nb; i += TGN) {
            if (load_score(i) > -INFINITY) valid_local += 1u;
        }
        uint wv = metal::simd_sum(valid_local);
        if (lane == 0u) sg_sums[sg] = wv;
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        uint total_valid = 0u;
        for (uint i = 0u; i < NSIMD; ++i) total_valid += sg_sums[i];

        if (total_valid <= ktop) {
            uint run_cnt = 0u;
            for (uint base = 0u; base < nb; base += TGN) {
                const uint i = base + tid;
                const uint ok = (i < nb && load_score(i) > -INFINITY) ? 1u : 0u;
                const uint pg = metal::simd_prefix_exclusive_sum(ok);
                const uint sgg = metal::simd_sum(ok);
                if (lane == 0u) sg_sums[sg] = sgg;
                threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                const uint a = (lane < NSIMD) ? sg_sums[lane] : 0u;
                const uint pa = metal::simd_prefix_exclusive_sum(a);
                const uint off_g = metal::simd_shuffle(pa, ushort(sg));
                const uint tot_g = metal::simd_sum(a);
                if (ok != 0u && (run_cnt + off_g + pg) < ktop) {
                    store_id(run_cnt + off_g + pg, int(i));
                }
                run_cnt += tot_g;
                threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            }
            for (uint i = run_cnt + tid; i < ktop; i += TGN) store_id(i, -1);
            return;
        }

        // 4-level MSB radix selection on order-preserving u32 keys.
        uint prefix = 0u;
        uint prefix_mask = 0u;
        uint rem = ktop;
        for (uint lv = 0u; lv < 4u; ++lv) {
            const uint shift = 24u - lv * 8u;
            atomic_store_explicit(&hist[tid], 0u, metal::memory_order_relaxed);
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            for (uint i = tid; i < nb; i += TGN) {
                const float v = load_score(i);
                if (v <= -INFINITY) continue;
                const uint key = qs_qsa_detail::float_to_order_u32(v);
                if ((key & prefix_mask) == prefix) {
                    const uint bucket = (key >> shift) & 0xFFu;
                    atomic_fetch_add_explicit(&hist[bucket], 1u, metal::memory_order_relaxed);
                }
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint acc = 0u;
                uint chosen = 0u;
                for (int bkt = 255; bkt >= 0; --bkt) {
                    const uint cnt = atomic_load_explicit(&hist[bkt], metal::memory_order_relaxed);
                    if (acc + cnt >= rem) {
                        chosen = uint(bkt);
                        rem = rem - acc;
                        break;
                    }
                    acc += cnt;
                }
                shared_scalars[0] = prefix | (chosen << shift);
                shared_scalars[1] = rem;
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            prefix = shared_scalars[0];
            rem = shared_scalars[1];
            prefix_mask |= (0xFFu << shift);
        }

        const uint thresh = shared_scalars[0];
        const uint need_eq = shared_scalars[1];
        uint run_gt = 0u;
        uint run_eq = 0u;
        for (uint base = 0u; base < nb; base += TGN) {
            const uint i = base + tid;
            uint is_gt = 0u;
            uint is_eq = 0u;
            if (i < nb) {
                const float sv = load_score(i);
                if (sv > -INFINITY) {
                    const uint key = qs_qsa_detail::float_to_order_u32(sv);
                    if (key > thresh) is_gt = 1u;
                    else if (key == thresh) is_eq = 1u;
                }
            }
            const uint pgt = metal::simd_prefix_exclusive_sum(is_gt);
            const uint peq = metal::simd_prefix_exclusive_sum(is_eq);
            const uint sgt = metal::simd_sum(is_gt);
            const uint seq = metal::simd_sum(is_eq);
            if (lane == 0u) {
                sg_sums[sg] = sgt;
                sg_eq[sg] = seq;
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            const uint ag = (lane < NSIMD) ? sg_sums[lane] : 0u;
            const uint ae = (lane < NSIMD) ? sg_eq[lane] : 0u;
            const uint pag = metal::simd_prefix_exclusive_sum(ag);
            const uint pae = metal::simd_prefix_exclusive_sum(ae);
            const uint off_gt = metal::simd_shuffle(pag, ushort(sg));
            const uint off_eq = metal::simd_shuffle(pae, ushort(sg));
            const uint tot_gt = metal::simd_sum(ag);
            const uint tot_eq = metal::simd_sum(ae);

            const uint eq_rank = run_eq + off_eq + peq;
            if (is_gt != 0u) {
                const uint pos = run_gt + off_gt + pgt;
                if (pos < ktop) store_id(pos, int(i));
            } else if (is_eq != 0u && eq_rank < need_eq) {
                const uint pos = (ktop - need_eq) + eq_rank;
                if (pos < ktop) store_id(pos, int(i));
            }
            run_gt += tot_gt;
            run_eq += tot_eq;
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
#else
        (void)b;
        (void)p;
        (void)smem;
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
        for (uint i = 0u; i < d_per_lane; ++i) {
            coord.col_idx = (qs_u32)(q_row + i);
            q_reg[i] = qs_bf16_to_f32(Binding::eval_in(b, p, coord));
            o_reg[i] = 0.0f;
        }
        float m = -INFINITY;
        float l = 0.0f;

        const size_t kv_head_base = size_t(hk) * size_t(kv_len) * size_t(d_head);
        auto attend_key = [&](uint k_pos) __attribute__((always_inline)) {
            const size_t kv_off = kv_head_base + size_t(k_pos) * size_t(d_head) + size_t(lane) * size_t(d_per_lane);
            float dot = 0.0f;
            for (uint i = 0u; i < d_per_lane; ++i) {
                dot = metal::fma(q_reg[i], float(K[kv_off + i]), dot);
            }
            dot = metal::simd_sum(dot) * scale_val;
            const float nm = metal::max(m, dot);
            const float e1 = (m == -INFINITY) ? 0.0f : metal::exp(m - nm);
            const float e2 = metal::exp(dot - nm);
            l = l * e1 + e2;
            for (uint i = 0u; i < d_per_lane; ++i) {
                o_reg[i] = o_reg[i] * e1 + e2 * float(V[kv_off + i]);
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

        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        const size_t o_row = (size_t(hq) * size_t(s_len) + size_t(s)) * size_t(d_head) + size_t(lane) * size_t(d_per_lane);
        for (uint i = 0u; i < d_per_lane; ++i) {
            coord.col_idx = (qs_u32)(o_row + i);
            (void)Binding::eval_store(qs_f32_to_bf16_rne(o_reg[i] * inv_l), b, p, coord);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

// Split-KV sparse gathered decode attention partials (S = 1..8).
// Grid: (n_splits, hq, s_len), TG: (32, 1, 1).
struct SparseGatherSdpaDecodePartialCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        const uint sp = qs_tgid3.x;
        const uint hq = qs_tgid3.y;
        const uint s = qs_tgid3.z;
        const uint lane = QS_HW_LANE_ID();

        const uint n_splits = p.qs__op_n_splits;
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
        if (sp >= n_splits || hq >= hq_cnt || s >= s_len) return;

        const uint gqa = hq_cnt / hkv_cnt;
        const uint hk = hq / gqa;
        const uint q_pos = q_offset + s;
        const uint d_per_lane = d_head / 32u;

        const device bfloat* K = reinterpret_cast<const device bfloat*>(b.qs__op_k);
        const device bfloat* V = reinterpret_cast<const device bfloat*>(b.qs__op_v);
        const device int* blk_ids = reinterpret_cast<const device int*>(b.qs__op_blk_ids);
        device float* pml = reinterpret_cast<device float*>(b.qs__op_pml);

        float q_reg[8];
        float o_reg[8];
        const size_t q_row = (size_t(hq) * size_t(s_len) + size_t(s)) * size_t(d_head) + size_t(lane) * size_t(d_per_lane);
        typename Binding::Coord coord{};
        for (uint i = 0u; i < d_per_lane; ++i) {
            coord.col_idx = (qs_u32)(q_row + i);
            q_reg[i] = qs_bf16_to_f32(Binding::eval_in(b, p, coord));
            o_reg[i] = 0.0f;
        }
        float m = -INFINITY;
        float l = 0.0f;

        const size_t kv_head_base = size_t(hk) * size_t(kv_len) * size_t(d_head);
        auto attend_key = [&](uint k_pos) __attribute__((always_inline)) {
            const size_t kv_off = kv_head_base + size_t(k_pos) * size_t(d_head) + size_t(lane) * size_t(d_per_lane);
            float dot = 0.0f;
            for (uint i = 0u; i < d_per_lane; ++i) dot = metal::fma(q_reg[i], float(K[kv_off + i]), dot);
            dot = metal::simd_sum(dot) * scale_val;
            const float nm = metal::max(m, dot);
            const float e1 = (m == -INFINITY) ? 0.0f : metal::exp(m - nm);
            const float e2 = metal::exp(dot - nm);
            l = l * e1 + e2;
            for (uint i = 0u; i < d_per_lane; ++i) o_reg[i] = o_reg[i] * e1 + e2 * float(V[kv_off + i]);
            m = nm;
        };

        const uint tail_start = (local_tail > 0u) ? ((q_pos / blk_size) * blk_size) : kv_len;
        const uint blks_per_split = (ktop + n_splits - 1u) / n_splits;
        const uint b_beg = sp * blks_per_split;
        const uint b_end = metal::min(b_beg + blks_per_split, ktop);
        for (uint bi = b_beg; bi < b_end; ++bi) {
            const int bid = blk_ids[size_t(s) * size_t(ktop) + size_t(bi)];
            if (bid < 0) continue;
            const uint k_beg = uint(bid) * blk_size;
            const uint k_end = metal::min(k_beg + blk_size, metal::min(q_pos + 1u, kv_len));
            for (uint kp = k_beg; kp < k_end; ++kp) {
                if (local_tail > 0u && kp >= tail_start) continue;
                attend_key(kp);
            }
        }
        // Last split owns the causal local tail block.
        if (sp == n_splits - 1u && local_tail > 0u) {
            const uint t_end = metal::min(q_pos + 1u, kv_len);
            for (uint kp = tail_start; kp < t_end; ++kp) attend_key(kp);
        }

        const size_t prow = (size_t(s) * size_t(hq_cnt) + size_t(hq)) * size_t(n_splits) + size_t(sp);
        for (uint i = 0u; i < d_per_lane; ++i) {
            coord.col_idx = (qs_u32)(prow * size_t(d_head) + size_t(lane) * size_t(d_per_lane) + i);
            (void)Binding::eval_store(o_reg[i], b, p, coord);
        }
        if (lane == 0u) {
            pml[prow * 2u + 0u] = m;
            pml[prow * 2u + 1u] = l;
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

// Merge split-KV partials into BF16 `[1, hq, s_len, d_head]`.
// Grid: (s_len, hq, 1), TG: (32, 1, 1).
struct SparseGatherSdpaDecodeMergeCore {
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

        const uint n_splits = p.qs__op_n_splits;
        const uint hq_cnt = p.qs__op_hq;
        const uint s_len = p.qs__op_s_len;
        const uint d_head = p.qs__op_d_head;
        if (s >= s_len || hq >= hq_cnt) return;

        const uint d_per_lane = d_head / 32u;
        const device float* pml = reinterpret_cast<const device float*>(b.qs__op_pml);
        typename Binding::Coord coord{};

        float m = -INFINITY;
        float l = 0.0f;
        float o_reg[8];
        for (uint i = 0u; i < d_per_lane; ++i) o_reg[i] = 0.0f;

        const size_t base_row = (size_t(s) * size_t(hq_cnt) + size_t(hq)) * size_t(n_splits);
        for (uint sp = 0u; sp < n_splits; ++sp) {
            const size_t prow = base_row + size_t(sp);
            const float mc = pml[prow * 2u + 0u];
            if (mc == -INFINITY) continue;
            const float lc = pml[prow * 2u + 1u];
            const float nm = metal::max(m, mc);
            const float e1 = (m == -INFINITY) ? 0.0f : metal::exp(m - nm);
            const float e2 = metal::exp(mc - nm);
            l = l * e1 + lc * e2;
            const size_t poff = prow * size_t(d_head) + size_t(lane) * size_t(d_per_lane);
            for (uint i = 0u; i < d_per_lane; ++i) {
                coord.col_idx = (qs_u32)(poff + i);
                o_reg[i] = o_reg[i] * e1 + Binding::eval_in(b, p, coord) * e2;
            }
            m = nm;
        }
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        const size_t o_row = (size_t(hq) * size_t(s_len) + size_t(s)) * size_t(d_head) + size_t(lane) * size_t(d_per_lane);
        for (uint i = 0u; i < d_per_lane; ++i) {
            coord.col_idx = (qs_u32)(o_row + i);
            (void)Binding::eval_store(qs_f32_to_bf16_rne(o_reg[i] * inv_l), b, p, coord);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

// Batched multi-lane tree/decode sparse+dense attention partials enforcing the 30-buffer cap:
//   kMaxTreeLanes == 10 (10 K buffers + 10 V buffers + q, nk, nv, blk, meta, pacc, pml + params = 28 <= 30 < 31).
// Meta per lane (8 int32 words at `meta[8 + lane * 8]`):
//   [0]=q_row_off, [1]=n_q, [2]=kv_hist_len, [3]=n_new_kv, [4]=blk_row_off, [5]=ktop, [6]=blk_size, [7]=anc_mask_packed
// Grid: (n_splits, hq, total_q_rows), TG: (32, 1, 1).
struct SparseTreeDecodeBatchCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t Loader;
        constexpr int B_CAP_TREE = Loader::kMaxTreeLanes;
        static_assert(B_CAP_TREE == 10, "SparseTreeDecodeBatchCore must enforce B_CAP_TREE == 10 (<= 30 Metal buffers)");

        const uint sp = qs_tgid3.x;
        const uint hq = qs_tgid3.y;
        const uint global_q = qs_tgid3.z;
        const uint lane = QS_HW_LANE_ID();

        const device int* meta = reinterpret_cast<const device int*>(b.qs__op_meta);
        const uint b_cnt = uint(meta[0]);
        const uint n_splits = uint(meta[1]);
        const uint hq_cnt = uint(meta[2]);
        const uint hkv_cnt = uint(meta[3]);
        const uint d_head = uint(meta[4]);
        const uint total_q = uint(meta[5]);
        const float scale_val = as_type<float>(uint(meta[6]));
        if (sp >= n_splits || hq >= hq_cnt || global_q >= total_q || b_cnt > uint(B_CAP_TREE)) return;

        // Locate owning lane `li` and local query index `lq`.
        uint li = 0u;
        uint lq = 0u;
        bool found = false;
        for (uint bi = 0u; bi < b_cnt; ++bi) {
            const uint q_off = uint(meta[8u + bi * 8u + 0u]);
            const uint n_q = uint(meta[8u + bi * 8u + 1u]);
            if (global_q >= q_off && global_q < q_off + n_q) {
                li = bi;
                lq = global_q - q_off;
                found = true;
                break;
            }
        }
        if (!found) return;

        const uint kv_hist = uint(meta[8u + li * 8u + 2u]);
        const uint n_new = uint(meta[8u + li * 8u + 3u]);
        const uint blk_off = uint(meta[8u + li * 8u + 4u]);
        const uint ktop = uint(meta[8u + li * 8u + 5u]);
        const uint blk_size = uint(meta[8u + li * 8u + 6u]);
        const uint anc_bits = uint(meta[8u + li * 8u + 7u]);

        const device bfloat* tk = reinterpret_cast<const device bfloat*>(b.qs__op_tk0);
        const device bfloat* tv = reinterpret_cast<const device bfloat*>(b.qs__op_tv0);
        switch (li) {
            case 0u: tk = reinterpret_cast<const device bfloat*>(b.qs__op_tk0); tv = reinterpret_cast<const device bfloat*>(b.qs__op_tv0); break;
            case 1u: tk = reinterpret_cast<const device bfloat*>(b.qs__op_tk1); tv = reinterpret_cast<const device bfloat*>(b.qs__op_tv1); break;
            case 2u: tk = reinterpret_cast<const device bfloat*>(b.qs__op_tk2); tv = reinterpret_cast<const device bfloat*>(b.qs__op_tv2); break;
            case 3u: tk = reinterpret_cast<const device bfloat*>(b.qs__op_tk3); tv = reinterpret_cast<const device bfloat*>(b.qs__op_tv3); break;
            case 4u: tk = reinterpret_cast<const device bfloat*>(b.qs__op_tk4); tv = reinterpret_cast<const device bfloat*>(b.qs__op_tv4); break;
            case 5u: tk = reinterpret_cast<const device bfloat*>(b.qs__op_tk5); tv = reinterpret_cast<const device bfloat*>(b.qs__op_tv5); break;
            case 6u: tk = reinterpret_cast<const device bfloat*>(b.qs__op_tk6); tv = reinterpret_cast<const device bfloat*>(b.qs__op_tv6); break;
            case 7u: tk = reinterpret_cast<const device bfloat*>(b.qs__op_tk7); tv = reinterpret_cast<const device bfloat*>(b.qs__op_tv7); break;
            case 8u: tk = reinterpret_cast<const device bfloat*>(b.qs__op_tk8); tv = reinterpret_cast<const device bfloat*>(b.qs__op_tv8); break;
            default: tk = reinterpret_cast<const device bfloat*>(b.qs__op_tk9); tv = reinterpret_cast<const device bfloat*>(b.qs__op_tv9); break;
        }

        const uint gqa = hq_cnt / hkv_cnt;
        const uint hk = hq / gqa;
        const uint d_per_lane = d_head / 32u;

        const device bfloat* Q = reinterpret_cast<const device bfloat*>(b.qs__op_q);
        const device bfloat* NK = reinterpret_cast<const device bfloat*>(b.qs__op_nk);
        const device bfloat* NV = reinterpret_cast<const device bfloat*>(b.qs__op_nv);
        const device int* blk_ids = reinterpret_cast<const device int*>(b.qs__op_blk);
        device float* pacc = reinterpret_cast<device float*>(b.qs__op_pacc);
        device float* pml = reinterpret_cast<device float*>(b.qs__op_pml);

        float q_reg[8];
        float o_reg[8];
        const size_t q_row = (size_t(hq) * size_t(total_q) + size_t(global_q)) * size_t(d_head) + size_t(lane) * size_t(d_per_lane);
        for (uint i = 0u; i < d_per_lane; ++i) {
            q_reg[i] = float(Q[q_row + i]);
            o_reg[i] = 0.0f;
        }
        float m = -INFINITY;
        float l = 0.0f;

        auto attend_ptr = [&](const device bfloat* kp, const device bfloat* vp) __attribute__((always_inline)) {
            float dot = 0.0f;
            for (uint i = 0u; i < d_per_lane; ++i) dot = metal::fma(q_reg[i], float(kp[i]), dot);
            dot = metal::simd_sum(dot) * scale_val;
            const float nm = metal::max(m, dot);
            const float e1 = (m == -INFINITY) ? 0.0f : metal::exp(m - nm);
            const float e2 = metal::exp(dot - nm);
            l = l * e1 + e2;
            for (uint i = 0u; i < d_per_lane; ++i) o_reg[i] = o_reg[i] * e1 + e2 * float(vp[i]);
            m = nm;
        };

        const size_t hist_head_base = size_t(hk) * size_t(kv_hist) * size_t(d_head);
        if (ktop == 0u) {
            // Dense history mode split across `n_splits`.
            const uint k_per_sp = (kv_hist + n_splits - 1u) / n_splits;
            const uint kb = sp * k_per_sp;
            const uint ke = metal::min(kb + k_per_sp, kv_hist);
            for (uint kpos = kb; kpos < ke; ++kpos) {
                const size_t off = hist_head_base + size_t(kpos) * size_t(d_head) + size_t(lane) * size_t(d_per_lane);
                attend_ptr(tk + off, tv + off);
            }
        } else {
            const uint b_per_sp = (ktop + n_splits - 1u) / n_splits;
            const uint bb = sp * b_per_sp;
            const uint be = metal::min(bb + b_per_sp, ktop);
            for (uint bi = bb; bi < be; ++bi) {
                const int bid = blk_ids[size_t(blk_off + lq * ktop + bi)];
                if (bid < 0) continue;
                const uint kb = uint(bid) * blk_size;
                const uint ke = metal::min(kb + blk_size, kv_hist);
                for (uint kpos = kb; kpos < ke; ++kpos) {
                    const size_t off = hist_head_base + size_t(kpos) * size_t(d_head) + size_t(lane) * size_t(d_per_lane);
                    attend_ptr(tk + off, tv + off);
                }
            }
        }

        // Last split attends newly appended tree/window tokens permitted by causal/tree ancestor mask.
        if (sp == n_splits - 1u && n_new > 0u) {
            const uint q_off = uint(meta[8u + li * 8u + 0u]);
            const size_t new_head_base = size_t(hk) * size_t(total_q) * size_t(d_head);
            for (uint j = 0u; j < n_new; ++j) {
                const bool visible = (anc_bits == 0u) ? (j <= lq) : (((anc_bits >> (lq * 4u + j)) & 1u) != 0u);
                if (!visible) continue;
                const size_t off = new_head_base + size_t(q_off + j) * size_t(d_head) + size_t(lane) * size_t(d_per_lane);
                attend_ptr(NK + off, NV + off);
            }
        }

        const size_t prow = (size_t(global_q) * size_t(hq_cnt) + size_t(hq)) * size_t(n_splits) + size_t(sp);
        for (uint i = 0u; i < d_per_lane; ++i) {
            pacc[prow * size_t(d_head) + size_t(lane) * size_t(d_per_lane) + i] = o_reg[i];
        }
        if (lane == 0u) {
            pml[prow * 2u + 0u] = m;
            pml[prow * 2u + 1u] = l;
        }
        (void)p;
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_ATTN_QSA_BF16_QKH_HPP
