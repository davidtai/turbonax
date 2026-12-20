// SPDX-License-Identifier: Apache-2.0
// Precision-independent DeepSeek Sparse Attention (DSA) index projection scorer and
// deterministic radix top-K selector cores:
//   - `DsaIndexScoreCore`: computes `scores[l, n] = sum_{h=0..ih-1} max(0, dot(q_idx[l, h], k_idx[n])) * (w_head[l, h] * wscale)`
//     with causal key visibility mask (`seen = (p0 + l + 1) / ratio - key0`; `scores[l, n] = -INFINITY` for `n >= seen`).
//   - `DsaIndexTopKCore`: deterministic 4-pass 8-bit MSB radix top-K selector (highest scores selected;
//     smallest key index wins ties; `-1` sentinel for invalid / `-INFINITY` slots).

#ifndef QS_DS41_SHARED_DSA_INDEX_QKH_HPP
#define QS_DS41_SHARED_DSA_INDEX_QKH_HPP

namespace qs_hooks {

struct DsaIndexScoreLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_q_idx[ctx.col_idx];
    }
};

struct DsaIndexScoreStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_scores[ctx.col_idx] = v;
        return v;
    }
};

struct DsaIndexTopKLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_scores[ctx.col_idx];
    }
};

struct DsaIndexTopKStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(qs_i32 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_topk_ids[ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

#if defined(__METAL_VERSION__)
namespace qs_ds41_dsa_detail {

inline uint float_to_order_u32(float x) {
    if (metal::isnan(x)) return 0u;
    const uint u = as_type<uint>(x);
    return ((u & 0x80000000u) != 0u) ? (~u) : (u ^ 0x80000000u);
}

} // namespace qs_ds41_dsa_detail
#endif

namespace qs_cores {

// DeepSeek Sparse Attention weighted ReLU index projection scorer.
// Inputs: `q_idx [l_rows, ih, ihd]` (bf16), `k_idx [nb, ihd]` (bf16), `w_head [l_rows, ih]` (f32).
// Output: `scores [l_rows, nb]` (f32).
// Grid: (ceil(nb / 4), l_rows, 1), TG: (128, 1, 1) — 4 simdgroups, 1 key per simdgroup.
struct DsaIndexScoreCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        const uint n = qs_tgid3.x * 4u + sg;
        const uint l = qs_tgid3.y;

        const uint l_rows = p.qs__op_l_rows;
        const uint nb = p.qs__op_nb;
        const uint ih = p.qs__op_ih;
        const uint ihd = p.qs__op_ihd;
        const uint p0 = p.qs__op_p0;
        const uint ratio = p.qs__op_ratio;
        const uint key0 = p.qs__op_key0;
        const float wscale = p.qs__op_wscale;
        if (l >= l_rows || n >= nb || ih == 0u || ihd == 0u) return;

        device float* scores = reinterpret_cast<device float*>(b.qs__op_scores);
        if (ratio > 0u) {
            const int seen = int((p0 + l + 1u) / ratio) - int(key0);
            if (int(n) >= seen) {
                if (lane == 0u) scores[size_t(l) * size_t(nb) + size_t(n)] = -INFINITY;
                return;
            }
        }

        const device bfloat* q_idx = reinterpret_cast<const device bfloat*>(b.qs__op_q_idx);
        const device bfloat* k_idx = reinterpret_cast<const device bfloat*>(b.qs__op_k_idx);
        const device float* w_head = reinterpret_cast<const device float*>(b.qs__op_w_head);

        const size_t k_row = size_t(n) * size_t(ihd);
        const size_t q_base = size_t(l) * size_t(ih) * size_t(ihd);
        const size_t w_base = size_t(l) * size_t(ih);

        float total = 0.0f;
        for (uint h = 0u; h < ih; ++h) {
            const size_t q_row = q_base + size_t(h) * size_t(ihd);
            float dot = 0.0f;
            for (uint d = lane; d < ihd; d += 32u) {
                dot = metal::fma(float(q_idx[q_row + d]), float(k_idx[k_row + d]), dot);
            }
            dot = metal::simd_sum(dot);
            const float wh = w_head[w_base + h] * wscale;
            total = metal::fma(metal::max(dot, 0.0f), wh, total);
        }

        if (lane == 0u) {
            scores[size_t(l) * size_t(nb) + size_t(n)] = total;
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

// Deterministic 4-pass 8-bit MSB radix top-K selector for DSA index scores.
// Inputs: `scores [l_rows, nb]` (f32).
// Output: `topk_ids [l_rows, ktop]` (i32; smallest index wins ties, `-1` for invalid slots).
// Grid: (l_rows, 1, 1), TG: (256, 1, 1) — 8 simdgroups per query row.
struct DsaIndexTopKCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        constexpr uint NSIMD = 8u;
        constexpr uint TGN = NSIMD * 32u;

        const uint row = qs_tgid3.x;
        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        const uint tid = sg * 32u + lane;

        const uint l_rows = p.qs__op_l_rows;
        const uint nb = p.qs__op_nb;
        const uint ktop = p.qs__op_ktop;
        if (row >= l_rows || ktop == 0u) return;

        const device float* sc = reinterpret_cast<const device float*>(b.qs__op_scores) + size_t(row) * size_t(nb);
        device int* outp = reinterpret_cast<device int*>(b.qs__op_topk_ids) + size_t(row) * size_t(ktop);

        threadgroup atomic_uint* hist = reinterpret_cast<threadgroup atomic_uint*>(smem);
        threadgroup uint* sg_sums = reinterpret_cast<threadgroup uint*>(smem + 1024u);
        threadgroup uint* sg_eq = reinterpret_cast<threadgroup uint*>(smem + 1056u);
        threadgroup uint* shared_scalars = reinterpret_cast<threadgroup uint*>(smem + 1088u);

        uint valid_local = 0u;
        for (uint i = tid; i < nb; i += TGN) {
            if (sc[i] > -INFINITY) valid_local += 1u;
        }
        const uint wv = metal::simd_sum(valid_local);
        if (lane == 0u) sg_sums[sg] = wv;
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        uint total_valid = 0u;
        for (uint i = 0u; i < NSIMD; ++i) total_valid += sg_sums[i];

        if (total_valid <= ktop) {
            uint run_cnt = 0u;
            for (uint base = 0u; base < nb; base += TGN) {
                const uint i = base + tid;
                const uint ok = (i < nb && sc[i] > -INFINITY) ? 1u : 0u;
                const uint pg = metal::simd_prefix_exclusive_sum(ok);
                const uint sgg = metal::simd_sum(ok);
                if (lane == 0u) sg_sums[sg] = sgg;
                threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                const uint a = (lane < NSIMD) ? sg_sums[lane] : 0u;
                const uint pa = metal::simd_prefix_exclusive_sum(a);
                const uint off_g = metal::simd_shuffle(pa, ushort(sg));
                const uint tot_g = metal::simd_sum(a);
                if (ok != 0u && (run_cnt + off_g + pg) < ktop) {
                    outp[run_cnt + off_g + pg] = int(i);
                }
                run_cnt += tot_g;
                threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            }
            for (uint i = run_cnt + tid; i < ktop; i += TGN) outp[i] = -1;
            return;
        }

        uint prefix = 0u;
        uint prefix_mask = 0u;
        uint rem = ktop;
        for (uint lv = 0u; lv < 4u; ++lv) {
            const uint shift = 24u - lv * 8u;
            atomic_store_explicit(&hist[tid], 0u, metal::memory_order_relaxed);
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            for (uint i = tid; i < nb; i += TGN) {
                const float v = sc[i];
                if (v <= -INFINITY) continue;
                const uint key = qs_ds41_dsa_detail::float_to_order_u32(v);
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
            if (i < nb && sc[i] > -INFINITY) {
                const uint key = qs_ds41_dsa_detail::float_to_order_u32(sc[i]);
                if (key > thresh) is_gt = 1u;
                else if (key == thresh) is_eq = 1u;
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
                if (pos < ktop) outp[pos] = int(i);
            } else if (is_eq != 0u && eq_rank < need_eq) {
                const uint pos = (ktop - need_eq) + eq_rank;
                if (pos < ktop) outp[pos] = int(i);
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

} // namespace qs_cores

#endif // QS_DS41_SHARED_DSA_INDEX_QKH_HPP
