// SPDX-License-Identifier: Apache-2.0
// TurboNAX 1.x hand-written Metal 4.0 QSA Block Score + Deterministic Radix TopK baseline.
// Extracted/adapted from `v1-mlx-shim:src/attention/qsa.metal` (`QSA_KERNEL == 1/18` block score
// + `QSA_KERNEL == 2` 4-pass 8-bit MSD radix TopK selector) and `qsa_score_header.metal`.
// Adapted only in its `kernel void` signature and buffer bindings for Quicksilver launch.
// Zero MLX dependencies.

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_atomic>

using namespace metal;

struct V1QsaScoreParams {
    uint nb;
    uint s_len;
    uint h_idx;
    uint blk_size;
    uint q_offset;
    uint is_causal;
};

struct V1QsaTopKParams {
    uint n_rows;
    uint nb;
    uint ktop;
};

inline uint v1_float_to_order_u32(float x) {
    if (metal::isnan(x)) return 0u;
    const uint u = as_type<uint>(x);
    return ((u & 0x80000000u) != 0u) ? (~u) : (u ^ 0x80000000u);
}

// 1. Hand-written QSA BF16 block scorer (`D = 128`, arbitrary `h_idx`, optional causal mask).
// Grid: (ceil(nb / 4), s_len, 1), TG: (128, 1, 1) — 4 simdgroups, 1 block per simdgroup.
kernel void v1_qsa_score_bf16(
    const device bfloat* q_idx [[buffer(0)]],
    const device bfloat* k_pool [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant V1QsaScoreParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint D = 128u;
    const uint blk = tgid.x * 4u + sg;
    const uint s = tgid.y;
    if (blk >= p.nb || s >= p.s_len) return;

    const uint q_pos = p.q_offset + s;
    if (p.is_causal != 0u && (blk * p.blk_size + p.blk_size - 1u) > q_pos) {
        if (lane == 0u) scores[size_t(s) * size_t(p.nb) + size_t(blk)] = -INFINITY;
        return;
    }

    const device bfloat* kp = k_pool + size_t(blk) * size_t(D) + size_t(lane) * 4u;
    const vec<bfloat, 4> kv = *reinterpret_cast<const device vec<bfloat, 4>*>(kp);
    const float4 kf = float4(float(kv[0]), float(kv[1]), float(kv[2]), float(kv[3]));

    float total = 0.0f;
    for (uint h = 0u; h < p.h_idx; ++h) {
        const device bfloat* qp = q_idx + (size_t(h) * size_t(p.s_len) + size_t(s)) * size_t(D) + size_t(lane) * 4u;
        const vec<bfloat, 4> qv = *reinterpret_cast<const device vec<bfloat, 4>*>(qp);
        float dot = float(qv[0]) * kf.x + float(qv[1]) * kf.y +
                    float(qv[2]) * kf.z + float(qv[3]) * kf.w;
        dot = metal::simd_sum(dot);
        total += metal::max(0.0f, dot);
    }
    if (lane == 0u) {
        scores[size_t(s) * size_t(p.nb) + size_t(blk)] = total;
    }
}

// 2. Hand-written deterministic 4-pass 8-bit MSD radix TopK selector (lowest-index-wins ties, -1 sentinel).
// Grid: (n_rows, 1, 1), TG: (256, 1, 1).
kernel void v1_qsa_select_topk(
    const device float* scores [[buffer(0)]],
    device int* ids [[buffer(1)]],
    constant V1QsaTopKParams& p [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint TGN = 256u;
    constexpr uint NSIMD = 8u;

    const uint row = tgid.x;
    const uint tid = sg * 32u + lane;
    if (row >= p.n_rows) return;

    const device float* sc = scores + size_t(row) * size_t(p.nb);
    device int* outp = ids + size_t(row) * size_t(p.ktop);

    // Metal 4.0: threadgroup arrays declared directly inside `kernel void`.
    threadgroup atomic_uint hist[256];
    threadgroup uint sg_sums[NSIMD];
    threadgroup uint sg_eq[NSIMD];
    threadgroup uint shared_scalars[2];

    uint valid_local = 0u;
    for (uint i = tid; i < p.nb; i += TGN) {
        if (sc[i] > -INFINITY) valid_local += 1u;
    }
    const uint wv = metal::simd_sum(valid_local);
    if (lane == 0u) sg_sums[sg] = wv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint total_valid = 0u;
    for (uint i = 0u; i < NSIMD; ++i) total_valid += sg_sums[i];

    if (total_valid <= p.ktop) {
        uint run_cnt = 0u;
        for (uint base = 0u; base < p.nb; base += TGN) {
            const uint i = base + tid;
            const uint ok = (i < p.nb && sc[i] > -INFINITY) ? 1u : 0u;
            const uint pg = metal::simd_prefix_exclusive_sum(ok);
            const uint sgg = metal::simd_sum(ok);
            if (lane == 0u) sg_sums[sg] = sgg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint a = (lane < NSIMD) ? sg_sums[lane] : 0u;
            const uint pa = metal::simd_prefix_exclusive_sum(a);
            const uint off_g = metal::simd_shuffle(pa, ushort(sg));
            const uint tot_g = metal::simd_sum(a);
            if (ok != 0u && (run_cnt + off_g + pg) < p.ktop) {
                outp[run_cnt + off_g + pg] = int(i);
            }
            run_cnt += tot_g;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint i = run_cnt + tid; i < p.ktop; i += TGN) outp[i] = -1;
        return;
    }

    uint prefix = 0u;
    uint prefix_mask = 0u;
    uint rem = p.ktop;
    for (uint lv = 0u; lv < 4u; ++lv) {
        const uint shift = 24u - lv * 8u;
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < p.nb; i += TGN) {
            const float v = sc[i];
            if (v <= -INFINITY) continue;
            const uint key = v1_float_to_order_u32(v);
            if ((key & prefix_mask) == prefix) {
                const uint bucket = (key >> shift) & 0xFFu;
                atomic_fetch_add_explicit(&hist[bucket], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint acc = 0u;
            uint chosen = 0u;
            for (int bkt = 255; bkt >= 0; --bkt) {
                const uint cnt = atomic_load_explicit(&hist[bkt], memory_order_relaxed);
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
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = shared_scalars[0];
        rem = shared_scalars[1];
        prefix_mask |= (0xFFu << shift);
    }

    const uint thresh = shared_scalars[0];
    const uint need_eq = shared_scalars[1];
    uint run_gt = 0u;
    uint run_eq = 0u;
    for (uint base = 0u; base < p.nb; base += TGN) {
        const uint i = base + tid;
        uint is_gt = 0u;
        uint is_eq = 0u;
        if (i < p.nb && sc[i] > -INFINITY) {
            const uint key = v1_float_to_order_u32(sc[i]);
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
        threadgroup_barrier(mem_flags::mem_threadgroup);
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
            if (pos < p.ktop) outp[pos] = int(i);
        } else if (is_eq != 0u && eq_rank < need_eq) {
            const uint pos = (p.ktop - need_eq) + eq_rank;
            if (pos < p.ktop) outp[pos] = int(i);
        }
        run_gt += tot_gt;
        run_eq += tot_eq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
