// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 oQ4e Dense Full-Attention Decode Cores & Hooks (`groups/qsa`):
//   1. `AttnOq4ePrepQkCore`: fused Q/K RMSNorm (F32 `1+w` scale, exact `rms_single_row` reduction)
//      + MRoPE (ROT=64) + direct persistent KV-cache K/V append + exact BF16 sigmoid(gate).
//      Replaces 9 dispatches and 4 barriers in 1 launch (grid `(QH+KH, rows, 1)`, tg `(64, 1, 1)`).
//   2. `AttnOq4eDenseSdpaChainsCore` (swappable `Plan1` / `Plan2` hooks):
//      4-key register-prefetched online-softmax key chains matching stock MLX `sdpa_vector`
//      (Plan 1: `< 1024` keys, 32 chains, `HPT=2, SG=4`, coalesced `float4` `outs` layout
//      `[row * HQ + head, chain=32, D=256]`; Plan 2: `1024..16383` keys, 128 partitions).
//   3. `AttnOq4eDenseSdpaCombineCore` (swappable `Plan1` / `Plan2` hooks):
//      Exact `sdpa_vector` / `sdpa_vector_2pass_2` closing reduction split 4-way along `D = 256`
//      (`Grid = (16, 4, rows)` = `64 * rows` TGs, `TG = 256` = 8 SGs, `64` D-elements/TG,
//      `8192 B` zero-bank-conflict SMEM, 1 barrier) fused with BF16 `* gate_sig` directly into
//      `[rows, HQ * D]`, eliminating BHSD->MHD transpose and separate gate multiply.
//
// Zero C arrays / zero LLVM AIR stack allocas: all registers are scalar/vector SSA values.

#ifndef QS_QSA_OQ4E_ATTN_DECODE_CORE_QKH_HPP
#define QS_QSA_OQ4E_ATTN_DECODE_CORE_QKH_HPP

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#endif

namespace qs_hooks {

// ── Core 1: Fused Prep Q/K + KV-Append + Gate Sigmoid ───────────────────────

struct AttnOq4ePrepQkLoader {
    QS_STATIC_CONSTEXPR int kQh = 16;
    QS_STATIC_CONSTEXPR int kKh = 2;
    QS_STATIC_CONSTEXPR int kD = 256;
    QS_STATIC_CONSTEXPR int kRot = 64;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_q_proj[ctx.col_idx];
    }
};

struct AttnOq4ePrepQkStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return qs_f32_to_bf16(v);
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct AttnOq4ePrepQkCore {
#if defined(__METAL_VERSION__)
    static QS_DEVICE QS_FORCEINLINE bfloat sigmoid_mlx_bf16(bfloat gv) {
        const bfloat ax = bfloat(metal::fabs(float(gv)));
        const bfloat ex = bfloat(metal::precise::exp(float(ax)));
        const bfloat den = bfloat(1.0f + float(ex));
        const bfloat y = bfloat(1.0f / float(den));
        return (float(gv) < 0.0f) ? y : bfloat(1.0f - float(y));
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) qs_smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        constexpr int kQh = Binding::in_t::kQh;
        constexpr int kKh = Binding::in_t::kKh;
        constexpr int kD = Binding::in_t::kD;
        constexpr int kRot = Binding::in_t::kRot;
        constexpr int SIMD_SIZE = 32;
        constexpr int N_READS = 4;
        const uint simd_lane_id = QS_HW_LANE_ID();
        const uint simd_group_id = QS_HW_WARP_ID();
        const uint lid = simd_group_id * 32u + simd_lane_id;
        const int h = int(QS_BLOCK_IDX_X());
        const int t = int(QS_BLOCK_IDX_Y());
        const int q_len = int(p.qs__op_q_len);
        const int kv_pos = int(p.qs__op_kv_pos);
        const int kv_max_seq = int(p.qs__op_kv_max_seq);
        const float eps = p.qs__op_eps;
        const bool is_q = (h < kQh);

        threadgroup float* local_inv_mean = reinterpret_cast<threadgroup float*>(qs_smem);
        threadgroup float* local_sums = local_inv_mean + 4;
        threadgroup bfloat* normed = reinterpret_cast<threadgroup bfloat*>(local_sums + SIMD_SIZE);

        const device bfloat* q_proj = reinterpret_cast<const device bfloat*>(b.qs__op_q_proj);
        const device bfloat* k_proj = reinterpret_cast<const device bfloat*>(b.qs__op_k_proj);
        const device bfloat* v_proj = reinterpret_cast<const device bfloat*>(b.qs__op_v_proj);
        const device float* q_scale = reinterpret_cast<const device float*>(b.qs__op_q_scale);
        const device float* k_scale = reinterpret_cast<const device float*>(b.qs__op_k_scale);
        const device float* inv_freq = reinterpret_cast<const device float*>(b.qs__op_inv_freq);

        device bfloat* queries = reinterpret_cast<device bfloat*>(b.qs__op_queries);
        device bfloat* kv_k_cache = reinterpret_cast<device bfloat*>(b.qs__op_kv_k_cache);
        device bfloat* kv_v_cache = reinterpret_cast<device bfloat*>(b.qs__op_kv_v_cache);
        device bfloat* gate_sig = reinterpret_cast<device bfloat*>(b.qs__op_gate_sig);

        const device bfloat* x = is_q
            ? (q_proj + size_t(t) * size_t(kQh * 2 * kD) + size_t(h) * size_t(2 * kD))
            : (k_proj + size_t(t) * size_t(kKh * kD) + size_t(h - kQh) * size_t(kD));
        const device float* w = is_q ? q_scale : k_scale;

        const device bfloat* x_lane = x + lid * N_READS;
        const device float* w_lane = w + lid * N_READS;
        const float tx0 = float(x_lane[0]);
        const float tx1 = float(x_lane[1]);
        const float tx2 = float(x_lane[2]);
        const float tx3 = float(x_lane[3]);
        float acc = 0.0f;
        acc += tx0 * tx0;
        acc += tx1 * tx1;
        acc += tx2 * tx2;
        acc += tx3 * tx3;
        acc = metal::simd_sum(acc);
        if (simd_group_id == 0u) {
            local_sums[simd_lane_id] = 0.0f;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (simd_lane_id == 0u) {
            local_sums[simd_group_id] = acc;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (simd_group_id == 0u) {
            acc = metal::simd_sum(local_sums[simd_lane_id]);
            if (simd_lane_id == 0u) {
                local_inv_mean[0] = metal::precise::rsqrt(acc / float(kD) + eps);
            }
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const float inv_mean = local_inv_mean[0];
        normed[lid * N_READS + 0u] = bfloat(w_lane[0] * float(tx0 * inv_mean));
        normed[lid * N_READS + 1u] = bfloat(w_lane[1] * float(tx1 * inv_mean));
        normed[lid * N_READS + 2u] = bfloat(w_lane[2] * float(tx2 * inv_mean));
        normed[lid * N_READS + 3u] = bfloat(w_lane[3] * float(tx3 * inv_mean));
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        constexpr int half_dim = kRot / 2;
        const float pos = float(kv_pos + t);
        device bfloat* x_out = is_q
            ? (queries + (size_t(h) * size_t(q_len) + size_t(t)) * size_t(kD))
            : (kv_k_cache + (size_t(h - kQh) * size_t(kv_max_seq) + size_t(kv_pos + t)) * size_t(kD));

        for (int slot = int(lid); slot < half_dim + kD - kRot; slot += 64) {
            if (slot >= half_dim) {
                const int pass_d = kRot + slot - half_dim;
                x_out[pass_d] = normed[pass_d];
                continue;
            }
            const int d = slot;
            const int pair_d = d + half_dim;
            const float angle = pos * inv_freq[d];
            const float c = metal::cos(angle);
            const float s = metal::sin(angle);
            const float xv = float(normed[d]);
            const float xp = float(normed[pair_d]);
            x_out[d] = bfloat(xv * c - xp * s);
            x_out[pair_d] = bfloat(xp * c + xv * s);
        }

        if (is_q) {
            const device bfloat* g_in = q_proj + size_t(t) * size_t(kQh * 2 * kD) +
                size_t(h) * size_t(2 * kD) + size_t(kD) + lid * N_READS;
            device bfloat* g_out = gate_sig + (size_t(t) * size_t(kQh) + size_t(h)) * size_t(kD) + lid * N_READS;
            g_out[0] = sigmoid_mlx_bf16(g_in[0]);
            g_out[1] = sigmoid_mlx_bf16(g_in[1]);
            g_out[2] = sigmoid_mlx_bf16(g_in[2]);
            g_out[3] = sigmoid_mlx_bf16(g_in[3]);
        } else {
            const int kv_h = h - kQh;
            const device bfloat* v_in = v_proj + (size_t(t) * size_t(kKh) + size_t(kv_h)) * size_t(kD) + lid * N_READS;
            device bfloat* v_out = kv_v_cache + (size_t(kv_h) * size_t(kv_max_seq) + size_t(kv_pos + t)) * size_t(kD) + lid * N_READS;
            v_out[0] = v_in[0];
            v_out[1] = v_in[1];
            v_out[2] = v_in[2];
            v_out[3] = v_in[3];
        }
#else
        (void)b;
        (void)p;
        (void)qs_smem;
#endif
    }
};

} // namespace qs_cores

namespace qs_hooks {

// ── Core 2: Dense SDPA Chains (Plan 1 & Plan 2 hooks) ───────────────────────

struct AttnDenseSdpaPlan1ChainsHook {
    QS_STATIC_CONSTEXPR int kPlan = 1;
    QS_STATIC_CONSTEXPR int kD = 256;
    QS_STATIC_CONSTEXPR int kGqa = 8;
    QS_STATIC_CONSTEXPR int kHpt = 2;
    QS_STATIC_CONSTEXPR int kSg = 4;
    QS_STATIC_CONSTEXPR int kStride = 32;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_queries[ctx.col_idx];
    }
};

struct AttnDenseSdpaPlan2ChainsHook {
    QS_STATIC_CONSTEXPR int kPlan = 2;
    QS_STATIC_CONSTEXPR int kD = 256;
    QS_STATIC_CONSTEXPR int kGqa = 8;
    QS_STATIC_CONSTEXPR int kHpt = 1;
    QS_STATIC_CONSTEXPR int kSg = 8;
    QS_STATIC_CONSTEXPR int kStride = 128;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_queries[ctx.col_idx];
    }
};

struct AttnDenseSdpaPlan1ChainsStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }
};

struct AttnDenseSdpaPlan2ChainsStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return qs_f32_to_bf16(v);
    }
};

struct AttnOq4eGateMulLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_attn_out[ctx.col_idx];
    }
};

struct AttnOq4eGateMulStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return qs_f32_to_bf16(v);
    }
};

} // namespace qs_hooks

namespace qs_cores {

#if defined(__METAL_VERSION__)
struct QsSdpaF8 {
    float4 lo, hi;
};

struct QsSdpaBf8 {
    bfloat4 lo, hi;
};
#endif

struct AttnOq4eDenseSdpaChainsCore {
#if defined(__METAL_VERSION__)
    static QS_DEVICE QS_FORCEINLINE QsSdpaBf8 load_bf8(const device bfloat* p) {
        QsSdpaBf8 r;
        r.lo = bfloat4(p[0], p[1], p[2], p[3]);
        r.hi = bfloat4(p[4], p[5], p[6], p[7]);
        return r;
    }

    static QS_DEVICE QS_FORCEINLINE QsSdpaF8 load_q8(const device bfloat* qp, float sc) {
        QsSdpaF8 r;
        r.lo = float4(sc * float(qp[0]), sc * float(qp[1]), sc * float(qp[2]), sc * float(qp[3]));
        r.hi = float4(sc * float(qp[4]), sc * float(qp[5]), sc * float(qp[6]), sc * float(qp[7]));
        return r;
    }

    static QS_DEVICE QS_FORCEINLINE QsSdpaF8 zero_f8() {
        QsSdpaF8 r;
        r.lo = float4(0.0f);
        r.hi = float4(0.0f);
        return r;
    }

    template <int kStride>
    static QS_DEVICE QS_FORCEINLINE void load_kv_slot(
        const device bfloat* kp,
        const device bfloat* vp,
        int first,
        int idx,
        int n_keys,
        size_t kv_step,
        thread QsSdpaBf8& ks,
        thread QsSdpaBf8& vs
    ) {
        if (idx < n_keys) {
            const size_t step = size_t(uint(idx - first) / uint(kStride)) * kv_step;
            ks = load_bf8(kp + step);
            vs = load_bf8(vp + step);
        }
    }

    template <int kStride>
    static QS_DEVICE QS_FORCEINLINE void load_k_slot(
        const device bfloat* kp,
        int first,
        int idx,
        int n_keys,
        size_t kv_step,
        thread QsSdpaBf8& ks
    ) {
        if (idx < n_keys) {
            ks = load_bf8(kp + size_t(uint(idx - first) / uint(kStride)) * kv_step);
        }
    }

    template <int kStride>
    static QS_DEVICE QS_FORCEINLINE void load_v_slot(
        const device bfloat* vp,
        int first,
        int idx,
        int n_keys,
        size_t kv_step,
        thread QsSdpaBf8& vs
    ) {
        if (idx < n_keys) {
            vs = load_bf8(vp + size_t(uint(idx - first) / uint(kStride)) * kv_step);
        }
    }

    static QS_DEVICE QS_FORCEINLINE float dot_q_k(QsSdpaF8 q, QsSdpaBf8 k) {
        float sc = 0.0f;
        sc += q.lo.x * float(k.lo.x);
        sc += q.lo.y * float(k.lo.y);
        sc += q.lo.z * float(k.lo.z);
        sc += q.lo.w * float(k.lo.w);
        sc += q.hi.x * float(k.hi.x);
        sc += q.hi.y * float(k.hi.y);
        sc += q.hi.z * float(k.hi.z);
        sc += q.hi.w * float(k.hi.w);
        return metal::simd_sum(sc);
    }

    static QS_DEVICE QS_FORCEINLINE void update_one(
        float score,
        QsSdpaBf8 vs,
        thread float& max_s,
        thread float& sum_e,
        thread QsSdpaF8& o
    ) {
        const float new_max = metal::max(max_s, score);
        const float factor = metal::fast::exp(max_s - new_max);
        const float exp_score = metal::fast::exp(score - new_max);
        max_s = new_max;
        sum_e = sum_e * factor + exp_score;
        o.lo.x = o.lo.x * factor + exp_score * float(vs.lo.x);
        o.lo.y = o.lo.y * factor + exp_score * float(vs.lo.y);
        o.lo.z = o.lo.z * factor + exp_score * float(vs.lo.z);
        o.lo.w = o.lo.w * factor + exp_score * float(vs.lo.w);
        o.hi.x = o.hi.x * factor + exp_score * float(vs.hi.x);
        o.hi.y = o.hi.y * factor + exp_score * float(vs.hi.y);
        o.hi.z = o.hi.z * factor + exp_score * float(vs.hi.z);
        o.hi.w = o.hi.w * factor + exp_score * float(vs.hi.w);
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t Plan;
        constexpr int kPlan = Plan::kPlan;
        constexpr int kD = Plan::kD;
        constexpr int kGqa = Plan::kGqa;
        constexpr int kHpt = Plan::kHpt;
        constexpr int kStride = Plan::kStride;
        constexpr int kPt = kD / 32; // 8

        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        const int rows = int(p.qs__op_rows);
        const int n_keys_total = int(p.qs__op_n_keys);
        const int kv_max_seq = int(p.qs__op_kv_max_seq);
        const int h_total = int(p.qs__op_h_total);
        const float sc = p.qs__op_scale;

        int kv = 0;
        int row = 0;
        int first = 0;
        int head0 = 0;
        if constexpr (kPlan == 1) {
            const uint f = QS_BLOCK_IDX_X() * uint(Plan::kSg) + sg;
            first = int(f % uint(kStride));
            const int hg = int(f / uint(kStride));
            kv = int(QS_BLOCK_IDX_Y());
            row = int(QS_BLOCK_IDX_Z());
            head0 = kv * kGqa + hg * kHpt;
        } else {
            kv = int(QS_BLOCK_IDX_X());
            const uint gz = QS_BLOCK_IDX_Z();
            first = int(gz % uint(kStride));
            row = int(gz / uint(kStride));
            head0 = kv * kGqa + int(sg);
        }

        const int n_vis = n_keys_total - rows + row + 1;
        const int q_row = int(p.qs__op_q_row_off) + row;
        const int q_total_rows = int(p.qs__op_q_total_rows);
        const device bfloat* queries = reinterpret_cast<const device bfloat*>(b.qs__op_queries);
        const device bfloat* keys = reinterpret_cast<const device bfloat*>(b.qs__op_keys);
        const device bfloat* values = reinterpret_cast<const device bfloat*>(b.qs__op_values);

        const QsSdpaF8 q0 = load_q8(queries + (size_t(head0) * size_t(q_total_rows) + size_t(q_row)) * size_t(kD) + size_t(lane) * size_t(kPt), sc);
        QsSdpaF8 q1 = zero_f8();
        if constexpr (kHpt == 2) {
            q1 = load_q8(queries + (size_t(head0 + 1) * size_t(q_total_rows) + size_t(q_row)) * size_t(kD) + size_t(lane) * size_t(kPt), sc);
        }
        QsSdpaF8 o0 = zero_f8();
        QsSdpaF8 o1 = zero_f8();
        float max0 = -metal::numeric_limits<float>::max();
        float max1 = -metal::numeric_limits<float>::max();
        float sum0 = 0.0f;
        float sum1 = 0.0f;

        const size_t kv_head_stride = size_t(kv_max_seq) * size_t(kD);
        const size_t kv_step = size_t(kStride) * size_t(kD);
        const device bfloat* kp = keys + size_t(kv) * kv_head_stride + size_t(first) * size_t(kD) + size_t(lane) * size_t(kPt);
        const device bfloat* vp = values + size_t(kv) * kv_head_stride + size_t(first) * size_t(kD) + size_t(lane) * size_t(kPt);

        QsSdpaBf8 ks0, vs0, ks1, vs1, ks2, vs2, ks3, vs3;
        load_kv_slot<kStride>(kp, vp, first, first + 0 * kStride, n_vis, kv_step, ks0, vs0);
        load_kv_slot<kStride>(kp, vp, first, first + 1 * kStride, n_vis, kv_step, ks1, vs1);
        load_kv_slot<kStride>(kp, vp, first, first + 2 * kStride, n_vis, kv_step, ks2, vs2);
        load_kv_slot<kStride>(kp, vp, first, first + 3 * kStride, n_vis, kv_step, ks3, vs3);

        for (int i = first; i < n_vis; i += 4 * kStride) {
            float sc0_0 = dot_q_k(q0, ks0);
            float sc0_1 = 0.0f;
            if constexpr (kHpt == 2) sc0_1 = dot_q_k(q1, ks0);

            float sc1_0 = 0.0f, sc1_1 = 0.0f;
            if (i + 1 * kStride < n_vis) {
                sc1_0 = dot_q_k(q0, ks1);
                if constexpr (kHpt == 2) sc1_1 = dot_q_k(q1, ks1);
            }
            float sc2_0 = 0.0f, sc2_1 = 0.0f;
            if (i + 2 * kStride < n_vis) {
                sc2_0 = dot_q_k(q0, ks2);
                if constexpr (kHpt == 2) sc2_1 = dot_q_k(q1, ks2);
            }
            float sc3_0 = 0.0f, sc3_1 = 0.0f;
            if (i + 3 * kStride < n_vis) {
                sc3_0 = dot_q_k(q0, ks3);
                if constexpr (kHpt == 2) sc3_1 = dot_q_k(q1, ks3);
            }

            load_k_slot<kStride>(kp, first, i + 4 * kStride, n_vis, kv_step, ks0);
            load_k_slot<kStride>(kp, first, i + 5 * kStride, n_vis, kv_step, ks1);
            load_k_slot<kStride>(kp, first, i + 6 * kStride, n_vis, kv_step, ks2);
            load_k_slot<kStride>(kp, first, i + 7 * kStride, n_vis, kv_step, ks3);

            update_one(sc0_0, vs0, max0, sum0, o0);
            if constexpr (kHpt == 2) update_one(sc0_1, vs0, max1, sum1, o1);
            load_v_slot<kStride>(vp, first, i + 4 * kStride, n_vis, kv_step, vs0);
            if (i + 1 * kStride >= n_vis) break;

            update_one(sc1_0, vs1, max0, sum0, o0);
            if constexpr (kHpt == 2) update_one(sc1_1, vs1, max1, sum1, o1);
            load_v_slot<kStride>(vp, first, i + 5 * kStride, n_vis, kv_step, vs1);
            if (i + 2 * kStride >= n_vis) break;

            update_one(sc2_0, vs2, max0, sum0, o0);
            if constexpr (kHpt == 2) update_one(sc2_1, vs2, max1, sum1, o1);
            load_v_slot<kStride>(vp, first, i + 6 * kStride, n_vis, kv_step, vs2);
            if (i + 3 * kStride >= n_vis) break;

            update_one(sc3_0, vs3, max0, sum0, o0);
            if constexpr (kHpt == 2) update_one(sc3_1, vs3, max1, sum1, o1);
            load_v_slot<kStride>(vp, first, i + 7 * kStride, n_vis, kv_step, vs3);
        }

        device float* maxs = reinterpret_cast<device float*>(b.qs__op_maxs);
        device float* sums = reinterpret_cast<device float*>(b.qs__op_sums);
        if constexpr (kPlan == 1) {
            device float* outs = reinterpret_cast<device float*>(b.qs__op_outs);
            const size_t c0 = size_t(row * h_total + head0) * size_t(kStride) + size_t(first);
            if (lane == 0u) { maxs[c0] = max0; sums[c0] = sum0; }
            const uint l2 = lane << 1;
            device float4* outs4_0 = reinterpret_cast<device float4*>(outs + c0 * size_t(kD));
            outs4_0[l2 + 0u] = o0.lo;
            outs4_0[l2 + 1u] = o0.hi;
            if constexpr (kHpt == 2) {
                const size_t c1 = size_t(row * h_total + head0 + 1) * size_t(kStride) + size_t(first);
                if (lane == 0u) { maxs[c1] = max1; sums[c1] = sum1; }
                device float4* outs4_1 = reinterpret_cast<device float4*>(outs + c1 * size_t(kD));
                outs4_1[l2 + 0u] = o1.lo;
                outs4_1[l2 + 1u] = o1.hi;
            }
        } else {
            device bfloat* partials = reinterpret_cast<device bfloat*>(b.qs__op_partials);
            const size_t c = size_t(row * h_total + head0) * size_t(kStride) + size_t(first);
            if (lane == 0u) {
                sums[c] = sum0;
                maxs[c] = max0;
            }
            const size_t pb = c * size_t(kD) + size_t(lane) * size_t(kPt);
            partials[pb + 0u] = bfloat(o0.lo.x);
            partials[pb + 1u] = bfloat(o0.lo.y);
            partials[pb + 2u] = bfloat(o0.lo.z);
            partials[pb + 3u] = bfloat(o0.lo.w);
            partials[pb + 4u] = bfloat(o0.hi.x);
            partials[pb + 5u] = bfloat(o0.hi.y);
            partials[pb + 6u] = bfloat(o0.hi.z);
            partials[pb + 7u] = bfloat(o0.hi.w);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

namespace qs_hooks {

// ── Core 3: Dense SDPA Combine + Gate (Plan 1 & Plan 2 hooks) ───────────────

struct AttnDenseSdpaPlan1CombineHook {
    QS_STATIC_CONSTEXPR int kPlan = 1;
    QS_STATIC_CONSTEXPR int kD = 256;
    QS_STATIC_CONSTEXPR int kDSplits = 4;
    QS_STATIC_CONSTEXPR int kDSlice = kD / kDSplits;
    QS_STATIC_CONSTEXPR int kSg = 8;
    QS_STATIC_CONSTEXPR int kBlocks = 32;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_maxs[ctx.col_idx];
    }
};

struct AttnDenseSdpaPlan2CombineHook {
    QS_STATIC_CONSTEXPR int kPlan = 2;
    QS_STATIC_CONSTEXPR int kD = 256;
    QS_STATIC_CONSTEXPR int kDSplits = 4;
    QS_STATIC_CONSTEXPR int kDSlice = kD / kDSplits;
    QS_STATIC_CONSTEXPR int kSg = 8;
    QS_STATIC_CONSTEXPR int kBlocks = 128;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_maxs[ctx.col_idx];
    }
};

struct AttnDenseSdpaCombineStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return qs_f32_to_bf16(v);
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct AttnOq4eDenseSdpaCombineCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return qs_u32(Binding::in_t::kDSlice * 32 * 4);
    }

#if defined(__METAL_VERSION__)
    static QS_DEVICE QS_FORCEINLINE uint p1_swz_bank(uint d_local, uint ch) {
        return ch ^ (d_local & 31u) ^ ((d_local >> 5) << 1);
    }

    static QS_DEVICE QS_FORCEINLINE uint p2_swz_bank(uint d_local, uint b0) {
        return b0 ^ (d_local & 31u) ^ (d_local >> 5);
    }

    static QS_DEVICE QS_FORCEINLINE float combine_p1_smem(
        const threadgroup float* smem,
        uint d_local,
        uint simd_lid,
        float factor,
        float sum_exp
    ) {
        const float v = metal::simd_sum(smem[d_local * 32u + p1_swz_bank(d_local, simd_lid)] * factor);
        return (sum_exp == 0.0f) ? v : (v / sum_exp);
    }

    static QS_DEVICE QS_FORCEINLINE float combine_p2_smem(
        const threadgroup float* smem,
        uint d_local,
        uint simd_lid,
        float sum_exp
    ) {
        const float v = metal::simd_sum(smem[d_local * 32u + p2_swz_bank(d_local, simd_lid)]);
        return (sum_exp == 0.0f) ? v : (v / sum_exp);
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) qs_smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t Plan;
        constexpr int kPlan = Plan::kPlan;
        constexpr int kD = Plan::kD;
        constexpr int kDSplits = Plan::kDSplits;
        constexpr int kDSlice = Plan::kDSlice;
        constexpr int kSg = Plan::kSg;
        constexpr int kPt = kDSlice / kSg; // 8
        constexpr int BN = 32;
        static_assert(kD == kDSplits * kDSlice, "kD must be divisible by kDSplits");
        static_assert(kDSlice == 64 && kSg == 8 && kPt == 8, "combine slice expects DSlice=64, Sg=8, Pt=8");

        const uint simd_gid = QS_HW_WARP_ID();
        const uint simd_lid = QS_HW_LANE_ID();
        const int head = int(QS_BLOCK_IDX_X());
        const int d_slice = int(QS_BLOCK_IDX_Y());
        const int row = int(QS_BLOCK_IDX_Z());
        const int h_total = int(p.qs__op_h_total);
        const int d_base = d_slice * kDSlice;

        threadgroup float* smem = reinterpret_cast<threadgroup float*>(qs_smem);
        const device float* maxs = reinterpret_cast<const device float*>(b.qs__op_maxs);
        const device float* sums = reinterpret_cast<const device float*>(b.qs__op_sums);
        const device bfloat* gate = reinterpret_cast<const device bfloat*>(b.qs__op_gate_sig);
        device bfloat* out = reinterpret_cast<device bfloat*>(b.qs__op_out);

        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

        if constexpr (kPlan == 1) {
            const device float* outs = reinterpret_cast<const device float*>(b.qs__op_outs);
            const size_t q_offset = size_t(row * h_total + head);
            const size_t c0 = q_offset * size_t(BN);

            // Coalesced float4 loads + maxs/sums loads issued before simd_max / fast::exp (S9).
            const uint lane_hi = simd_lid >> 4;
            const uint d4 = simd_lid & 15u;
            const uint ch0 = simd_gid * 2u + lane_hi;
            const uint ch1 = 16u + simd_gid * 2u + lane_hi;
            const device float4* outs4 = reinterpret_cast<const device float4*>(
                outs + q_offset * size_t(BN * kD) + size_t(d_base));
            const float4 v0 = outs4[ch0 * uint(kD / 4) + d4];
            const float4 v1 = outs4[ch1 * uint(kD / 4) + d4];

            const float max_score = maxs[c0 + simd_lid];
            const float sum_lane = sums[c0 + simd_lid];
            const float new_max = metal::simd_max(max_score);
            const float factor = metal::fast::exp(max_score - new_max);
            const float sum_exp = metal::simd_sum(sum_lane * factor);

            const uint dl0 = d4 * 4u;
            smem[(dl0 + 0u) * 32u + p1_swz_bank(dl0 + 0u, ch0)] = v0.x;
            smem[(dl0 + 1u) * 32u + p1_swz_bank(dl0 + 1u, ch0)] = v0.y;
            smem[(dl0 + 2u) * 32u + p1_swz_bank(dl0 + 2u, ch0)] = v0.z;
            smem[(dl0 + 3u) * 32u + p1_swz_bank(dl0 + 3u, ch0)] = v0.w;
            smem[(dl0 + 0u) * 32u + p1_swz_bank(dl0 + 0u, ch1)] = v1.x;
            smem[(dl0 + 1u) * 32u + p1_swz_bank(dl0 + 1u, ch1)] = v1.y;
            smem[(dl0 + 2u) * 32u + p1_swz_bank(dl0 + 2u, ch1)] = v1.z;
            smem[(dl0 + 3u) * 32u + p1_swz_bank(dl0 + 3u, ch1)] = v1.w;
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            const uint d_sg = simd_gid * uint(kPt);
            o0 = combine_p1_smem(smem, d_sg + 0u, simd_lid, factor, sum_exp);
            o1 = combine_p1_smem(smem, d_sg + 1u, simd_lid, factor, sum_exp);
            o2 = combine_p1_smem(smem, d_sg + 2u, simd_lid, factor, sum_exp);
            o3 = combine_p1_smem(smem, d_sg + 3u, simd_lid, factor, sum_exp);
            o4 = combine_p1_smem(smem, d_sg + 4u, simd_lid, factor, sum_exp);
            o5 = combine_p1_smem(smem, d_sg + 5u, simd_lid, factor, sum_exp);
            o6 = combine_p1_smem(smem, d_sg + 6u, simd_lid, factor, sum_exp);
            o7 = combine_p1_smem(smem, d_sg + 7u, simd_lid, factor, sum_exp);
        } else {
            constexpr int kBlocks = Plan::kBlocks;
            static_assert(kBlocks == 4 * BN, "Plan 2 combine expects kBlocks == 128");
            const device bfloat* partials = reinterpret_cast<const device bfloat*>(b.qs__op_partials);
            const size_t q_offset = size_t(row * h_total + head);
            const device bfloat* partials_base = partials + q_offset * size_t(kBlocks * kD) + size_t(d_base);
            const device float* sp = sums + q_offset * size_t(kBlocks);
            const device float* mp = maxs + q_offset * size_t(kBlocks);

            float max_score = -metal::numeric_limits<float>::max();
            #pragma clang loop unroll(full)
            for (int bi = 0; bi < kBlocks / BN; ++bi) {
                max_score = metal::max(max_score, mp[simd_lid + uint(BN * bi)]);
            }
            max_score = metal::simd_max(max_score);

            const float f0 = metal::fast::exp(mp[simd_lid + 0u * uint(BN)] - max_score);
            const float f1 = metal::fast::exp(mp[simd_lid + 1u * uint(BN)] - max_score);
            const float f2 = metal::fast::exp(mp[simd_lid + 2u * uint(BN)] - max_score);
            const float f3 = metal::fast::exp(mp[simd_lid + 3u * uint(BN)] - max_score);
            float sum_exp = 0.0f;
            sum_exp += f0 * sp[simd_lid + 0u * uint(BN)];
            sum_exp += f1 * sp[simd_lid + 1u * uint(BN)];
            sum_exp += f2 * sp[simd_lid + 2u * uint(BN)];
            sum_exp += f3 * sp[simd_lid + 3u * uint(BN)];
            sum_exp = metal::simd_sum(sum_exp);

            // 8 SGs each accumulate 4 of the 32 block-chains across the 4 strides (bi=0..3),
            // reading 64 contiguous bfloats (128B) per block via coalesced bfloat2 loads.
            const uint d0 = simd_lid * 2u;
            const uint d1 = d0 + 1u;
            #pragma clang loop unroll(full)
            for (uint u = 0u; u < 4u; ++u) {
                const uint b0 = simd_gid + 8u * u;
                const ushort b0_u16 = ushort(b0);
                const float fu0 = metal::simd_shuffle(f0, b0_u16);
                const float fu1 = metal::simd_shuffle(f1, b0_u16);
                const float fu2 = metal::simd_shuffle(f2, b0_u16);
                const float fu3 = metal::simd_shuffle(f3, b0_u16);
                const device bfloat* pp = partials_base + (b0 * uint(kD) + d0);
                const bfloat2 v0 = *reinterpret_cast<const device bfloat2*>(pp + uint(0 * BN * kD));
                const bfloat2 v1 = *reinterpret_cast<const device bfloat2*>(pp + uint(1 * BN * kD));
                const bfloat2 v2 = *reinterpret_cast<const device bfloat2*>(pp + uint(2 * BN * kD));
                const bfloat2 v3 = *reinterpret_cast<const device bfloat2*>(pp + uint(3 * BN * kD));
                float a0 = 0.0f;
                float a1 = 0.0f;
                a0 += fu0 * float(v0.x);
                a1 += fu0 * float(v0.y);
                a0 += fu1 * float(v1.x);
                a1 += fu1 * float(v1.y);
                a0 += fu2 * float(v2.x);
                a1 += fu2 * float(v2.y);
                a0 += fu3 * float(v3.x);
                a1 += fu3 * float(v3.y);
                smem[d0 * 32u + p2_swz_bank(d0, b0)] = a0;
                smem[d1 * 32u + p2_swz_bank(d1, b0)] = a1;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            const uint d_sg = simd_gid * uint(kPt);
            o0 = combine_p2_smem(smem, d_sg + 0u, simd_lid, sum_exp);
            o1 = combine_p2_smem(smem, d_sg + 1u, simd_lid, sum_exp);
            o2 = combine_p2_smem(smem, d_sg + 2u, simd_lid, sum_exp);
            o3 = combine_p2_smem(smem, d_sg + 3u, simd_lid, sum_exp);
            o4 = combine_p2_smem(smem, d_sg + 4u, simd_lid, sum_exp);
            o5 = combine_p2_smem(smem, d_sg + 5u, simd_lid, sum_exp);
            o6 = combine_p2_smem(smem, d_sg + 6u, simd_lid, sum_exp);
            o7 = combine_p2_smem(smem, d_sg + 7u, simd_lid, sum_exp);
        }

        if (simd_lid == 0u) {
            const int out_row = int(p.qs__op_out_row_off) + row;
            const size_t base = size_t(out_row) * size_t(h_total * kD) + size_t(head * kD) + size_t(d_base) + size_t(simd_gid * uint(kPt));
            const metal::vec<bfloat, 4> g0 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(gate + base);
            const metal::vec<bfloat, 4> g1 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(gate + base + 4u);
            *reinterpret_cast<device metal::vec<bfloat, 4>*>(out + base) = metal::vec<bfloat, 4>(
                bfloat(o0) * g0[0], bfloat(o1) * g0[1], bfloat(o2) * g0[2], bfloat(o3) * g0[3]);
            *reinterpret_cast<device metal::vec<bfloat, 4>*>(out + base + 4u) = metal::vec<bfloat, 4>(
                bfloat(o4) * g1[0], bfloat(o5) * g1[1], bfloat(o6) * g1[2], bfloat(o7) * g1[3]);
        }
#else
        (void)b;
        (void)p;
        (void)qs_smem;
#endif
    }
};

// Unrotated BF16 Attention Transpose + Sigmoid-Gate Core (`QsaOq4eAttnGateMulCore`):
// Reads `[1, HQ=16, M, 256]` bf16 SDPA output (e.g. from `QsaSmallSMergeCore`) and
// pre-sigmoided `gate_sig [M, 4096]` bf16 (from `AttnOq4ePrepQkCore`), writes unrotated
// `out [M, 4096]` bf16 using exact `bfloat(a) * gate_sig` (0 B SMEM, 0 stack allocas).
// Grid: `(16, M, 1)`, Threadgroup: `(32, 1, 1)`.
struct QsaOq4eAttnGateMulCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        const uint head = QS_BLOCK_IDX_X();
        const uint row = QS_BLOCK_IDX_Y();
        const uint m_rows = p.qs__op_m_rows;
        if (head >= 16u || row >= m_rows) return;

        const uint lane = QS_HW_LANE_ID();
        const uint d_off = lane * 8u;
        const size_t a_base = (size_t(head) * size_t(m_rows) + size_t(row)) * 256u + size_t(d_off);
        const size_t o_base = (size_t(row) * 16u + size_t(head)) * 256u + size_t(d_off);

        const device bfloat* attn_out = reinterpret_cast<const device bfloat*>(b.qs__op_attn_out);
        const device bfloat* gate = reinterpret_cast<const device bfloat*>(b.qs__op_gate_sig);
        device bfloat* out = reinterpret_cast<device bfloat*>(b.qs__op_out);

        out[o_base + 0u] = attn_out[a_base + 0u] * gate[o_base + 0u];
        out[o_base + 1u] = attn_out[a_base + 1u] * gate[o_base + 1u];
        out[o_base + 2u] = attn_out[a_base + 2u] * gate[o_base + 2u];
        out[o_base + 3u] = attn_out[a_base + 3u] * gate[o_base + 3u];
        out[o_base + 4u] = attn_out[a_base + 4u] * gate[o_base + 4u];
        out[o_base + 5u] = attn_out[a_base + 5u] * gate[o_base + 5u];
        out[o_base + 6u] = attn_out[a_base + 6u] * gate[o_base + 6u];
        out[o_base + 7u] = attn_out[a_base + 7u] * gate[o_base + 7u];
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QSA_OQ4E_ATTN_DECODE_CORE_QKH_HPP
