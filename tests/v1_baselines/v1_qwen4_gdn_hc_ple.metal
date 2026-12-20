// SPDX-License-Identifier: Apache-2.0
// TurboNAX 1.x hand-written Metal 4.0 Qwen4 baselines (`gdn_chunk`, `hc_mix`, `ple_conv`).
// Extracted/adapted from `v1-mlx-shim:src/qwen4/{gdn_chunk,hc,ple}.metal` with direct C params
// structs and flat buffer bindings for Quicksilver `qs.Device`/`qs.Encoder` launch.
// Zero MLX dependencies.

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

struct V1GdnChunkParams {
    uint b_cnt;
    uint seq_len;
    uint hk;
    uint hv;
    uint dk;
    uint dv;
};

struct V1HcMixParams {
    uint m_rows;
    uint hc;
    uint hidden;
    float eps;
};

struct V1PleConvParams {
    uint b_cnt;
    uint seq_len;
    uint c_tot;
    uint k_size;
    uint dilation;
    uint has_prev;
};

// 1. Hand-written Qwen4 GDN chunkwise in-place recurrence baseline.
// Grid: (ceil(dv / 4), hv, b_cnt), TG: (128, 1, 1) — 4 simdgroups, 1 dv column per simdgroup.
kernel void v1_qwen4_gdn_chunk(
    const device bfloat* q_in [[buffer(0)]],
    const device bfloat* k_in [[buffer(1)]],
    const device bfloat* v_in [[buffer(2)]],
    const device float* g_in [[buffer(3)]],
    const device float* beta_in [[buffer(4)]],
    device float* state_io [[buffer(5)]],
    device bfloat* y_out [[buffer(6)]],
    constant V1GdnChunkParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint j = tgid.x * 4u + sg;
    const uint hv_idx = tgid.y;
    const uint batch = tgid.z;

    if (batch >= p.b_cnt || hv_idx >= p.hv || j >= p.dv) return;
    const uint gqa = p.hv / p.hk;
    const uint hk_idx = hv_idx / gqa;
    const uint d_per_lane = p.dk / 32u;
    if (d_per_lane == 0u || d_per_lane > 8u) return;

    const size_t state_head_base = (size_t(batch) * size_t(p.hv) + size_t(hv_idx)) * size_t(p.dk) * size_t(p.dv);
    float s_reg[8];
    for (uint r = 0u; r < d_per_lane; ++r) {
        const uint i = lane * d_per_lane + r;
        s_reg[r] = state_io[state_head_base + size_t(i) * size_t(p.dv) + size_t(j)];
    }

    const size_t qk_batch_base = size_t(batch) * size_t(p.seq_len) * size_t(p.hk) * size_t(p.dk);
    const size_t v_batch_base = size_t(batch) * size_t(p.seq_len) * size_t(p.hv) * size_t(p.dv);
    const size_t gb_batch_base = size_t(batch) * size_t(p.seq_len) * size_t(p.hv);

    for (uint t = 0u; t < p.seq_len; ++t) {
        const size_t gb_off = gb_batch_base + size_t(t) * size_t(p.hv) + size_t(hv_idx);
        const float decay = metal::precise::exp(g_in[gb_off]);
        const float beta = beta_in[gb_off];

        const size_t qk_off = qk_batch_base + (size_t(t) * size_t(p.hk) + size_t(hk_idx)) * size_t(p.dk) + size_t(lane) * size_t(d_per_lane);
        const size_t v_off = v_batch_base + (size_t(t) * size_t(p.hv) + size_t(hv_idx)) * size_t(p.dv) + size_t(j);

        float k_reg[8];
        float q_reg[8];
        float v_pred = 0.0f;
        for (uint r = 0u; r < d_per_lane; ++r) {
            const float sv = s_reg[r] * decay;
            const float kv = float(k_in[qk_off + r]);
            const float qv = float(q_in[qk_off + r]);
            s_reg[r] = sv;
            k_reg[r] = kv;
            q_reg[r] = qv;
            v_pred = metal::fma(kv, sv, v_pred);
        }
        v_pred = metal::simd_sum(v_pred);

        const float v_cur = float(v_in[v_off]);
        const float delta = beta * (v_cur - v_pred);

        float y_acc = 0.0f;
        for (uint r = 0u; r < d_per_lane; ++r) {
            const float sv = metal::fma(k_reg[r], delta, s_reg[r]);
            s_reg[r] = sv;
            y_acc = metal::fma(q_reg[r], sv, y_acc);
        }
        y_acc = metal::simd_sum(y_acc);
        if (lane == 0u) {
            y_out[v_off] = bfloat(y_acc);
        }
    }

    for (uint r = 0u; r < d_per_lane; ++r) {
        const uint i = lane * d_per_lane + r;
        state_io[state_head_base + size_t(i) * size_t(p.dv) + size_t(j)] = s_reg[r];
    }
}

// 2. Hand-written Qwen4 4-stream Hyper-Connection residual write + per-stream RMSNorm + weighted mix baseline.
// Adapted from `v1-mlx-shim:src/qwen4/hc.metal` (NSG=8 per-token-row RMSNorm reduction).
// Grid: (m_rows, 1, 1), TG: (256, 1, 1).
kernel void v1_qwen4_hc_mix(
    const device bfloat* h_in [[buffer(0)]],
    const device bfloat* branch_out [[buffer(1)]],
    const device bfloat* inj_w [[buffer(2)]],
    const device float* mix_w [[buffer(3)]],
    const device bfloat* norm_w [[buffer(4)]],
    device bfloat* h_next [[buffer(5)]],
    device bfloat* mixed_out [[buffer(6)]],
    constant V1HcMixParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint NSG = 8u;
    constexpr uint TGN = NSG * 32u;

    const uint m = tgid.x;
    const uint tid = sg * 32u + lane;
    if (m >= p.m_rows || p.hc == 0u || p.hc > 8u || p.hidden == 0u) return;

    threadgroup float sg_red[NSG];
    threadgroup float inv_rms_s[8];

    const size_t branch_off = size_t(m) * size_t(p.hidden);
    const float inv_hidden = 1.0f / float(p.hidden);

    for (uint s = 0u; s < p.hc; ++s) {
        const size_t stream_off = (size_t(m) * size_t(p.hc) + size_t(s)) * size_t(p.hidden);
        const float inj_s = float(inj_w[size_t(m) * size_t(p.hc) + size_t(s)]);
        float sum_sq = 0.0f;
        for (uint d = tid; d < p.hidden; d += TGN) {
            const float hv = float(h_in[stream_off + d]);
            const float bv = float(branch_out[branch_off + d]);
            const bfloat upd = bfloat(metal::fma(bv, inj_s, hv));
            h_next[stream_off + d] = upd;
            const float uf = float(upd);
            sum_sq = metal::fma(uf, uf, sum_sq);
        }
        sum_sq = metal::simd_sum(sum_sq);
        if (lane == 0u) sg_red[sg] = sum_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = 0.0f;
            for (uint i = 0u; i < NSG; ++i) tot += sg_red[i];
            inv_rms_s[s] = metal::precise::rsqrt(tot * inv_hidden + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint d = tid; d < p.hidden; d += TGN) {
        float acc = 0.0f;
        for (uint s = 0u; s < p.hc; ++s) {
            const size_t stream_off = (size_t(m) * size_t(p.hc) + size_t(s)) * size_t(p.hidden);
            const float uf = float(h_next[stream_off + d]);
            const float nw = float(norm_w[size_t(s) * size_t(p.hidden) + d]);
            const float mw = mix_w[size_t(m) * size_t(p.hc) + size_t(s)];
            const float normed = uf * inv_rms_s[s] * nw;
            acc = metal::fma(mw, normed, acc);
        }
        mixed_out[branch_off + d] = bfloat(acc);
    }
}

// 3. Hand-written Qwen4 PLE dilated causal depthwise Conv1D + SiLU + residual combine baseline.
// Adapted from `v1-mlx-shim:src/qwen4/ple.metal` (`PLE_MODE == 2`).
// Grid: (ceil(c_tot / 128), max(seq_len, state_len), b_cnt), TG: (128, 1, 1).
kernel void v1_qwen4_ple_conv(
    const device bfloat* gvn_in [[buffer(0)]],
    const device bfloat* prev_state [[buffer(1)]],
    const device bfloat* conv_w [[buffer(2)]],
    const device bfloat* gv_in [[buffer(3)]],
    const device bfloat* stream_in [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    device bfloat* next_state [[buffer(6)]],
    constant V1PleConvParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint tid = sg * 32u + lane;
    const uint c = tgid.x * 128u + tid;
    const uint t = tgid.y;
    const uint batch = tgid.z;
    if (batch >= p.b_cnt || c >= p.c_tot || p.k_size == 0u || p.k_size > 8u || p.dilation == 0u) return;

    const uint state_len = (p.k_size - 1u) * p.dilation;

    auto load_concat = [&](uint idx) -> bfloat {
        if (idx < state_len) {
            if (p.has_prev != 0u) {
                return prev_state[(size_t(batch) * size_t(state_len) + size_t(idx)) * size_t(p.c_tot) + size_t(c)];
            }
            return bfloat(0.0f);
        }
        const uint gt = idx - state_len;
        return gvn_in[(size_t(batch) * size_t(p.seq_len) + size_t(gt)) * size_t(p.c_tot) + size_t(c)];
    };

    if (t < p.seq_len) {
        float acc = 0.0f;
        const size_t w_base = size_t(c) * size_t(p.k_size);
        for (uint k = 0u; k < p.k_size; ++k) {
            const float xv = float(load_concat(t + k * p.dilation));
            const float wv = float(conv_w[w_base + k]);
            acc = metal::fma(xv, wv, acc);
        }
        const float silu = acc / (1.0f + metal::precise::exp(-acc));
        const size_t row_off = (size_t(batch) * size_t(p.seq_len) + size_t(t)) * size_t(p.c_tot) + size_t(c);
        const float res = float(stream_in[row_off]) + float(gv_in[row_off]) + silu;
        out[row_off] = bfloat(res);
    }

    if (t < state_len) {
        const bfloat sv = load_concat(p.seq_len + t);
        next_state[(size_t(batch) * size_t(state_len) + size_t(t)) * size_t(p.c_tot) + size_t(c)] = sv;
    }
}
