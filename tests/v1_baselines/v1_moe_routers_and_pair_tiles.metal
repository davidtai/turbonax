// SPDX-License-Identifier: Apache-2.0
// Verbatim TurboNAX v1 (`25b193e:src/w8a8/hint8_moe_fused.metal`) reference baselines for:
//   - `FUSED_MOE_MODE == 27`: 1-launch decode router (`X @ W_R` + `X @ W_SG` + softmax + top-K + renorm)
//   - `FUSED_MOE_MODE == 35`: 1-launch prefill INT8 NAX router (`XQ @ WR_Q^T` + `XQ*XS @ WSG_ROT` + F32 softmax + top-K + renorm)
//   - `FUSED_MOE_MODE == 28`: single-TG consecutive BM=64 tile pairer (`PairTiles`)

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

struct V1MoeRouterParams {
    uint m_rows;
    uint k_dim;
    uint e_cnt;
    uint topk;
};

template <typename TOUT>
static inline void v1_mode27_body(
    const device bfloat* X,
    const device bfloat* W_R,
    const device bfloat* W_SG,
    device uint* INDS,
    device TOUT* SCORES,
    device TOUT* SG_LOGIT,
    constant V1MoeRouterParams& p,
    uint3 tgid,
    uint sgid,
    uint lane,
    threadgroup bfloat* x_tg,
    threadgroup float* rk,
    threadgroup float* red_r,
    threadgroup float* sg_part,
    threadgroup uint* sel
) {
    constexpr int NSG = 8;
    constexpr int TG = NSG * 32;
    constexpr int K = 2048;
    constexpr int E = 256;
    constexpr int NK = 8;
    const uint tid = sgid * 32u + lane;
    const int m = int(tgid.y);
    if (m >= int(p.m_rows)) return;

    const size_t x_row = size_t(m) * size_t(K);
    float sg_acc = 0.0f;
    for (int k = int(tid) * 8; k < K; k += TG * 8) {
        const uint4 xv = *(const device uint4*)(X + x_row + size_t(k));
        const uint4 wv = *(const device uint4*)(W_SG + size_t(k));
        *(threadgroup uint4*)(x_tg + k) = xv;
        const vec<bfloat, 4> x0 = as_type<vec<bfloat, 4>>(xv.xy);
        const vec<bfloat, 4> x1 = as_type<vec<bfloat, 4>>(xv.zw);
        const vec<bfloat, 4> w0 = as_type<vec<bfloat, 4>>(wv.xy);
        const vec<bfloat, 4> w1 = as_type<vec<bfloat, 4>>(wv.zw);
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
            sg_acc = metal::fma(float(x0[r]), float(w0[r]), sg_acc);
            sg_acc = metal::fma(float(x1[r]), float(w1[r]), sg_acc);
        }
    }
    sg_acc = simd_sum(sg_acc);
    if (lane == 0u) sg_part[sgid] = sg_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr int V4 = E / 8; // 32
    const int col_blk = int(lane) & (V4 - 1);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int k_base = int(sgid); k_base < K; k_base += NSG) {
        const float xv = float(x_tg[k_base]);
        const uint4 wv = *(const device uint4*)(W_R + size_t(k_base) * size_t(E) + size_t(col_blk) * 8u);
        const vec<bfloat, 4> w0 = as_type<vec<bfloat, 4>>(wv.xy);
        const vec<bfloat, 4> w1 = as_type<vec<bfloat, 4>>(wv.zw);
#pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
            acc[r] = metal::fma(xv, float(w0[r]), acc[r]);
            acc[4 + r] = metal::fma(xv, float(w1[r]), acc[4 + r]);
        }
    }
#pragma clang loop unroll(full)
    for (int r = 0; r < 8; ++r) red_r[int(sgid) * E + col_blk * 8 + r] = acc[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = int(tid); e < E; e += TG) {
        float tot = 0.0f;
#pragma clang loop unroll(full)
        for (int g = 0; g < NSG; ++g) tot += red_r[g * E + e];
        rk[e] = float(bfloat(tot));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        if (lane == 0u) {
            float gt = 0.0f;
#pragma clang loop unroll(full)
            for (int g = 0; g < NSG; ++g) gt += sg_part[g];
            SG_LOGIT[m] = TOUT(gt);
        }
        constexpr int VT = (E + 3) / 4;
        constexpr int SIMDS = (VT + 31) / 32;
        float lane_max = -INFINITY;
        for (int g = 0; g < SIMDS; ++g) {
            const int vt = g * 32 + int(lane);
            float mx = -INFINITY;
            for (int i = 0; i < 4; ++i) {
                const int e = vt * 4 + i;
                if (e < E) mx = metal::max(mx, rk[e]);
            }
            const float mg = simd_max(mx);
            if (int(lane) == g) lane_max = mg;
        }
        const float smax = simd_max(lane_max);
        float lane_sum = 0.0f;
        for (int g = 0; g < SIMDS; ++g) {
            const int vt = g * 32 + int(lane);
            float acc_s = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const int e = vt * 4 + i;
                acc_s += (e < E) ? fast::exp(rk[e] - smax) : 0.0f;
            }
            const float pg = simd_sum(acc_s);
            if (int(lane) == g) lane_sum = pg;
        }
        const float snorm = 1.0f / simd_sum(lane_sum);

        constexpr uint EPL = (E + 31) / 32;
        float mine[EPL];
        for (uint i = 0; i < EPL; ++i) {
            const uint e = lane + 32u * i;
            mine[i] = (e < uint(E)) ? rk[e] : -INFINITY;
        }
        for (int r = 0; r < NK; ++r) {
            float best = -INFINITY;
            uint bslot = 0xFFFFFFFFu;
            for (uint i = 0; i < EPL; ++i) {
                if (mine[i] > best) { best = mine[i]; bslot = i; }
            }
            const float gmax = simd_max(best);
            const uint cand = (best == gmax) ? (lane + 32u * bslot) : 0xFFFFFFFFu;
            const uint gidx = metal::min(simd_min(cand), uint(E - 1));
            if ((gidx % 32u) == lane) mine[gidx / 32u] = -INFINITY;
            if (lane == 0u) sel[r] = gidx;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float w = 0.0f;
        uint myidx = 0u;
        if (int(lane) < NK) {
            myidx = sel[lane];
            w = float(TOUT(fast::exp(rk[myidx] - smax) * snorm));
        }
        float tot = 0.0f;
        for (int j = 0; j < NK; ++j) tot = float(TOUT(simd_shuffle(w, ushort(j)) + tot));
        w = w / float(TOUT(tot));
        if (int(lane) < NK) {
            INDS[size_t(m) * size_t(NK) + size_t(lane)] = myidx;
            SCORES[size_t(m) * size_t(NK) + size_t(lane)] = TOUT(w);
        }
    }
}

kernel void v1_mode27_router_decode_bf16(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W_R [[buffer(1)]],
    const device bfloat* W_SG [[buffer(2)]],
    device uint* INDS [[buffer(3)]],
    device bfloat* SCORES [[buffer(4)]],
    device bfloat* SG_LOGIT [[buffer(5)]],
    constant V1MoeRouterParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup bfloat x_tg[2048] __attribute__((aligned(16)));
    threadgroup float rk[256];
    threadgroup float red_r[8 * 256];
    threadgroup float sg_part[8];
    threadgroup uint sel[8];
    v1_mode27_body<bfloat>(X, W_R, W_SG, INDS, SCORES, SG_LOGIT, p, tgid, sgid, lane, x_tg, rk, red_r, sg_part, sel);
}

kernel void v1_mode27_router_decode_f32(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W_R [[buffer(1)]],
    const device bfloat* W_SG [[buffer(2)]],
    device uint* INDS [[buffer(3)]],
    device float* SCORES [[buffer(4)]],
    device float* SG_LOGIT [[buffer(5)]],
    constant V1MoeRouterParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup bfloat x_tg[2048] __attribute__((aligned(16)));
    threadgroup float rk[256];
    threadgroup float red_r[8 * 256];
    threadgroup float sg_part[8];
    threadgroup uint sel[8];
    v1_mode27_body<float>(X, W_R, W_SG, INDS, SCORES, SG_LOGIT, p, tgid, sgid, lane, x_tg, rk, red_r, sg_part, sel);
}

kernel void v1_mode35_router_prefill_i8_bf16(
    const device int8_t* XQ [[buffer(0)]],
    const device float* XS [[buffer(1)]],
    const device int8_t* WR_Q [[buffer(2)]],
    const device float* WR_S [[buffer(3)]],
    const device float* WSG_ROT [[buffer(4)]],
    device uint* INDS [[buffer(5)]],
    device bfloat* SCORES [[buffer(6)]],
    device bfloat* SG_LOGIT [[buffer(7)]],
    constant V1MoeRouterParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    using namespace mpp::tensor_ops;
    constexpr int BM = 32, BN = 256, FG = 256, NSG = 8, NT = 256, CAP = 32;
    constexpr int K = 2048, E = 256, NK = 8, KG = 8, SG_B = 8, OT_ROWS = 16;
    threadgroup uchar smem[16384] __attribute__((aligned(16)));
    const uint tid = sgid * 32u + lane;
    const int M = int(p.m_rows);
    const int m0 = int(tgid.x) * BM;
    const int rows = min(BM, M - m0);
    if (m0 >= M || rows <= 0) return;

    using mat_i8_t = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
    mat_i8_t tX(const_cast<device int8_t*>(XQ) + size_t(m0) * size_t(K), dextents<int32_t, 2>(K, rows), array<int32_t, 2>({1, K}));
    mat_i8_t tW(const_cast<device int8_t*>(WR_Q), dextents<int32_t, 2>(K, E), array<int32_t, 2>({1, K}));
    constexpr auto desc_m = matmul2d_descriptor(BM, BN, FG, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
    auto a0 = tX.template slice<FG, BM>(0, 0);
    auto b0 = tW.template slice<FG, BN>(0, 0);
    auto c0 = op_m.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int>();

    bool hover = (short(c0.get_capacity()) > CAP);
    ulong hm = 0ul;
#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; ++i) {
        if (i < short(c0.get_capacity()) && c0.is_valid_element(i)) hm |= (1ul << i);
    }

    constexpr int TPR = NT / BM;
    constexpr int KPT = FG / TPR;
    const int r_sg = int(tid) / TPR;
    const int k_sg = (int(tid) % TPR) * KPT;
    const bool sg_row_valid = (r_sg < rows);
    const size_t x_sg_base = sg_row_valid ? (size_t(m0 + r_sg) * size_t(K) + size_t(k_sg)) : 0u;
    float sg_acc = 0.0f;

    threadgroup float* sx = (threadgroup float*)smem;
    threadgroup float* sw = sx + SG_B * BM;
    float acc[CAP];

    for (int idx = int(tid); idx < SG_B * BM; idx += NT) {
        const int b = idx / BM;
        const int r = idx % BM;
        sx[b * BM + r] = XS[size_t(b) * size_t(M) + size_t(min(m0 + r, M - 1))];
    }
    for (int idx = int(tid); idx < SG_B * 64; idx += NT) {
        const int b = idx / 64;
        const int c4 = (idx % 64) * 4;
        *(threadgroup float4*)(sw + b * BN + c4) = *(const device float4*)(WR_S + size_t(b) * size_t(E) + size_t(c4));
    }

    auto sa0 = tX.template slice<FG, BM>(0, 0);
    auto sb0 = tW.template slice<FG, BN>(0, 0);
    op_m.run(sa0, sb0, c0);
    float sg_dot0 = 0.0f;
    if (sg_row_valid) {
        const device uint4* xp = (const device uint4*)(XQ + x_sg_base);
        const device float4* wp = (const device float4*)(WSG_ROT + size_t(k_sg));
        for (int j = 0; j < KPT / 16; ++j) {
            const uint4 xv = xp[j];
            for (int cc = 0; cc < 4; ++cc) {
                const char4 q4 = as_type<char4>(xv[cc]);
                const float4 w4 = wp[j * 4 + cc];
                sg_dot0 = metal::fma(float(q4.x), w4.x, sg_dot0);
                sg_dot0 = metal::fma(float(q4.y), w4.y, sg_dot0);
                sg_dot0 = metal::fma(float(q4.z), w4.z, sg_dot0);
                sg_dot0 = metal::fma(float(q4.w), w4.w, sg_dot0);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_row_valid) sg_acc = metal::fma(sg_dot0, sx[r_sg], sg_acc);
    for (short i = 0; i < CAP; ++i) {
        if (((hm >> i) & 1ul) != 0ul) {
            const auto coord = c0.get_multidimensional_index(i);
            const int r_c = int(coord[1]), n_c = int(coord[0]);
            if (r_c < rows && n_c < E) acc[i] = float(c0[i]) * (sx[r_c] * sw[n_c]);
        }
    }
    for (int b = 1; b < KG; ++b) {
        auto sa = tX.template slice<FG, BM>(b * FG, 0);
        auto sb = tW.template slice<FG, BN>(b * FG, 0);
        op_m.run(sa, sb, c0);
        float sg_dot = 0.0f;
        if (sg_row_valid) {
            const size_t k_off = size_t(b) * size_t(FG);
            const device uint4* xp = (const device uint4*)(XQ + x_sg_base + k_off);
            const device float4* wp = (const device float4*)(WSG_ROT + k_off + size_t(k_sg));
            for (int j = 0; j < KPT / 16; ++j) {
                const uint4 xv = xp[j];
                for (int cc = 0; cc < 4; ++cc) {
                    const char4 q4 = as_type<char4>(xv[cc]);
                    const float4 w4 = wp[j * 4 + cc];
                    sg_dot = metal::fma(float(q4.x), w4.x, sg_dot);
                    sg_dot = metal::fma(float(q4.y), w4.y, sg_dot);
                    sg_dot = metal::fma(float(q4.z), w4.z, sg_dot);
                    sg_dot = metal::fma(float(q4.w), w4.w, sg_dot);
                }
            }
        }
        if (sg_row_valid) sg_acc = metal::fma(sg_dot, sx[b * BM + r_sg], sg_acc);
        for (short i = 0; i < CAP; ++i) {
            if (((hm >> i) & 1ul) != 0ul) {
                const auto coord = c0.get_multidimensional_index(i);
                const int r_c = int(coord[1]), n_c = int(coord[0]);
                if (r_c < rows && n_c < E) acc[i] = metal::fma(float(c0[i]), sx[b * BM + r_c] * sw[b * BN + n_c], acc[i]);
            }
        }
    }

    for (ushort sh = 1; sh < ushort(TPR); sh <<= 1) sg_acc += simd_shuffle_xor(sg_acc, sh);
    const float qnan = as_type<float>(0x7FC00000u);
    if ((int(tid) & (TPR - 1)) == 0 && sg_row_valid) SG_LOGIT[m0 + r_sg] = hover ? bfloat(qnan) : bfloat(sg_acc);

    ulong ot_mask[2] = {0ul, 0ul};
    for (short i = 0; i < CAP; ++i) {
        if (((hm >> i) & 1ul) != 0ul) {
            const auto coord = c0.get_multidimensional_index(i);
            const int r_c = int(coord[1]), n_c = int(coord[0]);
            if (r_c < rows && n_c < E) ot_mask[r_c / OT_ROWS] |= (1ul << i);
        }
    }

    threadgroup float* s_logits = (threadgroup float*)smem;
    constexpr uint EPL = (E + 31) / 32;
    for (int h = 0; h < 2; ++h) {
        const int rb = h * OT_ROWS;
        if (rb >= rows) break;
        const int ch_rows = min(OT_ROWS, rows - rb);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short i = 0; i < CAP; ++i) {
            if (((ot_mask[h] >> i) & 1ul) != 0ul) {
                const auto coord = c0.get_multidimensional_index(i);
                s_logits[(int(coord[1]) - rb) * E + int(coord[0])] = hover ? qnan : acc[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int lr = int(sgid); lr < ch_rows; lr += NSG) {
            const int m_g = m0 + rb + lr;
            const threadgroup float* rk = s_logits + lr * E;
            float mine[EPL];
            float mx = -INFINITY;
            for (uint i = 0; i < EPL; ++i) {
                const uint e = lane + 32u * i;
                mine[i] = rk[e];
                mx = metal::max(mx, mine[i]);
            }
            const float smax = simd_max(mx);
            float acc_s = 0.0f;
            for (uint i = 0; i < EPL; ++i) acc_s += fast::exp(mine[i] - smax);
            const float snorm = 1.0f / simd_sum(acc_s);
            uint my_sel_idx = 0u;
            float my_sel_val = 0.0f;
            for (int k_r = 0; k_r < NK; ++k_r) {
                float best = -INFINITY;
                uint bslot = 0xFFFFFFFFu;
                for (uint i = 0; i < EPL; ++i) {
                    if (mine[i] > best) { best = mine[i]; bslot = i; }
                }
                const float gmax = simd_max(best);
                const uint cand = (best == gmax) ? (lane + 32u * bslot) : 0xFFFFFFFFu;
                const uint gidx = metal::min(simd_min(cand), uint(E - 1));
                if ((gidx % 32u) == lane) mine[gidx / 32u] = -INFINITY;
                if (int(lane) == k_r) { my_sel_idx = gidx; my_sel_val = rk[gidx]; }
            }
            float w = 0.0f;
            if (int(lane) < NK) w = metal::exp(my_sel_val - smax) * snorm;
            float tot = 0.0f;
            for (int j = 0; j < NK; ++j) tot += simd_shuffle(w, ushort(j));
            w = w / tot;
            if (int(lane) < NK) {
                const size_t out_off = size_t(m_g) * size_t(NK) + size_t(lane);
                INDS[out_off] = my_sel_idx;
                SCORES[out_off] = bfloat(w);
            }
        }
    }
}

kernel void v1_mode28_pair_tiles(
    const device uint* TILES [[buffer(0)]],
    const device uint* TCOUNT [[buffer(1)]],
    device uint* PTILES [[buffer(2)]],
    device uint* PTCOUNT [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint tc = TCOUNT[0];
    if (tc == 0u) {
        if (tid == 0u) PTCOUNT[0] = 0u;
        return;
    }
    threadgroup uint4 s_td[257];
    threadgroup uint s_warp_max[8];
    threadgroup uint s_warp_emit[9];
    uint4 prev_last_td = uint4(0u, 0xFFFFFFFFu, 0u, 0u);
    uint cur_exp_start = 0u;
    uint out_base = 0u;

    for (uint base = 0u; base < tc; base += 256u) {
        if (base > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint t = base + tid;
        const bool valid = (t < tc);
        const uint4 td = valid ? ((const device uint4*)TILES)[t] : uint4(0u, 0xFFFFFFFFu, 0u, 0u);
        s_td[tid] = td;
        if (tid == 0u) s_td[256] = (base + 256u < tc) ? ((const device uint4*)TILES)[base + 256u] : uint4(0u, 0xFFFFFFFFu, 0u, 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint4 td_prev = (tid == 0u) ? prev_last_td : s_td[tid - 1u];
        const bool cont_prev = valid && (t > 0u) && (td.y == td_prev.y) && (td_prev.z == 64u) && (td.x == td_prev.x + 64u) && (td.z > 0u);
        uint my_start = (valid && !cont_prev) ? t : 0u;

        for (ushort d = 1; d <= 16; d <<= 1) {
            const uint o = simd_shuffle_up(my_start, d);
            if (lane >= d) my_start = max(my_start, o);
        }
        if (lane == 31u) s_warp_max[sgid] = my_start;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgid == 0u) {
            uint wv = (lane < 8u) ? s_warp_max[lane] : 0u;
            for (ushort d = 1; d <= 4; d <<= 1) {
                const uint o = simd_shuffle_up(wv, d);
                if (lane >= d) wv = max(wv, o);
            }
            if (lane < 8u) s_warp_max[lane] = max(wv, cur_exp_start);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint prefix_before = (sgid == 0u) ? cur_exp_start : s_warp_max[sgid - 1u];
        my_start = max(my_start, prefix_before);
        const uint next_exp_start = s_warp_max[7];
        const uint4 next_last_td = s_td[255];

        const bool is_head = valid && (td.z > 0u) && (((t - my_start) & 1u) == 0u);
        const uint4 td1 = s_td[tid + 1u];
        const bool can_pair = is_head && (t + 1u < tc) && (td1.y == td.y) && (td.z == 64u) && (td1.x == td.x + 64u) && (td1.z > 0u);

        const uint emit = is_head ? 1u : 0u;
        const uint p_sg = simd_prefix_exclusive_sum(emit);
        if (lane == 31u) s_warp_emit[sgid] = p_sg + emit;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgid == 0u) {
            const uint wv = (lane < 8u) ? s_warp_emit[lane] : 0u;
            const uint wp = simd_prefix_exclusive_sum(wv);
            if (lane < 8u) s_warp_emit[lane] = wp;
            if (lane == 7u) s_warp_emit[8] = wp + wv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (is_head) {
            const uint out_idx = out_base + s_warp_emit[sgid] + p_sg;
            ((device uint4*)PTILES)[out_idx] = uint4(td.x, td.y, td.z, can_pair ? td1.z : 0u);
        }
        out_base += s_warp_emit[8];
        cur_exp_start = next_exp_start;
        prev_last_td = next_last_td;
    }
    if (tid == 0u) PTCOUNT[0] = out_base;
}
