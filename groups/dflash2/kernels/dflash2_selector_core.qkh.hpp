// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 DFlash2 Selector Cores:
//   - `msv_q4dflash2_edges_probs`    (`L117`, 369 calls): `RANK=256, K<=64`, SMEM `256 B`, TG `(32, 1, 1)`
//   - `msv_q4dflash2_scatter_probs`  (`L172`, 112 calls): `K<=64`, SMEM `512 B`, TG `(256, 1, 1)`
//   - `msv_q4dflash2_sampled_select` (`L174`, 110 calls): `RANK=256, K<=64`, SMEM `2,064 B`, TG `(256, 1, 1)`
// Zero user stack allocas (sampled_select keeps sort/scratch arrays in threadgroup SMEM).

#ifndef QS_DFLASH2_SELECTOR_CORE_QKH_HPP
#define QS_DFLASH2_SELECTOR_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

namespace qs_hooks {

struct Dflash2EdgesProbsLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_unary[(size_t)ctx.row_idx * 16u + (size_t)ctx.col_idx];
    }
};

struct Dflash2EdgesProbsStore {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_probs[(size_t)ctx.row_idx * 16u + (size_t)ctx.col_idx] = v;
        return v;
    }
};

struct Dflash2ScatterProbsLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_probs[(size_t)ctx.row_idx * 16u + (size_t)ctx.col_idx];
    }
};

struct Dflash2ScatterProbsStore {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_out[(size_t)ctx.row_idx * 256u + (size_t)ctx.col_idx] = v;
        return v;
    }
};

struct Dflash2SampledSelectLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_unary[(size_t)ctx.row_idx * 16u + (size_t)ctx.col_idx];
    }
};

struct Dflash2SampledSelectStore {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_out_probs[(size_t)ctx.row_idx * 16u + (size_t)ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct Dflash2EdgesProbsCore {
    QS_STATIC_CONSTEXPR qs_u32 kSmemBytes = 256u; // float sc[64]

    template <typename Binding>
    static constexpr qs_u32 smem_bytes() { return kSmemBytes; }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        constexpr int RANK = 256;
        const int K = int(p.qs__op_k_sel);
        const bool true_mass = (p.qs__op_true_mass != 0u);
        const int lane = int(QS_HW_LANE_ID());
        const int i = int(QS_BLOCK_IDX_X());
        const int t = int(QS_BLOCK_IDX_Y());
        if (i >= K) return;

        const size_t out_base = (size_t(t) * size_t(K) + size_t(i)) * size_t(K);
        if (t == 0 && i > 0) {
            for (int j = lane; j < K; j += 32) b.qs__op_probs[out_base + size_t(j)] = 0.0f;
            return;
        }
        const int prev_tok = (t == 0) ? b.qs__op_anchor[0] : b.qs__op_cands[(t - 1) * K + i];
        const device bfloat* p_row = reinterpret_cast<const device bfloat*>(b.qs__op_pred) + size_t(prev_tok) * size_t(RANK);
        const device bfloat* h_row = reinterpret_cast<const device bfloat*>(b.qs__op_hp) + size_t(t) * size_t(RANK);
        const device bfloat* succ = reinterpret_cast<const device bfloat*>(b.qs__op_succ);
        threadgroup float* sc = reinterpret_cast<threadgroup float*>(smem_raw);

        for (int j = 0; j < K; ++j) {
            const int cand_tok = b.qs__op_cands[t * K + j];
            const device bfloat* s_row = succ + size_t(cand_tok) * size_t(RANK);
            float acc = 0.0f;
            for (int r = lane; r < RANK; r += 32) {
                const float ph = float(bfloat(float(p_row[r]) * float(h_row[r])));
                acc += ph * float(s_row[r]);
            }
            const float edge = simd_sum(acc);
            if (lane == 0) sc[j] = b.qs__op_unary[t * K + j] + edge;
        }
        if (lane == 0) {
            float m_val = -INFINITY;
            for (int j = 0; j < K; ++j) {
                const float c = sc[j];
                if (isfinite(c) && c > m_val) m_val = c;
            }
            if (!isfinite(m_val) || m_val <= -1e30f) {
                for (int j = 0; j < K; ++j) b.qs__op_probs[out_base + size_t(j)] = 0.0f;
            } else {
                float sum_e = 0.0f;
                for (int j = 0; j < K; ++j) {
                    const float c = sc[j];
                    const float e = isfinite(c) ? exp(c - m_val) : 0.0f;
                    sc[j] = e;
                    sum_e += e;
                }
                float mass = 1.0f;
                if (true_mass) {
                    float um = 0.0f;
                    for (int j = 0; j < K; ++j) {
                        const float u = b.qs__op_unary[t * K + j];
                        if (isfinite(u)) um += exp(u);
                    }
                    mass = min(1.0f, um);
                }
                const float inv_s = (sum_e > 0.0f && isfinite(sum_e)) ? (mass / sum_e) : 0.0f;
                for (int j = 0; j < K; ++j) b.qs__op_probs[out_base + size_t(j)] = sc[j] * inv_s;
            }
        }
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

struct Dflash2ScatterProbsCore {
    QS_STATIC_CONSTEXPR qs_u32 kSmemBytes = 512u; // int s_ids[64] + float s_probs[64]

    template <typename Binding>
    static constexpr qs_u32 smem_bytes() { return kSmemBytes; }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        const int K = int(p.qs__op_k_sel);
        const int V = int(p.qs__op_vocab_size);
        const uint lid = uint(QS_HW_WARP_ID()) * 32u + uint(QS_HW_LANE_ID());
        const int col = int(QS_BLOCK_IDX_X()) * 256 + int(lid);
        const int row = int(QS_BLOCK_IDX_Y());

        struct ScatterSmem {
            int s_ids[64];
            float s_probs[64];
        };
        static_assert(sizeof(ScatterSmem) == kSmemBytes, "ScatterSmem mismatch");
        threadgroup ScatterSmem& sm = *reinterpret_cast<threadgroup ScatterSmem*>(smem_raw);

        if (lid < uint(K)) {
            const size_t idx = size_t(row) * size_t(K) + size_t(lid);
            sm.s_ids[lid] = b.qs__op_ids[idx];
            sm.s_probs[lid] = b.qs__op_probs[idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (col >= V) return;
        float pv = 0.0f;
        for (int j = 0; j < K; ++j) {
            pv = (sm.s_ids[j] == col) ? sm.s_probs[j] : pv;
        }
        b.qs__op_out[size_t(row) * size_t(V) + size_t(col)] = pv;
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

struct Dflash2SampledSelectCore {
    // 8 x 64 x 4 B + 16 B aligned chosen_tok = 2,064 B (zero thread-private stack allocas)
    QS_STATIC_CONSTEXPR qs_u32 kSmemBytes = 2064u;

    template <typename Binding>
    static constexpr qs_u32 smem_bytes() { return kSmemBytes; }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        constexpr int RANK = 256;
        const int EFF = int(p.qs__op_eff);
        const int K = int(p.qs__op_k_sel);
        const int TOP_K = int(p.qs__op_top_k);
        const bool true_mass = (p.qs__op_true_mass != 0u);

        const uint tid = uint(QS_HW_WARP_ID()) * 32u + uint(QS_HW_LANE_ID());
        const uint sg = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        const int bi = int(QS_BLOCK_IDX_Y());

        const float inv_t = b.qs__op_inv_temps[bi];
        const float softcap = b.qs__op_fmeta[0];
        const float top_p = b.qs__op_fmeta[1];
        const float min_p = b.qs__op_fmeta[2];
        const float eff_tp = b.qs__op_fmeta[3];
        const ulong base_seed = (ulong(b.qs__op_seeds[1]) << 32) | ulong(b.qs__op_seeds[0]);

        struct SampledSelSmem {
            float tg_scores[64];
            float tg_probs[64];
            float tg_unary[64];
            int tg_cands[64];
            int ord[64];
            float sv[64];
            float sp_e[64];
            float kept[64];
            int tg_chosen_tok;
            int pad[3];
        };
        static_assert(sizeof(SampledSelSmem) == kSmemBytes, "SampledSelSmem mismatch");
        threadgroup SampledSelSmem& sm = *reinterpret_cast<threadgroup SampledSelSmem*>(smem_raw);

        const device bfloat* pred = reinterpret_cast<const device bfloat*>(b.qs__op_pred);
        const device bfloat* succ = reinterpret_cast<const device bfloat*>(b.qs__op_succ);
        const device bfloat* hp = reinterpret_cast<const device bfloat*>(b.qs__op_hp);

        if (tid == 0u) sm.tg_chosen_tok = b.qs__op_anchor[bi];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int t = 0; t < EFF; ++t) {
            const int prev_tok = sm.tg_chosen_tok;
            const device bfloat* p_row = pred + size_t(prev_tok) * size_t(RANK);
            const device bfloat* h_row = hp + (size_t(bi) * size_t(EFF) + size_t(t)) * size_t(RANK);
            const size_t step_off = (size_t(bi) * size_t(EFF) + size_t(t)) * size_t(K);
            for (int j = int(sg); j < K; j += 8) {
                const int cand_tok = b.qs__op_cands[step_off + size_t(j)];
                const float u_j = b.qs__op_unary[step_off + size_t(j)];
                const device bfloat* s_row = succ + size_t(cand_tok) * size_t(RANK);
                float acc = 0.0f;
                for (int r = int(lane); r < RANK; r += 32) {
                    const float ph = float(bfloat(float(p_row[r]) * float(h_row[r])));
                    acc += ph * float(s_row[r]);
                }
                const float edge = simd_sum(acc);
                if (lane == 0u) {
                    float sc = u_j + edge;
                    if (softcap > 0.0f) sc = softcap * tanh(sc / softcap);
                    sm.tg_scores[j] = sc * inv_t;
                    sm.tg_unary[j] = u_j;
                    sm.tg_cands[j] = cand_tok;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                for (int j = 0; j < K; ++j) {
                    sm.ord[j] = j;
                    sm.sv[j] = sm.tg_scores[j];
                }
                for (int i = 1; i < K; ++i) {
                    const float kv = sm.sv[i];
                    const int ki = sm.ord[i];
                    int pos = i - 1;
                    while (pos >= 0 && (kv > sm.sv[pos] || (kv == sm.sv[pos] && ki < sm.ord[pos]))) {
                        sm.sv[pos + 1] = sm.sv[pos];
                        sm.ord[pos + 1] = sm.ord[pos];
                        pos -= 1;
                    }
                    sm.sv[pos + 1] = kv;
                    sm.ord[pos + 1] = ki;
                }
                const int n_keep_k = (TOP_K > 0 && TOP_K < K) ? TOP_K : K;
                int n_keep = n_keep_k;
                if (top_p < 1.0f && n_keep_k > 1) {
                    const float mx = sm.sv[0];
                    if (isfinite(mx)) {
                        float sp_sum = 0.0f;
                        for (int i = 0; i < n_keep_k; ++i) {
                            const float e = isfinite(sm.sv[i]) ? exp(sm.sv[i] - mx) : 0.0f;
                            sm.sp_e[i] = e;
                            sp_sum += e;
                        }
                        if (sp_sum > 0.0f) {
                            const float inv_sp = 1.0f / sp_sum;
                            float cum = 0.0f;
                            int cut = 0;
                            for (int i = 0; i < n_keep_k; ++i) {
                                if (cum < top_p) {
                                    cut = i + 1;
                                } else {
                                    break;
                                }
                                cum += sm.sp_e[i] * inv_sp;
                            }
                            n_keep = max(1, cut);
                        }
                    }
                }
                const float mx_keep = sm.sv[0];
                const float min_thresh = (min_p > 0.0f && isfinite(mx_keep)) ? (mx_keep + log(min_p)) : -INFINITY;
                for (int j = 0; j < K; ++j) sm.kept[j] = 0.0f;
                float sum_e = 0.0f;
                if (isfinite(mx_keep)) {
                    for (int i = 0; i < n_keep; ++i) {
                        if (isfinite(sm.sv[i]) && sm.sv[i] >= min_thresh) {
                            const float e = exp(sm.sv[i] - mx_keep);
                            sm.kept[sm.ord[i]] = e;
                            sum_e += e;
                        }
                    }
                }
                float mass = 1.0f;
                if (true_mass) {
                    float um = 0.0f;
                    for (int j = 0; j < K; ++j) {
                        const float u = sm.tg_unary[j];
                        if (isfinite(u)) um += exp(u);
                    }
                    mass = min(1.0f, um / eff_tp);
                }
                const float inv_s = (sum_e > 0.0f && isfinite(sum_e)) ? (1.0f / sum_e) : 0.0f;
                for (int j = 0; j < K; ++j) {
                    sm.tg_probs[j] = (inv_s > 0.0f) ? (sm.kept[j] * inv_s) : (j == sm.ord[0] ? 1.0f : 0.0f);
                }
                ulong z = (base_seed + ulong(t) * 0x9E3779B97F4A7C15UL) ^ (ulong(bi) * 0xD2B74407B1CE6E93UL);
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
                z = z ^ (z >> 31);
                const float u_draw = float(z >> 40) * (1.0f / 16777216.0f);
                float cdf = 0.0f;
                int last_nz = sm.ord[0];
                int picked_j = -1;
                for (int j = 0; j < K; ++j) {
                    const float pj = sm.tg_probs[j];
                    if (pj > 0.0f) {
                        last_nz = j;
                        cdf += pj;
                        if (u_draw < cdf) {
                            picked_j = j;
                            break;
                        }
                    }
                }
                if (picked_j < 0) picked_j = last_nz;
                if (true_mass) {
                    for (int j = 0; j < K; ++j) sm.tg_probs[j] *= mass;
                }
                const int tok = sm.tg_cands[picked_j];
                sm.tg_chosen_tok = tok;
                const size_t out_idx = size_t(bi) * size_t(EFF) + size_t(t);
                b.qs__op_picks[out_idx] = tok;
                b.qs__op_chosen_q[out_idx] = sm.tg_probs[picked_j];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int j = int(tid); j < K; j += 256) {
                b.qs__op_out_probs[step_off + size_t(j)] = sm.tg_probs[j];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // QS_DFLASH2_SELECTOR_CORE_QKH_HPP
