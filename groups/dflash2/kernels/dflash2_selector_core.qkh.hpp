// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 DFlash2 Selector Cores:
//   - `msv_q4dflash2_edges_probs`    (`L117`, 369 calls): `RANK=256, K<=64`, SMEM `256 B`, TG `(32, 1, 1)`
//   - `msv_q4dflash2_scatter_probs`  (`L172`, 112 calls): `K<=64`, SMEM `512 B`, TG `(256, 1, 1)`
//   - `msv_q4dflash2_sampled_select` (`L174`, 110 calls): `RANK=256, K<=64`, SMEM `1,040 B`, TG `(256, 1, 1)`
// `sampled_select` specializes `(K, TOP_K, TRUE_MASS)` via `[[function_constant(0..2)]]` and keeps
// the `tid == 0` sort/filter scratch arrays thread-local (4 `[64]` arrays) to match v1's staging.

#ifndef QS_DFLASH2_SELECTOR_CORE_QKH_HPP
#define QS_DFLASH2_SELECTOR_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#include "common/request_table.qkh.hpp"

// Optional Metal 4.0 function constants for `Dflash2SampledSelectCore` (specialized via
// `fc_pipeline`, with `is_function_constant_defined` fallback to `Params` for unspecialized warm-up).
constant uint tnx_fc_df2_sel_k             [[function_constant(0)]];
constant bool tnx_fc_df2_sel_k_set         = is_function_constant_defined(tnx_fc_df2_sel_k);
constant uint tnx_fc_df2_sel_top_k         [[function_constant(1)]];
constant bool tnx_fc_df2_sel_top_k_set     = is_function_constant_defined(tnx_fc_df2_sel_top_k);
constant bool tnx_fc_df2_sel_true_mass     [[function_constant(2)]];
constant bool tnx_fc_df2_sel_true_mass_set = is_function_constant_defined(tnx_fc_df2_sel_true_mass);
#endif

namespace qs_hooks {

struct Dflash2EdgesProbsLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kBatched = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_unary[(size_t)ctx.row_idx * 16u + (size_t)ctx.col_idx];
    }
};

struct Dflash2EdgesProbsBatchLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kBatched = true;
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

struct Dflash2OverlapVerdictLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_want[(size_t)ctx.col_idx];
    }
};

struct Dflash2OverlapVerdictStore {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(qs_i32 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_path[(size_t)ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct Dflash2SelectorHelpers {
    /// Bounds a token ID to a valid `[0, vocab_size)` codebook row index with a single unsigned
    /// compare (handles both `>= vocab_size`, such as the `#131` `VOCAB` sentinel, and negative
    /// IDs) while leaving the caller's original `tok_id` untouched for host refusal.
    static QS_DEVICE QS_FORCEINLINE qs_u32 boundCodebookRow(qs_i32 tok_id, qs_u32 vocab_size) {
        const qs_u32 u = (qs_u32)tok_id;
        return (u < vocab_size) ? u : 0u;
    }
};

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
        typedef typename Binding::in_t InLoader;
        constexpr int RANK = 256;
        const int K = int(p.qs__op_k_sel);
        const bool true_mass = (p.qs__op_true_mass != 0u);
        const uint vocab_size = p.qs__op_vocab_size;
        const int lane = int(QS_HW_LANE_ID());
        const int i = int(QS_BLOCK_IDX_X());
        const int t_local = int(QS_BLOCK_IDX_Y());
        if (i >= K) return;

        int t = t_local;
        uint bi = 0u;
        if constexpr (InLoader::kBatched) {
            bi = uint(QS_BLOCK_IDX_Z());
            const tnx_requests::Request req = tnx_requests::load_request(b.qs__op_req_table, bi);
            if (uint(t_local) >= req.rows) return;
            t = int(req.row0) + t_local;
        }

        const size_t out_base = (size_t(t) * size_t(K) + size_t(i)) * size_t(K);
        if (t_local == 0 && i > 0) {
            for (int j = lane; j < K; j += 32) b.qs__op_probs[out_base + size_t(j)] = 0.0f;
            return;
        }
        const int prev_tok = (t_local == 0)
            ? (InLoader::kBatched ? b.qs__op_anchor[bi] : b.qs__op_anchor[0])
            : b.qs__op_cands[(t - 1) * K + i];
        const uint prev_row = Dflash2SelectorHelpers::boundCodebookRow(prev_tok, vocab_size);
        const device bfloat* p_row = reinterpret_cast<const device bfloat*>(b.qs__op_pred) + size_t(prev_row) * size_t(RANK);
        const device bfloat* h_row = reinterpret_cast<const device bfloat*>(b.qs__op_hp) + size_t(t) * size_t(RANK);
        const device bfloat* succ = reinterpret_cast<const device bfloat*>(b.qs__op_succ);
        threadgroup float* sc = reinterpret_cast<threadgroup float*>(smem_raw);

        // Hoist j-invariant `ph = float(bfloat(float(p_row[r]) * float(h_row[r])))` once for all 8 elements per lane
        // (cuts DRAM loads 3x while preserving exact lane-wise accumulation order and 0-ULP parity).
        const float ph0 = float(bfloat(float(p_row[lane + 0]) * float(h_row[lane + 0])));
        const float ph1 = float(bfloat(float(p_row[lane + 32]) * float(h_row[lane + 32])));
        const float ph2 = float(bfloat(float(p_row[lane + 64]) * float(h_row[lane + 64])));
        const float ph3 = float(bfloat(float(p_row[lane + 96]) * float(h_row[lane + 96])));
        const float ph4 = float(bfloat(float(p_row[lane + 128]) * float(h_row[lane + 128])));
        const float ph5 = float(bfloat(float(p_row[lane + 160]) * float(h_row[lane + 160])));
        const float ph6 = float(bfloat(float(p_row[lane + 192]) * float(h_row[lane + 192])));
        const float ph7 = float(bfloat(float(p_row[lane + 224]) * float(h_row[lane + 224])));

        for (int j = 0; j < K; ++j) {
            const int cand_tok = b.qs__op_cands[t * K + j];
            const uint cand_row = Dflash2SelectorHelpers::boundCodebookRow(cand_tok, vocab_size);
            const device bfloat* s_row = succ + size_t(cand_row) * size_t(RANK);
            float acc = 0.0f;
            acc += ph0 * float(s_row[lane + 0]);
            acc += ph1 * float(s_row[lane + 32]);
            acc += ph2 * float(s_row[lane + 64]);
            acc += ph3 * float(s_row[lane + 96]);
            acc += ph4 * float(s_row[lane + 128]);
            acc += ph5 * float(s_row[lane + 160]);
            acc += ph6 * float(s_row[lane + 192]);
            acc += ph7 * float(s_row[lane + 224]);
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
    QS_STATIC_CONSTEXPR qs_u32 kSmemBytes = 528u; // int s_ids[64] + float s_probs[64] + uint hit_w[4]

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
        const uint sg = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        const uint lid = sg * 32u + lane;
        const int tg_base = int(QS_BLOCK_IDX_X()) * 256;
        const int col = tg_base + int(lid);
        const int row = int(QS_BLOCK_IDX_Y());

        struct ScatterSmem {
            int s_ids[64];
            float s_probs[64];
            uint hit_w[4];
        };
        static_assert(sizeof(ScatterSmem) == kSmemBytes, "ScatterSmem mismatch");
        threadgroup ScatterSmem& sm = *reinterpret_cast<threadgroup ScatterSmem*>(smem_raw);

        // K <= 64 lives in warps 0 and 1; record whether any id falls in [tg_base, tg_base + 256)
        // so the ~98.4% of threadgroups with zero hits skip the K-scan completely (0-ULP bit-exact).
        if (sg < 2u) {
            uint has_hit = 0u;
            if (lid < uint(K)) {
                const size_t idx = size_t(row) * size_t(K) + size_t(lid);
                const int id = b.qs__op_ids[idx];
                sm.s_ids[lid] = id;
                sm.s_probs[lid] = b.qs__op_probs[idx];
                has_hit = (id >= tg_base && id < tg_base + 256) ? 1u : 0u;
            }
            const uint w_hit = simd_or(has_hit);
            if (lane == 0u) sm.hit_w[sg] = w_hit;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (col >= V) return;
        float pv = 0.0f;
        if ((sm.hit_w[0] | sm.hit_w[1]) != 0u) {
            for (int j = 0; j < K; ++j) {
                pv = (sm.s_ids[j] == col) ? sm.s_probs[j] : pv;
            }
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
    // 4 x 64 x 4 B + 16 B aligned chosen_tok = 1,040 B (`tid == 0` sort/filter arrays are thread-local like v1)
    QS_STATIC_CONSTEXPR qs_u32 kSmemBytes = 1040u;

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
        const int K = tnx_fc_df2_sel_k_set ? int(tnx_fc_df2_sel_k) : int(p.qs__op_k_sel);
        const int TOP_K = tnx_fc_df2_sel_top_k_set ? int(tnx_fc_df2_sel_top_k) : int(p.qs__op_top_k);
        const bool true_mass = tnx_fc_df2_sel_true_mass_set ? tnx_fc_df2_sel_true_mass : (p.qs__op_true_mass != 0u);
        const uint vocab_size = p.qs__op_vocab_size;

        const uint tid = uint(QS_HW_WARP_ID()) * 32u + uint(QS_HW_LANE_ID());
        const uint sg = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        const int bi = int(QS_BLOCK_IDX_Y());

        const float inv_t = b.qs__op_inv_temps[bi];
        const float softcap = b.qs__op_fmeta[0];
        const float top_p = b.qs__op_fmeta[1];
        const float min_p = b.qs__op_fmeta[2];
        const float eff_tp = b.qs__op_fmeta[3];
        const ulong base_seed = (ulong(b.qs__op_seeds[size_t(bi) * 2u + 1u]) << 32) | ulong(b.qs__op_seeds[size_t(bi) * 2u + 0u]);

        struct SampledSelSmem {
            float tg_scores[64];
            float tg_probs[64];
            float tg_unary[64];
            int tg_cands[64];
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
            const uint prev_row = Dflash2SelectorHelpers::boundCodebookRow(prev_tok, vocab_size);
            const device bfloat* p_row = pred + size_t(prev_row) * size_t(RANK);
            const device bfloat* h_row = hp + (size_t(bi) * size_t(EFF) + size_t(t)) * size_t(RANK);
            const size_t step_off = (size_t(bi) * size_t(EFF) + size_t(t)) * size_t(K);

            // Hoist j-invariant `ph = float(bfloat(float(p_row[r]) * float(h_row[r])))` once for all 8 elements per lane
            // (cuts p_row/h_row loads 2x at K=16 while preserving exact lane-wise accumulation order and 0-ULP parity).
            const float ph0 = float(bfloat(float(p_row[lane + 0u]) * float(h_row[lane + 0u])));
            const float ph1 = float(bfloat(float(p_row[lane + 32u]) * float(h_row[lane + 32u])));
            const float ph2 = float(bfloat(float(p_row[lane + 64u]) * float(h_row[lane + 64u])));
            const float ph3 = float(bfloat(float(p_row[lane + 96u]) * float(h_row[lane + 96u])));
            const float ph4 = float(bfloat(float(p_row[lane + 128u]) * float(h_row[lane + 128u])));
            const float ph5 = float(bfloat(float(p_row[lane + 160u]) * float(h_row[lane + 160u])));
            const float ph6 = float(bfloat(float(p_row[lane + 192u]) * float(h_row[lane + 192u])));
            const float ph7 = float(bfloat(float(p_row[lane + 224u]) * float(h_row[lane + 224u])));

            for (int j = int(sg); j < K; j += 8) {
                const int cand_tok = b.qs__op_cands[step_off + size_t(j)];
                const float u_j = b.qs__op_unary[step_off + size_t(j)];
                const uint cand_row = Dflash2SelectorHelpers::boundCodebookRow(cand_tok, vocab_size);
                const device bfloat* s_row = succ + size_t(cand_row) * size_t(RANK);
                float acc = 0.0f;
                acc += ph0 * float(s_row[lane + 0u]);
                acc += ph1 * float(s_row[lane + 32u]);
                acc += ph2 * float(s_row[lane + 64u]);
                acc += ph3 * float(s_row[lane + 96u]);
                acc += ph4 * float(s_row[lane + 128u]);
                acc += ph5 * float(s_row[lane + 160u]);
                acc += ph6 * float(s_row[lane + 192u]);
                acc += ph7 * float(s_row[lane + 224u]);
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
                int ord[64];
                float sv[64];
                for (int j = 0; j < K; ++j) {
                    ord[j] = j;
                    sv[j] = sm.tg_scores[j];
                }
                for (int i = 1; i < K; ++i) {
                    const float kv = sv[i];
                    const int ki = ord[i];
                    int pos = i - 1;
                    while (pos >= 0 && (kv > sv[pos] || (kv == sv[pos] && ki < ord[pos]))) {
                        sv[pos + 1] = sv[pos];
                        ord[pos + 1] = ord[pos];
                        pos -= 1;
                    }
                    sv[pos + 1] = kv;
                    ord[pos + 1] = ki;
                }
                const int n_keep_k = (TOP_K > 0 && TOP_K < K) ? TOP_K : K;
                int n_keep = n_keep_k;
                if (top_p < 1.0f && n_keep_k > 1) {
                    const float mx = sv[0];
                    if (isfinite(mx)) {
                        float sp_sum = 0.0f;
                        float sp_e[64];
                        for (int i = 0; i < n_keep_k; ++i) {
                            const float e = isfinite(sv[i]) ? exp(sv[i] - mx) : 0.0f;
                            sp_e[i] = e;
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
                                cum += sp_e[i] * inv_sp;
                            }
                            n_keep = max(1, cut);
                        }
                    }
                }
                const float mx_keep = sv[0];
                const float min_thresh = (min_p > 0.0f && isfinite(mx_keep)) ? (mx_keep + log(min_p)) : -INFINITY;
                float kept[64];
                for (int j = 0; j < K; ++j) kept[j] = 0.0f;
                float sum_e = 0.0f;
                if (isfinite(mx_keep)) {
                    for (int i = 0; i < n_keep; ++i) {
                        if (isfinite(sv[i]) && sv[i] >= min_thresh) {
                            const float e = exp(sv[i] - mx_keep);
                            kept[ord[i]] = e;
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
                    sm.tg_probs[j] = (inv_s > 0.0f) ? (kept[j] * inv_s) : (j == ord[0] ? 1.0f : 0.0f);
                }
                // `base_seed` is already per-request (`op_seeds[bi]`), so draw depends only on
                // `(base_seed, t)` and is invariant to batch slot `bi` (bit-identical for solo `bi == 0`).
                ulong z = base_seed + ulong(t) * 0x9E3779B97F4A7C15UL;
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
                z = z ^ (z >> 31);
                const float u_draw = float(z >> 40) * (1.0f / 16777216.0f);
                float cdf = 0.0f;
                int last_nz = ord[0];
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

struct Dflash2OverlapVerdictCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() { return 0u; }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        if (QS_HW_LANE_ID() != 0u) return;
        const int W = int(p.qs__op_w_len);
        const int P = int(p.qs__op_p_len);
        const int Q = int(p.qs__op_q_len);

        const device int* want = b.qs__op_want;
        const device int* tree = b.qs__op_tree;

        const int max_accept = p.qs__op_max_accept;
        const int vocab = p.qs__op_vocab;
        int cur = 0;
        int len = 1;
        int ok = 1;
        int nxt = want[0];
        if (nxt < 0 || nxt >= vocab) ok = 0;
        b.qs__op_path[0] = 0;
        while (ok != 0 && len - 1 < max_accept) {
            int found = -1;
            for (int c = cur + 1; c < W; ++c) {
                if (tree[W + c] == cur && tree[c] == nxt) {
                    found = c;
                    break;
                }
            }
            if (found < 0) break;
            if (tree[2 * W + found] != 0) break;
            if (len < P) b.qs__op_path[len] = found;
            len += 1;
            cur = found;
            nxt = want[cur];
            if (nxt < 0 || nxt >= vocab) ok = 0;
        }
        if (len > P) ok = 0;
        for (int i = len; i < P; ++i) b.qs__op_path[i] = cur;
        const int lc = (len < P) ? len : P;
        b.qs__op_info[0] = len;
        b.qs__op_info[1] = cur;
        b.qs__op_info[2] = nxt;
        b.qs__op_info[3] = ok;
        const int window = p.qs__op_window;
        const int cur_ctx_len = p.qs__op_cur_ctx_len;
        const int total_len = cur_ctx_len + lc;
        const int drop = (total_len > window) ? (total_len - window) : 0;
        const int next_ctx_len = (total_len < window) ? total_len : window;
        const int next_skip = (next_ctx_len >= window) ? 1 : 0;
        const int next_eff = next_ctx_len - next_skip;
        b.qs__op_pos[0] = p.qs__op_p0 + len;
        b.qs__op_meta[0] = (p.qs__op_head + drop + next_skip) % p.qs__op_cap;
        b.qs__op_meta[1] = next_eff;
        b.qs__op_meta[2] = p.qs__op_cap;
        b.qs__op_meta[3] = p.qs__op_kps;
        b.qs__op_meta[4] = window;
        const int safe_nxt = (ok != 0) ? nxt : 0;
        b.qs__op_ids[0] = safe_nxt;
        for (int i = 1; i < Q; ++i) b.qs__op_ids[i] = p.qs__op_mask_token;
        b.qs__op_aid[0] = safe_nxt;
        b.qs__op_vidx[0] = ((lc < p.qs__op_n_chains) ? lc : p.qs__op_n_chains) - 1;
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_DFLASH2_SELECTOR_CORE_QKH_HPP
