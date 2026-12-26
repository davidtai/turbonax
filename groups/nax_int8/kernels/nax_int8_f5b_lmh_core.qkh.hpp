// SPDX-License-Identifier: Apache-2.0
// Caller-backed LM-head cores for Package E F5b (`groups/nax_int8/`, `src/w8a8/hint8_decode.metal`):
//   - `Hint8BlockArgmaxCore`       (STEP 6: calls `NaxInt8GemvCore::compute_rpt{1,2}_accum` + `tnx_lmh_tg_argmax_finalize`)
//   - `Hint8BlockArgmaxReduceCore` (STEP 7: stage-2 shard reduction -> `pmass [M, shards, 4]`)
//   - `Hint8ToQ4G64Core`           (STEP 9: HINT8 -> symmetric Q4-G64 weight conversion)
//   - `Q4G64BlockArgmaxCore`       (STEP 10: shares `tnx_q4_g64_gemv_acc` + `tnx_lmh_tg_argmax_finalize`)
//   - `Q4G64TopKPass1Core`         (STEP 12: shares `tnx_q4_g64_gemv_acc`, Top-K + LSE Pass 1)
//   - `Q4G64TopKPass2Core`         (STEP 13: Top-K + LSE Pass 2, scalar SSA top-8, 0 allocas)
//   - `Q2G64FastMergeCore`         (STEP 16: fast no-rerank Q2-G64 greedy argmax merge, 0 allocas)
// Zero nonfinite-lint calls; zero duplicated GEMV K-loops.

#ifndef QS_NAX_INT8_F5B_LMH_CORE_QKH_HPP
#define QS_NAX_INT8_F5B_LMH_CORE_QKH_HPP

#include "nax_int8/nax_int8_f5a_gemv_core.qkh.hpp"
#include "nax_int8/nax_int8_f5b_common.qkh.hpp"
#include "nax_bf16/q4_decode_word8.qkh.hpp"

namespace qs_hooks {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
// Shared Q4-G64 GEMV dot-product helper (STEP 10 & STEP 12, zero duplication).
// Parameterized on `AccBank` (`qs_gemv_ssa_bank<1>` for BM=1 -> 0 allocas, `qs_gemv_arr_view<16>` for BM=16).
template <typename XT, typename AccBank, typename Bindings>
static QS_DEVICE QS_FORCEINLINE void tnx_q4_g64_gemv_acc(
    QS_CONST_REF(Bindings) b,
    int n_safe,
    int K,
    int M,
    int lk,
    thread AccBank& acc
) {
    const int nb = K / 256;
    const int ng64 = K / 64;
    const device uchar* w_row = b.qs__op_wq_q4 + size_t(n_safe) * size_t(K / 2);
    const device half* ws_row = reinterpret_cast<const device half*>(b.qs__op_ws_q4) + size_t(n_safe) * size_t(ng64);
    const device XT* x_rot = reinterpret_cast<const device XT*>(b.qs__op_x_rot);

    const ushort4 q4_mask_h = ushort4(0x6400u);
    const half4 q4_bias_h = half4(1032.0h);

    acc.zero(M);

    if (nb > 0) {
        const int k_init = lk * 32;
        uint4 pw_cur = *reinterpret_cast<const device uint4*>(w_row + (k_init >> 1));
        float ws_cur = float(ws_row[lk >> 1]);
        for (int blk = 0; blk < nb; ++blk) {
            uint4 pw_nxt = uint4(0u);
            float ws_nxt = 0.0f;
            if (blk + 1 < nb) {
                const int k_nxt = (blk + 1) * 256 + lk * 32;
                pw_nxt = *reinterpret_cast<const device uint4*>(w_row + (k_nxt >> 1));
                ws_nxt = float(ws_row[(blk + 1) * 4 + (lk >> 1)]);
            }
            const qs_q4_word8_pair<half4> p0 = qs_q4_decode_word8<half4>(pw_cur.x, q4_mask_h, q4_bias_h);
            const qs_q4_word8_pair<half4> p1 = qs_q4_decode_word8<half4>(pw_cur.y, q4_mask_h, q4_bias_h);
            const qs_q4_word8_pair<half4> p2 = qs_q4_decode_word8<half4>(pw_cur.z, q4_mask_h, q4_bias_h);
            const qs_q4_word8_pair<half4> p3 = qs_q4_decode_word8<half4>(pw_cur.w, q4_mask_h, q4_bias_h);
            const half4 w0 = p0.lo, w1 = p0.hi, w2 = p1.lo, w3 = p1.hi;
            const half4 w4 = p2.lo, w5 = p2.hi, w6 = p3.lo, w7 = p3.hi;
            const int k = blk * 256 + lk * 32;
            acc.for_each(M, [&](int m, thread float* a) __attribute__((always_inline)) {
                const device metal::vec<XT, 4>* xp = reinterpret_cast<const device metal::vec<XT, 4>*>(
                    x_rot + size_t(m) * size_t(K) + size_t(k)
                );
                half4 ha = w0 * half4(xp[0]);
                ha = metal::fma(w1, half4(xp[1]), ha);
                ha = metal::fma(w2, half4(xp[2]), ha);
                ha = metal::fma(w3, half4(xp[3]), ha);
                ha = metal::fma(w4, half4(xp[4]), ha);
                ha = metal::fma(w5, half4(xp[5]), ha);
                ha = metal::fma(w6, half4(xp[6]), ha);
                ha = metal::fma(w7, half4(xp[7]), ha);
                const float d = float(ha.x) + float(ha.y) + float(ha.z) + float(ha.w);
                *a = metal::fma(d, ws_cur, *a);
            });
            pw_cur = pw_nxt;
            ws_cur = ws_nxt;
        }
    }

    acc.for_each(M, [&](int, thread float* a) __attribute__((always_inline)) {
        *a += metal::simd_shuffle_xor(*a, ushort(1));
        *a += metal::simd_shuffle_xor(*a, ushort(2));
        *a += metal::simd_shuffle_xor(*a, ushort(4));
    });
}
#endif

// ── Caller-backed F5b Loaders & Stores (`x_rot` is `f16` across all v1 LM-head entry points) ──
struct LmhXRotF16Bm1Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kMaxM = 1;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return qs_f16_to_f32(ctx.qs__op_x_rot[ctx.col_idx]); }
};
struct LmhXRotF16Bm16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kMaxM = 16;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return qs_f16_to_f32(ctx.qs__op_x_rot[ctx.col_idx]); }
};

struct LmhOutVLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return ctx.qs__op_out_v[ctx.col_idx]; }
};

struct LmhWqI8Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return (float)ctx.qs__op_wq[ctx.col_idx]; }
};

struct LmhOutVStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_out_v[ctx.col_idx] = v;
        return v;
    }
};

struct LmhPmassStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_pmass[ctx.col_idx] = v;
        return v;
    }
};

struct LmhQ4Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u8 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_u8 o = (qs_u8)v;
        ctx.qs__op_wq_q4[ctx.col_idx] = o;
        return o;
    }
};

struct LmhTopIdsStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_i32 o = (qs_i32)v;
        ctx.qs__op_top_ids[ctx.col_idx] = o;
        return o;
    }
};

} // namespace qs_hooks

namespace qs_cores {

// =============================================================================
// Core 1: Hint8BlockArgmaxCore (`src/w8a8/hint8_decode.metal` STEP 6)
// Calls `NaxInt8GemvCore::compute_rpt{1,2}_accum` directly (zero K-loop copy!)
// and finishes via shared `qs_hooks::tnx_lmh_tg_argmax_finalize`.
// =============================================================================
struct Hint8BlockArgmaxCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return (Binding::in_t::kMaxM == 1) ? 64u : 1024u; // BM * 8 * (4 + 4)
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <int kMaxM, int B_BLK, typename AccBank, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_bblk(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem,
        thread AccBank& acc0,
        thread AccBank& acc1,
        int tgid,
        uint sgi,
        uint lane
    ) {
        constexpr int LPR = B_BLK / 16;
        const int K = int(tnx_fc_n8g_k);
        const int N_TOT = int(tnx_fc_n8g_n);
        const int VOCAB = int(tnx_fc_lmh_vocab);
        int m_fc = 1;
        if constexpr (kMaxM > 1) m_fc = int(tnx_fc_n8g_m);
        const int M = (m_fc < kMaxM) ? m_fc : kMaxM;
        const bool is_row = (tnx_fc_n8g_row != 0u);
        const bool has_mask = (tnx_fc_lmh_has_mask != 0u);
        const uint out_dt_code = tnx_fc_lmh_out_dt;
        const uint fast_mode = tnx_fc_n8g_fast; // 0: nsg8 rpt1, 1: nsg4 rpt2, 2: nsg8 rpt2, 3: nsg4 pair1
        const int NSG = (fast_mode == 1u || fast_mode == 3u) ? 4 : 8;
        const int RPT = (fast_mode == 1u || fast_mode == 2u) ? 2 : 1;
        const bool pair_mode = (fast_mode == 3u);
        const uint tid = sgi * 32u + lane;
        const int lk = int(lane) & (LPR - 1);
        const device half* x_rot = reinterpret_cast<const device half*>(b.qs__op_x_rot);

        int n_row0 = 0, n_row1 = 0;
        bool live0 = false, live1 = false;
        if (RPT == 2) {
            Hint8F5aGemvCore::compute_rpt2_accum<half, kMaxM, B_BLK>(
                b, x_rot, acc0, acc1, M, VOCAB, N_TOT, K, NSG, is_row, uint(tgid), sgi, lane, n_row0, n_row1, live0, live1
            );
        } else {
            Hint8F5aGemvCore::compute_rpt1_accum<half, B_BLK>(
                b, x_rot, acc0, M, VOCAB, N_TOT, K, NSG, is_row, pair_mode, uint(tgid), sgi, lane, n_row0, live0
            );
        }

        const uint cap_bits = p.qs__op_softcap_bits;
        const uint inv_cap_bits = p.qs__op_inv_softcap_bits;
        const bool masked0 = (lk == 0 && live0 && has_mask) ? (b.qs__op_mask[n_row0] != 0u) : false;
        const bool active0 = (lk == 0) && live0 && !masked0;
        const float ws_r0 = (is_row && active0) ? float(b.qs__op_ws[n_row0]) : 1.0f;
        const bool masked1 = (RPT == 2 && lk == 0 && live1 && has_mask) ? (b.qs__op_mask[n_row1] != 0u) : false;
        const bool active1 = (RPT == 2) && (lk == 0) && live1 && !masked1;
        const float ws_r1 = (is_row && active1) ? float(b.qs__op_ws[n_row1]) : 1.0f;

        qs_hooks::tnx_lmh_tg_argmax_finalize<kMaxM, LPR>(
            b, smem, M, NSG, tgid, sgi, lane, tid,
            [&](int m, thread float* bv, thread int* bi) __attribute__((always_inline)) {
                if (active0) {
                    const float a0 = qs_hooks::tnx_lmh_bank_get(acc0, m);
                    const float raw_acc = is_row ? (a0 * ws_r0) : a0;
                    const float cval = qs_hooks::tnx_lmh_round_cap(raw_acc, out_dt_code, cap_bits, inv_cap_bits);
                    if (!qs_hooks::tnx_lmh_isnan(cval) && cval != -INFINITY) {
                        if (cval > *bv || (cval == *bv && n_row0 < *bi)) { *bv = cval; *bi = n_row0; }
                    }
                }
                if (active1) {
                    const float a1 = qs_hooks::tnx_lmh_bank_get(acc1, m);
                    const float raw_acc = is_row ? (a1 * ws_r1) : a1;
                    const float cval = qs_hooks::tnx_lmh_round_cap(raw_acc, out_dt_code, cap_bits, inv_cap_bits);
                    if (!qs_hooks::tnx_lmh_isnan(cval) && cval != -INFINITY) {
                        if (cval > *bv || (cval == *bv && n_row1 < *bi)) { *bv = cval; *bi = n_row1; }
                    }
                }
            }
        );
    }

    template <int kMaxM, typename AccBank, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_dispatch(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem,
        thread AccBank& acc0,
        thread AccBank& acc1,
        int tgid,
        uint sgi,
        uint lane
    ) {
        if (tnx_fc_n8g_bblk == 64u) run_bblk<kMaxM, 64>(b, p, smem, acc0, acc1, tgid, sgi, lane);
        else if (tnx_fc_n8g_bblk == 128u) run_bblk<kMaxM, 128>(b, p, smem, acc0, acc1, tgid, sgi, lane);
        else run_bblk<kMaxM, 256>(b, p, smem, acc0, acc1, tgid, sgi, lane);
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        constexpr int kMaxM = Binding::in_t::kMaxM;
        const int tgid = int(QS_BLOCK_IDX_X());
        const uint sgi = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        if constexpr (kMaxM == 1) {
            qs_gemv_ssa_bank<1> acc0, acc1;
            run_dispatch<1>(b, p, smem, acc0, acc1, tgid, sgi, lane);
        } else {
            float b0[kMaxM], b1[kMaxM];
            qs_gemv_arr_view<kMaxM> acc0{ b0 }, acc1{ b1 };
            run_dispatch<kMaxM>(b, p, smem, acc0, acc1, tgid, sgi, lane);
        }
#else
        (void)b; (void)p; (void)smem;
#endif
    }
};

// =============================================================================
// Core 2: Hint8BlockArgmaxReduceCore (`src/w8a8/hint8_decode.metal` STEP 7)
// =============================================================================
struct Hint8BlockArgmaxReduceCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() { return 64u; }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        const int VOCAB = int(tnx_fc_lmh_vocab);
        const uint NUM_TGS = tnx_fc_lmh_num_tgs;
        const uint SHARDS = tnx_fc_lmh_shards;

        const uint m = uint(QS_BLOCK_IDX_Y());
        const uint shard = uint(QS_BLOCK_IDX_X());
        const uint sg = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        const uint tid = sg * 32u + lane;

        const uint chunk = (NUM_TGS + SHARDS - 1u) / SHARDS;
        const uint lo = shard * chunk;
        const uint hi = qs_hooks::tnx_lmh_umin(NUM_TGS, lo + chunk);
        const size_t row_off = size_t(m) * size_t(NUM_TGS);

        float bv = -INFINITY;
        int bi = VOCAB;
        for (uint col = lo + tid; col < hi; col += 256u) {
            const float v = b.qs__op_out_v[row_off + col];
            const int id = b.qs__op_out_i[row_off + col];
            if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
        }
        for (ushort off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_xor(bv, off);
            const int oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }

        threadgroup float* tg_mx = reinterpret_cast<threadgroup float*>(smem);
        threadgroup int* tg_id = reinterpret_cast<threadgroup int*>(tg_mx + 8);
        if (lane == 0u) {
            tg_mx[sg] = bv;
            tg_id[sg] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float gmx = tg_mx[0];
            int gid = tg_id[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (tg_mx[s] > gmx || (tg_mx[s] == gmx && tg_id[s] < gid)) {
                    gmx = tg_mx[s];
                    gid = tg_id[s];
                }
            }
            const size_t at = (size_t(m) * size_t(SHARDS) + size_t(shard)) * 4u;
            b.qs__op_pmass[at + 0u] = gmx;
            b.qs__op_pmass[at + 1u] = 0.0f;
            b.qs__op_pmass[at + 2u] = 0.0f;
            b.qs__op_pmass[at + 3u] = as_type<float>(gid);
        }
        (void)p;
#else
        (void)b; (void)p; (void)smem;
#endif
    }
};

// =============================================================================
// Core 3: Hint8ToQ4G64Core (`src/w8a8/hint8_decode.metal` STEP 9, 0 allocas)
// =============================================================================
struct Hint8ToQ4G64Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() { return 0u; }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        const int N = int(tnx_fc_n8g_n);
        const int K = int(tnx_fc_n8g_k);
        const int n_g64 = K / 64;
        const size_t total_g = size_t(N) * size_t(n_g64);
        const size_t idx = size_t(QS_BLOCK_IDX_X()) * 256u + size_t(uint(QS_HW_WARP_ID()) * 32u + uint(QS_HW_LANE_ID()));
        if (idx >= total_g) return;

        const int n = int(idx / size_t(n_g64));
        const int g64 = int(idx % size_t(n_g64));
        const device uint4* win = reinterpret_cast<const device uint4*>(
            b.qs__op_wq + size_t(n) * size_t(K) + size_t(g64) * 64u
        );
        const uint4 v0 = win[0], v1 = win[1], v2 = win[2], v3 = win[3];

        auto max_u32 = [](int ma, uint w) __attribute__((always_inline)) -> int {
            const char4 c = as_type<char4>(w);
            ma = qs_hooks::tnx_lmh_imax(ma, abs(int(c.x)));
            ma = qs_hooks::tnx_lmh_imax(ma, abs(int(c.y)));
            ma = qs_hooks::tnx_lmh_imax(ma, abs(int(c.z)));
            ma = qs_hooks::tnx_lmh_imax(ma, abs(int(c.w)));
            return ma;
        };
        int max_abs = 0;
        max_abs = max_u32(max_abs, v0.x); max_abs = max_u32(max_abs, v0.y);
        max_abs = max_u32(max_abs, v0.z); max_abs = max_u32(max_abs, v0.w);
        max_abs = max_u32(max_abs, v1.x); max_abs = max_u32(max_abs, v1.y);
        max_abs = max_u32(max_abs, v1.z); max_abs = max_u32(max_abs, v1.w);
        max_abs = max_u32(max_abs, v2.x); max_abs = max_u32(max_abs, v2.y);
        max_abs = max_u32(max_abs, v2.z); max_abs = max_u32(max_abs, v2.w);
        max_abs = max_u32(max_abs, v3.x); max_abs = max_u32(max_abs, v3.y);
        max_abs = max_u32(max_abs, v3.z); max_abs = max_u32(max_abs, v3.w);

        const float s_blk = float(b.qs__op_ws[size_t(g64 >> 2) * size_t(N) + size_t(n)]);
        const float s_q4 = (max_abs > 0) ? (float(max_abs) / 7.0f) * s_blk : 0.0f;
        const float inv_s = (max_abs > 0) ? (7.0f / float(max_abs)) : 0.0f;
        reinterpret_cast<device half*>(b.qs__op_ws_q4)[size_t(n) * size_t(n_g64) + size_t(g64)] = half(s_q4);

        auto pack_pair = [&](uint wa, uint wb) __attribute__((always_inline)) -> uint {
            const char4 ca = as_type<char4>(wa);
            const char4 cb = as_type<char4>(wb);
            const uint q0 = uint(qs_hooks::tnx_lmh_clamp_i(int(rint(float(ca.x) * inv_s)), -7, 7) + 8);
            const uint q1 = uint(qs_hooks::tnx_lmh_clamp_i(int(rint(float(ca.y) * inv_s)), -7, 7) + 8);
            const uint q2 = uint(qs_hooks::tnx_lmh_clamp_i(int(rint(float(ca.z) * inv_s)), -7, 7) + 8);
            const uint q3 = uint(qs_hooks::tnx_lmh_clamp_i(int(rint(float(ca.w) * inv_s)), -7, 7) + 8);
            const uint q4 = uint(qs_hooks::tnx_lmh_clamp_i(int(rint(float(cb.x) * inv_s)), -7, 7) + 8);
            const uint q5 = uint(qs_hooks::tnx_lmh_clamp_i(int(rint(float(cb.y) * inv_s)), -7, 7) + 8);
            const uint q6 = uint(qs_hooks::tnx_lmh_clamp_i(int(rint(float(cb.z) * inv_s)), -7, 7) + 8);
            const uint q7 = uint(qs_hooks::tnx_lmh_clamp_i(int(rint(float(cb.w) * inv_s)), -7, 7) + 8);
            return q0 | (q1 << 4) | (q2 << 8) | (q3 << 12) |
                   (q4 << 16) | (q5 << 20) | (q6 << 24) | (q7 << 28);
        };
        device uint4* wout = reinterpret_cast<device uint4*>(
            b.qs__op_wq_q4 + size_t(n) * size_t(K / 2) + size_t(g64) * 32u
        );
        wout[0] = uint4(pack_pair(v0.x, v0.y), pack_pair(v0.z, v0.w), pack_pair(v1.x, v1.y), pack_pair(v1.z, v1.w));
        wout[1] = uint4(pack_pair(v2.x, v2.y), pack_pair(v2.z, v2.w), pack_pair(v3.x, v3.y), pack_pair(v3.z, v3.w));
        (void)p;
#else
        (void)b; (void)p;
#endif
    }
};

// =============================================================================
// Core 4: Q4G64BlockArgmaxCore (`src/w8a8/hint8_decode.metal` STEP 10)
// Shares `tnx_q4_g64_gemv_acc` + `tnx_lmh_tg_argmax_finalize`.
// =============================================================================
struct Q4G64BlockArgmaxCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return (Binding::in_t::kMaxM == 1) ? 64u : 1024u;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <int kMaxM, typename AccBank, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_impl(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem,
        thread AccBank& acc,
        int tgid,
        uint sgi,
        uint lane
    ) {
        constexpr int NSG = 8, LPR = 8, ROWS_SG = 4, BN = 32;
        const int K = int(tnx_fc_n8g_k);
        const int VOCAB = int(tnx_fc_lmh_vocab);
        int m_fc = 1;
        if constexpr (kMaxM > 1) m_fc = int(tnx_fc_n8g_m);
        const int M = (m_fc < kMaxM) ? m_fc : kMaxM;
        const bool has_mask = (tnx_fc_lmh_has_mask != 0u);
        const uint out_dt_code = tnx_fc_lmh_out_dt;

        const uint tid = sgi * 32u + lane;
        const int row_in_sg = int(lane) / LPR;
        const int lk = int(lane) & (LPR - 1);
        const int n = tgid * BN + int(sgi) * ROWS_SG + row_in_sg;
        const bool live_n = (n < VOCAB);
        const int n_safe = live_n ? n : (VOCAB - 1);

        qs_hooks::tnx_q4_g64_gemv_acc<half>(b, n_safe, K, M, lk, acc);

        bool masked = false;
        if (lk == 0 && live_n && has_mask) masked = (b.qs__op_mask[n] != 0u);
        const bool active = (lk == 0) && live_n && !masked;
        const uint cap_bits = p.qs__op_softcap_bits;
        const uint inv_cap_bits = p.qs__op_inv_softcap_bits;

        qs_hooks::tnx_lmh_tg_argmax_finalize<kMaxM, LPR>(
            b, smem, M, NSG, tgid, sgi, lane, tid,
            [&](int m, thread float* bv, thread int* bi) __attribute__((always_inline)) {
                if (active) {
                    const float cval = qs_hooks::tnx_lmh_round_cap(qs_hooks::tnx_lmh_bank_get(acc, m), out_dt_code, cap_bits, inv_cap_bits);
                    if (!qs_hooks::tnx_lmh_isnan(cval) && cval != -INFINITY) { *bv = cval; *bi = n; }
                }
            }
        );
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        constexpr int kMaxM = Binding::in_t::kMaxM;
        const int tgid = int(QS_BLOCK_IDX_X());
        const uint sgi = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        if constexpr (kMaxM == 1) {
            qs_gemv_ssa_bank<1> acc;
            run_impl<1>(b, p, smem, acc, tgid, sgi, lane);
        } else {
            float buf[kMaxM];
            qs_gemv_arr_view<kMaxM> acc{ buf };
            run_impl<kMaxM>(b, p, smem, acc, tgid, sgi, lane);
        }
#else
        (void)b; (void)p; (void)smem;
#endif
    }
};

// =============================================================================
// Core 5: Q4G64TopKPass1Core (`src/w8a8/hint8_decode.metal` STEP 12)
// =============================================================================
struct Q4G64TopKPass1Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return (Binding::in_t::kMaxM == 1) ? 256u : 4096u; // BM * 32 * (4 + 4)
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <int kMaxM, typename AccBank, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_impl(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem,
        thread AccBank& acc,
        int tgid,
        uint sgi,
        uint lane
    ) {
        using namespace metal;
        constexpr int NSG = 8, LPR = 8, ROWS_SG = 4, BN = 32;
        const int K = int(tnx_fc_n8g_k);
        const int VOCAB = int(tnx_fc_lmh_vocab);
        const int NUM_TGS = int(tnx_fc_lmh_num_tgs);
        const int TOPK = int(tnx_fc_lmh_topk);
        int m_fc = 1;
        if constexpr (kMaxM > 1) m_fc = int(tnx_fc_n8g_m);
        const int M = (m_fc < kMaxM) ? m_fc : kMaxM;
        const bool has_mask = (tnx_fc_lmh_has_mask != 0u);
        const uint out_dt_code = tnx_fc_lmh_out_dt;

        const int row_in_sg = int(lane) / LPR;
        const int lk = int(lane) & (LPR - 1);
        const int n = tgid * BN + int(sgi) * ROWS_SG + row_in_sg;
        const bool live_n = (n < VOCAB);
        const int n_safe = live_n ? n : (VOCAB - 1);

        qs_hooks::tnx_q4_g64_gemv_acc<half>(b, n_safe, K, M, lk, acc);

        bool masked = false;
        if (lk == 0 && live_n && has_mask) masked = (b.qs__op_mask[n] != 0u);
        const bool active = (lk == 0) && live_n && !masked;
        const int tg_row = int(sgi) * ROWS_SG + row_in_sg;
        const uint cap_bits = p.qs__op_softcap_bits;
        const uint inv_cap_bits = p.qs__op_inv_softcap_bits;

        threadgroup float* tg_v = reinterpret_cast<threadgroup float*>(smem);
        threadgroup int* tg_i = reinterpret_cast<threadgroup int*>(tg_v + M * 32);
        if (lk == 0) {
            acc.for_each(M, [&](int m, thread float* a) __attribute__((always_inline)) {
                float val = -INFINITY;
                int idx = VOCAB;
                if (active) {
                    const float cval = qs_hooks::tnx_lmh_round_cap(*a, out_dt_code, cap_bits, inv_cap_bits);
                    if (!qs_hooks::tnx_lmh_isnan(cval) && cval != -INFINITY) { val = cval; idx = n; }
                }
                tg_v[m * 32 + tg_row] = val;
                tg_i[m * 32 + tg_row] = idx;
            });
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int m = int(sgi); m < M; m += NSG) {
            float v = tg_v[m * 32 + int(lane)];
            int id = tg_i[m * 32 + int(lane)];
            const float bmax = qs_hooks::tnx_lmh_simd_fmax(v);
            const float term = (v > -INFINITY && bmax > -INFINITY) ? exp(v - bmax) : 0.0f;
            const float bsum = simd_sum(term);
            const size_t ms_idx = size_t(m) * size_t(NUM_TGS) + size_t(tgid);
            if (lane == 0u) {
                b.qs__op_out_max[ms_idx] = bmax;
                b.qs__op_out_sum[ms_idx] = bsum;
            }
            const size_t base_k = ms_idx * size_t(TOPK);
            for (int r = 0; r < TOPK; ++r) {
                const float best = qs_hooks::tnx_lmh_simd_fmax(v);
                const uint win = qs_hooks::tnx_lmh_simd_umin((v == best) ? lane : 64u);
                const int bid = simd_shuffle(id, ushort(win & 31u));
                if (lane == 0u) {
                    b.qs__op_out_v[base_k + size_t(r)] = best;
                    b.qs__op_out_i[base_k + size_t(r)] = bid;
                }
                if (lane == win) { v = -INFINITY; id = VOCAB; }
            }
        }
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        constexpr int kMaxM = Binding::in_t::kMaxM;
        const int tgid = int(QS_BLOCK_IDX_X());
        const uint sgi = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        if constexpr (kMaxM == 1) {
            qs_gemv_ssa_bank<1> acc;
            run_impl<1>(b, p, smem, acc, tgid, sgi, lane);
        } else {
            float buf[kMaxM];
            qs_gemv_arr_view<kMaxM> acc{ buf };
            run_impl<kMaxM>(b, p, smem, acc, tgid, sgi, lane);
        }
#else
        (void)b; (void)p; (void)smem;
#endif
    }
};

// =============================================================================
// Core 6: Q4G64TopKPass2Core (`src/w8a8/hint8_decode.metal` STEP 13, 0 allocas)
// =============================================================================
struct Q4G64TopKPass2Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() { return 576u; }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        const int VOCAB = int(tnx_fc_lmh_vocab);
        const int NUM_TGS = int(tnx_fc_lmh_num_tgs);
        const int TOPK = int(tnx_fc_lmh_topk);

        const uint m = uint(QS_BLOCK_IDX_Y());
        const uint sgi = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        const uint tid = sgi * 32u + lane;

        float lv0 = -INFINITY, lv1 = -INFINITY, lv2 = -INFINITY, lv3 = -INFINITY;
        float lv4 = -INFINITY, lv5 = -INFINITY, lv6 = -INFINITY, lv7 = -INFINITY;
        int li0 = VOCAB, li1 = VOCAB, li2 = VOCAB, li3 = VOCAB;
        int li4 = VOCAB, li5 = VOCAB, li6 = VOCAB, li7 = VOCAB;
        float cur_m = -INFINITY;
        float cur_s = 0.0f;

#define S13_INS(IDX_, LV_, LI_)                                              \
        if ((IDX_) < TOPK) {                                                 \
            const bool gt_ = (c > (LV_)) || (c == (LV_) && ci < (LI_));      \
            const float tv_ = (LV_);                                         \
            const int ti_ = (LI_);                                           \
            (LV_) = gt_ ? c : tv_;                                           \
            (LI_) = gt_ ? ci : ti_;                                          \
            c = gt_ ? tv_ : c;                                               \
            ci = gt_ ? ti_ : ci;                                             \
        }

        const size_t row_off = size_t(m) * size_t(NUM_TGS);
        for (uint col = tid; col < uint(NUM_TGS); col += 256u) {
            const size_t ms_idx = row_off + size_t(col);
            const float bm = b.qs__op_out_max[ms_idx];
            const float bs = b.qs__op_out_sum[ms_idx];
            if (bm > -INFINITY && bs > 0.0f) {
                if (cur_m == -INFINITY) {
                    cur_m = bm; cur_s = bs;
                } else if (bm > cur_m) {
                    cur_s = cur_s * exp(cur_m - bm) + bs;
                    cur_m = bm;
                } else {
                    cur_s += bs * exp(bm - cur_m);
                }
            }

            const size_t base_k = ms_idx * size_t(TOPK);
            for (int r = 0; r < TOPK; ++r) {
                float c = b.qs__op_out_v[base_k + size_t(r)];
                int ci = b.qs__op_out_i[base_k + size_t(r)];
                const float last_v = (TOPK == 1) ? lv0 : (TOPK == 2) ? lv1 : (TOPK == 3) ? lv2 :
                                     (TOPK == 4) ? lv3 : (TOPK == 5) ? lv4 : (TOPK == 6) ? lv5 :
                                     (TOPK == 7) ? lv6 : lv7;
                const int last_i = (TOPK == 1) ? li0 : (TOPK == 2) ? li1 : (TOPK == 3) ? li2 :
                                   (TOPK == 4) ? li3 : (TOPK == 5) ? li4 : (TOPK == 6) ? li5 :
                                   (TOPK == 7) ? li6 : li7;
                if (!(c > last_v || (c == last_v && ci < last_i))) break;
                S13_INS(0, lv0, li0); S13_INS(1, lv1, li1); S13_INS(2, lv2, li2); S13_INS(3, lv3, li3);
                S13_INS(4, lv4, li4); S13_INS(5, lv5, li5); S13_INS(6, lv6, li6); S13_INS(7, lv7, li7);
            }
        }
#undef S13_INS

        threadgroup float* tg_m = reinterpret_cast<threadgroup float*>(smem);
        threadgroup float* tg_s = tg_m + 8;
        threadgroup float* sv = tg_s + 8;
        threadgroup int* si = reinterpret_cast<threadgroup int*>(sv + 64);

        const float sg_m = qs_hooks::tnx_lmh_simd_fmax(cur_m);
        const float sg_s = simd_sum((cur_m > -INFINITY && sg_m > -INFINITY) ? (cur_s * exp(cur_m - sg_m)) : 0.0f);
        if (lane == 0u) {
            tg_m[sgi] = sg_m;
            tg_s[sgi] = sg_s;
        }

        for (int r = 0; r < TOPK; ++r) {
            const float best = qs_hooks::tnx_lmh_simd_fmax(lv0);
            const uint best_idu = qs_hooks::tnx_lmh_simd_umin((lv0 == best) ? uint(li0) : 0xFFFFFFFFu);
            const uint win = qs_hooks::tnx_lmh_simd_umin((lv0 == best && uint(li0) == best_idu) ? lane : 64u);
            if (lane == 0u) {
                sv[sgi * uint(TOPK) + uint(r)] = best;
                si[sgi * uint(TOPK) + uint(r)] = int(best_idu);
            }
            if (lane == win) {
                lv0 = lv1; li0 = li1; lv1 = lv2; li1 = li2;
                lv2 = lv3; li2 = li3; lv3 = lv4; li3 = li4;
                lv4 = lv5; li4 = li5; lv5 = lv6; li5 = li6;
                lv6 = lv7; li6 = li7; lv7 = -INFINITY; li7 = VOCAB;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi != 0u) return;

        const float tm = (lane < 8u) ? tg_m[lane] : -INFINITY;
        const float ts = (lane < 8u) ? tg_s[lane] : 0.0f;
        const float gm = qs_hooks::tnx_lmh_simd_fmax(tm);
        const float gs = simd_sum((tm > -INFINITY && gm > -INFINITY) ? (ts * exp(tm - gm)) : 0.0f);
        const float lse = (gm > -INFINITY && gs > 0.0f) ? (gm + log(gs)) : 0.0f;

        lv0 = (lane < 8u && 0 < TOPK) ? sv[lane * uint(TOPK) + 0u] : -INFINITY;
        lv1 = (lane < 8u && 1 < TOPK) ? sv[lane * uint(TOPK) + 1u] : -INFINITY;
        lv2 = (lane < 8u && 2 < TOPK) ? sv[lane * uint(TOPK) + 2u] : -INFINITY;
        lv3 = (lane < 8u && 3 < TOPK) ? sv[lane * uint(TOPK) + 3u] : -INFINITY;
        lv4 = (lane < 8u && 4 < TOPK) ? sv[lane * uint(TOPK) + 4u] : -INFINITY;
        lv5 = (lane < 8u && 5 < TOPK) ? sv[lane * uint(TOPK) + 5u] : -INFINITY;
        lv6 = (lane < 8u && 6 < TOPK) ? sv[lane * uint(TOPK) + 6u] : -INFINITY;
        lv7 = (lane < 8u && 7 < TOPK) ? sv[lane * uint(TOPK) + 7u] : -INFINITY;
        li0 = (lane < 8u && 0 < TOPK) ? si[lane * uint(TOPK) + 0u] : VOCAB;
        li1 = (lane < 8u && 1 < TOPK) ? si[lane * uint(TOPK) + 1u] : VOCAB;
        li2 = (lane < 8u && 2 < TOPK) ? si[lane * uint(TOPK) + 2u] : VOCAB;
        li3 = (lane < 8u && 3 < TOPK) ? si[lane * uint(TOPK) + 3u] : VOCAB;
        li4 = (lane < 8u && 4 < TOPK) ? si[lane * uint(TOPK) + 4u] : VOCAB;
        li5 = (lane < 8u && 5 < TOPK) ? si[lane * uint(TOPK) + 5u] : VOCAB;
        li6 = (lane < 8u && 6 < TOPK) ? si[lane * uint(TOPK) + 6u] : VOCAB;
        li7 = (lane < 8u && 7 < TOPK) ? si[lane * uint(TOPK) + 7u] : VOCAB;

        for (int r = 0; r < TOPK; ++r) {
            const float best = qs_hooks::tnx_lmh_simd_fmax(lv0);
            const uint best_idu = qs_hooks::tnx_lmh_simd_umin((lv0 == best) ? uint(li0) : 0xFFFFFFFFu);
            const uint win = qs_hooks::tnx_lmh_simd_umin((lv0 == best && uint(li0) == best_idu) ? lane : 64u);
            if (lane == 0u) {
                const size_t out_at = size_t(m) * size_t(TOPK) + size_t(r);
                b.qs__op_top_ids[out_at] = (best > -INFINITY && gm > -INFINITY && best_idu < uint(VOCAB)) ? int(best_idu) : 0;
                b.qs__op_top_lps[out_at] = (best > -INFINITY && gm > -INFINITY) ? (best - lse) : -INFINITY;
            }
            if (lane == win) {
                lv0 = lv1; li0 = li1; lv1 = lv2; li1 = li2;
                lv2 = lv3; li2 = li3; lv3 = lv4; li3 = li4;
                lv4 = lv5; li4 = li5; lv5 = lv6; li5 = li6;
                lv6 = lv7; li6 = li7; lv7 = -INFINITY; li7 = VOCAB;
            }
        }
        (void)p;
#else
        (void)b; (void)p; (void)smem;
#endif
    }
};

// =============================================================================
// Core 7: Q2G64FastMergeCore (`src/w8a8/hint8_decode.metal` STEP 16, 0 allocas)
// =============================================================================
struct Q2G64FastMergeCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() { return 64u; }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        constexpr uint TG_SIZE = 256u;
        constexpr uint NSIMD = 8u;
        const int VOCAB = int(tnx_fc_lmh_vocab);
        const uint NUM_TGS = tnx_fc_lmh_num_tgs;

        const uint m = uint(QS_BLOCK_IDX_Y());
        const uint sgi = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        const uint tid = sgi * 32u + lane;

        float bv = -INFINITY;
        int bi = VOCAB;
        const size_t row_off = size_t(m) * size_t(NUM_TGS);
        for (uint i = tid; i < NUM_TGS; i += TG_SIZE) {
            const float fv = b.qs__op_out_v[row_off + size_t(i)];
            const int iv = b.qs__op_out_i[row_off + size_t(i)];
            if (qs_hooks::tnx_lmh_isfinite(fv) && iv >= 0 && iv < VOCAB) {
                if (fv > bv || (fv == bv && iv < bi)) { bv = fv; bi = iv; }
            }
        }

        const float sg_max = qs_hooks::tnx_lmh_simd_fmax(bv);
        const uint sg_idu = qs_hooks::tnx_lmh_simd_umin((bv == sg_max) ? uint(bi) : 0xFFFFFFFFu);
        threadgroup float* tg_v = reinterpret_cast<threadgroup float*>(smem);
        threadgroup int* tg_i = reinterpret_cast<threadgroup int*>(tg_v + NSIMD);
        if (lane == 0u) {
            tg_v[sgi] = sg_max;
            tg_i[sgi] = qs_hooks::tnx_lmh_isfinite(sg_max) ? int(sg_idu) : VOCAB;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi == 0u) {
            const float tv = (lane < NSIMD) ? tg_v[lane] : -INFINITY;
            const int ti = (lane < NSIMD) ? tg_i[lane] : VOCAB;
            const float best = qs_hooks::tnx_lmh_simd_fmax(tv);
            const uint best_idu = qs_hooks::tnx_lmh_simd_umin((tv == best) ? uint(ti) : 0xFFFFFFFFu);
            if (lane == 0u) {
                b.qs__op_top_ids[m] = (qs_hooks::tnx_lmh_isfinite(best) && best_idu < uint(VOCAB)) ? int(best_idu) : 0;
            }
        }
        (void)p;
#else
        (void)b; (void)p; (void)smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_NAX_INT8_F5B_LMH_CORE_QKH_HPP
