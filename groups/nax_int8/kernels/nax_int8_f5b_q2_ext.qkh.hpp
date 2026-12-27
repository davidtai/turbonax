// SPDX-License-Identifier: Apache-2.0
// Extended DeepSeek Q2-G64 LM-head loaders and single-owner SIMT implementation (`groups/nax_int8/`):
//   - 9x `Q2G64GemvTop32Core` extended SIMT GEMV (`bm1..bm8` single-chunk + `wide` `TM=8` for `M>8`,
//     all `nolse`), sharing `tnx_q2_decode16`, `tnx_q2_dot32_dev`, `tnx_q2_x_sum64_row`, and
//     `tnx_q2_bitonic_merge`, with compile-time `BM` + `#pragma clang loop unroll(full)` so AGX
//     promotes `[BM x float]` accumulators into registers.
//   - 1x `Q2Top32RerankBlkCore` extended `f16` greedy top-32 rerank (`greedy_k32`, 2304 B SMEM).
//
// All extended kernels preserve `#131` non-finite propagation: any NaN/Inf score on a row produces
// Pass-1 `NAN`/`VOCAB` and Pass-2 `top_ids = VOCAB`.
// Function constants (`tnx_fc_lmh_*`, `tnx_fc_n8g_*`) live exclusively here and in
// `nax_int8_f5b_common.qkh.hpp`, leaving all 9 served Q2 LM-head shaders byte-identical.

#ifndef QS_NAX_INT8_F5B_Q2_EXT_QKH_HPP
#define QS_NAX_INT8_F5B_Q2_EXT_QKH_HPP

#include "nax_int8/nax_int8_f5b_common.qkh.hpp"

namespace qs_hooks {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Single-owner per-64-group x_rot row sum into TG SRAM (`x_sum64_row[0..ng64-1]`).
static QS_DEVICE QS_FORCEINLINE void tnx_q2_x_sum64_row(
    const device half* x_row,
    int K,
    int ng64,
    uint tid,
    threadgroup float* dst_row
) {
    using namespace metal;
    const int k_base = int(tid) * 8;
    const int g64 = int(tid >> 3);
    const int sub = int(tid & 7u);
    float s8 = 0.0f;
    if (k_base < K) {
        const device half4* xr = reinterpret_cast<const device half4*>(x_row + size_t(k_base));
        const half4 x0 = xr[0], x1 = xr[1];
        s8 = (float(x0.x) + float(x0.y) + float(x0.z) + float(x0.w))
           + (float(x1.x) + float(x1.y) + float(x1.z) + float(x1.w));
    }
    s8 += simd_shuffle_xor(s8, ushort(1));
    s8 += simd_shuffle_xor(s8, ushort(2));
    s8 += simd_shuffle_xor(s8, ushort(4));
    if (sub == 0 && g64 < ng64) dst_row[g64] = s8;
}

/// Single-owner 32-element half4 dot product (+ optional x-sum) for SIMT Q2-G64 GEMV & WideGemv.
static QS_DEVICE QS_FORCEINLINE float tnx_q2_dot32_dev(
    const device half4* xp,
    half4 h0, half4 h1, half4 h2, half4 h3,
    half4 h4, half4 h5, half4 h6, half4 h7,
    bool want_sum,
    thread float& sum_out
) {
    using namespace metal;
    const half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    const half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
    half4 ha = h0 * x0;
    ha = fma(h1, x1, ha); ha = fma(h2, x2, ha); ha = fma(h3, x3, ha);
    ha = fma(h4, x4, ha); ha = fma(h5, x5, ha); ha = fma(h6, x6, ha);
    ha = fma(h7, x7, ha);
    if (want_sum) {
        const half4 xs = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        sum_out = (float(xs.x) + float(xs.y)) + (float(xs.z) + float(xs.w));
    }
    return (float(ha.x) + float(ha.y)) + (float(ha.z) + float(ha.w));
}

/// Single-owner 32-lane bitonic sort/merge for SIMT Q2-G64 top-K Pass 1.
static QS_DEVICE QS_FORCEINLINE void tnx_q2_bitonic_merge(
    int pass,
    uint lane,
    float v,
    int id,
    thread float& top_v,
    thread int& top_i
) {
    using namespace metal;
    if (pass == 0) {
        for (uint kb = 2u; kb <= 32u; kb <<= 1) {
            for (uint jb = kb >> 1; jb > 0u; jb >>= 1) {
                const float ov = simd_shuffle_xor(v, ushort(jb));
                const int oi = simd_shuffle_xor(id, ushort(jb));
                const bool want_hi = ((lane & kb) == 0u) ^ ((lane & jb) != 0u);
                const bool o_gt = (ov > v) || (ov == v && oi < id);
                if (o_gt == want_hi) { v = ov; id = oi; }
            }
        }
        top_v = v;
        top_i = id;
    } else {
        for (uint kb = 2u; kb <= 32u; kb <<= 1) {
            for (uint jb = kb >> 1; jb > 0u; jb >>= 1) {
                const float ov = simd_shuffle_xor(v, ushort(jb));
                const int oi = simd_shuffle_xor(id, ushort(jb));
                const bool want_hi = ((lane & kb) != 0u) ^ ((lane & jb) != 0u);
                const bool o_gt = (ov > v) || (ov == v && oi < id);
                if (o_gt == want_hi) { v = ov; id = oi; }
            }
        }
        float mv = top_v;
        int mi = top_i;
        if (v > mv || (v == mv && id < mi)) { mv = v; mi = id; }
        for (uint jb = 16u; jb > 0u; jb >>= 1) {
            const float ov = simd_shuffle_xor(mv, ushort(jb));
            const int oi = simd_shuffle_xor(mi, ushort(jb));
            const bool want_hi = ((lane & jb) == 0u);
            const bool o_gt = (ov > mv) || (ov == mv && oi < mi);
            if (o_gt == want_hi) { mv = ov; mi = oi; }
        }
        top_v = mv;
        top_i = mi;
    }
}

/// Single-owner extended STEP 15 SIMT GEMV (`BM = 1..8` single-chunk exact match to v1
/// `Q2_WIDE_M == 0`, plus `kMultiChunk = true` `TM = 8` for `M = 9..1024` matching v1
/// `Q2_WIDE_M == 1, WIDE_REG_W == 0`, `NEED_LSE == 0`) with compile-time `BM` +
/// `#pragma clang loop unroll(full)` so AGX promotes `[BM x float]` accumulators into
/// registers (0 stack traffic) + `#131` poison.
template <typename Loader, typename Bindings, typename Params>
static QS_DEVICE QS_FORCEINLINE void tnx_q2_gemv_ext_run(
    QS_CONST_REF(Bindings) b,
    QS_PARAM_REF(Params) p,
    QS_SHARED_PTR(qs_u8) smem_raw,
    int tgid,
    uint sgi,
    uint lane
) {
    using namespace metal;
    constexpr int BM = Loader::kBm;
    constexpr bool MULTI_CHUNK = Loader::kMultiChunk;
    constexpr int NSG = 8, LPR = 8, ROWS_SG = 4, ROWS_PASS = 32, N_PASSES = 4, BN = 128;

    const int M = int(p.qs__op_m_rows);
    const int K = Loader::k_dim();
    const int ng64 = K / 64;
    const int VOCAB = Loader::vocab();
    const int NUM_TGS = Loader::num_tgs();
    const int TOP_K_P1 = Loader::topk_p1();
    const bool has_mask = Loader::has_mask();
    const bool sum64_tg = Loader::sum64_tg();
    const bool topk1 = Loader::topk1();

    const uint tid = sgi * 32u + lane;
    const int row_in_sg = int(lane) / LPR;
    const int lk = int(lane) & (LPR - 1);
    const int n0 = tgid * BN;
    const int tg_row32 = int(sgi) * ROWS_SG + row_in_sg;

    const device half* x_rot = reinterpret_cast<const device half*>(b.qs__op_x_rot);
    const device half* ws_q2 = reinterpret_cast<const device half*>(b.qs__op_ws_q2);
    const device half* wb_q2 = reinterpret_cast<const device half*>(b.qs__op_wb_q2);

    threadgroup float* x_sum64 = reinterpret_cast<threadgroup float*>(smem_raw);
    threadgroup float* tg_v = x_sum64 + BM * 32;
    threadgroup int* tg_i = reinterpret_cast<threadgroup int*>(tg_v + BM * ROWS_PASS);

    const auto run_chunk = [&](int m_base) __attribute__((always_inline)) {
        int m_idx[BM];
        if constexpr (MULTI_CHUNK) {
#pragma clang loop unroll(full)
            for (int ml = 0; ml < BM; ++ml) {
                m_idx[ml] = tnx_lmh_imin(m_base + ml, M - 1);
            }
        }

        if (sum64_tg) {
            for (int ml = 0; ml < BM; ++ml) {
                const int m_row = MULTI_CHUNK ? m_idx[ml] : ml;
                tnx_q2_x_sum64_row(x_rot + size_t(m_row) * size_t(K), K, ng64, tid, x_sum64 + ml * 32);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float best_v[BM];
        int best_i[BM];
        if (topk1) {
#pragma clang loop unroll(full)
            for (int ml = 0; ml < BM; ++ml) {
                best_v[ml] = -INFINITY;
                best_i[ml] = VOCAB;
            }
        }
        float top_v = -INFINITY;
        int top_i = VOCAB;

        for (int pass = 0; pass < N_PASSES; ++pass) {
            const int n = n0 + pass * ROWS_PASS + tg_row32;
            const bool live_n = (n < VOCAB);
            const int n_safe = tnx_lmh_imin(n, VOCAB - 1);
            const device uchar* w_row = b.qs__op_wq_q2 + size_t(n_safe) * size_t(K / 4);
            const device half* ws_row = ws_q2 + size_t(n_safe) * size_t(ng64);
            const device half* wb_row = wb_q2 + size_t(n_safe) * size_t(ng64);

            float acc[BM];
#pragma clang loop unroll(full)
            for (int ml = 0; ml < BM; ++ml) acc[ml] = 0.0f;

            if (lk < ng64) {
                uint4 pw_cur = *reinterpret_cast<const device uint4*>(w_row + size_t(lk) * 16u);
                half qs_cur = ws_row[lk];
                half qb_cur = wb_row[lk];
                for (int g = lk; g < ng64; g += LPR) {
                    uint4 pw_nxt = uint4(0);
                    half qs_nxt = 0.0h, qb_nxt = 0.0h;
                    const int g_nxt = g + LPR;
                    if (g_nxt < ng64) {
                        pw_nxt = *reinterpret_cast<const device uint4*>(w_row + size_t(g_nxt) * 16u);
                        qs_nxt = ws_row[g_nxt];
                        qb_nxt = wb_row[g_nxt];
                    }
                    const float qs_f = float(qs_cur);
                    const float qb_f = float(qb_cur);

                    half4 h0, h1, h2, h3, h4, h5, h6, h7;
                    tnx_q2_decode16(pw_cur.x, h0, h1, h2, h3);
                    tnx_q2_decode16(pw_cur.y, h4, h5, h6, h7);
                    float d_grp[BM];
                    float s_grp[BM];
#pragma clang loop unroll(full)
                    for (int ml = 0; ml < BM; ++ml) {
                        const int m_row = MULTI_CHUNK ? m_idx[ml] : ml;
                        const device half4* xp = reinterpret_cast<const device half4*>(x_rot + size_t(m_row) * size_t(K) + size_t(g) * 64u);
                        float s_lo = 0.0f;
                        d_grp[ml] = tnx_q2_dot32_dev(xp, h0, h1, h2, h3, h4, h5, h6, h7, !sum64_tg, s_lo);
                        if (!sum64_tg) s_grp[ml] = s_lo;
                    }
                    tnx_q2_decode16(pw_cur.z, h0, h1, h2, h3);
                    tnx_q2_decode16(pw_cur.w, h4, h5, h6, h7);
#pragma clang loop unroll(full)
                    for (int ml = 0; ml < BM; ++ml) {
                        const int m_row = MULTI_CHUNK ? m_idx[ml] : ml;
                        const device half4* xp = reinterpret_cast<const device half4*>(x_rot + size_t(m_row) * size_t(K) + size_t(g) * 64u + 32u);
                        float s_hi = 0.0f;
                        const float d = d_grp[ml] + tnx_q2_dot32_dev(xp, h0, h1, h2, h3, h4, h5, h6, h7, !sum64_tg, s_hi);
                        const float sx = sum64_tg ? x_sum64[ml * 32 + g] : (s_grp[ml] + s_hi);
                        acc[ml] = fma(d, qs_f, fma(sx, qb_f, acc[ml]));
                    }
                    pw_cur = pw_nxt; qs_cur = qs_nxt; qb_cur = qb_nxt;
                }
            }

#pragma clang loop unroll(full)
            for (int ml = 0; ml < BM; ++ml) {
                float a = acc[ml];
                a += simd_shuffle_xor(a, ushort(1));
                a += simd_shuffle_xor(a, ushort(2));
                a += simd_shuffle_xor(a, ushort(4));
                acc[ml] = a;
            }

            bool masked = false;
            if (lk == 0 && live_n && has_mask) masked = (b.qs__op_mask[n] != 0u);
            const bool active = (lk == 0) && live_n && !masked;

            if (topk1) {
                if (lk == 0) {
#pragma clang loop unroll(full)
                    for (int ml = 0; ml < BM; ++ml) {
                        if (active) {
                            const float cval = Loader::round_score(acc[ml], p);
                            if (tnx_lmh_isfinite(cval)) {
                                if (cval > best_v[ml] || (cval == best_v[ml] && n < best_i[ml])) {
                                    best_v[ml] = cval;
                                    best_i[ml] = n;
                                }
                            } else {
                                best_v[ml] = INFINITY;
                                best_i[ml] = -1;
                            }
                        }
                    }
                }
            } else {
                if (lk == 0) {
#pragma clang loop unroll(full)
                    for (int ml = 0; ml < BM; ++ml) {
                        float val = -INFINITY;
                        int idx = VOCAB;
                        if (active) {
                            const float cval = Loader::round_score(acc[ml], p);
                            const bool fin = tnx_lmh_isfinite(cval);
                            val = fin ? cval : INFINITY;
                            idx = fin ? n : -1;
                        }
                        tg_v[ml * ROWS_PASS + tg_row32] = val;
                        tg_i[ml * ROWS_PASS + tg_row32] = idx;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const int m_sg = MULTI_CHUNK ? (m_base + int(sgi)) : int(sgi);
                if (int(sgi) < BM && (!MULTI_CHUNK || m_sg < M)) {
                    const float v = tg_v[int(sgi) * ROWS_PASS + int(lane)];
                    const int id = tg_i[int(sgi) * ROWS_PASS + int(lane)];
                    tnx_q2_bitonic_merge(pass, lane, v, id, top_v, top_i);
                }
                if (pass + 1 < N_PASSES) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (topk1) {
#pragma clang loop unroll(full)
            for (int ml = 0; ml < BM; ++ml) {
                float bv = best_v[ml];
                int bi = best_i[ml];
                const float ov8 = simd_shuffle_xor(bv, ushort(8));
                const int oi8 = simd_shuffle_xor(bi, ushort(8));
                if (ov8 > bv || (ov8 == bv && oi8 < bi)) { bv = ov8; bi = oi8; }
                const float ov16 = simd_shuffle_xor(bv, ushort(16));
                const int oi16 = simd_shuffle_xor(bi, ushort(16));
                if (ov16 > bv || (ov16 == bv && oi16 < bi)) { bv = ov16; bi = oi16; }
                if (lane == 0u) {
                    tg_v[ml * NSG + int(sgi)] = bv;
                    tg_i[ml * NSG + int(sgi)] = bi;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int m_sg = MULTI_CHUNK ? (m_base + int(sgi)) : int(sgi);
            if (int(sgi) < BM && (!MULTI_CHUNK || m_sg < M)) {
                float bv = (lane < uint(NSG)) ? tg_v[int(sgi) * NSG + int(lane)] : -INFINITY;
                int bi = (lane < uint(NSG)) ? tg_i[int(sgi) * NSG + int(lane)] : VOCAB;
#pragma clang loop unroll(full)
                for (ushort off = 1u; off < ushort(NSG); off <<= 1) {
                    const float ov = simd_shuffle_xor(bv, off);
                    const int oi = simd_shuffle_xor(bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0u) {
                    const size_t ms_idx = size_t(m_sg) * size_t(NUM_TGS) + size_t(tgid);
                    const bool is_nf = (as_type<uint>(bv) == 0x7F800000u);
                    b.qs__op_out_v[ms_idx] = is_nf ? NAN : bv;
                    b.qs__op_out_i[ms_idx] = (!is_nf && tnx_lmh_isfinite(bv)) ? bi : VOCAB;
                }
            }
        } else {
            const int m_sg = MULTI_CHUNK ? (m_base + int(sgi)) : int(sgi);
            if (int(sgi) < BM && (!MULTI_CHUNK || m_sg < M)) {
                const size_t ms_idx = size_t(m_sg) * size_t(NUM_TGS) + size_t(tgid);
                const bool is_nf = (as_type<uint>(top_v) == 0x7F800000u);
                if (lane < uint(TOP_K_P1)) {
                    const size_t base_k = ms_idx * size_t(TOP_K_P1);
                    b.qs__op_out_v[base_k + size_t(lane)] = is_nf ? NAN : top_v;
                    b.qs__op_out_i[base_k + size_t(lane)] = (!is_nf && tnx_lmh_isfinite(top_v)) ? top_i : VOCAB;
                }
            }
        }
    };

    if constexpr (!MULTI_CHUNK) {
        run_chunk(0);
    } else {
        for (int m_base = 0; m_base < M; m_base += BM) {
            if (m_base > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            run_chunk(m_base);
        }
    }
}
#endif

// ── 1. Extended STEP 15 Q2-G64 SIMT GEMV (`BM=1..8`) & WideGemv (`M>8`) loaders (9 nolse graphs) ──
template <int kBmVal, bool kMultiChunkVal = false>
struct Q2G64GemvExtLoaderBase {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kIsExt = true;
    QS_STATIC_CONSTEXPR int kBm = kBmVal;
    QS_STATIC_CONSTEXPR bool kNeedLse = false;
    QS_STATIC_CONSTEXPR bool kMultiChunk = kMultiChunkVal;
    QS_STATIC_CONSTEXPR qs_u32 kSmemBytes = qs_u32(kBmVal) * 384u;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * 2048u + (size_t)ctx.col_idx];
    }
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE int k_dim() { return int(tnx_fc_n8g_k); }
    static QS_DEVICE QS_FORCEINLINE int vocab() { return int(tnx_fc_lmh_vocab); }
    static QS_DEVICE QS_FORCEINLINE int num_tgs() { return int(tnx_fc_lmh_num_tgs); }
    static QS_DEVICE QS_FORCEINLINE int topk_p1() { return int(tnx_fc_lmh_topk_p1); }
    static QS_DEVICE QS_FORCEINLINE bool has_mask() { return tnx_fc_lmh_has_mask != 0u; }
    static QS_DEVICE QS_FORCEINLINE bool sum64_tg() { return tnx_fc_n8g_sum64 != 0u; }
    static QS_DEVICE QS_FORCEINLINE bool topk1() { return tnx_fc_lmh_topk1 != 0u; }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE float round_score(float sc, QS_PARAM_REF(Params) p) {
        return tnx_lmh_round_cap(sc, tnx_fc_lmh_out_dt, tnx_fc_lmh_has_softcap != 0u, p.qs__op_softcap_bits, p.qs__op_inv_softcap_bits);
    }
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_ext(
        QS_CONST_REF(Bindings) b, QS_PARAM_REF(Params) p, QS_SHARED_PTR(qs_u8) smem_raw,
        int tgid, uint sgi, uint lane
    ) {
        tnx_q2_gemv_ext_run<Q2G64GemvExtLoaderBase>(b, p, smem_raw, tgid, sgi, lane);
    }
#endif
};

#define TNX_Q2_GEMV_EXT_LOADER(NAME_, BM_, MC_) \
    struct NAME_ { typedef Q2G64GemvExtLoaderBase<BM_, MC_> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } }
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtBm1NoLseLoader,  1, false);
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtBm2NoLseLoader,  2, false);
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtBm3NoLseLoader,  3, false);
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtBm4NoLseLoader,  4, false);
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtBm5NoLseLoader,  5, false);
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtBm6NoLseLoader,  6, false);
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtBm7NoLseLoader,  7, false);
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtBm8NoLseLoader,  8, false);
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtWideNoLseLoader, 8, true);
#undef TNX_Q2_GEMV_EXT_LOADER

// ── 2. Extended STEP 17 Q2-G64 rerank loader (1 DeepSeek f16 greedy_k32 graph) ──
struct Q2RerankExtF16GreedyK32Impl {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kIsExt = true;
    QS_STATIC_CONSTEXPR bool kNeedLse = false;
    QS_STATIC_CONSTEXPR int kRerankK = 32;
    QS_STATIC_CONSTEXPR qs_u32 kSmemBytes = 2304u;
    QS_STATIC_CONSTEXPR bool kIsBf16 = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * 2048u + (size_t)ctx.col_idx];
    }
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int vocab(QS_PARAM_REF(Params)) { return int(tnx_fc_lmh_vocab); }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int num_tgs(QS_PARAM_REF(Params)) { return int(tnx_fc_lmh_num_tgs); }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int n_tot(QS_PARAM_REF(Params)) { return int(tnx_fc_n8g_n); }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int k_dim(QS_PARAM_REF(Params)) { return int(tnx_fc_n8g_k); }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int topk(QS_PARAM_REF(Params)) { return 1; }
    static QS_DEVICE QS_FORCEINLINE int topk_p1() { return int(tnx_fc_lmh_topk_p1); }
    static QS_DEVICE QS_FORCEINLINE bool is_row() { return tnx_fc_n8g_row != 0u; }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE float round_score(float sc, QS_PARAM_REF(Params) p) {
        return tnx_lmh_round_cap(sc, tnx_fc_lmh_out_dt, tnx_fc_lmh_has_softcap != 0u, p.qs__op_softcap_bits, p.qs__op_inv_softcap_bits);
    }
#endif
};

struct Q2RerankExtF16GreedyK32Loader {
    typedef Q2RerankExtF16GreedyK32Impl Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
};

} // namespace qs_hooks

#endif // QS_NAX_INT8_F5B_Q2_EXT_QKH_HPP
