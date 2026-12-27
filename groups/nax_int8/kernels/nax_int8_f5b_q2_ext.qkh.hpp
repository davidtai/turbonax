// SPDX-License-Identifier: Apache-2.0
// Extended Q2-G64 LM-head loaders and single-owner extended implementations (`groups/nax_int8/`):
//   - 6x `Q2G64NaxSmallMCore` extended W2A16 NAX (`smallm_bn64`, `m128_bn64`, `bn128` x `nolse`/`lse`)
//     all backed by ONE parameterized NAX K-loop + epilogue (`tnx_q2_nax_ext_run`).
//   - 4x `Q2G64GemvTop32Core` extended SIMT GEMV & WideGemv (`tm1`/`tm8` x `nolse`/`lse`)
//     all sharing `tnx_q2_decode16`, `tnx_q2_dot32_dev`, `tnx_q2_x_sum64_row`, `tnx_q2_bitonic_merge`,
//     and `tnx_lmh_lse_merge` / hardware `tnx_lmh_simd_*`, with v1-exact BM specialization and
//     rolled `TM=8` row loops (AGX-promoted `[8 x float]` accumulators).
//   - 4x `Q2Top32RerankBlkCore` extended `f16` rerank (`greedy_k16` 1152 B SMEM, `greedy_k32` 2304 B,
//     `topk_nolse` 2304 B, `topk_lse` 2512 B).
//
// All extended kernels preserve `#131` non-finite propagation: any NaN/Inf score on a row produces
// Pass-1 `NAN`/`VOCAB` and Pass-2 `top_ids = VOCAB` (+ `top_lps = NAN` when returning top-K).
// Function constants (`tnx_fc_lmh_*`, `tnx_fc_n8g_*`) live exclusively here and in
// `nax_int8_f5b_common.qkh.hpp`, leaving all 13 served Q2 LM-head shaders byte-identical.

#ifndef QS_NAX_INT8_F5B_Q2_EXT_QKH_HPP
#define QS_NAX_INT8_F5B_Q2_EXT_QKH_HPP

#include "nax_int8/nax_int8_f5b_common.qkh.hpp"

namespace qs_hooks {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Unpack 16 packed 2-bit weights, apply `fma(h, qs4, qb4)`, and store 16 halfs (`2 x uint4`) to TG SRAM.
static QS_DEVICE QS_FORCEINLINE void tnx_q2_unpack16_to_tg(
    uint uv,
    half4 qs4,
    half4 qb4,
    threadgroup half* dst
) {
    using namespace metal;
    half4 h0, h1, h2, h3;
    tnx_q2_decode16(uv, h0, h1, h2, h3);
    *reinterpret_cast<threadgroup uint4*>(dst + 0) = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
    *reinterpret_cast<threadgroup uint4*>(dst + 8) = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
}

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

/// Single-owner NAX Pass-1 score-band reduction across `1x4` (`kSgM=1`, 16 rows/band) and
/// `2x2` (`kSgM=2`, 32 interleaved rows/band) SG grids (`kBn in {64, 128}`, `kBnSg in {16, 32}`).
/// Uses hardware `qs_simd_max_nan_f32` + `metal::simd_min(uint)` and preserves `#131` non-finite poison.
template <typename Loader, int kBn, int kBnSg, int kSgM, typename Bindings, typename Params>
static QS_DEVICE QS_FORCEINLINE void tnx_q2_nax_reduce_band(
    QS_CONST_REF(Bindings) b,
    QS_PARAM_REF(Params) p,
    threadgroup float* scores_all,
    int m_base,
    int rows_band,
    int n0,
    int tgid,
    uint sgi,
    uint lane,
    int VOCAB,
    int NUM_TGS,
    bool has_mask
) {
    using namespace metal;
    constexpr bool NEED_LSE = Loader::kNeedLse;
    constexpr int NSG = 4;
    constexpr int kC32 = kBn / 32; // 2 (bn=64) or 4 (bn=128)
    const int TOP_K_P1 = Loader::topk_p1();
    const bool topk1 = Loader::topk1();

    for (int rp = int(sgi); rp < rows_band; rp += NSG) {
        const int sm = (kSgM == 2) ? (rp >> 4) : 0;
        const int r = (kSgM == 2) ? (rp & 15) : rp;
        const int m_row = m_base + rp;
        const size_t ms_idx = size_t(m_row) * size_t(NUM_TGS) + size_t(tgid);
        uint row_nf = 0u;
        if (topk1) {
            float best_v = -INFINITY;
            int best_i = VOCAB;
#pragma clang loop unroll(full)
            for (int c32 = 0; c32 < kC32; ++c32) {
                const int col_n = n0 + c32 * 32 + int(lane);
                if (col_n < VOCAB) {
                    bool is_masked = false;
                    if (has_mask) is_masked = (b.qs__op_mask[col_n] != 0u);
                    if (!is_masked) {
                        const int sc_sg = (kBnSg == 16) ? (c32 * 2 + int(lane >> 4u)) : (sm * kC32 + c32);
                        const int sc_col = (kBnSg == 16) ? int(lane & 15u) : int(lane);
                        const float cval = Loader::round_score(scores_all[sc_sg * (16 * kBnSg) + r * kBnSg + sc_col], p);
                        if (tnx_lmh_isfinite(cval)) {
                            if (cval > best_v || (cval == best_v && col_n < best_i)) {
                                best_v = cval;
                                best_i = col_n;
                            }
                        } else {
                            row_nf = 1u;
                        }
                    }
                }
            }
            const bool tg_row_nonfinite = simd_any(row_nf != 0u);
            const float pmax = tnx_lmh_simd_fmax(best_v);
            const uint pidu = tnx_lmh_simd_umin((best_v == pmax) ? uint(best_i) : 0xFFFFFFFFu);
            if (lane == 0u) {
                b.qs__op_out_v[ms_idx] = tg_row_nonfinite ? NAN : pmax;
                b.qs__op_out_i[ms_idx] = (!tg_row_nonfinite && tnx_lmh_isfinite(pmax)) ? int(pidu) : VOCAB;
            }
        } else {
            float top_v = -INFINITY;
            int top_i = VOCAB;
            float acc_max = -INFINITY;
            float acc_sum = 0.0f;
#pragma clang loop unroll(full)
            for (int c32 = 0; c32 < kC32; ++c32) {
                const int col_n = n0 + c32 * 32 + int(lane);
                float val = -INFINITY;
                int idx = VOCAB;
                if (col_n < VOCAB) {
                    bool is_masked = false;
                    if (has_mask) is_masked = (b.qs__op_mask[col_n] != 0u);
                    if (!is_masked) {
                        const int sc_sg = (kBnSg == 16) ? (c32 * 2 + int(lane >> 4u)) : (sm * kC32 + c32);
                        const int sc_col = (kBnSg == 16) ? int(lane & 15u) : int(lane);
                        const float cval = Loader::round_score(scores_all[sc_sg * (16 * kBnSg) + r * kBnSg + sc_col], p);
                        if (tnx_lmh_isfinite(cval)) {
                            val = cval;
                            idx = col_n;
                        } else {
                            row_nf = 1u;
                        }
                    }
                }
                if constexpr (NEED_LSE) {
                    const float lmax = tnx_lmh_simd_fmax(val);
                    const float lsum = simd_sum((tnx_lmh_isfinite(val) && tnx_lmh_isfinite(lmax)) ? exp(val - lmax) : 0.0f);
                    if (tnx_lmh_isfinite(lmax) && lsum > 0.0f) {
                        tnx_lmh_lse_merge(acc_max, acc_sum, lmax, lsum);
                    }
                }
                if (c32 == 0) {
                    for (int kr = 0; kr < TOP_K_P1; ++kr) {
                        const float bval = tnx_lmh_simd_fmax(val);
                        const uint bidu = tnx_lmh_simd_umin((val == bval) ? uint(idx) : 0xFFFFFFFFu);
                        const uint win = tnx_lmh_simd_umin((val == bval && uint(idx) == bidu) ? lane : 64u);
                        if (lane == uint(kr)) {
                            top_v = bval;
                            top_i = tnx_lmh_isfinite(bval) ? int(bidu) : VOCAB;
                        }
                        if (lane == win) { val = -INFINITY; idx = VOCAB; }
                    }
                } else {
                    const float thresh_v = simd_shuffle(top_v, ushort(TOP_K_P1 - 1));
                    const int thresh_i = simd_shuffle(top_i, ushort(TOP_K_P1 - 1));
                    const float cmax = tnx_lmh_simd_fmax(val);
                    const uint cidu = tnx_lmh_simd_umin((val == cmax) ? uint(idx) : 0xFFFFFFFFu);
                    if (cmax > thresh_v || (cmax == thresh_v && cidu < uint(thresh_i))) {
                        float mv = (lane < uint(TOP_K_P1)) ? top_v : -INFINITY;
                        int mi = (lane < uint(TOP_K_P1)) ? top_i : VOCAB;
                        for (int kr = 0; kr < TOP_K_P1; ++kr) {
                            const float bval = tnx_lmh_simd_fmax(val);
                            const uint bidu = tnx_lmh_simd_umin((val == bval) ? uint(idx) : 0xFFFFFFFFu);
                            const uint win = tnx_lmh_simd_umin((val == bval && uint(idx) == bidu) ? lane : 64u);
                            if (lane == uint(TOP_K_P1 + kr)) {
                                mv = bval;
                                mi = tnx_lmh_isfinite(bval) ? int(bidu) : VOCAB;
                            }
                            if (lane == win) { val = -INFINITY; idx = VOCAB; }
                        }
                        for (int kr = 0; kr < TOP_K_P1; ++kr) {
                            const float bval = tnx_lmh_simd_fmax(mv);
                            const uint bidu = tnx_lmh_simd_umin((mv == bval) ? uint(mi) : 0xFFFFFFFFu);
                            const uint win = tnx_lmh_simd_umin((mv == bval && uint(mi) == bidu) ? lane : 64u);
                            if (lane == uint(kr)) {
                                top_v = bval;
                                top_i = tnx_lmh_isfinite(bval) ? int(bidu) : VOCAB;
                            }
                            if (lane == win) { mv = -INFINITY; mi = VOCAB; }
                        }
                    }
                }
            }
            const bool tg_row_nonfinite = simd_any(row_nf != 0u);
            if constexpr (NEED_LSE) {
                if (lane == 0u) {
                    b.qs__op_out_max[ms_idx] = tg_row_nonfinite ? NAN : acc_max;
                    b.qs__op_out_sum[ms_idx] = tg_row_nonfinite ? NAN : acc_sum;
                }
            }
            if (lane < uint(TOP_K_P1)) {
                const size_t base_k = ms_idx * size_t(TOP_K_P1);
                const bool poison_slot = tg_row_nonfinite && (lane == 0u);
                b.qs__op_out_v[base_k + size_t(lane)] = poison_slot ? NAN : top_v;
                b.qs__op_out_i[base_k + size_t(lane)] = (!poison_slot && tnx_lmh_isfinite(top_v)) ? top_i : VOCAB;
            }
        }
    }
}

/// Single-owner NAX K-loop + epilogue driver for ALL 3 extended NAX Pass-1 configurations:
///   - `smallm_bn64`: `<64, 16, 1, 1>` (`matmul2d(16,16,64)`, 1x4 SG, 1 tile, single chunk, 4 barriers, 9 KB SMEM)
///   - `m128_bn64`:   `<64, 32, 2, 4>` (`matmul2d(16,32,64)`, 2x2 SG, 4 interleaved tiles, threadgroup_barrier, 9 KB SMEM)
///   - `bn128`:       `<128, 32, 1, 4>` (`matmul2d(16,32,64)`, 1x4 SG, 4 tiles, simdgroup_barrier, 18 KB SMEM)
template <typename Loader, int kBn, int kBnSg, int kSgM, int kTiles, typename Bindings, typename Params,
          typename ZeroFn, typename RunTilesFn, typename StoreTileFn>
static QS_DEVICE QS_FORCEINLINE void tnx_q2_nax_chunk_driver(
    QS_CONST_REF(Bindings) b,
    QS_PARAM_REF(Params) p,
    QS_SHARED_PTR(qs_u8) smem_raw,
    int M, int K, int ng64, int VOCAB, int NUM_TGS, bool has_mask,
    int tgid, int n0, uint sgi, uint lane,
    const device half* x_all,
    const device uchar* w_row,
    const device half* ws_q2,
    const device half* wb_q2,
    size_t sb_row_off,
    bool live_row,
    threadgroup half* w_dst,
    ZeroFn zero_fn,
    RunTilesFn run_tiles_fn,
    StoreTileFn store_tile_fn
) {
    using namespace metal;
    constexpr bool kHalfK = (kBn == 64); // 2 lanes/row (uint2, 32 halfs) when BN=64; 1 lane/row (uint4, 64 halfs) when BN=128
    constexpr bool kCrossSgW = (kSgM == 2); // 2x2 SG grid shares w_tg across sg_m=0..1 -> threadgroup_barrier
    constexpr int kBandRows = 16 * kSgM;
    constexpr int kChunkRows = kTiles * kBandRows; // 16 (smallm), 64 (bn128), 128 (m128_bn64)
    const int sg_m = kCrossSgW ? int(sgi >> 1u) : 0;
    const int off0 = sg_m * 16;
    const int off1 = kBandRows + sg_m * 16;
    const int off2 = 2 * kBandRows + sg_m * 16;
    const int off3 = 3 * kBandRows + sg_m * 16;

    threadgroup float* scores_all = reinterpret_cast<threadgroup float*>(smem_raw);

    const auto run_one_chunk = [&](int m_chunk) __attribute__((always_inline)) {
        const int rows_chunk = tnx_lmh_imin(kChunkRows, M - m_chunk);
        const int n_bands = (kTiles == 1) ? 1 : ((rows_chunk + kBandRows - 1) / kBandRows);
        const int r0 = kCrossSgW ? tnx_lmh_imax(0, tnx_lmh_imin(16, rows_chunk - off0)) : tnx_lmh_imin(16, rows_chunk);
        const int r1 = (kTiles > 1) ? tnx_lmh_imax(0, tnx_lmh_imin(16, rows_chunk - off1)) : 0;
        const int r2 = (kTiles > 2) ? tnx_lmh_imax(0, tnx_lmh_imin(16, rows_chunk - off2)) : 0;
        const int r3 = (kTiles > 3) ? tnx_lmh_imax(0, tnx_lmh_imin(16, rows_chunk - off3)) : 0;

        zero_fn(r0, r1, r2, r3);

        const device half* x_chunk = (kTiles == 1) ? x_all : (x_all + size_t(m_chunk) * size_t(K));
        const device half* x_p0 = kCrossSgW ? (x_chunk + size_t(off0) * size_t(K)) : x_chunk;
        const device half* x_p1 = (kTiles > 1) ? (x_chunk + size_t(off1) * size_t(K)) : x_chunk;
        const device half* x_p2 = (kTiles > 2) ? (x_chunk + size_t(off2) * size_t(K)) : x_chunk;
        const device half* x_p3 = (kTiles > 3) ? (x_chunk + size_t(off3) * size_t(K)) : x_chunk;

        uint2 pw2_cur = (kHalfK && live_row) ? *reinterpret_cast<const device uint2*>(w_row) : uint2(0);
        uint4 pw4_cur = (!kHalfK && live_row) ? *reinterpret_cast<const device uint4*>(w_row) : uint4(0);
        half qs_cur = live_row ? ws_q2[sb_row_off] : 0.0h;
        half qb_cur = live_row ? wb_q2[sb_row_off] : 0.0h;

        for (int g = 0; g < ng64; ++g) {
            const int g_nxt = g + 1;
            uint2 pw2_nxt = uint2(0);
            uint4 pw4_nxt = uint4(0);
            half qs_nxt = 0.0h, qb_nxt = 0.0h;
            if (g_nxt < ng64 && live_row) {
                if constexpr (kHalfK) {
                    pw2_nxt = *reinterpret_cast<const device uint2*>(w_row + size_t(g_nxt) * 16u);
                } else {
                    pw4_nxt = *reinterpret_cast<const device uint4*>(w_row + size_t(g_nxt) * 16u);
                }
                qs_nxt = ws_q2[sb_row_off + size_t(g_nxt)];
                qb_nxt = wb_q2[sb_row_off + size_t(g_nxt)];
            }

            if (live_row) {
                const half4 qs4 = half4(qs_cur);
                const half4 qb4 = half4(qb_cur);
                if constexpr (kHalfK) {
                    tnx_q2_unpack16_to_tg(pw2_cur.x, qs4, qb4, w_dst + 0);
                    tnx_q2_unpack16_to_tg(pw2_cur.y, qs4, qb4, w_dst + 16);
                } else {
                    tnx_q2_unpack16_to_tg(pw4_cur.x, qs4, qb4, w_dst + 0);
                    tnx_q2_unpack16_to_tg(pw4_cur.y, qs4, qb4, w_dst + 16);
                    tnx_q2_unpack16_to_tg(pw4_cur.z, qs4, qb4, w_dst + 32);
                    tnx_q2_unpack16_to_tg(pw4_cur.w, qs4, qb4, w_dst + 48);
                }
            } else {
                constexpr int kZeroVecs = kHalfK ? 4 : 8;
#pragma clang loop unroll(full)
                for (int u = 0; u < kZeroVecs; ++u) {
                    *reinterpret_cast<threadgroup uint4*>(w_dst + u * 8) = uint4(0);
                }
            }
            if constexpr (kCrossSgW) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }

            const size_t k_off = size_t(g) * 64u;
            run_tiles_fn(k_off, x_p0, x_p1, x_p2, x_p3, r0, r1, r2, r3);

            if constexpr (kCrossSgW) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }

            if constexpr (kHalfK) pw2_cur = pw2_nxt;
            else pw4_cur = pw4_nxt;
            qs_cur = qs_nxt;
            qb_cur = qb_nxt;
        }

        if constexpr (kTiles == 1) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            store_tile_fn(0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tnx_q2_nax_reduce_band<Loader, kBn, kBnSg, kSgM>(
                b, p, scores_all, 0, r0, n0, tgid, sgi, lane, VOCAB, NUM_TGS, has_mask);
        } else {
            for (int t = 0; t < n_bands; ++t) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const int tile_rows = (t == 0) ? r0 : ((t == 1) ? r1 : ((t == 2) ? r2 : r3));
                if (tile_rows > 0) store_tile_fn(t);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const int m_band = m_chunk + t * kBandRows;
                const int rows_band = tnx_lmh_imin(kBandRows, M - m_band);
                tnx_q2_nax_reduce_band<Loader, kBn, kBnSg, kSgM>(
                    b, p, scores_all, m_band, rows_band, n0, tgid, sgi, lane, VOCAB, NUM_TGS, has_mask);
            }
        }
    };

    if constexpr (kTiles == 1) {
        run_one_chunk(0);
    } else {
        for (int m_chunk = 0; m_chunk < M; m_chunk += kChunkRows) {
            run_one_chunk(m_chunk);
            if (m_chunk + kChunkRows < M) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

template <typename Loader, int kBn, int kBnSg, int kSgM, int kTiles, typename Bindings, typename Params>
static QS_DEVICE QS_FORCEINLINE void tnx_q2_nax_ext_run(
    QS_CONST_REF(Bindings) b,
    QS_PARAM_REF(Params) p,
    QS_SHARED_PTR(qs_u8) smem_raw,
    int tgid,
    uint sgi,
    uint lane
) {
    using namespace metal;
    using namespace mpp::tensor_ops;
    constexpr int BK = 64;
    constexpr int W_STRIDE = 72;
    constexpr bool kHalfK = (kBn == 64);

    const int M = int(p.qs__op_m_rows);
    const int K = Loader::k_dim(p);
    const int ng64 = K / 64;
    const int VOCAB = Loader::vocab(p);
    const int NUM_TGS = Loader::num_tgs(p);
    const bool has_mask = Loader::has_mask(p);

    const int sg_m = (kSgM == 2) ? int(sgi >> 1u) : 0;
    const int sg_n = (kSgM == 2) ? int(sgi & 1u) : int(sgi);
    const int decode_row = (kSgM == 2)
        ? (sg_n * kBnSg + sg_m * 16 + int(lane >> 1u))
        : (sg_n * kBnSg + (kHalfK ? int(lane >> 1u) : int(lane)));
    const int half_k = kHalfK ? int(lane & 1u) : 0;
    const int n0 = tgid * kBn;
    const int n_row = n0 + decode_row;
    const bool live_row = (n_row < VOCAB);

    threadgroup half* w_tg = reinterpret_cast<threadgroup half*>(smem_raw);
    threadgroup half* w_dst = w_tg + decode_row * W_STRIDE + half_k * 32;
    threadgroup half* w_sg = w_tg + sg_n * (kBnSg * W_STRIDE);
    threadgroup float* scores_sg = reinterpret_cast<threadgroup float*>(smem_raw) + int(sgi) * (16 * kBnSg);

    const device uchar* w_row = live_row ? (b.qs__op_wq_q2 + size_t(n_row) * size_t(K / 4) + size_t(half_k) * 8u) : nullptr;
    const device half* ws_q2 = reinterpret_cast<const device half*>(b.qs__op_ws_q2);
    const device half* wb_q2 = reinterpret_cast<const device half*>(b.qs__op_wb_q2);
    const size_t sb_row_off = live_row ? (size_t(n_row) * size_t(ng64)) : 0u;
    const device half* x_all = reinterpret_cast<const device half*>(b.qs__op_x_rot);

    constexpr auto mm_desc = matmul2d_descriptor(
        16, kBnSg, BK, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<mm_desc, metal::execution_simdgroup> gemm_op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(
        w_sg, dextents<int32_t, 2>(BK, kBnSg), array<int32_t, 2>({1, W_STRIDE}));
    tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(
        scores_sg, dextents<int32_t, 2>(kBnSg, 16), array<int32_t, 2>({1, kBnSg}));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA_ref(
        const_cast<device half*>(x_all), dextents<int32_t, 2>(BK, tnx_lmh_imin(16, M)), array<int32_t, 2>({1, K}));

    if constexpr (kTiles == 1) {
        auto c0 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
        tnx_q2_nax_chunk_driver<Loader, kBn, kBnSg, kSgM, 1>(
            b, p, smem_raw, M, K, ng64, VOCAB, NUM_TGS, has_mask,
            tgid, n0, sgi, lane, x_all, w_row, ws_q2, wb_q2, sb_row_off, live_row, w_dst,
            [&](int, int, int, int) __attribute__((always_inline)) {
                TNX_FOR_HELD_V(c0, ci0) c0[ci0] = 0.0f;
            },
            [&](size_t k_off, const device half* xp0, const device half*, const device half*, const device half*, int r0, int, int, int) __attribute__((always_inline)) {
                tensor<device half, dextents<int32_t, 2>, tensor_inline> tA0(
                    const_cast<device half*>(xp0 + k_off), dextents<int32_t, 2>(BK, r0), array<int32_t, 2>({1, K}));
                gemm_op.run(tA0, tB, c0);
            },
            [&](int) __attribute__((always_inline)) { c0.store(tS); }
        );
    } else {
        auto c0 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
        auto c1 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
        auto c2 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
        auto c3 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
        tnx_q2_nax_chunk_driver<Loader, kBn, kBnSg, kSgM, 4>(
            b, p, smem_raw, M, K, ng64, VOCAB, NUM_TGS, has_mask,
            tgid, n0, sgi, lane, x_all, w_row, ws_q2, wb_q2, sb_row_off, live_row, w_dst,
            [&](int r0, int r1, int r2, int r3) __attribute__((always_inline)) {
                if (kSgM == 1 || r0 > 0) { TNX_FOR_HELD_V(c0, ci0) c0[ci0] = 0.0f; }
                if (r1 > 0) { TNX_FOR_HELD_V(c1, ci1) c1[ci1] = 0.0f; }
                if (r2 > 0) { TNX_FOR_HELD_V(c2, ci2) c2[ci2] = 0.0f; }
                if (r3 > 0) { TNX_FOR_HELD_V(c3, ci3) c3[ci3] = 0.0f; }
            },
            [&](size_t k_off, const device half* xp0, const device half* xp1, const device half* xp2, const device half* xp3,
                int r0, int r1, int r2, int r3) __attribute__((always_inline)) {
                if (kSgM == 1 || r0 > 0) {
                    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA0(
                        const_cast<device half*>(xp0 + k_off), dextents<int32_t, 2>(BK, r0), array<int32_t, 2>({1, K}));
                    gemm_op.run(tA0, tB, c0);
                }
                if (r1 > 0) {
                    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA1(
                        const_cast<device half*>(xp1 + k_off), dextents<int32_t, 2>(BK, r1), array<int32_t, 2>({1, K}));
                    gemm_op.run(tA1, tB, c1);
                }
                if (r2 > 0) {
                    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA2(
                        const_cast<device half*>(xp2 + k_off), dextents<int32_t, 2>(BK, r2), array<int32_t, 2>({1, K}));
                    gemm_op.run(tA2, tB, c2);
                }
                if (r3 > 0) {
                    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA3(
                        const_cast<device half*>(xp3 + k_off), dextents<int32_t, 2>(BK, r3), array<int32_t, 2>({1, K}));
                    gemm_op.run(tA3, tB, c3);
                }
            },
            [&](int t) __attribute__((always_inline)) {
                if (t == 0) c0.store(tS);
                else if (t == 1) c1.store(tS);
                else if (t == 2) c2.store(tS);
                else c3.store(tS);
            }
        );
    }
}

/// Single-owner extended STEP 15 SIMT GEMV (`BM = 1..8` single-chunk exact match to v1
/// `Q2_WIDE_M == 0`, plus `kMultiChunk = true` `TM = 8` for `M = 9..1024` matching v1
/// `Q2_WIDE_M == 1, WIDE_REG_W == 0`) with compile-time `BM` + `#pragma clang loop unroll(full)`
/// so AGX promotes `[BM x float]` accumulators into registers (0 stack traffic) + `#131` poison.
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
    constexpr bool NEED_LSE = Loader::kNeedLse;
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
        if (!NEED_LSE && topk1) {
#pragma clang loop unroll(full)
            for (int ml = 0; ml < BM; ++ml) {
                best_v[ml] = -INFINITY;
                best_i[ml] = VOCAB;
            }
        }
        float acc_max = -INFINITY;
        float acc_sum = 0.0f;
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

            if (!NEED_LSE && topk1) {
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
                    if constexpr (NEED_LSE) {
                        const float pmax = tnx_lmh_simd_fmax(v);
                        const float psum = simd_sum((tnx_lmh_isfinite(v) && tnx_lmh_isfinite(pmax)) ? exp(v - pmax) : 0.0f);
                        if (tnx_lmh_isfinite(pmax) && psum > 0.0f) {
                            tnx_lmh_lse_merge(acc_max, acc_sum, pmax, psum);
                        }
                    }
                    tnx_q2_bitonic_merge(pass, lane, v, id, top_v, top_i);
                }
                if (pass + 1 < N_PASSES) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (!NEED_LSE && topk1) {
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
                if constexpr (NEED_LSE) {
                    if (lane == 0u) {
                        b.qs__op_out_max[ms_idx] = is_nf ? NAN : acc_max;
                        b.qs__op_out_sum[ms_idx] = is_nf ? NAN : acc_sum;
                    }
                }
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

// ── 1. Extended STEP 15 Q2-G64 W2A16 NAX loaders (6 graphs: smallm_bn64, m128_bn64, bn128 x nolse/lse) ──
template <int kBnVal, int kBnSgVal, int kSgMVal, int kTilesVal, bool kNeedLseVal>
struct Q2G64NaxExtLoaderBase {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kIsExt = true;
    QS_STATIC_CONSTEXPR qs_u32 kSmemBytes = qs_u32(kBnVal) * 72u * 2u; // 9,216 B (BN=64) or 18,432 B (BN=128)
    QS_STATIC_CONSTEXPR bool kNeedLse = kNeedLseVal;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * 2048u + (size_t)ctx.col_idx];
    }
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int k_dim(QS_PARAM_REF(Params)) { return int(tnx_fc_n8g_k); }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int vocab(QS_PARAM_REF(Params)) { return int(tnx_fc_lmh_vocab); }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int num_tgs(QS_PARAM_REF(Params)) { return int(tnx_fc_lmh_num_tgs); }
    static QS_DEVICE QS_FORCEINLINE int topk_p1() { return int(tnx_fc_lmh_topk_p1); }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE bool has_mask(QS_PARAM_REF(Params)) { return tnx_fc_lmh_has_mask != 0u; }
    static QS_DEVICE QS_FORCEINLINE bool topk1() {
        if constexpr (kNeedLseVal) return false;
        else return tnx_fc_lmh_topk1 != 0u;
    }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE float round_score(float sc, QS_PARAM_REF(Params) p) {
        return tnx_lmh_round_cap(sc, tnx_fc_lmh_out_dt, tnx_fc_lmh_has_softcap != 0u, p.qs__op_softcap_bits, p.qs__op_inv_softcap_bits);
    }
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_ext(
        QS_CONST_REF(Bindings) b, QS_PARAM_REF(Params) p, QS_SHARED_PTR(qs_u8) smem_raw,
        int tgid, uint sgi, uint lane
    ) {
        tnx_q2_nax_ext_run<Q2G64NaxExtLoaderBase, kBnVal, kBnSgVal, kSgMVal, kTilesVal>(b, p, smem_raw, tgid, sgi, lane);
    }
#endif
};

struct Q2NaxExtBn64NoLseLoader     { typedef Q2G64NaxExtLoaderBase<64,  16, 1, 1, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2NaxExtBn64LseLoader       { typedef Q2G64NaxExtLoaderBase<64,  16, 1, 1, true>  Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2NaxExtM128Bn64NoLseLoader { typedef Q2G64NaxExtLoaderBase<64,  32, 2, 4, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2NaxExtM128Bn64LseLoader   { typedef Q2G64NaxExtLoaderBase<64,  32, 2, 4, true>  Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2NaxExtBn128NoLseLoader    { typedef Q2G64NaxExtLoaderBase<128, 32, 1, 4, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2NaxExtBn128LseLoader      { typedef Q2G64NaxExtLoaderBase<128, 32, 1, 4, true>  Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };

// ── 2. Extended STEP 15 Q2-G64 SIMT GEMV (`BM=1..8`) & WideGemv (`M>8`) loaders (18 graphs) ──
template <int kBmVal, bool kNeedLseVal, bool kMultiChunkVal = false>
struct Q2G64GemvExtLoaderBase {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kIsExt = true;
    QS_STATIC_CONSTEXPR int kBm = kBmVal;
    QS_STATIC_CONSTEXPR bool kNeedLse = kNeedLseVal;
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
    static QS_DEVICE QS_FORCEINLINE bool topk1() {
        if constexpr (kNeedLseVal) return false;
        else return tnx_fc_lmh_topk1 != 0u;
    }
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

#define TNX_Q2_GEMV_EXT_LOADER(NAME_, BM_, LSE_, MC_) \
    struct NAME_ { typedef Q2G64GemvExtLoaderBase<BM_, LSE_, MC_> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } }
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtBm1NoLseLoader,  1, false, false);
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtBm1LseLoader,    1, true,  false);
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtBm2NoLseLoader,  2, false, false);
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtBm2LseLoader,    2, true,  false);
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtBm3NoLseLoader,  3, false, false);
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtBm3LseLoader,    3, true,  false);
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtBm4NoLseLoader,  4, false, false);
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtBm4LseLoader,    4, true,  false);
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtBm5NoLseLoader,  5, false, false);
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtBm5LseLoader,    5, true,  false);
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtBm6NoLseLoader,  6, false, false);
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtBm6LseLoader,    6, true,  false);
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtBm7NoLseLoader,  7, false, false);
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtBm7LseLoader,    7, true,  false);
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtBm8NoLseLoader,  8, false, false);
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtBm8LseLoader,    8, true,  false);
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtWideNoLseLoader, 8, false, true);
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtWideLseLoader,   8, true,  true);
#undef TNX_Q2_GEMV_EXT_LOADER

// ── 3. Extended STEP 17 Q2-G64 rerank loaders (4 caller-backed f16 graphs: greedy_k16, greedy_k32, topk_nolse, topk_lse) ──
template <bool kNeedLseVal, bool kReturnTopKVal, int kRerankKVal = 32>
struct Q2RerankExtF16LoaderBase {
    static_assert(kRerankKVal == 16 || kRerankKVal == 32, "kRerankKVal must be 16 or 32");
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kIsExt = true;
    QS_STATIC_CONSTEXPR bool kNeedLse = kNeedLseVal;
    QS_STATIC_CONSTEXPR bool kReturnTopK = kReturnTopKVal;
    QS_STATIC_CONSTEXPR int kRerankK = kRerankKVal;
    QS_STATIC_CONSTEXPR qs_u32 kSmemBytes = kNeedLseVal ? 2512u : (kRerankKVal == 16 ? 1152u : 2304u);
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
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int topk(QS_PARAM_REF(Params)) { return int(tnx_fc_lmh_topk); }
    static QS_DEVICE QS_FORCEINLINE int topk_p1() { return int(tnx_fc_lmh_topk_p1); }
    static QS_DEVICE QS_FORCEINLINE bool is_row() { return tnx_fc_n8g_row != 0u; }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE float round_score(float sc, QS_PARAM_REF(Params) p) {
        return tnx_lmh_round_cap(sc, tnx_fc_lmh_out_dt, tnx_fc_lmh_has_softcap != 0u, p.qs__op_softcap_bits, p.qs__op_inv_softcap_bits);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void emit_topk_nolse(
        QS_CONST_REF(Bindings) b, int m, int TOPK, int VOCAB, uint lane, float v, int id
    ) {
        const float h8_max = tnx_lmh_simd_fmax(v);
        if (as_type<uint>(h8_max) == 0x7F800000u) {
            if (lane == 0u) {
                for (int r = 0; r < TOPK; ++r) {
                    const size_t out_at = size_t(m) * size_t(TOPK) + size_t(r);
                    b.qs__op_top_ids[out_at] = VOCAB;
                    b.qs__op_top_lps[out_at] = NAN;
                }
            }
            return;
        }
        for (int r = 0; r < TOPK; ++r) {
            const float best = tnx_lmh_simd_fmax(v);
            const uint best_idu = tnx_lmh_simd_umin((v == best) ? uint(id) : 0xFFFFFFFFu);
            const uint win = tnx_lmh_simd_umin((v == best && uint(id) == best_idu) ? lane : 64u);
            if (lane == 0u) {
                const size_t out_at = size_t(m) * size_t(TOPK) + size_t(r);
                b.qs__op_top_ids[out_at] = (tnx_lmh_isfinite(best) && best_idu < uint(VOCAB)) ? int(best_idu) : 0;
                b.qs__op_top_lps[out_at] = tnx_lmh_isfinite(best) ? best : -INFINITY;
            }
            if (lane == win) {
                v = -INFINITY;
                id = VOCAB;
            }
        }
    }
#endif
};

struct Q2RerankExtF16GreedyK16Loader { typedef Q2RerankExtF16LoaderBase<false, false, 16> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2RerankExtF16GreedyK32Loader { typedef Q2RerankExtF16LoaderBase<false, false, 32> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2RerankExtF16TopKNoLseLoader { typedef Q2RerankExtF16LoaderBase<false, true,  32> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2RerankExtF16TopKLseLoader   { typedef Q2RerankExtF16LoaderBase<true,  true,  32> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };

} // namespace qs_hooks

namespace qs_cores {

// =============================================================================
// Dedicated verbatim-v1 STEP 15 NAX small-M LSE core (`Q2_WIDE_NAX_SMALLM`, `NEED_LSE=1`)
// Preserves v1 `src/w8a8/hint8_decode.metal:4237-4496` layout and epilogue verbatim while
// specializing shape constants via Metal 4.0 function constants and preserving `#131`
// non-finite row poisoning (`row_nf` -> `NAN`/`VOCAB`).
// =============================================================================
struct Q2G64NaxSmallMLseCore {
    QS_STATIC_CONSTEXPR qs_u32 kSmemBytes = 4u * 16u * 72u * 2u; // 9,216 B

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
        using namespace mpp::tensor_ops;
        using qs_hooks::tnx_lmh_imin_v1;
        using qs_hooks::tnx_lmh_isfinite;
        using qs_hooks::tnx_lmh_round_cap;
        using qs_hooks::tnx_lmh_simd_fmax_v1;
        using qs_hooks::tnx_lmh_simd_umin;

        constexpr int NSG = 4;
        constexpr int BN_SG = 16;
        constexpr int BN = NSG * BN_SG; // 64
        constexpr int BK = 64;
        constexpr int W_STRIDE = 72;

        const int M = int(p.qs__op_m_rows);
        const int rows0 = tnx_lmh_imin_v1(16, M);
        const int K = int(tnx_fc_n8g_k);
        const int ng64 = K / 64;
        const int VOCAB = int(tnx_fc_lmh_vocab);
        const int NUM_TGS = int(tnx_fc_lmh_num_tgs);
        const int TOP_K_P1 = int(tnx_fc_lmh_topk_p1);
        const bool has_mask = (tnx_fc_lmh_has_mask != 0u);
        const uint out_dt = tnx_fc_lmh_out_dt;
        const bool has_softcap = (tnx_fc_lmh_has_softcap != 0u);

        const uint sgi = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        const int row_in_sg = int(lane >> 1);
        const int half_k = int(lane & 1u);
        const int tgid = int(QS_BLOCK_IDX_X());
        const int n0 = tgid * BN;
        const int n_sg = n0 + int(sgi) * BN_SG;
        const int n_row = n_sg + row_in_sg;
        const bool live_row = (n_row < VOCAB);

        threadgroup half* w_sg = reinterpret_cast<threadgroup half*>(smem_raw) + int(sgi) * (BN_SG * W_STRIDE);
        threadgroup half* w_dst = w_sg + row_in_sg * W_STRIDE + half_k * 32;
        threadgroup float* scores_all = reinterpret_cast<threadgroup float*>(smem_raw);
        threadgroup float* scores_sg = scores_all + int(sgi) * (16 * BN_SG);

        const ushort4 q2_mask_h = ushort4(0x6400u);
        const half4 q2_bias_h = half4(1024.0h);
#define TNX_V1_Q2_NAX_DECODE16(u_, h0_, h1_, h2_, h3_)                                      \
        do {                                                                                \
            const uint uv_ = (u_);                                                          \
            const ushort4 a0_ = ushort4(uv_, uv_ >> 2, uv_ >> 4, uv_ >> 6) & ushort4(3u);   \
            const ushort4 a1_ = ushort4(uv_ >> 8, uv_ >> 10, uv_ >> 12, uv_ >> 14) & ushort4(3u); \
            const ushort4 a2_ = ushort4(uv_ >> 16, uv_ >> 18, uv_ >> 20, uv_ >> 22) & ushort4(3u); \
            const ushort4 a3_ = ushort4(uv_ >> 24, uv_ >> 26, uv_ >> 28, uv_ >> 30) & ushort4(3u); \
            (h0_) = as_type<half4>(a0_ | q2_mask_h) - q2_bias_h;                            \
            (h1_) = as_type<half4>(a1_ | q2_mask_h) - q2_bias_h;                            \
            (h2_) = as_type<half4>(a2_ | q2_mask_h) - q2_bias_h;                            \
            (h3_) = as_type<half4>(a3_ | q2_mask_h) - q2_bias_h;                            \
        } while (0)

        const device uchar* w_row = live_row ? (b.qs__op_wq_q2 + size_t(n_row) * size_t(K / 4) + size_t(half_k) * 8u) : nullptr;
        const device half* ws_q2 = reinterpret_cast<const device half*>(b.qs__op_ws_q2);
        const device half* wb_q2 = reinterpret_cast<const device half*>(b.qs__op_wb_q2);
        const size_t sb_row_off = live_row ? (size_t(n_row) * size_t(ng64)) : 0u;

        constexpr auto mm_desc = matmul2d_descriptor(
            16, BN_SG, BK, false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<mm_desc, metal::execution_simdgroup> gemm_op;

        const device half* x_p0 = reinterpret_cast<const device half*>(b.qs__op_x_rot);
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tA_ref(
            const_cast<device half*>(x_p0),
            dextents<int32_t, 2>(BK, rows0),
            array<int32_t, 2>({1, K}));
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(
            w_sg,
            dextents<int32_t, 2>(BK, BN_SG),
            array<int32_t, 2>({1, W_STRIDE}));
        auto c0 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
        TNX_FOR_HELD_V(c0, ci0) c0[ci0] = 0.0f;

        uint2 pw_cur = live_row ? *reinterpret_cast<const device uint2*>(w_row) : uint2(0);
        half qs_cur = live_row ? ws_q2[sb_row_off] : 0.0h;
        half qb_cur = live_row ? wb_q2[sb_row_off] : 0.0h;

        for (int g = 0; g < ng64; ++g) {
            uint2 pw_nxt = uint2(0);
            half qs_nxt = 0.0h;
            half qb_nxt = 0.0h;
            const int g_nxt = g + 1;
            if (g_nxt < ng64 && live_row) {
                pw_nxt = *reinterpret_cast<const device uint2*>(w_row + size_t(g_nxt) * 16u);
                qs_nxt = ws_q2[sb_row_off + size_t(g_nxt)];
                qb_nxt = wb_q2[sb_row_off + size_t(g_nxt)];
            }

            if (live_row) {
                const half4 qs4 = half4(qs_cur);
                const half4 qb4 = half4(qb_cur);
                half4 h0, h1, h2, h3;
                TNX_V1_Q2_NAX_DECODE16(pw_cur.x, h0, h1, h2, h3);
                *reinterpret_cast<threadgroup uint4*>(w_dst + 0)  = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
                *reinterpret_cast<threadgroup uint4*>(w_dst + 8)  = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
                TNX_V1_Q2_NAX_DECODE16(pw_cur.y, h0, h1, h2, h3);
                *reinterpret_cast<threadgroup uint4*>(w_dst + 16) = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
                *reinterpret_cast<threadgroup uint4*>(w_dst + 24) = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
            } else {
#pragma clang loop unroll(full)
                for (int u = 0; u < 4; ++u) {
                    *reinterpret_cast<threadgroup uint4*>(w_dst + u * 8) = uint4(0);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const size_t k_off = size_t(g) * 64u;
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tA0(
                const_cast<device half*>(x_p0 + k_off),
                dextents<int32_t, 2>(BK, rows0),
                array<int32_t, 2>({1, K}));
            gemm_op.run(tA0, tB, c0);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            pw_cur = pw_nxt;
            qs_cur = qs_nxt;
            qb_cur = qb_nxt;
        }
#undef TNX_V1_Q2_NAX_DECODE16

        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(
            scores_sg,
            dextents<int32_t, 2>(BN_SG, 16),
            array<int32_t, 2>({1, BN_SG}));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c0.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int r = int(sgi); r < rows0; r += NSG) {
            const size_t ms_idx = size_t(r) * size_t(NUM_TGS) + size_t(tgid);
            float top_v = -INFINITY;
            int top_i = VOCAB;
            float acc_max = -INFINITY;
            float acc_sum = 0.0f;
            uint row_nf = 0u;
#pragma clang loop unroll(full)
            for (int c32 = 0; c32 < 2; ++c32) {
                const int sg_c = c32 * 2 + int(lane >> 4);
                const int local_col = int(lane & 15u);
                const int col_n = n0 + c32 * 32 + int(lane);
                float val = -INFINITY;
                int idx = VOCAB;
                if (col_n < VOCAB) {
                    bool is_masked = false;
                    if (has_mask) is_masked = (b.qs__op_mask[col_n] != 0u);
                    if (!is_masked) {
                        const float cval = tnx_lmh_round_cap(
                            scores_all[sg_c * (16 * BN_SG) + r * BN_SG + local_col],
                            out_dt, has_softcap, p.qs__op_softcap_bits, p.qs__op_inv_softcap_bits);
                        if (tnx_lmh_isfinite(cval)) {
                            val = cval;
                            idx = col_n;
                        } else {
                            row_nf = 1u;
                        }
                    }
                }
                {
                    const float lmax = tnx_lmh_simd_fmax_v1(val);
                    const float lsum = simd_sum((tnx_lmh_isfinite(val) && tnx_lmh_isfinite(lmax)) ? metal::exp(val - lmax) : 0.0f);
                    if (tnx_lmh_isfinite(lmax) && lsum > 0.0f) {
                        if (acc_max == -INFINITY) {
                            acc_max = lmax;
                            acc_sum = lsum;
                        } else if (lmax > acc_max) {
                            acc_sum = acc_sum * metal::exp(acc_max - lmax) + lsum;
                            acc_max = lmax;
                        } else {
                            acc_sum += lsum * metal::exp(lmax - acc_max);
                        }
                    }
                }
                if (c32 == 0) {
#pragma clang loop unroll(full)
                    for (int kr = 0; kr < TOP_K_P1; ++kr) {
                        const float bval = tnx_lmh_simd_fmax_v1(val);
                        const uint bidu = tnx_lmh_simd_umin((val == bval) ? uint(idx) : 0xFFFFFFFFu);
                        const uint win = tnx_lmh_simd_umin((val == bval && uint(idx) == bidu) ? lane : 64u);
                        if (lane == uint(kr)) {
                            top_v = bval;
                            top_i = tnx_lmh_isfinite(bval) ? int(bidu) : VOCAB;
                        }
                        if (lane == win) {
                            val = -INFINITY;
                            idx = VOCAB;
                        }
                    }
                } else {
                    const float thresh_v = simd_shuffle(top_v, ushort(TOP_K_P1 - 1));
                    const int thresh_i = simd_shuffle(top_i, ushort(TOP_K_P1 - 1));
                    const float cmax = tnx_lmh_simd_fmax_v1(val);
                    const uint cidu = tnx_lmh_simd_umin((val == cmax) ? uint(idx) : 0xFFFFFFFFu);
                    if (cmax > thresh_v || (cmax == thresh_v && cidu < uint(thresh_i))) {
                        float mv = (lane < uint(TOP_K_P1)) ? top_v : -INFINITY;
                        int mi = (lane < uint(TOP_K_P1)) ? top_i : VOCAB;
#pragma clang loop unroll(full)
                        for (int kr = 0; kr < TOP_K_P1; ++kr) {
                            const float bval = tnx_lmh_simd_fmax_v1(val);
                            const uint bidu = tnx_lmh_simd_umin((val == bval) ? uint(idx) : 0xFFFFFFFFu);
                            const uint win = tnx_lmh_simd_umin((val == bval && uint(idx) == bidu) ? lane : 64u);
                            if (lane == uint(TOP_K_P1 + kr)) {
                                mv = bval;
                                mi = tnx_lmh_isfinite(bval) ? int(bidu) : VOCAB;
                            }
                            if (lane == win) {
                                val = -INFINITY;
                                idx = VOCAB;
                            }
                        }
#pragma clang loop unroll(full)
                        for (int kr = 0; kr < TOP_K_P1; ++kr) {
                            const float bval = tnx_lmh_simd_fmax_v1(mv);
                            const uint bidu = tnx_lmh_simd_umin((mv == bval) ? uint(mi) : 0xFFFFFFFFu);
                            const uint win = tnx_lmh_simd_umin((mv == bval && uint(mi) == bidu) ? lane : 64u);
                            if (lane == uint(kr)) {
                                top_v = bval;
                                top_i = tnx_lmh_isfinite(bval) ? int(bidu) : VOCAB;
                            }
                            if (lane == win) {
                                mv = -INFINITY;
                                mi = VOCAB;
                            }
                        }
                    }
                }
            }
            const bool tg_row_nonfinite = simd_any(row_nf != 0u);
            if (lane == 0u) {
                b.qs__op_out_max[ms_idx] = tg_row_nonfinite ? NAN : acc_max;
                b.qs__op_out_sum[ms_idx] = tg_row_nonfinite ? NAN : acc_sum;
            }
            if (lane < uint(TOP_K_P1)) {
                const size_t base_k = ms_idx * size_t(TOP_K_P1);
                const bool poison_slot = tg_row_nonfinite && (lane == 0u);
                b.qs__op_out_v[base_k + size_t(lane)] = poison_slot ? NAN : top_v;
                b.qs__op_out_i[base_k + size_t(lane)] = (!poison_slot && tnx_lmh_isfinite(top_v)) ? top_i : VOCAB;
            }
        }
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

// =============================================================================
// Dedicated verbatim-v1 STEP 15 NAX BN=128 core (`Q2_WIDE_NAX`, `NEED_LSE=0|1`, Rows 03 & 04)
// Preserves v1 `src/w8a8/hint8_decode.metal:3893-4224` layout, 4-tile M-chunk K-loop, and
// 128-column epilogue verbatim while specializing shape constants via Metal 4.0 function
// constants and preserving `#131` non-finite row poisoning (`row_nf` -> `NAN`/`VOCAB`).
// =============================================================================
struct Q2G64NaxBn128Core {
    QS_STATIC_CONSTEXPR qs_u32 kSmemBytes = 4u * 32u * 72u * 2u; // 18,432 B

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
        using namespace mpp::tensor_ops;
        using qs_hooks::tnx_lmh_imax_v1;
        using qs_hooks::tnx_lmh_imin_v1;
        using qs_hooks::tnx_lmh_isfinite;
        using qs_hooks::tnx_lmh_round_cap;
        using qs_hooks::tnx_lmh_simd_fmax_v1;
        using qs_hooks::tnx_lmh_simd_umin;

        typedef typename Binding::in_t::Impl Loader;
        constexpr bool NEED_LSE = Loader::kNeedLse;
        constexpr int NSG = 4;
        constexpr int BN_SG = 32;
        constexpr int BN = NSG * BN_SG; // 128
        constexpr int BK = 64;
        constexpr int W_STRIDE = 72;

        const int M = int(p.qs__op_m_rows);
        const int K = int(tnx_fc_n8g_k);
        const int ng64 = K / 64;
        const int VOCAB = int(tnx_fc_lmh_vocab);
        const int NUM_TGS = int(tnx_fc_lmh_num_tgs);
        const int TOP_K_P1 = int(tnx_fc_lmh_topk_p1);
        const bool has_mask = (tnx_fc_lmh_has_mask != 0u);
        const uint out_dt = tnx_fc_lmh_out_dt;
        const bool has_softcap = (tnx_fc_lmh_has_softcap != 0u);
        const bool topk1 = Loader::topk1();

        const uint sgi = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        const int tgid = int(QS_BLOCK_IDX_X());
        const int n0 = tgid * BN;
        const int n_sg = n0 + int(sgi) * BN_SG;
        const int n_row = n_sg + int(lane);
        const bool live_row = (n_row < VOCAB);

        threadgroup half* w_sg = reinterpret_cast<threadgroup half*>(smem_raw) + int(sgi) * (BN_SG * W_STRIDE);
        threadgroup half* w_dst = w_sg + int(lane) * W_STRIDE;
        threadgroup float* scores_all = reinterpret_cast<threadgroup float*>(smem_raw);
        threadgroup float* scores_sg = scores_all + int(sgi) * (16 * BN_SG);

        const ushort4 q2_mask_h = ushort4(0x6400u);
        const half4 q2_bias_h = half4(1024.0h);
#define TNX_V1_BN128_DECODE16(u_, h0_, h1_, h2_, h3_)                                       \
        do {                                                                                \
            const uint uv_ = (u_);                                                          \
            const ushort4 a0_ = ushort4(uv_, uv_ >> 2, uv_ >> 4, uv_ >> 6) & ushort4(3u);   \
            const ushort4 a1_ = ushort4(uv_ >> 8, uv_ >> 10, uv_ >> 12, uv_ >> 14) & ushort4(3u); \
            const ushort4 a2_ = ushort4(uv_ >> 16, uv_ >> 18, uv_ >> 20, uv_ >> 22) & ushort4(3u); \
            const ushort4 a3_ = ushort4(uv_ >> 24, uv_ >> 26, uv_ >> 28, uv_ >> 30) & ushort4(3u); \
            (h0_) = as_type<half4>(a0_ | q2_mask_h) - q2_bias_h;                            \
            (h1_) = as_type<half4>(a1_ | q2_mask_h) - q2_bias_h;                            \
            (h2_) = as_type<half4>(a2_ | q2_mask_h) - q2_bias_h;                            \
            (h3_) = as_type<half4>(a3_ | q2_mask_h) - q2_bias_h;                            \
        } while (0)

        const device uchar* w_row = live_row ? (b.qs__op_wq_q2 + size_t(n_row) * size_t(K / 4)) : nullptr;
        const device half* ws_q2 = reinterpret_cast<const device half*>(b.qs__op_ws_q2);
        const device half* wb_q2 = reinterpret_cast<const device half*>(b.qs__op_wb_q2);
        const size_t sb_row_off = live_row ? (size_t(n_row) * size_t(ng64)) : 0u;
        const device half* x_all = reinterpret_cast<const device half*>(b.qs__op_x_rot);

        constexpr auto mm_desc = matmul2d_descriptor(
            16, BN_SG, BK, false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<mm_desc, metal::execution_simdgroup> gemm_op;

        tensor<device half, dextents<int32_t, 2>, tensor_inline> tA_ref(
            const_cast<device half*>(x_all),
            dextents<int32_t, 2>(BK, tnx_lmh_imin_v1(16, M)),
            array<int32_t, 2>({1, K}));
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(
            w_sg,
            dextents<int32_t, 2>(BK, BN_SG),
            array<int32_t, 2>({1, W_STRIDE}));
        auto c0 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
        auto c1 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
        auto c2 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
        auto c3 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();

        for (int m_chunk = 0; m_chunk < M; m_chunk += 64) {
            const int rows_chunk = tnx_lmh_imin_v1(64, M - m_chunk);
            const int n_tiles = (rows_chunk + 15) / 16;
            const int rows0 = tnx_lmh_imin_v1(16, rows_chunk);
            const int rows1 = tnx_lmh_imax_v1(0, tnx_lmh_imin_v1(16, rows_chunk - 16));
            const int rows2 = tnx_lmh_imax_v1(0, tnx_lmh_imin_v1(16, rows_chunk - 32));
            const int rows3 = tnx_lmh_imax_v1(0, tnx_lmh_imin_v1(16, rows_chunk - 48));

            TNX_FOR_HELD_V(c0, ci0) c0[ci0] = 0.0f;
            if (n_tiles > 1) { TNX_FOR_HELD_V(c1, ci1) c1[ci1] = 0.0f; }
            if (n_tiles > 2) { TNX_FOR_HELD_V(c2, ci2) c2[ci2] = 0.0f; }
            if (n_tiles > 3) { TNX_FOR_HELD_V(c3, ci3) c3[ci3] = 0.0f; }

            const device half* x_p0 = x_all + size_t(m_chunk) * size_t(K);
            const device half* x_p1 = x_p0 + size_t(16) * size_t(K);
            const device half* x_p2 = x_p0 + size_t(32) * size_t(K);
            const device half* x_p3 = x_p0 + size_t(48) * size_t(K);

            uint4 pw_cur = live_row ? *reinterpret_cast<const device uint4*>(w_row) : uint4(0);
            half qs_cur = live_row ? ws_q2[sb_row_off] : 0.0h;
            half qb_cur = live_row ? wb_q2[sb_row_off] : 0.0h;

            for (int g = 0; g < ng64; ++g) {
                uint4 pw_nxt = uint4(0);
                half qs_nxt = 0.0h;
                half qb_nxt = 0.0h;
                const int g_nxt = g + 1;
                if (g_nxt < ng64 && live_row) {
                    pw_nxt = *reinterpret_cast<const device uint4*>(w_row + size_t(g_nxt) * 16u);
                    qs_nxt = ws_q2[sb_row_off + size_t(g_nxt)];
                    qb_nxt = wb_q2[sb_row_off + size_t(g_nxt)];
                }

                if (live_row) {
                    const half4 qs4 = half4(qs_cur);
                    const half4 qb4 = half4(qb_cur);
                    half4 h0, h1, h2, h3;
                    TNX_V1_BN128_DECODE16(pw_cur.x, h0, h1, h2, h3);
                    *reinterpret_cast<threadgroup uint4*>(w_dst + 0)  = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
                    *reinterpret_cast<threadgroup uint4*>(w_dst + 8)  = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
                    TNX_V1_BN128_DECODE16(pw_cur.y, h0, h1, h2, h3);
                    *reinterpret_cast<threadgroup uint4*>(w_dst + 16) = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
                    *reinterpret_cast<threadgroup uint4*>(w_dst + 24) = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
                    TNX_V1_BN128_DECODE16(pw_cur.z, h0, h1, h2, h3);
                    *reinterpret_cast<threadgroup uint4*>(w_dst + 32) = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
                    *reinterpret_cast<threadgroup uint4*>(w_dst + 40) = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
                    TNX_V1_BN128_DECODE16(pw_cur.w, h0, h1, h2, h3);
                    *reinterpret_cast<threadgroup uint4*>(w_dst + 48) = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
                    *reinterpret_cast<threadgroup uint4*>(w_dst + 56) = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
                } else {
#pragma clang loop unroll(full)
                    for (int u = 0; u < 8; ++u) {
                        *reinterpret_cast<threadgroup uint4*>(w_dst + u * 8) = uint4(0);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                const size_t k_off = size_t(g) * 64u;
                tensor<device half, dextents<int32_t, 2>, tensor_inline> tA0(
                    const_cast<device half*>(x_p0 + k_off),
                    dextents<int32_t, 2>(BK, rows0),
                    array<int32_t, 2>({1, K}));
                gemm_op.run(tA0, tB, c0);
                if (n_tiles > 1) {
                    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA1(
                        const_cast<device half*>(x_p1 + k_off),
                        dextents<int32_t, 2>(BK, rows1),
                        array<int32_t, 2>({1, K}));
                    gemm_op.run(tA1, tB, c1);
                }
                if (n_tiles > 2) {
                    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA2(
                        const_cast<device half*>(x_p2 + k_off),
                        dextents<int32_t, 2>(BK, rows2),
                        array<int32_t, 2>({1, K}));
                    gemm_op.run(tA2, tB, c2);
                }
                if (n_tiles > 3) {
                    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA3(
                        const_cast<device half*>(x_p3 + k_off),
                        dextents<int32_t, 2>(BK, rows3),
                        array<int32_t, 2>({1, K}));
                    gemm_op.run(tA3, tB, c3);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                pw_cur = pw_nxt;
                qs_cur = qs_nxt;
                qb_cur = qb_nxt;
            }

            tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(
                scores_sg,
                dextents<int32_t, 2>(BN_SG, 16),
                array<int32_t, 2>({1, BN_SG}));
            for (int t = 0; t < n_tiles; ++t) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (t == 0) {
                    c0.store(tS);
                } else if (t == 1) {
                    c1.store(tS);
                } else if (t == 2) {
                    c2.store(tS);
                } else {
                    c3.store(tS);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const int m_t = m_chunk + t * 16;
                const int rows_t = tnx_lmh_imin_v1(16, M - m_t);
                for (int r = int(sgi); r < rows_t; r += NSG) {
                    const int m_row = m_t + r;
                    const size_t ms_idx = size_t(m_row) * size_t(NUM_TGS) + size_t(tgid);
                    uint row_nf = 0u;
                    if (!NEED_LSE && topk1) {
                        float best_v = -INFINITY;
                        int best_i = VOCAB;
#pragma clang loop unroll(full)
                        for (int sg_c = 0; sg_c < NSG; ++sg_c) {
                            const int col_n = n0 + sg_c * BN_SG + int(lane);
                            if (col_n < VOCAB) {
                                bool is_masked = false;
                                if (has_mask) is_masked = (b.qs__op_mask[col_n] != 0u);
                                if (!is_masked) {
                                    const float cval = tnx_lmh_round_cap(
                                        scores_all[sg_c * (16 * BN_SG) + r * BN_SG + int(lane)],
                                        out_dt, has_softcap, p.qs__op_softcap_bits, p.qs__op_inv_softcap_bits);
                                    if (tnx_lmh_isfinite(cval)) {
                                        if (cval > best_v || (cval == best_v && col_n < best_i)) {
                                            best_v = cval;
                                            best_i = col_n;
                                        }
                                    } else {
                                        row_nf = 1u;
                                    }
                                }
                            }
                        }
                        const bool tg_row_nonfinite = simd_any(row_nf != 0u);
                        const float pmax = tnx_lmh_simd_fmax_v1(best_v);
                        const uint pidu = tnx_lmh_simd_umin((best_v == pmax) ? uint(best_i) : 0xFFFFFFFFu);
                        if (lane == 0u) {
                            b.qs__op_out_v[ms_idx] = tg_row_nonfinite ? NAN : pmax;
                            b.qs__op_out_i[ms_idx] = (!tg_row_nonfinite && tnx_lmh_isfinite(pmax)) ? int(pidu) : VOCAB;
                        }
                    } else {
                        float top_v = -INFINITY;
                        int top_i = VOCAB;
                        float acc_max = -INFINITY;
                        float acc_sum = 0.0f;
#pragma clang loop unroll(full)
                        for (int sg_c = 0; sg_c < NSG; ++sg_c) {
                            const int col_n = n0 + sg_c * BN_SG + int(lane);
                            float val = -INFINITY;
                            int idx = VOCAB;
                            if (col_n < VOCAB) {
                                bool is_masked = false;
                                if (has_mask) is_masked = (b.qs__op_mask[col_n] != 0u);
                                if (!is_masked) {
                                    const float cval = tnx_lmh_round_cap(
                                        scores_all[sg_c * (16 * BN_SG) + r * BN_SG + int(lane)],
                                        out_dt, has_softcap, p.qs__op_softcap_bits, p.qs__op_inv_softcap_bits);
                                    if (tnx_lmh_isfinite(cval)) {
                                        val = cval;
                                        idx = col_n;
                                    } else {
                                        row_nf = 1u;
                                    }
                                }
                            }
                            if constexpr (NEED_LSE) {
                                const float lmax = tnx_lmh_simd_fmax_v1(val);
                                const float lsum = simd_sum((tnx_lmh_isfinite(val) && tnx_lmh_isfinite(lmax)) ? metal::exp(val - lmax) : 0.0f);
                                if (tnx_lmh_isfinite(lmax) && lsum > 0.0f) {
                                    if (acc_max == -INFINITY) {
                                        acc_max = lmax;
                                        acc_sum = lsum;
                                    } else if (lmax > acc_max) {
                                        acc_sum = acc_sum * metal::exp(acc_max - lmax) + lsum;
                                        acc_max = lmax;
                                    } else {
                                        acc_sum += lsum * metal::exp(lmax - acc_max);
                                    }
                                }
                            }
                            if (sg_c == 0) {
#pragma clang loop unroll(full)
                                for (int kr = 0; kr < TOP_K_P1; ++kr) {
                                    const float bval = tnx_lmh_simd_fmax_v1(val);
                                    const uint bidu = tnx_lmh_simd_umin((val == bval) ? uint(idx) : 0xFFFFFFFFu);
                                    const uint win = tnx_lmh_simd_umin((val == bval && uint(idx) == bidu) ? lane : 64u);
                                    if (lane == uint(kr)) {
                                        top_v = bval;
                                        top_i = tnx_lmh_isfinite(bval) ? int(bidu) : VOCAB;
                                    }
                                    if (lane == win) {
                                        val = -INFINITY;
                                        idx = VOCAB;
                                    }
                                }
                            } else {
                                const float thresh_v = simd_shuffle(top_v, ushort(TOP_K_P1 - 1));
                                const int thresh_i = simd_shuffle(top_i, ushort(TOP_K_P1 - 1));
                                const float cmax = tnx_lmh_simd_fmax_v1(val);
                                const uint cidu = tnx_lmh_simd_umin((val == cmax) ? uint(idx) : 0xFFFFFFFFu);
                                if (cmax > thresh_v || (cmax == thresh_v && cidu < uint(thresh_i))) {
                                    float mv = (lane < uint(TOP_K_P1)) ? top_v : -INFINITY;
                                    int mi = (lane < uint(TOP_K_P1)) ? top_i : VOCAB;
#pragma clang loop unroll(full)
                                    for (int kr = 0; kr < TOP_K_P1; ++kr) {
                                        const float bval = tnx_lmh_simd_fmax_v1(val);
                                        const uint bidu = tnx_lmh_simd_umin((val == bval) ? uint(idx) : 0xFFFFFFFFu);
                                        const uint win = tnx_lmh_simd_umin((val == bval && uint(idx) == bidu) ? lane : 64u);
                                        if (lane == uint(TOP_K_P1 + kr)) {
                                            mv = bval;
                                            mi = tnx_lmh_isfinite(bval) ? int(bidu) : VOCAB;
                                        }
                                        if (lane == win) {
                                            val = -INFINITY;
                                            idx = VOCAB;
                                        }
                                    }
#pragma clang loop unroll(full)
                                    for (int kr = 0; kr < TOP_K_P1; ++kr) {
                                        const float bval = tnx_lmh_simd_fmax_v1(mv);
                                        const uint bidu = tnx_lmh_simd_umin((mv == bval) ? uint(mi) : 0xFFFFFFFFu);
                                        const uint win = tnx_lmh_simd_umin((mv == bval && uint(mi) == bidu) ? lane : 64u);
                                        if (lane == uint(kr)) {
                                            top_v = bval;
                                            top_i = tnx_lmh_isfinite(bval) ? int(bidu) : VOCAB;
                                        }
                                        if (lane == win) {
                                            mv = -INFINITY;
                                            mi = VOCAB;
                                        }
                                    }
                                }
                            }
                        }
                        const bool tg_row_nonfinite = simd_any(row_nf != 0u);
                        if constexpr (NEED_LSE) {
                            if (lane == 0u) {
                                b.qs__op_out_max[ms_idx] = tg_row_nonfinite ? NAN : acc_max;
                                b.qs__op_out_sum[ms_idx] = tg_row_nonfinite ? NAN : acc_sum;
                            }
                        }
                        if (lane < uint(TOP_K_P1)) {
                            const size_t base_k = ms_idx * size_t(TOP_K_P1);
                            const bool poison_slot = tg_row_nonfinite && (lane == 0u);
                            b.qs__op_out_v[base_k + size_t(lane)] = poison_slot ? NAN : top_v;
                            b.qs__op_out_i[base_k + size_t(lane)] = (!poison_slot && tnx_lmh_isfinite(top_v)) ? top_i : VOCAB;
                        }
                    }
                }
            }
            if (m_chunk + 64 < M) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
#undef TNX_V1_BN128_DECODE16
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // QS_NAX_INT8_F5B_Q2_EXT_QKH_HPP
