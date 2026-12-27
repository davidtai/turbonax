// SPDX-License-Identifier: Apache-2.0
// Extended Q2-G64 LM-head loaders and single-owner extended implementations (`groups/nax_int8/`):
//   - 6x `Q2G64NaxSmallMCore` extended W2A16 NAX (`smallm_bn64`, `m128_bn64`, `bn128` x `nolse`/`lse`)
//     all backed by ONE parameterized NAX K-loop + epilogue (`q2_nax_ext_run`).
//   - 6x `Q2G64GemvTop32Core` extended SIMT GEMV & WideGemv (`tm1`/`tm8`/`widereg` x `nolse`/`lse`, 0 allocas)
//     all sharing `tnx_q2_decode16`, `tnx_q2_dot32_dev`, `tnx_q2_x_sum64_row`, `tnx_q2_bitonic_merge`,
//     and `tnx_lmh_lse_merge` / `tnx_lmh_simd_*`.
//   - 3x `Q2Top32RerankBlkCore` extended `f16` rerank (`greedy`, `topk_nolse`, `topk_lse`).
//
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
                        }
                    }
                }
            }
            const float pmax = tnx_lmh_simd_fmax(best_v);
            const uint pidu = tnx_lmh_simd_umin((best_v == pmax) ? uint(best_i) : 0xFFFFFFFFu);
            if (lane == 0u) {
                b.qs__op_out_v[ms_idx] = pmax;
                b.qs__op_out_i[ms_idx] = tnx_lmh_isfinite(pmax) ? int(pidu) : VOCAB;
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
            if constexpr (NEED_LSE) {
                if (lane == 0u) {
                    b.qs__op_out_max[ms_idx] = acc_max;
                    b.qs__op_out_sum[ms_idx] = acc_sum;
                }
            }
            if (lane < uint(TOP_K_P1)) {
                const size_t base_k = ms_idx * size_t(TOP_K_P1);
                b.qs__op_out_v[base_k + size_t(lane)] = top_v;
                b.qs__op_out_i[base_k + size_t(lane)] = tnx_lmh_isfinite(top_v) ? top_i : VOCAB;
            }
        }
    }
}

/// Single-owner NAX K-loop + epilogue driver for ALL 3 extended NAX Pass-1 configurations:
///   - `smallm_bn64`: `<64, 16, 1, 1>` (`matmul2d(16,16,64)`, 1x4 SG, 1 tile, uint2 decode, simdgroup_barrier, 9 KB SMEM)
///   - `m128_bn64`:   `<64, 32, 2, 4>` (`matmul2d(16,32,64)`, 2x2 SG, 4 interleaved tiles, uint2 decode, threadgroup_barrier, 9 KB SMEM)
///   - `bn128`:       `<128, 32, 1, 4>` (`matmul2d(16,32,64)`, 1x4 SG, 4 tiles, uint4 decode, simdgroup_barrier, 18 KB SMEM)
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

    for (int m_chunk = 0; m_chunk < M; m_chunk += kChunkRows) {
        const int rows_chunk = tnx_lmh_imin(kChunkRows, M - m_chunk);
        const int n_bands = (rows_chunk + kBandRows - 1) / kBandRows;
        const int r0 = tnx_lmh_imax(0, tnx_lmh_imin(16, rows_chunk - off0));
        const int r1 = (kTiles > 1) ? tnx_lmh_imax(0, tnx_lmh_imin(16, rows_chunk - off1)) : 0;
        const int r2 = (kTiles > 2) ? tnx_lmh_imax(0, tnx_lmh_imin(16, rows_chunk - off2)) : 0;
        const int r3 = (kTiles > 3) ? tnx_lmh_imax(0, tnx_lmh_imin(16, rows_chunk - off3)) : 0;

        zero_fn(r0, r1, r2, r3);

        const device half* x_chunk = x_all + size_t(m_chunk) * size_t(K);
        const device half* x_p0 = x_chunk + size_t(off0) * size_t(K);
        const device half* x_p1 = x_chunk + size_t(off1) * size_t(K);
        const device half* x_p2 = x_chunk + size_t(off2) * size_t(K);
        const device half* x_p3 = x_chunk + size_t(off3) * size_t(K);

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
        if (m_chunk + kChunkRows < M) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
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
            [&](int r0, int, int, int) __attribute__((always_inline)) {
                if (r0 > 0) { TNX_FOR_HELD_V(c0, ci0) c0[ci0] = 0.0f; }
            },
            [&](size_t k_off, const device half* xp0, const device half*, const device half*, const device half*, int r0, int, int, int) __attribute__((always_inline)) {
                if (r0 > 0) {
                    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA0(
                        const_cast<device half*>(xp0 + k_off), dextents<int32_t, 2>(BK, r0), array<int32_t, 2>({1, K}));
                    gemm_op.run(tA0, tB, c0);
                }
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
                if (r0 > 0) { TNX_FOR_HELD_V(c0, ci0) c0[ci0] = 0.0f; }
                if (r1 > 0) { TNX_FOR_HELD_V(c1, ci1) c1[ci1] = 0.0f; }
                if (r2 > 0) { TNX_FOR_HELD_V(c2, ci2) c2[ci2] = 0.0f; }
                if (r3 > 0) { TNX_FOR_HELD_V(c3, ci3) c3[ci3] = 0.0f; }
            },
            [&](size_t k_off, const device half* xp0, const device half* xp1, const device half* xp2, const device half* xp3,
                int r0, int r1, int r2, int r3) __attribute__((always_inline)) {
                if (r0 > 0) {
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

/// Single-owner scalarized extended STEP 15 SIMT GEMV (`TM=1/8`, `M=1..1024`, `TOP_K_P1=1..32`)
/// & WideGemv (`WIDE_REG_W`, `TM=8`, `M=17..128`, `K<=2048`, `TOP_K_P1=1..8`) -> 0 stack allocas.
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
    constexpr int TM = Loader::kBm;
    constexpr bool WIDE_REG_W = Loader::kWideRegW;
    constexpr bool NEED_LSE = Loader::kNeedLse;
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

    if constexpr (WIDE_REG_W) {
        constexpr int WIDE_CAP = 128;
        constexpr int MAX_TOPK = 8;
        threadgroup float* x_sum64 = reinterpret_cast<threadgroup float*>(smem_raw);
        threadgroup float* tg_v = x_sum64 + WIDE_CAP * 32;
        threadgroup int* tg_i = reinterpret_cast<threadgroup int*>(tg_v + TM * ROWS_PASS);
        threadgroup float* run_v = reinterpret_cast<threadgroup float*>(tg_i + TM * ROWS_PASS);
        threadgroup int* run_i = reinterpret_cast<threadgroup int*>(run_v + WIDE_CAP * MAX_TOPK);
        threadgroup float* run_max = reinterpret_cast<threadgroup float*>(run_i + WIDE_CAP * MAX_TOPK);
        threadgroup float* run_sum = run_max + WIDE_CAP;

        for (int m = 0; m < M; ++m) {
            tnx_q2_x_sum64_row(x_rot + size_t(m) * size_t(K), K, ng64, tid, x_sum64 + m * 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int pass = 0; pass < N_PASSES; ++pass) {
            const int n = n0 + pass * ROWS_PASS + tg_row32;
            const bool live_n = (n < VOCAB);
            const int n_safe = tnx_lmh_imin(n, VOCAB - 1);
            const device uchar* w_row = b.qs__op_wq_q2 + size_t(n_safe) * size_t(K / 4);
            const device half* ws_row = ws_q2 + size_t(n_safe) * size_t(ng64);
            const device half* wb_row = wb_q2 + size_t(n_safe) * size_t(ng64);

            Q2Reg4 reg4;
            auto load_reg = [&](int it, thread uint4* pw, thread half* qs, thread half* qb) __attribute__((always_inline)) {
                const int g = lk + it * LPR;
                if (g < ng64) {
                    *pw = *reinterpret_cast<const device uint4*>(w_row + size_t(g) * 16u);
                    *qs = ws_row[g];
                    *qb = wb_row[g];
                } else {
                    *pw = uint4(0); *qs = 0.0h; *qb = 0.0h;
                }
            };
            load_reg(0, &reg4.pw0, &reg4.qs0, &reg4.qb0);
            load_reg(1, &reg4.pw1, &reg4.qs1, &reg4.qb1);
            load_reg(2, &reg4.pw2, &reg4.qs2, &reg4.qb2);
            load_reg(3, &reg4.pw3, &reg4.qs3, &reg4.qb3);

            bool masked = false;
            if (lk == 0 && live_n && has_mask) masked = (b.qs__op_mask[n] != 0u);
            const bool active = (lk == 0) && live_n && !masked;

            for (int m_base = 0; m_base < M; m_base += TM) {
                Q2SsaBank<TM, int> m_idx;
                Q2SsaBank<TM, float> acc;
                q2_unroll_tm<TM>([&](auto ic) __attribute__((always_inline)) {
                    constexpr int ml = decltype(ic)::value;
                    m_idx.template at<ml>() = tnx_lmh_imin(m_base + ml, M - 1);
                    acc.template at<ml>() = 0.0f;
                });

                auto step_reg = [&](int it, uint4 pw, half qs, half qb) __attribute__((always_inline)) {
                    const int g = lk + it * LPR;
                    if (g < ng64) {
                        const float qs_f = float(qs);
                        const float qb_f = float(qb);
                        half4 h0, h1, h2, h3, h4, h5, h6, h7;
                        tnx_q2_decode16(pw.x, h0, h1, h2, h3);
                        tnx_q2_decode16(pw.y, h4, h5, h6, h7);
                        Q2SsaBank<TM, float> d_grp;
                        float dummy_s = 0.0f;
                        q2_unroll_tm<TM>([&](auto ic) __attribute__((always_inline)) {
                            constexpr int ml = decltype(ic)::value;
                            const device half4* xp = reinterpret_cast<const device half4*>(x_rot + size_t(m_idx.template at<ml>()) * size_t(K) + size_t(g) * 64u);
                            d_grp.template at<ml>() = tnx_q2_dot32_dev(xp, h0, h1, h2, h3, h4, h5, h6, h7, false, dummy_s);
                        });
                        tnx_q2_decode16(pw.z, h0, h1, h2, h3);
                        tnx_q2_decode16(pw.w, h4, h5, h6, h7);
                        q2_unroll_tm<TM>([&](auto ic) __attribute__((always_inline)) {
                            constexpr int ml = decltype(ic)::value;
                            const int mi = m_idx.template at<ml>();
                            const device half4* xp = reinterpret_cast<const device half4*>(x_rot + size_t(mi) * size_t(K) + size_t(g) * 64u + 32u);
                            const float d = d_grp.template at<ml>() + tnx_q2_dot32_dev(xp, h0, h1, h2, h3, h4, h5, h6, h7, false, dummy_s);
                            const float sx = x_sum64[mi * 32 + g];
                            acc.template at<ml>() = fma(d, qs_f, fma(sx, qb_f, acc.template at<ml>()));
                        });
                    }
                };
                step_reg(0, reg4.pw0, reg4.qs0, reg4.qb0);
                step_reg(1, reg4.pw1, reg4.qs1, reg4.qb1);
                step_reg(2, reg4.pw2, reg4.qs2, reg4.qb2);
                step_reg(3, reg4.pw3, reg4.qs3, reg4.qb3);

                q2_unroll_tm<TM>([&](auto ic) __attribute__((always_inline)) {
                    thread float& a = acc.template at<decltype(ic)::value>();
                    a += simd_shuffle_xor(a, ushort(1));
                    a += simd_shuffle_xor(a, ushort(2));
                    a += simd_shuffle_xor(a, ushort(4));
                });

                if (lk == 0) {
                    q2_unroll_tm<TM>([&](auto ic) __attribute__((always_inline)) {
                        constexpr int ml = decltype(ic)::value;
                        float val = -INFINITY;
                        int idx = VOCAB;
                        if (active) {
                            const float cval = Loader::round_score(acc.template at<ml>(), p);
                            if (tnx_lmh_isfinite(cval)) { val = cval; idx = n; }
                        }
                        tg_v[ml * ROWS_PASS + tg_row32] = val;
                        tg_i[ml * ROWS_PASS + tg_row32] = idx;
                    });
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const int m_sg = m_base + int(sgi);
                if (m_sg < M) {
                    float v = tg_v[int(sgi) * ROWS_PASS + int(lane)];
                    int id = tg_i[int(sgi) * ROWS_PASS + int(lane)];
                    if (topk1) {
                        const float pmax = tnx_lmh_simd_fmax(v);
                        const uint pidu = tnx_lmh_simd_umin((v == pmax) ? uint(id) : 0xFFFFFFFFu);
                        if (lane == 0u) {
                            const int pid = tnx_lmh_isfinite(pmax) ? int(pidu) : VOCAB;
                            if (pass == 0) {
                                run_v[m_sg] = pmax;
                                run_i[m_sg] = pid;
                            } else {
                                const float prev_v = run_v[m_sg];
                                const int prev_i = run_i[m_sg];
                                if (pmax > prev_v || (pmax == prev_v && pid < prev_i)) {
                                    run_v[m_sg] = pmax;
                                    run_i[m_sg] = pid;
                                }
                            }
                        }
                    } else {
                        if constexpr (NEED_LSE) {
                            const float pmax = tnx_lmh_simd_fmax(v);
                            const float psum = simd_sum((tnx_lmh_isfinite(v) && tnx_lmh_isfinite(pmax)) ? exp(v - pmax) : 0.0f);
                            if (lane == 0u) {
                                if (pass == 0) {
                                    run_max[m_sg] = (tnx_lmh_isfinite(pmax) && psum > 0.0f) ? pmax : -INFINITY;
                                    run_sum[m_sg] = (tnx_lmh_isfinite(pmax) && psum > 0.0f) ? psum : 0.0f;
                                } else if (tnx_lmh_isfinite(pmax) && psum > 0.0f) {
                                    float pm = run_max[m_sg];
                                    float ps = run_sum[m_sg];
                                    tnx_lmh_lse_merge(pm, ps, pmax, psum);
                                    run_max[m_sg] = pm;
                                    run_sum[m_sg] = ps;
                                }
                            }
                        }
                        const int run_base = m_sg * TOP_K_P1;
                        if (pass == 0) {
                            for (int r = 0; r < TOP_K_P1; ++r) {
                                const float best = tnx_lmh_simd_fmax(v);
                                const uint best_idu = tnx_lmh_simd_umin((v == best) ? uint(id) : 0xFFFFFFFFu);
                                const uint win = tnx_lmh_simd_umin((v == best && uint(id) == best_idu) ? lane : 64u);
                                if (lane == 0u) {
                                    run_v[run_base + r] = best;
                                    run_i[run_base + r] = tnx_lmh_isfinite(best) ? int(best_idu) : VOCAB;
                                }
                                if (lane == win) { v = -INFINITY; id = VOCAB; }
                            }
                        } else {
                            const float thresh_v = run_v[run_base + (TOP_K_P1 - 1)];
                            const int thresh_i = run_i[run_base + (TOP_K_P1 - 1)];
                            const float pass_max = tnx_lmh_simd_fmax(v);
                            const uint pass_idu = tnx_lmh_simd_umin((v == pass_max) ? uint(id) : 0xFFFFFFFFu);
                            if (pass_max > thresh_v || (pass_max == thresh_v && pass_idu < uint(thresh_i))) {
                                float mv = (lane < uint(TOP_K_P1)) ? run_v[run_base + int(lane)] : -INFINITY;
                                int mi = (lane < uint(TOP_K_P1)) ? run_i[run_base + int(lane)] : VOCAB;
                                for (int r = 0; r < TOP_K_P1; ++r) {
                                    const float best = tnx_lmh_simd_fmax(v);
                                    const uint best_idu = tnx_lmh_simd_umin((v == best) ? uint(id) : 0xFFFFFFFFu);
                                    const uint win = tnx_lmh_simd_umin((v == best && uint(id) == best_idu) ? lane : 64u);
                                    if (lane == uint(TOP_K_P1 + r)) {
                                        mv = best; mi = tnx_lmh_isfinite(best) ? int(best_idu) : VOCAB;
                                    }
                                    if (lane == win) { v = -INFINITY; id = VOCAB; }
                                }
                                for (int r = 0; r < TOP_K_P1; ++r) {
                                    const float best = tnx_lmh_simd_fmax(mv);
                                    const uint best_idu = tnx_lmh_simd_umin((mv == best) ? uint(mi) : 0xFFFFFFFFu);
                                    const uint win = tnx_lmh_simd_umin((mv == best && uint(mi) == best_idu) ? lane : 64u);
                                    if (lane == 0u) {
                                        run_v[run_base + r] = best;
                                        run_i[run_base + r] = tnx_lmh_isfinite(best) ? int(best_idu) : VOCAB;
                                    }
                                    if (lane == win) { mv = -INFINITY; mi = VOCAB; }
                                }
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        for (int m = int(sgi); m < M; m += NSG) {
            const size_t ms_idx = size_t(m) * size_t(NUM_TGS) + size_t(tgid);
            if (topk1) {
                if (lane == 0u) {
                    b.qs__op_out_v[ms_idx] = run_v[m];
                    b.qs__op_out_i[ms_idx] = run_i[m];
                }
            } else {
                if constexpr (NEED_LSE) {
                    if (lane == 0u) {
                        b.qs__op_out_max[ms_idx] = run_max[m];
                        b.qs__op_out_sum[ms_idx] = run_sum[m];
                    }
                }
                if (lane < uint(TOP_K_P1)) {
                    const size_t base_k = ms_idx * size_t(TOP_K_P1);
                    b.qs__op_out_v[base_k + size_t(lane)] = run_v[m * TOP_K_P1 + int(lane)];
                    b.qs__op_out_i[base_k + size_t(lane)] = run_i[m * TOP_K_P1 + int(lane)];
                }
            }
        }
    } else {
        threadgroup float* x_sum64 = reinterpret_cast<threadgroup float*>(smem_raw);
        threadgroup float* tg_v = x_sum64 + TM * 32;
        threadgroup int* tg_i = reinterpret_cast<threadgroup int*>(tg_v + TM * ROWS_PASS);

        const int m_limit = (TM == 1) ? 1 : M;
        for (int m_base = 0; m_base < m_limit; m_base += TM) {
            if (m_base > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            Q2SsaBank<TM, int> m_idx;
            q2_unroll_tm<TM>([&](auto ic) __attribute__((always_inline)) {
                constexpr int ml = decltype(ic)::value;
                m_idx.template at<ml>() = tnx_lmh_imin(m_base + ml, M - 1);
            });

            if (sum64_tg) {
                q2_unroll_tm<TM>([&](auto ic) __attribute__((always_inline)) {
                    constexpr int ml = decltype(ic)::value;
                    tnx_q2_x_sum64_row(x_rot + size_t(m_idx.template at<ml>()) * size_t(K), K, ng64, tid, x_sum64 + ml * 32);
                });
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            Q2SsaBank<TM, float> best_v;
            Q2SsaBank<TM, int> best_i;
            q2_unroll_tm<TM>([&](auto ic) __attribute__((always_inline)) {
                constexpr int ml = decltype(ic)::value;
                best_v.template at<ml>() = -INFINITY;
                best_i.template at<ml>() = VOCAB;
            });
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

                Q2SsaBank<TM, float> acc;
                q2_unroll_tm<TM>([&](auto ic) __attribute__((always_inline)) {
                    acc.template at<decltype(ic)::value>() = 0.0f;
                });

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
                        Q2SsaBank<TM, float> d_grp;
                        Q2SsaBank<TM, float> s_grp;
                        q2_unroll_tm<TM>([&](auto ic) __attribute__((always_inline)) {
                            constexpr int ml = decltype(ic)::value;
                            const device half4* xp = reinterpret_cast<const device half4*>(x_rot + size_t(m_idx.template at<ml>()) * size_t(K) + size_t(g) * 64u);
                            s_grp.template at<ml>() = 0.0f;
                            d_grp.template at<ml>() = tnx_q2_dot32_dev(xp, h0, h1, h2, h3, h4, h5, h6, h7, !sum64_tg, s_grp.template at<ml>());
                        });
                        tnx_q2_decode16(pw_cur.z, h0, h1, h2, h3);
                        tnx_q2_decode16(pw_cur.w, h4, h5, h6, h7);
                        q2_unroll_tm<TM>([&](auto ic) __attribute__((always_inline)) {
                            constexpr int ml = decltype(ic)::value;
                            const device half4* xp = reinterpret_cast<const device half4*>(x_rot + size_t(m_idx.template at<ml>()) * size_t(K) + size_t(g) * 64u + 32u);
                            float s_hi = 0.0f;
                            const float d = d_grp.template at<ml>() + tnx_q2_dot32_dev(xp, h0, h1, h2, h3, h4, h5, h6, h7, !sum64_tg, s_hi);
                            const float sx = sum64_tg ? x_sum64[ml * 32 + g] : (s_grp.template at<ml>() + s_hi);
                            acc.template at<ml>() = fma(d, qs_f, fma(sx, qb_f, acc.template at<ml>()));
                        });
                        pw_cur = pw_nxt; qs_cur = qs_nxt; qb_cur = qb_nxt;
                    }
                }

                q2_unroll_tm<TM>([&](auto ic) __attribute__((always_inline)) {
                    thread float& a = acc.template at<decltype(ic)::value>();
                    a += simd_shuffle_xor(a, ushort(1));
                    a += simd_shuffle_xor(a, ushort(2));
                    a += simd_shuffle_xor(a, ushort(4));
                });

                bool masked = false;
                if (lk == 0 && live_n && has_mask) masked = (b.qs__op_mask[n] != 0u);
                const bool active = (lk == 0) && live_n && !masked;

                if (topk1) {
                    if (lk == 0) {
                        q2_unroll_tm<TM>([&](auto ic) __attribute__((always_inline)) {
                            constexpr int ml = decltype(ic)::value;
                            if (active) {
                                const float cval = Loader::round_score(acc.template at<ml>(), p);
                                if (tnx_lmh_isfinite(cval)) {
                                    thread float& bv = best_v.template at<ml>();
                                    thread int& bi = best_i.template at<ml>();
                                    if (cval > bv || (cval == bv && n < bi)) { bv = cval; bi = n; }
                                }
                            }
                        });
                    }
                } else {
                    if (lk == 0) {
                        q2_unroll_tm<TM>([&](auto ic) __attribute__((always_inline)) {
                            constexpr int ml = decltype(ic)::value;
                            float val = -INFINITY;
                            int idx = VOCAB;
                            if (active) {
                                const float cval = Loader::round_score(acc.template at<ml>(), p);
                                if (tnx_lmh_isfinite(cval)) { val = cval; idx = n; }
                            }
                            tg_v[ml * ROWS_PASS + tg_row32] = val;
                            tg_i[ml * ROWS_PASS + tg_row32] = idx;
                        });
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    const int m_sg = m_base + int(sgi);
                    if (int(sgi) < TM && m_sg < M) {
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

            if (topk1) {
                q2_unroll_tm<TM>([&](auto ic) __attribute__((always_inline)) {
                    constexpr int ml = decltype(ic)::value;
                    float bv = best_v.template at<ml>();
                    int bi = best_i.template at<ml>();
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
                });
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const int m_sg = m_base + int(sgi);
                if (int(sgi) < TM && m_sg < M) {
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
                        b.qs__op_out_v[ms_idx] = bv;
                        b.qs__op_out_i[ms_idx] = tnx_lmh_isfinite(bv) ? bi : VOCAB;
                    }
                }
            } else {
                const int m_sg = m_base + int(sgi);
                if (int(sgi) < TM && m_sg < M) {
                    const size_t ms_idx = size_t(m_sg) * size_t(NUM_TGS) + size_t(tgid);
                    if constexpr (NEED_LSE) {
                        if (lane == 0u) {
                            b.qs__op_out_max[ms_idx] = acc_max;
                            b.qs__op_out_sum[ms_idx] = acc_sum;
                        }
                    }
                    if (lane < uint(TOP_K_P1)) {
                        const size_t base_k = ms_idx * size_t(TOP_K_P1);
                        b.qs__op_out_v[base_k + size_t(lane)] = top_v;
                        b.qs__op_out_i[base_k + size_t(lane)] = tnx_lmh_isfinite(top_v) ? top_i : VOCAB;
                    }
                }
            }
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
        return tnx_lmh_round_cap(sc, tnx_fc_lmh_out_dt, p.qs__op_softcap_bits, p.qs__op_inv_softcap_bits);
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

// ── 2. Extended STEP 15 Q2-G64 SIMT GEMV & WideGemv loaders (6 graphs, 0 allocas) ──
template <int kTmVal, bool kWideRegWVal, bool kNeedLseVal>
struct Q2G64GemvExtLoaderBase {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kIsExt = true;
    QS_STATIC_CONSTEXPR int kBm = kTmVal;
    QS_STATIC_CONSTEXPR bool kWideRegW = kWideRegWVal;
    QS_STATIC_CONSTEXPR bool kNeedLse = kNeedLseVal;
    QS_STATIC_CONSTEXPR qs_u32 kSmemBytes = kWideRegWVal
        ? (kNeedLseVal ? 27648u : 26624u)
        : (qs_u32(kTmVal) * 384u);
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
    static QS_DEVICE QS_FORCEINLINE bool sum64_tg() {
        if constexpr (kWideRegWVal) return true;
        else return tnx_fc_n8g_sum64 != 0u;
    }
    static QS_DEVICE QS_FORCEINLINE bool topk1() {
        if constexpr (kNeedLseVal) return false;
        else return tnx_fc_lmh_topk1 != 0u;
    }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE float round_score(float sc, QS_PARAM_REF(Params) p) {
        return tnx_lmh_round_cap(sc, tnx_fc_lmh_out_dt, p.qs__op_softcap_bits, p.qs__op_inv_softcap_bits);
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

struct Q2GemvExtTm1NoLseLoader     { typedef Q2G64GemvExtLoaderBase<1, false, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2GemvExtTm1LseLoader       { typedef Q2G64GemvExtLoaderBase<1, false, true>  Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2GemvExtTm8NoLseLoader     { typedef Q2G64GemvExtLoaderBase<8, false, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2GemvExtTm8LseLoader       { typedef Q2G64GemvExtLoaderBase<8, false, true>  Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2GemvExtWideRegNoLseLoader { typedef Q2G64GemvExtLoaderBase<8, true,  false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2GemvExtWideRegLseLoader   { typedef Q2G64GemvExtLoaderBase<8, true,  true>  Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };

// ── 3. Extended STEP 17 Q2-G64 rerank loaders (3 caller-backed f16 graphs) ──
template <bool kNeedLseVal, bool kReturnTopKVal>
struct Q2RerankExtF16LoaderBase {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kIsExt = true;
    QS_STATIC_CONSTEXPR bool kNeedLse = kNeedLseVal;
    QS_STATIC_CONSTEXPR bool kReturnTopK = kReturnTopKVal;
    QS_STATIC_CONSTEXPR int kRerankK = 32;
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
    static QS_DEVICE QS_FORCEINLINE uint rerank_k() { return tnx_fc_lmh_rerank_k; }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE float round_score(float sc, QS_PARAM_REF(Params) p) {
        return tnx_lmh_round_cap(sc, tnx_fc_lmh_out_dt, p.qs__op_softcap_bits, p.qs__op_inv_softcap_bits);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void emit_topk_nolse(
        QS_CONST_REF(Bindings) b, int m, int TOPK, int VOCAB, uint lane, float v, int id
    ) {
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

struct Q2RerankExtF16GreedyLoader    { typedef Q2RerankExtF16LoaderBase<false, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2RerankExtF16TopKNoLseLoader { typedef Q2RerankExtF16LoaderBase<false, true>  Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2RerankExtF16TopKLseLoader   { typedef Q2RerankExtF16LoaderBase<true,  true>  Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };

} // namespace qs_hooks

#endif // QS_NAX_INT8_F5B_Q2_EXT_QKH_HPP
