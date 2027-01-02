// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 QSA Decode Block Score Core (`QsaScoreDecodeCore`).
//
// Exact 0-ULP port of:
//   - `L113`+: `tnx_qsa_score_decode`       (`QSA_KERNEL == 18, QSA_SCORE_DEC_EXTRA=0`, 552 calls)
//   - `L89`+:  `tnx_qsa_score_decode_extra` (`QSA_KERNEL == 18, QSA_SCORE_DEC_EXTRA=1`, 3,030 calls)
//
// Runtime `n_q` (`1..12`) covers all served decode/verify widths with 2 graphs total (zero shader explosion).
// Zero SMEM, zero stack allocas. Grid: `(ceil(nb_hist / 16) + n_extra, 1, 1)`, TG: `(256, 1, 1)`.
// Many requests (`QsaScoreDecodeRequestsLoader`): grid `(most TGs of a request, requests, 1)`. The launch form is that of
// `QSA_KERNEL == 43` (v1 `tnx_qsa_score_dec_pooled`); the arithmetic is the one below.

#ifndef TURBONAX_QSA_SCORE_DECODE_CORE_QKH_HPP
#define TURBONAX_QSA_SCORE_DECODE_CORE_QKH_HPP

#include "common/stock_rounding.qkh.hpp"

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#include "common/request_table.qkh.hpp"

namespace qs_hooks {

struct QsaScoreDecodeLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kHasExtra = false;
    QS_STATIC_CONSTEXPR bool request_table = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_q[(size_t)ctx.col_idx]);
    }
};

struct QsaScoreDecodeExtraLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kHasExtra = true;
    QS_STATIC_CONSTEXPR bool request_table = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_q[(size_t)ctx.col_idx]);
    }
};

// Many requests in one launch: `grid.y` picks a line of the request table, `place` picks its slices of the pools.
struct QsaScoreDecodeRequestsLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kHasExtra = true;
    QS_STATIC_CONSTEXPR bool request_table = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_q[(size_t)ctx.col_idx]);
    }
};

struct QsaScoreDecodeStore {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct QsaScoreDecodeCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 0u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        typedef typename Binding::in_t Loader;

        const device bfloat* q_buf = reinterpret_cast<const device bfloat*>(b.qs__op_q);
        const device bfloat* pool_buf = reinterpret_cast<const device bfloat*>(b.qs__op_pool);
        device float* out_buf = b.qs__op_out;

        constexpr int RATIO = TNX_QSA_RATIO_SERVED;
        ::tnx_requests::Request req;
        uint n_q;
        uint nb_hist;
        uint n_extra = 0u;
        if constexpr (Loader::request_table) {
            const uint line = QS_BLOCK_IDX_Y();
            req = ::tnx_requests::load_request(b.qs__op_requests, line);
            n_q = req.rows;
            nb_hist = req.pos / uint(RATIO);
            n_extra = b.qs__op_extra_blocks[line];
            q_buf += size_t(req.row0) * 128ul;
            pool_buf += size_t(req.place) * size_t(p.qs__op_pool_cap) * 128ul;
            out_buf += size_t(line) * size_t(p.qs__op_w_max) * size_t(p.qs__op_nb_max);
        } else {
            n_q = p.qs__op_n_q;
            nb_hist = p.qs__op_nb_hist;
            if constexpr (Loader::kHasExtra) {
                n_extra = p.qs__op_n_extra;
            }
        }
        const uint nb_tot = nb_hist + n_extra;
        // Rows of one head in `q`, and scores of one row in `out`.
        uint head_rows = n_q;
        uint row_scores = nb_tot;
        if constexpr (Loader::request_table) {
            head_rows = p.qs__op_m_tot;
            row_scores = p.qs__op_nb_max;
        }
        const uint n_hist_tgs = (nb_hist + 15u) / 16u;

        const uint sgid = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tg_x = QS_BLOCK_IDX_X();

        auto bf_lo = [](uint w) __attribute__((always_inline)) -> float { return as_type<float>(w << 16); };
        auto bf_hi = [](uint w) __attribute__((always_inline)) -> float { return as_type<float>(w & 0xffff0000u); };

        if (tg_x < n_hist_tgs) {
            const uint half_sg = lane >> 4;
            const uint lk = lane & 15u;
            const uint blk = tg_x * 16u + sgid * 2u + half_sg;
            if (blk >= nb_hist) return;

            const device bfloat* p_ptr = pool_buf + ulong(blk) * 128ul + ulong(lk) * 8ul;
            float pk0, pk1, pk2, pk3, pk4, pk5, pk6, pk7;
            if ((reinterpret_cast<ulong>(pool_buf) & 15ul) == 0ul) {
                const uint4 pr = *reinterpret_cast<const device uint4*>(p_ptr);
                pk0 = bf_lo(pr.x); pk1 = bf_hi(pr.x);
                pk2 = bf_lo(pr.y); pk3 = bf_hi(pr.y);
                pk4 = bf_lo(pr.z); pk5 = bf_hi(pr.z);
                pk6 = bf_lo(pr.w); pk7 = bf_hi(pr.w);
            } else {
                pk0 = float(p_ptr[0]); pk1 = float(p_ptr[1]);
                pk2 = float(p_ptr[2]); pk3 = float(p_ptr[3]);
                pk4 = float(p_ptr[4]); pk5 = float(p_ptr[5]);
                pk6 = float(p_ptr[6]); pk7 = float(p_ptr[7]);
            }

            auto reduce_dot_u4 = [&](uint4 qr) __attribute__((always_inline)) -> float {
                float d0 = bf_lo(qr.x) * pk0;
                float d1 = bf_hi(qr.x) * pk1;
                d0 = fma(bf_lo(qr.y), pk2, d0); d1 = fma(bf_hi(qr.y), pk3, d1);
                d0 = fma(bf_lo(qr.z), pk4, d0); d1 = fma(bf_hi(qr.z), pk5, d1);
                d0 = fma(bf_lo(qr.w), pk6, d0); d1 = fma(bf_hi(qr.w), pk7, d1);
                float d = d0 + d1;
                d += simd_shuffle_xor(d, ushort(1));
                d += simd_shuffle_xor(d, ushort(2));
                d += simd_shuffle_xor(d, ushort(4));
                d += simd_shuffle_xor(d, ushort(8));
                return qs_relu_nan_f32(d);
            };

            const bool q_vec = (reinterpret_cast<ulong>(q_buf) & 15ul) == 0ul;
            const ulong h_stride = ulong(head_rows) * 128ul;
            const ulong h_stride2 = h_stride * 2ul;
            const ulong h_stride3 = h_stride * 3ul;
            const device bfloat* q_r = q_buf + ulong(lk) * 8ul;
            device float* out_p = out_buf + ulong(blk);

            if (q_vec) {
                // The ReLU never gives -0.0, so the first head starts each row sum: `0.0f + relu` has the same
                // bits, and safe math cannot fold that add.
                if (!Loader::request_table && n_q == 3u) {
                    // Specialized unrolled n_q=3 (L113/L101) fast path: compile-time head strides,
                    // 4 pipelined uint4 loads per row, zero loop overhead.
                    const uint4 r0h0 = *reinterpret_cast<const device uint4*>(q_r);
                    const uint4 r0h1 = *reinterpret_cast<const device uint4*>(q_r + 384ul);
                    const uint4 r0h2 = *reinterpret_cast<const device uint4*>(q_r + 768ul);
                    const uint4 r0h3 = *reinterpret_cast<const device uint4*>(q_r + 1152ul);
                    float s0 = reduce_dot_u4(r0h0);
                    s0 += reduce_dot_u4(r0h1);
                    s0 += reduce_dot_u4(r0h2);
                    s0 += reduce_dot_u4(r0h3);
                    if (lk == 0u) out_p[0] = s0;

                    const uint4 r1h0 = *reinterpret_cast<const device uint4*>(q_r + 128ul);
                    const uint4 r1h1 = *reinterpret_cast<const device uint4*>(q_r + 512ul);
                    const uint4 r1h2 = *reinterpret_cast<const device uint4*>(q_r + 896ul);
                    const uint4 r1h3 = *reinterpret_cast<const device uint4*>(q_r + 1280ul);
                    float s1 = reduce_dot_u4(r1h0);
                    s1 += reduce_dot_u4(r1h1);
                    s1 += reduce_dot_u4(r1h2);
                    s1 += reduce_dot_u4(r1h3);
                    if (lk == 0u) out_p[nb_tot] = s1;

                    const uint4 r2h0 = *reinterpret_cast<const device uint4*>(q_r + 256ul);
                    const uint4 r2h1 = *reinterpret_cast<const device uint4*>(q_r + 640ul);
                    const uint4 r2h2 = *reinterpret_cast<const device uint4*>(q_r + 1024ul);
                    const uint4 r2h3 = *reinterpret_cast<const device uint4*>(q_r + 1408ul);
                    float s2 = reduce_dot_u4(r2h0);
                    s2 += reduce_dot_u4(r2h1);
                    s2 += reduce_dot_u4(r2h2);
                    s2 += reduce_dot_u4(r2h3);
                    if (lk == 0u) out_p[ulong(nb_tot) * 2ul] = s2;
                } else if (!Loader::request_table && n_q == 4u) {
                    // Specialized unrolled n_q=4 (L89) fast path: compile-time head strides (512/1024/1536).
#pragma clang loop unroll(full)
                    for (ulong r = 0ul; r < 4ul; ++r) {
                        const device bfloat* qr_b = q_r + r * 128ul;
                        const uint4 q0 = *reinterpret_cast<const device uint4*>(qr_b);
                        const uint4 q1 = *reinterpret_cast<const device uint4*>(qr_b + 512ul);
                        const uint4 q2 = *reinterpret_cast<const device uint4*>(qr_b + 1024ul);
                        const uint4 q3 = *reinterpret_cast<const device uint4*>(qr_b + 1536ul);
                        float sr = reduce_dot_u4(q0);
                        sr += reduce_dot_u4(q1);
                        sr += reduce_dot_u4(q2);
                        sr += reduce_dot_u4(q3);
                        if (lk == 0u) out_p[r * ulong(nb_tot)] = sr;
                    }
                } else {
                    for (uint r = 0u; r < n_q; ++r) {
                        const uint4 qr0 = *reinterpret_cast<const device uint4*>(q_r);
                        const uint4 qr1 = *reinterpret_cast<const device uint4*>(q_r + h_stride);
                        const uint4 qr2 = *reinterpret_cast<const device uint4*>(q_r + h_stride2);
                        const uint4 qr3 = *reinterpret_cast<const device uint4*>(q_r + h_stride3);
                        float sum_r = reduce_dot_u4(qr0);
                        sum_r += reduce_dot_u4(qr1);
                        sum_r += reduce_dot_u4(qr2);
                        sum_r += reduce_dot_u4(qr3);
                        if (lk == 0u) *out_p = sum_r;
                        q_r += 128ul;
                        out_p += row_scores;
                    }
                }
            } else {
                for (uint r = 0u; r < n_q; ++r) {
                    float sum_r = 0.0f;
                    for (uint h = 0u; h < 4u; ++h) {
                        const device bfloat* q_ptr = q_r + ulong(h) * h_stride;
                        float d0 = float(q_ptr[0]) * pk0;
                        float d1 = float(q_ptr[1]) * pk1;
                        d0 = fma(float(q_ptr[2]), pk2, d0); d1 = fma(float(q_ptr[3]), pk3, d1);
                        d0 = fma(float(q_ptr[4]), pk4, d0); d1 = fma(float(q_ptr[5]), pk5, d1);
                        d0 = fma(float(q_ptr[6]), pk6, d0); d1 = fma(float(q_ptr[7]), pk7, d1);
                        float d = d0 + d1;
                        d += simd_shuffle_xor(d, ushort(1));
                        d += simd_shuffle_xor(d, ushort(2));
                        d += simd_shuffle_xor(d, ushort(4));
                        d += simd_shuffle_xor(d, ushort(8));
                        sum_r += qs_relu_nan_f32(d);
                    }
                    if (lk == 0u) *out_p = sum_r;
                    q_r += 128ul;
                    out_p += row_scores;
                }
            }
            return;
        }

        if constexpr (Loader::kHasExtra) {
            const uint b_idx = tg_x - n_hist_tgs;
            if (b_idx >= n_extra) return;

            const device bfloat* tail_buf = reinterpret_cast<const device bfloat*>(b.qs__op_tail);
            const device bfloat* kraw_buf = reinterpret_cast<const device bfloat*>(b.qs__op_kraw);
            const device bfloat* knorm_buf = reinterpret_cast<const device bfloat*>(b.qs__op_knorm);
            const device int* gids_buf = b.qs__op_gids;
            const device int* vflags_buf = b.qs__op_vflags;

            static_assert(RATIO == 4, "QsaScoreDecodeCore extra path requires RATIO == 4");
            int n_htail;
            uint table_row0 = 0u;
            if constexpr (Loader::request_table) {
                n_htail = int(req.pos % uint(RATIO));
                table_row0 = req.row0 * p.qs__op_max_extra;
                tail_buf += size_t(req.place) * size_t(p.qs__op_tail_cap) * 128ul;
                kraw_buf += size_t(req.row0) * 128ul;
            } else {
                (void)p.qs__op_ratio;
                n_htail = int(p.qs__op_n_htail);
            }
            const uint rope_dims = p.qs__op_rope_dims;
            int abs_blk0;
            if constexpr (Loader::request_table) {
                abs_blk0 = int(nb_hist) * RATIO;
            } else {
                abs_blk0 = int(p.qs__op_abs_blk0);
            }
            const float rope_theta = as_type<float>(p.qs__op_rope_theta_bits);
            const float eps = as_type<float>(p.qs__op_eps_bits);
            const size_t h_stride = size_t(head_rows) * 128u;
            const bfloat kn0 = knorm_buf[lane];
            const bfloat kn1 = knorm_buf[lane + 32u];
            const bfloat kn2 = knorm_buf[lane + 64u];
            const bfloat kn3 = knorm_buf[lane + 96u];
            const float norm_add = p.qs__op_norm_add;
            bool rope_ready = false;
            float cs_cached = 1.0f;
            float sn_cached = 0.0f;

            for (uint r = sgid; r < n_q; r += 8u) {
                const uint vis_idx = table_row0 + b_idx * n_q + r;
                if (vflags_buf[vis_idx] == 0) {
                    if (lane == 0u) out_buf[ulong(r) * ulong(row_scores) +ulong(nb_hist + b_idx)] = -INFINITY;
                    continue;
                }

                const int g_base = int(vis_idx) * RATIO;
                const int r0 = gids_buf[g_base + 0];
                const int r1 = gids_buf[g_base + 1];
                const int r2 = gids_buf[g_base + 2];
                const int r3 = gids_buf[g_base + 3];
                const device bfloat* s0 = (r0 < n_htail) ? (tail_buf + size_t(r0) * 128u) : (kraw_buf + size_t(r0 - n_htail) * 128u);
                const device bfloat* s1 = (r1 < n_htail) ? (tail_buf + size_t(r1) * 128u) : (kraw_buf + size_t(r1 - n_htail) * 128u);
                const device bfloat* s2 = (r2 < n_htail) ? (tail_buf + size_t(r2) * 128u) : (kraw_buf + size_t(r2 - n_htail) * 128u);
                const device bfloat* s3 = (r3 < n_htail) ? (tail_buf + size_t(r3) * 128u) : (kraw_buf + size_t(r3 - n_htail) * 128u);
                const float acc0 = (((float(s0[lane]) + float(s1[lane])) + float(s2[lane])) + float(s3[lane]));
                const float acc1 = (((float(s0[lane + 32u]) + float(s1[lane + 32u])) + float(s2[lane + 32u])) + float(s3[lane + 32u]));
                const float acc2 = (((float(s0[lane + 64u]) + float(s1[lane + 64u])) + float(s2[lane + 64u])) + float(s3[lane + 64u]));
                const float acc3 = (((float(s0[lane + 96u]) + float(s1[lane + 96u])) + float(s2[lane + 96u])) + float(s3[lane + 96u]));

                float v0 = float(bfloat(acc0 * 0.25f));
                float v1 = float(bfloat(acc1 * 0.25f));
                float v2 = float(bfloat(acc2 * 0.25f));
                float v3 = float(bfloat(acc3 * 0.25f));

                // Exact `qs_rms_norm_bf16` H=128 vec8 grouping (matches `qsa_pool_k_prep` 0-ULP).
                const float v0_hi = simd_shuffle_down(v0, ushort(4));
                const float v1_hi = simd_shuffle_down(v1, ushort(4));
                const float v2_hi = simd_shuffle_down(v2, ushort(4));
                const float v3_hi = simd_shuffle_down(v3, ushort(4));
                float sq0 = fma(v0_hi, v0_hi, v0 * v0);
                float sq1 = fma(v1_hi, v1_hi, v1 * v1);
                float sq2 = fma(v2_hi, v2_hi, v2 * v2);
                float sq3 = fma(v3_hi, v3_hi, v3 * v3);
                sq0 = sq0 + simd_shuffle_down(sq0, ushort(1));
                sq1 = sq1 + simd_shuffle_down(sq1, ushort(1));
                sq2 = sq2 + simd_shuffle_down(sq2, ushort(1));
                sq3 = sq3 + simd_shuffle_down(sq3, ushort(1));
                sq0 = sq0 + simd_shuffle_down(sq0, ushort(2));
                sq1 = sq1 + simd_shuffle_down(sq1, ushort(2));
                sq2 = sq2 + simd_shuffle_down(sq2, ushort(2));
                sq3 = sq3 + simd_shuffle_down(sq3, ushort(2));
                const ushort src_l = ushort((lane & 3u) << 3);
                const float g0 = simd_shuffle(sq0, src_l);
                const float g1 = simd_shuffle(sq1, src_l);
                const float g2 = simd_shuffle(sq2, src_l);
                const float g3 = simd_shuffle(sq3, src_l);
                const uint quad = lane >> 2;
                const float lane_ss = (quad == 0u) ? g0 : ((quad == 1u) ? g1 : ((quad == 2u) ? g2 : ((quad == 3u) ? g3 : 0.0f)));
                const float ss = simd_sum(lane_ss);
                const float inv_rms = rsqrt(ss / 128.0f + eps);
                v0 = float(::qs_hooks::QsStockRounding::norm(v0, inv_rms, kn0, norm_add));
                v1 = float(::qs_hooks::QsStockRounding::norm(v1, inv_rms, kn1, norm_add));
                v2 = float(::qs_hooks::QsStockRounding::norm(v2, inv_rms, kn2, norm_add));
                v3 = float(::qs_hooks::QsStockRounding::norm(v3, inv_rms, kn3, norm_add));

                if (rope_dims == 64u) {
                    if (!rope_ready) {
                        const float pos = float(abs_blk0 + int(b_idx) * RATIO);
                        // Match `qsa_pool_k_prep` (quicksilver RoPE BF16) bit-for-bit:
                        // `exp2(-(lane / 32.0f) * log2(theta))` + `metal::fast::cos`/`sin` + BF16 store rounding.
                        const float d_f = float(lane) / 32.0f;
                        const float inv_freq = metal::exp2(-d_f * metal::precise::log2(rope_theta));
                        const float ang = pos * inv_freq;
                        cs_cached = metal::fast::cos(ang);
                        sn_cached = metal::fast::sin(ang);
                        rope_ready = true;
                    }
                    const float r0 = v0 * cs_cached - v1 * sn_cached;
                    const float r1 = v0 * sn_cached + v1 * cs_cached;
                    v0 = float(bfloat(r0));
                    v1 = float(bfloat(r1));
                }

                // Repack `k[0..127]` into the exact 16-lane x 8-contiguous layout used by the
                // history path (`lk = lane & 15`, `pk0..pk7 = k[8*lk .. 8*lk+7]`) so even/odd FMA
                // + xor-butterfly reduction matches `QsaScoreDecode` 0-ULP bit-for-bit.
                const uint lk = lane & 15u;
                const uint blk32 = lk >> 2;
                auto get_pk = [&](uint j) __attribute__((always_inline)) -> float {
                    const ushort sl = ushort(((lk & 3u) << 3) + j);
                    const float s0_v = simd_shuffle(v0, sl);
                    const float s1_v = simd_shuffle(v1, sl);
                    const float s2_v = simd_shuffle(v2, sl);
                    const float s3_v = simd_shuffle(v3, sl);
                    return (blk32 == 0u) ? s0_v : ((blk32 == 1u) ? s1_v : ((blk32 == 2u) ? s2_v : s3_v));
                };
                const float pk0 = get_pk(0u);
                const float pk1 = get_pk(1u);
                const float pk2 = get_pk(2u);
                const float pk3 = get_pk(3u);
                const float pk4 = get_pk(4u);
                const float pk5 = get_pk(5u);
                const float pk6 = get_pk(6u);
                const float pk7 = get_pk(7u);

                float total = 0.0f;
                const device bfloat* q_h0 = q_buf + size_t(r) * 128u + size_t(lk) * 8u;
                auto accum_head = [&](const device bfloat* qp) __attribute__((always_inline)) {
                    float d0 = float(qp[0]) * pk0;
                    float d1 = float(qp[1]) * pk1;
                    d0 = fma(float(qp[2]), pk2, d0); d1 = fma(float(qp[3]), pk3, d1);
                    d0 = fma(float(qp[4]), pk4, d0); d1 = fma(float(qp[5]), pk5, d1);
                    d0 = fma(float(qp[6]), pk6, d0); d1 = fma(float(qp[7]), pk7, d1);
                    float dh = d0 + d1;
                    dh += simd_shuffle_xor(dh, ushort(1));
                    dh += simd_shuffle_xor(dh, ushort(2));
                    dh += simd_shuffle_xor(dh, ushort(4));
                    dh += simd_shuffle_xor(dh, ushort(8));
                    total += qs_relu_nan_f32(dh);
                };
                accum_head(q_h0);
                accum_head(q_h0 + h_stride);
                accum_head(q_h0 + h_stride * 2u);
                accum_head(q_h0 + h_stride * 3u);

                if (lane == 0u) {
                    out_buf[ulong(r) * ulong(row_scores) +ulong(nb_hist + b_idx)] = total;
                }
            }
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // TURBONAX_QSA_SCORE_DECODE_CORE_QKH_HPP
