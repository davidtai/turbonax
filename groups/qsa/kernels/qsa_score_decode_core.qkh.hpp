// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 QSA Decode Block Score Core (`QsaScoreDecodeCore`).
//
// Exact 0-ULP port of:
//   - `L113`+: `tnx_qsa_score_decode`       (`QSA_KERNEL == 18, QSA_SCORE_DEC_EXTRA=0`, 552 calls)
//   - `L89`+:  `tnx_qsa_score_decode_extra` (`QSA_KERNEL == 18, QSA_SCORE_DEC_EXTRA=1`, 3,030 calls)
//
// Runtime `n_q` (`1..12`) covers all served decode/verify widths with 2 graphs total (zero shader explosion).
// Zero SMEM, zero stack allocas. Grid: `(ceil(nb_hist / 16) + n_extra, 1, 1)`, TG: `(256, 1, 1)`.

#ifndef TURBONAX_QSA_SCORE_DECODE_CORE_QKH_HPP
#define TURBONAX_QSA_SCORE_DECODE_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct QsaScoreDecodeLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kHasExtra = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_q[(size_t)ctx.col_idx]);
    }
};

struct QsaScoreDecodeExtraLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kHasExtra = true;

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

        const uint n_q = p.qs__op_n_q;
        const uint nb_hist = p.qs__op_nb_hist;
        uint n_extra = 0u;
        if constexpr (Loader::kHasExtra) {
            n_extra = p.qs__op_n_extra;
        }
        const uint nb_tot = nb_hist + n_extra;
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
                return max(d, 0.0f);
            };

            const bool q_vec = (reinterpret_cast<ulong>(q_buf) & 15ul) == 0ul;
            const ulong h_stride = ulong(n_q) * 128ul;
            const ulong h_stride2 = h_stride * 2ul;
            const ulong h_stride3 = h_stride * 3ul;
            const device bfloat* q_r = q_buf + ulong(lk) * 8ul;
            device float* out_p = out_buf + ulong(blk);

            if (q_vec) {
                if (n_q == 3u) {
                    // Specialized unrolled n_q=3 (L113/L101) fast path: compile-time head strides,
                    // 4 pipelined uint4 loads per row, zero loop overhead.
                    const uint4 r0h0 = *reinterpret_cast<const device uint4*>(q_r);
                    const uint4 r0h1 = *reinterpret_cast<const device uint4*>(q_r + 384ul);
                    const uint4 r0h2 = *reinterpret_cast<const device uint4*>(q_r + 768ul);
                    const uint4 r0h3 = *reinterpret_cast<const device uint4*>(q_r + 1152ul);
                    float s0 = 0.0f;
                    s0 += reduce_dot_u4(r0h0);
                    s0 += reduce_dot_u4(r0h1);
                    s0 += reduce_dot_u4(r0h2);
                    s0 += reduce_dot_u4(r0h3);
                    if (lk == 0u) out_p[0] = s0;

                    const uint4 r1h0 = *reinterpret_cast<const device uint4*>(q_r + 128ul);
                    const uint4 r1h1 = *reinterpret_cast<const device uint4*>(q_r + 512ul);
                    const uint4 r1h2 = *reinterpret_cast<const device uint4*>(q_r + 896ul);
                    const uint4 r1h3 = *reinterpret_cast<const device uint4*>(q_r + 1280ul);
                    float s1 = 0.0f;
                    s1 += reduce_dot_u4(r1h0);
                    s1 += reduce_dot_u4(r1h1);
                    s1 += reduce_dot_u4(r1h2);
                    s1 += reduce_dot_u4(r1h3);
                    if (lk == 0u) out_p[nb_tot] = s1;

                    const uint4 r2h0 = *reinterpret_cast<const device uint4*>(q_r + 256ul);
                    const uint4 r2h1 = *reinterpret_cast<const device uint4*>(q_r + 640ul);
                    const uint4 r2h2 = *reinterpret_cast<const device uint4*>(q_r + 1024ul);
                    const uint4 r2h3 = *reinterpret_cast<const device uint4*>(q_r + 1408ul);
                    float s2 = 0.0f;
                    s2 += reduce_dot_u4(r2h0);
                    s2 += reduce_dot_u4(r2h1);
                    s2 += reduce_dot_u4(r2h2);
                    s2 += reduce_dot_u4(r2h3);
                    if (lk == 0u) out_p[ulong(nb_tot) * 2ul] = s2;
                } else if (n_q == 4u) {
                    // Specialized unrolled n_q=4 (L89) fast path: compile-time head strides (512/1024/1536).
#pragma clang loop unroll(full)
                    for (ulong r = 0ul; r < 4ul; ++r) {
                        const device bfloat* qr_b = q_r + r * 128ul;
                        const uint4 q0 = *reinterpret_cast<const device uint4*>(qr_b);
                        const uint4 q1 = *reinterpret_cast<const device uint4*>(qr_b + 512ul);
                        const uint4 q2 = *reinterpret_cast<const device uint4*>(qr_b + 1024ul);
                        const uint4 q3 = *reinterpret_cast<const device uint4*>(qr_b + 1536ul);
                        float sr = 0.0f;
                        sr += reduce_dot_u4(q0);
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
                        float sum_r = 0.0f;
                        sum_r += reduce_dot_u4(qr0);
                        sum_r += reduce_dot_u4(qr1);
                        sum_r += reduce_dot_u4(qr2);
                        sum_r += reduce_dot_u4(qr3);
                        if (lk == 0u) *out_p = sum_r;
                        q_r += 128ul;
                        out_p += nb_tot;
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
                        sum_r += max(d, 0.0f);
                    }
                    if (lk == 0u) *out_p = sum_r;
                    q_r += 128ul;
                    out_p += nb_tot;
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

            constexpr int RATIO = TNX_QSA_RATIO_SERVED;
            static_assert(RATIO == 4, "QsaScoreDecodeCore extra path requires RATIO == 4");
            (void)p.qs__op_ratio;
            const int n_htail = int(p.qs__op_n_htail);
            const uint rope_dims = p.qs__op_rope_dims;
            const int abs_blk0 = int(p.qs__op_abs_blk0);
            const float rope_theta = as_type<float>(p.qs__op_rope_theta_bits);
            const float eps = as_type<float>(p.qs__op_eps_bits);
            const size_t h_stride = size_t(n_q) * 128u;
            const float kn0 = float(knorm_buf[lane]);
            const float kn1 = float(knorm_buf[lane + 32u]);
            const float kn2 = float(knorm_buf[lane + 64u]);
            const float kn3 = float(knorm_buf[lane + 96u]);
            bool rope_ready = false;
            float cs_cached = 1.0f;
            float sn_cached = 0.0f;

            for (uint r = sgid; r < n_q; r += 8u) {
                const uint vis_idx = b_idx * n_q + r;
                if (vflags_buf[vis_idx] == 0) {
                    if (lane == 0u) out_buf[ulong(r) * ulong(nb_tot) + ulong(nb_hist + b_idx)] = -INFINITY;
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

                const float ss = simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
                const float inv_rms = rsqrt(ss * (1.0f / 128.0f) + eps);
                v0 = float(bfloat((v0 * inv_rms) * kn0));
                v1 = float(bfloat((v1 * inv_rms) * kn1));
                v2 = float(bfloat((v2 * inv_rms) * kn2));
                v3 = float(bfloat((v3 * inv_rms) * kn3));

                if (rope_dims == 64u) {
                    if (!rope_ready) {
                        const float pos = float(abs_blk0 + int(b_idx) * RATIO);
                        const float inv_freq = pow(rope_theta, -float(2u * lane) / 64.0f);
                        const float ang = pos * inv_freq;
                        cs_cached = cos(ang);
                        sn_cached = sin(ang);
                        rope_ready = true;
                    }
                    const float r0 = v0 * cs_cached - v1 * sn_cached;
                    const float r1 = v0 * sn_cached + v1 * cs_cached;
                    v0 = r0;
                    v1 = r1;
                }

                float total = 0.0f;
                const device bfloat* q_h0 = q_buf + size_t(r) * 128u + lane;
                auto accum_head = [&](const device bfloat* qp) __attribute__((always_inline)) {
                    const float q0 = float(qp[0]);
                    const float q1 = float(qp[32u]);
                    const float q2 = float(qp[64u]);
                    const float q3 = float(qp[96u]);
                    const float dh = simd_sum(fma(q0, v0, fma(q1, v1, fma(q2, v2, q3 * v3))));
                    total += max(0.0f, dh);
                };
                accum_head(q_h0);
                accum_head(q_h0 + h_stride);
                accum_head(q_h0 + h_stride * 2u);
                accum_head(q_h0 + h_stride * 3u);

                if (lane == 0u) {
                    out_buf[ulong(r) * ulong(nb_tot) + ulong(nb_hist + b_idx)] = total;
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
