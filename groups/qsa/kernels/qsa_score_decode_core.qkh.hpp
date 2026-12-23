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

            const bool q_vec = (reinterpret_cast<ulong>(q_buf) & 15ul) == 0ul;
            for (uint r = 0u; r < n_q; ++r) {
                float sum_r = 0.0f;
#pragma clang loop unroll(full)
                for (uint h = 0u; h < 4u; ++h) {
                    const device bfloat* q_ptr = q_buf + (ulong(h) * ulong(n_q) + ulong(r)) * 128ul + ulong(lk) * 8ul;
                    float qf0, qf1, qf2, qf3, qf4, qf5, qf6, qf7;
                    if (q_vec) {
                        const uint4 qr = *reinterpret_cast<const device uint4*>(q_ptr);
                        qf0 = bf_lo(qr.x); qf1 = bf_hi(qr.x);
                        qf2 = bf_lo(qr.y); qf3 = bf_hi(qr.y);
                        qf4 = bf_lo(qr.z); qf5 = bf_hi(qr.z);
                        qf6 = bf_lo(qr.w); qf7 = bf_hi(qr.w);
                    } else {
                        qf0 = float(q_ptr[0]); qf1 = float(q_ptr[1]);
                        qf2 = float(q_ptr[2]); qf3 = float(q_ptr[3]);
                        qf4 = float(q_ptr[4]); qf5 = float(q_ptr[5]);
                        qf6 = float(q_ptr[6]); qf7 = float(q_ptr[7]);
                    }
                    float d0 = qf0 * pk0;
                    float d1 = qf1 * pk1;
                    d0 = fma(qf2, pk2, d0); d1 = fma(qf3, pk3, d1);
                    d0 = fma(qf4, pk4, d0); d1 = fma(qf5, pk5, d1);
                    d0 = fma(qf6, pk6, d0); d1 = fma(qf7, pk7, d1);
                    float d = d0 + d1;
                    d += simd_shuffle_xor(d, ushort(1));
                    d += simd_shuffle_xor(d, ushort(2));
                    d += simd_shuffle_xor(d, ushort(4));
                    d += simd_shuffle_xor(d, ushort(8));
                    sum_r += max(d, 0.0f);
                }
                if (lk == 0u) out_buf[ulong(r) * ulong(nb_tot) + ulong(blk)] = sum_r;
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

            const int ratio = int(p.qs__op_ratio);
            const int n_htail = int(p.qs__op_n_htail);
            const uint rope_dims = p.qs__op_rope_dims;
            const int abs_blk0 = int(p.qs__op_abs_blk0);
            const float rope_theta = as_type<float>(p.qs__op_rope_theta_bits);
            const float eps = as_type<float>(p.qs__op_eps_bits);

            for (uint r = sgid; r < n_q; r += 8u) {
                const uint vis_idx = b_idx * n_q + r;
                if (vflags_buf[vis_idx] == 0) {
                    if (lane == 0u) out_buf[ulong(r) * ulong(nb_tot) + ulong(nb_hist + b_idx)] = -INFINITY;
                    continue;
                }

                float acc0 = 0.0f;
                float acc1 = 0.0f;
                float acc2 = 0.0f;
                float acc3 = 0.0f;
                const int g_base = int(vis_idx) * ratio;
                for (int j = 0; j < ratio; ++j) {
                    const int rid = gids_buf[g_base + j];
                    const device bfloat* src = (rid < n_htail)
                        ? (tail_buf + size_t(rid) * 128u)
                        : (kraw_buf + size_t(rid - n_htail) * 128u);
                    acc0 += float(src[lane]);
                    acc1 += float(src[lane + 32u]);
                    acc2 += float(src[lane + 64u]);
                    acc3 += float(src[lane + 96u]);
                }

                const float inv_r = 1.0f / float(ratio);
                float v0 = float(bfloat(acc0 * inv_r));
                float v1 = float(bfloat(acc1 * inv_r));
                float v2 = float(bfloat(acc2 * inv_r));
                float v3 = float(bfloat(acc3 * inv_r));

                const float ss = simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
                const float inv_rms = rsqrt(ss * (1.0f / 128.0f) + eps);
                v0 = float(bfloat((v0 * inv_rms) * float(knorm_buf[lane])));
                v1 = float(bfloat((v1 * inv_rms) * float(knorm_buf[lane + 32u])));
                v2 = float(bfloat((v2 * inv_rms) * float(knorm_buf[lane + 64u])));
                v3 = float(bfloat((v3 * inv_rms) * float(knorm_buf[lane + 96u])));

                if (rope_dims == 64u) {
                    const float pos = float(abs_blk0 + int(b_idx) * ratio);
                    const float inv_freq = pow(rope_theta, -float(2u * lane) / 64.0f);
                    const float ang = pos * inv_freq;
                    const float cs = cos(ang);
                    const float sn = sin(ang);
                    const float r0 = v0 * cs - v1 * sn;
                    const float r1 = v0 * sn + v1 * cs;
                    v0 = r0;
                    v1 = r1;
                }

                float total = 0.0f;
#pragma clang loop unroll(full)
                for (uint h = 0u; h < 4u; ++h) {
                    const size_t q_off = size_t(h * n_q + r) * 128u;
                    const float q0 = float(q_buf[q_off + lane]);
                    const float q1 = float(q_buf[q_off + lane + 32u]);
                    const float q2 = float(q_buf[q_off + lane + 64u]);
                    const float q3 = float(q_buf[q_off + lane + 96u]);
                    const float dh = simd_sum(fma(q0, v0, fma(q1, v1, fma(q2, v2, q3 * v3))));
                    total += max(0.0f, dh);
                }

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
