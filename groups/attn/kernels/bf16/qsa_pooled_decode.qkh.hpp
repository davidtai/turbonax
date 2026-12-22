// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Single-Launch Pooled `GroupKvPool` QSA Decode Scorer (`QSA_KERNEL == 43`).
//
// Exact 0-ULP match with TurboNAX v1 (`25b193e:src/attention/qsa.metal` `QSA_KERNEL == 43`):
//   - Scores pre-pooled historical blocks (`pooled_k_pool [pool_cap, nb_cap, 128] bf16`) AND
//     pools + RMSNorms + RoPE-64s + scores on-the-fly extra blocks from `raw_tail_pool` + `kraw_bat`
//     for ALL `B <= 256` lanes in ONE dispatch.
//   - Preserves `dep_in[0]` dependency ordering after in-place KV pool commits.
//   - Swappable `Binding::in_t` (`QsaPooledKvLoader`) + `Binding::store_t` (`QsaPooledScoreStore`).
//
// Grid: `(n_hist_tgs_max + n_extra_max, 1, B)`, TG: `(256, 1, 1)`.

#ifndef QS_ATTN_QSA_POOLED_DECODE_QKH_HPP
#define QS_ATTN_QSA_POOLED_DECODE_QKH_HPP

namespace qs_hooks {

#if defined(__METAL_VERSION__)
static QS_DEVICE QS_FORCEINLINE void qsa_k43_unpack8_f32(uint4 u, thread float (&dst)[8]) {
    const vec<bfloat, 4> lo = as_type<vec<bfloat, 4>>(u.xy);
    const vec<bfloat, 4> hi = as_type<vec<bfloat, 4>>(u.zw);
    dst[0] = float(lo[0]);
    dst[1] = float(lo[1]);
    dst[2] = float(lo[2]);
    dst[3] = float(lo[3]);
    dst[4] = float(hi[0]);
    dst[5] = float(hi[1]);
    dst[6] = float(hi[2]);
    dst[7] = float(hi[3]);
}
#endif

struct SparsePooledKvLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_q_bat[ctx.col_idx];
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE int load_meta(QS_CONST_REF(Bindings) b, int idx) {
        return reinterpret_cast<const device int*>(b.qs__op_meta_b)[idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE int load_dep(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device int*>(b.qs__op_dep_in)[0];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE int load_slot(QS_CONST_REF(Bindings) b, uint lane_b) {
        return reinterpret_cast<const device int*>(b.qs__op_slot_rows)[lane_b];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void score_hist_block(
        QS_CONST_REF(Bindings) b,
        int slot_row,
        int nb_cap,
        uint blk,
        uint lk,
        int q_is_3d,
        int m_tot,
        int row_off_b,
        int n_q_b,
        int max_rows,
        thread float (&out_scores)[16]
    ) {
        const device bfloat* pooled_k_pool = reinterpret_cast<const device bfloat*>(b.qs__op_pooled_k_pool);
        const device bfloat* q_bat = reinterpret_cast<const device bfloat*>(b.qs__op_q_bat);
        const device bfloat* pool_b = pooled_k_pool + ulong(slot_row) * ulong(nb_cap) * 128ul;

        float pk[8];
        const device bfloat* p_ptr = pool_b + ulong(blk) * 128ul + ulong(lk * 8u);
        if ((reinterpret_cast<ulong>(p_ptr) & 15ul) == 0ul) {
            qsa_k43_unpack8_f32(*reinterpret_cast<const device uint4*>(p_ptr), pk);
        } else {
#pragma clang loop unroll(full)
            for (int d = 0; d < 8; ++d) pk[d] = float(p_ptr[d]);
        }

        const int lim = metal::min(max_rows, n_q_b);
        for (int r = 0; r < lim; ++r) {
            float sum_r = 0.0f;
#pragma clang loop unroll(full)
            for (int h = 0; h < 4; ++h) {
                const ulong q_row_off = (q_is_3d != 0)
                    ? ((ulong(row_off_b + r) * 4ul + ulong(h)) * 128ul)
                    : ((ulong(h) * ulong(m_tot) + ulong(row_off_b + r)) * 128ul);
                const device bfloat* q_ptr = q_bat + q_row_off + ulong(lk) * 8ul;
                float qf[8];
                if ((reinterpret_cast<ulong>(q_ptr) & 15ul) == 0ul) {
                    qsa_k43_unpack8_f32(*reinterpret_cast<const device uint4*>(q_ptr), qf);
                } else {
#pragma clang loop unroll(full)
                    for (int d = 0; d < 8; ++d) qf[d] = float(q_ptr[d]);
                }
                float d0 = qf[0] * pk[0];
                float d1 = qf[1] * pk[1];
                d0 = metal::fma(qf[2], pk[2], d0);
                d1 = metal::fma(qf[3], pk[3], d1);
                d0 = metal::fma(qf[4], pk[4], d0);
                d1 = metal::fma(qf[5], pk[5], d1);
                d0 = metal::fma(qf[6], pk[6], d0);
                d1 = metal::fma(qf[7], pk[7], d1);
                float d = d0 + d1;
                d += simd_shuffle_xor(d, ushort(1));
                d += simd_shuffle_xor(d, ushort(2));
                d += simd_shuffle_xor(d, ushort(4));
                d += simd_shuffle_xor(d, ushort(8));
                sum_r += metal::max(d, 0.0f);
            }
            out_scores[r] = sum_r;
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float score_extra_row(
        QS_CONST_REF(Bindings) b,
        int slot_row,
        int tail_cap,
        int row_off_b,
        int n_q_b,
        int n_htail_b,
        int abs_blk0_b,
        int gids_off_b,
        int vflags_off_b,
        int ratio,
        int rope_dims,
        float rope_theta,
        float eps,
        int q_is_3d,
        int m_tot,
        int b_idx,
        int r,
        uint lane
    ) {
        const device uchar* vflags_b = reinterpret_cast<const device uchar*>(b.qs__op_vflags_b);
        const int vis_idx = b_idx * n_q_b + r;
        if (vflags_b[vflags_off_b + vis_idx] == 0u) return -INFINITY;

        const device bfloat* raw_tail_pool = reinterpret_cast<const device bfloat*>(b.qs__op_raw_tail_pool);
        const device bfloat* kraw_bat = reinterpret_cast<const device bfloat*>(b.qs__op_kraw_bat);
        const device bfloat* knorm_b = reinterpret_cast<const device bfloat*>(b.qs__op_knorm_b);
        const device int* gids_b = reinterpret_cast<const device int*>(b.qs__op_gids_b);
        const device bfloat* q_bat = reinterpret_cast<const device bfloat*>(b.qs__op_q_bat);

        const device bfloat* tail_slot = raw_tail_pool + size_t(slot_row) * size_t(tail_cap) * 128ul;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;
        const int g_base = gids_off_b + vis_idx * ratio;
        for (int j = 0; j < ratio; ++j) {
            const int rid = gids_b[g_base + j];
            const device bfloat* src = (rid < n_htail_b)
                ? (tail_slot + size_t(rid) * 128u)
                : (kraw_bat + (size_t(row_off_b) + size_t(rid - n_htail_b)) * 128u);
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
        const float inv_rms = metal::rsqrt(ss * (1.0f / 128.0f) + eps);
        v0 = float(bfloat((v0 * inv_rms) * float(knorm_b[lane])));
        v1 = float(bfloat((v1 * inv_rms) * float(knorm_b[lane + 32u])));
        v2 = float(bfloat((v2 * inv_rms) * float(knorm_b[lane + 64u])));
        v3 = float(bfloat((v3 * inv_rms) * float(knorm_b[lane + 96u])));

        if (rope_dims == 64) {
            const float pos = float(abs_blk0_b + b_idx * ratio);
            const float inv_freq = metal::pow(rope_theta, -float(2u * lane) / 64.0f);
            const float ang = pos * inv_freq;
            const float cs = metal::cos(ang);
            const float sn = metal::sin(ang);
            const float r0 = v0 * cs - v1 * sn;
            const float r1 = v0 * sn + v1 * cs;
            v0 = r0;
            v1 = r1;
        }

        float total = 0.0f;
#pragma clang loop unroll(full)
        for (int h = 0; h < 4; ++h) {
            const size_t q_off = (q_is_3d != 0)
                ? (size_t(row_off_b + r) * 4u + size_t(h)) * 128u
                : (size_t(h) * size_t(m_tot) + size_t(row_off_b + r)) * 128u;
            const float q0 = float(q_bat[q_off + lane]);
            const float q1 = float(q_bat[q_off + lane + 32u]);
            const float q2 = float(q_bat[q_off + lane + 64u]);
            const float q3 = float(q_bat[q_off + lane + 96u]);
            const float dh = simd_sum(metal::fma(q0, v0, metal::fma(q1, v1, metal::fma(q2, v2, q3 * v3))));
            total += metal::max(0.0f, dh);
        }
        return total;
    }
#endif
};

struct SparsePooledScoreStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_out_bat[ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void write_score(QS_CONST_REF(Bindings) b, ulong idx, float val) {
        reinterpret_cast<device float*>(b.qs__op_out_bat)[idx] = val;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

/// Composable Single-Launch Pooled `GroupKvPool` QSA Decode Scorer (`QSA_KERNEL == 43`).
/// Grid: `(n_hist_tgs_max + n_extra_max, 1, B)`, TG: `(256, 1, 1)`.
struct SparseScoreDecodePooledCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        const uint b_lane = qs_tgid3.z;
        const uint sgid = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = sgid * 32u + lane;
        const int dep_tok = Loader::load_dep(b);
        if (tid == 0x7fffffffu && dep_tok != 0) Store::write_score(b, 0ul, float(dep_tok));

        const int m_tot = Loader::load_meta(b, 0);
        const int n_lanes = Loader::load_meta(b, 1);
        if (b_lane >= uint(n_lanes)) return;
        const int w_max = Loader::load_meta(b, 2);
        const int nb_max = Loader::load_meta(b, 3);
        const int ratio = Loader::load_meta(b, 4);
        const int rope_dims = Loader::load_meta(b, 5);
        const uint n_hist_tgs_max = uint(Loader::load_meta(b, 6));
        const float rope_theta = as_type<float>(uint(Loader::load_meta(b, 7)));
        const float eps = as_type<float>(uint(Loader::load_meta(b, 8)));
        const int pool_cap = Loader::load_meta(b, 9);
        const int nb_cap = Loader::load_meta(b, 10);
        const int tail_cap = Loader::load_meta(b, 11);
        const int q_is_3d = Loader::load_meta(b, 12);
        const int max_rows = int(p.qs__op_max_rows);

        const int m_base = 16 + int(b_lane) * 8;
        const int row_off_b = Loader::load_meta(b, m_base + 0);
        const int n_q_b = Loader::load_meta(b, m_base + 1);
        const int nb_hist_b = Loader::load_meta(b, m_base + 2);
        const int n_extra_b = Loader::load_meta(b, m_base + 3);
        const int n_htail_b = Loader::load_meta(b, m_base + 4);
        const int abs_blk0_b = Loader::load_meta(b, m_base + 5);
        const int gids_off_b = Loader::load_meta(b, m_base + 6);
        const int vflags_off_b = Loader::load_meta(b, m_base + 7);
        if (n_q_b <= 0) return;

        const int slot_row = Loader::load_slot(b, b_lane);
        if (slot_row < 0 || slot_row >= pool_cap) return;

        const uint n_hist_tgs_b = (nb_hist_b > 0) ? ((uint(nb_hist_b) + 15u) / 16u) : 0u;
        const uint tg_x = qs_tgid3.x;

        if (tg_x < n_hist_tgs_max) {
            if (tg_x >= n_hist_tgs_b) return;
            const uint half_sg = lane >> 4;
            const uint lk = lane & 15u;
            const uint blk = tg_x * 16u + sgid * 2u + half_sg;
            if (blk >= uint(nb_hist_b)) return;

            float scores[16];
            Loader::score_hist_block(b, slot_row, nb_cap, blk, lk, q_is_3d, m_tot, row_off_b, n_q_b, max_rows, scores);
            if (lk == 0u) {
                const int lim = metal::min(max_rows, n_q_b);
                for (int r = 0; r < lim; ++r) {
                    const ulong out_idx = (ulong(b_lane) * ulong(w_max) + ulong(r)) * ulong(nb_max) + ulong(blk);
                    Store::write_score(b, out_idx, scores[r]);
                }
            }
        } else {
            const int b_idx = int(tg_x - n_hist_tgs_max);
            if (b_idx >= n_extra_b) return;
            for (int r = int(sgid); r < n_q_b; r += 8) {
                const float total = Loader::score_extra_row(
                    b, slot_row, tail_cap, row_off_b, n_q_b, n_htail_b, abs_blk0_b,
                    gids_off_b, vflags_off_b, ratio, rope_dims, rope_theta, eps,
                    q_is_3d, m_tot, b_idx, r, lane
                );
                if (lane == 0u) {
                    const ulong out_idx = (ulong(b_lane) * ulong(w_max) + ulong(r)) * ulong(nb_max) + ulong(nb_hist_b + b_idx);
                    Store::write_score(b, out_idx, total);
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

#endif // QS_ATTN_QSA_POOLED_DECODE_QKH_HPP
