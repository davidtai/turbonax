// SPDX-License-Identifier: Apache-2.0
// Verbatim TurboNAX v1 reference baselines for:
//   - `FUSED_MOE_MODE == 45` (`DET_I32_MODE == 2` plain & with_shared)
//   - `QSA_KERNEL == 43` (`qsaScoreDecodePooled`)

#include <metal_stdlib>
using namespace metal;

struct V1DetI32Params {
    uint m_rows;
    uint k_out;
};

kernel void v1_det_i32_finalize_plain(
    const device int* Y_ACC [[buffer(0)]],
    const device int* Y_HI [[buffer(1)]],
    const device uint* Y_OVF [[buffer(2)]],
    const device uint* Y_ROW_OVF [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    constant V1DetI32Params& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint c_idx = gid.x;
    const uint row = gid.y;
    if (row >= p.m_rows || c_idx * 8u >= p.k_out) return;
    const size_t off = size_t(row) * size_t(p.k_out) + size_t(c_idx) * 8u;
    constexpr float INV_Q22 = 2.384185791015625e-7f;
    const bool has_hi = (Y_OVF[0] != 0u);
    const int4 a0 = *(const device int4*)(Y_ACC + off);
    const int4 a1 = *(const device int4*)(Y_ACC + off + 4u);
    float4 f0 = float4(a0) * INV_Q22;
    float4 f1 = float4(a1) * INV_Q22;
    if (has_hi && ((Y_ROW_OVF[row >> 5u] & (1u << (row & 31u))) != 0u)) {
        const int4 h0 = *(const device int4*)(Y_HI + off);
        const int4 h1 = *(const device int4*)(Y_HI + off + 4u);
        f0 = metal::fma(float4(h0), float4(32.0f), f0);
        f1 = metal::fma(float4(h1), float4(32.0f), f1);
    }
    *(device uint4*)(Y + off) = uint4(as_type<uint2>(vec<bfloat, 4>(f0)), as_type<uint2>(vec<bfloat, 4>(f1)));
}

kernel void v1_det_i32_finalize_shared(
    const device int* Y_ACC [[buffer(0)]],
    const device int* Y_HI [[buffer(1)]],
    const device uint* Y_OVF [[buffer(2)]],
    const device uint* Y_ROW_OVF [[buffer(3)]],
    const device bfloat* SHARED [[buffer(4)]],
    const device bfloat* GATE [[buffer(5)]],
    device bfloat* Y [[buffer(6)]],
    constant V1DetI32Params& p [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint c_idx = gid.x;
    const uint row = gid.y;
    if (row >= p.m_rows) return;
    const float sg_lane0 = (lane == 0u) ? (1.0f / (1.0f + metal::exp(-float(GATE[row])))) : 0.0f;
    const float sg = simd_broadcast(sg_lane0, 0);
    if (c_idx * 8u >= p.k_out) return;
    const size_t off = size_t(row) * size_t(p.k_out) + size_t(c_idx) * 8u;
    constexpr float INV_Q22 = 2.384185791015625e-7f;
    const bool has_hi = (Y_OVF[0] != 0u);
    const int4 a0 = *(const device int4*)(Y_ACC + off);
    const int4 a1 = *(const device int4*)(Y_ACC + off + 4u);
    float4 f0 = float4(a0) * INV_Q22;
    float4 f1 = float4(a1) * INV_Q22;
    if (has_hi && ((Y_ROW_OVF[row >> 5u] & (1u << (row & 31u))) != 0u)) {
        const int4 h0 = *(const device int4*)(Y_HI + off);
        const int4 h1 = *(const device int4*)(Y_HI + off + 4u);
        f0 = metal::fma(float4(h0), float4(32.0f), f0);
        f1 = metal::fma(float4(h1), float4(32.0f), f1);
    }
    const uint4 su = *(const device uint4*)(SHARED + off);
    f0 = metal::fma(float4(as_type<vec<bfloat, 4>>(su.xy)), float4(sg), f0);
    f1 = metal::fma(float4(as_type<vec<bfloat, 4>>(su.zw)), float4(sg), f1);
    *(device uint4*)(Y + off) = uint4(as_type<uint2>(vec<bfloat, 4>(f0)), as_type<uint2>(vec<bfloat, 4>(f1)));
}

static inline void v1_k43_unpack8_f32(uint4 u, thread float (&dst)[8]) {
    const vec<bfloat, 4> lo = as_type<vec<bfloat, 4>>(u.xy);
    const vec<bfloat, 4> hi = as_type<vec<bfloat, 4>>(u.zw);
    dst[0] = float(lo[0]); dst[1] = float(lo[1]); dst[2] = float(lo[2]); dst[3] = float(lo[3]);
    dst[4] = float(hi[0]); dst[5] = float(hi[1]); dst[6] = float(hi[2]); dst[7] = float(hi[3]);
}

struct V1QsaK43Params {
    uint max_rows;
};

kernel void v1_qsa_k43_score_decode_pooled(
    const device bfloat* q_bat [[buffer(0)]],
    const device bfloat* kraw_bat [[buffer(1)]],
    const device bfloat* pooled_k_pool [[buffer(2)]],
    const device bfloat* raw_tail_pool [[buffer(3)]],
    const device bfloat* knorm_b [[buffer(4)]],
    const device int* gids_b [[buffer(5)]],
    const device uchar* vflags_b [[buffer(6)]],
    const device int* slot_rows [[buffer(7)]],
    const device int* meta_b [[buffer(8)]],
    const device int* dep_in [[buffer(9)]],
    device float* out_bat [[buffer(10)]],
    constant V1QsaK43Params& p [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint b = tgid.z;
    const int dep_tok = dep_in[0];
    if (tid == 0x7fffffffu && dep_tok != 0) out_bat[0] = float(dep_tok);
    const int M_TOT = meta_b[0];
    const int n_lanes = meta_b[1];
    if (b >= uint(n_lanes)) return;
    const int W_MAX = meta_b[2];
    const int NB_MAX = meta_b[3];
    const int ratio = meta_b[4];
    const int rope_dims = meta_b[5];
    const uint n_hist_tgs_max = uint(meta_b[6]);
    const float rope_theta = as_type<float>(meta_b[7]);
    const float eps = as_type<float>(meta_b[8]);
    const int pool_cap = meta_b[9];
    const int nb_cap = meta_b[10];
    const int tail_cap = meta_b[11];
    const int q_is_3d = meta_b[12];
    const int ROWS = int(p.max_rows);

    const int m_base = 16 + int(b) * 8;
    const int row_off_b = meta_b[m_base + 0];
    const int n_q_b = meta_b[m_base + 1];
    const int nb_hist_b = meta_b[m_base + 2];
    const int n_extra_b = meta_b[m_base + 3];
    const int n_htail_b = meta_b[m_base + 4];
    const int abs_blk0_b = meta_b[m_base + 5];
    const int gids_off_b = meta_b[m_base + 6];
    const int vflags_off_b = meta_b[m_base + 7];
    if (n_q_b <= 0) return;

    const int slot_row = slot_rows[b];
    if (slot_row < 0 || slot_row >= pool_cap) return;

    const uint n_hist_tgs_b = (nb_hist_b > 0) ? ((uint(nb_hist_b) + 15u) / 16u) : 0u;
    const uint tg_x = tgid.x;

    if (tg_x < n_hist_tgs_max) {
        if (tg_x >= n_hist_tgs_b) return;
        const uint half_sg = lane >> 4;
        const uint lk = lane & 15u;
        const uint blk = tg_x * 16u + sgid * 2u + half_sg;
        if (blk >= uint(nb_hist_b)) return;

        const device bfloat* pool_b = pooled_k_pool + (ulong)slot_row * (ulong)nb_cap * 128ul;
        float pk[8];
        const device bfloat* p_ptr = pool_b + (ulong)blk * 128ul + (ulong)(lk * 8u);
        if ((reinterpret_cast<ulong>(p_ptr) & 15ul) == 0ul) {
            v1_k43_unpack8_f32(*(const device uint4*)p_ptr, pk);
        } else {
            for (int d = 0; d < 8; ++d) pk[d] = float(p_ptr[d]);
        }

        for (int r = 0; r < ROWS; ++r) {
            if (r >= n_q_b) break;
            float sum_r = 0.0f;
            for (int h = 0; h < 4; ++h) {
                const ulong q_row_off = (q_is_3d != 0)
                    ? ((ulong)(row_off_b + r) * 4ul + (ulong)h) * 128ul
                    : ((ulong)h * (ulong)M_TOT + (ulong)(row_off_b + r)) * 128ul;
                const device bfloat* q_ptr = q_bat + q_row_off + (ulong)lk * 8ul;
                float qf[8];
                if ((reinterpret_cast<ulong>(q_ptr) & 15ul) == 0ul) {
                    v1_k43_unpack8_f32(*(const device uint4*)q_ptr, qf);
                } else {
                    for (int d = 0; d < 8; ++d) qf[d] = float(q_ptr[d]);
                }
                float d0 = qf[0] * pk[0], d1 = qf[1] * pk[1];
                d0 = metal::fma(qf[2], pk[2], d0); d1 = metal::fma(qf[3], pk[3], d1);
                d0 = metal::fma(qf[4], pk[4], d0); d1 = metal::fma(qf[5], pk[5], d1);
                d0 = metal::fma(qf[6], pk[6], d0); d1 = metal::fma(qf[7], pk[7], d1);
                float d = d0 + d1;
                d += simd_shuffle_xor(d, ushort(1));
                d += simd_shuffle_xor(d, ushort(2));
                d += simd_shuffle_xor(d, ushort(4));
                d += simd_shuffle_xor(d, ushort(8));
                sum_r += metal::max(d, 0.0f);
            }
            if (lk == 0u) out_bat[((ulong)b * (ulong)W_MAX + (ulong)r) * (ulong)NB_MAX + (ulong)blk] = sum_r;
        }
    } else {
        const int b_idx = int(tg_x - n_hist_tgs_max);
        if (b_idx >= n_extra_b) return;
        const device bfloat* tail_slot = raw_tail_pool + (size_t)slot_row * (size_t)tail_cap * 128ul;
        for (int r = int(sgid); r < n_q_b; r += 8) {
            const int vis_idx = b_idx * n_q_b + r;
            const ulong out_idx = ((ulong)b * (ulong)W_MAX + (ulong)r) * (ulong)NB_MAX + (ulong)(nb_hist_b + b_idx);
            if (vflags_b[vflags_off_b + vis_idx] == 0) {
                if (lane == 0u) out_bat[out_idx] = -INFINITY;
                continue;
            }
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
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
            for (int h = 0; h < 4; ++h) {
                const size_t q_off = (q_is_3d != 0)
                    ? (size_t(row_off_b + r) * 4u + size_t(h)) * 128u
                    : (size_t(h) * size_t(M_TOT) + size_t(row_off_b + r)) * 128u;
                const float q0 = float(q_bat[q_off + lane]);
                const float q1 = float(q_bat[q_off + lane + 32u]);
                const float q2 = float(q_bat[q_off + lane + 64u]);
                const float q3 = float(q_bat[q_off + lane + 96u]);
                const float dh = simd_sum(metal::fma(q0, v0, metal::fma(q1, v1, metal::fma(q2, v2, q3 * v3))));
                total += metal::max(0.0f, dh);
            }
            if (lane == 0u) out_bat[out_idx] = total;
        }
    }
}
