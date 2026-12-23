// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Joined Attention Prep Core (`QsaAttnPrepJoinedCore`).
//
// Exact 0-ULP port of:
//   - `L60`: `tnx_attn_prep_from_joined_kraw`      (`EPI_MODE == 8, TNX_WITH_KRAW=1, TNX_WITH_IDX_Q=0`, 2,834 calls)
//   - `L50`: `tnx_attn_prep_from_joined_kraw_idxq` (`EPI_MODE == 8, TNX_WITH_KRAW=1, TNX_WITH_IDX_Q=1`, 3,524 calls)
//
// Reads `j_all [S, 9856]` bf16 (`HQ=16, HK=2, HD=256, RD=64, V_OFF=8704, IDXQ_OFF=9216, KRAW_OFF=9728, N_IDX=4, IDX_HD=128`):
//   - Q (16 heads x 256, strided 512): RMSNorm(256) + partial RoPE(64) -> `oq [1, 16, S, 256]` bf16
//   - K (2 heads x 256 at 8192):       RMSNorm(256) + partial RoPE(64) -> `ok [1, 2, S, 256]` bf16
//   - V (2 heads x 256 at 8704):       transpose -> `ov [1, 2, S, 256]` bf16
//   - K_RAW (128 at 9728):             copy -> `ok_raw [1, S, 128]` bf16
//   - Optional IDX_Q (4 heads x 128 at 9216): RMSNorm(128) + RoPE(64) -> `oq_idx [1, 4, S, 128]` bf16
//
// Uses 16 B SMEM (`local_sums[2]`, 1 barrier) + intra-simdgroup `simd_shuffle_xor(n, 8u)` for RD=64 RoPE.
// Zero stack allocas. Grid: `((21 + (HasIdxQ ? 4 : 0)) * S, 1, 1)`, TG: `(64, 1, 1)`.

#ifndef TURBONAX_QSA_ATTN_PREP_JOINED_CORE_QKH_HPP
#define TURBONAX_QSA_ATTN_PREP_JOINED_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct QsaAttnPrepJoinedKrawLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kHasIdxQ = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_j_all[(size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* iqwPtr(QS_CONST_REF(Bindings)) {
        return nullptr;
    }
#endif
};

struct QsaAttnPrepJoinedKrawIdxQLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kHasIdxQ = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_j_all[(size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* iqwPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_iqw);
    }
#endif
};

struct QsaAttnPrepJoinedKrawStore {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* oqIdxPtr(QS_CONST_REF(Bindings)) {
        return nullptr;
    }
#endif
};

struct QsaAttnPrepJoinedKrawIdxQStore {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* oqIdxPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device bfloat*>(b.qs__op_oq_idx);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct QsaAttnPrepJoinedCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 16u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        constexpr uint HQ = 16u;
        constexpr uint HK = 2u;
        constexpr uint HD = 256u;
        constexpr uint RD = 64u;
        constexpr uint HALF_RD = 32u;
        constexpr uint J_STRIDE = 9856u;
        constexpr uint V_OFF = 8704u;
        constexpr uint IDXQ_OFF = 9216u;
        constexpr uint KRAW_OFF = 9728u;
        constexpr uint N_IDX = 4u;
        constexpr uint IDX_HD = 128u;

        const uint S = p.qs__op_seq_len;
        const float eps = as_type<float>(p.qs__op_eps_bits);
        const uint row = QS_BLOCK_IDX_X();
        const uint simd_lane = QS_HW_LANE_ID();
        const uint simd_group = QS_HW_WARP_ID();
        const uint tid = (simd_group << 5) | simd_lane;

        const uint q_rows = HQ * S;
        const uint k_rows = HK * S;
        const uint v_rows = HK * S;
        const uint kraw_rows = S;

        const device bfloat* j_all = reinterpret_cast<const device bfloat*>(b.qs__op_j_all);
        const device float* angles = b.qs__op_angles;

        if constexpr (Loader::kHasIdxQ) {
            if (row >= q_rows + k_rows + v_rows + kraw_rows) {
                if (tid >= 32u) return;
                const uint lane = tid;
                const uint idx_row = row - q_rows - k_rows - v_rows - kraw_rows;
                if (idx_row >= N_IDX * S) return;
                const uint ih = idx_row / S;
                const uint seq = idx_row % S;
                const device bfloat* src = j_all + size_t(seq) * size_t(J_STRIDE) + size_t(IDXQ_OFF) + size_t(ih) * size_t(IDX_HD);
                const device bfloat* iqw = Loader::iqwPtr(b);
                device bfloat* oq_idx = Store::oqIdxPtr(b);

                float v0 = float(src[lane]);
                float v1 = float(src[lane + 32u]);
                float v2 = float(src[lane + 64u]);
                float v3 = float(src[lane + 96u]);
                const float ss = simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
                const float inv_rms = rsqrt(ss * (1.0f / 128.0f) + eps);
                v0 = float(bfloat((v0 * inv_rms) * float(iqw[lane])));
                v1 = float(bfloat((v1 * inv_rms) * float(iqw[lane + 32u])));
                v2 = float(bfloat((v2 * inv_rms) * float(iqw[lane + 64u])));
                v3 = float(bfloat((v3 * inv_rms) * float(iqw[lane + 96u])));

                const device float* arow = angles + size_t(seq) * size_t(RD);
                const float cs = arow[lane];
                const float sn = arow[32u + lane];
                const float r0 = v0 * cs - v1 * sn;
                const float r1 = v0 * sn + v1 * cs;
                v0 = r0;
                v1 = r1;

                const size_t out_base = (size_t(ih) * size_t(S) + size_t(seq)) * 128u;
                oq_idx[out_base + lane] = bfloat(v0);
                oq_idx[out_base + lane + 32u] = bfloat(v1);
                oq_idx[out_base + lane + 64u] = bfloat(v2);
                oq_idx[out_base + lane + 96u] = bfloat(v3);
                return;
            }
        }

        if (row >= q_rows + k_rows + v_rows) {
            const uint seq = row - q_rows - k_rows - v_rows;
            if (seq >= S) return;
            const device bfloat* src = j_all + size_t(seq) * size_t(J_STRIDE) + size_t(KRAW_OFF);
            device bfloat* dst = reinterpret_cast<device bfloat*>(b.qs__op_ok_raw) + size_t(seq) * size_t(IDX_HD);
            dst[tid] = src[tid];
            dst[tid + 64u] = src[tid + 64u];
            return;
        }

        if (row >= q_rows + k_rows) {
            const uint local_row = row - q_rows - k_rows;
            const uint head = local_row / S;
            const uint seq = local_row % S;
            const device bfloat* src = j_all + size_t(seq) * size_t(J_STRIDE) + size_t(V_OFF) + size_t(head) * HD;
            device bfloat* dst = reinterpret_cast<device bfloat*>(b.qs__op_ov) + size_t(local_row) * HD;
            const uint base = tid * 4u;
            *reinterpret_cast<device vec<bfloat, 4>*>(dst + base) =
                *reinterpret_cast<const device vec<bfloat, 4>*>(src + base);
            return;
        }

        const bool is_q = (row < q_rows);
        const uint local_row = is_q ? row : (row - q_rows);
        const uint head = local_row / S;
        const uint seq = local_row % S;
        const device bfloat* src = is_q
            ? (j_all + size_t(seq) * size_t(J_STRIDE) + size_t(head) * 512u)
            : (j_all + size_t(seq) * size_t(J_STRIDE) + size_t(HQ) * 512u + size_t(head) * HD);
        device bfloat* dst = is_q
            ? (reinterpret_cast<device bfloat*>(b.qs__op_oq) + size_t(local_row) * HD)
            : (reinterpret_cast<device bfloat*>(b.qs__op_ok) + size_t(local_row) * HD);
        const device bfloat* wptr = is_q
            ? reinterpret_cast<const device bfloat*>(b.qs__op_qw)
            : reinterpret_cast<const device bfloat*>(b.qs__op_kw);
        const uint base = tid * 4u;

        const vec<bfloat, 4> sv = *reinterpret_cast<const device vec<bfloat, 4>*>(src + base);
        const float s0 = float(sv[0]);
        const float s1 = float(sv[1]);
        const float s2 = float(sv[2]);
        const float s3 = float(sv[3]);
        float acc = 0.0f;
        acc += s0 * s0;
        acc += s1 * s1;
        acc += s2 * s2;
        acc += s3 * s3;
        acc = simd_sum(acc);

        threadgroup float* local_sums = reinterpret_cast<threadgroup float*>(smem_raw);
        if (simd_lane == 0u) local_sums[simd_group] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot_sq = local_sums[0] + local_sums[1];
        const float inv = precise::rsqrt(tot_sq / float(HD) + eps);

        const vec<bfloat, 4> wv = *reinterpret_cast<const device vec<bfloat, 4>*>(wptr + base);
        const bfloat n0 = bfloat(wv[0] * bfloat(s0 * inv));
        const bfloat n1 = bfloat(wv[1] * bfloat(s1 * inv));
        const bfloat n2 = bfloat(wv[2] * bfloat(s2 * inv));
        const bfloat n3 = bfloat(wv[3] * bfloat(s3 * inv));

        // For RD=64, threads 0..15 own elements 0..63 inside simdgroup 0; partner j^32 is lane^8!
        if (simd_group == 0u) {
            const float f0 = float(n0);
            const float f1 = float(n1);
            const float f2 = float(n2);
            const float f3 = float(n3);
            const float p0 = simd_shuffle_xor(f0, ushort(8));
            const float p1 = simd_shuffle_xor(f1, ushort(8));
            const float p2 = simd_shuffle_xor(f2, ushort(8));
            const float p3 = simd_shuffle_xor(f3, ushort(8));
            if (base < RD) {
                const device float* arow = angles + size_t(seq) * size_t(RD);
                if (base < HALF_RD) {
                    const bfloat r0 = bfloat(f0 * arow[base + 0u] - p0 * arow[HALF_RD + base + 0u]);
                    const bfloat r1 = bfloat(f1 * arow[base + 1u] - p1 * arow[HALF_RD + base + 1u]);
                    const bfloat r2 = bfloat(f2 * arow[base + 2u] - p2 * arow[HALF_RD + base + 2u]);
                    const bfloat r3 = bfloat(f3 * arow[base + 3u] - p3 * arow[HALF_RD + base + 3u]);
                    *reinterpret_cast<device vec<bfloat, 4>*>(dst + base) = vec<bfloat, 4>(r0, r1, r2, r3);
                } else {
                    const uint lo = base - HALF_RD;
                    const bfloat r0 = bfloat(p0 * arow[base + 0u] + f0 * arow[lo + 0u]);
                    const bfloat r1 = bfloat(p1 * arow[base + 1u] + f1 * arow[lo + 1u]);
                    const bfloat r2 = bfloat(p2 * arow[base + 2u] + f2 * arow[lo + 2u]);
                    const bfloat r3 = bfloat(p3 * arow[base + 3u] + f3 * arow[lo + 3u]);
                    *reinterpret_cast<device vec<bfloat, 4>*>(dst + base) = vec<bfloat, 4>(r0, r1, r2, r3);
                }
            } else {
                *reinterpret_cast<device vec<bfloat, 4>*>(dst + base) = vec<bfloat, 4>(n0, n1, n2, n3);
            }
        } else {
            *reinterpret_cast<device vec<bfloat, 4>*>(dst + base) = vec<bfloat, 4>(n0, n1, n2, n3);
        }
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // TURBONAX_QSA_ATTN_PREP_JOINED_CORE_QKH_HPP
