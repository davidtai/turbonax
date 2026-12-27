// SPDX-License-Identifier: Apache-2.0
// Unified Apple Metal 4.0 Joined Attention Prep with Direct Persistent KV-Cache Write
// (`QsaAttnPrepJoinedDirectKvCore`).
//
// 0-ULP bit-exact replacement for `QsaAttnPrepJoinedCore` + `kvAppendPairBf16` on HINT8/HINT4L:
//   - Writes normalized+RoPE K and V directly into persistent `kv_k_cache`/`kv_v_cache`
//     `[1, 2, kv_max_seq, 256]` at `kv_write_off + seq` (killing 10 `kvAppendPairBf16` dispatches +
//     10 memory barriers per step!).
//   - Uses 2D grid `(21 or 25, S, 1)` (`slot = tgid.x`, `seq = tgid.y`), eliminating runtime
//     `udiv/urem` (`local_row / S`, `local_row % S`) vs the 1D-grid legacy core.
//   - Swappable `kHasIdxQ` hook (`QsaAttnPrepJoinedDirectKvKrawLoader` vs `...KrawIdxQLoader`).
//
// 16 B SMEM (`local_sums[2]`, 1 barrier), zero stack allocas, zero runtime div/rem.
// Grid: `(21 + (HasIdxQ ? 4 : 0), S, 1)`, TG: `(64, 1, 1)`.

#ifndef QS_QSA_ATTN_PREP_JOINED_DIRECT_KV_CORE_QKH_HPP
#define QS_QSA_ATTN_PREP_JOINED_DIRECT_KV_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct QsaAttnPrepJoinedDirectKvKrawLoader {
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

struct QsaAttnPrepJoinedDirectKvKrawIdxQLoader {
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

struct QsaAttnPrepJoinedDirectKvKrawStore {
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

struct QsaAttnPrepJoinedDirectKvKrawIdxQStore {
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

struct QsaAttnPrepJoinedDirectKvCore {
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
        const uint kv_write_off = p.qs__op_kv_write_off;
        const uint kv_max_seq = p.qs__op_kv_max_seq;
        const float eps = as_type<float>(p.qs__op_eps_bits);
        const uint slot = QS_BLOCK_IDX_X();
        const uint seq = QS_BLOCK_IDX_Y();
        if (seq >= S) return;

        const uint simd_lane = QS_HW_LANE_ID();
        const uint simd_group = QS_HW_WARP_ID();
        const uint tid = (simd_group << 5u) | simd_lane;

        const device bfloat* j_all = reinterpret_cast<const device bfloat*>(b.qs__op_j_all);
        const device float* angles = b.qs__op_angles;

        // Slots 21..24: optional IDX_Q (4 heads x 128)
        if constexpr (Loader::kHasIdxQ) {
            if (slot >= 21u) {
                const uint ih = slot - 21u;
                if (ih >= N_IDX || tid >= 32u) return;
                const uint lane = tid;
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

                const size_t out_base = (size_t(ih) * size_t(S) + size_t(seq)) * 128ul;
                oq_idx[out_base + size_t(lane)] = bfloat(v0);
                oq_idx[out_base + size_t(lane + 32u)] = bfloat(v1);
                oq_idx[out_base + size_t(lane + 64u)] = bfloat(v2);
                oq_idx[out_base + size_t(lane + 96u)] = bfloat(v3);
                return;
            }
        }

        // Slot 20: K_RAW copy
        if (slot == 20u) {
            const device bfloat* src = j_all + size_t(seq) * size_t(J_STRIDE) + size_t(KRAW_OFF);
            device bfloat* dst = reinterpret_cast<device bfloat*>(b.qs__op_ok_raw) + size_t(seq) * size_t(IDX_HD);
            dst[tid] = src[tid];
            dst[tid + 64u] = src[tid + 64u];
            return;
        }

        // Slots 18..19: V direct write into `kv_v_cache[0, head, kv_write_off + seq, 0..255]`
        if (slot >= 18u) {
            const uint head = slot - 18u;
            if (head >= HK) return;
            const device bfloat* src = j_all + size_t(seq) * size_t(J_STRIDE) + size_t(V_OFF) + size_t(head) * size_t(HD);
            device bfloat* dst = reinterpret_cast<device bfloat*>(b.qs__op_kv_v_cache) +
                (size_t(head) * size_t(kv_max_seq) + size_t(kv_write_off + seq)) * size_t(HD);
            const uint base = tid * 4u;
            *reinterpret_cast<device vec<bfloat, 4>*>(dst + base) =
                *reinterpret_cast<const device vec<bfloat, 4>*>(src + base);
            return;
        }

        // Slots 0..15: Q (`oq[0, head, seq, 0..255]`), Slots 16..17: K (`kv_k_cache[0, head, kv_write_off + seq, 0..255]`)
        const bool is_q = (slot < HQ);
        const uint head = is_q ? slot : (slot - HQ);
        const device bfloat* src = is_q
            ? (j_all + size_t(seq) * size_t(J_STRIDE) + size_t(head) * 512ul)
            : (j_all + size_t(seq) * size_t(J_STRIDE) + size_t(HQ) * 512ul + size_t(head) * size_t(HD));
        device bfloat* dst = is_q
            ? (reinterpret_cast<device bfloat*>(b.qs__op_oq) + (size_t(head) * size_t(S) + size_t(seq)) * size_t(HD))
            : (reinterpret_cast<device bfloat*>(b.qs__op_kv_k_cache) +
               (size_t(head) * size_t(kv_max_seq) + size_t(kv_write_off + seq)) * size_t(HD));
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

#endif // QS_QSA_ATTN_PREP_JOINED_DIRECT_KV_CORE_QKH_HPP
