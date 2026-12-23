// SPDX-License-Identifier: Apache-2.0
// Composable Metal 4.0 QK RMSNorm + partial RoPE + head-major transpose core (`hd = 256`).
//
// Covers served Qwen4 rows L123 (S=1), L243 (S=8), and L242 (S=32) with one graph (`S in 1..32`):
//   - Intentional 2D grid refactoring vs v1/recorded 1D grid `(18*S, 1, 1)` (total threads
//     `1152/9216/36864 x 64`): v2 launches `(HQ + HK, seq_len, 1) = (18, S, 1)` threadgroups x
//     `(64, 1, 1)` (2 simdgroups) — identical threadgroup count and per-thread work, eliminating
//     v1's runtime integer division/modulo for head/seq decoding while preserving 0-ULP parity.
//   - Single threadgroup barrier (`16 B` SMEM `local_sums[2]`) instead of v1's 4 barriers + `512 B` SMEM.
//   - Intra-simdgroup `simd_shuffle_xor(float(nrm), 8u)` inside `simd_group == 0` (`tid 0..15` cover
//     all `j < 64` rotary dims) eliminates the `nrm[256]` threadgroup staging buffer while remaining
//     0-ULP bit-exact to verbatim `mlxserve_qk_norm_rope_256` (`bfloat(w[j] * bfloat(float(src[j]) * inv))`).

#ifndef TURBONAX_QSA_QK_NORM_ROPE_256_CORE_QKH_HPP
#define TURBONAX_QSA_QK_NORM_ROPE_256_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#ifndef TNX_QSA_QK256_HQ
#define TNX_QSA_QK256_HQ 16
#endif
#ifndef TNX_QSA_QK256_HK
#define TNX_QSA_QK256_HK 2
#endif
#ifndef TNX_QSA_QK256_HD
#define TNX_QSA_QK256_HD 256
#endif
#ifndef TNX_QSA_QK256_RD
#define TNX_QSA_QK256_RD 64
#endif

namespace qs_hooks {

struct QsaQkNormRope256Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_q[(size_t)ctx.col_idx]);
    }
};

struct QsaQkNormRope256Store {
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

struct QsaQkNormRope256Core {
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
        static_assert(TNX_QSA_QK256_HD == 256, "QsaQkNormRope256Core requires HD == 256");
        static_assert(TNX_QSA_QK256_RD == 64, "QsaQkNormRope256Core requires RD == 64");

        const qs_u32 head_slot = QS_BLOCK_IDX_X();
        const qs_u32 seq = QS_BLOCK_IDX_Y();
        const qs_u32 seq_len = p.qs__op_seq_len;
        if (head_slot >= (qs_u32)(TNX_QSA_QK256_HQ + TNX_QSA_QK256_HK) || seq >= seq_len) return;

        const qs_u32 simd_group = QS_HW_WARP_ID();
        const qs_u32 simd_lane = QS_HW_LANE_ID();
        const qs_u32 tid = simd_group * 32u + simd_lane;

        const bool is_q = head_slot < (qs_u32)TNX_QSA_QK256_HQ;
        const qs_u32 head = is_q ? head_slot : (head_slot - (qs_u32)TNX_QSA_QK256_HQ);
        const qs_u32 n_heads = is_q ? (qs_u32)TNX_QSA_QK256_HQ : (qs_u32)TNX_QSA_QK256_HK;

        const device bfloat* src = (const device bfloat*)(is_q ? b.qs__op_q : b.qs__op_k) +
            ((size_t)seq * (size_t)n_heads + (size_t)head) * (size_t)TNX_QSA_QK256_HD;
        const device bfloat* w = (const device bfloat*)(is_q ? b.qs__op_qw : b.qs__op_kw);
        device bfloat* dst = (device bfloat*)(is_q ? b.qs__op_oq : b.qs__op_ok) +
            ((size_t)head * (size_t)seq_len + (size_t)seq) * (size_t)TNX_QSA_QK256_HD;

        const qs_u32 base = tid * 4u;
        const vec<bfloat, 4> sv = *(const device vec<bfloat, 4>*)(src + base);
        const vec<bfloat, 4> wv = *(const device vec<bfloat, 4>*)(w + base);

        float acc = 0.0f;
#pragma clang loop unroll(full)
        for (qs_u32 i = 0u; i < 4u; ++i) {
            const float v = float(sv[i]);
            acc += v * v;
        }
        acc = simd_sum(acc);

        threadgroup float* local_sums = (threadgroup float*)smem_raw;
        if (simd_lane == 0u) {
            local_sums[simd_group] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float eps = as_type<float>(p.qs__op_eps_bits);
        const float inv = metal::precise::rsqrt((local_sums[0] + local_sums[1]) / float(TNX_QSA_QK256_HD) + eps);

        vec<bfloat, 4> nv;
#pragma clang loop unroll(full)
        for (qs_u32 i = 0u; i < 4u; ++i) {
            nv[i] = bfloat(wv[i] * bfloat(float(sv[i]) * inv));
        }

        if (simd_group == 0u) {
            // Uniform intra-simdgroup exchange: lanes 0..7 pair with lanes 8..15 (`xor 8`),
            // matching `j < 32` <-> `j + 32` for `RD = 64` with zero threadgroup staging.
            const float n0 = float(nv[0]);
            const float n1 = float(nv[1]);
            const float n2 = float(nv[2]);
            const float n3 = float(nv[3]);
            const float p0 = simd_shuffle_xor(n0, 8u);
            const float p1 = simd_shuffle_xor(n1, 8u);
            const float p2 = simd_shuffle_xor(n2, 8u);
            const float p3 = simd_shuffle_xor(n3, 8u);

            if (tid < 16u) {
                const device float* arow = b.qs__op_angles + (size_t)seq * (size_t)TNX_QSA_QK256_RD;
                if (tid < 8u) {
                    const float4 ca = *(const device float4*)(arow + base);
                    const float4 sa = *(const device float4*)(arow + base + 32u);
                    nv[0] = bfloat(n0 * ca[0] - p0 * sa[0]);
                    nv[1] = bfloat(n1 * ca[1] - p1 * sa[1]);
                    nv[2] = bfloat(n2 * ca[2] - p2 * sa[2]);
                    nv[3] = bfloat(n3 * ca[3] - p3 * sa[3]);
                } else {
                    const float4 sa = *(const device float4*)(arow + base);
                    const float4 ca = *(const device float4*)(arow + base - 32u);
                    nv[0] = bfloat(p0 * sa[0] + n0 * ca[0]);
                    nv[1] = bfloat(p1 * sa[1] + n1 * ca[1]);
                    nv[2] = bfloat(p2 * sa[2] + n2 * ca[2]);
                    nv[3] = bfloat(p3 * sa[3] + n3 * ca[3]);
                }
            }
        }

        *(device vec<bfloat, 4>*)(dst + base) = nv;
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // TURBONAX_QSA_QK_NORM_ROPE_256_CORE_QKH_HPP
