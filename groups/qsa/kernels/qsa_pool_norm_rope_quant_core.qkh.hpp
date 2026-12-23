// SPDX-License-Identifier: Apache-2.0
// Composable Metal 4.0 fused QSA key pool + RMSNorm + RoPE(64, scale=4) + INT8 quant core.
//
// Exact 0-ULP port of `src/attention/qsa.metal` (`QSA_KERNEL == 36`, `tnx_qsa_pool_norm_rope_quant`):
//   - Grid `(ceil(n_new / 4), 1, 1)`, TG `(128, 1, 1)` (4 simdgroups, 1 pooled block per simdgroup).
//   - Zero SMEM (`0 B`), zero barriers, zero stack allocas.
//   - Supports row-strided `full_k [1, n_new * 4, 128]` bf16 (`full_k_s1 >= 128`, unit inner stride).

#ifndef TURBONAX_QSA_POOL_NORM_ROPE_QUANT_CORE_QKH_HPP
#define TURBONAX_QSA_POOL_NORM_ROPE_QUANT_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct QsaPoolNormRopeQuantLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_full_k[(size_t)ctx.col_idx]);
    }
};

struct QsaPoolNormRopeQuantStore {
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

struct QsaPoolNormRopeQuantCore {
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
        static_assert(TNX_QSA_IDX_DIM == 128, "QsaPoolNormRopeQuantCore requires IDX_DIM == 128");
        static_assert(TNX_QSA_RATIO_SERVED == 4, "QsaPoolNormRopeQuantCore requires RATIO == 4");

        const qs_u32 n_new = p.qs__op_n_new;
        const qs_u32 blk = QS_BLOCK_IDX_X() * 4u + QS_HW_WARP_ID();
        if (blk >= n_new) return;

        const qs_u32 lane = QS_HW_LANE_ID();
        const size_t s1 = (size_t)p.qs__op_full_k_s1;
        const size_t row0 = (size_t)blk * 4ul;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;
#pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) {
            const device bfloat* rp = (const device bfloat*)b.qs__op_full_k + (row0 + (size_t)j) * s1;
            acc0 += float(rp[lane]);
            acc1 += float(rp[lane + 32u]);
            acc2 += float(rp[lane + 64u]);
            acc3 += float(rp[lane + 96u]);
        }

        float v0 = float(bfloat(acc0 * 0.25f));
        float v1 = float(bfloat(acc1 * 0.25f));
        float v2 = float(bfloat(acc2 * 0.25f));
        float v3 = float(bfloat(acc3 * 0.25f));

        const float eps = as_type<float>(p.qs__op_eps_bits);
        const float ss = simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
        const float inv_rms = metal::precise::rsqrt(ss * (1.0f / 128.0f) + eps);

        const device bfloat* knorm = (const device bfloat*)b.qs__op_knorm;
        v0 = float(bfloat((v0 * inv_rms) * float(knorm[lane])));
        v1 = float(bfloat((v1 * inv_rms) * float(knorm[lane + 32u])));
        v2 = float(bfloat((v2 * inv_rms) * float(knorm[lane + 64u])));
        v3 = float(bfloat((v3 * inv_rms) * float(knorm[lane + 96u])));

        if (p.qs__op_rope_dims == 64u) {
            const float rope_theta = as_type<float>(p.qs__op_rope_theta_bits);
            const float pos = float(p.qs__op_nb_cached + blk) * 4.0f;
            const float inv_freq = metal::precise::exp2((-float(2u * lane) / 64.0f) * metal::precise::log2(rope_theta));
            const float ang = pos * inv_freq;
            const float cs = metal::precise::cos(ang);
            const float sn = metal::precise::sin(ang);
            const float r0 = v0 * cs - v1 * sn;
            const float r1 = v0 * sn + v1 * cs;
            v0 = r0;
            v1 = r1;
        }

        const bfloat bv0 = bfloat(v0);
        const bfloat bv1 = bfloat(v1);
        const bfloat bv2 = bfloat(v2);
        const bfloat bv3 = bfloat(v3);

        const size_t out_base = (size_t)blk * 128ul;
        device bfloat* out_pool = (device bfloat*)b.qs__op_out_pool;
        out_pool[out_base + lane] = bv0;
        out_pool[out_base + lane + 32u] = bv1;
        out_pool[out_base + lane + 64u] = bv2;
        out_pool[out_base + lane + 96u] = bv3;

        const float fv0 = float(bv0);
        const float fv1 = float(bv1);
        const float fv2 = float(bv2);
        const float fv3 = float(bv3);
        float amax = metal::max(metal::max(metal::fabs(fv0), metal::fabs(fv1)),
                                metal::max(metal::fabs(fv2), metal::fabs(fv3)));
        amax = simd_max(amax);
        const float sc = metal::max(amax, 1e-20f) / 127.0f;
        b.qs__op_out_q[out_base + lane] = int8_t(metal::clamp(int(metal::rint(fv0 / sc)), -127, 127));
        b.qs__op_out_q[out_base + lane + 32u] = int8_t(metal::clamp(int(metal::rint(fv1 / sc)), -127, 127));
        b.qs__op_out_q[out_base + lane + 64u] = int8_t(metal::clamp(int(metal::rint(fv2 / sc)), -127, 127));
        b.qs__op_out_q[out_base + lane + 96u] = int8_t(metal::clamp(int(metal::rint(fv3 / sc)), -127, 127));
        if (lane == 0u) {
            b.qs__op_out_s[blk] = sc;
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // TURBONAX_QSA_POOL_NORM_ROPE_QUANT_CORE_QKH_HPP
