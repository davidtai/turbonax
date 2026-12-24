// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 DFlash2 Context KV Norm+RoPE Core (`L24`).
//
// Exact 0-ULP port of `msv_q4dflash2_kv_norm_rope` (`L24`, 8,977 calls):
//   `HKV=2, D=128, TRAD=0`, TG `(32, 1, 1)`, minimal Metal attributes, 5 buffers, 8 B params.
// Kept dedicated (rather than shared `HeadNormRopeCore`) because its ultra-thin `grid=(1, 1..3, 4)`
// (4-12 simdgroups, 6,745 calls) regressed ~0.95 us/call (~6 ms total) on M5 Ultra from the
// generic core's 6th buffer, 32 B params, full attributes, and runtime `pos_is_array` branch.
// Zero static SMEM, zero stack allocas.

#ifndef QS_DFLASH2_KV_NORM_ROPE_CORE_QKH_HPP
#define QS_DFLASH2_KV_NORM_ROPE_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

namespace qs_hooks {

struct Dflash2KvNormRopeLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_kv[(size_t)ctx.row_idx * 512u + (size_t)ctx.col_idx];
    }
};

struct Dflash2KvNormRopeStore {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_k_out[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct Dflash2KvNormRopeCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() { return 0u; }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        constexpr int HKV = 2;
        constexpr int D = 128;
        constexpr int HALF = D / 2;
        constexpr int TOTAL_DIM = 2 * HKV * D;

        const int lane = int(QS_HW_LANE_ID());
        const int t = int(QS_BLOCK_IDX_Y());
        const int gh = int(QS_BLOCK_IDX_Z());
        const int b_len = b.qs__op_pos_arr[1];
        if (t >= b_len || gh >= 2 * HKV) return;

        const device bfloat* kv = reinterpret_cast<const device bfloat*>(b.qs__op_kv);
        const device bfloat* in_row = kv + size_t(t) * size_t(TOTAL_DIM) + size_t(gh) * size_t(D);
        if (gh >= HKV) {
            const int vh = gh - HKV;
            device bfloat* dst = reinterpret_cast<device bfloat*>(b.qs__op_v_out) +
                (size_t(vh) * size_t(b_len) + size_t(t)) * size_t(D);
            for (int i = lane; i < D; i += 32) dst[i] = in_row[i];
            return;
        }
        const device bfloat* k_norm = reinterpret_cast<const device bfloat*>(b.qs__op_k_norm);
        device bfloat* dst = reinterpret_cast<device bfloat*>(b.qs__op_k_out) +
            (size_t(gh) * size_t(b_len) + size_t(t)) * size_t(D);
        float ss = 0.0f;
        for (int i = lane; i < D; i += 32) {
            const float v = float(in_row[i]);
            ss += v * v;
        }
        ss = simd_sum(ss);
        const float eps = as_type<float>(p.qs__op_eps_bits);
        const float log_theta = as_type<float>(p.qs__op_log_theta_bits);
        const float inv = rsqrt(ss / float(D) + eps);
        const int pos = b.qs__op_pos_arr[0] + t;

        for (int i = lane; i < HALF; i += 32) {
            const float a = float(in_row[i]) * inv * float(k_norm[i]);
            const float bv = float(in_row[i + HALF]) * inv * float(k_norm[i + HALF]);
            const float freq = exp(-log_theta * (2.0f * float(i) / float(D)));
            const float ang = float(pos) * freq;
            const float ca = cos(ang);
            const float sa = sin(ang);
            dst[i] = bfloat(a * ca - bv * sa);
            dst[i + HALF] = bfloat(bv * ca + a * sa);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_DFLASH2_KV_NORM_ROPE_CORE_QKH_HPP
