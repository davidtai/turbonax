// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 MoE Standalone SwiGLU + SplitMix64 + FWHT-256 + Block-256 INT8 Quant Core (`MoeSwigluQuantCore`, `L370`).
//
// Exact 0-ULP port of `src/w8a8/hint8_moe_fused.metal` (`FUSED_MOE_MODE == 3`,
// `hint8_moe_swiglu_quant`, `IN_T=bfloat16, INTER=512, H=256, B=256, INVB=0x3D800000, SWQ_4ROW=0, SWQ_FAST=0, SWQ_RPS=1`):
//   - Reads `Y1 [total_rows, 2 * INTER]` bf16 (`gate | up`)
//   - Applies exact `SiLU(g) * u`, SplitMix64 sign flip, 256-point FWHT (`* 0.0625f`), and
//     block-256 symmetric INT8 quantization (`sv = max(precise::divide(a, 127.0f), 1e-20f)`,
//     `inv = precise::divide(1.0f, sv)`, `clamp(rint(v * inv), -127, 127)`).
//   - Writes `ACT_Q [total_rows, INTER]` int8 and `ACT_S [INTER / 256, total_rows]` f32.
//
// Grid: `(total_rows, 1, 1)` threadgroups, Threadgroup: `(256, 1, 1)` (8 SGs/TG).
// Zero SMEM, zero stack allocas, `.mlx_safe`.

#ifndef QS_MOE_SWIGLU_QUANT_CORE_QKH_HPP
#define QS_MOE_SWIGLU_QUANT_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

namespace qs_moe_swq_detail {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
static QS_DEVICE QS_FORCEINLINE float splitmix_sign_f32(ulong k_idx) {
    ulong z = k_idx + 0x9E3779B97F4A7C15ul;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
    z = z ^ (z >> 31);
    return (z & 1ul) == 0ul ? 1.0f : -1.0f;
}

static QS_DEVICE QS_FORCEINLINE void fwht256_scaled_f4(
    thread float4& v0, thread float4& v1, ushort lane, float inv_b
) {
    // bit = 1
    {
        const float p0 = v0.x, q0 = v0.y; v0.x = p0 + q0; v0.y = p0 - q0;
        const float p1 = v0.z, q1 = v0.w; v0.z = p1 + q1; v0.w = p1 - q1;
        const float p2 = v1.x, q2 = v1.y; v1.x = p2 + q2; v1.y = p2 - q2;
        const float p3 = v1.z, q3 = v1.w; v1.z = p3 + q3; v1.w = p3 - q3;
    }
    // bit = 2
    {
        const float p0 = v0.x, q0 = v0.z; v0.x = p0 + q0; v0.z = p0 - q0;
        const float p1 = v0.y, q1 = v0.w; v0.y = p1 + q1; v0.w = p1 - q1;
        const float p2 = v1.x, q2 = v1.z; v1.x = p2 + q2; v1.z = p2 - q2;
        const float p3 = v1.y, q3 = v1.w; v1.y = p3 + q3; v1.w = p3 - q3;
    }
    // bit = 4
    {
        const float4 p = v0;
        const float4 q = v1;
        v0 = p + q;
        v1 = p - q;
    }
    // bits 8, 16, 32, 64, 128 -> lane xor 1, 2, 4, 8, 16
    #pragma clang loop unroll(full)
    for (ushort lb = 1u; lb <= 16u; lb <<= 1u) {
        const bool hi = (lane & lb) != 0u;
        const float4 o0 = float4(
            metal::simd_shuffle_xor(v0.x, lb),
            metal::simd_shuffle_xor(v0.y, lb),
            metal::simd_shuffle_xor(v0.z, lb),
            metal::simd_shuffle_xor(v0.w, lb));
        const float4 o1 = float4(
            metal::simd_shuffle_xor(v1.x, lb),
            metal::simd_shuffle_xor(v1.y, lb),
            metal::simd_shuffle_xor(v1.z, lb),
            metal::simd_shuffle_xor(v1.w, lb));
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
    }
    v0 *= inv_b;
    v1 *= inv_b;
}
#endif

} // namespace qs_moe_swq_detail

namespace qs_hooks {

struct MoeSwigluQuantBf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_y1[(size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_y1(QS_CONST_REF(Bindings) b, size_t idx) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_y1)[idx]);
    }
#endif
};

struct MoeSwigluQuantI8Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(qs_i8 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_act_q[(size_t)ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_q(QS_CONST_REF(Bindings) b, size_t idx, int8_t val) {
        reinterpret_cast<device int8_t*>(b.qs__op_act_q)[idx] = val;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_s(QS_CONST_REF(Bindings) b, size_t idx, float val) {
        reinterpret_cast<device float*>(b.qs__op_act_s)[idx] = val;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct MoeSwigluQuantCore {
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
        typedef typename Binding::in_t LoaderT;
        typedef typename Binding::store_t StoreT;

        constexpr int NSG = 8;
        constexpr float FLOOR_S = 1e-20f;
        const uint total_rows = p.qs__op_total_rows;
        const uint inter = p.qs__op_inter;
        const uint m = QS_BLOCK_IDX_X();
        if (m >= total_rows) return;

        const uint sgi = QS_HW_WARP_ID();
        const ushort lane = ushort(QS_HW_LANE_ID());
        const size_t in_row = size_t(m) * size_t(2u * inter);
        const size_t out_row = size_t(m) * size_t(inter);
        const int nseg = int(inter >> 8);
        const float inv_b = as_type<float>(p.qs__op_invb_bits);

        for (int seg = int(sgi); seg < nseg; seg += NSG) {
            const int k0 = seg * 256 + int(lane) * 8;
            float4 v0, v1;
            #pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
                const float g0 = LoaderT::load_y1(b, in_row + size_t(k0 + r));
                const float u0 = LoaderT::load_y1(b, in_row + size_t(inter) + size_t(k0 + r));
                const float sw0 = (g0 / (1.0f + metal::exp(-g0))) * u0;
                v0[r] = sw0 * ::qs_moe_swq_detail::splitmix_sign_f32(ulong(k0 + r));

                const float g1 = LoaderT::load_y1(b, in_row + size_t(k0 + 4 + r));
                const float u1 = LoaderT::load_y1(b, in_row + size_t(inter) + size_t(k0 + 4 + r));
                const float sw1 = (g1 / (1.0f + metal::exp(-g1))) * u1;
                v1[r] = sw1 * ::qs_moe_swq_detail::splitmix_sign_f32(ulong(k0 + 4 + r));
            }

            ::qs_moe_swq_detail::fwht256_scaled_f4(v0, v1, lane, inv_b);

            float t = metal::max(
                metal::max(metal::max(metal::abs(v0.x), metal::abs(v0.y)),
                           metal::max(metal::abs(v0.z), metal::abs(v0.w))),
                metal::max(metal::max(metal::abs(v1.x), metal::abs(v1.y)),
                           metal::max(metal::abs(v1.z), metal::abs(v1.w))));
            const float a = metal::simd_max(t);
            const float sv = metal::max(metal::precise::divide(a, 127.0f), FLOOR_S);
            const float inv = metal::precise::divide(1.0f, sv);
            #pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
                StoreT::store_q(b, out_row + size_t(k0 + r),
                                int8_t(metal::clamp(metal::rint(v0[r] * inv), -127.0f, 127.0f)));
                StoreT::store_q(b, out_row + size_t(k0 + 4 + r),
                                int8_t(metal::clamp(metal::rint(v1[r] * inv), -127.0f, 127.0f)));
            }
            if (lane == 0u) {
                StoreT::store_s(b, size_t(seg) * size_t(total_rows) + size_t(m), sv);
            }
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_MOE_SWIGLU_QUANT_CORE_QKH_HPP
