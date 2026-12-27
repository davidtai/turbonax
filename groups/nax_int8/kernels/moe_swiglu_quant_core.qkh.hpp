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

#ifndef TNX_SUPPORTED_INTER
#error "TNX_SUPPORTED_INTER must be defined by turbonax-fusion-gen"
#endif

static_assert((TNX_SUPPORTED_INTER % 256) == 0 && TNX_SUPPORTED_INTER == 512, "MoeSwigluQuantCore serves INTER == 512");

namespace qs_moe_swq_detail {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
static QS_DEVICE QS_FORCEINLINE void fwht256_scaled_f4(
    thread float4& v0, thread float4& v1, ushort lane
) {
    // bit = 1
    {
        const float4 t0 = float4(v0.x + v0.y, v0.x - v0.y, v0.z + v0.w, v0.z - v0.w);
        const float4 t1 = float4(v1.x + v1.y, v1.x - v1.y, v1.z + v1.w, v1.z - v1.w);
        v0 = t0;
        v1 = t1;
    }
    // bit = 2
    {
        const float4 t0 = float4(v0.x + v0.z, v0.y + v0.w, v0.x - v0.z, v0.y - v0.w);
        const float4 t1 = float4(v1.x + v1.z, v1.y + v1.w, v1.x - v1.z, v1.y - v1.w);
        v0 = t0;
        v1 = t1;
    }
    // bit = 4
    {
        const float4 p = v0;
        const float4 q = v1;
        v0 = p + q;
        v1 = p - q;
    }
    // bits 8, 16, 32, 64, 128 -> lane xor 1, 2, 4, 8, 16 (scalar-at-a-time keeps 1 float live)
    #pragma clang loop unroll(full)
    for (ushort lb = 1u; lb <= 16u; lb <<= 1u) {
        const bool hi = (lane & lb) != 0u;
        { const float o = metal::simd_shuffle_xor(v0.x, lb); v0.x = hi ? (o - v0.x) : (v0.x + o); }
        { const float o = metal::simd_shuffle_xor(v0.y, lb); v0.y = hi ? (o - v0.y) : (v0.y + o); }
        { const float o = metal::simd_shuffle_xor(v0.z, lb); v0.z = hi ? (o - v0.z) : (v0.z + o); }
        { const float o = metal::simd_shuffle_xor(v0.w, lb); v0.w = hi ? (o - v0.w) : (v0.w + o); }
        { const float o = metal::simd_shuffle_xor(v1.x, lb); v1.x = hi ? (o - v1.x) : (v1.x + o); }
        { const float o = metal::simd_shuffle_xor(v1.y, lb); v1.y = hi ? (o - v1.y) : (v1.y + o); }
        { const float o = metal::simd_shuffle_xor(v1.z, lb); v1.z = hi ? (o - v1.z) : (v1.z + o); }
        { const float o = metal::simd_shuffle_xor(v1.w, lb); v1.w = hi ? (o - v1.w) : (v1.w + o); }
    }
    const float inv_b = as_type<float>(0x3D800000u);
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
    static QS_DEVICE QS_FORCEINLINE uint4 load_y1_u4(QS_CONST_REF(Bindings) b, size_t off) {
        return *reinterpret_cast<const device uint4*>(reinterpret_cast<const device bfloat*>(b.qs__op_y1) + off);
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
    static QS_DEVICE QS_FORCEINLINE void store_q_u2(QS_CONST_REF(Bindings) b, size_t off, uint2 val) {
        *reinterpret_cast<device uint2*>(reinterpret_cast<device int8_t*>(b.qs__op_act_q) + off) = val;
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

        constexpr uint INTER = TNX_SUPPORTED_INTER;
        constexpr uint NSEG = INTER / 256u;
        constexpr float FLOOR_S = 1e-20f;
        const uint total_rows = p.qs__op_total_rows;
        const uint m = QS_BLOCK_IDX_X();
        if (m >= total_rows) return;

        const uint sgi = QS_HW_WARP_ID();
        if (sgi >= NSEG) return;
        const ushort lane = ushort(QS_HW_LANE_ID());
        const size_t in_row = size_t(m) * size_t(2u * INTER);
        const size_t out_row = size_t(m) * size_t(INTER);
        const uint k0 = sgi * 256u + uint(lane) * 8u;

        const uint4 g_u4 = LoaderT::load_y1_u4(b, in_row + size_t(k0));
        const uint4 u_u4 = LoaderT::load_y1_u4(b, in_row + size_t(INTER) + size_t(k0));
        const metal::vec<bfloat, 4> g0 = as_type<metal::vec<bfloat, 4>>(g_u4.xy);
        const metal::vec<bfloat, 4> g1 = as_type<metal::vec<bfloat, 4>>(g_u4.zw);
        const metal::vec<bfloat, 4> u0 = as_type<metal::vec<bfloat, 4>>(u_u4.xy);
        const metal::vec<bfloat, 4> u1 = as_type<metal::vec<bfloat, 4>>(u_u4.zw);
        const uint smask = tnx_sign_mask8(size_t(k0));

        float4 v0, v1;
        #pragma clang loop unroll(full)
        for (int r = 0; r < 4; ++r) {
            const float gv0 = float(g0[r]);
            const float sw0 = (gv0 / (1.0f + metal::exp(-gv0))) * float(u0[r]);
            v0[r] = (((smask >> uint(r)) & 1u) != 0u) ? -sw0 : sw0;

            const float gv1 = float(g1[r]);
            const float sw1 = (gv1 / (1.0f + metal::exp(-gv1))) * float(u1[r]);
            v1[r] = (((smask >> uint(4 + r)) & 1u) != 0u) ? -sw1 : sw1;
        }

        ::qs_moe_swq_detail::fwht256_scaled_f4(v0, v1, lane);

        const float4 am = metal::max(metal::abs(v0), metal::abs(v1));
        const float t = metal::max(metal::max(am.x, am.y), metal::max(am.z, am.w));
        const float a = metal::simd_max(t);
        const float sv = metal::max(metal::precise::divide(a, 127.0f), FLOOR_S);
        const float inv = metal::precise::divide(1.0f, sv);
        const float4 s0 = metal::clamp(metal::rint(v0 * inv), float4(-127.0f), float4(127.0f));
        const float4 s1 = metal::clamp(metal::rint(v1 * inv), float4(-127.0f), float4(127.0f));
        const char4 q0 = char4(char(s0.x), char(s0.y), char(s0.z), char(s0.w));
        const char4 q1 = char4(char(s1.x), char(s1.y), char(s1.z), char(s1.w));
        StoreT::store_q_u2(b, out_row + size_t(k0), uint2(as_type<uint>(q0), as_type<uint>(q1)));
        if (lane == 0u) {
            StoreT::store_s(b, size_t(sgi) * size_t(total_rows) + size_t(m), sv);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_MOE_SWIGLU_QUANT_CORE_QKH_HPP
