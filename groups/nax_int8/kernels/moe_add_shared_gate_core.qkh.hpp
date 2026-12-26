// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 MoE Stage-2 Cast + Shared Sigmoid Gate + Residual Add Core (`MoeAddSharedGateCore`, `L366`).
//
// Exact 0-ULP port of `src/w8a8/hint8_moe_fused.metal` (`FUSED_MOE_MODE == 14`,
// `hint8_moe_add_shared_gate`, `T=bfloat16, RT_T=float32, SH_T=bfloat16, K_DIM=2048, VEC_W=8`):
//   `OUT[row, col] = bfloat(fma(float(SHARED[row, col]), sigmoid(float(GATE[row])), float(ROUTED[row, col])))`
//
// Grid: `(ceil((k_dim / 8) / tg_x), m_rows, 1)` threadgroups, Threadgroup: `(min(256, k_dim / 8), 1, 1)`.
// Zero SMEM, zero stack allocas, `.mlx_safe`.

#ifndef QS_MOE_ADD_SHARED_GATE_CORE_QKH_HPP
#define QS_MOE_ADD_SHARED_GATE_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

#ifndef TNX_SUPPORTED_K_OUT
#error "TNX_SUPPORTED_K_OUT must be defined by turbonax-fusion-gen"
#endif

static_assert((TNX_SUPPORTED_K_OUT & 7) == 0 && TNX_SUPPORTED_K_OUT == 2048, "MoeAddSharedGateCore serves K_DIM == 2048");

namespace qs_hooks {

struct MoeAddSharedGateF32Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_routed[(size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_gate(QS_CONST_REF(Bindings) b, uint row) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_gate)[row]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_vec8(
        QS_CONST_REF(Bindings) b,
        size_t base,
        thread float4& r0,
        thread float4& r1,
        thread float4& s0,
        thread float4& s1
    ) {
        const device float* routed = reinterpret_cast<const device float*>(b.qs__op_routed);
        const device bfloat* shared = reinterpret_cast<const device bfloat*>(b.qs__op_shared);
        r0 = *reinterpret_cast<const device float4*>(routed + base);
        r1 = *reinterpret_cast<const device float4*>(routed + base + 4u);
        const uint4 su = *reinterpret_cast<const device uint4*>(shared + base);
        s0 = float4(as_type<metal::vec<bfloat, 4>>(su.xy));
        s1 = float4(as_type<metal::vec<bfloat, 4>>(su.zw));
    }
#endif
};

struct MoeAddSharedGateBf16Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 r = qs_f32_to_bf16(v);
        ctx.qs__op_out[(size_t)ctx.col_idx] = r;
        return r;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_vec8(
        QS_CONST_REF(Bindings) b, size_t base, float4 y0, float4 y1
    ) {
        device bfloat* out = reinterpret_cast<device bfloat*>(b.qs__op_out);
        const metal::vec<bfloat, 4> b0 = metal::vec<bfloat, 4>(y0);
        const metal::vec<bfloat, 4> b1 = metal::vec<bfloat, 4>(y1);
        *reinterpret_cast<device uint4*>(out + base) = uint4(as_type<uint2>(b0), as_type<uint2>(b1));
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct MoeAddSharedGateCore {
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
        constexpr uint K_DIM = TNX_SUPPORTED_K_OUT;

        const uint c_idx = QS_BLOCK_IDX_X() * 256u + (QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID());
        const uint row = QS_BLOCK_IDX_Y();
        if (row >= p.qs__op_m_rows) return;

        const float sg_lane0 = (QS_HW_LANE_ID() == 0u)
            ? (1.0f / (1.0f + metal::exp(-LoaderT::load_gate(b, row))))
            : 0.0f;
        const float sg = metal::simd_broadcast(sg_lane0, ushort(0));
        if (c_idx * 8u >= K_DIM) return;

        const size_t base = size_t(row) * size_t(K_DIM) + size_t(c_idx) * 8ul;
        float4 r0, r1, s0, s1;
        LoaderT::load_vec8(b, base, r0, r1, s0, s1);
        StoreT::store_vec8(
            b,
            base,
            metal::fma(s0, float4(sg), r0),
            metal::fma(s1, float4(sg), r1));
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_MOE_ADD_SHARED_GATE_CORE_QKH_HPP
