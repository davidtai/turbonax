// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Deterministic Unbounded `DET_I32=2` (Q31.22) MoE Stage-2 Finalizer
// (`FUSED_MOE_MODE == 45`, `DET_I32_MODE == 2`) with swappable plain vs shared-expert sigmoid-gate store.
//
// Exact 0-ULP match with TurboNAX v1 (`25b193e:src/w8a8/hint8_moe_fused.metal` `FUSED_MOE_MODE == 45`):
//   - `MoeDetI32AccLoader` (`Binding::in_t`): vector-8 `int4` load from `y_acc` scaled by `2^-22`,
//     with lazy row-hoisted `y_ovf[0]` + `y_row_ovf[row >> 5]` bitmask check folding `y_hi * 32.0f`.
//   - `MoeDetI32PlainBf16Store` (`Binding::store_t`): vectorized `uint4` (`bfloat4 x 2`) store.
//   - `MoeDetI32SharedGateBf16Store` (`Binding::store_t`): fuses `sigmoid(gate[row]) * shared[off]`
//     via `simd_broadcast` + `metal::fma` before vectorized `uint4` store.
//
// Grid: `(ceilDiv(k_out / 8, 32), m_rows, 1)`, TG: `(32, 1, 1)`.

#ifndef QS_NAX_INT8_MOE_DET_I32_CORE_QKH_HPP
#define QS_NAX_INT8_MOE_DET_I32_CORE_QKH_HPP

namespace qs_hooks {

struct MoeDetI32AccLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_y_acc[ctx.col_idx];
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_vec8(
        QS_CONST_REF(Bindings) b,
        uint row,
        size_t off,
        thread float4& f0,
        thread float4& f1
    ) {
        constexpr float INV_Q22 = 2.384185791015625e-7f; // 2^-22
        const device int* y_acc = reinterpret_cast<const device int*>(b.qs__op_y_acc);
        const device int* y_hi = reinterpret_cast<const device int*>(b.qs__op_y_hi);
        const device uint* y_ovf = reinterpret_cast<const device uint*>(b.qs__op_y_ovf);
        const device uint* y_row_ovf = reinterpret_cast<const device uint*>(b.qs__op_y_row_ovf);

        const bool has_hi = (y_ovf[0] != 0u);
        const int4 a0 = *reinterpret_cast<const device int4*>(y_acc + off);
        const int4 a1 = *reinterpret_cast<const device int4*>(y_acc + off + 4u);
        f0 = float4(a0) * INV_Q22;
        f1 = float4(a1) * INV_Q22;

        if (has_hi && ((y_row_ovf[row >> 5u] & (1u << (row & 31u))) != 0u)) {
            const int4 h0 = *reinterpret_cast<const device int4*>(y_hi + off);
            const int4 h1 = *reinterpret_cast<const device int4*>(y_hi + off + 4u);
            f0 = metal::fma(float4(h0), float4(32.0f), f0);
            f1 = metal::fma(float4(h1), float4(32.0f), f1);
        }
    }
#endif
};

struct MoeDetI32PlainBf16Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
#if defined(__METAL_VERSION__)
        qs_bf16 out;
        out.bits = as_type<ushort>(bfloat(v));
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
#else
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
#endif
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_gate(QS_CONST_REF(Bindings), uint, uint) {
        return 0.0f;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void finish_and_store_vec8(
        QS_CONST_REF(Bindings) b,
        size_t off,
        float /*sg*/,
        float4 f0,
        float4 f1
    ) {
        device bfloat* y_out = reinterpret_cast<device bfloat*>(b.qs__op_y_out);
        *reinterpret_cast<device uint4*>(y_out + off) = uint4(
            as_type<uint2>(vec<bfloat, 4>(f0)),
            as_type<uint2>(vec<bfloat, 4>(f1))
        );
    }
#endif
};

struct MoeDetI32SharedGateBf16Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
#if defined(__METAL_VERSION__)
        qs_bf16 out;
        out.bits = as_type<ushort>(bfloat(v));
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
#else
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
#endif
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_gate(QS_CONST_REF(Bindings) b, uint row, uint lane) {
        const device bfloat* gate = reinterpret_cast<const device bfloat*>(b.qs__op_gate);
        const float sg_lane0 = (lane == 0u) ? (1.0f / (1.0f + metal::exp(-float(gate[row])))) : 0.0f;
        return simd_broadcast(sg_lane0, ushort(0));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void finish_and_store_vec8(
        QS_CONST_REF(Bindings) b,
        size_t off,
        float sg,
        float4 f0,
        float4 f1
    ) {
        const device bfloat* shared = reinterpret_cast<const device bfloat*>(b.qs__op_shared);
        device bfloat* y_out = reinterpret_cast<device bfloat*>(b.qs__op_y_out);
        const uint4 su = *reinterpret_cast<const device uint4*>(shared + off);
        f0 = metal::fma(float4(as_type<vec<bfloat, 4>>(su.xy)), float4(sg), f0);
        f1 = metal::fma(float4(as_type<vec<bfloat, 4>>(su.zw)), float4(sg), f1);
        *reinterpret_cast<device uint4*>(y_out + off) = uint4(
            as_type<uint2>(vec<bfloat, 4>(f0)),
            as_type<uint2>(vec<bfloat, 4>(f1))
        );
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

/// Composable Deterministic `DET_I32=2` MoE Stage-2 Finalizer Core (`VEC_W=8`).
/// Grid: `(ceilDiv(k_out / 8, 32), m_rows, 1)`, TG: `(32, 1, 1)`.
struct MoeDetI32FinalizeCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        const uint m_rows = p.qs__op_m_rows;
        const uint k_out = p.qs__op_k_out;
        const uint lane = QS_HW_LANE_ID();
        const uint c_idx = qs_tgid3.x * 32u + lane;
        const uint row = qs_tgid3.y;
        if (row >= m_rows) return;

        // Must execute uniformly across all 32 lanes in simdgroup for `simd_broadcast`!
        const float sg = Store::load_gate(b, row, lane);
        if (c_idx * 8u >= k_out) return;

        const size_t off = size_t(row) * size_t(k_out) + size_t(c_idx) * 8u;
        float4 f0 = float4(0.0f);
        float4 f1 = float4(0.0f);
        Loader::load_vec8(b, row, off, f0, f1);
        Store::finish_and_store_vec8(b, off, sg, f0, f1);
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_NAX_INT8_MOE_DET_I32_CORE_QKH_HPP
