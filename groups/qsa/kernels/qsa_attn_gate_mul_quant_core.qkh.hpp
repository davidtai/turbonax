// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Prefill Attention Gate-Mul + FWHT-256 + INT8 Quant Core
// (`QsaAttnGateMulQuantPrefillCore`).
//
// Exact 0-ULP equivalence with verbatim `src/qwen4/epilogue.metal` (`EPI_MODE == 4`, `EPIQ_FAST == 0`,
// `ROWS_PER_SG == 1`, `H_COUNT == 16`, `AT = bfloat16`, `QT = bfloat16`):
//   - `L215`: `Q_STRIDE == 9856` (joined `qkvi [M, 9856] bf16`)
//   - `L729`: `Q_STRIDE == 8192` (unjoined `q_proj [M, 8192] bf16`)
// Reads untransposed SDPA output `attn_out [1, 16, M, 256] bf16` directly + gate half of `q_proj`,
// computes `attn * sigmoid(gate)` -> SplitMix64 sign flip -> scaled H=256 FWHT -> INT8 quant
// (`xq [M, 4096] int8`, `xs [16, M] float32`) ready directly for `o_proj` `dense_fold` (`2048 x 4096`).
//
// Composable 3-stage KGDAG slots (zero direct buffer accesses in core, reuses `Fwht256TransformHook`):
//   1. `Binding::in_t` mid      (`AttnGateMulLoader`): loads `attn_out` + `q_proj` gate and applies `sigmoid`
//   2. `Binding::in_t` epilogue (`Fwht256TransformHook` from `nax_int8/fwht256_row_core.qkh.hpp`)
//   3. `Binding::store_t`       (`AttnQuantI8Store`): writes `xq` (`char4` x 2) and `xs` (lane 0)
//
// Grid: `(16, ceilDiv(M, 8), 1)` threadgroups, Threadgroup: `(256, 1, 1)`.
// Zero threadgroup memory, zero barriers, zero stack allocas, `.mlx_safe`.

#ifndef QS_QSA_ATTN_GATE_MUL_QUANT_CORE_QKH_HPP
#define QS_QSA_ATTN_GATE_MUL_QUANT_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct AttnGateMulLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR uint kHCount = 16u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_attn_out[(size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_and_gate8(
        QS_CONST_REF(Bindings) b,
        uint h,
        uint m,
        uint m_rows,
        uint q_stride,
        uint k_local,
        thread float& v0,
        thread float& v1,
        thread float& v2,
        thread float& v3,
        thread float& v4,
        thread float& v5,
        thread float& v6,
        thread float& v7
    ) {
        const device bfloat* attn_out = reinterpret_cast<const device bfloat*>(b.qs__op_attn_out);
        const device bfloat* q_proj = reinterpret_cast<const device bfloat*>(b.qs__op_q_proj);
        const size_t a_off = ((size_t)h * (size_t)m_rows + (size_t)m) * 256ul + (size_t)k_local;
        const size_t q_off = (size_t)m * (size_t)q_stride + (size_t)h * 512ul + 256ul + (size_t)k_local;

        const bfloat4 a0 = *(const device bfloat4*)(attn_out + a_off);
        const bfloat4 a1 = *(const device bfloat4*)(attn_out + a_off + 4u);
        const bfloat4 g0 = *(const device bfloat4*)(q_proj + q_off);
        const bfloat4 g1 = *(const device bfloat4*)(q_proj + q_off + 4u);

        v0 = float(a0[0]) * metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-float(g0[0])));
        v1 = float(a0[1]) * metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-float(g0[1])));
        v2 = float(a0[2]) * metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-float(g0[2])));
        v3 = float(a0[3]) * metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-float(g0[3])));
        v4 = float(a1[0]) * metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-float(g1[0])));
        v5 = float(a1[1]) * metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-float(g1[1])));
        v6 = float(a1[2]) * metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-float(g1[2])));
        v7 = float(a1[3]) * metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-float(g1[3])));
    }
#endif
};

struct AttnQuantI8Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(qs_i8 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_xq[(size_t)ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_q8_and_scale(
        QS_CONST_REF(Bindings) b,
        uint h,
        uint m,
        uint m_rows,
        size_t k_global,
        uint lane,
        char4 q0,
        char4 q1,
        float sv
    ) {
        const size_t out_off = (size_t)m * 4096ul + k_global;
        *(device char4*)(b.qs__op_xq + out_off) = q0;
        *(device char4*)(b.qs__op_xq + out_off + 4u) = q1;
        if (lane == 0u) {
            b.qs__op_xs[(size_t)h * (size_t)m_rows + (size_t)m] = sv;
        }
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename T>
struct qs_attn_epi4_unwrap_in {
    typedef T loader_t;
    typedef ::qs_hooks::Fwht256TransformHook fwht_t;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_attn_epi4_unwrap_in<::QsChain<Pro, Mid, Epi>> {
    typedef Mid loader_t;
    typedef Epi fwht_t;
};

struct QsaAttnGateMulQuantPrefillCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename qs_attn_epi4_unwrap_in<typename Binding::in_t>::loader_t Loader;
        typedef typename qs_attn_epi4_unwrap_in<typename Binding::in_t>::fwht_t FwhtHook;
        typedef typename Binding::store_t Store;

        const uint m_rows = p.qs__op_m_rows;
        const uint q_stride = p.qs__op_q_stride;
        const uint sgid = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint h = qs_tgid3.x;
        const uint m = qs_tgid3.y * 8u + sgid;
        if (h >= Loader::kHCount || m >= m_rows) return;

        const uint k_local = lane * 8u;
        const size_t k_global = (size_t)h * 256ul + (size_t)k_local;

        float v0, v1, v2, v3, v4, v5, v6, v7;
        Loader::load_and_gate8(b, h, m, m_rows, q_stride, k_local, v0, v1, v2, v3, v4, v5, v6, v7);
        FwhtHook::template apply_sign_mask8<4096>(int(k_global), v0, v1, v2, v3, v4, v5, v6, v7);
        FwhtHook::fwht256_scaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);

        float amax = metal::fast::max(
            metal::fast::max(metal::fast::abs(v0), metal::fast::abs(v1)),
            metal::fast::max(metal::fast::abs(v2), metal::fast::abs(v3)));
        amax = metal::fast::max(
            amax,
            metal::fast::max(
                metal::fast::max(metal::fast::abs(v4), metal::fast::abs(v5)),
                metal::fast::max(metal::fast::abs(v6), metal::fast::abs(v7))));
        amax = metal::simd_max(amax);

        const float sv = metal::fast::max(metal::precise::divide(amax, 127.0f), 1e-20f);
        const float inv = metal::precise::divide(1.0f, sv);
        const char4 q0(
            char(metal::fast::clamp(metal::fast::rint(v0 * inv), -127.0f, 127.0f)),
            char(metal::fast::clamp(metal::fast::rint(v1 * inv), -127.0f, 127.0f)),
            char(metal::fast::clamp(metal::fast::rint(v2 * inv), -127.0f, 127.0f)),
            char(metal::fast::clamp(metal::fast::rint(v3 * inv), -127.0f, 127.0f)));
        const char4 q1(
            char(metal::fast::clamp(metal::fast::rint(v4 * inv), -127.0f, 127.0f)),
            char(metal::fast::clamp(metal::fast::rint(v5 * inv), -127.0f, 127.0f)),
            char(metal::fast::clamp(metal::fast::rint(v6 * inv), -127.0f, 127.0f)),
            char(metal::fast::clamp(metal::fast::rint(v7 * inv), -127.0f, 127.0f)));
        Store::store_q8_and_scale(b, h, m, m_rows, k_global, lane, q0, q1, sv);
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QSA_ATTN_GATE_MUL_QUANT_CORE_QKH_HPP
