// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Attention Gate-Mul + H=256 FWHT Core (`QsaAttnGateMulRotCore`).
//
// Exact 0-ULP port of `tnx_attn_gate_mul_rot` (`L33`, `EPI_MODE == 2`, 6,658 served calls):
//   Reads untransposed SDPA output `attn_out [1, 16, M, 256]` bf16 and gate half of
//   `q_proj [M, Q_STRIDE]` bf16 (`Q_STRIDE=9856` joined or `8192` standalone),
//   writes H=256 SplitMix64+FWHT rotated activation `x_rot [M, 4096]` bf16.
//
// Zero SMEM, zero stack allocas.
// Grid: `(16, M, 1)` threadgroups, Threadgroup: `(32, 1, 1)`.
// Requires `qs_kernel.h` and `SIGN_LUT_HEADER` (`tnx_sign_mask8`) prepended at build time.

#ifndef TURBONAX_QSA_ATTN_GATE_MUL_ROT_CORE_QKH_HPP
#define TURBONAX_QSA_ATTN_GATE_MUL_ROT_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct QsaAttnGateMulRotLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_attn_out[(size_t)ctx.col_idx]);
    }
};

struct QsaAttnGateMulRotStore {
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

struct QsaAttnGateMulRotCore {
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
        const uint h = QS_BLOCK_IDX_X();
        const uint m = QS_BLOCK_IDX_Y();
        const uint m_rows = p.qs__op_m_rows;
        const uint q_stride = p.qs__op_q_stride;
        if (h >= 16u || m >= m_rows) return;

        const uint lane = QS_HW_LANE_ID();
        const uint k_local = lane * 8u;
        const size_t a_off = (size_t(h) * size_t(m_rows) + size_t(m)) * 256u + size_t(k_local);
        const size_t q_off = size_t(m) * size_t(q_stride) + size_t(h) * 512u + 256u + size_t(k_local);

        const device bfloat* attn_out = reinterpret_cast<const device bfloat*>(b.qs__op_attn_out);
        const device bfloat* q_proj = reinterpret_cast<const device bfloat*>(b.qs__op_q_proj);
        device bfloat* x_rot = reinterpret_cast<device bfloat*>(b.qs__op_x_rot);

        const vec<bfloat, 4> a0 = *reinterpret_cast<const device vec<bfloat, 4>*>(attn_out + a_off);
        const vec<bfloat, 4> a1 = *reinterpret_cast<const device vec<bfloat, 4>*>(attn_out + a_off + 4u);
        const vec<bfloat, 4> g0 = *reinterpret_cast<const device vec<bfloat, 4>*>(q_proj + q_off);
        const vec<bfloat, 4> g1 = *reinterpret_cast<const device vec<bfloat, 4>*>(q_proj + q_off + 4u);

        const size_t k_global = size_t(h) * 256u + size_t(k_local);
        const uint smask = tnx_sign_mask8(k_global);

        auto gate_sign = [&](bfloat av, bfloat gv, uint bit) __attribute__((always_inline)) -> float {
            const float sig = 1.0f / (1.0f + exp(-float(gv)));
            const float sgn = (((smask >> bit) & 1u) != 0u) ? -1.0f : 1.0f;
            return float(av) * sig * sgn;
        };

        float v0 = gate_sign(a0[0], g0[0], 0u);
        float v1 = gate_sign(a0[1], g0[1], 1u);
        float v2 = gate_sign(a0[2], g0[2], 2u);
        float v3 = gate_sign(a0[3], g0[3], 3u);
        float v4 = gate_sign(a1[0], g1[0], 4u);
        float v5 = gate_sign(a1[1], g1[1], 5u);
        float v6 = gate_sign(a1[2], g1[2], 6u);
        float v7 = gate_sign(a1[3], g1[3], 7u);

        {
            const float t0 = v0 + v1; const float t1 = v0 - v1;
            const float t2 = v2 + v3; const float t3 = v2 - v3;
            const float t4 = v4 + v5; const float t5 = v4 - v5;
            const float t6 = v6 + v7; const float t7 = v6 - v7;
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
            v4 = t4; v5 = t5; v6 = t6; v7 = t7;
        }
        {
            const float t0 = v0 + v2; const float t2 = v0 - v2;
            const float t1 = v1 + v3; const float t3 = v1 - v3;
            const float t4 = v4 + v6; const float t6 = v4 - v6;
            const float t5 = v5 + v7; const float t7 = v5 - v7;
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
            v4 = t4; v5 = t5; v6 = t6; v7 = t7;
        }
        {
            const float t0 = v0 + v4; const float t4 = v0 - v4;
            const float t1 = v1 + v5; const float t5 = v1 - v5;
            const float t2 = v2 + v6; const float t6 = v2 - v6;
            const float t3 = v3 + v7; const float t7 = v3 - v7;
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
            v4 = t4; v5 = t5; v6 = t6; v7 = t7;
        }
        auto shuf = [&](ushort lb) __attribute__((always_inline)) {
            const bool hi = (lane & uint(lb)) != 0u;
            const float o0 = simd_shuffle_xor(v0, lb); v0 = hi ? (o0 - v0) : (v0 + o0);
            const float o1 = simd_shuffle_xor(v1, lb); v1 = hi ? (o1 - v1) : (v1 + o1);
            const float o2 = simd_shuffle_xor(v2, lb); v2 = hi ? (o2 - v2) : (v2 + o2);
            const float o3 = simd_shuffle_xor(v3, lb); v3 = hi ? (o3 - v3) : (v3 + o3);
            const float o4 = simd_shuffle_xor(v4, lb); v4 = hi ? (o4 - v4) : (v4 + o4);
            const float o5 = simd_shuffle_xor(v5, lb); v5 = hi ? (o5 - v5) : (v5 + o5);
            const float o6 = simd_shuffle_xor(v6, lb); v6 = hi ? (o6 - v6) : (v6 + o6);
            const float o7 = simd_shuffle_xor(v7, lb); v7 = hi ? (o7 - v7) : (v7 + o7);
        };
        shuf(1u);
        shuf(2u);
        shuf(4u);
        shuf(8u);
        shuf(16u);

        const float inv_s256 = as_type<float>(0x3D800000u);
        v0 *= inv_s256; v1 *= inv_s256; v2 *= inv_s256; v3 *= inv_s256;
        v4 *= inv_s256; v5 *= inv_s256; v6 *= inv_s256; v7 *= inv_s256;

        const size_t out_off = size_t(m) * size_t(16u * 256u) + k_global;
        *reinterpret_cast<device vec<bfloat, 4>*>(x_rot + out_off) =
            vec<bfloat, 4>(bfloat(v0), bfloat(v1), bfloat(v2), bfloat(v3));
        *reinterpret_cast<device vec<bfloat, 4>*>(x_rot + out_off + 4u) =
            vec<bfloat, 4>(bfloat(v4), bfloat(v5), bfloat(v6), bfloat(v7));
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // TURBONAX_QSA_ATTN_GATE_MUL_ROT_CORE_QKH_HPP
