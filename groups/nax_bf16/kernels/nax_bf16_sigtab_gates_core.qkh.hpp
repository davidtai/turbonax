// SPDX-License-Identifier: Apache-2.0
// Composable 1D Elementwise Map Core (`ElemMap1DCore`) & Exact `sigtab[65536]` BF16
// Gate / SwiGLU Loader Hooks (`turbonax-nax-bf16`).
//
// Reproduces exact 2-step BF16 hardware rounding of `mlx-serve` `sigmoid_gate_mul`,
// `strided_sigmoid_gate_mul`, `swiglu`, and `swiglu_joined` using the 65,536-entry BF16
// sigmoid lookup table (0-ULP bit-exact across ALL 65,536 BF16 bit patterns including
// -0.0, +0.0, subnormals, +/-inf, and NaN bit patterns).
//
// Grid: (ceil(n_elems / 256), 1, 1), Threadgroup: (256, 1, 1) (8 simdgroups).

#ifndef QS_NAX_BF16_SIGTAB_GATES_CORE_QKH_HPP
#define QS_NAX_BF16_SIGTAB_GATES_CORE_QKH_HPP

namespace qs_hooks {

static QS_DEVICE QS_FORCEINLINE float qs_tnx_bf16_hw_to_f32(qs_bf16 v) {
#if defined(__METAL_VERSION__)
    return float(as_type<bfloat>(v.bits));
#else
    return qs_bf16_to_f32(v);
#endif
}

static QS_DEVICE QS_FORCEINLINE qs_bf16 qs_tnx_f32_to_bf16_hw(float v) {
#if defined(__METAL_VERSION__)
    qs_bf16 out;
    out.bits = as_type<ushort>(bfloat(v));
    return out;
#else
    return qs_f32_to_bf16_rne(v);
#endif
}

/// `x[i] * sigtab[gate[group_size == 1 ? i : i / group_size].bits]`
struct SigtabSigmoidGateMulBf16Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 i = ctx.col_idx;
        const qs_u32 grp = ctx.qs__op_group_size;
        const qs_u32 g_idx = (grp == 1u) ? i : (i / grp);
        const qs_bf16 gv = ctx.qs__op_gate[g_idx];
        const qs_bf16 sig = ctx.qs__op_sigtab[gv.bits];
        return qs_tnx_bf16_hw_to_f32(ctx.qs__op_x[i]) * qs_tnx_bf16_hw_to_f32(sig);
    }
};

/// 4D strided `[B, S, H, D]` `x * sigtab[gate.bits]` with 64-bit byte-safe index arithmetic.
struct SigtabStridedSigmoidGateMulBf16Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 i = ctx.col_idx;
        const qs_u32 D = ctx.qs__op_d_dim;
        const qs_u32 H = ctx.qs__op_h_dim;
        const qs_u32 S = ctx.qs__op_s_dim;
        const qs_u32 d = i % D;
        const qs_u32 q0 = i / D;
        const qs_u32 h = q0 % H;
        const qs_u32 q1 = q0 / H;
        const qs_u32 sq = q1 % S;
        const qs_u32 b = q1 / S;
        const qs_u64 x_off =
            (qs_u64)b * (qs_u64)ctx.qs__op_xs0 +
            (qs_u64)sq * (qs_u64)ctx.qs__op_xs1 +
            (qs_u64)h * (qs_u64)ctx.qs__op_xs2 +
            (qs_u64)d * (qs_u64)ctx.qs__op_xs3;
        const qs_u64 g_off =
            (qs_u64)b * (qs_u64)ctx.qs__op_gs0 +
            (qs_u64)sq * (qs_u64)ctx.qs__op_gs1 +
            (qs_u64)h * (qs_u64)ctx.qs__op_gs2 +
            (qs_u64)d * (qs_u64)ctx.qs__op_gs3;
        const qs_bf16 xv = ctx.qs__op_x[x_off];
        const qs_bf16 gv = ctx.qs__op_gate[g_off];
        const qs_bf16 sig = ctx.qs__op_sigtab[gv.bits];
        return qs_tnx_bf16_hw_to_f32(xv) * qs_tnx_bf16_hw_to_f32(sig);
    }
};

/// Exact 2-step BF16 SwiGLU: `act = bf16(gate[i] * sigtab[gate[i].bits]); out = bf16(act * up[i])`.
struct SigtabSwigluBf16Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 i = ctx.col_idx;
        const qs_bf16 g = ctx.qs__op_gate[i];
        const qs_bf16 sig = ctx.qs__op_sigtab[g.bits];
        const qs_bf16 act = qs_tnx_f32_to_bf16_hw(qs_tnx_bf16_hw_to_f32(g) * qs_tnx_bf16_hw_to_f32(sig));
        return qs_tnx_bf16_hw_to_f32(act) * qs_tnx_bf16_hw_to_f32(ctx.qs__op_up[i]);
    }
};

/// Exact 2-step BF16 joined SwiGLU on `[rows, 2*F]` (`gate = [:, 0..F)`, `up = [:, F..2F)`).
struct SigtabSwigluJoinedBf16Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 i = ctx.col_idx;
        const qs_u32 F = ctx.qs__op_f_dim;
        const qs_u32 r = i / F;
        const qs_u32 c = i - r * F;
        const qs_u64 row_base = (qs_u64)r * (qs_u64)(2u * F);
        const qs_bf16 g = ctx.qs__op_both[row_base + (qs_u64)c];
        const qs_bf16 sig = ctx.qs__op_sigtab[g.bits];
        const qs_bf16 act = qs_tnx_f32_to_bf16_hw(qs_tnx_bf16_hw_to_f32(g) * qs_tnx_bf16_hw_to_f32(sig));
        const qs_bf16 u = ctx.qs__op_both[row_base + (qs_u64)F + (qs_u64)c];
        return qs_tnx_bf16_hw_to_f32(act) * qs_tnx_bf16_hw_to_f32(u);
    }
};

/// Elementwise BF16 hardware-rounding store epilogue (`f32 -> bf16`).
struct ElemStoreBf16Hw {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_tnx_f32_to_bf16_hw(v);
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
    }
};

} // namespace qs_hooks

namespace qs_cores {

/// Generic composable 1D elementwise map core (`Binding::eval_in -> Binding::eval_store`).
/// Grid: `(ceilDiv(n_elems, 256), 1, 1)`, TG: `(256, 1, 1)`.
struct ElemMap1DCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        const qs_u32 tid = QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID();
        const qs_u32 i = qs_tgid3.x * 256u + tid;
        if (i >= p.qs__op_n_elems) return;

        typename Binding::Coord coord{};
        coord.col_idx = i;
        const float val = Binding::eval_in(b, p, coord);
        (void)Binding::eval_store(val, b, p, coord);
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_NAX_BF16_SIGTAB_GATES_CORE_QKH_HPP
