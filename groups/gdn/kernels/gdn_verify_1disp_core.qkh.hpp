// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Single-Dispatch Read-Only GDN Verify Core (`GdnVerify1DispCore`).
//
// Exact 0-ULP port of:
//   - Linear (`LINEAR == 1, STATE_OUT == 2`, `tnx_gdn_verify_1disp_fused_ab_final`):
//     `TL in {2..8}` (`L107`, `L59`, `L37`, `L70`, `L88`, `L108`, `L98`).
//   - Branching-tree (`LINEAR == 0, STATE_OUT == 0`, `tnx_gdn_verify_1disp_fused_ab`):
//     `TL in {3..8}` (`L87`, `L85`, `L94`, `L114`, `L135`, `L202`), reading `parents[6 * TL]`.
// Both modes use `EPI_MODE == 11`, `FUSE_AB == 1`, `OUT_I8 == 0`, `LAZY_COMMIT == 0`, `N_K_SG = (TL<=4 ? 8 : 4)`:
//   fused a/b dot-product from (x_in, w_ab) + conv1d(k=4) + SiLU + Q/K L2-RMSNorm
//   + a/b softplus/exp/sigmoid + state recurrence
//   + per-head RMSNorm(128) * norm_w * sigmoid(z) + SplitMix64 + H=256 FWHT -> x_rot [TL, 4096],
//   read-only replay prework (pk, pv, pg, conv_in), and (linear only) full-accept (conv_out, state_out).
//
// Live `conv_state` and `state_in` are strictly read-only. Zero user stack allocas.
// Grid: `(1, HV / 2, B)` = `(1, 16, B)` threadgroups, Threadgroup: `(32, 32, 1)` (32 SGs/TG).
// Requires `qs_kernel.h` and `SIGN_LUT_HEADER` (`tnx_sign_mask8`) prepended at build time.

#ifndef QS_GDN_VERIFY_1DISP_CORE_QKH_HPP
#define QS_GDN_VERIFY_1DISP_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#if !defined(TNX_GDN_HK) || !defined(TNX_GDN_HV) || !defined(TNX_GDN_DK) || !defined(TNX_GDN_DV) || !defined(TNX_GDN_CONV_DIM) || !defined(TNX_GDN_CONV_TAPS) || !defined(TNX_GDN_CONV_STATE_ROWS) || !defined(TNX_GDN_DECODE_1DISP_ROW_SMEM_BYTES) || !defined(TNX_GDN_VERIFY_AB_SMEM_BYTES)
#error "TNX_GDN_* constants must be defined by turbonax-fusion-gen from groups/gdn/src/graphs.zig"
#endif

static_assert(TNX_GDN_HK == 16 && TNX_GDN_HV == 32 && TNX_GDN_DK == 128 && TNX_GDN_DV == 128, "GdnVerify1DispCore requires HK=16, HV=32, DK=128, DV=128");
static_assert(TNX_GDN_CONV_DIM == 8192 && TNX_GDN_CONV_TAPS == 4 && TNX_GDN_CONV_STATE_ROWS == 3, "GdnVerify1DispCore requires C=8192, CONV_TAPS=4, CONV_STATE_ROWS=3");
static_assert(TNX_GDN_DECODE_1DISP_ROW_SMEM_BYTES == 1040u && TNX_GDN_VERIFY_AB_SMEM_BYTES == 512u, "GdnVerify1DispCore SMEM constants mismatch");

namespace qs_hooks {

template <int kTlVal, bool kIsTreeVal = false>
struct GdnVerify1DispLoader {
    static_assert(kTlVal >= 2 && kTlVal <= 8, "GdnVerify1DispLoader specializes kTl in 2..8");
    static_assert(!kIsTreeVal || kTlVal >= 3, "GdnVerify1DispLoader tree mode requires kTl in 3..8");
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kHk = TNX_GDN_HK;
    QS_STATIC_CONSTEXPR int kHv = TNX_GDN_HV;
    QS_STATIC_CONSTEXPR int kConvDim = TNX_GDN_CONV_DIM;
    QS_STATIC_CONSTEXPR int kTl = kTlVal;
    QS_STATIC_CONSTEXPR bool kIsTree = kIsTreeVal;
    QS_STATIC_CONSTEXPR int kNKSg = (kTlVal <= 4) ? 8 : 4;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_qkv[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx]);
    }
};

struct GdnVerify1DispBf16Tl2Loader { typedef GdnVerify1DispLoader<2, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct GdnVerify1DispBf16Tl3Loader { typedef GdnVerify1DispLoader<3, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct GdnVerify1DispBf16Tl4Loader { typedef GdnVerify1DispLoader<4, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct GdnVerify1DispBf16Tl5Loader { typedef GdnVerify1DispLoader<5, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct GdnVerify1DispBf16Tl6Loader { typedef GdnVerify1DispLoader<6, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct GdnVerify1DispBf16Tl7Loader { typedef GdnVerify1DispLoader<7, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct GdnVerify1DispBf16Tl8Loader { typedef GdnVerify1DispLoader<8, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };

struct GdnVerify1DispTreeBf16Tl3Loader { typedef GdnVerify1DispLoader<3, true> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct GdnVerify1DispTreeBf16Tl4Loader { typedef GdnVerify1DispLoader<4, true> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct GdnVerify1DispTreeBf16Tl5Loader { typedef GdnVerify1DispLoader<5, true> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct GdnVerify1DispTreeBf16Tl6Loader { typedef GdnVerify1DispLoader<6, true> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct GdnVerify1DispTreeBf16Tl7Loader { typedef GdnVerify1DispLoader<7, true> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct GdnVerify1DispTreeBf16Tl8Loader { typedef GdnVerify1DispLoader<8, true> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };

struct GdnVerify1DispBf16Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_x_rot[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx] = out;
        return out;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct GdnVerify1DispCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        typedef typename Binding::in_t::Impl InLoader;
        return qs_u32(InLoader::kTl) * TNX_GDN_DECODE_1DISP_ROW_SMEM_BYTES + TNX_GDN_VERIFY_AB_SMEM_BYTES;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) qs__tg_smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        typedef typename Binding::in_t::Impl InLoader;

        constexpr int HK = InLoader::kHk; // 16
        constexpr int HV = InLoader::kHv; // 32
        constexpr int GRP = HV / HK; // 2
        constexpr int TL = InLoader::kTl; // 2..8
        constexpr bool IS_TREE = InLoader::kIsTree;
        constexpr int N_K_SG = InLoader::kNKSg; // 8 (TL<=4) or 4 (TL=5..8)
        constexpr int JOBS_PER_T = 4;
        constexpr uint C_DIM = TNX_GDN_CONV_DIM; // 8192

        const uint lane = QS_HW_LANE_ID();
        const uint sgid = QS_HW_WARP_ID();
        const int blk = (int)QS_BLOCK_IDX_Y();
        const uint b_idx = QS_BLOCK_IDX_Z();

        const uint qs_stride = p.qs__op_qs_stride;
        const uint k_dim = p.qs__op_k_dim;
        const uint z_off = p.qs__op_z_off;
        const uint z_stride = p.qs__op_z_stride;
        const float eps = as_type<float>(p.qs__op_eps_bits);

        const uint hv0 = uint(blk) * 2u;
        const uint h_local = sgid >> 4;
        const uint hv_idx = hv0 + h_local;
        const uint dv_base = (sgid & 15u) * 8u;

        struct Verify1DispSmem {
            bfloat q_smem[TL][128];
            bfloat k_smem[TL][128];
            bfloat v_smem[TL][256];
            float g_smem[TL][2];
            float b_smem[TL][2];
            float red_ab[32][4];
        };
        static_assert(
            sizeof(Verify1DispSmem) == qs_u32(TL) * TNX_GDN_DECODE_1DISP_ROW_SMEM_BYTES + TNX_GDN_VERIFY_AB_SMEM_BYTES,
            "Verify1DispSmem must match TL * ROW_SMEM_BYTES + AB_SMEM_BYTES"
        );
        threadgroup Verify1DispSmem& smem = *reinterpret_cast<threadgroup Verify1DispSmem*>(qs__tg_smem);

        const device bfloat* qkv_b = reinterpret_cast<const device bfloat*>(b.qs__op_qkv) +
            size_t(b_idx) * size_t(TL) * size_t(qs_stride);
        const device bfloat* x_in_b = reinterpret_cast<const device bfloat*>(b.qs__op_x_in) +
            size_t(b_idx) * size_t(TL) * size_t(k_dim);
        const device bfloat* w_ab = reinterpret_cast<const device bfloat*>(b.qs__op_w_ab);
        const device bfloat* conv_state_b = reinterpret_cast<const device bfloat*>(b.qs__op_conv_state) +
            size_t(b_idx) * size_t(3) * size_t(C_DIM);
        const device bfloat* state_in_b = reinterpret_cast<const device bfloat*>(b.qs__op_state_in) +
            size_t(b_idx) * size_t(HV) * 128u * 128u;
        const device bfloat* conv_w = reinterpret_cast<const device bfloat*>(b.qs__op_conv_w);
        const device bfloat* a_log = reinterpret_cast<const device bfloat*>(b.qs__op_a_log);
        const device bfloat* dt_bias = reinterpret_cast<const device bfloat*>(b.qs__op_dt_bias);
        const bfloat q_scale = reinterpret_cast<const device bfloat*>(b.qs__op_q_scale)[0];
        const bfloat k_scale = reinterpret_cast<const device bfloat*>(b.qs__op_k_scale)[0];
        const device bfloat* z_buf_b = reinterpret_cast<const device bfloat*>(b.qs__op_z_buf) +
            size_t(b_idx) * size_t(TL) * size_t(z_stride);
        const device bfloat* norm_w = reinterpret_cast<const device bfloat*>(b.qs__op_norm_w);

        device bfloat* x_rot_b = reinterpret_cast<device bfloat*>(b.qs__op_x_rot) +
            size_t(b_idx) * size_t(TL) * size_t(HV * 128);
        device float* pk_b = b.qs__op_pk + size_t(b_idx) * size_t(TL) * size_t(HK * 128);
        device float* pv_b = b.qs__op_pv + size_t(b_idx) * size_t(TL) * size_t(HV * 128);
        device float* pg_b = b.qs__op_pg + size_t(b_idx) * size_t(TL) * size_t(HV * 2);
        device bfloat* conv_in_b = reinterpret_cast<device bfloat*>(b.qs__op_conv_in) +
            size_t(b_idx) * size_t(3 + TL) * size_t(C_DIM);

        // Stage 0: Fused A/B dot product from (x_in, w_ab) across TL * 8 SGs (matches EPI_MODE 11 FUSE_AB=1).
        if (sgid < uint(TL * N_K_SG)) {
            const uint sg_t = sgid / uint(N_K_SG);
            const uint k_sg = sgid % uint(N_K_SG);
            float acc_a0 = 0.0f;
            float acc_b0 = 0.0f;
            float acc_a1 = 0.0f;
            float acc_b1 = 0.0f;
            const device bfloat* xr = x_in_b + size_t(sg_t) * size_t(k_dim);
            const size_t w_str = size_t(2 * HV);
            for (uint k = (k_sg * 32u + lane) * 8u; k < k_dim; k += uint(N_K_SG) * 256u) {
                const uint4 xu = *reinterpret_cast<const device uint4*>(xr + k);
                const vec<bfloat, 4> x0 = as_type<vec<bfloat, 4>>(xu.xy);
                const vec<bfloat, 4> x1 = as_type<vec<bfloat, 4>>(xu.zw);
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; ++r) {
                    const float xv0 = float(x0[r]);
                    const size_t wr0 = size_t(k + uint(r)) * w_str;
                    const vec<bfloat, 2> wa = *reinterpret_cast<const device vec<bfloat, 2>*>(w_ab + wr0 + size_t(hv0));
                    const vec<bfloat, 2> wb = *reinterpret_cast<const device vec<bfloat, 2>*>(w_ab + wr0 + size_t(HV) + size_t(hv0));
                    acc_a0 = fma(xv0, float(wa[0]), acc_a0);
                    acc_a1 = fma(xv0, float(wa[1]), acc_a1);
                    acc_b0 = fma(xv0, float(wb[0]), acc_b0);
                    acc_b1 = fma(xv0, float(wb[1]), acc_b1);
                }
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; ++r) {
                    const float xv1 = float(x1[r]);
                    const size_t wr1 = size_t(k + 4u + uint(r)) * w_str;
                    const vec<bfloat, 2> wa = *reinterpret_cast<const device vec<bfloat, 2>*>(w_ab + wr1 + size_t(hv0));
                    const vec<bfloat, 2> wb = *reinterpret_cast<const device vec<bfloat, 2>*>(w_ab + wr1 + size_t(HV) + size_t(hv0));
                    acc_a0 = fma(xv1, float(wa[0]), acc_a0);
                    acc_a1 = fma(xv1, float(wa[1]), acc_a1);
                    acc_b0 = fma(xv1, float(wb[0]), acc_b0);
                    acc_b1 = fma(xv1, float(wb[1]), acc_b1);
                }
            }
            const float sa0 = simd_sum(acc_a0);
            const float sb0 = simd_sum(acc_b0);
            const float sa1 = simd_sum(acc_a1);
            const float sb1 = simd_sum(acc_b1);
            if (lane == 0u) {
                smem.red_ab[sgid][0] = sa0;
                smem.red_ab[sgid][1] = sb0;
                smem.red_ab[sgid][2] = sa1;
                smem.red_ab[sgid][3] = sb1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage 1: Conv1d(k=4) + SiLU + Q/K RMSNorm + replay prework (conv_in, pk, pv) + final conv_out.
        if (sgid < uint(TL * JOBS_PER_T)) {
            const int t = int(sgid) / JOBS_PER_T;
            const int jc = int(sgid) % JOBS_PER_T;
            const int comp = (jc < 2) ? jc : 2;
            const uint slot = (jc < 2) ? 0u : uint(jc - 2);
            const uint h_head = (jc < 2) ? (hv0 / uint(GRP)) : (hv0 + slot);
            const bool write_hk = (jc < 2); // GRP == 2 => (blk % 1) == 0 always true
            const uint cb = (comp == 0)
                ? (h_head * 128u)
                : ((comp == 1) ? (uint(HK * 128) + h_head * 128u) : (uint(2 * HK * 128) + h_head * 128u));
            const uint ch_base = cb + lane * 4u;

            auto load_tap = [&](int w_row) __attribute__((always_inline)) -> vec<bfloat, 4> {
                return (w_row < 3)
                    ? *reinterpret_cast<const device vec<bfloat, 4>*>(conv_state_b + size_t(w_row) * size_t(C_DIM) + ch_base)
                    : *reinterpret_cast<const device vec<bfloat, 4>*>(qkv_b + size_t(w_row - 3) * size_t(qs_stride) + ch_base);
            };
            vec<bfloat, 4> tap0, tap1, tap2, tap3;
            if constexpr (IS_TREE) {
                tap0 = load_tap(b.qs__op_parents[TL + t * 4 + 0]);
                tap1 = load_tap(b.qs__op_parents[TL + t * 4 + 1]);
                tap2 = load_tap(b.qs__op_parents[TL + t * 4 + 2]);
                tap3 = load_tap(b.qs__op_parents[TL + t * 4 + 3]);
            } else {
                tap0 = load_tap(t + 0);
                tap1 = load_tap(t + 1);
                tap2 = load_tap(t + 2);
                tap3 = load_tap(t + 3);
            }
            const vec<bfloat, 4> cur_qkv = *reinterpret_cast<const device vec<bfloat, 4>*>(
                qkv_b + size_t(t) * size_t(qs_stride) + ch_base);

            if constexpr (!IS_TREE) {
                device bfloat* conv_out_b = reinterpret_cast<device bfloat*>(b.qs__op_conv_out) +
                    size_t(b_idx) * size_t(3) * size_t(C_DIM);
                if (t == 0 && (comp == 2 || write_hk)) {
                    *reinterpret_cast<device vec<bfloat, 4>*>(conv_out_b + size_t(0) * size_t(C_DIM) + ch_base) = load_tap(TL + 0);
                    *reinterpret_cast<device vec<bfloat, 4>*>(conv_out_b + size_t(1) * size_t(C_DIM) + ch_base) = load_tap(TL + 1);
                    *reinterpret_cast<device vec<bfloat, 4>*>(conv_out_b + size_t(2) * size_t(C_DIM) + ch_base) = load_tap(TL + 2);
                }
            }
            if (comp == 2 || write_hk) {
                *reinterpret_cast<device vec<bfloat, 4>*>(conv_in_b + size_t(3 + t) * size_t(C_DIM) + ch_base) = cur_qkv;
                for (int r = t; r < 3; r += TL) {
                    *reinterpret_cast<device vec<bfloat, 4>*>(conv_in_b + size_t(r) * size_t(C_DIM) + ch_base) =
                        *reinterpret_cast<const device vec<bfloat, 4>*>(conv_state_b + size_t(r) * size_t(C_DIM) + ch_base);
                }
            }

            float sumsq = 0.0f;
            auto conv_silu_lane = [&](uint i) __attribute__((always_inline)) -> bfloat {
                const vec<bfloat, 4> cw = *reinterpret_cast<const device vec<bfloat, 4>*>(conv_w + size_t(ch_base + i) * 4u);
                float acc = 0.0f;
                acc += float(tap0[i]) * float(cw[0]);
                acc += float(tap1[i]) * float(cw[1]);
                acc += float(tap2[i]) * float(cw[2]);
                acc += float(tap3[i]) * float(cw[3]);
                const bfloat conv = bfloat(acc);
                const bfloat ac = bfloat(fabs(float(conv)));
                const bfloat sy = bfloat(1) / (bfloat(1) + bfloat(exp(float(ac))));
                const bfloat sig = (conv < bfloat(0)) ? sy : (bfloat(1) - sy);
                const bfloat act_v = conv * sig;
                const float vf = float(act_v);
                sumsq += vf * vf;
                return act_v;
            };
            const bfloat act0 = conv_silu_lane(0u);
            const bfloat act1 = conv_silu_lane(1u);
            const bfloat act2 = conv_silu_lane(2u);
            const bfloat act3 = conv_silu_lane(3u);

            if (comp < 2) {
                sumsq = simd_sum(sumsq);
                const float inv = precise::rsqrt(sumsq / 128.0f + 1e-6f);
                const bfloat scale = (comp == 0) ? q_scale : k_scale;
                const vec<bfloat, 4> qkv_v = vec<bfloat, 4>(
                    scale * bfloat(1) * bfloat(float(act0) * inv),
                    scale * bfloat(1) * bfloat(float(act1) * inv),
                    scale * bfloat(1) * bfloat(float(act2) * inv),
                    scale * bfloat(1) * bfloat(float(act3) * inv));
                threadgroup bfloat* sm = (comp == 0) ? smem.q_smem[t] : smem.k_smem[t];
                *reinterpret_cast<threadgroup vec<bfloat, 4>*>(sm + lane * 4u) = qkv_v;
                if (comp == 1 && write_hk) {
                    *reinterpret_cast<device float4*>(pk_b + (size_t(t) * size_t(HK) + h_head) * 128u + lane * 4u) =
                        float4(float(qkv_v[0]), float(qkv_v[1]), float(qkv_v[2]), float(qkv_v[3]));
                }
            } else {
                threadgroup bfloat* vm = smem.v_smem[t] + size_t(slot) * 128u;
                *reinterpret_cast<threadgroup vec<bfloat, 4>*>(vm + lane * 4u) = vec<bfloat, 4>(act0, act1, act2, act3);
                *reinterpret_cast<device float4*>(pv_b + (size_t(t) * size_t(HV) + h_head) * 128u + lane * 4u) =
                    float4(float(act0), float(act1), float(act2), float(act3));
            }
        }

        // Stage 2: A/B reduction -> decay g & beta + replay pg_b write.
        if (lane == 0u && sgid < uint(2 * TL)) {
            const int t_ab = int(sgid >> 1);
            const uint h_loc = sgid & 1u;
            const uint h_ab = hv0 + h_loc;
            float tot_a = 0.0f;
            float tot_b = 0.0f;
#pragma clang loop unroll(full)
            for (int ks = 0; ks < N_K_SG; ++ks) {
                tot_a += smem.red_ab[t_ab * N_K_SG + ks][h_loc * 2u];
                tot_b += smem.red_ab[t_ab * N_K_SG + ks][h_loc * 2u + 1u];
            }
            const bfloat av = bfloat(tot_a);
            const bfloat bv = bfloat(tot_b);
            const float ea = precise::exp(float(a_log[h_ab]));
            const bfloat abv = bfloat(fabs(float(bv)));
            const bfloat by = bfloat(1) / (bfloat(1) + bfloat(exp(float(abv))));
            const bfloat bsig = (bv < bfloat(0)) ? by : (bfloat(1) - by);
            const float apd = float(av) + float(dt_bias[h_ab]);
            float sp;
            if (apd > 20.0f) {
                sp = apd;
            } else {
                const float ex = precise::exp(apd);
                const float xp1 = 1.0f + ex;
                if (xp1 == 1.0f) {
                    sp = ex;
                } else {
                    sp = ex * (log(xp1) / (xp1 - 1.0f));
                }
            }
            const float gf = precise::exp(-(ea * sp));
            const float bf = float(bsig);
            smem.g_smem[t_ab][h_loc] = gf;
            smem.b_smem[t_ab][h_loc] = bf;
            pg_b[(size_t(t_ab) * size_t(HV) + h_ab) * 2u] = gf;
            pg_b[(size_t(t_ab) * size_t(HV) + h_ab) * 2u + 1u] = bf;
        }

        // Stage 3: Prefetch state rows into SSA float4 registers, barrier, linear or branching-tree recurrence.
        auto load_st4 = [&](uint r_off) __attribute__((always_inline)) -> float4 {
            const size_t base = (size_t(hv_idx) * 128u + size_t(dv_base + r_off)) * 128u + size_t(lane) * 4u;
            const vec<bfloat, 4> s4 = *reinterpret_cast<const device vec<bfloat, 4>*>(state_in_b + base);
            return float4(float(s4[0]), float(s4[1]), float(s4[2]), float(s4[3]));
        };

        if constexpr (!IS_TREE) {
            float4 st0 = load_st4(0u);
            float4 st1 = load_st4(1u);
            float4 st2 = load_st4(2u);
            float4 st3 = load_st4(3u);
            float4 st4 = load_st4(4u);
            float4 st5 = load_st4(5u);
            float4 st6 = load_st4(6u);
            float4 st7 = load_st4(7u);

            threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
            for (int t = 0; t < TL; ++t) {
                const vec<bfloat, 4> kt = *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(smem.k_smem[t] + lane * 4u);
                const vec<bfloat, 4> qt = *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(smem.q_smem[t] + lane * 4u);
                const float4 kk = float4(float(kt[0]), float(kt[1]), float(kt[2]), float(kt[3]));
                const float4 qq = float4(float(qt[0]), float(qt[1]), float(qt[2]), float(qt[3]));
                const float g = smem.g_smem[t][h_local];
                const float beta = smem.b_smem[t][h_local];
                const vec<bfloat, 4> vn0 = *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(smem.v_smem[t] + h_local * 128u + dv_base);
                const vec<bfloat, 4> vn1 = *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(smem.v_smem[t] + h_local * 128u + dv_base + 4u);

                auto step_row = [&](thread float4& st, float vt_r, uint r_off) __attribute__((always_inline)) {
                    float kv_mem = 0.0f;
                    st.x = st.x * g; kv_mem += st.x * kk.x;
                    st.y = st.y * g; kv_mem += st.y * kk.y;
                    st.z = st.z * g; kv_mem += st.z * kk.z;
                    st.w = st.w * g; kv_mem += st.w * kk.w;
                    kv_mem = simd_sum(kv_mem);
                    const float delta = (vt_r - kv_mem) * beta;
                    float out = 0.0f;
                    st.x = st.x + kk.x * delta; out += st.x * qq.x;
                    st.y = st.y + kk.y * delta; out += st.y * qq.y;
                    st.z = st.z + kk.z * delta; out += st.z * qq.z;
                    st.w = st.w + kk.w * delta; out += st.w * qq.w;
                    out = simd_sum(out);
                    if (lane == 0u) smem.v_smem[t][h_local * 128u + dv_base + r_off] = bfloat(out);
                    const vec<bfloat, 4> sr = vec<bfloat, 4>(bfloat(st.x), bfloat(st.y), bfloat(st.z), bfloat(st.w));
                    st = float4(float(sr[0]), float(sr[1]), float(sr[2]), float(sr[3]));
                };

                step_row(st0, float(vn0[0]), 0u);
                step_row(st1, float(vn0[1]), 1u);
                step_row(st2, float(vn0[2]), 2u);
                step_row(st3, float(vn0[3]), 3u);
                step_row(st4, float(vn1[0]), 4u);
                step_row(st5, float(vn1[1]), 5u);
                step_row(st6, float(vn1[2]), 6u);
                step_row(st7, float(vn1[3]), 7u);
            }

            device bfloat* state_out_b = reinterpret_cast<device bfloat*>(b.qs__op_state_out) +
                size_t(b_idx) * size_t(HV) * 128u * 128u;
            auto store_st4 = [&](uint r_off, float4 st) __attribute__((always_inline)) {
                const size_t base = (size_t(hv_idx) * 128u + size_t(dv_base + r_off)) * 128u + size_t(lane) * 4u;
                *reinterpret_cast<device vec<bfloat, 4>*>(state_out_b + base) =
                    vec<bfloat, 4>(bfloat(st.x), bfloat(st.y), bfloat(st.z), bfloat(st.w));
            };
            store_st4(0u, st0);
            store_st4(1u, st1);
            store_st4(2u, st2);
            store_st4(3u, st3);
            store_st4(4u, st4);
            store_st4(5u, st5);
            store_st4(6u, st6);
            store_st4(7u, st7);
        } else {
            // Branching-tree recurrence (LINEAR == 0, STATE_OUT == 0):
            // 2-row tiled passes (4 passes x 2 rows) keep live KeptSlot2 state under ~36 regs
            // even at TL=8 (0 LLVM AIR allocas, 0 register spills, bit-exact with v1 kept[TL][8]).
            const float4 init0 = load_st4(0u);
            const float4 init1 = load_st4(1u);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            struct KeptSlot2 {
                vec<bfloat, 4> r0, r1;
            };
            const device int* parents = b.qs__op_parents;

            for (int rb = 0; rb < 8; rb += 2) {
                float4 rs0 = (rb == 0) ? init0 : load_st4(uint(rb));
                float4 rs1 = (rb == 0) ? init1 : load_st4(uint(rb + 1));
                KeptSlot2 ks0 = {}, ks1 = {}, ks2 = {}, ks3 = {}, ks4 = {}, ks5 = {}, ks6 = {};

#define TNX_GDN_TREE_ROW(ST_, VT_, R_OFF_, OUT_SR_)                                                 \
                do {                                                                                \
                    float kv_mem_ = 0.0f;                                                           \
                    (ST_).x = (ST_).x * g_; kv_mem_ += (ST_).x * kk_.x;                             \
                    (ST_).y = (ST_).y * g_; kv_mem_ += (ST_).y * kk_.y;                             \
                    (ST_).z = (ST_).z * g_; kv_mem_ += (ST_).z * kk_.z;                             \
                    (ST_).w = (ST_).w * g_; kv_mem_ += (ST_).w * kk_.w;                             \
                    kv_mem_ = simd_sum(kv_mem_);                                                    \
                    const float delta_ = ((VT_) - kv_mem_) * beta_;                                 \
                    float out_ = 0.0f;                                                              \
                    (ST_).x = (ST_).x + kk_.x * delta_; out_ += (ST_).x * qq_.x;                    \
                    (ST_).y = (ST_).y + kk_.y * delta_; out_ += (ST_).y * qq_.y;                    \
                    (ST_).z = (ST_).z + kk_.z * delta_; out_ += (ST_).z * qq_.z;                    \
                    (ST_).w = (ST_).w + kk_.w * delta_; out_ += (ST_).w * qq_.w;                    \
                    out_ = simd_sum(out_);                                                          \
                    if (lane == 0u) smem.v_smem[t_s_][h_local * 128u + dv_base + (R_OFF_)] = bfloat(out_); \
                    const vec<bfloat, 4> sr_ = vec<bfloat, 4>(bfloat((ST_).x), bfloat((ST_).y), bfloat((ST_).z), bfloat((ST_).w)); \
                    (ST_) = float4(float(sr_[0]), float(sr_[1]), float(sr_[2]), float(sr_[3]));     \
                    (OUT_SR_) = sr_;                                                                \
                } while (0)

#define TNX_GDN_TREE_STEP(T_IDX_, DO_SAVE_, SAVE_KS_)                                               \
                do {                                                                                \
                    constexpr int t_s_ = (T_IDX_);                                                  \
                    const vec<bfloat, 4> kt_ = *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(smem.k_smem[t_s_] + lane * 4u); \
                    const vec<bfloat, 4> qt_ = *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(smem.q_smem[t_s_] + lane * 4u); \
                    const float4 kk_ = float4(float(kt_[0]), float(kt_[1]), float(kt_[2]), float(kt_[3])); \
                    const float4 qq_ = float4(float(qt_[0]), float(qt_[1]), float(qt_[2]), float(qt_[3])); \
                    const float g_ = smem.g_smem[t_s_][h_local];                                    \
                    const float beta_ = smem.b_smem[t_s_][h_local];                                 \
                    const float vt0_ = float(smem.v_smem[t_s_][h_local * 128u + dv_base + uint(rb)]); \
                    const float vt1_ = float(smem.v_smem[t_s_][h_local * 128u + dv_base + uint(rb + 1)]); \
                    if constexpr (t_s_ > 0) {                                                       \
                        const int p_idx_ = parents[t_s_];                                           \
                        if (p_idx_ != t_s_ - 1) {                                                   \
                            KeptSlot2 kp_ = ks0;                                                    \
                            if constexpr (t_s_ > 2) { if (p_idx_ == 1) kp_ = ks1; }                 \
                            if constexpr (t_s_ > 3) { if (p_idx_ == 2) kp_ = ks2; }                 \
                            if constexpr (t_s_ > 4) { if (p_idx_ == 3) kp_ = ks3; }                 \
                            if constexpr (t_s_ > 5) { if (p_idx_ == 4) kp_ = ks4; }                 \
                            if constexpr (t_s_ > 6) { if (p_idx_ == 5) kp_ = ks5; }                 \
                            if constexpr (t_s_ > 7) { if (p_idx_ == 6) kp_ = ks6; }                 \
                            rs0 = float4(float(kp_.r0[0]), float(kp_.r0[1]), float(kp_.r0[2]), float(kp_.r0[3])); \
                            rs1 = float4(float(kp_.r1[0]), float(kp_.r1[1]), float(kp_.r1[2]), float(kp_.r1[3])); \
                        }                                                                           \
                    }                                                                               \
                    vec<bfloat, 4> sr0_, sr1_;                                                      \
                    TNX_GDN_TREE_ROW(rs0, vt0_, uint(rb), sr0_);                                    \
                    TNX_GDN_TREE_ROW(rs1, vt1_, uint(rb + 1), sr1_);                                \
                    if constexpr (DO_SAVE_) {                                                       \
                        if (parents[5 * TL + t_s_] != 0) {                                          \
                            (SAVE_KS_).r0 = sr0_;                                                   \
                            (SAVE_KS_).r1 = sr1_;                                                   \
                        }                                                                           \
                    }                                                                               \
                } while (0)

                TNX_GDN_TREE_STEP(0, true, ks0);
                TNX_GDN_TREE_STEP(1, true, ks1);
                TNX_GDN_TREE_STEP(2, (TL > 3), ks2);
                if constexpr (TL > 3) { TNX_GDN_TREE_STEP(3, (TL > 4), ks3); }
                if constexpr (TL > 4) { TNX_GDN_TREE_STEP(4, (TL > 5), ks4); }
                if constexpr (TL > 5) { TNX_GDN_TREE_STEP(5, (TL > 6), ks5); }
                if constexpr (TL > 6) { TNX_GDN_TREE_STEP(6, (TL > 7), ks6); }
                if constexpr (TL > 7) { TNX_GDN_TREE_STEP(7, false, ks6); }
#undef TNX_GDN_TREE_STEP
#undef TNX_GDN_TREE_ROW
            }
        }

        // Stage 4: Barrier + fused per-head RMSNorm(128) * norm_w * sigmoid(z) + SplitMix64 + FWHT256 -> x_rot.
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgid < uint(TL)) {
            const int m = int(sgid);
            const uint half_sg = lane >> 4;
            const uint sub = lane & 15u;
            const int h = blk * 2 + int(half_sg);
            const uint d_base = sub * 8u;

            const size_t y_tg_off = size_t(half_sg) * 128u + size_t(d_base);
            const vec<bfloat, 4> y0 = *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(smem.v_smem[m] + y_tg_off);
            const vec<bfloat, 4> y1 = *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(smem.v_smem[m] + y_tg_off + 4u);
            const size_t z_loc = size_t(m) * size_t(z_stride) + size_t(z_off) + size_t(h) * 128u + size_t(d_base);
            const vec<bfloat, 4> z0 = *reinterpret_cast<const device vec<bfloat, 4>*>(z_buf_b + z_loc);
            const vec<bfloat, 4> z1 = *reinterpret_cast<const device vec<bfloat, 4>*>(z_buf_b + z_loc + 4u);
            const vec<bfloat, 4> nw0 = *reinterpret_cast<const device vec<bfloat, 4>*>(norm_w + d_base);
            const vec<bfloat, 4> nw1 = *reinterpret_cast<const device vec<bfloat, 4>*>(norm_w + d_base + 4u);

            const float yf0 = float(y0[0]); const float yf4 = float(y1[0]);
            const float yf1 = float(y0[1]); const float yf5 = float(y1[1]);
            const float yf2 = float(y0[2]); const float yf6 = float(y1[2]);
            const float yf3 = float(y0[3]); const float yf7 = float(y1[3]);

            float sum_sq = 0.0f;
            sum_sq = fma(yf0, yf0, sum_sq); sum_sq = fma(yf4, yf4, sum_sq);
            sum_sq = fma(yf1, yf1, sum_sq); sum_sq = fma(yf5, yf5, sum_sq);
            sum_sq = fma(yf2, yf2, sum_sq); sum_sq = fma(yf6, yf6, sum_sq);
            sum_sq = fma(yf3, yf3, sum_sq); sum_sq = fma(yf7, yf7, sum_sq);

            sum_sq += simd_shuffle_xor(sum_sq, ushort(1));
            sum_sq += simd_shuffle_xor(sum_sq, ushort(2));
            sum_sq += simd_shuffle_xor(sum_sq, ushort(4));
            sum_sq += simd_shuffle_xor(sum_sq, ushort(8));

            const float inv_rms = rsqrt(sum_sq / 128.0f + eps);
            const size_t k_blk = size_t(blk) * 256u + size_t(lane) * 8u;
            const uint smask = tnx_sign_mask8(k_blk);

            auto lane_val = [&](float yv, bfloat nwv, bfloat zv, uint bit) __attribute__((always_inline)) -> float {
                const float n = float(bfloat(yv * inv_rms)) * float(nwv);
                const float g_sig = 1.0f / (1.0f + exp(-float(zv)));
                const float prod = float(bfloat(n * g_sig));
                return (((smask >> bit) & 1u) != 0u) ? -prod : prod;
            };

            float v0 = lane_val(yf0, nw0[0], z0[0], 0u);
            float v4 = lane_val(yf4, nw1[0], z1[0], 4u);
            float v1 = lane_val(yf1, nw0[1], z0[1], 1u);
            float v5 = lane_val(yf5, nw1[1], z1[1], 5u);
            float v2 = lane_val(yf2, nw0[2], z0[2], 2u);
            float v6 = lane_val(yf6, nw1[2], z1[2], 6u);
            float v3 = lane_val(yf3, nw0[3], z0[3], 3u);
            float v7 = lane_val(yf7, nw1[3], z1[3], 7u);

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
            auto shuf_stage = [&](ushort lb) __attribute__((always_inline)) {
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
            shuf_stage(1u);
            shuf_stage(2u);
            shuf_stage(4u);
            shuf_stage(8u);
            shuf_stage(16u);

            const float inv_s256 = as_type<float>(0x3D800000u);
            v0 *= inv_s256; v1 *= inv_s256; v2 *= inv_s256; v3 *= inv_s256;
            v4 *= inv_s256; v5 *= inv_s256; v6 *= inv_s256; v7 *= inv_s256;

            const size_t out_off = size_t(m) * size_t(HV * 128) + k_blk;
            *reinterpret_cast<device vec<bfloat, 4>*>(x_rot_b + out_off) =
                vec<bfloat, 4>(bfloat(v0), bfloat(v1), bfloat(v2), bfloat(v3));
            *reinterpret_cast<device vec<bfloat, 4>*>(x_rot_b + out_off + 4u) =
                vec<bfloat, 4>(bfloat(v4), bfloat(v5), bfloat(v6), bfloat(v7));
        }
#else
        (void)b;
        (void)p;
        (void)qs__tg_smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_GDN_VERIFY_1DISP_CORE_QKH_HPP
