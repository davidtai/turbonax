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
// Live `conv_state` and `state_in` are strictly read-only. Zero user stack allocas on linear and split4.
// Grid:
//   - `DV_SPLIT == 1`: `(1, HV / 2, B)` = `(1, 16, B)`, TG: `(32, 32, 1)` (32 SGs/TG)
//   - `DV_SPLIT == 4`: `(4, HV, B)` = `(4, 32, B)` (128 TGs), TG: `(32, 8, 1)` (8 SGs/TG, 4 DV rows/SG)
//     followed by `GdnNormGateRotCore` for 0-ULP bit-exact Stage 4 (`x_rot`).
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

template <int kTlVal, bool kIsTreeVal = false, int kDvSplitVal = 1>
struct GdnVerify1DispLoader {
    static_assert(kTlVal >= 2 && kTlVal <= 8, "GdnVerify1DispLoader specializes kTl in 2..8");
    static_assert(!kIsTreeVal || kTlVal >= 3, "GdnVerify1DispLoader tree mode requires kTl in 3..8");
    static_assert(kDvSplitVal == 1 || (kDvSplitVal == 4 && !kIsTreeVal), "GdnVerify1DispLoader requires kDvSplit in {1, 4} (linear only for split4)");
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kHk = TNX_GDN_HK;
    QS_STATIC_CONSTEXPR int kHv = TNX_GDN_HV;
    QS_STATIC_CONSTEXPR int kConvDim = TNX_GDN_CONV_DIM;
    QS_STATIC_CONSTEXPR int kTl = kTlVal;
    QS_STATIC_CONSTEXPR bool kIsTree = kIsTreeVal;
    QS_STATIC_CONSTEXPR int kDvSplit = kDvSplitVal;
    QS_STATIC_CONSTEXPR int kNKSg = (kDvSplitVal == 1)
        ? ((kTlVal == 2) ? 16 : ((kTlVal <= 4) ? 8 : 4))
        : ((kTlVal == 2) ? 4 : ((kTlVal <= 4) ? 2 : 1));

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

struct GdnVerify1DispSplit4Bf16Tl2Loader { typedef GdnVerify1DispLoader<2, false, 4> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct GdnVerify1DispSplit4Bf16Tl3Loader { typedef GdnVerify1DispLoader<3, false, 4> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct GdnVerify1DispSplit4Bf16Tl4Loader { typedef GdnVerify1DispLoader<4, false, 4> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct GdnVerify1DispSplit4Bf16Tl5Loader { typedef GdnVerify1DispLoader<5, false, 4> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct GdnVerify1DispSplit4Bf16Tl6Loader { typedef GdnVerify1DispLoader<6, false, 4> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct GdnVerify1DispSplit4Bf16Tl7Loader { typedef GdnVerify1DispLoader<7, false, 4> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct GdnVerify1DispSplit4Bf16Tl8Loader { typedef GdnVerify1DispLoader<8, false, 4> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };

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

struct GdnVerify1DispSplitYBf16Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_y_out[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx] = out;
        return out;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct GdnVerify1DispCore {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE float split_run_sub_ab(
        const device bfloat* xr,
        const device bfloat* w_col,
        uint w_str,
        uint sub_chunk,
        uint c_idx
    ) {
        float acc = 0.0f;
        const uint k_start = c_idx * sub_chunk;
        const uint k_end = k_start + sub_chunk;
        for (uint k = k_start; k < k_end; k += 4u) {
            const metal::vec<bfloat, 4> x4 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(xr + k);
            const device bfloat* wk = w_col + k * w_str;
#pragma clang loop unroll(full)
            for (uint r = 0u; r < 4u; ++r) {
                const float xv = float(x4[r]);
                const float wv = float(wk[r * w_str]);
                acc = metal::fma(xv, wv, acc);
            }
        }
        return acc;
    }

    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> split_load_tap4(
        const device bfloat* conv_state_b,
        const device bfloat* qkv_b,
        uint c_dim,
        uint qs_stride,
        int w_row,
        uint ch_base
    ) {
        return (w_row < 3)
            ? *reinterpret_cast<const device metal::vec<bfloat, 4>*>(conv_state_b + size_t(w_row) * size_t(c_dim) + ch_base)
            : *reinterpret_cast<const device metal::vec<bfloat, 4>*>(qkv_b + size_t(w_row - 3) * size_t(qs_stride) + ch_base);
    }

    static QS_DEVICE QS_FORCEINLINE bfloat split_conv_silu_elem(
        const device bfloat* conv_w,
        uint ch_base,
        uint i,
        metal::vec<bfloat, 4> tap0,
        metal::vec<bfloat, 4> tap1,
        metal::vec<bfloat, 4> tap2,
        metal::vec<bfloat, 4> tap3
    ) {
        const metal::vec<bfloat, 4> cw = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(
            conv_w + size_t(ch_base + i) * 4u);
        float acc = 0.0f;
        acc += float(tap0[i]) * float(cw[0]);
        acc += float(tap1[i]) * float(cw[1]);
        acc += float(tap2[i]) * float(cw[2]);
        acc += float(tap3[i]) * float(cw[3]);
        const bfloat conv = bfloat(acc);
        const bfloat ac = bfloat(metal::fabs(float(conv)));
        const bfloat sy = bfloat(1) / (bfloat(1) + bfloat(metal::exp(float(ac))));
        const bfloat sig = (conv < bfloat(0)) ? sy : (bfloat(1) - sy);
        return conv * sig;
    }

    static QS_DEVICE QS_FORCEINLINE bfloat split_conv_silu_qk_elem(
        const device bfloat* conv_w,
        uint ch_base,
        uint i,
        metal::vec<bfloat, 4> tap0,
        metal::vec<bfloat, 4> tap1,
        metal::vec<bfloat, 4> tap2,
        metal::vec<bfloat, 4> tap3,
        thread float& sumsq
    ) {
        const bfloat act_v = split_conv_silu_elem(conv_w, ch_base, i, tap0, tap1, tap2, tap3);
        const float vf = float(act_v);
        sumsq += vf * vf;
        return act_v;
    }

    static QS_DEVICE QS_FORCEINLINE float4 split_load_st4(
        const device bfloat* state_in_b,
        uint hv_idx,
        uint dv_base,
        uint lane,
        uint r_off
    ) {
        const size_t base = (size_t(hv_idx) * 128u + size_t(dv_base + r_off)) * 128u + size_t(lane) * 4u;
        const metal::vec<bfloat, 4> s4 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(state_in_b + base);
        return float4(float(s4[0]), float(s4[1]), float(s4[2]), float(s4[3]));
    }

    static QS_DEVICE QS_FORCEINLINE bfloat split_step_row(
        thread float4& st,
        float vt_r,
        float4 kk,
        float4 qq,
        float g,
        float beta
    ) {
        float kv_mem = 0.0f;
        st.x = st.x * g; kv_mem += st.x * kk.x;
        st.y = st.y * g; kv_mem += st.y * kk.y;
        st.z = st.z * g; kv_mem += st.z * kk.z;
        st.w = st.w * g; kv_mem += st.w * kk.w;
        kv_mem = metal::simd_sum(kv_mem);
        const float delta = (vt_r - kv_mem) * beta;
        float out = 0.0f;
        st.x = st.x + kk.x * delta; out += st.x * qq.x;
        st.y = st.y + kk.y * delta; out += st.y * qq.y;
        st.z = st.z + kk.z * delta; out += st.z * qq.z;
        st.w = st.w + kk.w * delta; out += st.w * qq.w;
        out = metal::simd_sum(out);
        const metal::vec<bfloat, 4> sr = metal::vec<bfloat, 4>(bfloat(st.x), bfloat(st.y), bfloat(st.z), bfloat(st.w));
        st = float4(float(sr[0]), float(sr[1]), float(sr[2]), float(sr[3]));
        return bfloat(out);
    }

    static QS_DEVICE QS_FORCEINLINE void split_store_st4(
        device bfloat* state_out_b,
        uint hv_idx,
        uint dv_base,
        uint lane,
        uint r_off,
        float4 st
    ) {
        const size_t base = (size_t(hv_idx) * 128u + size_t(dv_base + r_off)) * 128u + size_t(lane) * 4u;
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(state_out_b + base) =
            metal::vec<bfloat, 4>(bfloat(st.x), bfloat(st.y), bfloat(st.z), bfloat(st.w));
    }
#endif

    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        typedef typename Binding::in_t::Impl InLoader;
        if constexpr (InLoader::kDvSplit == 1) {
            return qs_u32(InLoader::kTl) * TNX_GDN_DECODE_1DISP_ROW_SMEM_BYTES + TNX_GDN_VERIFY_AB_SMEM_BYTES;
        } else {
            constexpr qs_u32 dv_tile = qs_u32(TNX_GDN_DV / InLoader::kDvSplit);
            constexpr qs_u32 row_bytes = qs_u32(TNX_GDN_DK) * 2u + qs_u32(TNX_GDN_DK) * 2u + dv_tile * 2u + 8u;
            constexpr qs_u32 ab_bytes = 8u * 2u * 4u; // red_ab[8][2] floats
            return ((qs_u32(InLoader::kTl) * row_bytes + ab_bytes + 15u) / 16u) * 16u;
        }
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

        if constexpr (InLoader::kDvSplit == 1) {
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

        // Stage 0: Fused A/B dot product from (x_in, w_ab) across TL * N_K_SG SGs using the exact
        // 128-chunk balanced binary-tree reduction shared 0-ULP with GdnRotAbParityBf16Loader:
        //   - TL == 2 (N_K_SG = 16): all 32 SGs active; 8 octant SGs per head (head_bit = k_sg >> 3),
        //     1 chunk of k_dim/128 (16) elements per lane (half the loads & FMAs per SG).
        //   - TL = 3..4 (N_K_SG = 8): 24..32 active SGs, 1 chunk/lane, 2 heads/SG.
        //   - TL = 5..8 (N_K_SG = 4): 20..32 active SGs, 2 consecutive chunks/lane summed in pairs.
        if (sgid < uint(TL * N_K_SG)) {
            const uint sg_t = sgid / uint(N_K_SG);
            const uint k_sg = sgid % uint(N_K_SG);
            const uint slot16 = lane & 15u;
            const uint is_b = lane >> 4;
            const uint sub_chunk = k_dim >> 7; // 16 for k_dim=2048
            const device bfloat* xr = x_in_b + size_t(sg_t) * size_t(k_dim);
            const size_t w_str = size_t(2 * HV);
            const size_t col_off = size_t(hv0) + (is_b != 0u ? size_t(HV) : 0ul);

            if constexpr (N_K_SG == 16) {
                const uint head_bit = k_sg >> 3;
                const uint k_oct = k_sg & 7u;
                const uint c_idx = k_oct * 16u + slot16;
                const uint k_start = c_idx * sub_chunk;
                const uint k_end = k_start + sub_chunk;
                const size_t h_col = col_off + size_t(head_bit);
                float acc = 0.0f;
                for (uint k = k_start; k < k_end; k += 4u) {
                    const vec<bfloat, 4> x4 = *reinterpret_cast<const device vec<bfloat, 4>*>(xr + k);
#pragma clang loop unroll(full)
                    for (int r = 0; r < 4; ++r) {
                        const float xv = float(x4[r]);
                        const float wv = float(w_ab[size_t(k + uint(r)) * w_str + h_col]);
                        acc = fma(xv, wv, acc);
                    }
                }
                {
#pragma clang fp reassociate(off)
                    acc += simd_shuffle_xor(acc, ushort(1u));
                    acc += simd_shuffle_xor(acc, ushort(2u));
                    acc += simd_shuffle_xor(acc, ushort(4u));
                    acc += simd_shuffle_xor(acc, ushort(8u));
                }
                const float tot_b = simd_shuffle(acc, ushort(16u));
                if (lane == 0u) {
                    smem.red_ab[sgid][0] = acc;
                    smem.red_ab[sgid][1] = tot_b;
                }
            } else {
                auto run_sub_pair = [&](uint k_start, thread float& a0, thread float& a1) __attribute__((always_inline)) {
                    a0 = 0.0f;
                    a1 = 0.0f;
                    const uint k_end = k_start + sub_chunk;
                    for (uint k = k_start; k < k_end; k += 4u) {
                        const vec<bfloat, 4> x4 = *reinterpret_cast<const device vec<bfloat, 4>*>(xr + k);
#pragma clang loop unroll(full)
                        for (int r = 0; r < 4; ++r) {
                            const float xv = float(x4[r]);
                            const vec<bfloat, 2> w2 = *reinterpret_cast<const device vec<bfloat, 2>*>(
                                w_ab + size_t(k + uint(r)) * w_str + col_off);
                            a0 = fma(xv, float(w2[0]), a0);
                            a1 = fma(xv, float(w2[1]), a1);
                        }
                    }
                };

                float acc0 = 0.0f;
                float acc1 = 0.0f;
                if constexpr (N_K_SG == 8) {
                    const uint c_idx = k_sg * 16u + slot16;
                    run_sub_pair(c_idx * sub_chunk, acc0, acc1);
                } else {
                    const uint c_even = (k_sg * 16u + slot16) * 2u;
                    float e0, e1, o0, o1;
                    run_sub_pair(c_even * sub_chunk, e0, e1);
                    run_sub_pair((c_even + 1u) * sub_chunk, o0, o1);
                    {
#pragma clang fp reassociate(off)
                        acc0 = e0 + o0;
                        acc1 = e1 + o1;
                    }
                }
                {
#pragma clang fp reassociate(off)
                    acc0 += simd_shuffle_xor(acc0, ushort(1u));
                    acc1 += simd_shuffle_xor(acc1, ushort(1u));
                    acc0 += simd_shuffle_xor(acc0, ushort(2u));
                    acc1 += simd_shuffle_xor(acc1, ushort(2u));
                    acc0 += simd_shuffle_xor(acc0, ushort(4u));
                    acc1 += simd_shuffle_xor(acc1, ushort(4u));
                    acc0 += simd_shuffle_xor(acc0, ushort(8u));
                    acc1 += simd_shuffle_xor(acc1, ushort(8u));
                }
                const float tot_b0 = simd_shuffle(acc0, ushort(16u));
                const float tot_b1 = simd_shuffle(acc1, ushort(16u));
                if (lane == 0u) {
                    smem.red_ab[sgid][0] = acc0;
                    smem.red_ab[sgid][1] = tot_b0;
                    smem.red_ab[sgid][2] = acc1;
                    smem.red_ab[sgid][3] = tot_b1;
                }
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

        // Stage 2: A/B binary-tree reduction across N_K_SG -> decay g & beta + replay pg_b write.
        if (lane == 0u && sgid < uint(2 * TL)) {
            const int t_ab = int(sgid >> 1);
            const uint h_loc = sgid & 1u;
            const uint h_ab = hv0 + h_loc;
            const uint base = uint(t_ab * N_K_SG);
            const uint ch_a = h_loc * 2u;
            const uint ch_b = ch_a + 1u;
            float tot_a;
            float tot_b;
            if constexpr (N_K_SG == 16) {
#pragma clang fp reassociate(off)
                const uint h_base = base + h_loc * 8u;
                const float ua0 = smem.red_ab[h_base + 0u][0] + smem.red_ab[h_base + 1u][0];
                const float ua1 = smem.red_ab[h_base + 2u][0] + smem.red_ab[h_base + 3u][0];
                const float ua2 = smem.red_ab[h_base + 4u][0] + smem.red_ab[h_base + 5u][0];
                const float ua3 = smem.red_ab[h_base + 6u][0] + smem.red_ab[h_base + 7u][0];
                tot_a = (ua0 + ua1) + (ua2 + ua3);
                const float ub0 = smem.red_ab[h_base + 0u][1] + smem.red_ab[h_base + 1u][1];
                const float ub1 = smem.red_ab[h_base + 2u][1] + smem.red_ab[h_base + 3u][1];
                const float ub2 = smem.red_ab[h_base + 4u][1] + smem.red_ab[h_base + 5u][1];
                const float ub3 = smem.red_ab[h_base + 6u][1] + smem.red_ab[h_base + 7u][1];
                tot_b = (ub0 + ub1) + (ub2 + ub3);
            } else if constexpr (N_K_SG == 8) {
#pragma clang fp reassociate(off)
                const float ua0 = smem.red_ab[base + 0u][ch_a] + smem.red_ab[base + 1u][ch_a];
                const float ua1 = smem.red_ab[base + 2u][ch_a] + smem.red_ab[base + 3u][ch_a];
                const float ua2 = smem.red_ab[base + 4u][ch_a] + smem.red_ab[base + 5u][ch_a];
                const float ua3 = smem.red_ab[base + 6u][ch_a] + smem.red_ab[base + 7u][ch_a];
                tot_a = (ua0 + ua1) + (ua2 + ua3);
                const float ub0 = smem.red_ab[base + 0u][ch_b] + smem.red_ab[base + 1u][ch_b];
                const float ub1 = smem.red_ab[base + 2u][ch_b] + smem.red_ab[base + 3u][ch_b];
                const float ub2 = smem.red_ab[base + 4u][ch_b] + smem.red_ab[base + 5u][ch_b];
                const float ub3 = smem.red_ab[base + 6u][ch_b] + smem.red_ab[base + 7u][ch_b];
                tot_b = (ub0 + ub1) + (ub2 + ub3);
            } else {
#pragma clang fp reassociate(off)
                const float va0 = smem.red_ab[base + 0u][ch_a] + smem.red_ab[base + 1u][ch_a];
                const float va1 = smem.red_ab[base + 2u][ch_a] + smem.red_ab[base + 3u][ch_a];
                tot_a = va0 + va1;
                const float vb0 = smem.red_ab[base + 0u][ch_b] + smem.red_ab[base + 1u][ch_b];
                const float vb1 = smem.red_ab[base + 2u][ch_b] + smem.red_ab[base + 3u][ch_b];
                tot_b = vb0 + vb1;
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

#pragma clang loop unroll(disable)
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
            // Exact verbatim v1 `src/qwen4/epilogue.metal:2580-2765` single-pass body:
            // `float st[8][4]` + `vec<bfloat, 4> kept[TL][8]` (1 private alloca, matching v1).
            float st[8][4];
#pragma clang loop unroll(full)
            for (int r = 0; r < 8; ++r) {
                const size_t base = (size_t(hv_idx) * 128u + size_t(dv_base + uint(r))) * 128u + size_t(lane) * 4u;
                const vec<bfloat, 4> st_init = *reinterpret_cast<const device vec<bfloat, 4>*>(state_in_b + base);
                st[r][0] = float(st_init[0]);
                st[r][1] = float(st_init[1]);
                st[r][2] = float(st_init[2]);
                st[r][3] = float(st_init[3]);
            }
            vec<bfloat, 4> kept[TL][8];
            const device int* parents = b.qs__op_parents;

            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int t = 0; t < TL; ++t) {
                const vec<bfloat, 4> kt = *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(smem.k_smem[t] + lane * 4u);
                const vec<bfloat, 4> qt = *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(smem.q_smem[t] + lane * 4u);
                const float4 kk = float4(float(kt[0]), float(kt[1]), float(kt[2]), float(kt[3]));
                const float4 qq = float4(float(qt[0]), float(qt[1]), float(qt[2]), float(qt[3]));
                const float g = smem.g_smem[t][h_local];
                const float beta = smem.b_smem[t][h_local];
                const vec<bfloat, 4> vn0 = *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(smem.v_smem[t] + h_local * 128u + dv_base);
                const vec<bfloat, 4> vn1 = *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(smem.v_smem[t] + h_local * 128u + dv_base + 4u);
                const int par = parents[t];
                if (t > 0 && par != t - 1) {
#pragma clang loop unroll(full)
                    for (int r = 0; r < 8; ++r) {
                        const vec<bfloat, 4> kp = kept[par][r];
                        st[r][0] = float(kp[0]);
                        st[r][1] = float(kp[1]);
                        st[r][2] = float(kp[2]);
                        st[r][3] = float(kp[3]);
                    }
                }
                const float vt[8] = {
                    float(vn0[0]), float(vn0[1]), float(vn0[2]), float(vn0[3]),
                    float(vn1[0]), float(vn1[1]), float(vn1[2]), float(vn1[3]),
                };
#pragma clang loop unroll(full)
                for (int r = 0; r < 8; ++r) {
                    float kv_mem = 0.0f;
#pragma clang loop unroll(full)
                    for (int i = 0; i < 4; ++i) {
                        st[r][i] = st[r][i] * g;
                        kv_mem += st[r][i] * kk[i];
                    }
                    kv_mem = simd_sum(kv_mem);
                    const float delta = (vt[r] - kv_mem) * beta;
                    float out = 0.0f;
#pragma clang loop unroll(full)
                    for (int i = 0; i < 4; ++i) {
                        st[r][i] = st[r][i] + kk[i] * delta;
                        out += st[r][i] * qq[i];
                    }
                    out = simd_sum(out);
                    if (lane == 0u) smem.v_smem[t][h_local * 128u + dv_base + uint(r)] = bfloat(out);
                    const vec<bfloat, 4> st_r = vec<bfloat, 4>(
                        bfloat(st[r][0]), bfloat(st[r][1]), bfloat(st[r][2]), bfloat(st[r][3]));
#pragma clang loop unroll(full)
                    for (int i = 0; i < 4; ++i) st[r][i] = float(st_r[i]);
                    if (parents[5 * TL + t] != 0) kept[t][r] = st_r;
                }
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
        } else {
            // Split-DV read-only linear verify (`DV_SPLIT == 4`, Grid `(4, HV, B)` = 128 TGs, TG `(32, 8, 1)` = 256).
            // Emits `y_out [TL, HV, 128]`, replay prework `(pk, pv, pg, conv_in)`, and full-accept `(conv_out, state_out)`.
            // Paired with `GdnNormGateRotCore` for 0-ULP bit-exact Stage 4 (`x_rot`). Zero user stack allocas.
            constexpr int HK = InLoader::kHk; // 16
            constexpr int HV = InLoader::kHv; // 32
            constexpr int GRP = HV / HK; // 2
            constexpr int TL = InLoader::kTl; // 2..8
            constexpr int DV_SPLIT = InLoader::kDvSplit; // 4
            constexpr int DV_TILE = TNX_GDN_DV / DV_SPLIT; // 32
            constexpr int TG_SG = 8;
            constexpr int ROWS_PER_SG = DV_TILE / TG_SG; // 4
            constexpr int N_K_SG = InLoader::kNKSg; // 4 (TL=2), 2 (TL=3..4), 1 (TL=5..8)
            constexpr uint C_DIM = TNX_GDN_CONV_DIM; // 8192
            static_assert(DV_TILE == 32 && ROWS_PER_SG == 4, "Split-DV GdnVerify1DispCore requires DV_TILE=32, ROWS_PER_SG=4");

            const uint lane = QS_HW_LANE_ID();
            const uint sgid = QS_HW_WARP_ID();
            const uint dv_tile = QS_BLOCK_IDX_X();
            const uint hv_idx = QS_BLOCK_IDX_Y();
            const uint b_idx = QS_BLOCK_IDX_Z();
            const uint hk_idx = hv_idx / uint(GRP);
            const uint dv_base = dv_tile * uint(DV_TILE) + sgid * uint(ROWS_PER_SG);

            const uint qs_stride = p.qs__op_qs_stride;
            const uint k_dim = p.qs__op_k_dim;

            struct Verify1DispSplitSmem {
                bfloat q_smem[TL][128];
                bfloat k_smem[TL][128];
                bfloat v_smem[TL][DV_TILE];
                float g_smem[TL];
                float b_smem[TL];
                float red_ab[TG_SG][2];
            };
            static_assert(sizeof(Verify1DispSplitSmem) <= smem_bytes<Binding>(), "Verify1DispSplitSmem exceeds smem_bytes");
            threadgroup Verify1DispSplitSmem& smem = *reinterpret_cast<threadgroup Verify1DispSplitSmem*>(qs__tg_smem);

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

            device bfloat* y_out_b = reinterpret_cast<device bfloat*>(b.qs__op_y_out) +
                size_t(b_idx) * size_t(TL) * size_t(HV * 128);
            device float* pk_b = b.qs__op_pk + size_t(b_idx) * size_t(TL) * size_t(HK * 128);
            device float* pv_b = b.qs__op_pv + size_t(b_idx) * size_t(TL) * size_t(HV * 128);
            device float* pg_b = b.qs__op_pg + size_t(b_idx) * size_t(TL) * size_t(HV * 2);
            device bfloat* conv_in_b = reinterpret_cast<device bfloat*>(b.qs__op_conv_in) +
                size_t(b_idx) * size_t(3 + TL) * size_t(C_DIM);
            device bfloat* conv_out_b = reinterpret_cast<device bfloat*>(b.qs__op_conv_out) +
                size_t(b_idx) * size_t(3) * size_t(C_DIM);

            // Stage 0: Exact 128-chunk balanced binary-tree A/B dot product for head `hv_idx`.
            if (sgid < uint(TL * N_K_SG)) {
                const uint sg_t = sgid / uint(N_K_SG);
                const uint k_sg = sgid % uint(N_K_SG);
                const uint slot16 = lane & 15u;
                const uint is_b = lane >> 4;
                const uint sub_chunk = k_dim >> 7;
                const device bfloat* xr = x_in_b + size_t(sg_t) * size_t(k_dim);
                const uint w_str = uint(2 * HV);
                const device bfloat* w_col = w_ab + (hv_idx + (is_b != 0u ? uint(HV) : 0u));

                float acc = 0.0f;
                if constexpr (N_K_SG == 4) {
                    const uint c0 = (k_sg * 16u + slot16) * 2u;
                    const float e0 = split_run_sub_ab(xr, w_col, w_str, sub_chunk, c0 + 0u);
                    const float e1 = split_run_sub_ab(xr, w_col, w_str, sub_chunk, c0 + 1u);
                    {
#pragma clang fp reassociate(off)
                        acc = e0 + e1;
                    }
                } else if constexpr (N_K_SG == 2) {
                    const uint c0 = (k_sg * 16u + slot16) * 4u;
                    const float p0 = split_run_sub_ab(xr, w_col, w_str, sub_chunk, c0 + 0u);
                    const float p1 = split_run_sub_ab(xr, w_col, w_str, sub_chunk, c0 + 1u);
                    const float p2 = split_run_sub_ab(xr, w_col, w_str, sub_chunk, c0 + 2u);
                    const float p3 = split_run_sub_ab(xr, w_col, w_str, sub_chunk, c0 + 3u);
                    {
#pragma clang fp reassociate(off)
                        acc = (p0 + p1) + (p2 + p3);
                    }
                } else {
                    const uint c0 = slot16 * 8u;
                    const float p0 = split_run_sub_ab(xr, w_col, w_str, sub_chunk, c0 + 0u);
                    const float p1 = split_run_sub_ab(xr, w_col, w_str, sub_chunk, c0 + 1u);
                    const float p2 = split_run_sub_ab(xr, w_col, w_str, sub_chunk, c0 + 2u);
                    const float p3 = split_run_sub_ab(xr, w_col, w_str, sub_chunk, c0 + 3u);
                    const float p4 = split_run_sub_ab(xr, w_col, w_str, sub_chunk, c0 + 4u);
                    const float p5 = split_run_sub_ab(xr, w_col, w_str, sub_chunk, c0 + 5u);
                    const float p6 = split_run_sub_ab(xr, w_col, w_str, sub_chunk, c0 + 6u);
                    const float p7 = split_run_sub_ab(xr, w_col, w_str, sub_chunk, c0 + 7u);
                    {
#pragma clang fp reassociate(off)
                        acc = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
                    }
                }
                {
#pragma clang fp reassociate(off)
                    acc += simd_shuffle_xor(acc, ushort(1u));
                    acc += simd_shuffle_xor(acc, ushort(2u));
                    acc += simd_shuffle_xor(acc, ushort(4u));
                    acc += simd_shuffle_xor(acc, ushort(8u));
                }
                const float tot_b = simd_shuffle(acc, ushort(16u));
                if (lane == 0u) {
                    smem.red_ab[sgid][0] = acc;
                    smem.red_ab[sgid][1] = tot_b;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Stage 1: Conv1d(k=4) + SiLU + Q/K RMSNorm + replay prework (conv_in, pk, pv) + final conv_out.
            const bool write_hk = (dv_tile == 0u) && ((hv_idx & 1u) == 0u);
            for (int job = int(sgid); job < TL * 3; job += TG_SG) {
                const int t = job / 3;
                const int jc = job % 3;
                if (jc < 2) {
                    const uint cb = (jc == 0) ? (hk_idx * 128u) : (uint(HK * 128) + hk_idx * 128u);
                    const uint ch_base = cb + lane * 4u;
                    const vec<bfloat, 4> tap0 = split_load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, t + 0, ch_base);
                    const vec<bfloat, 4> tap1 = split_load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, t + 1, ch_base);
                    const vec<bfloat, 4> tap2 = split_load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, t + 2, ch_base);
                    const vec<bfloat, 4> tap3 = split_load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, t + 3, ch_base);
                    const vec<bfloat, 4> cur_qkv = *reinterpret_cast<const device vec<bfloat, 4>*>(
                        qkv_b + size_t(t) * size_t(qs_stride) + ch_base);

                    if (write_hk) {
                        if (t == 0) {
                            *reinterpret_cast<device vec<bfloat, 4>*>(conv_out_b + size_t(0) * size_t(C_DIM) + ch_base) =
                                split_load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, TL + 0, ch_base);
                            *reinterpret_cast<device vec<bfloat, 4>*>(conv_out_b + size_t(1) * size_t(C_DIM) + ch_base) =
                                split_load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, TL + 1, ch_base);
                            *reinterpret_cast<device vec<bfloat, 4>*>(conv_out_b + size_t(2) * size_t(C_DIM) + ch_base) =
                                split_load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, TL + 2, ch_base);
                        }
                        *reinterpret_cast<device vec<bfloat, 4>*>(conv_in_b + size_t(3 + t) * size_t(C_DIM) + ch_base) = cur_qkv;
                        for (int r = t; r < 3; r += TL) {
                            *reinterpret_cast<device vec<bfloat, 4>*>(conv_in_b + size_t(r) * size_t(C_DIM) + ch_base) =
                                *reinterpret_cast<const device vec<bfloat, 4>*>(conv_state_b + size_t(r) * size_t(C_DIM) + ch_base);
                        }
                    }

                    float sumsq = 0.0f;
                    const bfloat act0 = split_conv_silu_qk_elem(conv_w, ch_base, 0u, tap0, tap1, tap2, tap3, sumsq);
                    const bfloat act1 = split_conv_silu_qk_elem(conv_w, ch_base, 1u, tap0, tap1, tap2, tap3, sumsq);
                    const bfloat act2 = split_conv_silu_qk_elem(conv_w, ch_base, 2u, tap0, tap1, tap2, tap3, sumsq);
                    const bfloat act3 = split_conv_silu_qk_elem(conv_w, ch_base, 3u, tap0, tap1, tap2, tap3, sumsq);

                    sumsq = simd_sum(sumsq);
                    const float inv = precise::rsqrt(sumsq / 128.0f + 1e-6f);
                    const bfloat scale = (jc == 0) ? q_scale : k_scale;
                    const vec<bfloat, 4> qkv_v = vec<bfloat, 4>(
                        scale * bfloat(1) * bfloat(float(act0) * inv),
                        scale * bfloat(1) * bfloat(float(act1) * inv),
                        scale * bfloat(1) * bfloat(float(act2) * inv),
                        scale * bfloat(1) * bfloat(float(act3) * inv));
                    threadgroup bfloat* sm = (jc == 0) ? smem.q_smem[t] : smem.k_smem[t];
                    *reinterpret_cast<threadgroup vec<bfloat, 4>*>(sm + lane * 4u) = qkv_v;
                    if (jc == 1 && write_hk) {
                        *reinterpret_cast<device float4*>(pk_b + (size_t(t) * size_t(HK) + hk_idx) * 128u + lane * 4u) =
                            float4(float(qkv_v[0]), float(qkv_v[1]), float(qkv_v[2]), float(qkv_v[3]));
                    }
                } else if (lane < uint(DV_TILE / 4)) {
                    const uint ch_base = uint(2 * HK * 128) + hv_idx * 128u + dv_tile * uint(DV_TILE) + lane * 4u;
                    const vec<bfloat, 4> tap0 = split_load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, t + 0, ch_base);
                    const vec<bfloat, 4> tap1 = split_load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, t + 1, ch_base);
                    const vec<bfloat, 4> tap2 = split_load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, t + 2, ch_base);
                    const vec<bfloat, 4> tap3 = split_load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, t + 3, ch_base);
                    const vec<bfloat, 4> cur_qkv = *reinterpret_cast<const device vec<bfloat, 4>*>(
                        qkv_b + size_t(t) * size_t(qs_stride) + ch_base);

                    if (t == 0) {
                        *reinterpret_cast<device vec<bfloat, 4>*>(conv_out_b + size_t(0) * size_t(C_DIM) + ch_base) =
                            split_load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, TL + 0, ch_base);
                        *reinterpret_cast<device vec<bfloat, 4>*>(conv_out_b + size_t(1) * size_t(C_DIM) + ch_base) =
                            split_load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, TL + 1, ch_base);
                        *reinterpret_cast<device vec<bfloat, 4>*>(conv_out_b + size_t(2) * size_t(C_DIM) + ch_base) =
                            split_load_tap4(conv_state_b, qkv_b, C_DIM, qs_stride, TL + 2, ch_base);
                    }
                    *reinterpret_cast<device vec<bfloat, 4>*>(conv_in_b + size_t(3 + t) * size_t(C_DIM) + ch_base) = cur_qkv;
                    for (int r = t; r < 3; r += TL) {
                        *reinterpret_cast<device vec<bfloat, 4>*>(conv_in_b + size_t(r) * size_t(C_DIM) + ch_base) =
                            *reinterpret_cast<const device vec<bfloat, 4>*>(conv_state_b + size_t(r) * size_t(C_DIM) + ch_base);
                    }

                    const bfloat act0 = split_conv_silu_elem(conv_w, ch_base, 0u, tap0, tap1, tap2, tap3);
                    const bfloat act1 = split_conv_silu_elem(conv_w, ch_base, 1u, tap0, tap1, tap2, tap3);
                    const bfloat act2 = split_conv_silu_elem(conv_w, ch_base, 2u, tap0, tap1, tap2, tap3);
                    const bfloat act3 = split_conv_silu_elem(conv_w, ch_base, 3u, tap0, tap1, tap2, tap3);
                    *reinterpret_cast<threadgroup vec<bfloat, 4>*>(smem.v_smem[t] + lane * 4u) = vec<bfloat, 4>(act0, act1, act2, act3);
                    *reinterpret_cast<device float4*>(pv_b + (size_t(t) * size_t(HV) + hv_idx) * 128u + dv_tile * uint(DV_TILE) + lane * 4u) =
                        float4(float(act0), float(act1), float(act2), float(act3));
                }
            }

            // Stage 2: A/B reduction across N_K_SG -> decay g & beta + replay pg_b write.
            if (lane == 0u && sgid < uint(TL)) {
                const int t_ab = int(sgid);
                const uint base = uint(t_ab * N_K_SG);
                float tot_a;
                float tot_b;
                if constexpr (N_K_SG == 4) {
#pragma clang fp reassociate(off)
                    const float va0 = smem.red_ab[base + 0u][0] + smem.red_ab[base + 1u][0];
                    const float va1 = smem.red_ab[base + 2u][0] + smem.red_ab[base + 3u][0];
                    tot_a = va0 + va1;
                    const float vb0 = smem.red_ab[base + 0u][1] + smem.red_ab[base + 1u][1];
                    const float vb1 = smem.red_ab[base + 2u][1] + smem.red_ab[base + 3u][1];
                    tot_b = vb0 + vb1;
                } else if constexpr (N_K_SG == 2) {
#pragma clang fp reassociate(off)
                    tot_a = smem.red_ab[base + 0u][0] + smem.red_ab[base + 1u][0];
                    tot_b = smem.red_ab[base + 0u][1] + smem.red_ab[base + 1u][1];
                } else {
                    tot_a = smem.red_ab[base][0];
                    tot_b = smem.red_ab[base][1];
                }
                const bfloat av = bfloat(tot_a);
                const bfloat bv = bfloat(tot_b);
                const float ea = precise::exp(float(a_log[hv_idx]));
                const bfloat abv = bfloat(fabs(float(bv)));
                const bfloat by = bfloat(1) / (bfloat(1) + bfloat(exp(float(abv))));
                const bfloat bsig = (bv < bfloat(0)) ? by : (bfloat(1) - by);
                const float apd = float(av) + float(dt_bias[hv_idx]);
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
                smem.g_smem[t_ab] = gf;
                smem.b_smem[t_ab] = bf;
                if (dv_tile == 0u) {
                    pg_b[(size_t(t_ab) * size_t(HV) + hv_idx) * 2u] = gf;
                    pg_b[(size_t(t_ab) * size_t(HV) + hv_idx) * 2u + 1u] = bf;
                }
            }

            // Stage 3: Prefetch 4 state rows (16 float regs/thread), barrier, linear recurrence -> y_out & state_out.
            float4 st0 = split_load_st4(state_in_b, hv_idx, dv_base, lane, 0u);
            float4 st1 = split_load_st4(state_in_b, hv_idx, dv_base, lane, 1u);
            float4 st2 = split_load_st4(state_in_b, hv_idx, dv_base, lane, 2u);
            float4 st3 = split_load_st4(state_in_b, hv_idx, dv_base, lane, 3u);

            threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(disable)
            for (int t = 0; t < TL; ++t) {
                const vec<bfloat, 4> kt = *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(smem.k_smem[t] + lane * 4u);
                const vec<bfloat, 4> qt = *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(smem.q_smem[t] + lane * 4u);
                const float4 kk = float4(float(kt[0]), float(kt[1]), float(kt[2]), float(kt[3]));
                const float4 qq = float4(float(qt[0]), float(qt[1]), float(qt[2]), float(qt[3]));
                const float g = smem.g_smem[t];
                const float beta = smem.b_smem[t];
                const vec<bfloat, 4> vn0 = *reinterpret_cast<const threadgroup vec<bfloat, 4>*>(smem.v_smem[t] + sgid * 4u);

                const bfloat y0 = split_step_row(st0, float(vn0[0]), kk, qq, g, beta);
                const bfloat y1 = split_step_row(st1, float(vn0[1]), kk, qq, g, beta);
                const bfloat y2 = split_step_row(st2, float(vn0[2]), kk, qq, g, beta);
                const bfloat y3 = split_step_row(st3, float(vn0[3]), kk, qq, g, beta);
                if (lane == 0u) {
                    const size_t y_off = (size_t(t) * size_t(HV) + size_t(hv_idx)) * 128u + size_t(dv_base);
                    *reinterpret_cast<device vec<bfloat, 4>*>(y_out_b + y_off) = vec<bfloat, 4>(y0, y1, y2, y3);
                }
            }

            device bfloat* state_out_b = reinterpret_cast<device bfloat*>(b.qs__op_state_out) +
                size_t(b_idx) * size_t(HV) * 128u * 128u;
            split_store_st4(state_out_b, hv_idx, dv_base, lane, 0u, st0);
            split_store_st4(state_out_b, hv_idx, dv_base, lane, 1u, st1);
            split_store_st4(state_out_b, hv_idx, dv_base, lane, 2u, st2);
            split_store_st4(state_out_b, hv_idx, dv_base, lane, 3u, st3);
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
