// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Single-Dispatch Linear GDN Decode Core (`GdnDecode1DispCore`) and hooks.
//
// Fused single-dispatch linear decode (`tnx_gdn_decode_1disp_strided`, `EPI_MODE == 11`,
// `FUSE_AB == 0, STATE_OUT == 1, OUT_I8 == 0, LINEAR == 1, LAZY_COMMIT == 0`):
//   conv1d(k=4) + SiLU + Q/K L2-RMSNorm + a/b softplus/exp/sigmoid + linear state recurrence
//   + per-head RMSNorm(128) * norm_w * sigmoid(z) + SplitMix64 + H=256 FWHT -> x_rot [TL, 4096],
//   conv_out [1, 3, 8192], state_out [1, 32, 128, 128].
//
// Compile-time `TL` specialization via loader hooks (`kTl = 1` for `L93`, `kTl = 8` for `L203`):
//   - Shrinks threadgroup SMEM from 12,480 B to exact `TL * 1040 B` (`1,040 B` for TL=1, `8,320 B` for TL=8).
//   - Eliminates runtime loop overhead in Stages 1, 2, 4 (all single-pass for TL <= 8) and fixes the
//     Stage 3 recurrence trip count at compile time (straight-line for TL=1, fixed 8 for TL=8).
//
// Exact 0-ULP equivalence with verbatim `src/qwen4/epilogue.metal` (`EPI_MODE == 11, FUSE_AB == 0,
// STATE_OUT == 1, LINEAR == 1`). Zero user private stack allocas (scalar/vector SSA registers only).
//
// Swappable KGDAG slots (zero direct buffer accesses in core):
//   - `Binding::in_t`:
//       * `GdnDecode1DispBf16Tl1Loader`       (`StT=bfloat, ALogT=bfloat, TL=1, DV_SPLIT=1`, served row L93)
//       * `GdnDecode1DispBf16Tl8Loader`       (`StT=bfloat, ALogT=bfloat, TL=8, DV_SPLIT=1`, served row L203)
//       * `GdnDecode1DispSplit4Bf16Tl1Loader` (`StT=bfloat, ALogT=bfloat, TL=1, DV_SPLIT=4`, 128-TG split-DV)
//       * `GdnDecode1DispSplit4Bf16Tl8Loader` (`StT=bfloat, ALogT=bfloat, TL=8, DV_SPLIT=4`, 128-TG split-DV)
//   - `Binding::store_t`:
//       * `GdnDecode1DispBf16Store`           (`StT=bfloat`, 1-disp `x_rot` + `conv_out` + `state_out`)
//       * `GdnDecode1DispSplitYBf16Store`     (`StT=bfloat`, split-DV `y_out` + `conv_out` + `state_out`)
//
// Grid:
//   - `DV_SPLIT == 1`: `(1, HV / 2, B)` = `(1, 16, B)`, TG: `(32, 32, 1)` (32 SGs/TG)
//   - `DV_SPLIT == 4`: `(4, HV, B)` = `(4, 32, B)` (128 TGs), TG: `(32, 8, 1)` (8 SGs/TG, 4 DV rows/SG)
//     followed by `GdnNormGateRotCore` for 0-ULP bit-exact Stage 4 (`x_rot`).
// Requires `qs_kernel.h` and `SIGN_LUT_HEADER` (`tnx_sign_mask8`) prepended at build time.

#ifndef QS_GDN_DECODE_1DISP_CORE_QKH_HPP
#define QS_GDN_DECODE_1DISP_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#if !defined(TNX_GDN_HK) || !defined(TNX_GDN_HV) || !defined(TNX_GDN_DK) || !defined(TNX_GDN_DV) || !defined(TNX_GDN_CONV_DIM) || !defined(TNX_GDN_CONV_TAPS) || !defined(TNX_GDN_CONV_STATE_ROWS) || !defined(TNX_GDN_DECODE_1DISP_ROW_SMEM_BYTES)
#error "TNX_GDN_* constants must be defined by turbonax-fusion-gen from groups/gdn/src/graphs.zig"
#endif

static_assert(TNX_GDN_HK == 16 && TNX_GDN_HV == 32 && TNX_GDN_DK == 128 && TNX_GDN_DV == 128, "GdnDecode1DispCore requires HK=16, HV=32, DK=128, DV=128");
static_assert(TNX_GDN_CONV_DIM == 8192 && TNX_GDN_CONV_TAPS == 4 && TNX_GDN_CONV_STATE_ROWS == 3, "GdnDecode1DispCore requires C=8192, CONV_TAPS=4, CONV_STATE_ROWS=3");
static_assert(TNX_GDN_DECODE_1DISP_ROW_SMEM_BYTES == 1040u, "GdnDecode1DispCore requires ROW_SMEM_BYTES == 1040");

namespace qs_hooks {

template <bool StateIsF32, bool ALogIsF32, int kTlVal, int kDvSplitVal = 1>
struct GdnDecode1DispLoader {
    static_assert(kTlVal >= 1 && kTlVal <= 16, "GdnDecode1DispLoader requires kTl in 1..16");
    static_assert(kDvSplitVal == 1 || kDvSplitVal == 4, "GdnDecode1DispLoader requires kDvSplit in {1, 4}");
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kHk = TNX_GDN_HK;
    QS_STATIC_CONSTEXPR int kHv = TNX_GDN_HV;
    QS_STATIC_CONSTEXPR int kConvDim = TNX_GDN_CONV_DIM;
    QS_STATIC_CONSTEXPR int kTl = kTlVal;
    QS_STATIC_CONSTEXPR int kDvSplit = kDvSplitVal;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_qkv[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> loadConvTap4(
        QS_CONST_REF(Bindings) b,
        uint b_idx,
        uint qs_stride,
        int w_row,
        uint ch_base
    ) {
        if (w_row < 3) {
            const device bfloat* cs = reinterpret_cast<const device bfloat*>(b.qs__op_conv_state) +
                size_t(b_idx) * size_t(3) * size_t(kConvDim);
            return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(cs + size_t(w_row) * size_t(kConvDim) + ch_base);
        }
        const device bfloat* qkv = reinterpret_cast<const device bfloat*>(b.qs__op_qkv) +
            size_t(b_idx) * size_t(kTl) * size_t(qs_stride);
        return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(qkv + size_t(w_row - 3) * size_t(qs_stride) + ch_base);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> loadConvW4(
        QS_CONST_REF(Bindings) b,
        uint ch
    ) {
        const device bfloat* cw = reinterpret_cast<const device bfloat*>(b.qs__op_conv_w);
        return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(cw + size_t(ch) * 4u);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadQScale(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_q_scale)[0];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadKScale(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_k_scale)[0];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadAIn(
        QS_CONST_REF(Bindings) b,
        uint b_idx,
        uint ab_stride,
        uint a_off,
        int t_ab,
        uint h_ab
    ) {
        const device bfloat* a_in = reinterpret_cast<const device bfloat*>(b.qs__op_a_in) +
            size_t(b_idx) * size_t(kTl) * size_t(ab_stride);
        return a_in[size_t(t_ab) * size_t(ab_stride) + size_t(a_off) + h_ab];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadBIn(
        QS_CONST_REF(Bindings) b,
        uint b_idx,
        uint ab_stride,
        uint b_off,
        int t_ab,
        uint h_ab
    ) {
        const device bfloat* b_in = reinterpret_cast<const device bfloat*>(b.qs__op_b_in) +
            size_t(b_idx) * size_t(kTl) * size_t(ab_stride);
        return b_in[size_t(t_ab) * size_t(ab_stride) + size_t(b_off) + h_ab];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadALog(QS_CONST_REF(Bindings) b, uint h_ab) {
        if constexpr (ALogIsF32) {
            return reinterpret_cast<const device float*>(b.qs__op_a_log)[h_ab];
        } else {
            return float(reinterpret_cast<const device bfloat*>(b.qs__op_a_log)[h_ab]);
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadDtBias(QS_CONST_REF(Bindings) b, uint h_ab) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_dt_bias)[h_ab]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float4 loadState4(
        QS_CONST_REF(Bindings) b,
        uint b_idx,
        uint hv_idx,
        uint dv_row,
        uint lane
    ) {
        const size_t base = ((size_t(b_idx) * size_t(kHv) + size_t(hv_idx)) * 128u + size_t(dv_row)) * 128u + size_t(lane) * 4u;
        if constexpr (StateIsF32) {
            const device float* st = reinterpret_cast<const device float*>(b.qs__op_state_in);
            return *reinterpret_cast<const device float4*>(st + base);
        } else {
            const device bfloat* st = reinterpret_cast<const device bfloat*>(b.qs__op_state_in);
            const metal::vec<bfloat, 4> s4 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(st + base);
            return float4(float(s4[0]), float(s4[1]), float(s4[2]), float(s4[3]));
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadZNorm8(
        QS_CONST_REF(Bindings) b,
        uint b_idx,
        int m,
        int h,
        uint z_off_base,
        uint z_stride,
        uint d_base,
        thread metal::vec<bfloat, 4>& z0,
        thread metal::vec<bfloat, 4>& z1,
        thread metal::vec<bfloat, 4>& nw0,
        thread metal::vec<bfloat, 4>& nw1
    ) {
        const device bfloat* z_buf = reinterpret_cast<const device bfloat*>(b.qs__op_z_buf) +
            size_t(b_idx) * size_t(kTl) * size_t(z_stride);
        const device bfloat* norm_w = reinterpret_cast<const device bfloat*>(b.qs__op_norm_w);
        const size_t z_off = size_t(m) * size_t(z_stride) + size_t(z_off_base) + size_t(h) * 128u + size_t(d_base);
        z0 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(z_buf + z_off);
        z1 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(z_buf + z_off + 4u);
        nw0 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(norm_w + d_base);
        nw1 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(norm_w + d_base + 4u);
    }
#endif
};

struct GdnDecode1DispBf16Tl1Loader {
    typedef GdnDecode1DispLoader<false, false, 1> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
};

struct GdnDecode1DispBf16Tl8Loader {
    typedef GdnDecode1DispLoader<false, false, 8> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
};

struct GdnDecode1DispSplit4Bf16Tl1Loader {
    typedef GdnDecode1DispLoader<false, false, 1, 4> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
};

struct GdnDecode1DispSplit4Bf16Tl8Loader {
    typedef GdnDecode1DispLoader<false, false, 8, 4> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
};

template <bool StateIsF32>
struct GdnDecode1DispStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_x_rot[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE float4 roundState4(float4 s) {
        if constexpr (StateIsF32) {
            return s;
        } else {
            const metal::vec<bfloat, 4> sr = metal::vec<bfloat, 4>(bfloat(s.x), bfloat(s.y), bfloat(s.z), bfloat(s.w));
            return float4(float(sr[0]), float(sr[1]), float(sr[2]), float(sr[3]));
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeConvOut4(
        QS_CONST_REF(Bindings) b,
        uint b_idx,
        int r,
        uint ch_base,
        metal::vec<bfloat, 4> val
    ) {
        device bfloat* co = reinterpret_cast<device bfloat*>(b.qs__op_conv_out) +
            size_t(b_idx) * size_t(3) * size_t(TNX_GDN_CONV_DIM);
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(co + size_t(r) * size_t(TNX_GDN_CONV_DIM) + ch_base) = val;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeState4(
        QS_CONST_REF(Bindings) b,
        uint b_idx,
        uint hv_idx,
        uint dv_row,
        uint lane,
        float4 s
    ) {
        const size_t base = ((size_t(b_idx) * size_t(TNX_GDN_HV) + size_t(hv_idx)) * 128u + size_t(dv_row)) * 128u + size_t(lane) * 4u;
        if constexpr (StateIsF32) {
            device float* so = reinterpret_cast<device float*>(b.qs__op_state_out);
            *reinterpret_cast<device float4*>(so + base) = s;
        } else {
            device bfloat* so = reinterpret_cast<device bfloat*>(b.qs__op_state_out);
            *reinterpret_cast<device metal::vec<bfloat, 4>*>(so + base) =
                metal::vec<bfloat, 4>(bfloat(s.x), bfloat(s.y), bfloat(s.z), bfloat(s.w));
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeXRot8(
        QS_CONST_REF(Bindings) b,
        uint b_idx,
        int tl,
        int m,
        size_t k_blk,
        float v0,
        float v1,
        float v2,
        float v3,
        float v4,
        float v5,
        float v6,
        float v7
    ) {
        device bfloat* x_rot = reinterpret_cast<device bfloat*>(b.qs__op_x_rot) +
            size_t(b_idx) * size_t(tl) * size_t(TNX_GDN_HV * 128);
        const size_t out_off = size_t(m) * size_t(TNX_GDN_HV * 128) + k_blk;
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(x_rot + out_off) =
            metal::vec<bfloat, 4>(bfloat(v0), bfloat(v1), bfloat(v2), bfloat(v3));
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(x_rot + out_off + 4u) =
            metal::vec<bfloat, 4>(bfloat(v4), bfloat(v5), bfloat(v6), bfloat(v7));
    }
#endif
};

struct GdnDecode1DispBf16Store {
    typedef GdnDecode1DispStore<false> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) { return Impl::apply(v, ctx); }
};

struct GdnDecode1DispSplitYBf16Store {
    struct Impl {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        static QS_DEVICE QS_FORCEINLINE float4 roundState4(float4 s) {
            return GdnDecode1DispStore<false>::roundState4(s);
        }

        template <typename Bindings>
        static QS_DEVICE QS_FORCEINLINE void storeConvOut4(
            QS_CONST_REF(Bindings) b,
            uint b_idx,
            int r,
            uint ch_base,
            metal::vec<bfloat, 4> val
        ) {
            GdnDecode1DispStore<false>::storeConvOut4(b, b_idx, r, ch_base, val);
        }

        template <typename Bindings>
        static QS_DEVICE QS_FORCEINLINE void storeState4(
            QS_CONST_REF(Bindings) b,
            uint b_idx,
            uint hv_idx,
            uint dv_row,
            uint lane,
            float4 s
        ) {
            GdnDecode1DispStore<false>::storeState4(b, b_idx, hv_idx, dv_row, lane, s);
        }

        template <typename Bindings>
        static QS_DEVICE QS_FORCEINLINE device bfloat* yOutBatchBase(
            QS_CONST_REF(Bindings) b,
            uint b_idx,
            int tl,
            uint hv_idx,
            uint dv_base
        ) {
            return reinterpret_cast<device bfloat*>(b.qs__op_y_out) +
                (size_t(b_idx) * size_t(tl) * size_t(TNX_GDN_HV) + size_t(hv_idx)) * 128u + size_t(dv_base);
        }

        static QS_DEVICE QS_FORCEINLINE void storeYOut4At(
            device bfloat* y_out_b,
            int t,
            metal::vec<bfloat, 4> y4
        ) {
            *reinterpret_cast<device metal::vec<bfloat, 4>*>(
                y_out_b + uint(t) * uint(TNX_GDN_HV * 128)) = y4;
        }
#endif
    };

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_y_out[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx] = out;
        return out;
    }
};

} // namespace qs_hooks

namespace qs_cores {

template <typename StoreT>
struct qs_gdn_d1d_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_gdn_d1d_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

struct GdnDecode1DispCore {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <int TL, int DV_TILE>
    struct Decode1DispSplitSmem {
        bfloat q_smem[TL][128];
        bfloat k_smem[TL][128];
        bfloat v_smem[TL][DV_TILE];
        float g_smem[TL];
        float b_smem[TL];
    };

    template <typename InLoader, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat split_conv_silu_elem(
        QS_CONST_REF(Bindings) b,
        uint ch_base,
        uint i,
        metal::vec<bfloat, 4> tap0,
        metal::vec<bfloat, 4> tap1,
        metal::vec<bfloat, 4> tap2,
        metal::vec<bfloat, 4> tap3
    ) {
        const metal::vec<bfloat, 4> cw = InLoader::loadConvW4(b, ch_base + i);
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

    template <typename InLoader, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat split_conv_silu_qk_elem(
        QS_CONST_REF(Bindings) b,
        uint ch_base,
        uint i,
        metal::vec<bfloat, 4> tap0,
        metal::vec<bfloat, 4> tap1,
        metal::vec<bfloat, 4> tap2,
        metal::vec<bfloat, 4> tap3,
        thread float& sumsq
    ) {
        const bfloat act_v = split_conv_silu_elem<InLoader>(b, ch_base, i, tap0, tap1, tap2, tap3);
        const float vf = float(act_v);
        sumsq += vf * vf;
        return act_v;
    }

    template <typename InLoader, typename Store, int HK, int TL, int DV_TILE, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void split_run_stage1_job(
        QS_CONST_REF(Bindings) b,
        threadgroup Decode1DispSplitSmem<TL, DV_TILE>& smem,
        uint b_idx,
        uint qs_stride,
        uint hk_idx,
        uint hv_idx,
        uint dv_tile,
        uint lane,
        int t,
        int jc
    ) {
        if (jc < 2) {
            const uint cb = (jc == 0) ? (hk_idx * 128u) : (uint(HK * 128) + hk_idx * 128u);
            const uint ch_base = cb + lane * 4u;
            const metal::vec<bfloat, 4> tap0 = InLoader::loadConvTap4(b, b_idx, qs_stride, t + 0, ch_base);
            const metal::vec<bfloat, 4> tap1 = InLoader::loadConvTap4(b, b_idx, qs_stride, t + 1, ch_base);
            const metal::vec<bfloat, 4> tap2 = InLoader::loadConvTap4(b, b_idx, qs_stride, t + 2, ch_base);
            const metal::vec<bfloat, 4> tap3 = InLoader::loadConvTap4(b, b_idx, qs_stride, t + 3, ch_base);

            if (t == 0 && dv_tile == 0u && (hv_idx & 1u) == 0u) {
                if constexpr (TL == 1) {
                    Store::storeConvOut4(b, b_idx, 0, ch_base, tap1);
                    Store::storeConvOut4(b, b_idx, 1, ch_base, tap2);
                    Store::storeConvOut4(b, b_idx, 2, ch_base, tap3);
                } else {
                    Store::storeConvOut4(b, b_idx, 0, ch_base, InLoader::loadConvTap4(b, b_idx, qs_stride, TL + 0, ch_base));
                    Store::storeConvOut4(b, b_idx, 1, ch_base, InLoader::loadConvTap4(b, b_idx, qs_stride, TL + 1, ch_base));
                    Store::storeConvOut4(b, b_idx, 2, ch_base, InLoader::loadConvTap4(b, b_idx, qs_stride, TL + 2, ch_base));
                }
            }

            float sumsq = 0.0f;
            const bfloat act0 = split_conv_silu_qk_elem<InLoader>(b, ch_base, 0u, tap0, tap1, tap2, tap3, sumsq);
            const bfloat act1 = split_conv_silu_qk_elem<InLoader>(b, ch_base, 1u, tap0, tap1, tap2, tap3, sumsq);
            const bfloat act2 = split_conv_silu_qk_elem<InLoader>(b, ch_base, 2u, tap0, tap1, tap2, tap3, sumsq);
            const bfloat act3 = split_conv_silu_qk_elem<InLoader>(b, ch_base, 3u, tap0, tap1, tap2, tap3, sumsq);

            sumsq = metal::simd_sum(sumsq);
            const float inv = metal::precise::rsqrt(sumsq / 128.0f + 1e-6f);
            const bfloat scale = (jc == 0) ? InLoader::loadQScale(b) : InLoader::loadKScale(b);
            const metal::vec<bfloat, 4> qkv_v = metal::vec<bfloat, 4>(
                scale * bfloat(1) * bfloat(float(act0) * inv),
                scale * bfloat(1) * bfloat(float(act1) * inv),
                scale * bfloat(1) * bfloat(float(act2) * inv),
                scale * bfloat(1) * bfloat(float(act3) * inv));
            threadgroup bfloat* sm = (jc == 0) ? smem.q_smem[t] : smem.k_smem[t];
            *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(sm + lane * 4u) = qkv_v;
        } else if (lane < uint(DV_TILE / 4)) {
            const uint ch_base = uint(2 * HK * 128) + hv_idx * 128u + dv_tile * uint(DV_TILE) + lane * 4u;
            const metal::vec<bfloat, 4> tap0 = InLoader::loadConvTap4(b, b_idx, qs_stride, t + 0, ch_base);
            const metal::vec<bfloat, 4> tap1 = InLoader::loadConvTap4(b, b_idx, qs_stride, t + 1, ch_base);
            const metal::vec<bfloat, 4> tap2 = InLoader::loadConvTap4(b, b_idx, qs_stride, t + 2, ch_base);
            const metal::vec<bfloat, 4> tap3 = InLoader::loadConvTap4(b, b_idx, qs_stride, t + 3, ch_base);

            if (t == 0) {
                if constexpr (TL == 1) {
                    Store::storeConvOut4(b, b_idx, 0, ch_base, tap1);
                    Store::storeConvOut4(b, b_idx, 1, ch_base, tap2);
                    Store::storeConvOut4(b, b_idx, 2, ch_base, tap3);
                } else {
                    Store::storeConvOut4(b, b_idx, 0, ch_base, InLoader::loadConvTap4(b, b_idx, qs_stride, TL + 0, ch_base));
                    Store::storeConvOut4(b, b_idx, 1, ch_base, InLoader::loadConvTap4(b, b_idx, qs_stride, TL + 1, ch_base));
                    Store::storeConvOut4(b, b_idx, 2, ch_base, InLoader::loadConvTap4(b, b_idx, qs_stride, TL + 2, ch_base));
                }
            }

            const bfloat v0 = split_conv_silu_elem<InLoader>(b, ch_base, 0u, tap0, tap1, tap2, tap3);
            const bfloat v1 = split_conv_silu_elem<InLoader>(b, ch_base, 1u, tap0, tap1, tap2, tap3);
            const bfloat v2 = split_conv_silu_elem<InLoader>(b, ch_base, 2u, tap0, tap1, tap2, tap3);
            const bfloat v3 = split_conv_silu_elem<InLoader>(b, ch_base, 3u, tap0, tap1, tap2, tap3);
            *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(smem.v_smem[t] + lane * 4u) =
                metal::vec<bfloat, 4>(v0, v1, v2, v3);
        }
    }

    template <typename InLoader, int TL, int DV_TILE, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void split_run_stage2_ab(
        QS_CONST_REF(Bindings) b,
        threadgroup Decode1DispSplitSmem<TL, DV_TILE>& smem,
        uint b_idx,
        uint ab_stride,
        uint a_off,
        uint b_off,
        uint hv_idx,
        int t_ab
    ) {
        const bfloat av = InLoader::loadAIn(b, b_idx, ab_stride, a_off, t_ab, hv_idx);
        const bfloat bv = InLoader::loadBIn(b, b_idx, ab_stride, b_off, t_ab, hv_idx);
        const float ea = metal::precise::exp(InLoader::loadALog(b, hv_idx));
        const bfloat abv = bfloat(metal::fabs(float(bv)));
        const bfloat by = bfloat(1) / (bfloat(1) + bfloat(metal::exp(float(abv))));
        const bfloat bsig = (bv < bfloat(0)) ? by : (bfloat(1) - by);
        const float apd = float(av) + InLoader::loadDtBias(b, hv_idx);
        float sp;
        if (apd > 20.0f) {
            sp = apd;
        } else {
            const float ex = metal::precise::exp(apd);
            const float xp1 = 1.0f + ex;
            if (xp1 == 1.0f) {
                sp = ex;
            } else {
                sp = ex * (metal::log(xp1) / (xp1 - 1.0f));
            }
        }
        smem.g_smem[t_ab] = metal::precise::exp(-(ea * sp));
        smem.b_smem[t_ab] = float(bsig);
    }

    template <typename Store>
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
        st = Store::roundState4(st);
        return bfloat(out);
    }
#endif

    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        typedef typename Binding::in_t::Impl InLoader;
        if constexpr (InLoader::kDvSplit == 1) {
            return qs_u32(InLoader::kTl) * TNX_GDN_DECODE_1DISP_ROW_SMEM_BYTES;
        } else {
            constexpr qs_u32 dv_tile = qs_u32(TNX_GDN_DV / InLoader::kDvSplit);
            constexpr qs_u32 row_bytes = qs_u32(TNX_GDN_DK) * 2u + qs_u32(TNX_GDN_DK) * 2u + dv_tile * 2u + 8u;
            return ((qs_u32(InLoader::kTl) * row_bytes + 15u) / 16u) * 16u;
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
        typedef typename Binding::in_t::Impl InLoader;
        typedef typename qs_gdn_d1d_unwrap_store<typename Binding::store_t>::type::Impl Store;

        if constexpr (InLoader::kDvSplit == 1) {
        constexpr int HK = InLoader::kHk; // 16
        constexpr int HV = InLoader::kHv; // 32
        constexpr int GRP = HV / HK; // 2
        constexpr int TL = InLoader::kTl; // compile-time 1 or 8
        constexpr int JOBS_PER_T = 4;
        constexpr int TG_SG = 32;

        const uint lane = QS_HW_LANE_ID();
        const uint sgid = QS_HW_WARP_ID();
        const int blk = (int)QS_BLOCK_IDX_Y();
        const uint b_idx = QS_BLOCK_IDX_Z();

        const uint qs_stride = p.qs__op_qs_stride;
        const uint ab_stride = p.qs__op_ab_stride;
        const uint a_off = p.qs__op_a_off;
        const uint b_off = p.qs__op_b_off;
        const uint z_off = p.qs__op_z_off;
        const uint z_stride = p.qs__op_z_stride;
        const float eps = as_type<float>(p.qs__op_eps_bits);

        const uint hv0 = uint(blk) * 2u;
        const uint h_local = sgid >> 4;
        const uint hv_idx = hv0 + h_local;
        const uint dv_base = (sgid & 15u) * 8u;

        struct Decode1DispSmem {
            bfloat q_smem[TL][128];
            bfloat k_smem[TL][128];
            bfloat v_smem[TL][256];
            float g_smem[TL][2];
            float b_smem[TL][2];
        };
        static_assert(sizeof(Decode1DispSmem) == qs_u32(TL) * TNX_GDN_DECODE_1DISP_ROW_SMEM_BYTES, "Decode1DispSmem must match TL * ROW_SMEM_BYTES");
        threadgroup Decode1DispSmem& smem = *reinterpret_cast<threadgroup Decode1DispSmem*>(qs__tg_smem);

        // Stage 1: Conv1d(k=4) + SiLU + Q/K RMSNorm + trailing conv_out write
        auto run_stage1_job = [&](int t, int jc) __attribute__((always_inline)) {
            const int comp = (jc < 2) ? jc : 2;
            const uint slot = (jc < 2) ? 0u : uint(jc - 2);
            const uint h_head = (jc < 2) ? (hv0 / uint(GRP)) : (hv0 + slot);
            const uint cb = (comp == 0) ? (h_head * 128u) : ((comp == 1) ? (uint(HK * 128) + h_head * 128u) : (uint(2 * HK * 128) + h_head * 128u));
            const uint ch_base = cb + lane * 4u;

            const metal::vec<bfloat, 4> tap0 = InLoader::loadConvTap4(b, b_idx, qs_stride, t + 0, ch_base);
            const metal::vec<bfloat, 4> tap1 = InLoader::loadConvTap4(b, b_idx, qs_stride, t + 1, ch_base);
            const metal::vec<bfloat, 4> tap2 = InLoader::loadConvTap4(b, b_idx, qs_stride, t + 2, ch_base);
            const metal::vec<bfloat, 4> tap3 = InLoader::loadConvTap4(b, b_idx, qs_stride, t + 3, ch_base);

            if (t == 0) {
                if constexpr (TL == 1) {
                    // For TL=1, sr = {1, 2, 3} == {t+1, t+2, t+3}, reusing already-loaded taps (0-ULP).
                    Store::storeConvOut4(b, b_idx, 0, ch_base, tap1);
                    Store::storeConvOut4(b, b_idx, 1, ch_base, tap2);
                    Store::storeConvOut4(b, b_idx, 2, ch_base, tap3);
                } else {
                    Store::storeConvOut4(b, b_idx, 0, ch_base, InLoader::loadConvTap4(b, b_idx, qs_stride, TL + 0, ch_base));
                    Store::storeConvOut4(b, b_idx, 1, ch_base, InLoader::loadConvTap4(b, b_idx, qs_stride, TL + 1, ch_base));
                    Store::storeConvOut4(b, b_idx, 2, ch_base, InLoader::loadConvTap4(b, b_idx, qs_stride, TL + 2, ch_base));
                }
            }

            float sumsq = 0.0f;
            auto conv_silu_lane = [&](uint i) __attribute__((always_inline)) -> bfloat {
                const metal::vec<bfloat, 4> cw = InLoader::loadConvW4(b, ch_base + i);
                float acc = 0.0f;
                acc += float(tap0[i]) * float(cw[0]);
                acc += float(tap1[i]) * float(cw[1]);
                acc += float(tap2[i]) * float(cw[2]);
                acc += float(tap3[i]) * float(cw[3]);
                const bfloat conv = bfloat(acc);
                const bfloat ac = bfloat(metal::fabs(float(conv)));
                const bfloat sy = bfloat(1) / (bfloat(1) + bfloat(metal::exp(float(ac))));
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
                sumsq = metal::simd_sum(sumsq);
                const float inv = metal::precise::rsqrt(sumsq / 128.0f + 1e-6f);
                const bfloat scale = (comp == 0) ? InLoader::loadQScale(b) : InLoader::loadKScale(b);
                const metal::vec<bfloat, 4> qkv_v = metal::vec<bfloat, 4>(
                    scale * bfloat(1) * bfloat(float(act0) * inv),
                    scale * bfloat(1) * bfloat(float(act1) * inv),
                    scale * bfloat(1) * bfloat(float(act2) * inv),
                    scale * bfloat(1) * bfloat(float(act3) * inv));
                threadgroup bfloat* sm = (comp == 0) ? smem.q_smem[t] : smem.k_smem[t];
                *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(sm + lane * 4u) = qkv_v;
            } else {
                threadgroup bfloat* vm = smem.v_smem[t] + size_t(slot) * 128u;
                *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(vm + lane * 4u) =
                    metal::vec<bfloat, 4>(act0, act1, act2, act3);
            }
        };

        if constexpr (TL == 1) {
            if (sgid < uint(JOBS_PER_T)) {
                run_stage1_job(0, int(sgid));
            }
        } else if constexpr (TL * JOBS_PER_T == TG_SG) {
            run_stage1_job(int(sgid) / JOBS_PER_T, int(sgid) % JOBS_PER_T);
        } else if constexpr (TL * JOBS_PER_T < TG_SG) {
            if (sgid < uint(TL * JOBS_PER_T)) {
                run_stage1_job(int(sgid) / JOBS_PER_T, int(sgid) % JOBS_PER_T);
            }
        } else {
            for (int job = int(sgid); job < TL * JOBS_PER_T; job += TG_SG) {
                run_stage1_job(job / JOBS_PER_T, job % JOBS_PER_T);
            }
        }

        // Stage 2: A/B decay + beta
        if (lane == 0u) {
            auto run_stage2_ab = [&](int t_ab, uint h_loc) __attribute__((always_inline)) {
                const uint h_ab = hv0 + h_loc;
                const bfloat av = InLoader::loadAIn(b, b_idx, ab_stride, a_off, t_ab, h_ab);
                const bfloat bv = InLoader::loadBIn(b, b_idx, ab_stride, b_off, t_ab, h_ab);
                const float ea = metal::precise::exp(InLoader::loadALog(b, h_ab));
                const bfloat abv = bfloat(metal::fabs(float(bv)));
                const bfloat by = bfloat(1) / (bfloat(1) + bfloat(metal::exp(float(abv))));
                const bfloat bsig = (bv < bfloat(0)) ? by : (bfloat(1) - by);
                const float apd = float(av) + InLoader::loadDtBias(b, h_ab);
                float sp;
                if (apd > 20.0f) {
                    sp = apd;
                } else {
                    const float ex = metal::precise::exp(apd);
                    const float xp1 = 1.0f + ex;
                    if (xp1 == 1.0f) {
                        sp = ex;
                    } else {
                        sp = ex * (metal::log(xp1) / (xp1 - 1.0f));
                    }
                }
                smem.g_smem[t_ab][h_loc] = metal::precise::exp(-(ea * sp));
                smem.b_smem[t_ab][h_loc] = float(bsig);
            };
            if constexpr (TL == 1) {
                if (sgid < 2u) {
                    run_stage2_ab(0, sgid);
                }
            } else if constexpr (2 * TL <= TG_SG) {
                if (sgid < uint(2 * TL)) {
                    run_stage2_ab(int(sgid >> 1), sgid & 1u);
                }
            } else {
                for (uint ab_idx = sgid; ab_idx < uint(2 * TL); ab_idx += uint(TG_SG)) {
                    run_stage2_ab(int(ab_idx >> 1), ab_idx & 1u);
                }
            }
        }

        // Stage 3: Prefetch 8 state rows into SSA float4 registers, barrier, linear recurrence, store state_out
        float4 st0 = InLoader::loadState4(b, b_idx, hv_idx, dv_base + 0u, lane);
        float4 st1 = InLoader::loadState4(b, b_idx, hv_idx, dv_base + 1u, lane);
        float4 st2 = InLoader::loadState4(b, b_idx, hv_idx, dv_base + 2u, lane);
        float4 st3 = InLoader::loadState4(b, b_idx, hv_idx, dv_base + 3u, lane);
        float4 st4 = InLoader::loadState4(b, b_idx, hv_idx, dv_base + 4u, lane);
        float4 st5 = InLoader::loadState4(b, b_idx, hv_idx, dv_base + 5u, lane);
        float4 st6 = InLoader::loadState4(b, b_idx, hv_idx, dv_base + 6u, lane);
        float4 st7 = InLoader::loadState4(b, b_idx, hv_idx, dv_base + 7u, lane);

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (int t = 0; t < TL; ++t) {
            const metal::vec<bfloat, 4> kt = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(smem.k_smem[t] + lane * 4u);
            const metal::vec<bfloat, 4> qt = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(smem.q_smem[t] + lane * 4u);
            const float4 kk = float4(float(kt[0]), float(kt[1]), float(kt[2]), float(kt[3]));
            const float4 qq = float4(float(qt[0]), float(qt[1]), float(qt[2]), float(qt[3]));
            const float g = smem.g_smem[t][h_local];
            const float beta = smem.b_smem[t][h_local];
            const metal::vec<bfloat, 4> vn0 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(smem.v_smem[t] + h_local * 128u + dv_base);
            const metal::vec<bfloat, 4> vn1 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(smem.v_smem[t] + h_local * 128u + dv_base + 4u);

            auto step_row = [&](thread float4& st, float vt_r, uint r_off) __attribute__((always_inline)) {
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
                if (lane == 0u) smem.v_smem[t][h_local * 128u + dv_base + r_off] = bfloat(out);
                st = Store::roundState4(st);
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

        Store::storeState4(b, b_idx, hv_idx, dv_base + 0u, lane, st0);
        Store::storeState4(b, b_idx, hv_idx, dv_base + 1u, lane, st1);
        Store::storeState4(b, b_idx, hv_idx, dv_base + 2u, lane, st2);
        Store::storeState4(b, b_idx, hv_idx, dv_base + 3u, lane, st3);
        Store::storeState4(b, b_idx, hv_idx, dv_base + 4u, lane, st4);
        Store::storeState4(b, b_idx, hv_idx, dv_base + 5u, lane, st5);
        Store::storeState4(b, b_idx, hv_idx, dv_base + 6u, lane, st6);
        Store::storeState4(b, b_idx, hv_idx, dv_base + 7u, lane, st7);

        // Stage 4: Barrier + fused per-head RMSNorm(128) * norm_w * sigmoid(z) + SplitMix64 + FWHT256 -> x_rot
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        auto run_stage4_row = [&](int m) __attribute__((always_inline)) {
            const uint half_sg = lane >> 4;
            const uint sub = lane & 15u;
            const int h = blk * 2 + int(half_sg);
            const uint d_base = sub * 8u;

            const size_t y_tg_off = size_t(half_sg) * 128u + size_t(d_base);
            const metal::vec<bfloat, 4> y0 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(smem.v_smem[m] + y_tg_off);
            const metal::vec<bfloat, 4> y1 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(smem.v_smem[m] + y_tg_off + 4u);
            metal::vec<bfloat, 4> z0, z1, nw0, nw1;
            InLoader::loadZNorm8(b, b_idx, m, h, z_off, z_stride, d_base, z0, z1, nw0, nw1);

            const float yf0 = float(y0[0]); const float yf4 = float(y1[0]);
            const float yf1 = float(y0[1]); const float yf5 = float(y1[1]);
            const float yf2 = float(y0[2]); const float yf6 = float(y1[2]);
            const float yf3 = float(y0[3]); const float yf7 = float(y1[3]);

            float sum_sq = 0.0f;
            sum_sq = metal::fma(yf0, yf0, sum_sq);
            sum_sq = metal::fma(yf4, yf4, sum_sq);
            sum_sq = metal::fma(yf1, yf1, sum_sq);
            sum_sq = metal::fma(yf5, yf5, sum_sq);
            sum_sq = metal::fma(yf2, yf2, sum_sq);
            sum_sq = metal::fma(yf6, yf6, sum_sq);
            sum_sq = metal::fma(yf3, yf3, sum_sq);
            sum_sq = metal::fma(yf7, yf7, sum_sq);

            sum_sq += metal::simd_shuffle_xor(sum_sq, ushort(1));
            sum_sq += metal::simd_shuffle_xor(sum_sq, ushort(2));
            sum_sq += metal::simd_shuffle_xor(sum_sq, ushort(4));
            sum_sq += metal::simd_shuffle_xor(sum_sq, ushort(8));

            const float inv_rms = metal::rsqrt(sum_sq / 128.0f + eps);
            const size_t k_blk = size_t(blk) * 256u + size_t(lane) * 8u;
            const uint smask = tnx_sign_mask8(k_blk);

            auto lane_val = [&](float yv, bfloat nwv, bfloat zv, uint bit) __attribute__((always_inline)) -> float {
                const float n = float(bfloat(yv * inv_rms)) * float(nwv);
                const float g_sig = 1.0f / (1.0f + metal::exp(-float(zv)));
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
                const float o0 = metal::simd_shuffle_xor(v0, lb); v0 = hi ? (o0 - v0) : (v0 + o0);
                const float o1 = metal::simd_shuffle_xor(v1, lb); v1 = hi ? (o1 - v1) : (v1 + o1);
                const float o2 = metal::simd_shuffle_xor(v2, lb); v2 = hi ? (o2 - v2) : (v2 + o2);
                const float o3 = metal::simd_shuffle_xor(v3, lb); v3 = hi ? (o3 - v3) : (v3 + o3);
                const float o4 = metal::simd_shuffle_xor(v4, lb); v4 = hi ? (o4 - v4) : (v4 + o4);
                const float o5 = metal::simd_shuffle_xor(v5, lb); v5 = hi ? (o5 - v5) : (v5 + o5);
                const float o6 = metal::simd_shuffle_xor(v6, lb); v6 = hi ? (o6 - v6) : (v6 + o6);
                const float o7 = metal::simd_shuffle_xor(v7, lb); v7 = hi ? (o7 - v7) : (v7 + o7);
            };
            shuf_stage(1u);
            shuf_stage(2u);
            shuf_stage(4u);
            shuf_stage(8u);
            shuf_stage(16u);

            const float inv_s256 = as_type<float>(0x3D800000u);
            v0 *= inv_s256; v1 *= inv_s256; v2 *= inv_s256; v3 *= inv_s256;
            v4 *= inv_s256; v5 *= inv_s256; v6 *= inv_s256; v7 *= inv_s256;

            Store::storeXRot8(b, b_idx, TL, m, k_blk, v0, v1, v2, v3, v4, v5, v6, v7);
        };

        if constexpr (TL == 1) {
            if (sgid == 0u) {
                run_stage4_row(0);
            }
        } else if constexpr (TL <= TG_SG) {
            if (sgid < uint(TL)) {
                run_stage4_row(int(sgid));
            }
        } else {
            for (int m = int(sgid); m < TL; m += TG_SG) {
                run_stage4_row(m);
            }
        }
        } else {
            // Split-DV state recurrence (`DV_SPLIT == 4`, Grid `(4, HV, B)` = 128 TGs, TG `(32, 8, 1)` = 256).
            // Writes `y_out [TL, HV, 128]`, `conv_out [1, 3, 8192]`, `state_out [1, HV, 128, 128]`.
            // Paired with `GdnNormGateRotCore` for 0-ULP bit-exact Stage 4 (`x_rot`).
            constexpr int HK = InLoader::kHk; // 16
            constexpr int HV = InLoader::kHv; // 32
            constexpr int GRP = HV / HK; // 2
            constexpr int TL = InLoader::kTl; // 1 or 8
            constexpr int DV_SPLIT = InLoader::kDvSplit; // 4
            constexpr int DV_TILE = TNX_GDN_DV / DV_SPLIT; // 32
            constexpr int TG_SG = 8;
            constexpr int ROWS_PER_SG = DV_TILE / TG_SG; // 4
            static_assert(DV_TILE == 32 && ROWS_PER_SG == 4, "Split-DV GdnDecode1DispCore requires DV_TILE=32, ROWS_PER_SG=4");

            const uint lane = QS_HW_LANE_ID();
            const uint sgid = QS_HW_WARP_ID();
            const uint dv_tile = QS_BLOCK_IDX_X();
            const uint hv_idx = QS_BLOCK_IDX_Y();
            const uint b_idx = QS_BLOCK_IDX_Z();
            const uint hk_idx = hv_idx / uint(GRP);
            const uint dv_base = dv_tile * uint(DV_TILE) + sgid * uint(ROWS_PER_SG);

            const uint qs_stride = p.qs__op_qs_stride;
            const uint ab_stride = p.qs__op_ab_stride;
            const uint a_off = p.qs__op_a_off;
            const uint b_off = p.qs__op_b_off;

            static_assert(sizeof(Decode1DispSplitSmem<TL, DV_TILE>) <= smem_bytes<Binding>(), "Decode1DispSplitSmem exceeds smem_bytes");
            threadgroup Decode1DispSplitSmem<TL, DV_TILE>& smem =
                *reinterpret_cast<threadgroup Decode1DispSplitSmem<TL, DV_TILE>*>(qs__tg_smem);

            if constexpr (TL == 1) {
                if (sgid < 3u) {
                    split_run_stage1_job<InLoader, Store, HK, TL, DV_TILE>(
                        b, smem, b_idx, qs_stride, hk_idx, hv_idx, dv_tile, lane, 0, int(sgid));
                }
            } else {
                for (int job = int(sgid); job < TL * 3; job += TG_SG) {
                    split_run_stage1_job<InLoader, Store, HK, TL, DV_TILE>(
                        b, smem, b_idx, qs_stride, hk_idx, hv_idx, dv_tile, lane, job / 3, job % 3);
                }
            }

            if (lane == 0u) {
                if constexpr (TL == 1) {
                    if (sgid == 3u) {
                        split_run_stage2_ab<InLoader, TL, DV_TILE>(
                            b, smem, b_idx, ab_stride, a_off, b_off, hv_idx, 0);
                    }
                } else {
                    if (sgid < uint(TL)) {
                        split_run_stage2_ab<InLoader, TL, DV_TILE>(
                            b, smem, b_idx, ab_stride, a_off, b_off, hv_idx, int(sgid));
                    }
                }
            }

            // Prefetch 4 state rows (16 float regs/thread) while Stages 1-2 settle.
            float4 st0 = InLoader::loadState4(b, b_idx, hv_idx, dv_base + 0u, lane);
            float4 st1 = InLoader::loadState4(b, b_idx, hv_idx, dv_base + 1u, lane);
            float4 st2 = InLoader::loadState4(b, b_idx, hv_idx, dv_base + 2u, lane);
            float4 st3 = InLoader::loadState4(b, b_idx, hv_idx, dv_base + 3u, lane);
            device bfloat* y_out_b = Store::yOutBatchBase(b, b_idx, TL, hv_idx, dv_base);

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (int t = 0; t < TL; ++t) {
                const metal::vec<bfloat, 4> kt = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(smem.k_smem[t] + lane * 4u);
                const metal::vec<bfloat, 4> qt = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(smem.q_smem[t] + lane * 4u);
                const float4 kk = float4(float(kt[0]), float(kt[1]), float(kt[2]), float(kt[3]));
                const float4 qq = float4(float(qt[0]), float(qt[1]), float(qt[2]), float(qt[3]));
                const float g = smem.g_smem[t];
                const float beta = smem.b_smem[t];
                const metal::vec<bfloat, 4> vn0 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(smem.v_smem[t] + sgid * 4u);

                const bfloat y0 = split_step_row<Store>(st0, float(vn0[0]), kk, qq, g, beta);
                const bfloat y1 = split_step_row<Store>(st1, float(vn0[1]), kk, qq, g, beta);
                const bfloat y2 = split_step_row<Store>(st2, float(vn0[2]), kk, qq, g, beta);
                const bfloat y3 = split_step_row<Store>(st3, float(vn0[3]), kk, qq, g, beta);
                if (lane == 0u) {
                    Store::storeYOut4At(y_out_b, t, metal::vec<bfloat, 4>(y0, y1, y2, y3));
                }
            }

            Store::storeState4(b, b_idx, hv_idx, dv_base + 0u, lane, st0);
            Store::storeState4(b, b_idx, hv_idx, dv_base + 1u, lane, st1);
            Store::storeState4(b, b_idx, hv_idx, dv_base + 2u, lane, st2);
            Store::storeState4(b, b_idx, hv_idx, dv_base + 3u, lane, st3);
        }
#else
        (void)b;
        (void)p;
        (void)qs__tg_smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_GDN_DECODE_1DISP_CORE_QKH_HPP
