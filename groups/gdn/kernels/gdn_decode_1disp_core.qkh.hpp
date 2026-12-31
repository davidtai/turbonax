// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Single-Dispatch M=1 Linear GDN Decode Core (`GdnDecode1DispCore`).
//
// Restored for `TL == 1` from `db72ef09^` (`turbonax#183` measured 2-dispatch
// `split4_tl1` `+11.3%` slower than 1-dispatch `GdnDecode1DispCore` at `TL == 1` on M5 Ultra;
// `db72ef09` removed it in the bulk legacy cleanup rather than for a defect) with Stage 2 (a/b
// gate) overlapped onto idle simdgroups `sgid == 4, 5` alongside Stage 1 (conv+SiLU+RMSNorm).
// Shares all served math directly with `GdnStepSplit4Core` and `GdnNormGateUnifiedCore`.
//
// Fuses `GdnStepSplit4Core (TL=1)` + `GdnNormGateUnifiedCore (.fwht256_rot)` into ONE launch:
//   conv1d(k=4) + SiLU + Q/K L2-RMSNorm + a/b HINT gate + linear BF16 state recurrence
//   + per-head RMSNorm(128) * norm_w * sigmoid(z) + SplitMix64 LUT + H=256 FWHT -> x_rot [1, 4096],
//   conv_out [1, 3, 8192], state_out [1, 32, 128, 128] (in-place safe when `state_out == state_in`).
//
// Eliminates 1 dispatch, 1 `memoryBarrierBuffers()` drain, and the `y_out` scratch buffer per layer.
// Grid: `(1, HV / 2, B)` = `(1, 16, 1)` threadgroups (2 heads/TG = 1 FWHT-256 block).
// Threadgroup: `(32, 32, 1)` = 1024 threads (32 SGs, 8 DV rows/SG), `1,040 B` SMEM, 0 stack allocas.
// Exact 0-ULP vs `GdnStepSplit4Core(TL=1)` + `GdnNormGateUnifiedCore(.fwht256_rot)` under `.mlx_safe`.

#ifndef QS_GDN_DECODE_1DISP_CORE_QKH_HPP
#define QS_GDN_DECODE_1DISP_CORE_QKH_HPP

#include "common/request_table.qkh.hpp"
#include "quant/quant_decoder_hooks.qkh.hpp"
#include "gdn/gdn_step_unified_core.qkh.hpp"
#include "gdn/gdn_norm_gate_unified_core.qkh.hpp"

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#if !defined(TNX_GDN_HK) || !defined(TNX_GDN_HV) || !defined(TNX_GDN_DK) || !defined(TNX_GDN_DV) || !defined(TNX_GDN_CONV_DIM) || !defined(TNX_GDN_CONV_TAPS) || !defined(TNX_GDN_CONV_STATE_ROWS)
#error "TNX_GDN_* constants must be defined by turbonax-fusion-gen from groups/gdn/src/graphs.zig"
#endif

static_assert(TNX_GDN_HK == 16 && TNX_GDN_HV == 32 && TNX_GDN_DK == 128 && TNX_GDN_DV == 128,
              "GdnDecode1DispCore requires HK=16, HV=32, DK=128, DV=128");
static_assert(TNX_GDN_CONV_DIM == 8192 && TNX_GDN_CONV_TAPS == 4 && TNX_GDN_CONV_STATE_ROWS == 3,
              "GdnDecode1DispCore requires C=8192, CONV_TAPS=4, CONV_STATE_ROWS=3");

namespace qs_hooks {

struct GdnDecode1DispBf16Tl1Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kUseRequestTable = false;
    QS_STATIC_CONSTEXPR bool kLazyVerify = false;
    QS_STATIC_CONSTEXPR int kHk = TNX_GDN_HK;
    QS_STATIC_CONSTEXPR int kHv = TNX_GDN_HV;
    QS_STATIC_CONSTEXPR int kConvDim = TNX_GDN_CONV_DIM;
    QS_STATIC_CONSTEXPR int kTl = 1;
    QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrder = QsReductionOrder::kGdn32LaneFloat4SimdSum;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_qkv[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    typedef uint4 qs_u4_a8 __attribute__((aligned(8)));

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> loadConvTap4(
        QS_CONST_REF(Bindings) b,
        uint place_idx,
        uint row_idx,
        uint qs_stride,
        int w_row,
        uint ch_base
    ) {
        if (w_row < 3) {
            const device bfloat* cs = reinterpret_cast<const device bfloat*>(b.qs__op_conv_state) +
                size_t(place_idx) * 3u * size_t(kConvDim);
            return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(cs + size_t(w_row) * size_t(kConvDim) + ch_base);
        }
        const device bfloat* qkv = reinterpret_cast<const device bfloat*>(b.qs__op_qkv) +
            size_t(row_idx) * size_t(qs_stride);
        return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(qkv + size_t(w_row - 3) * size_t(qs_stride) + ch_base);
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
        uint h_ab
    ) {
        const device bfloat* a_in = reinterpret_cast<const device bfloat*>(b.qs__op_a_in) +
            size_t(b_idx) * size_t(ab_stride);
        return a_in[size_t(a_off) + h_ab];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadBIn(
        QS_CONST_REF(Bindings) b,
        uint b_idx,
        uint ab_stride,
        uint b_off,
        uint h_ab
    ) {
        const device bfloat* b_in = reinterpret_cast<const device bfloat*>(b.qs__op_b_in) +
            size_t(b_idx) * size_t(ab_stride);
        return b_in[size_t(b_off) + h_ab];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadALog(QS_CONST_REF(Bindings) b, uint h_ab) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_a_log)[h_ab];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadDtBias(QS_CONST_REF(Bindings) b, uint h_ab) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_dt_bias)[h_ab];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float4 loadState4(
        QS_CONST_REF(Bindings) b,
        uint b_idx,
        uint hv_idx,
        uint dv_row,
        uint lane
    ) {
        const size_t base =
            (((size_t(b_idx) * size_t(kHv) + size_t(hv_idx)) << 7u) + size_t(dv_row)) * 128u +
            (size_t(lane) << 2u);
        const device bfloat* st = reinterpret_cast<const device bfloat*>(b.qs__op_state_in);
        const metal::vec<bfloat, 4> s4 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(st + base);
        return float4(float(s4[0]), float(s4[1]), float(s4[2]), float(s4[3]));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadZNorm8(
        QS_CONST_REF(Bindings) b,
        uint b_idx,
        uint h,
        uint z_off_base,
        uint z_stride,
        uint d_base,
        thread metal::vec<bfloat, 4>& z0,
        thread metal::vec<bfloat, 4>& z1,
        thread metal::vec<bfloat, 4>& nw0,
        thread metal::vec<bfloat, 4>& nw1
    ) {
        const device bfloat* z_buf = reinterpret_cast<const device bfloat*>(b.qs__op_z_buf) +
            size_t(b_idx) * size_t(z_stride);
        const device bfloat* norm_w = reinterpret_cast<const device bfloat*>(b.qs__op_norm_w);
        const size_t z_off = size_t(z_off_base) + (size_t(h) << 7u) + size_t(d_base);
        const uint4 zu = *reinterpret_cast<const device qs_u4_a8*>(z_buf + z_off);
        z0 = as_type<metal::vec<bfloat, 4>>(zu.xy);
        z1 = as_type<metal::vec<bfloat, 4>>(zu.zw);
        const uint4 nwu = *reinterpret_cast<const device qs_u4_a8*>(norm_w + d_base);
        nw0 = as_type<metal::vec<bfloat, 4>>(nwu.xy);
        nw1 = as_type<metal::vec<bfloat, 4>>(nwu.zw);
    }
#endif
};

struct GdnDecode1DispPoolLoader {
    typedef GdnDecode1DispBf16Tl1Loader Base;
    QS_STATIC_CONSTEXPR bool is_direct_tensor = Base::is_direct_tensor;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = Base::uses_tgp_staging;
    QS_STATIC_CONSTEXPR bool kUseRequestTable = true;
    QS_STATIC_CONSTEXPR bool kLazyVerify = false;
    QS_STATIC_CONSTEXPR int kHk = Base::kHk;
    QS_STATIC_CONSTEXPR int kHv = Base::kHv;
    QS_STATIC_CONSTEXPR int kConvDim = Base::kConvDim;
    QS_STATIC_CONSTEXPR int kTl = Base::kTl;
    QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrder = Base::kReductionOrder;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Base::apply(ctx); }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> loadConvTap4(
        QS_CONST_REF(Bindings) b, uint place_idx, uint row_idx, uint qs_stride, int w_row, uint ch_base
    ) {
        return Base::loadConvTap4(b, place_idx, row_idx, qs_stride, w_row, ch_base);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadQScale(QS_CONST_REF(Bindings) b) { return Base::loadQScale(b); }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadKScale(QS_CONST_REF(Bindings) b) { return Base::loadKScale(b); }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadAIn(QS_CONST_REF(Bindings) b, uint row_idx, uint ab_stride, uint a_off, uint h_ab) {
        return Base::loadAIn(b, row_idx, ab_stride, a_off, h_ab);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadBIn(QS_CONST_REF(Bindings) b, uint row_idx, uint ab_stride, uint b_off, uint h_ab) {
        return Base::loadBIn(b, row_idx, ab_stride, b_off, h_ab);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadALog(QS_CONST_REF(Bindings) b, uint h_ab) { return Base::loadALog(b, h_ab); }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadDtBias(QS_CONST_REF(Bindings) b, uint h_ab) { return Base::loadDtBias(b, h_ab); }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float4 loadState4(QS_CONST_REF(Bindings) b, uint place_idx, uint hv_idx, uint dv_row, uint lane) {
        return Base::loadState4(b, place_idx, hv_idx, dv_row, lane);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadZNorm8(
        QS_CONST_REF(Bindings) b, uint row_idx, uint h, uint z_off_base, uint z_stride, uint d_base,
        thread metal::vec<bfloat, 4>& z0, thread metal::vec<bfloat, 4>& z1,
        thread metal::vec<bfloat, 4>& nw0, thread metal::vec<bfloat, 4>& nw1
    ) {
        Base::loadZNorm8(b, row_idx, h, z_off_base, z_stride, d_base, z0, z1, nw0, nw1);
    }
#endif
};

template <int kTlVal>
struct GdnLazyVerifyPoolLoader {
    static_assert(kTlVal == 4 || kTlVal == 8, "GdnLazyVerifyPoolLoader supports TL4 and TL8");
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kUseRequestTable = true;
    QS_STATIC_CONSTEXPR bool kLazyVerify = true;
    QS_STATIC_CONSTEXPR int kHk = TNX_GDN_HK;
    QS_STATIC_CONSTEXPR int kHv = TNX_GDN_HV;
    QS_STATIC_CONSTEXPR int kConvDim = TNX_GDN_CONV_DIM;
    QS_STATIC_CONSTEXPR int kTl = kTlVal;
    QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrder = QsReductionOrder::kGdn32LaneFloat4SimdSum;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_qkv[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx]);
    }
};

struct GdnLazyVerifyPoolTl4Loader {
    typedef GdnLazyVerifyPoolLoader<4> Impl;
    QS_STATIC_CONSTEXPR bool is_direct_tensor = Impl::is_direct_tensor;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = Impl::uses_tgp_staging;
    QS_STATIC_CONSTEXPR bool kUseRequestTable = Impl::kUseRequestTable;
    QS_STATIC_CONSTEXPR bool kLazyVerify = Impl::kLazyVerify;
    QS_STATIC_CONSTEXPR int kHk = Impl::kHk;
    QS_STATIC_CONSTEXPR int kHv = Impl::kHv;
    QS_STATIC_CONSTEXPR int kConvDim = Impl::kConvDim;
    QS_STATIC_CONSTEXPR int kTl = Impl::kTl;
    QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrder = Impl::kReductionOrder;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
};

struct GdnLazyVerifyPoolTl8Loader {
    typedef GdnLazyVerifyPoolLoader<8> Impl;
    QS_STATIC_CONSTEXPR bool is_direct_tensor = Impl::is_direct_tensor;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = Impl::uses_tgp_staging;
    QS_STATIC_CONSTEXPR bool kUseRequestTable = Impl::kUseRequestTable;
    QS_STATIC_CONSTEXPR bool kLazyVerify = Impl::kLazyVerify;
    QS_STATIC_CONSTEXPR int kHk = Impl::kHk;
    QS_STATIC_CONSTEXPR int kHv = Impl::kHv;
    QS_STATIC_CONSTEXPR int kConvDim = Impl::kConvDim;
    QS_STATIC_CONSTEXPR int kTl = Impl::kTl;
    QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrder = Impl::kReductionOrder;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
};

struct GdnDecode1DispBf16Store {
    typedef Fwht256RotEpilogue Epilogue;
    QS_STATIC_CONSTEXPR bool kOutI8 = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_x_rot[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeConvOut4(
        QS_CONST_REF(Bindings) b,
        uint b_idx,
        uint r,
        uint ch_base,
        metal::vec<bfloat, 4> val
    ) {
        device bfloat* co = reinterpret_cast<device bfloat*>(b.qs__op_conv_out) +
            size_t(b_idx) * 3u * size_t(TNX_GDN_CONV_DIM);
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
        const size_t base =
            (((size_t(b_idx) * size_t(TNX_GDN_HV) + size_t(hv_idx)) << 7u) + size_t(dv_row)) * 128u +
            (size_t(lane) << 2u);
        device bfloat* so = reinterpret_cast<device bfloat*>(b.qs__op_state_out);
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(so + base) =
            metal::vec<bfloat, 4>(bfloat(s.x), bfloat(s.y), bfloat(s.z), bfloat(s.w));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeXRot8(
        QS_CONST_REF(Bindings) b,
        uint b_idx,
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
            size_t(b_idx) * size_t(TNX_GDN_HV * 128u);
        Bf16IdentityEpilogue::store8(x_rot + k_blk, v0, v1, v2, v3, v4, v5, v6, v7);
    }
#endif
};

struct GdnDecode1DispPoolRotStore {
    typedef GdnDecode1DispBf16Store Base;
    typedef Base::Epilogue Epilogue;
    QS_STATIC_CONSTEXPR bool kOutI8 = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) { return Base::apply(v, ctx); }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeConvOut4(QS_CONST_REF(Bindings) b, uint place_idx, uint r, uint ch_base, metal::vec<bfloat, 4> val) {
        Base::storeConvOut4(b, place_idx, r, ch_base, val);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeState4(QS_CONST_REF(Bindings) b, uint place_idx, uint hv_idx, uint dv_row, uint lane, float4 s) {
        Base::storeState4(b, place_idx, hv_idx, dv_row, lane, s);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeXRot8(QS_CONST_REF(Bindings) b, uint row_idx, size_t k_blk, float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7) {
        Base::storeXRot8(b, row_idx, k_blk, v0, v1, v2, v3, v4, v5, v6, v7);
    }
#endif
};

struct GdnDecode1DispPoolQuantI8Store {
    typedef GdnDecode1DispBf16Store Base;
    QS_STATIC_CONSTEXPR bool kOutI8 = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const float r = (v >= 0.0f) ? (float)(int)(v + 0.5f) : (float)(int)(v - 0.5f);
        const float c = (r < -127.0f) ? -127.0f : ((r > 127.0f) ? 127.0f : r);
        const qs_i8 q = (qs_i8)(int)c;
        ctx.qs__op_xq[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx] = q;
        return q;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeConvOut4(QS_CONST_REF(Bindings) b, uint place_idx, uint r, uint ch_base, metal::vec<bfloat, 4> val) {
        Base::storeConvOut4(b, place_idx, r, ch_base, val);
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeState4(QS_CONST_REF(Bindings) b, uint place_idx, uint hv_idx, uint dv_row, uint lane, float4 s) {
        Base::storeState4(b, place_idx, hv_idx, dv_row, lane, s);
    }
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void storeQuantI8(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        uint row_idx,
        uint blk,
        size_t k_blk,
        uint lane,
        float v0,
        float v1,
        float v2,
        float v3,
        float v4,
        float v5,
        float v6,
        float v7
    ) {
        GdnOutFwht256QuantI8StoreImpl<1>::storeFwhtOut8(
            b, p, row_idx, p.qs__op_m_tot, blk, uint(TNX_GDN_HV), uint(k_blk), lane, v0, v1, v2, v3, v4, v5, v6, v7
        );
    }
#endif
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
    QS_STATIC_CONSTEXPR ::qs_hooks::QsReductionOrder kReductionOrder =
        ::qs_hooks::QsReductionOrder::kGdn32LaneFloat4SimdSum;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    struct Decode1DispSmem {
        bfloat q_smem[TNX_GDN_DK];
        bfloat k_smem[TNX_GDN_DK];
        bfloat v_smem[TNX_GDN_DV * 2];
        float g_smem[2];
        float b_smem[2];
    };

    template <int kTl>
    struct LazyVerifySmem {
        QS_STATIC_CONSTEXPR uint kPrevStageMax = 4u;
        bfloat q_smem[kTl][TNX_GDN_DK];
        bfloat k_smem[kTl][TNX_GDN_DK];
        bfloat v_smem[kTl][TNX_GDN_DV * 2];
        float g_smem[kTl][2];
        float b_smem[kTl][2];
        bfloat prev_k_smem[kPrevStageMax][TNX_GDN_DK];
        float prev_g_smem[kPrevStageMax][2];
        float prev_b_smem[kPrevStageMax][2];
    };

    // Exact 0-ULP paired twin of `GdnStepSplit4Core::run_sub_ab` reading adjacent `(hv0, hv0 + 1)`
    // columns of `w_ab` in one `vec<bfloat, 2>` load with identical per-column FMA order.
    static QS_DEVICE QS_FORCEINLINE float2 run_sub_ab_pair(
        const device bfloat* xr,
        const device bfloat* w_pair,
        uint w_str,
        uint sub_chunk,
        uint c_idx
    ) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        const uint k_start = c_idx * sub_chunk;
        const uint k_end = k_start + sub_chunk;
        for (uint k = k_start; k < k_end; k += 4u) {
            const metal::vec<bfloat, 4> x4 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(xr + k);
            const device bfloat* wk = w_pair + size_t(k) * size_t(w_str);
#pragma clang loop unroll(full)
            for (uint r = 0u; r < 4u; ++r) {
                const float xv = float(x4[r]);
                const metal::vec<bfloat, 2> w2 =
                    *reinterpret_cast<const device metal::vec<bfloat, 2>*>(wk + size_t(r) * size_t(w_str));
                acc0 = metal::fma(xv, float(w2[0]), acc0);
                acc1 = metal::fma(xv, float(w2[1]), acc1);
            }
        }
        return float2(acc0, acc1);
    }

    // Pooled multi-request 1-dispatch verify with lazy commit inside (`EPI_MODE == 11` launch form):
    //   Grid = (1, 16, B), TG = (32, 8, 1) (8 SGs = 256 threads), DV_SLICE = 4 (8 slices/SG),
    //   sl+1 state prefetch, SMEM-staged prev_k/g/b, 2 TG barriers total, 0-ULP vs N solo runs on
    //   `GdnDecodeReplayCore` + `GdnStepSplit4Core` + `GdnNormGateUnifiedCore`.
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_lazy_verify(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) qs__tg_smem
        QS_METAL_MIN_ATTRS
    ) {
        typedef typename Binding::in_t InLoader;
        typedef typename qs_gdn_d1d_unwrap_store<typename Binding::store_t>::type Store;

        constexpr uint HK = uint(InLoader::kHk); // 16
        constexpr uint HV = uint(InLoader::kHv); // 32
        constexpr uint C_DIM = uint(InLoader::kConvDim); // 8192
        constexpr uint TL = uint(InLoader::kTl); // 4 or 8
        constexpr uint PREV_STAGE_MAX = LazyVerifySmem<int(TL)>::kPrevStageMax; // 4

        static_assert(TL == 4u || TL == 8u, "run_lazy_verify requires TL == 4 or 8");
        static_assert(
            ::qs_hooks::QsAssertRowInvariantOrder<InLoader::kReductionOrder, kReductionOrder>::value,
            "Rule 1: GdnLazyVerifyPoolLoader must match GdnStepSplit4Core QsReductionOrder"
        );

        const uint lane = QS_HW_LANE_ID();
        const uint sgid = QS_HW_WARP_ID();
        const uint blk = QS_BLOCK_IDX_Y();
        const uint b_idx = QS_BLOCK_IDX_Z();

        const ::tnx_requests::Request req = ::tnx_requests::load_request(b.qs__op_req_table, b_idx);
        const uint place_idx = req.place;
        const uint row0 = req.row0;
        const uint req_rows = (req.rows < TL) ? req.rows : TL;

        const uint k_dim = p.qs__op_k_dim;
        const uint qs_stride = p.qs__op_qs_stride;
        const uint z_off = p.qs__op_z_off;
        const uint z_stride = p.qs__op_z_stride;
        const uint prev_tl_cap = p.qs__op_prev_tl_cap;
        const uint flags = p.qs__op_flags;
        const uint is_inplace = flags & 1u;
        const bool linear_prev_path = (flags & 2u) != 0u;
        const float eps = as_type<float>(p.qs__op_eps_bits);

        const uint hv0 = blk << 1u;
        const uint hk_idx = blk; // HV / HK == 2 -> hv0 / 2 == blk
        const uint h_local = sgid >> 2u; // 0 or 1 (4 SGs per HV head)
        const uint hv_idx = hv0 + h_local;
        const uint dv_base = (sgid & 3u) << 5u; // 0, 32, 64, 96 (32 rows/SG, 8 slices of 4)

        const int raw_prev_acc = reinterpret_cast<const device int*>(b.qs__op_prev_acc)[place_idx];
        const uint prev_L = (raw_prev_acc <= 0)
            ? 0u
            : ((uint(raw_prev_acc) < prev_tl_cap) ? uint(raw_prev_acc) : prev_tl_cap);
        const device int* prev_path_p = reinterpret_cast<const device int*>(b.qs__op_prev_path) +
            size_t(place_idx) * size_t(prev_tl_cap);

        auto load_prev_node = [&](uint pt) __attribute__((always_inline)) -> uint {
            if (linear_prev_path) return pt;
            const int raw_n = prev_path_p[pt];
            return (raw_n > 0 && uint(raw_n) < prev_tl_cap) ? uint(raw_n) : 0u;
        };
        auto prev_conv_row = [&](uint r) __attribute__((always_inline)) -> uint {
            const uint s = r + prev_L;
            if (linear_prev_path || s < 3u) return s;
            return 3u + load_prev_node(s - 3u);
        };

        threadgroup LazyVerifySmem<int(TL)>& smem =
            *reinterpret_cast<threadgroup LazyVerifySmem<int(TL)>*>(qs__tg_smem);

        const device bfloat* qkv_base = reinterpret_cast<const device bfloat*>(b.qs__op_qkv);
        const device bfloat* x_in_base = reinterpret_cast<const device bfloat*>(b.qs__op_x_in);
        const device bfloat* w_ab = reinterpret_cast<const device bfloat*>(b.qs__op_w_ab);
        const device bfloat* conv_w = reinterpret_cast<const device bfloat*>(b.qs__op_conv_w);
        const device bfloat* a_log = reinterpret_cast<const device bfloat*>(b.qs__op_a_log);
        const device bfloat* dt_bias = reinterpret_cast<const device bfloat*>(b.qs__op_dt_bias);
        const bfloat q_scale = reinterpret_cast<const device bfloat*>(b.qs__op_q_scale)[0];
        const bfloat k_scale = reinterpret_cast<const device bfloat*>(b.qs__op_k_scale)[0];

        const device bfloat* prev_pk_p = reinterpret_cast<const device bfloat*>(b.qs__op_prev_pk) +
            size_t(place_idx) * size_t(prev_tl_cap) * size_t(HK * 128u);
        const device bfloat* prev_pv_p = reinterpret_cast<const device bfloat*>(b.qs__op_prev_pv) +
            size_t(place_idx) * size_t(prev_tl_cap) * size_t(HV * 128u);
        const device float* prev_pg_p = reinterpret_cast<const device float*>(b.qs__op_prev_pg) +
            size_t(place_idx) * size_t(prev_tl_cap) * size_t(HV * 2u);
        const device bfloat* prev_conv_in_p = reinterpret_cast<const device bfloat*>(b.qs__op_prev_conv_in) +
            size_t(place_idx) * size_t(3u + prev_tl_cap) * size_t(C_DIM);

        device bfloat* cur_pk_p = reinterpret_cast<device bfloat*>(b.qs__op_cur_pk) +
            size_t(place_idx) * size_t(TL) * size_t(HK * 128u);
        device bfloat* cur_pv_p = reinterpret_cast<device bfloat*>(b.qs__op_cur_pv) +
            size_t(place_idx) * size_t(TL) * size_t(HV * 128u);
        device float* cur_pg_p = reinterpret_cast<device float*>(b.qs__op_cur_pg) +
            size_t(place_idx) * size_t(TL) * size_t(HV * 2u);
        device bfloat* cur_conv_in_p = reinterpret_cast<device bfloat*>(b.qs__op_cur_conv_in) +
            size_t(place_idx) * size_t(3u + TL) * size_t(C_DIM);

        auto run_ab_token = [&](uint t) __attribute__((always_inline)) {
            const uint slot16 = lane & 15u;
            const uint is_b = lane >> 4u;
            const uint sub_chunk = k_dim >> 7u;
            const device bfloat* xr = x_in_base + size_t(row0 + t) * size_t(k_dim);
            const device bfloat* w_pair = w_ab + (hv0 + (is_b != 0u ? HV : 0u));
            const uint c0 = slot16 << 3u;
            const float2 p0 = run_sub_ab_pair(xr, w_pair, 2u * HV, sub_chunk, c0 + 0u);
            const float2 p1 = run_sub_ab_pair(xr, w_pair, 2u * HV, sub_chunk, c0 + 1u);
            const float2 p2 = run_sub_ab_pair(xr, w_pair, 2u * HV, sub_chunk, c0 + 2u);
            const float2 p3 = run_sub_ab_pair(xr, w_pair, 2u * HV, sub_chunk, c0 + 3u);
            const float2 p4 = run_sub_ab_pair(xr, w_pair, 2u * HV, sub_chunk, c0 + 4u);
            const float2 p5 = run_sub_ab_pair(xr, w_pair, 2u * HV, sub_chunk, c0 + 5u);
            const float2 p6 = run_sub_ab_pair(xr, w_pair, 2u * HV, sub_chunk, c0 + 6u);
            const float2 p7 = run_sub_ab_pair(xr, w_pair, 2u * HV, sub_chunk, c0 + 7u);
            float acc0;
            float acc1;
            {
#pragma clang fp reassociate(off)
                acc0 = ((p0.x + p1.x) + (p2.x + p3.x)) + ((p4.x + p5.x) + (p6.x + p7.x));
                acc1 = ((p0.y + p1.y) + (p2.y + p3.y)) + ((p4.y + p5.y) + (p6.y + p7.y));
                acc0 += metal::simd_shuffle_xor(acc0, ushort(1u));
                acc0 += metal::simd_shuffle_xor(acc0, ushort(2u));
                acc0 += metal::simd_shuffle_xor(acc0, ushort(4u));
                acc0 += metal::simd_shuffle_xor(acc0, ushort(8u));
                acc1 += metal::simd_shuffle_xor(acc1, ushort(1u));
                acc1 += metal::simd_shuffle_xor(acc1, ushort(2u));
                acc1 += metal::simd_shuffle_xor(acc1, ushort(4u));
                acc1 += metal::simd_shuffle_xor(acc1, ushort(8u));
            }
            const float tb0 = metal::simd_shuffle(acc0, ushort(16u));
            const float tb1 = metal::simd_shuffle(acc1, ushort(16u));
            if (lane == 0u) {
                float gf0 = 0.0f;
                float bf0 = 0.0f;
                float gf1 = 0.0f;
                float bf1 = 0.0f;
                GdnStepSplit4Core::compute_gate<false>(
                    bfloat(acc0), bfloat(tb0), a_log[hv0], dt_bias[hv0], gf0, bf0
                );
                GdnStepSplit4Core::compute_gate<false>(
                    bfloat(acc1), bfloat(tb1), a_log[hv0 + 1u], dt_bias[hv0 + 1u], gf1, bf1
                );
                smem.g_smem[t][0] = gf0;
                smem.b_smem[t][0] = bf0;
                smem.g_smem[t][1] = gf1;
                smem.b_smem[t][1] = bf1;
                cur_pg_p[(size_t(t) * size_t(HV) + size_t(hv0)) * 2u] = gf0;
                cur_pg_p[(size_t(t) * size_t(HV) + size_t(hv0)) * 2u + 1u] = bf0;
                cur_pg_p[(size_t(t) * size_t(HV) + size_t(hv0 + 1u)) * 2u] = gf1;
                cur_pg_p[(size_t(t) * size_t(HV) + size_t(hv0 + 1u)) * 2u + 1u] = bf1;
            }
        };

        auto run_conv_job = [&](uint t, uint jc) __attribute__((always_inline)) {
            const uint comp = (jc < 2u) ? jc : 2u;
            const uint slot = (jc < 2u) ? 0u : (jc - 2u);
            const uint h_head = (comp < 2u) ? hk_idx : (hv0 + slot);
            const uint cb = (comp == 0u)
                ? (h_head << 7u)
                : ((comp == 1u) ? ((HK << 7u) + (h_head << 7u)) : ((2u * HK << 7u) + (h_head << 7u)));
            const uint ch_base = cb + (lane << 2u);

            auto load_tap = [&](uint w) __attribute__((always_inline)) -> metal::vec<bfloat, 4> {
                if (w < 3u) {
                    return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(
                        prev_conv_in_p + size_t(prev_conv_row(w)) * size_t(C_DIM) + ch_base);
                }
                return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(
                    qkv_base + size_t(row0 + (w - 3u)) * size_t(qs_stride) + ch_base);
            };

            const metal::vec<bfloat, 4> tap0 = load_tap(t + 0u);
            const metal::vec<bfloat, 4> tap1 = load_tap(t + 1u);
            const metal::vec<bfloat, 4> tap2 = load_tap(t + 2u);
            const metal::vec<bfloat, 4> tap3 = load_tap(t + 3u);

            if (t == 0u) {
                *reinterpret_cast<device metal::vec<bfloat, 4>*>(cur_conv_in_p + 0u * size_t(C_DIM) + ch_base) = tap0;
                *reinterpret_cast<device metal::vec<bfloat, 4>*>(cur_conv_in_p + 1u * size_t(C_DIM) + ch_base) = tap1;
                *reinterpret_cast<device metal::vec<bfloat, 4>*>(cur_conv_in_p + 2u * size_t(C_DIM) + ch_base) = tap2;
            }
            *reinterpret_cast<device metal::vec<bfloat, 4>*>(cur_conv_in_p + size_t(3u + t) * size_t(C_DIM) + ch_base) = tap3;

            const bfloat act0 = GdnStepSplit4Core::conv_silu_elem(conv_w, ch_base, 0u, tap0, tap1, tap2, tap3);
            const bfloat act1 = GdnStepSplit4Core::conv_silu_elem(conv_w, ch_base, 1u, tap0, tap1, tap2, tap3);
            const bfloat act2 = GdnStepSplit4Core::conv_silu_elem(conv_w, ch_base, 2u, tap0, tap1, tap2, tap3);
            const bfloat act3 = GdnStepSplit4Core::conv_silu_elem(conv_w, ch_base, 3u, tap0, tap1, tap2, tap3);

            if (comp < 2u) {
                float sumsq = 0.0f;
                const float v0 = float(act0);
                sumsq += v0 * v0;
                const float v1 = float(act1);
                sumsq += v1 * v1;
                const float v2 = float(act2);
                sumsq += v2 * v2;
                const float v3 = float(act3);
                sumsq += v3 * v3;
                sumsq = metal::simd_sum(sumsq);
                const float inv = metal::precise::rsqrt(sumsq / 128.0f + 1e-6f);
                const bfloat scale = (comp == 0u) ? q_scale : k_scale;
                const metal::vec<bfloat, 4> qkv_v = metal::vec<bfloat, 4>(
                    scale * bfloat(1) * bfloat(v0 * inv),
                    scale * bfloat(1) * bfloat(v1 * inv),
                    scale * bfloat(1) * bfloat(v2 * inv),
                    scale * bfloat(1) * bfloat(v3 * inv));
                threadgroup bfloat* sm = (comp == 0u) ? smem.q_smem[t] : smem.k_smem[t];
                *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(sm + (lane << 2u)) = qkv_v;
                if (comp == 1u) {
                    *reinterpret_cast<device metal::vec<bfloat, 4>*>(
                        cur_pk_p + ((size_t(t) * size_t(HK) + size_t(hk_idx)) << 7u) + (lane << 2u)) = qkv_v;
                }
            } else {
                const metal::vec<bfloat, 4> act4 = metal::vec<bfloat, 4>(act0, act1, act2, act3);
                *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(
                    smem.v_smem[t] + (size_t(slot) << 7u) + (lane << 2u)) = act4;
                *reinterpret_cast<device metal::vec<bfloat, 4>*>(
                    cur_pv_p + ((size_t(t) * size_t(HV) + size_t(h_head)) << 7u) + (lane << 2u)) = act4;
            }
        };

        // Stage 0 + Stage 1 (zero barrier between them):
        // At TL == 4 overlap FUSE_AB (sgid 0..3) with conv1d (sgid 4..7); at TL == 8 run all 8 SGs.
        if constexpr (TL == 4u) {
            if (sgid < 4u) {
                if (sgid < req_rows) run_ab_token(sgid);
            } else {
                const uint loc = sgid - 4u;
                for (uint job = loc; job < req_rows * 4u; job += 4u) {
                    run_conv_job(job >> 2u, job & 3u);
                }
            }
        } else {
            if (sgid < req_rows) run_ab_token(sgid);
            for (uint job = sgid; job < req_rows * 4u; job += 8u) {
                run_conv_job(job >> 2u, job & 3u);
            }
        }

        // Stage prev_k / prev_g / prev_b into SMEM once before Barrier 1 (eliminates 7/8 device reads).
        const uint prev_stage_n = (prev_L < PREV_STAGE_MAX) ? prev_L : PREV_STAGE_MAX;
        if (sgid < prev_stage_n) {
            const uint pnode = load_prev_node(sgid);
            const metal::vec<bfloat, 4> pk4 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(
                prev_pk_p + ((size_t(pnode) * size_t(HK) + size_t(hk_idx)) << 7u) + (lane << 2u));
            *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(smem.prev_k_smem[sgid] + (lane << 2u)) = pk4;
            if (lane == 0u) {
                smem.prev_g_smem[sgid][0] = prev_pg_p[(size_t(pnode) * size_t(HV) + size_t(hv0)) * 2u];
                smem.prev_b_smem[sgid][0] = prev_pg_p[(size_t(pnode) * size_t(HV) + size_t(hv0)) * 2u + 1u];
                smem.prev_g_smem[sgid][1] = prev_pg_p[(size_t(pnode) * size_t(HV) + size_t(hv0 + 1u)) * 2u];
                smem.prev_b_smem[sgid][1] = prev_pg_p[(size_t(pnode) * size_t(HV) + size_t(hv0 + 1u)) * 2u + 1u];
            }
        }

        const device bfloat* state_in_p = reinterpret_cast<const device bfloat*>(b.qs__op_state_in) +
            size_t(place_idx) * size_t(HV) * 128u * 128u;
        device bfloat* state_out_p = reinterpret_cast<device bfloat*>(b.qs__op_state_out) +
            size_t(place_idx) * size_t(HV) * 128u * 128u;

        // Prefetch Slice 0 state_in before Barrier 1 to hide cold DRAM latency behind synchronization.
        auto load_st_bf16 = [&](uint dv_r) __attribute__((always_inline)) -> metal::vec<bfloat, 4> {
            const size_t off = ((size_t(hv_idx) << 7u) + size_t(dv_r)) * 128u + (size_t(lane) << 2u);
            return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(state_in_p + off);
        };
        metal::vec<bfloat, 4> pf0 = load_st_bf16(dv_base + 0u);
        metal::vec<bfloat, 4> pf1 = load_st_bf16(dv_base + 1u);
        metal::vec<bfloat, 4> pf2 = load_st_bf16(dv_base + 2u);
        metal::vec<bfloat, 4> pf3 = load_st_bf16(dv_base + 3u);

        // Barrier 1: all Q/K/V/g/beta + prev_k/g/b SMEM ready.
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        // Stage 3: 8 slices of DV_SLICE = 4 rows with lazy commit + sl+1 prefetch + verify recurrence.
        for (uint sl = 0u; sl < 8u; ++sl) {
            const uint sl_dv = dv_base + (sl << 2u);
            float4 st0 = float4(float(pf0[0]), float(pf0[1]), float(pf0[2]), float(pf0[3]));
            float4 st1 = float4(float(pf1[0]), float(pf1[1]), float(pf1[2]), float(pf1[3]));
            float4 st2 = float4(float(pf2[0]), float(pf2[1]), float(pf2[2]), float(pf2[3]));
            float4 st3 = float4(float(pf3[0]), float(pf3[1]), float(pf3[2]), float(pf3[3]));

            for (uint pt = 0u; pt < prev_L; ++pt) {
                const uint pnode = load_prev_node(pt);
                metal::vec<bfloat, 4> k_raw;
                float g;
                float beta;
                if (pt < PREV_STAGE_MAX) {
                    k_raw = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(smem.prev_k_smem[pt] + (lane << 2u));
                    g = smem.prev_g_smem[pt][h_local];
                    beta = smem.prev_b_smem[pt][h_local];
                } else {
                    k_raw = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(
                        prev_pk_p + ((size_t(pnode) * size_t(HK) + size_t(hk_idx)) << 7u) + (lane << 2u));
                    g = prev_pg_p[(size_t(pnode) * size_t(HV) + size_t(hv_idx)) * 2u];
                    beta = prev_pg_p[(size_t(pnode) * size_t(HV) + size_t(hv_idx)) * 2u + 1u];
                }
                const float4 kk = float4(float(k_raw[0]), float(k_raw[1]), float(k_raw[2]), float(k_raw[3]));
                const metal::vec<bfloat, 4> vn = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(
                    prev_pv_p + ((size_t(pnode) * size_t(HV) + size_t(hv_idx)) << 7u) + size_t(sl_dv));

                auto replay_row = [&](thread float4& st, float vt_r) __attribute__((always_inline)) {
                    float kv_mem = 0.0f;
                    st.x = st.x * g; kv_mem += st.x * kk.x;
                    st.y = st.y * g; kv_mem += st.y * kk.y;
                    st.z = st.z * g; kv_mem += st.z * kk.z;
                    st.w = st.w * g; kv_mem += st.w * kk.w;
                    kv_mem = metal::simd_sum(kv_mem);
                    const float lv_delta = (vt_r - kv_mem) * beta;
                    st.x = st.x + kk.x * lv_delta;
                    st.y = st.y + kk.y * lv_delta;
                    st.z = st.z + kk.z * lv_delta;
                    st.w = st.w + kk.w * lv_delta;
                    const metal::vec<bfloat, 4> sr = metal::vec<bfloat, 4>(bfloat(st.x), bfloat(st.y), bfloat(st.z), bfloat(st.w));
                    st = float4(float(sr[0]), float(sr[1]), float(sr[2]), float(sr[3]));
                };
                replay_row(st0, float(vn[0]));
                replay_row(st1, float(vn[1]));
                replay_row(st2, float(vn[2]));
                replay_row(st3, float(vn[3]));
            }

            // Write committed state (skip DRAM write when in-place & prev_L == 0: 0-ULP unchanged).
            if (prev_L > 0u || is_inplace == 0u) {
                auto store_st_bf16 = [&](uint dv_r, float4 st) __attribute__((always_inline)) {
                    const size_t off = ((size_t(hv_idx) << 7u) + size_t(dv_r)) * 128u + (size_t(lane) << 2u);
                    *reinterpret_cast<device metal::vec<bfloat, 4>*>(state_out_p + off) =
                        metal::vec<bfloat, 4>(bfloat(st.x), bfloat(st.y), bfloat(st.z), bfloat(st.w));
                };
                store_st_bf16(sl_dv + 0u, st0);
                store_st_bf16(sl_dv + 1u, st1);
                store_st_bf16(sl_dv + 2u, st2);
                store_st_bf16(sl_dv + 3u, st3);
            }

            // Prefetch Slice sl + 1 BEFORE running the round-k verify recurrence of Slice sl.
            if (sl + 1u < 8u) {
                const uint nxt_dv = sl_dv + 4u;
                pf0 = load_st_bf16(nxt_dv + 0u);
                pf1 = load_st_bf16(nxt_dv + 1u);
                pf2 = load_st_bf16(nxt_dv + 2u);
                pf3 = load_st_bf16(nxt_dv + 3u);
            }

            for (uint t = 0u; t < req_rows; ++t) {
                const metal::vec<bfloat, 4> kt = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(
                    smem.k_smem[t] + (lane << 2u));
                const metal::vec<bfloat, 4> qt = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(
                    smem.q_smem[t] + (lane << 2u));
                const float4 kk = float4(float(kt[0]), float(kt[1]), float(kt[2]), float(kt[3]));
                const float4 qq = float4(float(qt[0]), float(qt[1]), float(qt[2]), float(qt[3]));
                const float g = smem.g_smem[t][h_local];
                const float beta = smem.b_smem[t][h_local];
                const metal::vec<bfloat, 4> vn = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(
                    smem.v_smem[t] + (size_t(h_local) << 7u) + size_t(sl_dv));

                const bfloat o0 = GdnStepSplit4Core::step_row<false>(st0, float(vn[0]), kk, qq, g, beta);
                const bfloat o1 = GdnStepSplit4Core::step_row<false>(st1, float(vn[1]), kk, qq, g, beta);
                const bfloat o2 = GdnStepSplit4Core::step_row<false>(st2, float(vn[2]), kk, qq, g, beta);
                const bfloat o3 = GdnStepSplit4Core::step_row<false>(st3, float(vn[3]), kk, qq, g, beta);
                if (lane == 0u) {
                    smem.v_smem[t][(size_t(h_local) << 7u) + size_t(sl_dv) + 0u] = o0;
                    smem.v_smem[t][(size_t(h_local) << 7u) + size_t(sl_dv) + 1u] = o1;
                    smem.v_smem[t][(size_t(h_local) << 7u) + size_t(sl_dv) + 2u] = o2;
                    smem.v_smem[t][(size_t(h_local) << 7u) + size_t(sl_dv) + 3u] = o3;
                }
            }
        }

        // Barrier 2: all `req_rows` outputs in `smem.v_smem[t]` ready for fused norm-gate + FWHT-256.
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (sgid >= req_rows) return;
        const uint t_out = sgid;
        const uint out_row = row0 + t_out;
        const uint half_sg = lane >> 4u;
        const uint sub = lane & 15u;
        const uint h = hv0 + half_sg;
        const uint d_base = sub << 3u;

        const size_t y_tg_off = (size_t(half_sg) << 7u) + size_t(d_base);
        const metal::vec<bfloat, 4> y0 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(smem.v_smem[t_out] + y_tg_off);
        const metal::vec<bfloat, 4> y1 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(smem.v_smem[t_out] + y_tg_off + 4u);
        metal::vec<bfloat, 4> z0, z1, nw0, nw1;
        ::qs_hooks::GdnDecode1DispBf16Tl1Loader::loadZNorm8(b, out_row, h, z_off, z_stride, d_base, z0, z1, nw0, nw1);

        const size_t k_blk = (size_t(blk) << 8u) + (size_t(lane) << 3u);
        const uint smask = tnx_sign_mask8_lut(k_blk);

        float v0, v1, v2, v3, v4, v5, v6, v7;
        GdnNormGateUnifiedCore::fwht256_block_norm_gate_sign<Store::kOutI8>(
            y0, y1, z0, z1, nw0, nw1, eps, smask, v0, v1, v2, v3, v4, v5, v6, v7
        );
        ::qs_fwht::butterfly_unscaled<8, 256>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
        ::qs_fwht::scale_vec8(v0, v1, v2, v3, v4, v5, v6, v7, as_type<float>(0x3D800000u));
        if constexpr (!Store::kOutI8) {
            Store::storeXRot8(b, out_row, k_blk, v0, v1, v2, v3, v4, v5, v6, v7);
        } else {
            Store::storeQuantI8(b, p, out_row, blk, k_blk, lane, v0, v1, v2, v3, v4, v5, v6, v7);
        }
    }
#else
    struct Decode1DispSmem {
        qs_u16 q_smem[TNX_GDN_DK];
        qs_u16 k_smem[TNX_GDN_DK];
        qs_u16 v_smem[TNX_GDN_DV * 2];
        float g_smem[2];
        float b_smem[2];
    };

    template <int kTl>
    struct LazyVerifySmem {
        QS_STATIC_CONSTEXPR qs_u32 kPrevStageMax = 4u;
        qs_u16 q_smem[kTl][TNX_GDN_DK];
        qs_u16 k_smem[kTl][TNX_GDN_DK];
        qs_u16 v_smem[kTl][TNX_GDN_DV * 2];
        float g_smem[kTl][2];
        float b_smem[kTl][2];
        qs_u16 prev_k_smem[kPrevStageMax][TNX_GDN_DK];
        float prev_g_smem[kPrevStageMax][2];
        float prev_b_smem[kPrevStageMax][2];
    };
#endif

    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        typedef typename Binding::in_t InLoader;
        if constexpr (InLoader::kLazyVerify) {
            return qs_u32(sizeof(LazyVerifySmem<InLoader::kTl>));
        } else {
            return qs_u32(sizeof(Decode1DispSmem));
        }
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_tl1(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) qs__tg_smem
        QS_METAL_MIN_ATTRS
    ) {
        typedef typename Binding::in_t InLoader;
        typedef typename qs_gdn_d1d_unwrap_store<typename Binding::store_t>::type Store;

        static_assert(InLoader::kTl == 1, "GdnDecode1DispCore serves TL == 1 only");
        static_assert(
            ::qs_hooks::QsAssertRowInvariantOrder<InLoader::kReductionOrder, kReductionOrder>::value,
            "Rule 1: GdnDecode1DispCore must match GdnStepSplit4Core QsReductionOrder"
        );

        constexpr uint HK = uint(InLoader::kHk); // 16
        constexpr uint GRP = uint(InLoader::kHv / InLoader::kHk); // 2

        const uint lane = QS_HW_LANE_ID();
        const uint sgid = QS_HW_WARP_ID();
        const uint blk = QS_BLOCK_IDX_Y();
        uint b_idx = QS_BLOCK_IDX_Z();
        uint place_idx = b_idx;
        if constexpr (InLoader::kUseRequestTable) {
            const ::tnx_requests::Request req = ::tnx_requests::load_request(b.qs__op_req_table, b_idx);
            b_idx = req.row0;
            place_idx = req.place;
        }

        const uint qs_stride = p.qs__op_qs_stride;
        const uint ab_stride = p.qs__op_ab_stride;
        const uint a_off = p.qs__op_a_off;
        const uint b_off = p.qs__op_b_off;
        const uint z_off = p.qs__op_z_off;
        const uint z_stride = p.qs__op_z_stride;
        const float eps = as_type<float>(p.qs__op_eps_bits);

        const uint hv0 = blk << 1u;
        const uint h_local = sgid >> 4u;
        const uint hv_idx = hv0 + h_local;
        const uint dv_base = (sgid & 15u) << 3u;

        threadgroup Decode1DispSmem& smem = *reinterpret_cast<threadgroup Decode1DispSmem*>(qs__tg_smem);

        // Stage 1: Conv1d(k=4) + SiLU + Q/K RMSNorm + trailing conv_out write (sgid < 4).
        if (sgid < 4u) {
            const uint comp = (sgid < 2u) ? sgid : 2u;
            const uint slot = (sgid < 2u) ? 0u : (sgid - 2u);
            const uint h_head = (sgid < 2u) ? (hv0 / GRP) : (hv0 + slot);
            const uint cb = (comp == 0u)
                ? (h_head << 7u)
                : ((comp == 1u) ? ((HK << 7u) + (h_head << 7u)) : ((2u * HK << 7u) + (h_head << 7u)));
            const uint ch_base = cb + (lane << 2u);

            const metal::vec<bfloat, 4> tap0 = InLoader::loadConvTap4(b, place_idx, b_idx, qs_stride, 0, ch_base);
            const metal::vec<bfloat, 4> tap1 = InLoader::loadConvTap4(b, place_idx, b_idx, qs_stride, 1, ch_base);
            const metal::vec<bfloat, 4> tap2 = InLoader::loadConvTap4(b, place_idx, b_idx, qs_stride, 2, ch_base);
            const metal::vec<bfloat, 4> tap3 = InLoader::loadConvTap4(b, place_idx, b_idx, qs_stride, 3, ch_base);

            Store::storeConvOut4(b, place_idx, 0u, ch_base, tap1);
            Store::storeConvOut4(b, place_idx, 1u, ch_base, tap2);
            Store::storeConvOut4(b, place_idx, 2u, ch_base, tap3);

            const device bfloat* conv_w = reinterpret_cast<const device bfloat*>(b.qs__op_conv_w);
            const bfloat act0 = GdnStepSplit4Core::conv_silu_elem(conv_w, ch_base, 0u, tap0, tap1, tap2, tap3);
            const bfloat act1 = GdnStepSplit4Core::conv_silu_elem(conv_w, ch_base, 1u, tap0, tap1, tap2, tap3);
            const bfloat act2 = GdnStepSplit4Core::conv_silu_elem(conv_w, ch_base, 2u, tap0, tap1, tap2, tap3);
            const bfloat act3 = GdnStepSplit4Core::conv_silu_elem(conv_w, ch_base, 3u, tap0, tap1, tap2, tap3);
            if (comp < 2u) {
                float sumsq = 0.0f;
                const float v0 = float(act0);
                sumsq += v0 * v0;
                const float v1 = float(act1);
                sumsq += v1 * v1;
                const float v2 = float(act2);
                sumsq += v2 * v2;
                const float v3 = float(act3);
                sumsq += v3 * v3;
                sumsq = metal::simd_sum(sumsq);
                const float inv = metal::precise::rsqrt(sumsq / 128.0f + 1e-6f);
                const bfloat scale = (comp == 0u) ? InLoader::loadQScale(b) : InLoader::loadKScale(b);
                const metal::vec<bfloat, 4> qkv_v = metal::vec<bfloat, 4>(
                    scale * bfloat(1) * bfloat(v0 * inv),
                    scale * bfloat(1) * bfloat(v1 * inv),
                    scale * bfloat(1) * bfloat(v2 * inv),
                    scale * bfloat(1) * bfloat(v3 * inv));
                threadgroup bfloat* sm = (comp == 0u) ? smem.q_smem : smem.k_smem;
                *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(sm + (lane << 2u)) = qkv_v;
            } else {
                threadgroup bfloat* vm = smem.v_smem + (size_t(slot) << 7u);
                *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(vm + (lane << 2u)) =
                    metal::vec<bfloat, 4>(act0, act1, act2, act3);
            }
        }

        // Stage 2: A/B decay + beta overlapped with Stage 1 on idle simdgroups (sgid == 4, 5).
        if (lane == 0u && (sgid == 4u || sgid == 5u)) {
            const uint h_loc = sgid - 4u;
            const uint h_ab = hv0 + h_loc;
            const bfloat av = InLoader::loadAIn(b, b_idx, ab_stride, a_off, h_ab);
            const bfloat bv = InLoader::loadBIn(b, b_idx, ab_stride, b_off, h_ab);
            float g_out = 0.0f;
            float b_out = 0.0f;
            GdnStepSplit4Core::compute_gate<false>(
                av, bv, InLoader::loadALog(b, h_ab), InLoader::loadDtBias(b, h_ab), g_out, b_out
            );
            smem.g_smem[h_loc] = g_out;
            smem.b_smem[h_loc] = b_out;
        }

        // Stage 3: Prefetch 8 state rows into SSA float4 registers, barrier, linear recurrence, immediate store.
        float4 st0 = InLoader::loadState4(b, place_idx, hv_idx, dv_base + 0u, lane);
        float4 st1 = InLoader::loadState4(b, place_idx, hv_idx, dv_base + 1u, lane);
        float4 st2 = InLoader::loadState4(b, place_idx, hv_idx, dv_base + 2u, lane);
        float4 st3 = InLoader::loadState4(b, place_idx, hv_idx, dv_base + 3u, lane);
        float4 st4 = InLoader::loadState4(b, place_idx, hv_idx, dv_base + 4u, lane);
        float4 st5 = InLoader::loadState4(b, place_idx, hv_idx, dv_base + 5u, lane);
        float4 st6 = InLoader::loadState4(b, place_idx, hv_idx, dv_base + 6u, lane);
        float4 st7 = InLoader::loadState4(b, place_idx, hv_idx, dv_base + 7u, lane);

        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        {
            const metal::vec<bfloat, 4> kt = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(smem.k_smem + (lane << 2u));
            const metal::vec<bfloat, 4> qt = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(smem.q_smem + (lane << 2u));
            const float4 kk = float4(float(kt[0]), float(kt[1]), float(kt[2]), float(kt[3]));
            const float4 qq = float4(float(qt[0]), float(qt[1]), float(qt[2]), float(qt[3]));
            const float g = smem.g_smem[h_local];
            const float beta = smem.b_smem[h_local];
            const metal::vec<bfloat, 4> vn0 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(smem.v_smem + (h_local << 7u) + dv_base);
            const metal::vec<bfloat, 4> vn1 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(smem.v_smem + (h_local << 7u) + dv_base + 4u);

            auto step_row_and_store = [&](thread float4& st, float vt_r, uint r_off) __attribute__((always_inline)) {
                const bfloat out = GdnStepSplit4Core::step_row<false>(st, vt_r, kk, qq, g, beta);
                if (lane == 0u) smem.v_smem[(h_local << 7u) + dv_base + r_off] = out;
                Store::storeState4(b, place_idx, hv_idx, dv_base + r_off, lane, st);
            };

            step_row_and_store(st0, float(vn0[0]), 0u);
            step_row_and_store(st1, float(vn0[1]), 1u);
            step_row_and_store(st2, float(vn0[2]), 2u);
            step_row_and_store(st3, float(vn0[3]), 3u);
            step_row_and_store(st4, float(vn1[0]), 4u);
            step_row_and_store(st5, float(vn1[1]), 5u);
            step_row_and_store(st6, float(vn1[2]), 6u);
            step_row_and_store(st7, float(vn1[3]), 7u);
        }

        // Stage 4: Barrier + fused per-head RMSNorm(128) * norm_w * sigmoid(z) + SplitMix64 LUT + FWHT-256 -> x_rot / (xq, xs)
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (sgid != 0u) return;
        const uint half_sg = lane >> 4u;
        const uint sub = lane & 15u;
        const uint h = (blk << 1u) + half_sg;
        const uint d_base = sub << 3u;

        const size_t y_tg_off = (size_t(half_sg) << 7u) + size_t(d_base);
        const metal::vec<bfloat, 4> y0 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(smem.v_smem + y_tg_off);
        const metal::vec<bfloat, 4> y1 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(smem.v_smem + y_tg_off + 4u);
        metal::vec<bfloat, 4> z0, z1, nw0, nw1;
        InLoader::loadZNorm8(b, b_idx, h, z_off, z_stride, d_base, z0, z1, nw0, nw1);

        const size_t k_blk = (size_t(blk) << 8u) + (size_t(lane) << 3u);
        const uint smask = tnx_sign_mask8_lut(k_blk);

        float v0, v1, v2, v3, v4, v5, v6, v7;
        GdnNormGateUnifiedCore::fwht256_block_norm_gate_sign<Store::kOutI8>(
            y0, y1, z0, z1, nw0, nw1, eps, smask, v0, v1, v2, v3, v4, v5, v6, v7
        );
        ::qs_fwht::butterfly_unscaled<8, 256>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
        if constexpr (!Store::kOutI8) {
            ::qs_fwht::scale_vec8(v0, v1, v2, v3, v4, v5, v6, v7, as_type<float>(0x3D800000u));
            Store::storeXRot8(b, b_idx, k_blk, v0, v1, v2, v3, v4, v5, v6, v7);
        } else {
            ::qs_fwht::scale_vec8(v0, v1, v2, v3, v4, v5, v6, v7, as_type<float>(0x3D800000u));
            Store::storeQuantI8(b, p, b_idx, blk, k_blk, lane, v0, v1, v2, v3, v4, v5, v6, v7);
        }
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) qs__tg_smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t InLoader;
        if constexpr (InLoader::kLazyVerify) {
            run_lazy_verify<Binding>(b, p, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
        } else {
            run_tl1<Binding>(b, p, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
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
