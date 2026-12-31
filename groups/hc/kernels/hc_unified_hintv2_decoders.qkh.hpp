// SPDX-License-Identifier: Apache-2.0
// Thin 2D-trunk HINT4v2 / HINT5v2 / HINT6v2 (`b256-plane`, row-major `[N, K/16]` `m_scales`)
// decoder hooks for `HcL1UnifiedCore` and `HcL2UnifiedCore` (`BM = 1..8`, `grid.z == 1`).
//
// Architectural invariants:
//   1. Lives in a sibling header so `hc_unified_core.qkh.hpp` stays 0-byte unchanged, guaranteeing
//      0-byte LLVM AIR identity on all 14 pre-existing HINT8 / Q8G64 HC unified pipelines.
//   2. Reuses `nax_int8/hint4v2_halfbits_decode.qkh.hpp` (`HalfBitsPlaneDecode<4|5|6>::unpack16_i8`)
//      with zero duplicated constants or formulas.
//   3. L2 reads standard on-disk `[4, 2048, ...]` (`wrow = (h << 11) + j`) directly with ZERO
//      load-time JHS row permutation in `qwen4`.
//   4. Carries each 16-weight G16 chunk still packed (`HcHintV2PackedChunk`) in the existing `uint4`
//      register cache (`DownCache` / `wv0..wv3`) and unpacks it straight to `float4` beside the dot
//      product, after the activations are staged. Unpacking before the staging makes the group wait
//      for its weight loads before it starts the activations. Every chunk is unpacked once: L1 with
//      2..4 rows per group unpacks early to `int8`, because its dot product runs once per row.
//   5. A rounded weight can be `-0.0f` here, where `int8` has only one zero. That cannot reach the
//      result: every dot product is added to an accumulator that starts at `+0.0f`.
//      0 stack allocas, 0-ULP vs HINT8 fed #301-decoded `int8` weights.

#ifndef QS_HC_UNIFIED_HINTV2_DECODERS_QKH_HPP
#define QS_HC_UNIFIED_HINTV2_DECODERS_QKH_HPP

#include "hc/hc_unified_core.qkh.hpp"
#include "nax_int8/hint4v2_halfbits_decode.qkh.hpp"

namespace qs_hooks {

/// One packed 16-weight chunk and its selector in a `uint4`: `{lo.x, lo.y, hi, sel}` (`hi` is 0 at 4 bits).
template <qs_u32 Bits>
struct HcHintV2PackedChunk {
    typedef HalfBitsPlaneDecode<Bits> Plane;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE uint4 pack(typename Plane::Pack16 p, uint sel) {
        if constexpr (Bits == 4u) {
            return uint4(p.lo, 0u, sel);
        } else {
            return uint4(p.lo, uint(p.hi), sel);
        }
    }

    static QS_DEVICE QS_FORCEINLINE void decode(
        uint4 c, thread float4& w0, thread float4& w1, thread float4& w2, thread float4& w3
    ) {
        typename Plane::Pack16 p = Plane::zero16();
        p.lo = c.xy;
        if constexpr (Bits == 5u) {
            p.hi = ushort(c.z);
        } else if constexpr (Bits == 6u) {
            p.hi = c.z;
        }
        float s, d;
        Plane::Params::decode_sd(c.w, s, d);
        Plane::decode16_raw(p, s, d, w0, w1, w2, w3);
    }
#endif
};

// =============================================================================
// 1. L1 HINTv2 Unified Decoders (`down_q [256, 8192*B/8]`, `down_ms [256, 512]`, `down_s [32, 256]`)
// =============================================================================

template <qs_u32 Bits, bool WithWrite, bool WithInj>
struct HcHintV2L1DecoderImpl {
    typedef HcHintL1DecoderImpl<QS_HC_L1_HINT8, WithWrite, WithInj> Base;
    typedef HalfBitsPlaneDecode<Bits> Plane;

    QS_STATIC_CONSTEXPR bool is_direct_tensor = Base::is_direct_tensor;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = Base::uses_tgp_staging;
    // Reuse `HcL1UnifiedCore`'s HINT8 non-affine FWHT256 path (dispatch tag lives in `Base`).
    QS_STATIC_CONSTEXPR HcL1QuantTag kQuant = Base::kQuant;
    QS_STATIC_CONSTEXPR bool kIsAffine = Base::kIsAffine;
    QS_STATIC_CONSTEXPR bool kWithWrite = Base::kWithWrite;
    QS_STATIC_CONSTEXPR bool kWithInj = Base::kWithInj;
    QS_STATIC_CONSTEXPR qs_u32 kTotalTgs = Base::kTotalTgs;
    QS_STATIC_CONSTEXPR QsReductionOrder kBm1ReductionOrder = Base::kBm1ReductionOrder;
    QS_STATIC_CONSTEXPR QsReductionOrder kBm2To8ReductionOrder = Base::kBm2To8ReductionOrder;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return Base::apply(ctx);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    typedef typename Base::DownCache DownCache;
    typedef typename Base::InjCache InjCache;
    typedef HcHintV2PackedChunk<Bits> Chunk;

    /// One row per group: the dot product runs once, so the chunks stay packed until then.
    static QS_DEVICE QS_FORCEINLINE bool unpacksLate() {
        return is_function_constant_defined(tnx_fc_hc_unified_rows) && tnx_fc_hc_unified_rows == 1;
    }

    static QS_DEVICE QS_FORCEINLINE uint4 cacheChunk(typename Plane::Pack16 p, uint sel) {
        return unpacksLate() ? Chunk::pack(p, sel) : Plane::unpack16_i8(p, sel);
    }

    static QS_DEVICE QS_FORCEINLINE float dotPackedStep16(
        const threadgroup bfloat* rot_s, uint step, uint half_sg, uint sub, uint4 chunk
    ) {
        float4 w0, w1, w2, w3;
        Chunk::decode(chunk, w0, w1, w2, w3);
        const uint k_rot = ((step << 1u) + half_sg) * 256u + (sub << 4u);
        // Same products and the same order of the sum as `Base::dotStep16`.
        return HcHintL2DecoderImpl<QS_HC_L2_HINT8, false>::dotWithW4(rot_s + k_rot, w0, w1, w2, w3);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE DownCache preloadDownWeights(
        QS_CONST_REF(Bindings) b,
        uint s_idx,
        uint n,
        uint half_sg,
        uint sub
    ) {
        DownCache dc;
        const device float* down_s = reinterpret_cast<const device float*>(b.qs__op_down_s);
        const device uchar* down_q = reinterpret_cast<const device uchar*>(b.qs__op_down_q);
        const device uchar* down_ms = reinterpret_cast<const device uchar*>(b.qs__op_down_ms);
        constexpr uint kK = uint(TNX_HC_COUNT) * uint(TNX_HC_HIDDEN);
        constexpr uint kNb = kK / 256u;
        constexpr uint kMsCols = kK / 16u;
        const uint ds_base = s_idx << 3u;
        const size_t row_bytes = size_t(kNb) * size_t(Plane::kBlockBytes);
        const device uchar* w_row = down_q + size_t(n) * row_bytes;
        const device uchar* ms_row = down_ms + size_t(n) * size_t(kMsCols);

        {
            const uint blk = ds_base + 0u + half_sg;
            dc.wq0 = cacheChunk(Plane::load16(w_row, blk, sub), uint(ms_row[(blk << 4u) + sub]));
            dc.ds0 = down_s[(blk << 8u) + n];
        }
        {
            const uint blk = ds_base + 2u + half_sg;
            dc.wq1 = cacheChunk(Plane::load16(w_row, blk, sub), uint(ms_row[(blk << 4u) + sub]));
            dc.ds1 = down_s[(blk << 8u) + n];
        }
        {
            const uint blk = ds_base + 4u + half_sg;
            dc.wq2 = cacheChunk(Plane::load16(w_row, blk, sub), uint(ms_row[(blk << 4u) + sub]));
            dc.ds2 = down_s[(blk << 8u) + n];
        }
        {
            const uint blk = ds_base + 6u + half_sg;
            dc.wq3 = cacheChunk(Plane::load16(w_row, blk, sub), uint(ms_row[(blk << 4u) + sub]));
            dc.ds3 = down_s[(blk << 8u) + n];
        }
        return dc;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 loadNormW(QS_CONST_REF(Bindings) b, uint nw_off, uint k_local) {
        return Base::loadNormW(b, nw_off, k_local);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE InjCache preloadInjW(QS_CONST_REF(Bindings) b, uint nw_off, uint k_local) {
        return Base::preloadInjW(b, nw_off, k_local);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 loadHAndMaybeWrite(
        QS_CONST_REF(Bindings) b, uint m_idx, uint s_idx, uint stream_off, uint k_local, thread float& sum_sq
    ) {
        return Base::loadHAndMaybeWrite(b, m_idx, s_idx, stream_off, k_local, sum_sq);
    }

    static QS_DEVICE QS_FORCEINLINE float dotDownCached(
        DownCache dc, uint half_sg, uint sub, const threadgroup bfloat* rot_s
    ) {
        if (!unpacksLate()) return Base::dotDownCached(dc, half_sg, sub, rot_s);
        float acc = 0.0f;
        acc = metal::fma(dotPackedStep16(rot_s, 0u, half_sg, sub, dc.wq0), dc.ds0, acc);
        acc = metal::fma(dotPackedStep16(rot_s, 1u, half_sg, sub, dc.wq1), dc.ds1, acc);
        acc = metal::fma(dotPackedStep16(rot_s, 2u, half_sg, sub, dc.wq2), dc.ds2, acc);
        acc = metal::fma(dotPackedStep16(rot_s, 3u, half_sg, sub, dc.wq3), dc.ds3, acc);
        return acc;
    }
#endif
};

// 12 concrete L1 HINTv2 decoder tag structs (3 widths x 2 write x 2 inj)
struct HcHint4v2L1NoWriteNoInjDecoder   { typedef HcHintV2L1DecoderImpl<4u, false, false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcHint4v2L1NoWriteWithInjDecoder { typedef HcHintV2L1DecoderImpl<4u, false, true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcHint4v2L1WriteNoInjDecoder     { typedef HcHintV2L1DecoderImpl<4u, true,  false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcHint4v2L1WriteWithInjDecoder   { typedef HcHintV2L1DecoderImpl<4u, true,  true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };

struct HcHint5v2L1NoWriteNoInjDecoder   { typedef HcHintV2L1DecoderImpl<5u, false, false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcHint5v2L1NoWriteWithInjDecoder { typedef HcHintV2L1DecoderImpl<5u, false, true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcHint5v2L1WriteNoInjDecoder     { typedef HcHintV2L1DecoderImpl<5u, true,  false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcHint5v2L1WriteWithInjDecoder   { typedef HcHintV2L1DecoderImpl<5u, true,  true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };

struct HcHint6v2L1NoWriteNoInjDecoder   { typedef HcHintV2L1DecoderImpl<6u, false, false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcHint6v2L1NoWriteWithInjDecoder { typedef HcHintV2L1DecoderImpl<6u, false, true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcHint6v2L1WriteNoInjDecoder     { typedef HcHintV2L1DecoderImpl<6u, true,  false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcHint6v2L1WriteWithInjDecoder   { typedef HcHintV2L1DecoderImpl<6u, true,  true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };

// =============================================================================
// 2. L2 HINTv2 Unified Decoders (`up_q [8192, 32*B]`, `up_ms [8192, 16]`, `up_s [8192]`)
//    Reads standard on-disk `[4, 2048, ...]` (`wrow = (h << 11) + j`) — ZERO JHS transpose!
// =============================================================================

template <qs_u32 Bits, bool WithInj>
struct HcHintV2L2DecoderImpl {
    typedef HcHintL2DecoderImpl<QS_HC_L2_HINT8, WithInj> Base;
    typedef HalfBitsPlaneDecode<Bits> Plane;

    QS_STATIC_CONSTEXPR bool is_direct_tensor = Base::is_direct_tensor;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = Base::uses_tgp_staging;
    // Reuse `HcL2UnifiedCore`'s HINT8 u2v non-affine path (dispatch tag lives in `Base`).
    QS_STATIC_CONSTEXPR HcL2QuantTag kQuant = Base::kQuant;
    QS_STATIC_CONSTEXPR bool kWithInj = Base::kWithInj;
    QS_STATIC_CONSTEXPR QsReductionOrder kBm1ReductionOrder = Base::kBm1ReductionOrder;
    QS_STATIC_CONSTEXPR QsReductionOrder kBm2To8ReductionOrder = Base::kBm2To8ReductionOrder;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return Base::apply(ctx);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    typedef HcHintV2PackedChunk<Bits> Chunk;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadUpWeights(
        QS_CONST_REF(Bindings) b,
        uint j,
        uint h,
        uint part,
        thread uint4& wv0,
        thread uint4& wv1,
        thread uint4& wv2,
        thread uint4& wv3,
        thread float& sc,
        thread float& bi
    ) {
        constexpr uint kMsCols = uint(TNX_HC_N_DOWN) / 16u;
        const uint wrow = h * uint(TNX_HC_HIDDEN) + j; // Standard on-disk [HC, HIDDEN, ...] = [K, ...]
        const device float* up_s = reinterpret_cast<const device float*>(b.qs__op_up_s);
        sc = (part == 0u) ? float(up_s[wrow]) : 0.0f;
        bi = 0.0f;
        const device uchar* up_q = reinterpret_cast<const device uchar*>(b.qs__op_up_q);
        const device uchar* up_ms = reinterpret_cast<const device uchar*>(b.qs__op_up_ms);
        const device uchar* blk_ptr = up_q + size_t(wrow) * size_t(Plane::kBlockBytes);
        const device uchar* ms_row = up_ms + size_t(wrow) * size_t(kMsCols);
        const uint sub0 = part << 2u;
        wv0 = Chunk::pack(Plane::load16_at_blk(blk_ptr, sub0 + 0u), uint(ms_row[sub0 + 0u]));
        wv1 = Chunk::pack(Plane::load16_at_blk(blk_ptr, sub0 + 1u), uint(ms_row[sub0 + 1u]));
        wv2 = Chunk::pack(Plane::load16_at_blk(blk_ptr, sub0 + 2u), uint(ms_row[sub0 + 2u]));
        wv3 = Chunk::pack(Plane::load16_at_blk(blk_ptr, sub0 + 3u), uint(ms_row[sub0 + 3u]));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadN4Elem(
        QS_CONST_REF(Bindings) b, uint m_row, uint h, uint j, uint part
    ) {
        return Base::loadN4Elem(b, m_row, h, j, part);
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void prepActs(
        QS_CONST_REF(Bindings) b, QS_PARAM_REF(Params) params, uint k_rows, uint sgid, uint lane, threadgroup bfloat* act_tg
    ) {
        Base::prepActs(b, params, k_rows, sgid, lane, act_tg);
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void prepActsHalf(
        QS_CONST_REF(Bindings) b, QS_PARAM_REF(Params) params, uint row_base, uint half_rows, uint sgid, uint lane, threadgroup bfloat* act_tg
    ) {
        Base::prepActsHalf(b, params, row_base, half_rows, sgid, lane, act_tg);
    }

    template <typename Store, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void reduceAndStoreInj(
        QS_CONST_REF(Bindings) b, QS_PARAM_REF(Params) params, uint k_rows, uint tid
    ) {
        Base::template reduceAndStoreInj<Store>(b, params, k_rows, tid);
    }

    static QS_DEVICE QS_FORCEINLINE void dotAccumChunk16AllRows(
        uint4 wv, const threadgroup bfloat* act_tg, uint k0, uint k_rows,
        thread float& acc0, thread float& acc1, thread float& acc2, thread float& acc3,
        thread float& acc4, thread float& acc5, thread float& acc6, thread float& acc7
    ) {
        float4 w0, w1, w2, w3;
        Chunk::decode(wv, w0, w1, w2, w3);
        if (k_rows > 0u) acc0 += Base::dotWithW4(act_tg + (0u << 8u) + k0, w0, w1, w2, w3);
        if (k_rows > 1u) acc1 += Base::dotWithW4(act_tg + (1u << 8u) + k0, w0, w1, w2, w3);
        if (k_rows > 2u) acc2 += Base::dotWithW4(act_tg + (2u << 8u) + k0, w0, w1, w2, w3);
        if (k_rows > 3u) acc3 += Base::dotWithW4(act_tg + (3u << 8u) + k0, w0, w1, w2, w3);
        if (k_rows > 4u) acc4 += Base::dotWithW4(act_tg + (4u << 8u) + k0, w0, w1, w2, w3);
        if (k_rows > 5u) acc5 += Base::dotWithW4(act_tg + (5u << 8u) + k0, w0, w1, w2, w3);
        if (k_rows > 6u) acc6 += Base::dotWithW4(act_tg + (6u << 8u) + k0, w0, w1, w2, w3);
        if (k_rows > 7u) acc7 += Base::dotWithW4(act_tg + (7u << 8u) + k0, w0, w1, w2, w3);
    }

    static QS_DEVICE QS_FORCEINLINE float reduceSigmoidAcc(float acc, float sc, uint part) {
        return Base::reduceSigmoidAcc(acc, sc, part);
    }
#endif
};

// 6 concrete L2 HINTv2 decoder tag structs (3 widths x 2 inj)
struct HcHint4v2L2NoInjDecoder   { typedef HcHintV2L2DecoderImpl<4u, false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcHint4v2L2WithInjDecoder { typedef HcHintV2L2DecoderImpl<4u, true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcHint5v2L2NoInjDecoder   { typedef HcHintV2L2DecoderImpl<5u, false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcHint5v2L2WithInjDecoder { typedef HcHintV2L2DecoderImpl<5u, true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcHint6v2L2NoInjDecoder   { typedef HcHintV2L2DecoderImpl<6u, false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcHint6v2L2WithInjDecoder { typedef HcHintV2L2DecoderImpl<6u, true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };

} // namespace qs_hooks

#endif // QS_HC_UNIFIED_HINTV2_DECODERS_QKH_HPP
