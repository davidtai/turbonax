// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Unified Hyper-Connection Decode/Verify Cores
// (`HcL1UnifiedCore` + `HcL2UnifiedCore`, `BM = 1..8`, `grid.z == 1`) and swappable quant hooks.
//
// Epic `quicksilver-ai/qwen4#208` Slice 2: Unifies Hyper-Connection Launch 1 and Launch 2 across:
//   - HINT8-B256F (`HcHint8L1Decoder`, `HcHint8L2Decoder`): INT8 weights + F32 block scales + FWHT256
//     (also serves HINT4L checkpoints, which store all 81 HC blocks as INT8 on disk per `qwen4` `model_weights.zig:1935-1970`)
//   - oQ4e Q8-G64 (`HcAffineQ8G64L1Decoder`, `HcAffineQ8G64L2Decoder`): packed U32 affine U8 weights + BF16 G64 scales/biases (unrotated)
//
// Architectural invariants:
//   1. `BM` strictly restricted to `1..8` (`grid.z == 1`), specialized via Metal function constant
//      `tnx_fc_hc_unified_rows [[function_constant(0)]]` (bound exclusively through `fc_pipeline`).
//   2. Every weight tile is streamed from device memory ONCE into scalar SSA registers and reused
//      across all `1..8` rows (0 LLVM AIR stack allocas, 0 runtime `sdiv/srem`, 0 fast-fp, 0 outlines).
//   3. `HcL2UnifiedCore` uses `u2v` 32-lane register-shuffle reductions (`simd_shuffle_xor` for
//      HINT8; exact `c = 0..31` left-to-right `simd_shuffle` for oQ4e) with ZERO `qw[NO*33]`
//      SMEM staging and a full 128-TG grid (`grid = (128, 1, 1)`). FWHT-256 rotation on `mixed`
//      (`4 KiB` at M=1, SLC-resident) stays in `encodeHint8Rot` rather than collapsing the GEMV
//      grid from 128 TGs to 8 TGs (which would leave 90% of M5 Ultra idle during the 2 MiB `up_w`
//      read).
//   4. 0-ULP bit-exact parity against pre-cutover dedicated HC kernels (pinned by N4 SHA-256
//      fixtures in `tests/n4_sha256_fixture.zig`) AND 0-ULP row invariance (`M = 2..8` == `M = 1`).
//
// Legacy decode HC cores (`HcL1FastCore`, `HcL2U2vCore`, `HcAffineQ8G64L1Core`, `HcAffineQ8G64L2Core`)
// were removed in Commit 5 after cutover.
//
// Documented Prefill Fusion Hook Slots (for follow-up prefill cutover slice — existing prefill
// `.qkh.hpp` files remain untouched in this slice for 0-byte AIR diff):
//   - `HcPrefillUpMixQuantB256Store` (slot `Binding::store_t` on `HcUpMixPrefillFromHCore`):
//     fuses `SplitMix64 + FWHT256 + B256F INT8 quant` onto `mixed[BM, BN]` in registers/SMEM
//     before writing `(mixed_q, mixed_s)` -> saves `-80 disp / -80 bar` on HINT8/HINT4L prefill.
//   - `HcAffineQ8PrefillSiluActLoader` (slot `Binding::in_t` on `HcAffineQ8G64PrefillUpMixCore`):
//     fuses `bfloat(v / (1.0f + exp(-v)))` on raw `down_out[M, 256]` during NAX A-tile load
//     -> saves `-80 disp / -80 bar` on oQ4e prefill.
//
// Requires `qs_kernel.h` and `SIGN_LUT_HEADER` (`tnx_sign_mask8_lut`) prepended at build time.

#ifndef QS_HC_UNIFIED_CORE_QKH_HPP
#define QS_HC_UNIFIED_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

#include "quant/quant_decoder_hooks.qkh.hpp"

#if !defined(TNX_HC_COUNT) || !defined(TNX_HC_HIDDEN) || !defined(TNX_HC_N_DOWN) || !defined(TNX_HC_EPS_BITS)
#error "TNX_HC_{COUNT,HIDDEN,N_DOWN,EPS_BITS} must be defined by turbonax-fusion-gen from groups/hc/src/graphs.zig"
#endif

static_assert(TNX_HC_COUNT == 4, "HcUnified cores serve HC == 4");
static_assert(TNX_HC_HIDDEN == 2048, "HcUnified cores serve HIDDEN == 2048");
static_assert(TNX_HC_N_DOWN == 256, "HcUnified cores serve N_DOWN == 256");
static_assert(QS_QUANT_MAX_DECODE_VERIFY_M == 8u, "Rule 2: HcUnified cores strictly serve BM = 1..8");

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
// Static Metal function constants bound exclusively via `fc_pipeline` (`turbonax#188`):
//   - slot 0: `tnx_fc_hc_unified_rows`    (L1: rows_per_tg in 1..8; L2 HINT8: m_rows in 1..8)
//   - slot 1: `tnx_fc_hc_unified_row_par` (L1 HINT8: 0 => grid=(132,1,1), 1 => grid=(M,132,1))
//   - slot 2: `tnx_fc_hc_unified_rps`     (L1 q8g64: 1 => weight-hoist M=1..2, 2 => RPS=2 M=3, 4 => RPS=4 M=4..8)
//   - slot 3: `tnx_fc_hc_unified_no`      (L2 q8g64 pre-#243: NO in {64, 128} for M=3, 6 => grid=(1, 8192/NO, M), TG=320)
// When undefined (e.g. unspecialized AIR verification), cores fall back safely without runtime div/rem.
constant int tnx_fc_hc_unified_rows    [[function_constant(0)]];
constant int tnx_fc_hc_unified_row_par [[function_constant(1)]];
constant int tnx_fc_hc_unified_rps     [[function_constant(2)]];
constant int tnx_fc_hc_unified_no      [[function_constant(3)]];
#endif

namespace qs_hooks {

// Struct-scoped FWHT256 helpers (zero file-scope `static` functions ->
// 0 warnings even under raw `-Wall -Wextra` across all HINT8/oQ4e instantiations).
struct HcUnifiedFwht256 {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE void bfly(thread float& a, thread float& b) {
        const float p = a;
        const float q = b;
        a = p + q;
        b = p - q;
    }

    template <ushort LB>
    static QS_DEVICE QS_FORCEINLINE void shufStage(
        thread float& v0, thread float& v1, thread float& v2, thread float& v3,
        thread float& v4, thread float& v5, thread float& v6, thread float& v7,
        uint lane
    ) {
        const bool neg = (lane & uint(LB)) != 0u;
        const float o0 = metal::simd_shuffle_xor(v0, LB); v0 = neg ? (o0 - v0) : (v0 + o0);
        const float o1 = metal::simd_shuffle_xor(v1, LB); v1 = neg ? (o1 - v1) : (v1 + o1);
        const float o2 = metal::simd_shuffle_xor(v2, LB); v2 = neg ? (o2 - v2) : (v2 + o2);
        const float o3 = metal::simd_shuffle_xor(v3, LB); v3 = neg ? (o3 - v3) : (v3 + o3);
        const float o4 = metal::simd_shuffle_xor(v4, LB); v4 = neg ? (o4 - v4) : (v4 + o4);
        const float o5 = metal::simd_shuffle_xor(v5, LB); v5 = neg ? (o5 - v5) : (v5 + o5);
        const float o6 = metal::simd_shuffle_xor(v6, LB); v6 = neg ? (o6 - v6) : (v6 + o6);
        const float o7 = metal::simd_shuffle_xor(v7, LB); v7 = neg ? (o7 - v7) : (v7 + o7);
    }

    static QS_DEVICE QS_FORCEINLINE void runScaled(
        thread float& v0, thread float& v1, thread float& v2, thread float& v3,
        thread float& v4, thread float& v5, thread float& v6, thread float& v7,
        uint lane
    ) {
        // Exact same 3 in-register butterfly + 5 simd_shuffle_xor + 1/16 scale order as `hc_fwht256.qkh.hpp`.
        bfly(v0, v1); bfly(v2, v3); bfly(v4, v5); bfly(v6, v7);
        bfly(v0, v2); bfly(v1, v3); bfly(v4, v6); bfly(v5, v7);
        bfly(v0, v4); bfly(v1, v5); bfly(v2, v6); bfly(v3, v7);
        shufStage<1>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
        shufStage<2>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
        shufStage<4>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
        shufStage<8>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
        shufStage<16>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
        const float inv_s256 = as_type<float>(0x3D800000u);
        v0 *= inv_s256; v1 *= inv_s256; v2 *= inv_s256; v3 *= inv_s256;
        v4 *= inv_s256; v5 *= inv_s256; v6 *= inv_s256; v7 *= inv_s256;
    }
#endif
};

// =============================================================================
// 1. L1 Unified Decoders & Stores (`HcL1UnifiedCore`)
// =============================================================================

// Rule 1 (`QsReductionOrder`) and Rule 2 (`QS_QUANT_MAX_DECODE_VERIFY_M == 8u`) come directly from
// Slice 1's single-owner `quant_decoder_hooks.qkh.hpp` (zero duplicate reduction-order enums).

enum HcL1QuantTag {
    QS_HC_L1_HINT8 = 0,
    QS_HC_L1_AFFINE_Q8G64 = 1,
};

// --- 1A. HINT8 L1 Decoder (FWHT256 + double-rounded RMSNorm) ---

template <HcL1QuantTag QuantTag, bool WithWrite, bool WithInj>
struct HcHintL1DecoderImpl {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR HcL1QuantTag kQuant = QuantTag;
    QS_STATIC_CONSTEXPR bool kIsAffine = false;
    QS_STATIC_CONSTEXPR bool kWithWrite = WithWrite;
    QS_STATIC_CONSTEXPR bool kWithInj = WithInj;
    QS_STATIC_CONSTEXPR qs_u32 kTotalTgs = 132u; // 4 stream TGs + 4 * 32 down TGs
    QS_STATIC_CONSTEXPR QsReductionOrder kBm1ReductionOrder = QsReductionOrder::kHcHintL1B256Simd32;
    QS_STATIC_CONSTEXPR QsReductionOrder kBm2To8ReductionOrder = QsReductionOrder::kHcHintL1B256Simd32;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(
            ctx.qs__op_h_in[(size_t)ctx.row_idx * (size_t)(TNX_HC_COUNT * TNX_HC_HIDDEN) + (size_t)ctx.col_idx]
        );
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    struct DownCache {
        uint4 wq0, wq1, wq2, wq3;
        float ds0, ds1, ds2, ds3;
    };

    struct InjCache {
        uint4 iw0, iw1, iw2, iw3;
    };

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
        const uint ds_base = s_idx << 3u; // s_idx * 8

        const device int8_t* down_q = reinterpret_cast<const device int8_t*>(b.qs__op_down_q);
        const device int8_t* w_row = down_q + n * 8192u + s_idx * 2048u;
        {
            const uint g_loc = 0u + half_sg;
            dc.wq0 = *reinterpret_cast<const device uint4*>(w_row + (g_loc << 8u) + (sub << 4u));
            dc.ds0 = down_s[((ds_base + g_loc) << 8u) + n];
        }
        {
            const uint g_loc = 2u + half_sg;
            dc.wq1 = *reinterpret_cast<const device uint4*>(w_row + (g_loc << 8u) + (sub << 4u));
            dc.ds1 = down_s[((ds_base + g_loc) << 8u) + n];
        }
        {
            const uint g_loc = 4u + half_sg;
            dc.wq2 = *reinterpret_cast<const device uint4*>(w_row + (g_loc << 8u) + (sub << 4u));
            dc.ds2 = down_s[((ds_base + g_loc) << 8u) + n];
        }
        {
            const uint g_loc = 6u + half_sg;
            dc.wq3 = *reinterpret_cast<const device uint4*>(w_row + (g_loc << 8u) + (sub << 4u));
            dc.ds3 = down_s[((ds_base + g_loc) << 8u) + n];
        }
        return dc;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 loadNormW(
        QS_CONST_REF(Bindings) b,
        uint nw_off,
        uint k_local
    ) {
        const device bfloat* norm_w = reinterpret_cast<const device bfloat*>(b.qs__op_norm_w);
        return *reinterpret_cast<const device uint4*>(norm_w + nw_off + k_local);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE InjCache preloadInjW(
        QS_CONST_REF(Bindings) b,
        uint nw_off,
        uint k_local
    ) {
        InjCache ic;
        if constexpr (WithInj) {
            const device bfloat* inj_w = reinterpret_cast<const device bfloat*>(b.qs__op_inj_w);
            const device uint4* iw4 = reinterpret_cast<const device uint4*>(inj_w + ((nw_off + k_local) << 2u));
            ic.iw0 = iw4[0];
            ic.iw1 = iw4[1];
            ic.iw2 = iw4[2];
            ic.iw3 = iw4[3];
        } else {
            ic.iw0 = uint4(0); ic.iw1 = uint4(0); ic.iw2 = uint4(0); ic.iw3 = uint4(0);
        }
        return ic;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 loadHAndMaybeWrite(
        QS_CONST_REF(Bindings) b,
        uint m_idx,
        uint s_idx,
        uint stream_off,
        uint k_local,
        thread float& sum_sq
    ) {
        const device bfloat* h_in = reinterpret_cast<const device bfloat*>(b.qs__op_h_in);
        const uint4 hu = *reinterpret_cast<const device uint4*>(h_in + stream_off + k_local);
        const metal::vec<bfloat, 4> h0 = as_type<metal::vec<bfloat, 4>>(hu.xy);
        const metal::vec<bfloat, 4> h1 = as_type<metal::vec<bfloat, 4>>(hu.zw);
        if constexpr (WithWrite) {
            const device bfloat* prev_out = reinterpret_cast<const device bfloat*>(b.qs__op_prev_out);
            const device bfloat* prev_inj = reinterpret_cast<const device bfloat*>(b.qs__op_prev_inj);
            const uint out_off = m_idx * uint(TNX_HC_HIDDEN);
            const float inj_s = float(prev_inj[(m_idx << 2u) + s_idx]);
            const uint4 pu = *reinterpret_cast<const device uint4*>(prev_out + out_off + k_local);
            const metal::vec<bfloat, 4> p0 = as_type<metal::vec<bfloat, 4>>(pu.xy);
            const metal::vec<bfloat, 4> p1 = as_type<metal::vec<bfloat, 4>>(pu.zw);
            metal::vec<bfloat, 4> w0;
            metal::vec<bfloat, 4> w1;
            #pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
                // Exact HcL1FastCore rounding: no intermediate bf16 round on `p * inj_s`.
                const bfloat bf0 = bfloat(float(h0[r]) + float(p0[r]) * inj_s);
                const bfloat bf1 = bfloat(float(h1[r]) + float(p1[r]) * inj_s);
                w0[r] = bf0;
                w1[r] = bf1;
                sum_sq = metal::fma(float(bf0), float(bf0), sum_sq);
                sum_sq = metal::fma(float(bf1), float(bf1), sum_sq);
            }
            return uint4(as_type<uint2>(w0), as_type<uint2>(w1));
        } else {
            #pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
                const float v0 = float(h0[r]);
                const float v1 = float(h1[r]);
                sum_sq = metal::fma(v0, v0, sum_sq);
                sum_sq = metal::fma(v1, v1, sum_sq);
            }
            return hu;
        }
    }

    static QS_DEVICE QS_FORCEINLINE float dotStep16(
        const threadgroup bfloat* rot_s,
        uint step,
        uint half_sg,
        uint sub,
        uint4 wq
    ) {
        const uint k_rot = ((step << 1u) + half_sg) * 256u + (sub << 4u);
        const threadgroup uint4* rp4 = reinterpret_cast<const threadgroup uint4*>(rot_s + k_rot);
        const uint4 rv0 = rp4[0];
        const uint4 rv1 = rp4[1];
        const float4 rr0 = float4(as_type<metal::vec<bfloat, 4>>(rv0.xy));
        const float4 rr1 = float4(as_type<metal::vec<bfloat, 4>>(rv0.zw));
        const float4 rr2 = float4(as_type<metal::vec<bfloat, 4>>(rv1.xy));
        const float4 rr3 = float4(as_type<metal::vec<bfloat, 4>>(rv1.zw));
        const char4 c0 = as_type<char4>(wq.x);
        const char4 c1 = as_type<char4>(wq.y);
        const char4 c2 = as_type<char4>(wq.z);
        const char4 c3 = as_type<char4>(wq.w);
        const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
        const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
        const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
        const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
        return metal::dot(w0, rr0) + metal::dot(w1, rr1) + metal::dot(w2, rr2) + metal::dot(w3, rr3);
    }

    static QS_DEVICE QS_FORCEINLINE float dotDownCached(
        DownCache dc,
        uint half_sg,
        uint sub,
        const threadgroup bfloat* rot_s
    ) {
        float acc = 0.0f;
        acc = metal::fma(dotStep16(rot_s, 0u, half_sg, sub, dc.wq0), dc.ds0, acc);
        acc = metal::fma(dotStep16(rot_s, 1u, half_sg, sub, dc.wq1), dc.ds1, acc);
        acc = metal::fma(dotStep16(rot_s, 2u, half_sg, sub, dc.wq2), dc.ds2, acc);
        acc = metal::fma(dotStep16(rot_s, 3u, half_sg, sub, dc.wq3), dc.ds3, acc);
        return acc;
    }
#endif
};

// --- 1B. oQ4e Affine Q8-G64 L1 Decoder (exact Stock MLX 0.33.0 / HcAffineQ8G64L1Core numerics) ---

template <bool WithWrite, bool WithInj>
struct HcAffineQ8G64L1DecoderImpl {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR HcL1QuantTag kQuant = QS_HC_L1_AFFINE_Q8G64;
    QS_STATIC_CONSTEXPR bool kIsAffine = true;
    QS_STATIC_CONSTEXPR bool kWithWrite = WithWrite;
    QS_STATIC_CONSTEXPR bool kWithInj = WithInj;
    QS_STATIC_CONSTEXPR qs_u32 kTotalTgs = WithInj ? 132u : 128u; // 4 * (32 + WithInj)
    QS_STATIC_CONSTEXPR QsReductionOrder kBm1ReductionOrder = QsReductionOrder::kHcAffineL1G64Simd32;
    QS_STATIC_CONSTEXPR QsReductionOrder kBm2To8ReductionOrder = QsReductionOrder::kHcAffineL1G64Simd32;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(
            ctx.qs__op_h_in[(size_t)ctx.row_idx * (size_t)(TNX_HC_COUNT * TNX_HC_HIDDEN) + (size_t)ctx.col_idx]
        );
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    struct DownSliceCache {
        uint2 w0, w1, w2, w3, w4, w5, w6, w7;
        float s0, s1, s2, s3, s4, s5, s6, s7;
        float b0, b1, b2, b3, b4, b5, b6, b7;
    };

    struct InjSliceCache {
        uint w0, w1, w2, w3, w4, w5, w6, w7;
        uint w8, w9, w10, w11, w12, w13, w14, w15;
        metal::vec<bfloat, 2> sb0, sb1, sb2, sb3, sb4, sb5, sb6, sb7;
        metal::vec<bfloat, 2> sb8, sb9, sb10, sb11, sb12, sb13, sb14, sb15;
    };

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadNormW(
        QS_CONST_REF(Bindings) b,
        uint s,
        uint t,
        thread float4& wv0,
        thread float4& wv1
    ) {
        const device bfloat* wp = reinterpret_cast<const device bfloat*>(b.qs__op_norm_w) + s * uint(TNX_HC_HIDDEN);
        wv0 = float4(
            float(wp[t + 0u * 256u]),
            float(wp[t + 1u * 256u]),
            float(wp[t + 2u * 256u]),
            float(wp[t + 3u * 256u])
        );
        wv1 = float4(
            float(wp[t + 4u * 256u]),
            float(wp[t + 5u * 256u]),
            float(wp[t + 6u * 256u]),
            float(wp[t + 7u * 256u])
        );
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadStream(
        QS_CONST_REF(Bindings) b,
        uint row,
        uint s,
        uint g,
        uint t,
        uint base,
        thread float4& v0,
        thread float4& v1,
        thread bfloat& y_mine
    ) {
        const device bfloat* xp = reinterpret_cast<const device bfloat*>(b.qs__op_h_in) + base;
        float ss = 0.0f;
        y_mine = bfloat(0.0f);
        if constexpr (WithWrite) {
            const device bfloat* bq = reinterpret_cast<const device bfloat*>(b.qs__op_prev_out) + row * uint(TNX_HC_HIDDEN);
            const device bfloat* gate = reinterpret_cast<const device bfloat*>(b.qs__op_prev_inj);
            const float g_s = float(gate[(row << 2u) + s]);
            // Exact Stock MLX / HcAffineQ8G64L1Core rounding: intermediate bf16 round on `bq * g_s`.
            const bfloat y0 = bfloat(float(xp[t + 0u * 256u]) + float(bfloat(float(bq[t + 0u * 256u]) * g_s)));
            const bfloat y1 = bfloat(float(xp[t + 1u * 256u]) + float(bfloat(float(bq[t + 1u * 256u]) * g_s)));
            const bfloat y2 = bfloat(float(xp[t + 2u * 256u]) + float(bfloat(float(bq[t + 2u * 256u]) * g_s)));
            const bfloat y3 = bfloat(float(xp[t + 3u * 256u]) + float(bfloat(float(bq[t + 3u * 256u]) * g_s)));
            const bfloat y4 = bfloat(float(xp[t + 4u * 256u]) + float(bfloat(float(bq[t + 4u * 256u]) * g_s)));
            const bfloat y5 = bfloat(float(xp[t + 5u * 256u]) + float(bfloat(float(bq[t + 5u * 256u]) * g_s)));
            const bfloat y6 = bfloat(float(xp[t + 6u * 256u]) + float(bfloat(float(bq[t + 6u * 256u]) * g_s)));
            const bfloat y7 = bfloat(float(xp[t + 7u * 256u]) + float(bfloat(float(bq[t + 7u * 256u]) * g_s)));
            if (g == 0u) y_mine = y0;
            if (g == 1u) y_mine = y1;
            if (g == 2u) y_mine = y2;
            if (g == 3u) y_mine = y3;
            if (g == 4u) y_mine = y4;
            if (g == 5u) y_mine = y5;
            if (g == 6u) y_mine = y6;
            if (g == 7u) y_mine = y7;
            v0 = float4(float(y0), float(y1), float(y2), float(y3));
            v1 = float4(float(y4), float(y5), float(y6), float(y7));
        } else {
            v0 = float4(
                float(xp[t + 0u * 256u]),
                float(xp[t + 1u * 256u]),
                float(xp[t + 2u * 256u]),
                float(xp[t + 3u * 256u])
            );
            v1 = float4(
                float(xp[t + 4u * 256u]),
                float(xp[t + 5u * 256u]),
                float(xp[t + 6u * 256u]),
                float(xp[t + 7u * 256u])
            );
        }
        ss += v0.x * v0.x;
        ss += v0.y * v0.y;
        ss += v0.z * v0.z;
        ss += v0.w * v0.w;
        ss += v1.x * v1.x;
        ss += v1.y * v1.y;
        ss += v1.z * v1.z;
        ss += v1.w * v1.w;
        return ss;
    }

    static QS_DEVICE QS_FORCEINLINE float qdotU8x8Vec(
        uint2 w2,
        float4 x0,
        float4 x1,
        float scale,
        float bias,
        float sum
    ) {
        const uchar4 c0 = as_type<uchar4>(w2.x);
        const uchar4 c1 = as_type<uchar4>(w2.y);
        float accum = 0.0f;
        accum += x0.x * float(c0.x);
        accum += x0.y * float(c0.y);
        accum += x0.z * float(c0.z);
        accum += x0.w * float(c0.w);
        accum += x1.x * float(c1.x);
        accum += x1.y * float(c1.y);
        accum += x1.z * float(c1.z);
        accum += x1.w * float(c1.w);
        return scale * accum + sum * bias;
    }

    static QS_DEVICE QS_FORCEINLINE float qdotU8x8Packed(
        uint2 w2,
        const threadgroup bfloat* xp,
        float scale,
        float bias
    ) {
        const uint4 xw = *reinterpret_cast<const threadgroup uint4*>(xp);
        const metal::vec<bfloat, 4> b0 = as_type<metal::vec<bfloat, 4>>(xw.xy);
        const metal::vec<bfloat, 4> b1 = as_type<metal::vec<bfloat, 4>>(xw.zw);
        const float4 x0 = float4(float(b0[0]), float(b0[1]), float(b0[2]), float(b0[3]));
        const float4 x1 = float4(float(b1[0]), float(b1[1]), float(b1[2]), float(b1[3]));
        float sum = 0.0f;
        sum += x0.x; sum += x0.y; sum += x0.z; sum += x0.w;
        sum += x1.x; sum += x1.y; sum += x1.z; sum += x1.w;
        return qdotU8x8Vec(w2, x0, x1, scale, bias, sum);
    }

    static QS_DEVICE QS_FORCEINLINE float qdotU8x4Packed(
        uint w_word,
        const threadgroup bfloat* xp,
        metal::vec<bfloat, 2> sb
    ) {
        const metal::vec<bfloat, 4> b0 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(xp);
        const float4 x0 = float4(float(b0[0]), float(b0[1]), float(b0[2]), float(b0[3]));
        float sum = 0.0f;
        sum += x0.x; sum += x0.y; sum += x0.z; sum += x0.w;
        const uchar4 c0 = as_type<uchar4>(w_word);
        float accum = 0.0f;
        accum += x0.x * float(c0.x);
        accum += x0.y * float(c0.y);
        accum += x0.z * float(c0.z);
        accum += x0.w * float(c0.w);
        return float(sb.x) * accum + sum * float(sb.y);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void runDownSliceRps(
        QS_CONST_REF(Bindings) b,
        uint ks,
        uint out_row,
        uint lane,
        const threadgroup bfloat* xs,
        uint k_rps,
        thread float& r0,
        thread float& r1,
        thread float& r2,
        thread float& r3
    ) {
        constexpr uint K_U32 = (TNX_HC_COUNT * TNX_HC_HIDDEN) / 4u;   // 2048
        constexpr uint SLICE_U32 = TNX_HC_HIDDEN / 4u;                // 512
        constexpr uint BLOCK_U32 = 64u;                               // 256 / 4
        constexpr uint GROUPS = (TNX_HC_COUNT * TNX_HC_HIDDEN) / 64u; // 128
        constexpr uint SLICE_G = TNX_HC_HIDDEN / 64u;                 // 32
        constexpr uint BLOCK_G = 4u;                                  // 256 / 64

        const device uint32_t* wq = reinterpret_cast<const device uint32_t*>(b.qs__op_down_w)
            + out_row * K_U32 + ks * SLICE_U32 + (lane << 1u);
        const device bfloat* sp = reinterpret_cast<const device bfloat*>(b.qs__op_down_s)
            + out_row * GROUPS + ks * SLICE_G + (lane >> 3u);
        const device bfloat* bp = reinterpret_cast<const device bfloat*>(b.qs__op_down_b)
            + out_row * GROUPS + ks * SLICE_G + (lane >> 3u);
        const threadgroup bfloat* xp = xs + (lane << 3u);

        r0 = 0.0f;
        r1 = 0.0f;
        r2 = 0.0f;
        r3 = 0.0f;

        for (uint k = 0u; k < 8u; ++k) {
            const uint4 xw = *reinterpret_cast<const threadgroup uint4*>(xp);
            const metal::vec<bfloat, 4> b0 = as_type<metal::vec<bfloat, 4>>(xw.xy);
            const metal::vec<bfloat, 4> b1 = as_type<metal::vec<bfloat, 4>>(xw.zw);
            const float4 x0 = float4(float(b0[0]), float(b0[1]), float(b0[2]), float(b0[3]));
            const float4 x1 = float4(float(b1[0]), float(b1[1]), float(b1[2]), float(b1[3]));
            float sum = 0.0f;
            sum += x0.x; sum += x0.y; sum += x0.z; sum += x0.w;
            sum += x1.x; sum += x1.y; sum += x1.z; sum += x1.w;

            r0 += qdotU8x8Vec(*reinterpret_cast<const device uint2*>(wq), x0, x1, float(sp[0]), float(bp[0]), sum);
            if (k_rps >= 2u) {
                r1 += qdotU8x8Vec(*reinterpret_cast<const device uint2*>(wq + K_U32), x0, x1, float(sp[GROUPS]), float(bp[GROUPS]), sum);
            }
            if (k_rps >= 4u) {
                r2 += qdotU8x8Vec(*reinterpret_cast<const device uint2*>(wq + 2u * K_U32), x0, x1, float(sp[2u * GROUPS]), float(bp[2u * GROUPS]), sum);
                r3 += qdotU8x8Vec(*reinterpret_cast<const device uint2*>(wq + 3u * K_U32), x0, x1, float(sp[3u * GROUPS]), float(bp[3u * GROUPS]), sum);
            }
            wq += BLOCK_U32;
            sp += BLOCK_G;
            bp += BLOCK_G;
            xp += 256u;
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float runInjectSlice(
        QS_CONST_REF(Bindings) b,
        uint ks,
        uint r,
        uint lane,
        const threadgroup bfloat* xs
    ) {
        if constexpr (WithInj) {
            constexpr uint K_U32 = (TNX_HC_COUNT * TNX_HC_HIDDEN) / 4u;   // 2048
            constexpr uint SLICE_U32 = TNX_HC_HIDDEN / 4u;                // 512
            constexpr uint BLOCK_U32 = 32u;                               // 128 / 4
            constexpr uint GROUPS = (TNX_HC_COUNT * TNX_HC_HIDDEN) / 64u; // 128
            constexpr uint SLICE_G = TNX_HC_HIDDEN / 64u;                 // 32
            constexpr uint BLOCK_G = 2u;                                  // 128 / 64

            const device uint32_t* wp = reinterpret_cast<const device uint32_t*>(b.qs__op_inject_w)
                + r * K_U32 + ks * SLICE_U32 + lane;
            const device bfloat* sp = reinterpret_cast<const device bfloat*>(b.qs__op_inject_s)
                + r * GROUPS + ks * SLICE_G + (lane >> 4u);
            const device bfloat* bp = reinterpret_cast<const device bfloat*>(b.qs__op_inject_b)
                + r * GROUPS + ks * SLICE_G + (lane >> 4u);
            const threadgroup bfloat* xp = xs + (lane << 2u);

            float res = 0.0f;
            for (uint k = 0u; k < 16u; ++k) {
                res += qdotU8x4Packed(wp[0], xp, metal::vec<bfloat, 2>(sp[0], bp[0]));
                wp += BLOCK_U32;
                sp += BLOCK_G;
                bp += BLOCK_G;
                xp += 128u;
            }
            return res;
        } else {
            return 0.0f;
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE DownSliceCache preloadDownSlice(
        QS_CONST_REF(Bindings) b,
        uint ks,
        uint out_row,
        uint lane
    ) {
        constexpr uint K_U32 = (TNX_HC_COUNT * TNX_HC_HIDDEN) / 4u; // 2048
        constexpr uint SLICE_U32 = TNX_HC_HIDDEN / 4u;              // 512
        constexpr uint BLOCK_U32 = 64u;                             // 256 bytes / 4
        constexpr uint GROUPS = (TNX_HC_COUNT * TNX_HC_HIDDEN) / 64u; // 128
        constexpr uint SLICE_G = TNX_HC_HIDDEN / 64u;                 // 32
        constexpr uint BLOCK_G = 4u;                                  // 256 / 64

        const device uint32_t* wp = reinterpret_cast<const device uint32_t*>(b.qs__op_down_w)
            + out_row * K_U32 + ks * SLICE_U32 + (lane << 1u);
        const device bfloat* sp = reinterpret_cast<const device bfloat*>(b.qs__op_down_s)
            + out_row * GROUPS + ks * SLICE_G + (lane >> 3u);
        const device bfloat* bp = reinterpret_cast<const device bfloat*>(b.qs__op_down_b)
            + out_row * GROUPS + ks * SLICE_G + (lane >> 3u);

        DownSliceCache c;
        c.w0 = *reinterpret_cast<const device uint2*>(wp + 0u * BLOCK_U32);
        c.w1 = *reinterpret_cast<const device uint2*>(wp + 1u * BLOCK_U32);
        c.w2 = *reinterpret_cast<const device uint2*>(wp + 2u * BLOCK_U32);
        c.w3 = *reinterpret_cast<const device uint2*>(wp + 3u * BLOCK_U32);
        c.w4 = *reinterpret_cast<const device uint2*>(wp + 4u * BLOCK_U32);
        c.w5 = *reinterpret_cast<const device uint2*>(wp + 5u * BLOCK_U32);
        c.w6 = *reinterpret_cast<const device uint2*>(wp + 6u * BLOCK_U32);
        c.w7 = *reinterpret_cast<const device uint2*>(wp + 7u * BLOCK_U32);
        c.s0 = float(sp[0u * BLOCK_G]); c.b0 = float(bp[0u * BLOCK_G]);
        c.s1 = float(sp[1u * BLOCK_G]); c.b1 = float(bp[1u * BLOCK_G]);
        c.s2 = float(sp[2u * BLOCK_G]); c.b2 = float(bp[2u * BLOCK_G]);
        c.s3 = float(sp[3u * BLOCK_G]); c.b3 = float(bp[3u * BLOCK_G]);
        c.s4 = float(sp[4u * BLOCK_G]); c.b4 = float(bp[4u * BLOCK_G]);
        c.s5 = float(sp[5u * BLOCK_G]); c.b5 = float(bp[5u * BLOCK_G]);
        c.s6 = float(sp[6u * BLOCK_G]); c.b6 = float(bp[6u * BLOCK_G]);
        c.s7 = float(sp[7u * BLOCK_G]); c.b7 = float(bp[7u * BLOCK_G]);
        return c;
    }

    static QS_DEVICE QS_FORCEINLINE float dotDownSliceCached(
        DownSliceCache c,
        uint lane,
        const threadgroup bfloat* xs
    ) {
        const threadgroup bfloat* xp = xs + (lane << 3u);
        float r0 = 0.0f;
        r0 += qdotU8x8Packed(c.w0, xp + 0u * 256u, c.s0, c.b0);
        r0 += qdotU8x8Packed(c.w1, xp + 1u * 256u, c.s1, c.b1);
        r0 += qdotU8x8Packed(c.w2, xp + 2u * 256u, c.s2, c.b2);
        r0 += qdotU8x8Packed(c.w3, xp + 3u * 256u, c.s3, c.b3);
        r0 += qdotU8x8Packed(c.w4, xp + 4u * 256u, c.s4, c.b4);
        r0 += qdotU8x8Packed(c.w5, xp + 5u * 256u, c.s5, c.b5);
        r0 += qdotU8x8Packed(c.w6, xp + 6u * 256u, c.s6, c.b6);
        r0 += qdotU8x8Packed(c.w7, xp + 7u * 256u, c.s7, c.b7);
        return r0;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE InjSliceCache preloadInjectSlice(
        QS_CONST_REF(Bindings) b,
        uint ks,
        uint r,
        uint lane
    ) {
        InjSliceCache c;
        if constexpr (WithInj) {
            constexpr uint K_U32 = (TNX_HC_COUNT * TNX_HC_HIDDEN) / 4u; // 2048
            constexpr uint SLICE_U32 = TNX_HC_HIDDEN / 4u;              // 512
            constexpr uint BLOCK_U32 = 32u;                             // 128 bytes / 4
            constexpr uint GROUPS = (TNX_HC_COUNT * TNX_HC_HIDDEN) / 64u; // 128
            constexpr uint SLICE_G = TNX_HC_HIDDEN / 64u;                 // 32
            constexpr uint BLOCK_G = 2u;                                  // 128 / 64

            const device uint32_t* wp = reinterpret_cast<const device uint32_t*>(b.qs__op_inject_w)
                + r * K_U32 + ks * SLICE_U32 + lane;
            const device bfloat* sp = reinterpret_cast<const device bfloat*>(b.qs__op_inject_s)
                + r * GROUPS + ks * SLICE_G + (lane >> 4u);
            const device bfloat* bp = reinterpret_cast<const device bfloat*>(b.qs__op_inject_b)
                + r * GROUPS + ks * SLICE_G + (lane >> 4u);

            c.w0  = wp[0u  * BLOCK_U32]; c.w1  = wp[1u  * BLOCK_U32];
            c.w2  = wp[2u  * BLOCK_U32]; c.w3  = wp[3u  * BLOCK_U32];
            c.w4  = wp[4u  * BLOCK_U32]; c.w5  = wp[5u  * BLOCK_U32];
            c.w6  = wp[6u  * BLOCK_U32]; c.w7  = wp[7u  * BLOCK_U32];
            c.w8  = wp[8u  * BLOCK_U32]; c.w9  = wp[9u  * BLOCK_U32];
            c.w10 = wp[10u * BLOCK_U32]; c.w11 = wp[11u * BLOCK_U32];
            c.w12 = wp[12u * BLOCK_U32]; c.w13 = wp[13u * BLOCK_U32];
            c.w14 = wp[14u * BLOCK_U32]; c.w15 = wp[15u * BLOCK_U32];
            c.sb0  = metal::vec<bfloat, 2>(sp[0u  * BLOCK_G], bp[0u  * BLOCK_G]);
            c.sb1  = metal::vec<bfloat, 2>(sp[1u  * BLOCK_G], bp[1u  * BLOCK_G]);
            c.sb2  = metal::vec<bfloat, 2>(sp[2u  * BLOCK_G], bp[2u  * BLOCK_G]);
            c.sb3  = metal::vec<bfloat, 2>(sp[3u  * BLOCK_G], bp[3u  * BLOCK_G]);
            c.sb4  = metal::vec<bfloat, 2>(sp[4u  * BLOCK_G], bp[4u  * BLOCK_G]);
            c.sb5  = metal::vec<bfloat, 2>(sp[5u  * BLOCK_G], bp[5u  * BLOCK_G]);
            c.sb6  = metal::vec<bfloat, 2>(sp[6u  * BLOCK_G], bp[6u  * BLOCK_G]);
            c.sb7  = metal::vec<bfloat, 2>(sp[7u  * BLOCK_G], bp[7u  * BLOCK_G]);
            c.sb8  = metal::vec<bfloat, 2>(sp[8u  * BLOCK_G], bp[8u  * BLOCK_G]);
            c.sb9  = metal::vec<bfloat, 2>(sp[9u  * BLOCK_G], bp[9u  * BLOCK_G]);
            c.sb10 = metal::vec<bfloat, 2>(sp[10u * BLOCK_G], bp[10u * BLOCK_G]);
            c.sb11 = metal::vec<bfloat, 2>(sp[11u * BLOCK_G], bp[11u * BLOCK_G]);
            c.sb12 = metal::vec<bfloat, 2>(sp[12u * BLOCK_G], bp[12u * BLOCK_G]);
            c.sb13 = metal::vec<bfloat, 2>(sp[13u * BLOCK_G], bp[13u * BLOCK_G]);
            c.sb14 = metal::vec<bfloat, 2>(sp[14u * BLOCK_G], bp[14u * BLOCK_G]);
            c.sb15 = metal::vec<bfloat, 2>(sp[15u * BLOCK_G], bp[15u * BLOCK_G]);
        }
        return c;
    }

    static QS_DEVICE QS_FORCEINLINE float dotInjectSliceCached(
        InjSliceCache c,
        uint lane,
        const threadgroup bfloat* xs
    ) {
        const threadgroup bfloat* xp = xs + (lane << 2u);
        float res = 0.0f;
        res += qdotU8x4Packed(c.w0,  xp + 0u  * 128u, c.sb0);
        res += qdotU8x4Packed(c.w1,  xp + 1u  * 128u, c.sb1);
        res += qdotU8x4Packed(c.w2,  xp + 2u  * 128u, c.sb2);
        res += qdotU8x4Packed(c.w3,  xp + 3u  * 128u, c.sb3);
        res += qdotU8x4Packed(c.w4,  xp + 4u  * 128u, c.sb4);
        res += qdotU8x4Packed(c.w5,  xp + 5u  * 128u, c.sb5);
        res += qdotU8x4Packed(c.w6,  xp + 6u  * 128u, c.sb6);
        res += qdotU8x4Packed(c.w7,  xp + 7u  * 128u, c.sb7);
        res += qdotU8x4Packed(c.w8,  xp + 8u  * 128u, c.sb8);
        res += qdotU8x4Packed(c.w9,  xp + 9u  * 128u, c.sb9);
        res += qdotU8x4Packed(c.w10, xp + 10u * 128u, c.sb10);
        res += qdotU8x4Packed(c.w11, xp + 11u * 128u, c.sb11);
        res += qdotU8x4Packed(c.w12, xp + 12u * 128u, c.sb12);
        res += qdotU8x4Packed(c.w13, xp + 13u * 128u, c.sb13);
        res += qdotU8x4Packed(c.w14, xp + 14u * 128u, c.sb14);
        res += qdotU8x4Packed(c.w15, xp + 15u * 128u, c.sb15);
        return res;
    }
#endif
};

// Concrete L1 Decoder tag structs (zero-size, 8 variants = 2 quants x 2 write x 2 inj)
struct HcHint8L1NoWriteNoInjDecoder   { typedef HcHintL1DecoderImpl<QS_HC_L1_HINT8,  false, false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcHint8L1NoWriteWithInjDecoder { typedef HcHintL1DecoderImpl<QS_HC_L1_HINT8,  false, true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcHint8L1WriteNoInjDecoder     { typedef HcHintL1DecoderImpl<QS_HC_L1_HINT8,  true,  false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcHint8L1WriteWithInjDecoder   { typedef HcHintL1DecoderImpl<QS_HC_L1_HINT8,  true,  true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };

struct HcAffineQ8G64L1NoWriteNoInjDecoder   { typedef HcAffineQ8G64L1DecoderImpl<false, false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcAffineQ8G64L1NoWriteWithInjDecoder { typedef HcAffineQ8G64L1DecoderImpl<false, true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcAffineQ8G64L1WriteNoInjDecoder     { typedef HcAffineQ8G64L1DecoderImpl<true,  false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcAffineQ8G64L1WriteWithInjDecoder   { typedef HcAffineQ8G64L1DecoderImpl<true,  true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };

// --- 1C. L1 Unified Stores ---

template <bool WithWrite, bool WithInj>
struct HcHintL1StoreImpl {
    QS_STATIC_CONSTEXPR bool kWithWrite = WithWrite;
    QS_STATIC_CONSTEXPR bool kWithInj = WithInj;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_down_part[(size_t)ctx.row_idx * (size_t)(TNX_HC_COUNT * TNX_HC_N_DOWN) + (size_t)ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeDownPart(
        QS_CONST_REF(Bindings) b,
        uint m_idx,
        uint s_idx,
        uint n,
        float val
    ) {
        device float* down_part = reinterpret_cast<device float*>(b.qs__op_down_part);
        down_part[(((m_idx << 2u) + s_idx) << 8u) + n] = val;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeInjPart(
        QS_CONST_REF(Bindings) b,
        uint m_idx,
        uint s_idx,
        uint o,
        float val
    ) {
        device float* inj_part = reinterpret_cast<device float*>(b.qs__op_inj_part);
        inj_part[(((m_idx << 2u) + s_idx) << 2u) + o] = val;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeStreamOutputs(
        QS_CONST_REF(Bindings) b,
        uint stream_off,
        uint k_local,
        uint4 x_reg,
        uint4 n4_reg
    ) {
        if constexpr (WithWrite) {
            device bfloat* h_next = reinterpret_cast<device bfloat*>(b.qs__op_h_next);
            *reinterpret_cast<device uint4*>(h_next + stream_off + k_local) = x_reg;
        }
        device bfloat* n4 = reinterpret_cast<device bfloat*>(b.qs__op_n4);
        *reinterpret_cast<device uint4*>(n4 + stream_off + k_local) = n4_reg;
    }
#endif
};

template <bool WithWrite>
struct HcAffineQ8G64L1StoreImpl {
    QS_STATIC_CONSTEXPR bool kWithWrite = WithWrite;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_parts[(size_t)ctx.row_idx * (size_t)(TNX_HC_COUNT * (TNX_HC_N_DOWN + TNX_HC_COUNT)) + (size_t)ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storePart(
        QS_CONST_REF(Bindings) b,
        uint row,
        uint ks,
        uint idx,
        float val
    ) {
        constexpr uint PR = uint(TNX_HC_N_DOWN + TNX_HC_COUNT); // 260
        device float* pp = reinterpret_cast<device float*>(b.qs__op_parts)
            + ((row << 2u) + ks) * PR;
        pp[idx] = val;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeStreamStrip(
        QS_CONST_REF(Bindings) b,
        uint at,
        bfloat n_mine,
        bfloat y_mine
    ) {
        reinterpret_cast<device bfloat*>(b.qs__op_xn)[at] = n_mine;
        if constexpr (WithWrite) {
            reinterpret_cast<device bfloat*>(b.qs__op_h_next)[at] = y_mine;
        }
    }
#endif
};

struct HcUnifiedHintL1NoWriteNoInjStore   { typedef HcHintL1StoreImpl<false, false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };
struct HcUnifiedHintL1NoWriteWithInjStore { typedef HcHintL1StoreImpl<false, true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };
struct HcUnifiedHintL1WriteNoInjStore     { typedef HcHintL1StoreImpl<true,  false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };
struct HcUnifiedHintL1WriteWithInjStore   { typedef HcHintL1StoreImpl<true,  true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };

struct HcUnifiedAffineL1NoWriteStore { typedef HcAffineQ8G64L1StoreImpl<false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };
struct HcUnifiedAffineL1WriteStore   { typedef HcAffineQ8G64L1StoreImpl<true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };

// =============================================================================
// 2. L2 Unified Decoders & Stores (`HcL2UnifiedCore`, `u2v` 0-`qw`-SMEM register shuffle)
// =============================================================================

enum HcL2QuantTag {
    QS_HC_L2_HINT8 = 0,
    QS_HC_L2_AFFINE_Q8G64 = 1,
};

// --- 2A. HINT8 L2 Decoder (exact HcL2U2vCore numerics, 0 stack allocas) ---

template <HcL2QuantTag QuantTag, bool WithInj>
struct HcHintL2DecoderImpl {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR HcL2QuantTag kQuant = QuantTag;
    QS_STATIC_CONSTEXPR bool kWithInj = WithInj;
    QS_STATIC_CONSTEXPR QsReductionOrder kBm1ReductionOrder = QsReductionOrder::kHcHintL2U2vXor12Xor48;
    QS_STATIC_CONSTEXPR QsReductionOrder kBm2To8ReductionOrder = QsReductionOrder::kHcHintL2U2vXor12Xor48;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_down_part[(size_t)ctx.row_idx * 256u + (size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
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
        const uint wrow = (j << 2u) + h; // JHS [2048, 4, ...]
        const device float* up_s = reinterpret_cast<const device float*>(b.qs__op_up_s);
        sc = (part == 0u) ? float(up_s[wrow]) : 0.0f;
        bi = 0.0f;
        const device int8_t* up_q = reinterpret_cast<const device int8_t*>(b.qs__op_up_q);
        const device uint4* wq4 = reinterpret_cast<const device uint4*>(up_q + (wrow << 8u)) + (part << 2u);
        wv0 = wq4[0];
        wv1 = wq4[1];
        wv2 = wq4[2];
        wv3 = wq4[3];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadN4Elem(
        QS_CONST_REF(Bindings) b,
        uint m_row,
        uint h,
        uint j,
        uint part
    ) {
        if (part != 0u) return 0.0f;
        const device bfloat* n4 = reinterpret_cast<const device bfloat*>(b.qs__op_n4);
        return float(n4[(((m_row << 2u) + h) << 11u) + j]);
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void prepActs(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) params,
        uint k_rows,
        uint sgid,
        uint lane,
        threadgroup bfloat* act_tg
    ) {
        (void)params;
        const device float* down_part = reinterpret_cast<const device float*>(b.qs__op_down_part);
        const uint smask = tnx_sign_mask8_lut(lane << 3u);
        // NSG == 8 and k_rows <= 8: each warp processes at most 1 row!
        if (sgid < k_rows) {
            const uint m_row = sgid;
            float4 dp0 = float4(0.0f);
            float4 dp1 = float4(0.0f);
            #pragma clang loop unroll(full)
            for (uint s_i = 0u; s_i < 4u; ++s_i) {
                const uint dp_off = (((m_row << 2u) + s_i) << 8u) + (lane << 3u);
                dp0 += *reinterpret_cast<const device float4*>(down_part + dp_off);
                dp1 += *reinterpret_cast<const device float4*>(down_part + dp_off + 4u);
            }
            const float a0 = float(bfloat(dp0[0])), a1 = float(bfloat(dp0[1]));
            const float a2 = float(bfloat(dp0[2])), a3 = float(bfloat(dp0[3]));
            const float a4 = float(bfloat(dp1[0])), a5 = float(bfloat(dp1[1]));
            const float a6 = float(bfloat(dp1[2])), a7 = float(bfloat(dp1[3]));
            const float sw0 = a0 / (1.0f + metal::fast::exp(-a0));
            const float sw1 = a1 / (1.0f + metal::fast::exp(-a1));
            const float sw2 = a2 / (1.0f + metal::fast::exp(-a2));
            const float sw3 = a3 / (1.0f + metal::fast::exp(-a3));
            const float sw4 = a4 / (1.0f + metal::fast::exp(-a4));
            const float sw5 = a5 / (1.0f + metal::fast::exp(-a5));
            const float sw6 = a6 / (1.0f + metal::fast::exp(-a6));
            const float sw7 = a7 / (1.0f + metal::fast::exp(-a7));

            float v0 = ((smask & 1u) != 0u) ? -sw0 : sw0;
            float v1 = (((smask >> 1u) & 1u) != 0u) ? -sw1 : sw1;
            float v2 = (((smask >> 2u) & 1u) != 0u) ? -sw2 : sw2;
            float v3 = (((smask >> 3u) & 1u) != 0u) ? -sw3 : sw3;
            float v4 = (((smask >> 4u) & 1u) != 0u) ? -sw4 : sw4;
            float v5 = (((smask >> 5u) & 1u) != 0u) ? -sw5 : sw5;
            float v6 = (((smask >> 6u) & 1u) != 0u) ? -sw6 : sw6;
            float v7 = (((smask >> 7u) & 1u) != 0u) ? -sw7 : sw7;

            HcUnifiedFwht256::runScaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);
            const metal::vec<bfloat, 4> ab0 = metal::vec<bfloat, 4>(bfloat(v0), bfloat(v1), bfloat(v2), bfloat(v3));
            const metal::vec<bfloat, 4> ab1 = metal::vec<bfloat, 4>(bfloat(v4), bfloat(v5), bfloat(v6), bfloat(v7));
            *reinterpret_cast<threadgroup uint4*>(act_tg + (m_row << 8u) + (lane << 3u)) =
                uint4(as_type<uint2>(ab0), as_type<uint2>(ab1));
        }
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void prepActsHalf(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) params,
        uint row_base,
        uint half_rows,
        uint sgid,
        uint lane,
        threadgroup bfloat* act_tg
    ) {
        (void)params;
        const device float* down_part = reinterpret_cast<const device float*>(b.qs__op_down_part);
        const uint smask = tnx_sign_mask8_lut(lane << 3u);
        // NSG == 4, half_rows <= 8: each warp processes up to 2 rows (sgid and sgid + 4),
        // with the exact same per-row down_part sum, bf16 round, SiLU, sign mask, and FWHT256.
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint m_local = sgid + (pass << 2u);
            if (m_local < half_rows) {
                const uint m_row = row_base + m_local;
                float4 dp0 = float4(0.0f);
                float4 dp1 = float4(0.0f);
                #pragma clang loop unroll(full)
                for (uint s_i = 0u; s_i < 4u; ++s_i) {
                    const uint dp_off = (((m_row << 2u) + s_i) << 8u) + (lane << 3u);
                    dp0 += *reinterpret_cast<const device float4*>(down_part + dp_off);
                    dp1 += *reinterpret_cast<const device float4*>(down_part + dp_off + 4u);
                }
                const float ha0 = float(bfloat(dp0[0])), ha1 = float(bfloat(dp0[1]));
                const float ha2 = float(bfloat(dp0[2])), ha3 = float(bfloat(dp0[3]));
                const float ha4 = float(bfloat(dp1[0])), ha5 = float(bfloat(dp1[1]));
                const float ha6 = float(bfloat(dp1[2])), ha7 = float(bfloat(dp1[3]));
                const float hsw0 = ha0 / (1.0f + metal::fast::exp(-ha0));
                const float hsw1 = ha1 / (1.0f + metal::fast::exp(-ha1));
                const float hsw2 = ha2 / (1.0f + metal::fast::exp(-ha2));
                const float hsw3 = ha3 / (1.0f + metal::fast::exp(-ha3));
                const float hsw4 = ha4 / (1.0f + metal::fast::exp(-ha4));
                const float hsw5 = ha5 / (1.0f + metal::fast::exp(-ha5));
                const float hsw6 = ha6 / (1.0f + metal::fast::exp(-ha6));
                const float hsw7 = ha7 / (1.0f + metal::fast::exp(-ha7));

                float v0 = ((smask & 1u) != 0u) ? -hsw0 : hsw0;
                float v1 = (((smask >> 1u) & 1u) != 0u) ? -hsw1 : hsw1;
                float v2 = (((smask >> 2u) & 1u) != 0u) ? -hsw2 : hsw2;
                float v3 = (((smask >> 3u) & 1u) != 0u) ? -hsw3 : hsw3;
                float v4 = (((smask >> 4u) & 1u) != 0u) ? -hsw4 : hsw4;
                float v5 = (((smask >> 5u) & 1u) != 0u) ? -hsw5 : hsw5;
                float v6 = (((smask >> 6u) & 1u) != 0u) ? -hsw6 : hsw6;
                float v7 = (((smask >> 7u) & 1u) != 0u) ? -hsw7 : hsw7;

                HcUnifiedFwht256::runScaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);
                const metal::vec<bfloat, 4> ab0 = metal::vec<bfloat, 4>(bfloat(v0), bfloat(v1), bfloat(v2), bfloat(v3));
                const metal::vec<bfloat, 4> ab1 = metal::vec<bfloat, 4>(bfloat(v4), bfloat(v5), bfloat(v6), bfloat(v7));
                *reinterpret_cast<threadgroup uint4*>(act_tg + (m_local << 8u) + (lane << 3u)) =
                    uint4(as_type<uint2>(ab0), as_type<uint2>(ab1));
            }
        }
    }

    template <typename Store, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void reduceAndStoreInj(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) params,
        uint k_rows,
        uint tid
    ) {
        (void)params;
        if constexpr (WithInj) {
            if (tid < (k_rows << 2u)) {
                const device float* inj_part = reinterpret_cast<const device float*>(b.qs__op_inj_part);
                const uint m_row = tid >> 2u;
                const uint o = tid & 3u;
                float tot = 0.0f;
                #pragma clang loop unroll(full)
                for (uint s_idx = 0u; s_idx < 4u; ++s_idx) {
                    tot += inj_part[(((m_row << 2u) + s_idx) << 2u) + o];
                }
                const float raw_bf = float(bfloat(tot));
                Store::storeInj(b, m_row, o, bfloat(2.0f / (1.0f + metal::fast::exp(-raw_bf))));
            }
        }
    }

    static QS_DEVICE QS_FORCEINLINE float dotWithW4(
        const threadgroup bfloat* act_ptr,
        float4 w0,
        float4 w1,
        float4 w2,
        float4 w3
    ) {
        const threadgroup uint4* ap4 = reinterpret_cast<const threadgroup uint4*>(act_ptr);
        const uint4 av0 = ap4[0];
        const uint4 av1 = ap4[1];
        return metal::dot(w0, float4(as_type<metal::vec<bfloat, 4>>(av0.xy))) +
               metal::dot(w1, float4(as_type<metal::vec<bfloat, 4>>(av0.zw))) +
               metal::dot(w2, float4(as_type<metal::vec<bfloat, 4>>(av1.xy))) +
               metal::dot(w3, float4(as_type<metal::vec<bfloat, 4>>(av1.zw)));
    }

    static QS_DEVICE QS_FORCEINLINE void dotAccumChunk16AllRows(
        uint4 wv,
        const threadgroup bfloat* act_tg,
        uint k0,
        uint k_rows,
        thread float& acc0,
        thread float& acc1,
        thread float& acc2,
        thread float& acc3,
        thread float& acc4,
        thread float& acc5,
        thread float& acc6,
        thread float& acc7
    ) {
        // Hoist char4 -> float4 unpack ONCE per weight chunk across all BM = 1..8 rows
        // (verbatim HcL2U2vCore loop order; 0 stack allocas, 0-ULP identical).
        const char4 c0 = as_type<char4>(wv.x);
        const char4 c1 = as_type<char4>(wv.y);
        const char4 c2 = as_type<char4>(wv.z);
        const char4 c3 = as_type<char4>(wv.w);
        const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
        const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
        const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
        const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
        if (k_rows > 0u) acc0 += dotWithW4(act_tg + (0u << 8u) + k0, w0, w1, w2, w3);
        if (k_rows > 1u) acc1 += dotWithW4(act_tg + (1u << 8u) + k0, w0, w1, w2, w3);
        if (k_rows > 2u) acc2 += dotWithW4(act_tg + (2u << 8u) + k0, w0, w1, w2, w3);
        if (k_rows > 3u) acc3 += dotWithW4(act_tg + (3u << 8u) + k0, w0, w1, w2, w3);
        if (k_rows > 4u) acc4 += dotWithW4(act_tg + (4u << 8u) + k0, w0, w1, w2, w3);
        if (k_rows > 5u) acc5 += dotWithW4(act_tg + (5u << 8u) + k0, w0, w1, w2, w3);
        if (k_rows > 6u) acc6 += dotWithW4(act_tg + (6u << 8u) + k0, w0, w1, w2, w3);
        if (k_rows > 7u) acc7 += dotWithW4(act_tg + (7u << 8u) + k0, w0, w1, w2, w3);
    }

    static QS_DEVICE QS_FORCEINLINE float reduceSigmoidAcc(
        float acc,
        float sc,
        uint part
    ) {
        acc += metal::simd_shuffle_xor(acc, ushort(1));
        acc += metal::simd_shuffle_xor(acc, ushort(2));
        return (part == 0u) ? (1.0f / (1.0f + metal::fast::exp(-(acc * sc)))) : 0.0f;
    }
#endif
};

// --- 2B. oQ4e Affine Q8-G64 L2 Decoder (right-sized `q[32 * 33]`, 4736 B SMEM, TG=256, 4x MLP, 0-ULP exact) ---

template <bool WithInj>
struct HcAffineQ8G64L2DecoderImpl {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR HcL2QuantTag kQuant = QS_HC_L2_AFFINE_Q8G64;
    QS_STATIC_CONSTEXPR bool kWithInj = WithInj;
    QS_STATIC_CONSTEXPR QsReductionOrder kBm1ReductionOrder = QsReductionOrder::kHcAffineL2U2vSeq32Xor48;
    QS_STATIC_CONSTEXPR QsReductionOrder kBm2To8ReductionOrder = QsReductionOrder::kHcAffineL2U2vSeq32Xor48;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_parts[(size_t)ctx.row_idx * (size_t)(TNX_HC_COUNT * (TNX_HC_N_DOWN + TNX_HC_COUNT)) + (size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadXn(
        QS_CONST_REF(Bindings) b,
        uint row,
        uint n
    ) {
        constexpr uint K = uint(TNX_HC_COUNT * TNX_HC_HIDDEN); // 8192
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_xn)[row * K + n]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadXnAt(
        QS_CONST_REF(Bindings) b,
        uint row,
        uint wrow
    ) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_xn)[(row << 13u) + wrow]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float sumPart(
        QS_CONST_REF(Bindings) b,
        uint row,
        uint idx
    ) {
        constexpr uint PR = uint(TNX_HC_N_DOWN + TNX_HC_COUNT); // 260
        const device float* pp = reinterpret_cast<const device float*>(b.qs__op_parts)
            + (row << 2u) * PR;
        return pp[idx] + pp[PR + idx] + pp[2u * PR + idx] + pp[3u * PR + idx];
    }

    static QS_DEVICE QS_FORCEINLINE float dot8FromF32(
        uint2 w2,
        float4 x0,
        float4 x1,
        float sum,
        float sc,
        float bi
    ) {
        const uchar4 c0 = as_type<uchar4>(w2.x);
        const uchar4 c1 = as_type<uchar4>(w2.y);
        float accum = 0.0f;
        accum += x0.x * float(c0.x);
        accum += x0.y * float(c0.y);
        accum += x0.z * float(c0.z);
        accum += x0.w * float(c0.w);
        accum += x1.x * float(c1.x);
        accum += x1.y * float(c1.y);
        accum += x1.z * float(c1.z);
        accum += x1.w * float(c1.w);
        return sc * accum + sum * bi;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void dot4StreamsToQ(
        QS_CONST_REF(Bindings) b,
        uint h_w,
        uint c,
        uint gq,
        float4 x0,
        float4 x1,
        float sum,
        threadgroup float* q_base
    ) {
        const device uint2* uw = reinterpret_cast<const device uint2*>(b.qs__op_up_w);
        const device bfloat* us = reinterpret_cast<const device bfloat*>(b.qs__op_up_s);
        const device bfloat* ub = reinterpret_cast<const device bfloat*>(b.qs__op_up_b);
        const uint nj0 = (0u << 11u) + h_w;
        const uint nj1 = (1u << 11u) + h_w;
        const uint nj2 = (2u << 11u) + h_w;
        const uint nj3 = (3u << 11u) + h_w;
        // 4-way parallel device loads across the 4 streams of column `h_w`.
        const uint2 w0 = uw[(nj0 << 5u) + c];
        const uint2 w1 = uw[(nj1 << 5u) + c];
        const uint2 w2 = uw[(nj2 << 5u) + c];
        const uint2 w3 = uw[(nj3 << 5u) + c];
        const float sc0 = float(us[(nj0 << 2u) + gq]);
        const float bi0 = float(ub[(nj0 << 2u) + gq]);
        const float sc1 = float(us[(nj1 << 2u) + gq]);
        const float bi1 = float(ub[(nj1 << 2u) + gq]);
        const float sc2 = float(us[(nj2 << 2u) + gq]);
        const float bi2 = float(ub[(nj2 << 2u) + gq]);
        const float sc3 = float(us[(nj3 << 2u) + gq]);
        const float bi3 = float(ub[(nj3 << 2u) + gq]);
        q_base[0u * 33u + c] = dot8FromF32(w0, x0, x1, sum, sc0, bi0);
        q_base[1u * 33u + c] = dot8FromF32(w1, x0, x1, sum, sc1, bi1);
        q_base[2u * 33u + c] = dot8FromF32(w2, x0, x1, sum, sc2, bi2);
        q_base[3u * 33u + c] = dot8FromF32(w3, x0, x1, sum, sc3, bi3);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float upDot8Packed(
        QS_CONST_REF(Bindings) b,
        uint nj,
        uint gq,
        uint c,
        float4 x0,
        float4 x1,
        float sum
    ) {
        const uint2 w2 = reinterpret_cast<const device uint2*>(b.qs__op_up_w)[(nj << 5u) + c];
        const uint gi = (nj << 2u) + gq;
        const float sc = float(reinterpret_cast<const device bfloat*>(b.qs__op_up_s)[gi]);
        const float bi = float(reinterpret_cast<const device bfloat*>(b.qs__op_up_b)[gi]);
        const uchar4 c0 = as_type<uchar4>(w2.x);
        const uchar4 c1 = as_type<uchar4>(w2.y);
        float accum = 0.0f;
        accum += x0.x * float(c0.x);
        accum += x0.y * float(c0.y);
        accum += x0.z * float(c0.z);
        accum += x0.w * float(c0.w);
        accum += x1.x * float(c1.x);
        accum += x1.y * float(c1.y);
        accum += x1.z * float(c1.z);
        accum += x1.w * float(c1.w);
        return sc * accum + sum * bi;
    }
#endif
};

// Concrete L2 Decoder tag structs (zero-size, 4 variants = 2 quants x 2 inj)
struct HcHint8L2NoInjDecoder   { typedef HcHintL2DecoderImpl<QS_HC_L2_HINT8,  false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcHint8L2WithInjDecoder { typedef HcHintL2DecoderImpl<QS_HC_L2_HINT8,  true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };

struct HcAffineQ8G64L2NoInjDecoder   { typedef HcAffineQ8G64L2DecoderImpl<false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcAffineQ8G64L2WithInjDecoder { typedef HcAffineQ8G64L2DecoderImpl<true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };

// --- 2C. L2 Unified Stores (`Bf16Identity`, full 128-TG grid; rotation runs via `encodeHint8Rot` on SLC `mixed`) ---

template <bool WithInj>
struct HcL2UnifiedStoreImpl {
    QS_STATIC_CONSTEXPR bool kWithInj = WithInj;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_mixed[(size_t)ctx.row_idx * (size_t)TNX_HC_HIDDEN + (size_t)ctx.col_idx] = qs_f32_to_bf16_rne(v);
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeMixed(
        QS_CONST_REF(Bindings) b,
        uint m_row,
        uint j,
        bfloat val
    ) {
        device bfloat* mixed = reinterpret_cast<device bfloat*>(b.qs__op_mixed);
        mixed[(m_row << 11u) + j] = val;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeInj(
        QS_CONST_REF(Bindings) b,
        uint m_row,
        uint o,
        bfloat val
    ) {
        if constexpr (WithInj) {
            device bfloat* inj = reinterpret_cast<device bfloat*>(b.qs__op_inj);
            inj[(m_row << 2u) + o] = val;
        }
    }
#endif
};

struct HcUnifiedL2NoInjIdStore   { typedef HcL2UnifiedStoreImpl<false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };
struct HcUnifiedL2WithInjIdStore { typedef HcL2UnifiedStoreImpl<true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };

} // namespace qs_hooks

namespace qs_cores {

template <typename StoreT>
struct qs_hc_unified_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_hc_unified_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

// =============================================================================
// 3. Canonical Unified L1 Core (`HcL1UnifiedCore`, `BM = 1..8`, `grid.z == 1`)
// =============================================================================

struct HcL1UnifiedCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        // red[16] f32 (64 B, double-buffered across rows) + union{ stage[2048] bf16 (4096 B), red_inj[64] f32 (256 B) }
        return 4160u;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) params,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
        typedef typename Binding::in_t::Impl Decoder;
        typedef typename qs_hc_unified_unwrap_store<typename Binding::store_t>::type::Impl Store;
        static_assert(
            ::qs_hooks::QsAssertRowInvariantOrder<
                Decoder::kBm1ReductionOrder,
                Decoder::kBm2To8ReductionOrder
            >::value,
            "Rule 1: HcL1UnifiedCore BM=1 and BM=2..8 MUST share identical QsReductionOrder"
        );

        const uint sgid = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = (sgid << 5u) + lane;
        const uint k_rows = is_function_constant_defined(tnx_fc_hc_unified_rows)
            ? uint(tnx_fc_hc_unified_rows)
            : params.qs__op_m_rows;

        threadgroup float* red = reinterpret_cast<threadgroup float*>(smem_raw);
        threadgroup bfloat* stage = reinterpret_cast<threadgroup bfloat*>(smem_raw + 64u);
        threadgroup float* red_inj = reinterpret_cast<threadgroup float*>(smem_raw + 64u);

        if constexpr (!Decoder::kIsAffine) {
            // ── HINT8 path (FWHT256 + double-rounded RMSNorm) ──
            // `k_row_par == false`: grid=(132, 1, 1), row_base=0, k_rows=M (weight-hoist wins)
            // `k_row_par == true`:  grid=(M, 132, 1), row_base=tgid.x*k_rows, k_rows=1 (exact ROW_PAR=1)
            constexpr uint HC = uint(TNX_HC_COUNT);
            constexpr uint HIDDEN = uint(TNX_HC_HIDDEN);
            constexpr uint NSG = 8u;

            const bool k_row_par = is_function_constant_defined(tnx_fc_hc_unified_row_par)
                ? (tnx_fc_hc_unified_row_par != 0)
                : false;
            const uint tg_x = k_row_par ? QS_BLOCK_IDX_Y() : QS_BLOCK_IDX_X();
            if (tg_x >= Decoder::kTotalTgs) return;
            const uint row_base = k_row_par ? (QS_BLOCK_IDX_X() * k_rows) : 0u;
            if (k_row_par && row_base >= params.qs__op_m_rows) return;

            const float eps = as_type<float>(uint(TNX_HC_EPS_BITS));
            const bool is_down = (tg_x >= HC);
            const uint d_idx = tg_x - HC;
            const uint s_idx = is_down ? (d_idx & 3u) : tg_x;
            const uint rg = is_down ? (d_idx >> 2u) : 0u;
            const uint nw_off = s_idx << 11u;
            const uint k_local = (sgid << 8u) + (lane << 3u);

            if (is_down) {
                const uint half_sg = lane >> 4u;
                const uint sub = lane & 15u;
                const uint n = (rg << 3u) + sgid;

                // Stream all down weights, scales, and norm_w ONCE into SSA registers for `k_rows` rows.
                const typename Decoder::DownCache dc = Decoder::preloadDownWeights(b, s_idx, n, half_sg, sub);
                const uint4 nw_pre = Decoder::loadNormW(b, nw_off, k_local);
                const metal::vec<bfloat, 4> nw0 = as_type<metal::vec<bfloat, 4>>(nw_pre.xy);
                const metal::vec<bfloat, 4> nw1 = as_type<metal::vec<bfloat, 4>>(nw_pre.zw);
                const uint smask = tnx_sign_mask8_lut(size_t(nw_off + k_local));

                for (uint r_i = 0u; r_i < k_rows; ++r_i) {
                    const uint row = row_base + r_i;
                    const uint stream_off = (((row << 2u) + s_idx) << 11u);
                    float sum_sq = 0.0f;
                    const uint4 x_reg = Decoder::loadHAndMaybeWrite(b, row, s_idx, stream_off, k_local, sum_sq);

                    sum_sq = metal::simd_sum(sum_sq);
                    threadgroup float* red_cur = red + ((r_i & 1u) << 3u);
                    if (lane == 0u) red_cur[sgid] = sum_sq;
                    // Barrier 1: syncs red_cur AND guarantees previous row's `stage` reads finished.
                    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                    float total_sq = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < NSG; ++i) total_sq += red_cur[i];
                    const float inv_rms = metal::rsqrt(total_sq / float(HIDDEN) + eps);

                    const metal::vec<bfloat, 4> x0 = as_type<metal::vec<bfloat, 4>>(x_reg.xy);
                    const metal::vec<bfloat, 4> x1 = as_type<metal::vec<bfloat, 4>>(x_reg.zw);

                    const bfloat bf0 = bfloat(float(bfloat(float(x0[0]) * inv_rms)) * float(nw0[0]));
                    const bfloat bf1 = bfloat(float(bfloat(float(x0[1]) * inv_rms)) * float(nw0[1]));
                    const bfloat bf2 = bfloat(float(bfloat(float(x0[2]) * inv_rms)) * float(nw0[2]));
                    const bfloat bf3 = bfloat(float(bfloat(float(x0[3]) * inv_rms)) * float(nw0[3]));
                    const bfloat bf4 = bfloat(float(bfloat(float(x1[0]) * inv_rms)) * float(nw1[0]));
                    const bfloat bf5 = bfloat(float(bfloat(float(x1[1]) * inv_rms)) * float(nw1[1]));
                    const bfloat bf6 = bfloat(float(bfloat(float(x1[2]) * inv_rms)) * float(nw1[2]));
                    const bfloat bf7 = bfloat(float(bfloat(float(x1[3]) * inv_rms)) * float(nw1[3]));

                    float r0 = ((smask & 1u) != 0u) ? -float(bf0) : float(bf0);
                    float r1 = (((smask >> 1u) & 1u) != 0u) ? -float(bf1) : float(bf1);
                    float r2 = (((smask >> 2u) & 1u) != 0u) ? -float(bf2) : float(bf2);
                    float r3 = (((smask >> 3u) & 1u) != 0u) ? -float(bf3) : float(bf3);
                    float r4 = (((smask >> 4u) & 1u) != 0u) ? -float(bf4) : float(bf4);
                    float r5 = (((smask >> 5u) & 1u) != 0u) ? -float(bf5) : float(bf5);
                    float r6 = (((smask >> 6u) & 1u) != 0u) ? -float(bf6) : float(bf6);
                    float r7 = (((smask >> 7u) & 1u) != 0u) ? -float(bf7) : float(bf7);

                    qs_hooks::HcUnifiedFwht256::runScaled(r0, r1, r2, r3, r4, r5, r6, r7, lane);
                    const metal::vec<bfloat, 4> rb0 = metal::vec<bfloat, 4>(bfloat(r0), bfloat(r1), bfloat(r2), bfloat(r3));
                    const metal::vec<bfloat, 4> rb1 = metal::vec<bfloat, 4>(bfloat(r4), bfloat(r5), bfloat(r6), bfloat(r7));
                    *reinterpret_cast<threadgroup uint4*>(stage + k_local) = uint4(as_type<uint2>(rb0), as_type<uint2>(rb1));

                    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                    const float acc = Decoder::dotDownCached(dc, half_sg, sub, stage);
                    const float out_dp = metal::simd_sum(acc);
                    if (lane == 0u) {
                        Store::storeDownPart(b, row, s_idx, n, out_dp);
                    }
                }
            } else {
                // Dedicated 4 stream TGs: pre-load norm_w + optional inj_w ONCE across `k_rows` rows.
                const uint4 nw_pre = Decoder::loadNormW(b, nw_off, k_local);
                const metal::vec<bfloat, 4> nw0 = as_type<metal::vec<bfloat, 4>>(nw_pre.xy);
                const metal::vec<bfloat, 4> nw1 = as_type<metal::vec<bfloat, 4>>(nw_pre.zw);
                const typename Decoder::InjCache ic = Decoder::preloadInjW(b, nw_off, k_local);

                for (uint r_i = 0u; r_i < k_rows; ++r_i) {
                    const uint row = row_base + r_i;
                    const uint stream_off = (((row << 2u) + s_idx) << 11u);
                    float sum_sq = 0.0f;
                    const uint4 x_reg = Decoder::loadHAndMaybeWrite(b, row, s_idx, stream_off, k_local, sum_sq);

                    sum_sq = metal::simd_sum(sum_sq);
                    threadgroup float* red_cur = red + ((r_i & 1u) << 3u);
                    if (lane == 0u) red_cur[sgid] = sum_sq;
                    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                    float total_sq = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < NSG; ++i) total_sq += red_cur[i];
                    const float inv_rms = metal::rsqrt(total_sq / float(HIDDEN) + eps);

                    const metal::vec<bfloat, 4> x0 = as_type<metal::vec<bfloat, 4>>(x_reg.xy);
                    const metal::vec<bfloat, 4> x1 = as_type<metal::vec<bfloat, 4>>(x_reg.zw);
                    metal::vec<bfloat, 4> out0;
                    metal::vec<bfloat, 4> out1;
                    #pragma clang loop unroll(full)
                    for (int r = 0; r < 4; ++r) {
                        out0[r] = bfloat(float(bfloat(float(x0[r]) * inv_rms)) * float(nw0[r]));
                        out1[r] = bfloat(float(bfloat(float(x1[r]) * inv_rms)) * float(nw1[r]));
                    }
                    const uint4 n4_reg = uint4(as_type<uint2>(out0), as_type<uint2>(out1));

                    if constexpr (Decoder::kWithInj) {
                        float4 ia = float4(0.0f);
                        ia = metal::fma(float4(float(out0[0])), float4(as_type<metal::vec<bfloat, 4>>(ic.iw0.xy)), ia);
                        ia = metal::fma(float4(float(out0[1])), float4(as_type<metal::vec<bfloat, 4>>(ic.iw0.zw)), ia);
                        ia = metal::fma(float4(float(out0[2])), float4(as_type<metal::vec<bfloat, 4>>(ic.iw1.xy)), ia);
                        ia = metal::fma(float4(float(out0[3])), float4(as_type<metal::vec<bfloat, 4>>(ic.iw1.zw)), ia);
                        ia = metal::fma(float4(float(out1[0])), float4(as_type<metal::vec<bfloat, 4>>(ic.iw2.xy)), ia);
                        ia = metal::fma(float4(float(out1[1])), float4(as_type<metal::vec<bfloat, 4>>(ic.iw2.zw)), ia);
                        ia = metal::fma(float4(float(out1[2])), float4(as_type<metal::vec<bfloat, 4>>(ic.iw3.xy)), ia);
                        ia = metal::fma(float4(float(out1[3])), float4(as_type<metal::vec<bfloat, 4>>(ic.iw3.zw)), ia);

                        const float s0 = metal::simd_sum(ia[0]);
                        const float s1 = metal::simd_sum(ia[1]);
                        const float s2 = metal::simd_sum(ia[2]);
                        const float s3 = metal::simd_sum(ia[3]);
                        threadgroup float* red_inj_cur = red_inj + ((r_i & 1u) << 5u);
                        if (lane == 0u) {
                            red_inj_cur[(sgid << 2u) + 0u] = s0;
                            red_inj_cur[(sgid << 2u) + 1u] = s1;
                            red_inj_cur[(sgid << 2u) + 2u] = s2;
                            red_inj_cur[(sgid << 2u) + 3u] = s3;
                        }
                        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                        if (tid < 4u) {
                            float tot = 0.0f;
                            #pragma clang loop unroll(full)
                            for (uint g_i = 0u; g_i < NSG; ++g_i) tot += red_inj_cur[(g_i << 2u) + tid];
                            Store::storeInjPart(b, row, s_idx, tid, tot);
                        }
                    } else if (tid < 4u) {
                        Store::storeInjPart(b, row, s_idx, tid, 0.0f);
                    }

                    Store::storeStreamOutputs(b, stream_off, k_local, x_reg, n4_reg);
                }
            }
        } else {
            // ── oQ4e Affine Q8-G64 path (exact Stock MLX 0.33.0 numerics) ──
            // `k_rps == 1`: grid=(128/132, 1, 1), weight-hoist across M=1..2 (-1.06% / -3.33% wins).
            // `k_rps in {2, 4}`: grid=(1, 4*(NDG+WithInj), M), 1 RMSNorm per 16/32 down cols (M=3..8).
            constexpr uint HC = uint(TNX_HC_COUNT);
            constexpr uint H = uint(TNX_HC_HIDDEN);
            constexpr uint K = HC * H;
            constexpr uint R = uint(TNX_HC_N_DOWN);
            constexpr uint PER = 8u;

            const uint k_rps = is_function_constant_defined(tnx_fc_hc_unified_rps)
                ? uint(tnx_fc_hc_unified_rps)
                : 1u;
            const float eps = params.qs__op_eps;
            const float norm_add = params.qs__op_norm_add;

            if (k_rps == 1u) {
                constexpr uint NDG = 32u;
                const uint tg_x = QS_BLOCK_IDX_X();
                if (tg_x >= Decoder::kTotalTgs) return;

                const uint s = tg_x & 3u;
                const uint g = tg_x >> 2u;

                float4 wv0, wv1;
                Decoder::loadNormW(b, s, tid, wv0, wv1);
                const float4 nw0 = float4(norm_add) + wv0;
                const float4 nw1 = float4(norm_add) + wv1;

                if (g < NDG) {
                    const uint out_row = (g << 3u) + sgid;
                    // Preload down weights/scales/biases ONCE into scalar SSA registers across `k_rows` rows.
                    const typename Decoder::DownSliceCache dc = Decoder::preloadDownSlice(b, s, out_row, lane);

                    for (uint row = 0u; row < k_rows; ++row) {
                        const uint base = row * K + (s << 11u);
                        float4 v0, v1;
                        bfloat y_mine = bfloat(0.0f);
                        float ss = Decoder::loadStream(b, row, s, g, tid, base, v0, v1, y_mine);

                        ss = metal::simd_sum(ss);
                        threadgroup float* red_cur = red + ((row & 1u) << 3u);
                        if (lane == 0u) red_cur[sgid] = ss;
                        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                        float tot = 0.0f;
                        #pragma clang loop unroll(full)
                        for (uint i = 0u; i < 8u; ++i) tot += red_cur[i];
                        const float inv = metal::rsqrt(tot / float(H) + eps);

                        const bfloat n0 = bfloat(v0.x * inv * nw0.x);
                        const bfloat n1 = bfloat(v0.y * inv * nw0.y);
                        const bfloat n2 = bfloat(v0.z * inv * nw0.z);
                        const bfloat n3 = bfloat(v0.w * inv * nw0.w);
                        const bfloat n4 = bfloat(v1.x * inv * nw1.x);
                        const bfloat n5 = bfloat(v1.y * inv * nw1.y);
                        const bfloat n6 = bfloat(v1.z * inv * nw1.z);
                        const bfloat n7 = bfloat(v1.w * inv * nw1.w);
                        stage[tid + 0u * 256u] = n0;
                        stage[tid + 1u * 256u] = n1;
                        stage[tid + 2u * 256u] = n2;
                        stage[tid + 3u * 256u] = n3;
                        stage[tid + 4u * 256u] = n4;
                        stage[tid + 5u * 256u] = n5;
                        stage[tid + 6u * 256u] = n6;
                        stage[tid + 7u * 256u] = n7;
                        bfloat n_mine = bfloat(0.0f);
                        if (g == 0u) n_mine = n0;
                        if (g == 1u) n_mine = n1;
                        if (g == 2u) n_mine = n2;
                        if (g == 3u) n_mine = n3;
                        if (g == 4u) n_mine = n4;
                        if (g == 5u) n_mine = n5;
                        if (g == 6u) n_mine = n6;
                        if (g == 7u) n_mine = n7;
                        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                        const float r0 = Decoder::dotDownSliceCached(dc, lane, stage);
                        const float val = metal::simd_sum(r0);
                        if (lane == 0u) Store::storePart(b, row, s, out_row, val);

                        if (g < PER) {
                            const uint at = base + tid + (g << 8u);
                            Store::storeStreamStrip(b, at, n_mine, y_mine);
                        }
                    }
                } else if constexpr (Decoder::kWithInj) {
                    typename Decoder::InjSliceCache ic;
                    if (sgid < HC) {
                        ic = Decoder::preloadInjectSlice(b, s, sgid, lane);
                    }
                    for (uint row = 0u; row < k_rows; ++row) {
                        const uint base = row * K + (s << 11u);
                        float4 v0, v1;
                        bfloat y_mine = bfloat(0.0f);
                        float ss = Decoder::loadStream(b, row, s, g, tid, base, v0, v1, y_mine);

                        ss = metal::simd_sum(ss);
                        threadgroup float* red_cur = red + ((row & 1u) << 3u);
                        if (lane == 0u) red_cur[sgid] = ss;
                        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                        float tot = 0.0f;
                        #pragma clang loop unroll(full)
                        for (uint i = 0u; i < 8u; ++i) tot += red_cur[i];
                        const float inv = metal::rsqrt(tot / float(H) + eps);

                        stage[tid + 0u * 256u] = bfloat(v0.x * inv * nw0.x);
                        stage[tid + 1u * 256u] = bfloat(v0.y * inv * nw0.y);
                        stage[tid + 2u * 256u] = bfloat(v0.z * inv * nw0.z);
                        stage[tid + 3u * 256u] = bfloat(v0.w * inv * nw0.w);
                        stage[tid + 4u * 256u] = bfloat(v1.x * inv * nw1.x);
                        stage[tid + 5u * 256u] = bfloat(v1.y * inv * nw1.y);
                        stage[tid + 6u * 256u] = bfloat(v1.z * inv * nw1.z);
                        stage[tid + 7u * 256u] = bfloat(v1.w * inv * nw1.w);
                        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                        if (sgid < HC) {
                            const float res = Decoder::dotInjectSliceCached(ic, lane, stage);
                            const float val = metal::simd_sum(res);
                            if (lane == 0u) Store::storePart(b, row, s, R + sgid, val);
                        }
                    }
                }
            } else {
                // RPS = 2 (M=3, 16 down cols/TG -> 204/192 TGs) or RPS = 4 (M=4..8, 32 down cols/TG -> 36M/32M TGs).
                // Amortizes RMSNorm + h_in loads by 2x-4x across output rows, matching HcAffineQ8G64L1Core
                // with packed uint2/uint4 loads and zero 64-bit address math.
                const uint rows_tg = (k_rps == 4u) ? 32u : 16u;
                const uint ndg = (k_rps == 4u) ? 8u : 16u;
                const uint gy = QS_BLOCK_IDX_Y();
                const uint row = QS_BLOCK_IDX_Z();
                if (row >= params.qs__op_m_rows) return;

                const uint s = gy & 3u;
                const uint g = gy >> 2u;
                const uint base = row * K + (s << 11u);

                float4 wv0, wv1;
                Decoder::loadNormW(b, s, tid, wv0, wv1);
                const float4 nw0 = float4(norm_add) + wv0;
                const float4 nw1 = float4(norm_add) + wv1;

                float4 v0, v1;
                bfloat y_mine = bfloat(0.0f);
                float ss = Decoder::loadStream(b, row, s, g, tid, base, v0, v1, y_mine);

                ss = metal::simd_sum(ss);
                if (lane == 0u) red[sgid] = ss;
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                float tot = 0.0f;
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 8u; ++i) tot += red[i];
                const float inv = metal::rsqrt(tot / float(H) + eps);

                const bfloat n0 = bfloat(v0.x * inv * nw0.x);
                const bfloat n1 = bfloat(v0.y * inv * nw0.y);
                const bfloat n2 = bfloat(v0.z * inv * nw0.z);
                const bfloat n3 = bfloat(v0.w * inv * nw0.w);
                const bfloat n4 = bfloat(v1.x * inv * nw1.x);
                const bfloat n5 = bfloat(v1.y * inv * nw1.y);
                const bfloat n6 = bfloat(v1.z * inv * nw1.z);
                const bfloat n7 = bfloat(v1.w * inv * nw1.w);
                stage[tid + 0u * 256u] = n0;
                stage[tid + 1u * 256u] = n1;
                stage[tid + 2u * 256u] = n2;
                stage[tid + 3u * 256u] = n3;
                stage[tid + 4u * 256u] = n4;
                stage[tid + 5u * 256u] = n5;
                stage[tid + 6u * 256u] = n6;
                stage[tid + 7u * 256u] = n7;
                bfloat n_mine = bfloat(0.0f);
                if (g == 0u) n_mine = n0;
                if (g == 1u) n_mine = n1;
                if (g == 2u) n_mine = n2;
                if (g == 3u) n_mine = n3;
                if (g == 4u) n_mine = n4;
                if (g == 5u) n_mine = n5;
                if (g == 6u) n_mine = n6;
                if (g == 7u) n_mine = n7;
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                if (g < ndg) {
                    const uint out_row = g * rows_tg + sgid * k_rps;
                    float r0, r1, r2, r3;
                    Decoder::runDownSliceRps(b, s, out_row, lane, stage, k_rps, r0, r1, r2, r3);
                    {
                        const float val0 = metal::simd_sum(r0);
                        if (lane == 0u) Store::storePart(b, row, s, out_row + 0u, val0);
                    }
                    if (k_rps >= 2u) {
                        const float val1 = metal::simd_sum(r1);
                        if (lane == 0u) Store::storePart(b, row, s, out_row + 1u, val1);
                    }
                    if (k_rps >= 4u) {
                        const float val2 = metal::simd_sum(r2);
                        if (lane == 0u) Store::storePart(b, row, s, out_row + 2u, val2);
                        const float val3 = metal::simd_sum(r3);
                        if (lane == 0u) Store::storePart(b, row, s, out_row + 3u, val3);
                    }
                } else if constexpr (Decoder::kWithInj) {
                    if (sgid < HC) {
                        const float res = Decoder::runInjectSlice(b, s, sgid, lane, stage);
                        const float val = metal::simd_sum(res);
                        if (lane == 0u) Store::storePart(b, row, s, R + sgid, val);
                    }
                }

                // Device stores last so weight loads never stall behind unproven-disjoint stores.
                if (g < PER) {
                    const uint at = base + tid + (g << 8u);
                    Store::storeStreamStrip(b, at, n_mine, y_mine);
                }
            }
        }
    }
#endif
};

// =============================================================================
// 4. Canonical Unified L2 Core (`HcL2UnifiedCoreImpl<MaxRows, Nsg>`, `u2v`, `grid.z == 1`)
// =============================================================================
// One core parameterized by `(MaxRows, Nsg)`:
//   - `HcL2UnifiedCore`   (`MaxRows = 8, Nsg = 8`): M = 1..8, TG = 256, grid = (128, 1, 1),
//     SMEM = 4096 B (HINT) or 4736 B (oQ4e Q8-G64, grid = (1, 256, M), M = 1..16).
//     Compiles to 100% byte-for-byte identical normalized AIR against base `f1d35b94`.
//   - `HcL2Unified16Core` (`MaxRows = 16, Nsg = 4`): HINT M = 9..16, TG = 128, grid = (256, 1, 1)
//     (3.20 waves on 80c M5 Ultra), SMEM = 4096 B (2-half `act_tg[8 * 256]`). Reads 2.032 MiB
//     `up_q` + `up_s` ONCE into registers across rows 0..7 and 8..k_rows-1, keeping live acc
//     registers identical to M=8 (0 allocas, occupancy >= M=8, 0-ULP identical to M=1).

template <uint MaxRows, uint Nsg>
struct HcL2UnifiedCoreImpl {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return (Binding::in_t::Impl::kQuant == ::qs_hooks::QS_HC_L2_AFFINE_Q8G64)
            ? 4736u // acts[256] bf16 (512 B) + q[32 * 33] f32 (4224 B) — 3.7x smaller than 17408 B!
            : 4096u; // act_tg[8 * 256] bf16 (4096 B). ZERO `qw[NO * 33]` SMEM staging!
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) params,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
        typedef typename Binding::in_t::Impl Decoder;
        typedef typename qs_hc_unified_unwrap_store<typename Binding::store_t>::type::Impl Store;
        static_assert(
            ::qs_hooks::QsAssertRowInvariantOrder<
                Decoder::kBm1ReductionOrder,
                Decoder::kBm2To8ReductionOrder
            >::value,
            "Rule 1: HcL2UnifiedCore BM=1 and BM=2..8 MUST share identical QsReductionOrder"
        );

        if constexpr (MaxRows == 16u) {
            static_assert(
                Decoder::kQuant != ::qs_hooks::QS_HC_L2_AFFINE_Q8G64,
                "HcL2Unified16Core serves HINT L2 M=9..16 only (oQ4e Q8-G64 uses HcL2UnifiedCore grid.z=M)"
            );
            static_assert(Nsg == 4u, "HcL2Unified16Core requires Nsg == 4 (TG=128, grid=256)");
            const uint tg_x = QS_BLOCK_IDX_X();
            if (tg_x >= 256u) return;

            const uint sgid = QS_HW_WARP_ID();
            const uint lane = QS_HW_LANE_ID();
            const uint tid = (sgid << 5u) + lane;
            const uint k_rows = is_function_constant_defined(tnx_fc_hc_unified_rows)
                ? uint(tnx_fc_hc_unified_rows)
                : params.qs__op_m_rows;

            // NSG 8 -> 4 moves columns between TGs (8 cols/TG instead of 16); each column's
            // K-sum (part = 0..3) and HC-stream sum (h = 0..3) remain inside one simdgroup
            // in the exact same order as HcL2UnifiedCore (0-ULP row invariant).
            const uint part = lane & 3u;
            const uint h = (lane >> 2u) & 3u;
            const uint cl = lane >> 4u;
            const uint j = (tg_x << 3u) + (sgid << 1u) + cl;

            threadgroup bfloat* act_tg = reinterpret_cast<threadgroup bfloat*>(smem_raw);

            uint4 wv0, wv1, wv2, wv3;
            float sc, bi;
            Decoder::loadUpWeights(b, j, h, part, wv0, wv1, wv2, wv3, sc, bi);

            // Half 0 (rows 0..min(k_rows, 8)-1).
            const uint h0_rows = (k_rows < 8u) ? k_rows : 8u;
            Decoder::prepActsHalf(b, params, 0u, h0_rows, sgid, lane, act_tg);
            if constexpr (Decoder::kWithInj) {
                // TG=128 >= 16 * 4 = 64: one pass reduces & stores inj for all k_rows in 9..16.
                if (tg_x == 0u) {
                    Decoder::template reduceAndStoreInj<Store>(b, params, k_rows, tid);
                }
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            const uint k_base = part << 6u;
            #define TNX_HC_UNI_L2_16_STORE_HINT_ROW(base_, r_, lim_, acc_r_)                             \
              if ((lim_) > (r_)) {                                                                       \
                const float sig_ = Decoder::reduceSigmoidAcc((acc_r_), sc, part);                        \
                float mv_ = 0.0f;                                                                        \
                if (part == 0u) {                                                                        \
                    const float xv_ = Decoder::loadN4Elem(b, (base_) + (r_), h, j, 0u);                  \
                    mv_ = sig_ * xv_;                                                                    \
                }                                                                                        \
                mv_ += metal::simd_shuffle_xor(mv_, ushort(4));                                          \
                mv_ += metal::simd_shuffle_xor(mv_, ushort(8));                                          \
                if ((lane & 15u) == 0u) {                                                                \
                    Store::storeMixed(b, (base_) + (r_), j, bfloat(mv_ * 0.25f));                        \
                }                                                                                        \
              }
            {
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
                Decoder::dotAccumChunk16AllRows(wv0, act_tg, k_base +  0u, h0_rows, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
                Decoder::dotAccumChunk16AllRows(wv1, act_tg, k_base + 16u, h0_rows, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
                Decoder::dotAccumChunk16AllRows(wv2, act_tg, k_base + 32u, h0_rows, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
                Decoder::dotAccumChunk16AllRows(wv3, act_tg, k_base + 48u, h0_rows, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);

                TNX_HC_UNI_L2_16_STORE_HINT_ROW(0u, 0u, h0_rows, acc0)
                TNX_HC_UNI_L2_16_STORE_HINT_ROW(0u, 1u, h0_rows, acc1)
                TNX_HC_UNI_L2_16_STORE_HINT_ROW(0u, 2u, h0_rows, acc2)
                TNX_HC_UNI_L2_16_STORE_HINT_ROW(0u, 3u, h0_rows, acc3)
                TNX_HC_UNI_L2_16_STORE_HINT_ROW(0u, 4u, h0_rows, acc4)
                TNX_HC_UNI_L2_16_STORE_HINT_ROW(0u, 5u, h0_rows, acc5)
                TNX_HC_UNI_L2_16_STORE_HINT_ROW(0u, 6u, h0_rows, acc6)
                TNX_HC_UNI_L2_16_STORE_HINT_ROW(0u, 7u, h0_rows, acc7)
            }

            // Half 1 (rows 8..k_rows-1): reuse act_tg[8 * 256] and wv0..wv3 + sc in registers.
            if (k_rows > 8u) {
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                const uint h1_rows = k_rows - 8u;
                Decoder::prepActsHalf(b, params, 8u, h1_rows, sgid, lane, act_tg);
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
                Decoder::dotAccumChunk16AllRows(wv0, act_tg, k_base +  0u, h1_rows, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
                Decoder::dotAccumChunk16AllRows(wv1, act_tg, k_base + 16u, h1_rows, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
                Decoder::dotAccumChunk16AllRows(wv2, act_tg, k_base + 32u, h1_rows, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
                Decoder::dotAccumChunk16AllRows(wv3, act_tg, k_base + 48u, h1_rows, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);

                TNX_HC_UNI_L2_16_STORE_HINT_ROW(8u, 0u, h1_rows, acc0)
                TNX_HC_UNI_L2_16_STORE_HINT_ROW(8u, 1u, h1_rows, acc1)
                TNX_HC_UNI_L2_16_STORE_HINT_ROW(8u, 2u, h1_rows, acc2)
                TNX_HC_UNI_L2_16_STORE_HINT_ROW(8u, 3u, h1_rows, acc3)
                TNX_HC_UNI_L2_16_STORE_HINT_ROW(8u, 4u, h1_rows, acc4)
                TNX_HC_UNI_L2_16_STORE_HINT_ROW(8u, 5u, h1_rows, acc5)
                TNX_HC_UNI_L2_16_STORE_HINT_ROW(8u, 6u, h1_rows, acc6)
                TNX_HC_UNI_L2_16_STORE_HINT_ROW(8u, 7u, h1_rows, acc7)
            }
            #undef TNX_HC_UNI_L2_16_STORE_HINT_ROW
            return;
        }

        if constexpr (Decoder::kQuant == ::qs_hooks::QS_HC_L2_AFFINE_Q8G64) {
            // ── oQ4e Affine Q8-G64 right-sized `q[32 * 33]` path (`4736 B` SMEM, `TG = 256`, 0-ULP exact) ──
            // Grid: `(1, 256, M)`, TG: `(256, 1, 1)` (8 warps, 0 idle threads in prepActs, 1 hidden col / warp,
            // 4-way parallel stream loads, single unspecialized pipeline across all M = 1..16).
            constexpr uint HC = uint(TNX_HC_COUNT);
            constexpr uint R = uint(TNX_HC_N_DOWN);
            const uint tg_y = QS_BLOCK_IDX_Y();
            const uint r = QS_BLOCK_IDX_Z();
            if (r >= params.qs__op_m_rows) return;

            const uint sgid = QS_HW_WARP_ID();
            const uint lane = QS_HW_LANE_ID();
            const uint tid = (sgid << 5u) + lane;
            const uint h0 = tg_y << 3u;
            const float inv_hc = params.qs__op_inv_hc;

            threadgroup bfloat* acts = reinterpret_cast<threadgroup bfloat*>(smem_raw);
            threadgroup float* q = reinterpret_cast<threadgroup float*>(smem_raw + 512u);

            // Epilogue warp prefetches normed elements before Barrier 1.
            const float xnv = (tid < 32u)
                ? Decoder::loadXnAt(b, r, ((tid & 3u) << 11u) + h0 + (tid >> 2u))
                : 0.0f;

            {
                const float v = Decoder::sumPart(b, r, tid) * inv_hc;
                acts[tid] = bfloat(v / (1.0f + metal::exp(-v)));
            }

            const bool inj_thread = Decoder::kWithInj && (tg_y == 0u) && (tid < HC);
            bfloat injv = bfloat(0.0f);
            if constexpr (Decoder::kWithInj) {
                if (inj_thread) {
                    const float v = Decoder::sumPart(b, r, R + tid) * inv_hc;
                    injv = bfloat(2.0f / (1.0f + metal::exp(-v)));
                }
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            {
                const uint c = lane;
                const uint gq = c >> 3u;
                const uint4 xw = *reinterpret_cast<const threadgroup uint4*>(acts + (c << 3u));
                const metal::vec<bfloat, 4> b0 = as_type<metal::vec<bfloat, 4>>(xw.xy);
                const metal::vec<bfloat, 4> b1 = as_type<metal::vec<bfloat, 4>>(xw.zw);
                const float4 x0 = float4(float(b0[0]), float(b0[1]), float(b0[2]), float(b0[3]));
                const float4 x1 = float4(float(b1[0]), float(b1[1]), float(b1[2]), float(b1[3]));
                float sum = 0.0f;
                sum += x0.x; sum += x0.y; sum += x0.z; sum += x0.w;
                sum += x1.x; sum += x1.y; sum += x1.z; sum += x1.w;
                Decoder::dot4StreamsToQ(b, h0 + sgid, c, gq, x0, x1, sum, q + (sgid << 2u) * 33u);
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            if (tid >= 32u) return;
            const threadgroup float* qp = q + tid * 33u;
            float acc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint c_i = 0u; c_i < 32u; ++c_i) {
                acc += qp[c_i];
            }
            const float gate = 1.0f / (1.0f + metal::exp(-acc));
            float v = gate * xnv;
            v += metal::simd_shuffle_down(v, ushort(1));
            v += metal::simd_shuffle_down(v, ushort(2));
            if ((tid & 3u) == 0u) Store::storeMixed(b, r, h0 + (tid >> 2u), bfloat(v * 0.25f));
            if constexpr (Decoder::kWithInj) {
                if (inj_thread) Store::storeInj(b, r, tid, injv);
            }
        } else {
            const uint tg_x = QS_BLOCK_IDX_X();
            if (tg_x >= 128u) return;

            const uint sgid = QS_HW_WARP_ID();
            const uint lane = QS_HW_LANE_ID();
            const uint tid = (sgid << 5u) + lane;
            const uint k_rows = is_function_constant_defined(tnx_fc_hc_unified_rows)
                ? uint(tnx_fc_hc_unified_rows)
                : params.qs__op_m_rows;

            const uint part = lane & 3u;
            const uint h = (lane >> 2u) & 3u;
            const uint cl = lane >> 4u;
            const uint j = (tg_x << 4u) + (sgid << 1u) + cl;

            threadgroup bfloat* act_tg = reinterpret_cast<threadgroup bfloat*>(smem_raw);

            // Full 128-TG grid (`grid = (128, 1, 1)`, 16 cols/TG, full 80-core M5 Ultra DRAM BW).
            // Pre-issue all up weights + scales/biases ONCE BEFORE act_tg + barrier.
            uint4 wv0, wv1, wv2, wv3;
            float sc, bi;
            Decoder::loadUpWeights(b, j, h, part, wv0, wv1, wv2, wv3, sc, bi);

            // Compile-time FC-folded pre-barrier n4 prefetch for BM = 1..4 (verbatim HcL2U2vCore
            // schedule; keeps live regs below AGX occupancy cliff for BM = 5..8 where n4 loads on
            // demand in the store epilogue after wv0..wv3 die).
            float xnv0 = 0.0f, xnv1 = 0.0f, xnv2 = 0.0f, xnv3 = 0.0f;
            if (k_rows <= 4u) {
                if (k_rows > 0u) xnv0 = Decoder::loadN4Elem(b, 0u, h, j, part);
                if (k_rows > 1u) xnv1 = Decoder::loadN4Elem(b, 1u, h, j, part);
                if (k_rows > 2u) xnv2 = Decoder::loadN4Elem(b, 2u, h, j, part);
                if (k_rows > 3u) xnv3 = Decoder::loadN4Elem(b, 3u, h, j, part);
            }

            Decoder::prepActs(b, params, k_rows, sgid, lane, act_tg);
            if constexpr (Decoder::kWithInj) {
                if (tg_x == 0u) {
                    Decoder::template reduceAndStoreInj<Store>(b, params, k_rows, tid);
                }
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            // Hoist char4 -> float4 weight unpack OUTSIDE the row loop across all BM = 1..8 rows.
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
            const uint k_base = part << 6u;
            Decoder::dotAccumChunk16AllRows(wv0, act_tg, k_base +  0u, k_rows, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
            Decoder::dotAccumChunk16AllRows(wv1, act_tg, k_base + 16u, k_rows, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
            Decoder::dotAccumChunk16AllRows(wv2, act_tg, k_base + 32u, k_rows, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
            Decoder::dotAccumChunk16AllRows(wv3, act_tg, k_base + 48u, k_rows, acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);

            #define TNX_HC_UNI_L2_STORE_HINT_ROW(r_, acc_r_, xnv_r_)                                     \
              if (k_rows > (r_)) {                                                                       \
                const float sig_ = Decoder::reduceSigmoidAcc((acc_r_), sc, part);                        \
                float mv_ = 0.0f;                                                                        \
                if (part == 0u) {                                                                        \
                    const float xv_ = (k_rows <= 4u) ? (xnv_r_) : Decoder::loadN4Elem(b, (r_), h, j, 0u);\
                    mv_ = sig_ * xv_;                                                                    \
                }                                                                                        \
                mv_ += metal::simd_shuffle_xor(mv_, ushort(4));                                          \
                mv_ += metal::simd_shuffle_xor(mv_, ushort(8));                                          \
                if ((lane & 15u) == 0u) {                                                                \
                    Store::storeMixed(b, (r_), j, bfloat(mv_ * 0.25f));                                  \
                }                                                                                        \
              }
            TNX_HC_UNI_L2_STORE_HINT_ROW(0u, acc0, xnv0)
            TNX_HC_UNI_L2_STORE_HINT_ROW(1u, acc1, xnv1)
            TNX_HC_UNI_L2_STORE_HINT_ROW(2u, acc2, xnv2)
            TNX_HC_UNI_L2_STORE_HINT_ROW(3u, acc3, xnv3)
            TNX_HC_UNI_L2_STORE_HINT_ROW(4u, acc4, 0.0f)
            TNX_HC_UNI_L2_STORE_HINT_ROW(5u, acc5, 0.0f)
            TNX_HC_UNI_L2_STORE_HINT_ROW(6u, acc6, 0.0f)
            TNX_HC_UNI_L2_STORE_HINT_ROW(7u, acc7, 0.0f)
            #undef TNX_HC_UNI_L2_STORE_HINT_ROW
        }
    }
#endif
};

using HcL2UnifiedCore = HcL2UnifiedCoreImpl<8u, 8u>;
using HcL2Unified16Core = HcL2UnifiedCoreImpl<16u, 4u>;

// =============================================================================
// 5. Verbatim Pre-#243 oQ4e Affine Q8-G64 L2 Core (`HcL2UnifiedPre243Core`, M = 3, 6)
// =============================================================================
// Lifted verbatim from pre-#243 `HcL2UnifiedCore` (`TG = 320`, `SMEM = 17408 B`,
// `NO = 64` at `M = 3` and `NO = 128` at `M = 6` via `tnx_fc_hc_unified_no`), where
// this schedule beats `#243`'s `TG = 256 / 4736 B` kernel on M5 Ultra while preserving
// `#243` untouched on all other row counts (`M = 1, 2, 4, 5, 7, 8`).

struct HcL2UnifiedPre243Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 17408u; // acts[256] bf16 (512 B) + q[128 * 33] f32 (16896 B)
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) params,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
        typedef typename Binding::in_t::Impl Decoder;
        typedef typename qs_hc_unified_unwrap_store<typename Binding::store_t>::type::Impl Store;
        static_assert(
            Decoder::kQuant == ::qs_hooks::QS_HC_L2_AFFINE_Q8G64,
            "HcL2UnifiedPre243Core serves oQ4e Q8-G64 L2 only"
        );
        static_assert(
            ::qs_hooks::QsAssertRowInvariantOrder<
                Decoder::kBm1ReductionOrder,
                Decoder::kBm2To8ReductionOrder
            >::value,
            "Rule 1: HcL2UnifiedPre243Core MUST preserve identical QsReductionOrder"
        );

        // Grid: `(1, 8192 / NO, M)`, TG: `(320, 1, 1)`, `NO in {64, 128}` via `tnx_fc_hc_unified_no`.
        constexpr uint HC = uint(TNX_HC_COUNT); // 4
        constexpr uint R = uint(TNX_HC_N_DOWN); // 256
        constexpr uint NC = 32u;
        constexpr uint NCP = 33u;
        constexpr uint JS = 10u; // 320 / 32

        const uint k_no = is_function_constant_defined(tnx_fc_hc_unified_no)
            ? uint(tnx_fc_hc_unified_no)
            : 64u;
        const uint hb = k_no >> 2u; // 16 or 32
        const uint hb_shift = (k_no == 32u) ? 3u : ((k_no == 64u) ? 4u : 5u);
        const uint hb_mask = hb - 1u;

        const uint sgid = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = (sgid << 5u) + lane;
        const uint tg_y = QS_BLOCK_IDX_Y();
        const uint r = QS_BLOCK_IDX_Z();
        if (r >= params.qs__op_m_rows) return;

        const uint h0 = tg_y << hb_shift;
        const uint s = tid & 3u;
        const uint h = h0 + (tid >> 2u);
        const uint n = (s << 11u) + h;

        threadgroup bfloat* acts = reinterpret_cast<threadgroup bfloat*>(smem_raw);
        threadgroup float* q = reinterpret_cast<threadgroup float*>(smem_raw + 512u);

        // Epilogue threads prefetch their normed element before the weight pass.
        const float xnv = (tid < k_no) ? Decoder::loadXn(b, r, n) : 0.0f;
        const float inv_hc = params.qs__op_inv_hc;

        if (tid < R) {
            const float v = Decoder::sumPart(b, r, tid) * inv_hc;
            acts[tid] = bfloat(v / (1.0f + metal::exp(-v)));
        }

        const bool inj_thread = Decoder::kWithInj && (tg_y == 0u) && (tid < HC);
        bfloat injv = bfloat(0.0f);
        if constexpr (Decoder::kWithInj) {
            if (inj_thread) {
                const float v = Decoder::sumPart(b, r, R + tid) * inv_hc;
                injv = bfloat(2.0f / (1.0f + metal::exp(-v)));
            }
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        {
            const uint c = lane;      // 0..31
            const uint gq = c >> 3u;  // 0..3
            const uint4 xw = *reinterpret_cast<const threadgroup uint4*>(acts + (c << 3u));
            const metal::vec<bfloat, 4> b0 = as_type<metal::vec<bfloat, 4>>(xw.xy);
            const metal::vec<bfloat, 4> b1 = as_type<metal::vec<bfloat, 4>>(xw.zw);
            const float4 x0 = float4(float(b0[0]), float(b0[1]), float(b0[2]), float(b0[3]));
            const float4 x1 = float4(float(b1[0]), float(b1[1]), float(b1[2]), float(b1[3]));
            float sum = 0.0f;
            sum += x0.x; sum += x0.y; sum += x0.z; sum += x0.w;
            sum += x1.x; sum += x1.y; sum += x1.z; sum += x1.w;
            for (uint j = sgid; j < k_no; j += JS) {
                const uint nj = ((j >> hb_shift) << 11u) + h0 + (j & hb_mask);
                q[j * NCP + c] = Decoder::upDot8Packed(b, nj, gq, c, x0, x1, sum);
            }
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (tid >= k_no) return;
        const threadgroup float* qp = q + ((s << hb_shift) + (tid >> 2u)) * NCP;
        float acc = 0.0f;
        #pragma clang loop unroll(full)
        for (uint c_i = 0u; c_i < NC; ++c_i) {
            acc += qp[c_i];
        }
        const float gate = 1.0f / (1.0f + metal::exp(-acc));
        float v = gate * xnv;
        v += metal::simd_shuffle_down(v, ushort(1));
        v += metal::simd_shuffle_down(v, ushort(2));
        if (s == 0u) Store::storeMixed(b, r, h, bfloat(v * 0.25f));
        if constexpr (Decoder::kWithInj) {
            if (inj_thread) Store::storeInj(b, r, tid, injv);
        }
    }
#endif
};

} // namespace qs_cores

#endif // QS_HC_UNIFIED_CORE_QKH_HPP
