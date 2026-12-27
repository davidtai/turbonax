// SPDX-License-Identifier: Apache-2.0 AND MIT
// Portions adapted from Apple MLX quantized.h (load_vector / qdot / qmv_fast_impl) and
// reduce/col_reduce_small, Copyright © 2023-2026 Apple Inc. (MIT License, see LICENSE-MIT).
//
// Epic quicksilver-ai/qwen4#208 Slice 4: Unified MoE Verify-Width (`M = 2..8` ONLY)
// Expert-Dedup + Shared-Expert Row-Reuse KGDAG Cores.
//
// Strict invariants:
//   - Rule 1 (Row Invariance `#84`, `#204`): Every row `m in 0..M-1` of `M = 2..8` produces
//     0-ULP bit-identical outputs to plain decode `M = 1` (`MoeUnifiedDecode{S1,S2Wsum}Core`)
//     for ALL THREE packs (HINT8, HINT4L, oQ4e). Enforced at compile time via Slice 1's
//     single-owner `QsAssertRowInvariantOrder` / `QS_ASSERT_ROW_INVARIANT_ORDER`.
//   - Rule 2 (No unreachable widths): Verify kernels strictly cover `M = 2..8` (`P <= 64` pairs,
//     matching `QS_QUANT_MAX_DECODE_VERIFY_M == 8`, zero `M = 9..16` variants).
//   - Reuses Slice 1 `quant/quant_decoder_hooks.qkh.hpp` (`tnx_sign_mask8` LUT via `Fwht256RotEpilogue`).
//   - Zero private stack allocas, zero runtime `sdiv`/`srem`/`udiv`/`urem`, zero float atomics,
//     zero compiler warnings, `TG >= 128` on every core, `SMEM < 16 KiB` on every core.
//
// Three canonical cores:
//   1. `MoeVerifyRoutePackCore` (`TG = 128`, 1 TG, `SMEM = 768 B`, 100% quant-agnostic):
//      Packs `(M, TOPK=8)` routed indices (`P <= 64`) into sorted unique active experts
//      `u_exp[64]`, CSR offsets `u_off[65]`, packed original pairs `u_pairs[64]`, and
//      `u_meta[4] = {n_uniq, P, M, 0}`.
//   2. `MoeUnifiedVerifyS1Core` (`Binding::in_t` = `QsChain<Id, RoutedDecoder, SharedDecoder>`,
//      `Binding::store_t` = `QsChain<Id, Store, MidEpilogue>`):
//      ZERO SMEM (`0 B`), ZERO barriers across ALL 3 packs!
//      * HINT4L: `TG = (32, 2, 1)`, 2 cols/TG -> `grid = (INTER/2, M*8 + 1, 1)` (`4,352 TGs` at `M=2`),
//        double-buffered software prefetch on both 1-pair fast path and `batch8` colliding dedup path
//        (decodes `pw` ONCE per K-step into `float4` registers and reuses across up to 8 colliding pairs!);
//        writes `swiglu_f32_hint` to SLC-resident `sw_out` f32 (followed by `MoeUnifiedMidFwht256Core`).
//      * HINT8 : `TG = (32, 2, 1)`, 8 cols/TG -> `grid = (INTER/8, M*8 + 1, 1)` (`1,088 TGs` at `M=2`),
//        decodes INT8 weights ONCE per K-step across up to 8 colliding pairs; writes `sw_out` f32.
//      * oQ4e  : `TG = (32, 2, 1)`, 4 cols/TG + folded `shared_expert_gate` (`[1, K]` Q8-G64 across all M),
//        writes `swiglu_bf16_mlx` directly to `act_out` bf16 + `gate_out` bf16.
//   3. `MoeUnifiedVerifyS2WsumCore` (`Binding::in_t` = `QsChain<Id, RoutedDecoder, SharedDecoder>`,
//      `Binding::store_t` = `MoeUnifiedBf16OutStore`):
//      - HINT8 (`TG = 64`, `256 TGs`, `2,560 B` SMEM) & HINT4L (`TG = 128`, `512 TGs`, `5,632 B` SMEM):
//        Hoists `W_sdn` ONCE across all `M = 2..8` tokens + compact `MAX_PARK = 8` 4-token-group
//        parked per-lane float dedup (0-ULP identical to `M = 1`).
//      - oQ4e (`TG = 320`, `6,400 B` SMEM):
//        Warps `0..7` iterate unique experts `u_exp[0..n_uniq-1]` reading `W_dn` ONCE per
//        4-pair colliding batch; Warps `8..9` run 2-warp K-split Q8-G128 shared expert reading
//        `W_sdn` ONCE per 4-token batch; Warps `0..M-1` combine in parallel via exact MLX
//        `col_reduce_topk8_bf16` + `sigmoid_bf16` (1 barrier total, 0-ULP identical to `M = 1`).

#ifndef QS_MOE_UNIFIED_VERIFY_CORE_QKH_HPP
#define QS_MOE_UNIFIED_VERIFY_CORE_QKH_HPP

#include "nax_int8/moe_unified_decode_core.qkh.hpp"

static_assert(QS_QUANT_MAX_DECODE_VERIFY_M == 8u, "Rule 2: unified MoE verify strictly covers M = 2..8");

namespace qs_hooks {

struct MoeVerifyRoutePackLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_inds[ctx.col_idx];
    }
};

struct MoeVerifyRoutePackStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(qs_u32 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_u_exp[ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_moeu_verify_detail {

struct BatchHelpers {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    // ── HINT8 S1 1..8-token weight-reusing gate+up dot (decodes INT8 ONCE/K-step, 0-ULP == M=1) ──
    static QS_DEVICE QS_FORCEINLINE void hint8_s1_batch8(
        const device int8_t* wg_row,
        const device int8_t* wu_row,
        const device float* sg_base,
        const device float* su_base,
        uint n_tot,
        uint k_dim,
        const device bfloat* x0_row, const device bfloat* x1_row,
        const device bfloat* x2_row, const device bfloat* x3_row,
        const device bfloat* x4_row, const device bfloat* x5_row,
        const device bfloat* x6_row, const device bfloat* x7_row,
        uint bc,
        uint lane_in_row,
        thread float& g0, thread float& u0, thread float& g1, thread float& u1,
        thread float& g2, thread float& u2, thread float& g3, thread float& u3,
        thread float& g4, thread float& u4, thread float& g5, thread float& u5,
        thread float& g6, thread float& u6, thread float& g7, thread float& u7
    ) {
        const uint nb = k_dim >> 8u;
        const uint lane_k = lane_in_row << 5u;
        const device uint4* wgp0 = reinterpret_cast<const device uint4*>(wg_row + lane_k);
        const device uint4* wup0 = reinterpret_cast<const device uint4*>(wu_row + lane_k);
        uint4 wg0_cur = wgp0[0], wg1_cur = wgp0[1];
        uint4 wu0_cur = wup0[0], wu1_cur = wup0[1];
        float sg_cur = sg_base[0];
        float su_cur = su_base[0];

        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        float ag2 = 0.0f, au2 = 0.0f, ag3 = 0.0f, au3 = 0.0f;
        float ag4 = 0.0f, au4 = 0.0f, ag5 = 0.0f, au5 = 0.0f;
        float ag6 = 0.0f, au6 = 0.0f, ag7 = 0.0f, au7 = 0.0f;

        for (uint blk = 0u; blk < nb; ++blk) {
            uint4 wg0_nxt = uint4(0u), wg1_nxt = uint4(0u);
            uint4 wu0_nxt = uint4(0u), wu1_nxt = uint4(0u);
            float sg_nxt = 0.0f, su_nxt = 0.0f;
            const uint blk_nxt = blk + 1u;
            if (blk_nxt < nb) {
                const uint k_nxt = (blk_nxt << 8u) + lane_k;
                const device uint4* wgp_n = reinterpret_cast<const device uint4*>(wg_row + k_nxt);
                const device uint4* wup_n = reinterpret_cast<const device uint4*>(wu_row + k_nxt);
                wg0_nxt = wgp_n[0]; wg1_nxt = wgp_n[1];
                wu0_nxt = wup_n[0]; wu1_nxt = wup_n[1];
                const uint s_nxt = blk_nxt * n_tot;
                sg_nxt = sg_base[s_nxt];
                su_nxt = su_base[s_nxt];
            }

            const uint k_off = (blk << 8u) + lane_k;
            metal::float4 wg_0, wg_1, wg_2, wg_3;
            metal::float4 wu_0, wu_1, wu_2, wu_3;
            metal::float4 x0, x1, x2, x3;

            // First 16 weights: decode INT8 -> float4 ONCE, reuse across all bc pairs!
            ::qs_hooks::Hint8RowDecoder<256, true>::decode_u4_to_f4(wg0_cur, wg_0, wg_1, wg_2, wg_3);
            ::qs_hooks::Hint8RowDecoder<256, true>::decode_u4_to_f4(wu0_cur, wu_0, wu_1, wu_2, wu_3);

            ::qs_moeu_detail::CommonMath::load_x16_bf16(x0_row + k_off, x0, x1, x2, x3);
            const float d0g0 = (metal::dot(x0, wg_0) + metal::dot(x1, wg_1)) + (metal::dot(x2, wg_2) + metal::dot(x3, wg_3));
            const float d0u0 = (metal::dot(x0, wu_0) + metal::dot(x1, wu_1)) + (metal::dot(x2, wu_2) + metal::dot(x3, wu_3));
            float d1g0 = 0.0f, d1u0 = 0.0f, d2g0 = 0.0f, d2u0 = 0.0f, d3g0 = 0.0f, d3u0 = 0.0f;
            float d4g0 = 0.0f, d4u0 = 0.0f, d5g0 = 0.0f, d5u0 = 0.0f, d6g0 = 0.0f, d6u0 = 0.0f, d7g0 = 0.0f, d7u0 = 0.0f;
            if (bc > 1u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x1_row + k_off, x0, x1, x2, x3);
                d1g0 = (metal::dot(x0, wg_0) + metal::dot(x1, wg_1)) + (metal::dot(x2, wg_2) + metal::dot(x3, wg_3));
                d1u0 = (metal::dot(x0, wu_0) + metal::dot(x1, wu_1)) + (metal::dot(x2, wu_2) + metal::dot(x3, wu_3));
            }
            if (bc > 2u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x2_row + k_off, x0, x1, x2, x3);
                d2g0 = (metal::dot(x0, wg_0) + metal::dot(x1, wg_1)) + (metal::dot(x2, wg_2) + metal::dot(x3, wg_3));
                d2u0 = (metal::dot(x0, wu_0) + metal::dot(x1, wu_1)) + (metal::dot(x2, wu_2) + metal::dot(x3, wu_3));
            }
            if (bc > 3u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x3_row + k_off, x0, x1, x2, x3);
                d3g0 = (metal::dot(x0, wg_0) + metal::dot(x1, wg_1)) + (metal::dot(x2, wg_2) + metal::dot(x3, wg_3));
                d3u0 = (metal::dot(x0, wu_0) + metal::dot(x1, wu_1)) + (metal::dot(x2, wu_2) + metal::dot(x3, wu_3));
            }
            if (bc > 4u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x4_row + k_off, x0, x1, x2, x3);
                d4g0 = (metal::dot(x0, wg_0) + metal::dot(x1, wg_1)) + (metal::dot(x2, wg_2) + metal::dot(x3, wg_3));
                d4u0 = (metal::dot(x0, wu_0) + metal::dot(x1, wu_1)) + (metal::dot(x2, wu_2) + metal::dot(x3, wu_3));
            }
            if (bc > 5u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x5_row + k_off, x0, x1, x2, x3);
                d5g0 = (metal::dot(x0, wg_0) + metal::dot(x1, wg_1)) + (metal::dot(x2, wg_2) + metal::dot(x3, wg_3));
                d5u0 = (metal::dot(x0, wu_0) + metal::dot(x1, wu_1)) + (metal::dot(x2, wu_2) + metal::dot(x3, wu_3));
            }
            if (bc > 6u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x6_row + k_off, x0, x1, x2, x3);
                d6g0 = (metal::dot(x0, wg_0) + metal::dot(x1, wg_1)) + (metal::dot(x2, wg_2) + metal::dot(x3, wg_3));
                d6u0 = (metal::dot(x0, wu_0) + metal::dot(x1, wu_1)) + (metal::dot(x2, wu_2) + metal::dot(x3, wu_3));
            }
            if (bc > 7u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x7_row + k_off, x0, x1, x2, x3);
                d7g0 = (metal::dot(x0, wg_0) + metal::dot(x1, wg_1)) + (metal::dot(x2, wg_2) + metal::dot(x3, wg_3));
                d7u0 = (metal::dot(x0, wu_0) + metal::dot(x1, wu_1)) + (metal::dot(x2, wu_2) + metal::dot(x3, wu_3));
            }

            // Second 16 weights: decode INT8 -> float4 ONCE, reuse across all bc pairs!
            ::qs_hooks::Hint8RowDecoder<256, true>::decode_u4_to_f4(wg1_cur, wg_0, wg_1, wg_2, wg_3);
            ::qs_hooks::Hint8RowDecoder<256, true>::decode_u4_to_f4(wu1_cur, wu_0, wu_1, wu_2, wu_3);

            const uint k_off1 = k_off + 16u;
            ::qs_moeu_detail::CommonMath::load_x16_bf16(x0_row + k_off1, x0, x1, x2, x3);
            ag0 = metal::fma(d0g0 + ((metal::dot(x0, wg_0) + metal::dot(x1, wg_1)) + (metal::dot(x2, wg_2) + metal::dot(x3, wg_3))), sg_cur, ag0);
            au0 = metal::fma(d0u0 + ((metal::dot(x0, wu_0) + metal::dot(x1, wu_1)) + (metal::dot(x2, wu_2) + metal::dot(x3, wu_3))), su_cur, au0);
            if (bc > 1u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x1_row + k_off1, x0, x1, x2, x3);
                ag1 = metal::fma(d1g0 + ((metal::dot(x0, wg_0) + metal::dot(x1, wg_1)) + (metal::dot(x2, wg_2) + metal::dot(x3, wg_3))), sg_cur, ag1);
                au1 = metal::fma(d1u0 + ((metal::dot(x0, wu_0) + metal::dot(x1, wu_1)) + (metal::dot(x2, wu_2) + metal::dot(x3, wu_3))), su_cur, au1);
            }
            if (bc > 2u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x2_row + k_off1, x0, x1, x2, x3);
                ag2 = metal::fma(d2g0 + ((metal::dot(x0, wg_0) + metal::dot(x1, wg_1)) + (metal::dot(x2, wg_2) + metal::dot(x3, wg_3))), sg_cur, ag2);
                au2 = metal::fma(d2u0 + ((metal::dot(x0, wu_0) + metal::dot(x1, wu_1)) + (metal::dot(x2, wu_2) + metal::dot(x3, wu_3))), su_cur, au2);
            }
            if (bc > 3u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x3_row + k_off1, x0, x1, x2, x3);
                ag3 = metal::fma(d3g0 + ((metal::dot(x0, wg_0) + metal::dot(x1, wg_1)) + (metal::dot(x2, wg_2) + metal::dot(x3, wg_3))), sg_cur, ag3);
                au3 = metal::fma(d3u0 + ((metal::dot(x0, wu_0) + metal::dot(x1, wu_1)) + (metal::dot(x2, wu_2) + metal::dot(x3, wu_3))), su_cur, au3);
            }
            if (bc > 4u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x4_row + k_off1, x0, x1, x2, x3);
                ag4 = metal::fma(d4g0 + ((metal::dot(x0, wg_0) + metal::dot(x1, wg_1)) + (metal::dot(x2, wg_2) + metal::dot(x3, wg_3))), sg_cur, ag4);
                au4 = metal::fma(d4u0 + ((metal::dot(x0, wu_0) + metal::dot(x1, wu_1)) + (metal::dot(x2, wu_2) + metal::dot(x3, wu_3))), su_cur, au4);
            }
            if (bc > 5u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x5_row + k_off1, x0, x1, x2, x3);
                ag5 = metal::fma(d5g0 + ((metal::dot(x0, wg_0) + metal::dot(x1, wg_1)) + (metal::dot(x2, wg_2) + metal::dot(x3, wg_3))), sg_cur, ag5);
                au5 = metal::fma(d5u0 + ((metal::dot(x0, wu_0) + metal::dot(x1, wu_1)) + (metal::dot(x2, wu_2) + metal::dot(x3, wu_3))), su_cur, au5);
            }
            if (bc > 6u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x6_row + k_off1, x0, x1, x2, x3);
                ag6 = metal::fma(d6g0 + ((metal::dot(x0, wg_0) + metal::dot(x1, wg_1)) + (metal::dot(x2, wg_2) + metal::dot(x3, wg_3))), sg_cur, ag6);
                au6 = metal::fma(d6u0 + ((metal::dot(x0, wu_0) + metal::dot(x1, wu_1)) + (metal::dot(x2, wu_2) + metal::dot(x3, wu_3))), su_cur, au6);
            }
            if (bc > 7u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x7_row + k_off1, x0, x1, x2, x3);
                ag7 = metal::fma(d7g0 + ((metal::dot(x0, wg_0) + metal::dot(x1, wg_1)) + (metal::dot(x2, wg_2) + metal::dot(x3, wg_3))), sg_cur, ag7);
                au7 = metal::fma(d7u0 + ((metal::dot(x0, wu_0) + metal::dot(x1, wu_1)) + (metal::dot(x2, wu_2) + metal::dot(x3, wu_3))), su_cur, au7);
            }

            wg0_cur = wg0_nxt; wg1_cur = wg1_nxt;
            wu0_cur = wu0_nxt; wu1_cur = wu1_nxt;
            sg_cur = sg_nxt; su_cur = su_nxt;
        }
        g0 = ::qs_moeu_detail::CommonMath::reduce_xor8(ag0);
        u0 = ::qs_moeu_detail::CommonMath::reduce_xor8(au0);
        g1 = (bc > 1u) ? ::qs_moeu_detail::CommonMath::reduce_xor8(ag1) : 0.0f;
        u1 = (bc > 1u) ? ::qs_moeu_detail::CommonMath::reduce_xor8(au1) : 0.0f;
        g2 = (bc > 2u) ? ::qs_moeu_detail::CommonMath::reduce_xor8(ag2) : 0.0f;
        u2 = (bc > 2u) ? ::qs_moeu_detail::CommonMath::reduce_xor8(au2) : 0.0f;
        g3 = (bc > 3u) ? ::qs_moeu_detail::CommonMath::reduce_xor8(ag3) : 0.0f;
        u3 = (bc > 3u) ? ::qs_moeu_detail::CommonMath::reduce_xor8(au3) : 0.0f;
        g4 = (bc > 4u) ? ::qs_moeu_detail::CommonMath::reduce_xor8(ag4) : 0.0f;
        u4 = (bc > 4u) ? ::qs_moeu_detail::CommonMath::reduce_xor8(au4) : 0.0f;
        g5 = (bc > 5u) ? ::qs_moeu_detail::CommonMath::reduce_xor8(ag5) : 0.0f;
        u5 = (bc > 5u) ? ::qs_moeu_detail::CommonMath::reduce_xor8(au5) : 0.0f;
        g6 = (bc > 6u) ? ::qs_moeu_detail::CommonMath::reduce_xor8(ag6) : 0.0f;
        u6 = (bc > 6u) ? ::qs_moeu_detail::CommonMath::reduce_xor8(au6) : 0.0f;
        g7 = (bc > 7u) ? ::qs_moeu_detail::CommonMath::reduce_xor8(ag7) : 0.0f;
        u7 = (bc > 7u) ? ::qs_moeu_detail::CommonMath::reduce_xor8(au7) : 0.0f;
    }

    // ── HINT4L S1 routed 1..8-token weight-reusing gate+up dot (decodes LUT ONCE/K-step, 0-ULP == M=1) ──
    static QS_DEVICE QS_FORCEINLINE void hint4l_s1_routed_batch8(
        const device uchar* wg_row,
        const device uchar* wu_row,
        const device ulong* msg,
        const device ulong* msu,
        const device float* wsg,
        const device float* wsu,
        uint k_dim,
        const device bfloat* x0_row, const device bfloat* x1_row,
        const device bfloat* x2_row, const device bfloat* x3_row,
        const device bfloat* x4_row, const device bfloat* x5_row,
        const device bfloat* x6_row, const device bfloat* x7_row,
        uint bc,
        uint lane,
        thread float& g0_out, thread float& u0_out, thread float& g1_out, thread float& u1_out,
        thread float& g2_out, thread float& u2_out, thread float& g3_out, thread float& u3_out,
        thread float& g4_out, thread float& u4_out, thread float& g5_out, thread float& u5_out,
        thread float& g6_out, thread float& u6_out, thread float& g7_out, thread float& u7_out
    ) {
        const uint nb = k_dim >> 8u;
        const uint blk4 = lane >> 3u;
        const uint chunk32 = lane & 7u;
        const uint w_lane_off = (blk4 << 7u) + (chunk32 << 4u);
        const uint x_lane_off = (blk4 << 8u) + (chunk32 << 5u);
        const uint m_sh0 = chunk32 << 3u;
        const uint m_sh1 = m_sh0 + 4u;

        uint4 pwg_cur = *reinterpret_cast<const device uint4*>(wg_row + w_lane_off);
        uint4 pwu_cur = *reinterpret_cast<const device uint4*>(wu_row + w_lane_off);
        ulong msg_cur = msg[blk4];
        ulong msu_cur = msu[blk4];
        float wsg_cur = wsg[blk4];
        float wsu_cur = wsu[blk4];

        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        float ag2 = 0.0f, au2 = 0.0f, ag3 = 0.0f, au3 = 0.0f;
        float ag4 = 0.0f, au4 = 0.0f, ag5 = 0.0f, au5 = 0.0f;
        float ag6 = 0.0f, au6 = 0.0f, ag7 = 0.0f, au7 = 0.0f;

        for (uint g0 = 0u; g0 < nb; g0 += 4u) {
            uint4 pwg_nxt = uint4(0u);
            uint4 pwu_nxt = uint4(0u);
            ulong msg_nxt = 0ul;
            ulong msu_nxt = 0ul;
            float wsg_nxt = 0.0f;
            float wsu_nxt = 0.0f;
            const uint g0_nxt = g0 + 4u;
            if (g0_nxt < nb) {
                const uint g_nxt = g0_nxt + blk4;
                const uint w_nxt = (g0_nxt << 7u) + w_lane_off;
                pwg_nxt = *reinterpret_cast<const device uint4*>(wg_row + w_nxt);
                pwu_nxt = *reinterpret_cast<const device uint4*>(wu_row + w_nxt);
                msg_nxt = msg[g_nxt];
                msu_nxt = msu[g_nxt];
                wsg_nxt = wsg[g_nxt];
                wsu_nxt = wsu[g_nxt];
            }

            const uint mg0 = uint((msg_cur >> m_sh0) & 0xFul);
            const uint mu0 = uint((msu_cur >> m_sh0) & 0xFul);
            const uint mg1 = uint((msg_cur >> m_sh1) & 0xFul);
            const uint mu1 = uint((msu_cur >> m_sh1) & 0xFul);
            const uint xk = (g0 << 8u) + x_lane_off;

            // First 16 weights: decode LUT ONCE into float4 registers, reuse across all bc pairs!
            metal::float4 wg_0, wg_1, wg_2, wg_3;
            metal::float4 wu_0, wu_1, wu_2, wu_3;
            ::qs_moeu_detail::CommonMath::h4_s1_decode16_const_f32(pwg_cur.xy, mg0, wg_0, wg_1, wg_2, wg_3);
            ::qs_moeu_detail::CommonMath::h4_s1_decode16_const_f32(pwu_cur.xy, mu0, wu_0, wu_1, wu_2, wu_3);

            metal::float4 x0, x1, x2, x3;
            ::qs_moeu_detail::CommonMath::load_x16_bf16(x0_row + xk, x0, x1, x2, x3);
            const float d0g0 = ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wg_0, wg_1, wg_2, wg_3, x0, x1, x2, x3);
            const float d0u0 = ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wu_0, wu_1, wu_2, wu_3, x0, x1, x2, x3);
            float d1g0 = 0.0f, d1u0 = 0.0f, d2g0 = 0.0f, d2u0 = 0.0f, d3g0 = 0.0f, d3u0 = 0.0f;
            float d4g0 = 0.0f, d4u0 = 0.0f, d5g0 = 0.0f, d5u0 = 0.0f, d6g0 = 0.0f, d6u0 = 0.0f, d7g0 = 0.0f, d7u0 = 0.0f;
            if (bc > 1u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x1_row + xk, x0, x1, x2, x3);
                d1g0 = ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wg_0, wg_1, wg_2, wg_3, x0, x1, x2, x3);
                d1u0 = ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wu_0, wu_1, wu_2, wu_3, x0, x1, x2, x3);
            }
            if (bc > 2u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x2_row + xk, x0, x1, x2, x3);
                d2g0 = ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wg_0, wg_1, wg_2, wg_3, x0, x1, x2, x3);
                d2u0 = ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wu_0, wu_1, wu_2, wu_3, x0, x1, x2, x3);
            }
            if (bc > 3u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x3_row + xk, x0, x1, x2, x3);
                d3g0 = ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wg_0, wg_1, wg_2, wg_3, x0, x1, x2, x3);
                d3u0 = ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wu_0, wu_1, wu_2, wu_3, x0, x1, x2, x3);
            }
            if (bc > 4u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x4_row + xk, x0, x1, x2, x3);
                d4g0 = ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wg_0, wg_1, wg_2, wg_3, x0, x1, x2, x3);
                d4u0 = ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wu_0, wu_1, wu_2, wu_3, x0, x1, x2, x3);
            }
            if (bc > 5u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x5_row + xk, x0, x1, x2, x3);
                d5g0 = ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wg_0, wg_1, wg_2, wg_3, x0, x1, x2, x3);
                d5u0 = ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wu_0, wu_1, wu_2, wu_3, x0, x1, x2, x3);
            }
            if (bc > 6u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x6_row + xk, x0, x1, x2, x3);
                d6g0 = ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wg_0, wg_1, wg_2, wg_3, x0, x1, x2, x3);
                d6u0 = ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wu_0, wu_1, wu_2, wu_3, x0, x1, x2, x3);
            }
            if (bc > 7u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x7_row + xk, x0, x1, x2, x3);
                d7g0 = ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wg_0, wg_1, wg_2, wg_3, x0, x1, x2, x3);
                d7u0 = ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wu_0, wu_1, wu_2, wu_3, x0, x1, x2, x3);
            }

            // Second 16 weights: decode LUT ONCE into float4 registers, reuse across all bc pairs!
            ::qs_moeu_detail::CommonMath::h4_s1_decode16_const_f32(pwg_cur.zw, mg1, wg_0, wg_1, wg_2, wg_3);
            ::qs_moeu_detail::CommonMath::h4_s1_decode16_const_f32(pwu_cur.zw, mu1, wu_0, wu_1, wu_2, wu_3);

            const uint xk1 = xk + 16u;
            ::qs_moeu_detail::CommonMath::load_x16_bf16(x0_row + xk1, x0, x1, x2, x3);
            ag0 = metal::fma(d0g0 + ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wg_0, wg_1, wg_2, wg_3, x0, x1, x2, x3), wsg_cur, ag0);
            au0 = metal::fma(d0u0 + ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wu_0, wu_1, wu_2, wu_3, x0, x1, x2, x3), wsu_cur, au0);
            if (bc > 1u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x1_row + xk1, x0, x1, x2, x3);
                ag1 = metal::fma(d1g0 + ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wg_0, wg_1, wg_2, wg_3, x0, x1, x2, x3), wsg_cur, ag1);
                au1 = metal::fma(d1u0 + ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wu_0, wu_1, wu_2, wu_3, x0, x1, x2, x3), wsu_cur, au1);
            }
            if (bc > 2u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x2_row + xk1, x0, x1, x2, x3);
                ag2 = metal::fma(d2g0 + ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wg_0, wg_1, wg_2, wg_3, x0, x1, x2, x3), wsg_cur, ag2);
                au2 = metal::fma(d2u0 + ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wu_0, wu_1, wu_2, wu_3, x0, x1, x2, x3), wsu_cur, au2);
            }
            if (bc > 3u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x3_row + xk1, x0, x1, x2, x3);
                ag3 = metal::fma(d3g0 + ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wg_0, wg_1, wg_2, wg_3, x0, x1, x2, x3), wsg_cur, ag3);
                au3 = metal::fma(d3u0 + ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wu_0, wu_1, wu_2, wu_3, x0, x1, x2, x3), wsu_cur, au3);
            }
            if (bc > 4u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x4_row + xk1, x0, x1, x2, x3);
                ag4 = metal::fma(d4g0 + ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wg_0, wg_1, wg_2, wg_3, x0, x1, x2, x3), wsg_cur, ag4);
                au4 = metal::fma(d4u0 + ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wu_0, wu_1, wu_2, wu_3, x0, x1, x2, x3), wsu_cur, au4);
            }
            if (bc > 5u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x5_row + xk1, x0, x1, x2, x3);
                ag5 = metal::fma(d5g0 + ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wg_0, wg_1, wg_2, wg_3, x0, x1, x2, x3), wsg_cur, ag5);
                au5 = metal::fma(d5u0 + ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wu_0, wu_1, wu_2, wu_3, x0, x1, x2, x3), wsu_cur, au5);
            }
            if (bc > 6u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x6_row + xk1, x0, x1, x2, x3);
                ag6 = metal::fma(d6g0 + ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wg_0, wg_1, wg_2, wg_3, x0, x1, x2, x3), wsg_cur, ag6);
                au6 = metal::fma(d6u0 + ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wu_0, wu_1, wu_2, wu_3, x0, x1, x2, x3), wsu_cur, au6);
            }
            if (bc > 7u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x7_row + xk1, x0, x1, x2, x3);
                ag7 = metal::fma(d7g0 + ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wg_0, wg_1, wg_2, wg_3, x0, x1, x2, x3), wsg_cur, ag7);
                au7 = metal::fma(d7u0 + ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wu_0, wu_1, wu_2, wu_3, x0, x1, x2, x3), wsu_cur, au7);
            }

            pwg_cur = pwg_nxt;
            pwu_cur = pwu_nxt;
            msg_cur = msg_nxt;
            msu_cur = msu_nxt;
            wsg_cur = wsg_nxt;
            wsu_cur = wsu_nxt;
        }
        g0_out = metal::simd_sum(ag0);
        u0_out = metal::simd_sum(au0);
        g1_out = (bc > 1u) ? metal::simd_sum(ag1) : 0.0f;
        u1_out = (bc > 1u) ? metal::simd_sum(au1) : 0.0f;
        g2_out = (bc > 2u) ? metal::simd_sum(ag2) : 0.0f;
        u2_out = (bc > 2u) ? metal::simd_sum(au2) : 0.0f;
        g3_out = (bc > 3u) ? metal::simd_sum(ag3) : 0.0f;
        u3_out = (bc > 3u) ? metal::simd_sum(au3) : 0.0f;
        g4_out = (bc > 4u) ? metal::simd_sum(ag4) : 0.0f;
        u4_out = (bc > 4u) ? metal::simd_sum(au4) : 0.0f;
        g5_out = (bc > 5u) ? metal::simd_sum(ag5) : 0.0f;
        u5_out = (bc > 5u) ? metal::simd_sum(au5) : 0.0f;
        g6_out = (bc > 6u) ? metal::simd_sum(ag6) : 0.0f;
        u6_out = (bc > 6u) ? metal::simd_sum(au6) : 0.0f;
        g7_out = (bc > 7u) ? metal::simd_sum(ag7) : 0.0f;
        u7_out = (bc > 7u) ? metal::simd_sum(au7) : 0.0f;
    }

    // ── HINT4L S1 shared INT8 1..8-token weight-reusing dot (decodes INT8 ONCE/K-step, 0-ULP == M=1) ──
    static QS_DEVICE QS_FORCEINLINE void hint4l_s1_shared_batch8(
        const device int8_t* wg_row,
        const device int8_t* wu_row,
        const device float* s_base,
        uint col,
        uint ns,
        uint k_dim,
        const device bfloat* x0_row, const device bfloat* x1_row,
        const device bfloat* x2_row, const device bfloat* x3_row,
        const device bfloat* x4_row, const device bfloat* x5_row,
        const device bfloat* x6_row, const device bfloat* x7_row,
        uint bc,
        uint lane,
        thread float& g0_out, thread float& u0_out, thread float& g1_out, thread float& u1_out,
        thread float& g2_out, thread float& u2_out, thread float& g3_out, thread float& u3_out,
        thread float& g4_out, thread float& u4_out, thread float& g5_out, thread float& u5_out,
        thread float& g6_out, thread float& u6_out, thread float& g7_out, thread float& u7_out
    ) {
        const uint nb = k_dim >> 8u;
        const uint n_tot = ns << 1u;
        const uint half_sg = lane >> 4u;
        const uint sub = lane & 15u;
        const device float* sg_col = s_base + size_t(col);
        const device float* su_col = sg_col + size_t(ns);

        const uint k0_init = (half_sg << 8u) + (sub << 4u);
        uint4 wqg_cur = *reinterpret_cast<const device uint4*>(wg_row + k0_init);
        uint4 wqu_cur = *reinterpret_cast<const device uint4*>(wu_row + k0_init);
        float wsg_cur = sg_col[half_sg * n_tot];
        float wsu_cur = su_col[half_sg * n_tot];

        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        float ag2 = 0.0f, au2 = 0.0f, ag3 = 0.0f, au3 = 0.0f;
        float ag4 = 0.0f, au4 = 0.0f, ag5 = 0.0f, au5 = 0.0f;
        float ag6 = 0.0f, au6 = 0.0f, ag7 = 0.0f, au7 = 0.0f;

        for (uint g = half_sg; g < nb; g += 2u) {
            uint4 wqg_nxt = uint4(0u);
            uint4 wqu_nxt = uint4(0u);
            float wsg_nxt = 0.0f;
            float wsu_nxt = 0.0f;
            const uint g_nxt = g + 2u;
            if (g_nxt < nb) {
                const uint k0_nxt = (g_nxt << 8u) + (sub << 4u);
                wqg_nxt = *reinterpret_cast<const device uint4*>(wg_row + k0_nxt);
                wqu_nxt = *reinterpret_cast<const device uint4*>(wu_row + k0_nxt);
                const uint s_nxt = g_nxt * n_tot;
                wsg_nxt = sg_col[s_nxt];
                wsu_nxt = su_col[s_nxt];
            }

            metal::float4 wg_0, wg_1, wg_2, wg_3;
            metal::float4 wu_0, wu_1, wu_2, wu_3;
            ::qs_hooks::Hint8RowDecoder<256, true>::decode_u4_to_f4(wqg_cur, wg_0, wg_1, wg_2, wg_3);
            ::qs_hooks::Hint8RowDecoder<256, true>::decode_u4_to_f4(wqu_cur, wu_0, wu_1, wu_2, wu_3);

            const uint k0 = (g << 8u) + (sub << 4u);
            metal::float4 x0, x1, x2, x3;
            ::qs_moeu_detail::CommonMath::load_x16_bf16(x0_row + k0, x0, x1, x2, x3);
            ag0 = metal::fma(::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wg_0, wg_1, wg_2, wg_3, x0, x1, x2, x3), wsg_cur, ag0);
            au0 = metal::fma(::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wu_0, wu_1, wu_2, wu_3, x0, x1, x2, x3), wsu_cur, au0);
            if (bc > 1u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x1_row + k0, x0, x1, x2, x3);
                ag1 = metal::fma(::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wg_0, wg_1, wg_2, wg_3, x0, x1, x2, x3), wsg_cur, ag1);
                au1 = metal::fma(::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wu_0, wu_1, wu_2, wu_3, x0, x1, x2, x3), wsu_cur, au1);
            }
            if (bc > 2u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x2_row + k0, x0, x1, x2, x3);
                ag2 = metal::fma(::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wg_0, wg_1, wg_2, wg_3, x0, x1, x2, x3), wsg_cur, ag2);
                au2 = metal::fma(::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wu_0, wu_1, wu_2, wu_3, x0, x1, x2, x3), wsu_cur, au2);
            }
            if (bc > 3u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x3_row + k0, x0, x1, x2, x3);
                ag3 = metal::fma(::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wg_0, wg_1, wg_2, wg_3, x0, x1, x2, x3), wsg_cur, ag3);
                au3 = metal::fma(::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wu_0, wu_1, wu_2, wu_3, x0, x1, x2, x3), wsu_cur, au3);
            }
            if (bc > 4u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x4_row + k0, x0, x1, x2, x3);
                ag4 = metal::fma(::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wg_0, wg_1, wg_2, wg_3, x0, x1, x2, x3), wsg_cur, ag4);
                au4 = metal::fma(::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wu_0, wu_1, wu_2, wu_3, x0, x1, x2, x3), wsu_cur, au4);
            }
            if (bc > 5u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x5_row + k0, x0, x1, x2, x3);
                ag5 = metal::fma(::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wg_0, wg_1, wg_2, wg_3, x0, x1, x2, x3), wsg_cur, ag5);
                au5 = metal::fma(::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wu_0, wu_1, wu_2, wu_3, x0, x1, x2, x3), wsu_cur, au5);
            }
            if (bc > 6u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x6_row + k0, x0, x1, x2, x3);
                ag6 = metal::fma(::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wg_0, wg_1, wg_2, wg_3, x0, x1, x2, x3), wsg_cur, ag6);
                au6 = metal::fma(::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wu_0, wu_1, wu_2, wu_3, x0, x1, x2, x3), wsu_cur, au6);
            }
            if (bc > 7u) {
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x7_row + k0, x0, x1, x2, x3);
                ag7 = metal::fma(::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wg_0, wg_1, wg_2, wg_3, x0, x1, x2, x3), wsg_cur, ag7);
                au7 = metal::fma(::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(wu_0, wu_1, wu_2, wu_3, x0, x1, x2, x3), wsu_cur, au7);
            }

            wqg_cur = wqg_nxt;
            wqu_cur = wqu_nxt;
            wsg_cur = wsg_nxt;
            wsu_cur = wsu_nxt;
        }
        g0_out = metal::simd_sum(ag0);
        u0_out = metal::simd_sum(au0);
        g1_out = (bc > 1u) ? metal::simd_sum(ag1) : 0.0f;
        u1_out = (bc > 1u) ? metal::simd_sum(au1) : 0.0f;
        g2_out = (bc > 2u) ? metal::simd_sum(ag2) : 0.0f;
        u2_out = (bc > 2u) ? metal::simd_sum(au2) : 0.0f;
        g3_out = (bc > 3u) ? metal::simd_sum(ag3) : 0.0f;
        u3_out = (bc > 3u) ? metal::simd_sum(au3) : 0.0f;
        g4_out = (bc > 4u) ? metal::simd_sum(ag4) : 0.0f;
        u4_out = (bc > 4u) ? metal::simd_sum(au4) : 0.0f;
        g5_out = (bc > 5u) ? metal::simd_sum(ag5) : 0.0f;
        u5_out = (bc > 5u) ? metal::simd_sum(au5) : 0.0f;
        g6_out = (bc > 6u) ? metal::simd_sum(ag6) : 0.0f;
        u6_out = (bc > 6u) ? metal::simd_sum(au6) : 0.0f;
        g7_out = (bc > 7u) ? metal::simd_sum(ag7) : 0.0f;
        u7_out = (bc > 7u) ? metal::simd_sum(au7) : 0.0f;
    }

    // ── oQ4e Q8-G64 folded `shared_expert_gate` across M = 2..8 tokens (reads g_w ONCE!) ──
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void oq4e_s1_gate_q8g64_batch8(
        QS_CONST_REF(Bindings) b,
        uint k_dim,
        const device bfloat* x_in,
        uint m_rows,
        uint lane,
        device bfloat* gate_out
    ) {
        const uint lane_w = lane << 3u;
        const uint lane_g = lane >> 3u;
        const device uint8_t* gw = reinterpret_cast<const device uint8_t*>(b.qs__op_g_w_q) + lane_w;
        const device bfloat* gs = reinterpret_cast<const device bfloat*>(b.qs__op_g_w_scales) + lane_g;
        const device bfloat* gb = reinterpret_cast<const device bfloat*>(b.qs__op_g_w_biases) + lane_g;

        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
        for (uint k = 0u; k < k_dim; k += 256u) {
            const uint2 ww = *reinterpret_cast<const device uint2*>(gw);
            const float sc = float(gs[0]);
            const float bi = float(gb[0]);
            const uint x_off = k + lane_w;
            ::qs_moeu_detail::CommonMath::AffineQmvVec xv;
            {
                const float sum = ::qs_moeu_detail::CommonMath::q8_load_vec8(x_in + x_off, xv);
                r0 += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(ww, xv, sc, bi, sum);
            }
            if (m_rows > 1u) {
                const float sum = ::qs_moeu_detail::CommonMath::q8_load_vec8(x_in + size_t(1u) * size_t(k_dim) + x_off, xv);
                r1 += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(ww, xv, sc, bi, sum);
            }
            if (m_rows > 2u) {
                const float sum = ::qs_moeu_detail::CommonMath::q8_load_vec8(x_in + size_t(2u) * size_t(k_dim) + x_off, xv);
                r2 += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(ww, xv, sc, bi, sum);
            }
            if (m_rows > 3u) {
                const float sum = ::qs_moeu_detail::CommonMath::q8_load_vec8(x_in + size_t(3u) * size_t(k_dim) + x_off, xv);
                r3 += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(ww, xv, sc, bi, sum);
            }
            if (m_rows > 4u) {
                const float sum = ::qs_moeu_detail::CommonMath::q8_load_vec8(x_in + size_t(4u) * size_t(k_dim) + x_off, xv);
                r4 += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(ww, xv, sc, bi, sum);
            }
            if (m_rows > 5u) {
                const float sum = ::qs_moeu_detail::CommonMath::q8_load_vec8(x_in + size_t(5u) * size_t(k_dim) + x_off, xv);
                r5 += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(ww, xv, sc, bi, sum);
            }
            if (m_rows > 6u) {
                const float sum = ::qs_moeu_detail::CommonMath::q8_load_vec8(x_in + size_t(6u) * size_t(k_dim) + x_off, xv);
                r6 += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(ww, xv, sc, bi, sum);
            }
            if (m_rows > 7u) {
                const float sum = ::qs_moeu_detail::CommonMath::q8_load_vec8(x_in + size_t(7u) * size_t(k_dim) + x_off, xv);
                r7 += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(ww, xv, sc, bi, sum);
            }
            gw += 256u;
            gs += 4u;
            gb += 4u;
        }
        const float s0 = metal::simd_sum(r0);
        const float s1 = (m_rows > 1u) ? metal::simd_sum(r1) : 0.0f;
        const float s2 = (m_rows > 2u) ? metal::simd_sum(r2) : 0.0f;
        const float s3 = (m_rows > 3u) ? metal::simd_sum(r3) : 0.0f;
        const float s4 = (m_rows > 4u) ? metal::simd_sum(r4) : 0.0f;
        const float s5 = (m_rows > 5u) ? metal::simd_sum(r5) : 0.0f;
        const float s6 = (m_rows > 6u) ? metal::simd_sum(r6) : 0.0f;
        const float s7 = (m_rows > 7u) ? metal::simd_sum(r7) : 0.0f;
        if (lane == 0u) {
            gate_out[0] = static_cast<bfloat>(s0);
            if (m_rows > 1u) gate_out[1] = static_cast<bfloat>(s1);
            if (m_rows > 2u) gate_out[2] = static_cast<bfloat>(s2);
            if (m_rows > 3u) gate_out[3] = static_cast<bfloat>(s3);
            if (m_rows > 4u) gate_out[4] = static_cast<bfloat>(s4);
            if (m_rows > 5u) gate_out[5] = static_cast<bfloat>(s5);
            if (m_rows > 6u) gate_out[6] = static_cast<bfloat>(s6);
            if (m_rows > 7u) gate_out[7] = static_cast<bfloat>(s7);
        }
    }

    // ── oQ4e Q4-G64 S1 2..4-token weight-reusing 2-row gate+up (0-ULP == M=1) ──
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void oq4e_s1_routed_batch4(
        QS_CONST_REF(Bindings) b,
        uint exp_id,
        uint col0,
        uint inter,
        uint k_dim,
        const device bfloat* x0_row,
        const device bfloat* x1_row,
        const device bfloat* x2_row,
        const device bfloat* x3_row,
        uint bc,
        uint lane,
        thread metal::float4& res0,
        thread metal::float4& res1,
        thread metal::float4& res2,
        thread metal::float4& res3
    ) {
        const size_t w_stride = size_t(k_dim >> 1u);
        const size_t g_stride = size_t(k_dim >> 6u);
        const size_t n_tot = size_t(inter << 1u);
        const size_t row_g0 = size_t(exp_id) * n_tot + size_t(col0);
        const size_t row_u0 = row_g0 + size_t(inter);
        const uint lane_w = lane << 3u;
        const uint lane_g = lane >> 2u;
        const uint lane_x = lane << 4u;

        const device uint8_t* wb = reinterpret_cast<const device uint8_t*>(b.qs__op_w_q);
        const device bfloat* sb = reinterpret_cast<const device bfloat*>(b.qs__op_w_scales);
        const device bfloat* bb = reinterpret_cast<const device bfloat*>(b.qs__op_w_biases);

        const device uint8_t* wg0 = wb + row_g0 * w_stride + lane_w;
        const device uint8_t* wg1 = wg0 + w_stride;
        const device uint8_t* wu0 = wb + row_u0 * w_stride + lane_w;
        const device uint8_t* wu1 = wu0 + w_stride;
        const device bfloat* sg0 = sb + row_g0 * g_stride + lane_g;
        const device bfloat* sg1 = sg0 + g_stride;
        const device bfloat* su0 = sb + row_u0 * g_stride + lane_g;
        const device bfloat* su1 = su0 + g_stride;
        const device bfloat* bg0 = bb + row_g0 * g_stride + lane_g;
        const device bfloat* bg1 = bg0 + g_stride;
        const device bfloat* bu0 = bb + row_u0 * g_stride + lane_g;
        const device bfloat* bu1 = bu0 + g_stride;

        metal::float4 r0 = metal::float4(0.0f);
        metal::float4 r1 = metal::float4(0.0f);
        metal::float4 r2 = metal::float4(0.0f);
        metal::float4 r3 = metal::float4(0.0f);

        for (uint k = 0u; k < k_dim; k += 512u) {
            const uint2 w_g0 = *reinterpret_cast<const device uint2*>(wg0);
            const uint2 w_g1 = *reinterpret_cast<const device uint2*>(wg1);
            const uint2 w_u0 = *reinterpret_cast<const device uint2*>(wu0);
            const uint2 w_u1 = *reinterpret_cast<const device uint2*>(wu1);
            const float s_g0 = float(sg0[0]), b_g0 = float(bg0[0]);
            const float s_g1 = float(sg1[0]), b_g1 = float(bg1[0]);
            const float s_u0 = float(su0[0]), b_u0 = float(bu0[0]);
            const float s_u1 = float(su1[0]), b_u1 = float(bu1[0]);

            const uint x_off = k + lane_x;
            ::qs_moeu_detail::CommonMath::AffineQmvVec xv;
            {
                const float sum = ::qs_moeu_detail::CommonMath::q4_load_vec16(x0_row + x_off, xv);
                r0.x += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(w_g0, xv, s_g0, b_g0, sum);
                r0.y += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(w_g1, xv, s_g1, b_g1, sum);
                r0.z += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(w_u0, xv, s_u0, b_u0, sum);
                r0.w += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(w_u1, xv, s_u1, b_u1, sum);
            }
            if (bc > 1u) {
                const float sum = ::qs_moeu_detail::CommonMath::q4_load_vec16(x1_row + x_off, xv);
                r1.x += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(w_g0, xv, s_g0, b_g0, sum);
                r1.y += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(w_g1, xv, s_g1, b_g1, sum);
                r1.z += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(w_u0, xv, s_u0, b_u0, sum);
                r1.w += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(w_u1, xv, s_u1, b_u1, sum);
            }
            if (bc > 2u) {
                const float sum = ::qs_moeu_detail::CommonMath::q4_load_vec16(x2_row + x_off, xv);
                r2.x += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(w_g0, xv, s_g0, b_g0, sum);
                r2.y += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(w_g1, xv, s_g1, b_g1, sum);
                r2.z += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(w_u0, xv, s_u0, b_u0, sum);
                r2.w += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(w_u1, xv, s_u1, b_u1, sum);
            }
            if (bc > 3u) {
                const float sum = ::qs_moeu_detail::CommonMath::q4_load_vec16(x3_row + x_off, xv);
                r3.x += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(w_g0, xv, s_g0, b_g0, sum);
                r3.y += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(w_g1, xv, s_g1, b_g1, sum);
                r3.z += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(w_u0, xv, s_u0, b_u0, sum);
                r3.w += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(w_u1, xv, s_u1, b_u1, sum);
            }
            wg0 += 256u; wg1 += 256u; wu0 += 256u; wu1 += 256u;
            sg0 += 8u;   sg1 += 8u;   su0 += 8u;   su1 += 8u;
            bg0 += 8u;   bg1 += 8u;   bu0 += 8u;   bu1 += 8u;
        }
        res0 = metal::float4(metal::simd_sum(r0.x), metal::simd_sum(r0.y), metal::simd_sum(r0.z), metal::simd_sum(r0.w));
        res1 = (bc > 1u) ? metal::float4(metal::simd_sum(r1.x), metal::simd_sum(r1.y), metal::simd_sum(r1.z), metal::simd_sum(r1.w)) : metal::float4(0.0f);
        res2 = (bc > 2u) ? metal::float4(metal::simd_sum(r2.x), metal::simd_sum(r2.y), metal::simd_sum(r2.z), metal::simd_sum(r2.w)) : metal::float4(0.0f);
        res3 = (bc > 3u) ? metal::float4(metal::simd_sum(r3.x), metal::simd_sum(r3.y), metal::simd_sum(r3.z), metal::simd_sum(r3.w)) : metal::float4(0.0f);
    }

    // ── oQ4e Q8-G128 S1 shared 1..4-token weight-reusing 2-row gate+up (0-ULP == M=1) ──
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void oq4e_s1_shared_batch4(
        QS_CONST_REF(Bindings) b,
        uint col0,
        uint k_dim,
        const device bfloat* x0_row,
        const device bfloat* x1_row,
        const device bfloat* x2_row,
        const device bfloat* x3_row,
        uint bc,
        uint lane,
        thread metal::float4& res0,
        thread metal::float4& res1,
        thread metal::float4& res2,
        thread metal::float4& res3
    ) {
        const size_t w_stride = size_t(k_dim);
        const size_t g_stride = size_t(k_dim >> 7u);
        const uint lane_w = lane << 3u;
        const uint lane_g = lane >> 4u;
        const uint lane_x = lane << 3u;

        const device uint8_t* wg0 = reinterpret_cast<const device uint8_t*>(b.qs__op_sg_w_q) + size_t(col0) * w_stride + lane_w;
        const device uint8_t* wg1 = wg0 + w_stride;
        const device uint8_t* wu0 = reinterpret_cast<const device uint8_t*>(b.qs__op_su_w_q) + size_t(col0) * w_stride + lane_w;
        const device uint8_t* wu1 = wu0 + w_stride;
        const device bfloat* sg0 = reinterpret_cast<const device bfloat*>(b.qs__op_sg_w_scales) + size_t(col0) * g_stride + lane_g;
        const device bfloat* sg1 = sg0 + g_stride;
        const device bfloat* su0 = reinterpret_cast<const device bfloat*>(b.qs__op_su_w_scales) + size_t(col0) * g_stride + lane_g;
        const device bfloat* su1 = su0 + g_stride;
        const device bfloat* bg0 = reinterpret_cast<const device bfloat*>(b.qs__op_sg_w_biases) + size_t(col0) * g_stride + lane_g;
        const device bfloat* bg1 = bg0 + g_stride;
        const device bfloat* bu0 = reinterpret_cast<const device bfloat*>(b.qs__op_su_w_biases) + size_t(col0) * g_stride + lane_g;
        const device bfloat* bu1 = bu0 + g_stride;

        metal::float4 r0 = metal::float4(0.0f);
        metal::float4 r1 = metal::float4(0.0f);
        metal::float4 r2 = metal::float4(0.0f);
        metal::float4 r3 = metal::float4(0.0f);

        for (uint k = 0u; k < k_dim; k += 256u) {
            const uint2 w_g0 = *reinterpret_cast<const device uint2*>(wg0);
            const uint2 w_g1 = *reinterpret_cast<const device uint2*>(wg1);
            const uint2 w_u0 = *reinterpret_cast<const device uint2*>(wu0);
            const uint2 w_u1 = *reinterpret_cast<const device uint2*>(wu1);
            const float s_g0 = float(sg0[0]), b_g0 = float(bg0[0]);
            const float s_g1 = float(sg1[0]), b_g1 = float(bg1[0]);
            const float s_u0 = float(su0[0]), b_u0 = float(bu0[0]);
            const float s_u1 = float(su1[0]), b_u1 = float(bu1[0]);

            const uint x_off = k + lane_x;
            ::qs_moeu_detail::CommonMath::AffineQmvVec xv;
            {
                const float sum = ::qs_moeu_detail::CommonMath::q8_load_vec8(x0_row + x_off, xv);
                r0.x += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(w_g0, xv, s_g0, b_g0, sum);
                r0.y += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(w_g1, xv, s_g1, b_g1, sum);
                r0.z += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(w_u0, xv, s_u0, b_u0, sum);
                r0.w += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(w_u1, xv, s_u1, b_u1, sum);
            }
            if (bc > 1u) {
                const float sum = ::qs_moeu_detail::CommonMath::q8_load_vec8(x1_row + x_off, xv);
                r1.x += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(w_g0, xv, s_g0, b_g0, sum);
                r1.y += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(w_g1, xv, s_g1, b_g1, sum);
                r1.z += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(w_u0, xv, s_u0, b_u0, sum);
                r1.w += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(w_u1, xv, s_u1, b_u1, sum);
            }
            if (bc > 2u) {
                const float sum = ::qs_moeu_detail::CommonMath::q8_load_vec8(x2_row + x_off, xv);
                r2.x += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(w_g0, xv, s_g0, b_g0, sum);
                r2.y += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(w_g1, xv, s_g1, b_g1, sum);
                r2.z += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(w_u0, xv, s_u0, b_u0, sum);
                r2.w += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(w_u1, xv, s_u1, b_u1, sum);
            }
            if (bc > 3u) {
                const float sum = ::qs_moeu_detail::CommonMath::q8_load_vec8(x3_row + x_off, xv);
                r3.x += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(w_g0, xv, s_g0, b_g0, sum);
                r3.y += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(w_g1, xv, s_g1, b_g1, sum);
                r3.z += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(w_u0, xv, s_u0, b_u0, sum);
                r3.w += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(w_u1, xv, s_u1, b_u1, sum);
            }
            wg0 += 256u; wg1 += 256u; wu0 += 256u; wu1 += 256u;
            sg0 += 2u;   sg1 += 2u;   su0 += 2u;   su1 += 2u;
            bg0 += 2u;   bg1 += 2u;   bu0 += 2u;   bu1 += 2u;
        }
        res0 = metal::float4(metal::simd_sum(r0.x), metal::simd_sum(r0.y), metal::simd_sum(r0.z), metal::simd_sum(r0.w));
        res1 = (bc > 1u) ? metal::float4(metal::simd_sum(r1.x), metal::simd_sum(r1.y), metal::simd_sum(r1.z), metal::simd_sum(r1.w)) : metal::float4(0.0f);
        res2 = (bc > 2u) ? metal::float4(metal::simd_sum(r2.x), metal::simd_sum(r2.y), metal::simd_sum(r2.z), metal::simd_sum(r2.w)) : metal::float4(0.0f);
        res3 = (bc > 3u) ? metal::float4(metal::simd_sum(r3.x), metal::simd_sum(r3.y), metal::simd_sum(r3.z), metal::simd_sum(r3.w)) : metal::float4(0.0f);
    }

    // ── oQ4e Q4-G64 S2 2..4-pair weight-reusing 2-row down (0-ULP == M=1) ──
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void oq4e_s2_routed_batch4(
        QS_CONST_REF(Bindings) b,
        uint exp_id,
        uint out_row,
        uint h_dim,
        uint inter,
        const device bfloat* a0,
        const device bfloat* a1,
        const device bfloat* a2,
        const device bfloat* a3,
        uint bc,
        uint lane,
        thread metal::float2& res0,
        thread metal::float2& res1,
        thread metal::float2& res2,
        thread metal::float2& res3
    ) {
        const size_t w_stride = size_t(inter >> 1u);
        const size_t g_stride = size_t(inter >> 6u);
        const size_t row0 = size_t(exp_id) * size_t(h_dim) + size_t(out_row);
        const uint lane_w = lane << 3u;
        const uint lane_g = lane >> 2u;
        const uint lane_x = lane << 4u;

        const device uint8_t* w0 = reinterpret_cast<const device uint8_t*>(b.qs__op_w_q) + row0 * w_stride + lane_w;
        const device uint8_t* w1 = w0 + w_stride;
        const device bfloat* s0 = reinterpret_cast<const device bfloat*>(b.qs__op_w_scales) + row0 * g_stride + lane_g;
        const device bfloat* s1 = s0 + g_stride;
        const device bfloat* b0 = reinterpret_cast<const device bfloat*>(b.qs__op_w_biases) + row0 * g_stride + lane_g;
        const device bfloat* b1 = b0 + g_stride;

        metal::float2 r0 = metal::float2(0.0f);
        metal::float2 r1 = metal::float2(0.0f);
        metal::float2 r2 = metal::float2(0.0f);
        metal::float2 r3 = metal::float2(0.0f);

        for (uint k = 0u; k < inter; k += 512u) {
            const uint2 ww0 = *reinterpret_cast<const device uint2*>(w0);
            const uint2 ww1 = *reinterpret_cast<const device uint2*>(w1);
            const float sc0 = float(s0[0]), bi0 = float(b0[0]);
            const float sc1 = float(s1[0]), bi1 = float(b1[0]);
            const uint x_off = k + lane_x;
            ::qs_moeu_detail::CommonMath::AffineQmvVec xv;
            {
                const float sum = ::qs_moeu_detail::CommonMath::q4_load_vec16(a0 + x_off, xv);
                r0.x += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(ww0, xv, sc0, bi0, sum);
                r0.y += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(ww1, xv, sc1, bi1, sum);
            }
            if (bc > 1u) {
                const float sum = ::qs_moeu_detail::CommonMath::q4_load_vec16(a1 + x_off, xv);
                r1.x += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(ww0, xv, sc0, bi0, sum);
                r1.y += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(ww1, xv, sc1, bi1, sum);
            }
            if (bc > 2u) {
                const float sum = ::qs_moeu_detail::CommonMath::q4_load_vec16(a2 + x_off, xv);
                r2.x += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(ww0, xv, sc0, bi0, sum);
                r2.y += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(ww1, xv, sc1, bi1, sum);
            }
            if (bc > 3u) {
                const float sum = ::qs_moeu_detail::CommonMath::q4_load_vec16(a3 + x_off, xv);
                r3.x += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(ww0, xv, sc0, bi0, sum);
                r3.y += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(ww1, xv, sc1, bi1, sum);
            }
            w0 += 256u; w1 += 256u;
            s0 += 8u;   s1 += 8u;
            b0 += 8u;   b1 += 8u;
        }
        res0 = metal::float2(metal::simd_sum(r0.x), metal::simd_sum(r0.y));
        res1 = (bc > 1u) ? metal::float2(metal::simd_sum(r1.x), metal::simd_sum(r1.y)) : metal::float2(0.0f);
        res2 = (bc > 2u) ? metal::float2(metal::simd_sum(r2.x), metal::simd_sum(r2.y)) : metal::float2(0.0f);
        res3 = (bc > 3u) ? metal::float2(metal::simd_sum(r3.x), metal::simd_sum(r3.y)) : metal::float2(0.0f);
    }

    // ── oQ4e Q8-G128 S2 shared 1..4-token weight-reusing per-lane partial (0-ULP == M=1) ──
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void oq4e_s2_shared_range_batch4(
        QS_CONST_REF(Bindings) b,
        uint out_row,
        uint ns,
        uint k_start,
        uint k_end,
        const device bfloat* a0,
        const device bfloat* a1,
        const device bfloat* a2,
        const device bfloat* a3,
        uint bc,
        uint lane,
        thread metal::float2& r0,
        thread metal::float2& r1,
        thread metal::float2& r2,
        thread metal::float2& r3
    ) {
        const size_t w_stride = size_t(ns);
        const size_t g_stride = size_t(ns >> 7u);
        const uint lane_w = lane << 3u;
        const uint lane_g = lane >> 4u;
        const uint lane_x = lane << 3u;

        const device uint8_t* w0 = reinterpret_cast<const device uint8_t*>(b.qs__op_sd_w_q) + size_t(out_row) * w_stride + k_start + lane_w;
        const device uint8_t* w1 = w0 + w_stride;
        const device bfloat* s0 = reinterpret_cast<const device bfloat*>(b.qs__op_sd_w_scales) + size_t(out_row) * g_stride + (k_start >> 7u) + lane_g;
        const device bfloat* s1 = s0 + g_stride;
        const device bfloat* b0 = reinterpret_cast<const device bfloat*>(b.qs__op_sd_w_biases) + size_t(out_row) * g_stride + (k_start >> 7u) + lane_g;
        const device bfloat* b1 = b0 + g_stride;

        r0 = metal::float2(0.0f);
        r1 = metal::float2(0.0f);
        r2 = metal::float2(0.0f);
        r3 = metal::float2(0.0f);

        for (uint k = k_start; k < k_end; k += 256u) {
            const uint2 ww0 = *reinterpret_cast<const device uint2*>(w0);
            const uint2 ww1 = *reinterpret_cast<const device uint2*>(w1);
            const float sc0 = float(s0[0]), bi0 = float(b0[0]);
            const float sc1 = float(s1[0]), bi1 = float(b1[0]);
            const uint x_off = k + lane_x;
            ::qs_moeu_detail::CommonMath::AffineQmvVec xv;
            {
                const float sum = ::qs_moeu_detail::CommonMath::q8_load_vec8(a0 + x_off, xv);
                r0.x += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(ww0, xv, sc0, bi0, sum);
                r0.y += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(ww1, xv, sc1, bi1, sum);
            }
            if (bc > 1u) {
                const float sum = ::qs_moeu_detail::CommonMath::q8_load_vec8(a1 + x_off, xv);
                r1.x += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(ww0, xv, sc0, bi0, sum);
                r1.y += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(ww1, xv, sc1, bi1, sum);
            }
            if (bc > 2u) {
                const float sum = ::qs_moeu_detail::CommonMath::q8_load_vec8(a2 + x_off, xv);
                r2.x += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(ww0, xv, sc0, bi0, sum);
                r2.y += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(ww1, xv, sc1, bi1, sum);
            }
            if (bc > 3u) {
                const float sum = ::qs_moeu_detail::CommonMath::q8_load_vec8(a3 + x_off, xv);
                r3.x += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(ww0, xv, sc0, bi0, sum);
                r3.y += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(ww1, xv, sc1, bi1, sum);
            }
            w0 += 256u; w1 += 256u;
            s0 += 2u;   s1 += 2u;
            b0 += 2u;   b1 += 2u;
        }
    }

    static QS_DEVICE QS_FORCEINLINE float hint8_s2_dot_nb2(
        const device bfloat* act_row,
        uint lane_k,
        uint4 w00, uint4 w01, float s0,
        uint4 w10, uint4 w11, float s1,
        uint nb
    ) {
        metal::float4 x0, x1, x2, x3;
        ::qs_moeu_detail::CommonMath::load_x16_bf16(act_row + lane_k, x0, x1, x2, x3);
        const float d00 = ::qs_moeu_detail::CommonMath::dot16_i8_u4(w00, x0, x1, x2, x3);
        ::qs_moeu_detail::CommonMath::load_x16_bf16(act_row + lane_k + 16u, x0, x1, x2, x3);
        const float d01 = ::qs_moeu_detail::CommonMath::dot16_i8_u4(w01, x0, x1, x2, x3);
        float acc = metal::fma(d00 + d01, s0, 0.0f);
        if (nb > 1u) {
            const uint k1 = 256u + lane_k;
            ::qs_moeu_detail::CommonMath::load_x16_bf16(act_row + k1, x0, x1, x2, x3);
            const float d10 = ::qs_moeu_detail::CommonMath::dot16_i8_u4(w10, x0, x1, x2, x3);
            ::qs_moeu_detail::CommonMath::load_x16_bf16(act_row + k1 + 16u, x0, x1, x2, x3);
            const float d11 = ::qs_moeu_detail::CommonMath::dot16_i8_u4(w11, x0, x1, x2, x3);
            acc = metal::fma(d10 + d11, s1, acc);
        }
        return acc;
    }
#endif
};

} // namespace qs_moeu_verify_detail

namespace qs_cores {

// =============================================================================
// Core 3: 100% Quant-Agnostic Verify Route Pack (`M = 2..8`, P <= 64, 1 TG)
// =============================================================================
// Grid: `(1, 1, 1)`, TG: `(128, 1, 1)`, SMEM: `768 B` (`3 * 64 * 4 B`).
// Outputs:
//   - `u_exp[64]`   : sorted ascending unique active expert IDs `[0 .. n_uniq)`
//   - `u_off[65]`   : CSR offsets into `u_pairs` (`u_off[0] = 0`, `u_off[n_uniq] = P`)
//   - `u_pairs[64]` : packed original pair index `pair = (tok << 3) | slot`
//   - `u_meta[4]`   : `{ n_uniq, P, m_rows, 0 }`
struct MoeVerifyRoutePackCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 768u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        (void)qs_tgid3;
        constexpr uint TOPK = 8u;
        const uint m_rows = p.qs__op_m_rows;
        const uint n_pairs = m_rows << 3u; // M * 8 <= 64
        const uint tid = (QS_HW_WARP_ID() << 5u) + QS_HW_LANE_ID();

        threadgroup uint* val_tg = reinterpret_cast<threadgroup uint*>(smem);
        threadgroup uint* sorted_exp_tg = val_tg + 64u;
        threadgroup uint* sorted_pair_tg = sorted_exp_tg + 64u;

        if (tid < n_pairs) {
            val_tg[tid] = b.qs__op_inds[tid];
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (tid < n_pairs) {
            const uint key = val_tg[tid];
            uint rank = 0u;
            for (uint j = 0u; j < n_pairs; ++j) {
                const uint other = val_tg[j];
                rank += uint(other < key || (other == key && j < tid));
            }
            sorted_exp_tg[rank] = key;
            sorted_pair_tg[rank] = tid;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (tid < n_pairs) {
            b.qs__op_u_pairs[tid] = sorted_pair_tg[tid];
        }
        if (tid == 0u) {
            uint n_uniq = 0u;
            for (uint i = 0u; i < n_pairs; ++i) {
                const uint ex = sorted_exp_tg[i];
                if (i == 0u || ex != sorted_exp_tg[i - 1u]) {
                    b.qs__op_u_exp[n_uniq] = ex;
                    b.qs__op_u_off[n_uniq] = i;
                    n_uniq += 1u;
                }
            }
            b.qs__op_u_off[n_uniq] = n_pairs;
            b.qs__op_u_meta[0] = n_uniq;
            b.qs__op_u_meta[1] = n_pairs;
            b.qs__op_u_meta[2] = m_rows;
            b.qs__op_u_meta[3] = TOPK;
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

// =============================================================================
// Core 4: Unified MoE Verify Stage-1 + Expert Dedup + Shared Row Reuse (`M = 2..8`)
// =============================================================================
// ZERO SMEM (`0 B`), ZERO barriers for ALL 3 packs:
//   - HINT4L: `TG = (32, 2, 1)` (2 cols/TG), `grid = (ceilDiv(max(INTER, NS), 2), M * 8 + 1, 1)`
//   - HINT8 : `TG = (32, 2, 1)` (8 cols/TG), `grid = (ceilDiv(max(INTER, NS), 8), M * 8 + 1, 1)`
//   - oQ4e  : `TG = (32, 4, 1)` (8 cols/TG), `grid = (ceilDiv(max(INTER, NS), 8), M * 8 + 1, 1)`
//   - `blockIdx.y == 0` : Shared expert strip (reads `W_sgu` ONCE per 4-token batch)
//   - `blockIdx.y >= 1` : Unique expert `ue = blockIdx.y - 1` (exits immediately if `ue >= n_uniq`;
//                         reads `W_gu[u_exp[ue]]` ONCE per 4-pair colliding batch)
struct MoeUnifiedVerifyS1Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 0u;
    }

    template <typename Binding>
    static constexpr ::qs_hooks::QsReductionOrder multirow_routed_order() {
        return qs_moeu_in_unwrap<typename Binding::in_t>::routed_t::kReductionOrder;
    }

    template <typename Binding>
    static constexpr ::qs_hooks::QsReductionOrder multirow_shared_order() {
        return qs_moeu_in_unwrap<typename Binding::in_t>::shared_t::kReductionOrder;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        #pragma clang fp reassociate(off)
        typedef typename qs_moeu_in_unwrap<typename Binding::in_t>::routed_t RoutedDecoder;
        typedef typename qs_moeu_in_unwrap<typename Binding::in_t>::shared_t SharedDecoder;
        typedef typename qs_moeu_store_unwrap<typename Binding::store_t>::mid_t MidEpilogue;

        static_assert(
            SharedDecoder::kPack == RoutedDecoder::kPack,
            "Verify S1 RoutedDecoder and SharedDecoder must belong to the same pack"
        );
        // Rule 1 as compile-time code via Slice 1's single-owner `QsAssertRowInvariantOrder`.
        static_assert(
            ::qs_hooks::QsAssertRowInvariantOrder<
                MoeUnifiedDecodeS1Core::m1_routed_order<Binding>(),
                multirow_routed_order<Binding>()
            >::value,
            "Rule 1 violation: Verify S1 routed reduction order must equal M=1 Decode S1"
        );
        static_assert(
            ::qs_hooks::QsAssertRowInvariantOrder<
                MoeUnifiedDecodeS1Core::m1_shared_order<Binding>(),
                multirow_shared_order<Binding>()
            >::value,
            "Rule 1 violation: Verify S1 shared reduction order must equal M=1 Decode S1"
        );
        QS_ASSERT_ROW_INVARIANT_ORDER(RoutedDecoder, RoutedDecoder);
        QS_ASSERT_ROW_INVARIANT_ORDER(SharedDecoder, SharedDecoder);

        const uint m_rows = p.qs__op_m_rows;
        const uint k_dim = tnx_fc_moeu_s1_k;
        const uint inter = tnx_fc_moeu_s1_inter;
        const uint ns = tnx_fc_moeu_s1_ns;
        const uint e_dim = tnx_fc_moeu_s1_e;

        const uint tile_x = QS_BLOCK_IDX_X();
        const uint strip = QS_BLOCK_IDX_Y();
        const uint sgid = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const bool is_shared = (strip == 0u);

        uint exp_id = 0u;
        uint p_lo = 0u;
        uint p_hi = m_rows;
        if (!is_shared) {
            const uint ue = strip - 1u;
            if (ue >= b.qs__op_u_meta[0]) return;
            exp_id = b.qs__op_u_exp[ue];
            p_lo = b.qs__op_u_off[ue];
            p_hi = b.qs__op_u_off[ue + 1u];
        }

        const device bfloat* x_in = reinterpret_cast<const device bfloat*>(b.qs__op_x_in);
        const size_t shared_act_base = size_t(m_rows << 3u) * size_t(inter);
        const uint dim_lim = is_shared ? ns : inter;
        const bool valid_exp = is_shared || (exp_id < e_dim);

        if constexpr (MidEpilogue::kNeedsRot) {
            device float* sw_out = reinterpret_cast<device float*>(b.qs__op_sw_out);

            if constexpr (RoutedDecoder::kPack == ::qs_moeu_detail::kPackHint8) {
                // HINT8: TG = (32, 2, 1), 8 lanes/col -> 4 cols/SG = 8 cols/TG (`1,088 TGs` at M=2).
                const uint row_in_sg = lane >> 3u;
                const uint lane_in_row = lane & 7u;
                const uint col = (tile_x << 3u) + (sgid << 2u) + row_in_sg;
                if (col >= dim_lim) return;

                const uint nb = k_dim >> 8u;
                const uint n_tot = dim_lim << 1u;
                const device int8_t* w_base = is_shared
                    ? reinterpret_cast<const device int8_t*>(b.qs__op_w_sgu)
                    : reinterpret_cast<const device int8_t*>(b.qs__op_w_q);
                const device float* s_base = is_shared
                    ? reinterpret_cast<const device float*>(b.qs__op_ws_sgu)
                    : (reinterpret_cast<const device float*>(b.qs__op_w_s) + size_t(exp_id) * size_t(nb) * size_t(n_tot));
                const size_t exp_row_base = is_shared ? 0u : (size_t(exp_id) * size_t(n_tot));
                const device int8_t* wg_row = w_base + (exp_row_base + size_t(col)) * size_t(k_dim);
                const device int8_t* wu_row = wg_row + size_t(dim_lim) * size_t(k_dim);

                for (uint p0 = p_lo; p0 < p_hi; p0 += 8u) {
                    const uint rem = p_hi - p0;
                    const uint bc = (rem < 8u) ? rem : 8u;
                    const uint id0 = is_shared ? (p0 + 0u) : b.qs__op_u_pairs[p0 + 0u];
                    const uint id1 = (bc > 1u) ? (is_shared ? (p0 + 1u) : b.qs__op_u_pairs[p0 + 1u]) : id0;
                    const uint id2 = (bc > 2u) ? (is_shared ? (p0 + 2u) : b.qs__op_u_pairs[p0 + 2u]) : id0;
                    const uint id3 = (bc > 3u) ? (is_shared ? (p0 + 3u) : b.qs__op_u_pairs[p0 + 3u]) : id0;
                    const uint id4 = (bc > 4u) ? (is_shared ? (p0 + 4u) : b.qs__op_u_pairs[p0 + 4u]) : id0;
                    const uint id5 = (bc > 5u) ? (is_shared ? (p0 + 5u) : b.qs__op_u_pairs[p0 + 5u]) : id0;
                    const uint id6 = (bc > 6u) ? (is_shared ? (p0 + 6u) : b.qs__op_u_pairs[p0 + 6u]) : id0;
                    const uint id7 = (bc > 7u) ? (is_shared ? (p0 + 7u) : b.qs__op_u_pairs[p0 + 7u]) : id0;

                    const device bfloat* x0 = x_in + size_t(is_shared ? id0 : (id0 >> 3u)) * size_t(k_dim);
                    const device bfloat* x1 = x_in + size_t(is_shared ? id1 : (id1 >> 3u)) * size_t(k_dim);
                    const device bfloat* x2 = x_in + size_t(is_shared ? id2 : (id2 >> 3u)) * size_t(k_dim);
                    const device bfloat* x3 = x_in + size_t(is_shared ? id3 : (id3 >> 3u)) * size_t(k_dim);
                    const device bfloat* x4 = x_in + size_t(is_shared ? id4 : (id4 >> 3u)) * size_t(k_dim);
                    const device bfloat* x5 = x_in + size_t(is_shared ? id5 : (id5 >> 3u)) * size_t(k_dim);
                    const device bfloat* x6 = x_in + size_t(is_shared ? id6 : (id6 >> 3u)) * size_t(k_dim);
                    const device bfloat* x7 = x_in + size_t(is_shared ? id7 : (id7 >> 3u)) * size_t(k_dim);

                    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
                    float g2 = 0.0f, u2 = 0.0f, g3 = 0.0f, u3 = 0.0f;
                    float g4 = 0.0f, u4 = 0.0f, g5 = 0.0f, u5 = 0.0f;
                    float g6 = 0.0f, u6 = 0.0f, g7 = 0.0f, u7 = 0.0f;
                    if (valid_exp) {
                        if (!is_shared && bc == 1u) {
                            RoutedDecoder::s1_gate_up_1tok(b, exp_id, col, inter, k_dim, x0, lane_in_row, g0, u0);
                        } else {
                            ::qs_moeu_verify_detail::BatchHelpers::hint8_s1_batch8(
                                wg_row, wu_row, s_base + size_t(col), s_base + size_t(dim_lim + col),
                                n_tot, k_dim, x0, x1, x2, x3, x4, x5, x6, x7, bc, lane_in_row,
                                g0, u0, g1, u1, g2, u2, g3, u3, g4, u4, g5, u5, g6, u6, g7, u7
                            );
                        }
                    }
                    if (lane_in_row == 0u) {
                        const auto store_sw = [&](uint my_id, float gv, float uv) __attribute__((always_inline)) {
                            const size_t dst_off = is_shared
                                ? (shared_act_base + size_t(my_id) * size_t(ns) + size_t(col))
                                : (size_t(my_id) * size_t(inter) + size_t(col));
                            sw_out[dst_off] = valid_exp ? ::qs_moeu_detail::CommonMath::swiglu_f32_hint(gv, uv) : 0.0f;
                        };
                        store_sw(id0, g0, u0);
                        if (bc > 1u) store_sw(id1, g1, u1);
                        if (bc > 2u) store_sw(id2, g2, u2);
                        if (bc > 3u) store_sw(id3, g3, u3);
                        if (bc > 4u) store_sw(id4, g4, u4);
                        if (bc > 5u) store_sw(id5, g5, u5);
                        if (bc > 6u) store_sw(id6, g6, u6);
                        if (bc > 7u) store_sw(id7, g7, u7);
                    }
                }
            } else {
                // HINT4L: TG = (32, 2, 1), 32 lanes/col -> 1 `(gate, up)` pair/SG = 2 cols/TG (`4,352 TGs` at M=2).
                const uint col = (tile_x << 1u) + sgid;
                if (col >= dim_lim) return;

                const uint nb = k_dim >> 8u;
                const uint k_half = k_dim >> 1u;
                const uint n_tot = dim_lim << 1u;

                for (uint p0 = p_lo; p0 < p_hi; p0 += 8u) {
                    const uint rem = p_hi - p0;
                    const uint bc = (rem < 8u) ? rem : 8u;
                    const uint id0 = is_shared ? (p0 + 0u) : b.qs__op_u_pairs[p0 + 0u];
                    const uint id1 = (bc > 1u) ? (is_shared ? (p0 + 1u) : b.qs__op_u_pairs[p0 + 1u]) : id0;
                    const uint id2 = (bc > 2u) ? (is_shared ? (p0 + 2u) : b.qs__op_u_pairs[p0 + 2u]) : id0;
                    const uint id3 = (bc > 3u) ? (is_shared ? (p0 + 3u) : b.qs__op_u_pairs[p0 + 3u]) : id0;
                    const uint id4 = (bc > 4u) ? (is_shared ? (p0 + 4u) : b.qs__op_u_pairs[p0 + 4u]) : id0;
                    const uint id5 = (bc > 5u) ? (is_shared ? (p0 + 5u) : b.qs__op_u_pairs[p0 + 5u]) : id0;
                    const uint id6 = (bc > 6u) ? (is_shared ? (p0 + 6u) : b.qs__op_u_pairs[p0 + 6u]) : id0;
                    const uint id7 = (bc > 7u) ? (is_shared ? (p0 + 7u) : b.qs__op_u_pairs[p0 + 7u]) : id0;

                    const device bfloat* x0 = x_in + size_t(is_shared ? id0 : (id0 >> 3u)) * size_t(k_dim);
                    const device bfloat* x1 = x_in + size_t(is_shared ? id1 : (id1 >> 3u)) * size_t(k_dim);
                    const device bfloat* x2 = x_in + size_t(is_shared ? id2 : (id2 >> 3u)) * size_t(k_dim);
                    const device bfloat* x3 = x_in + size_t(is_shared ? id3 : (id3 >> 3u)) * size_t(k_dim);
                    const device bfloat* x4 = x_in + size_t(is_shared ? id4 : (id4 >> 3u)) * size_t(k_dim);
                    const device bfloat* x5 = x_in + size_t(is_shared ? id5 : (id5 >> 3u)) * size_t(k_dim);
                    const device bfloat* x6 = x_in + size_t(is_shared ? id6 : (id6 >> 3u)) * size_t(k_dim);
                    const device bfloat* x7 = x_in + size_t(is_shared ? id7 : (id7 >> 3u)) * size_t(k_dim);

                    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
                    float g2 = 0.0f, u2 = 0.0f, g3 = 0.0f, u3 = 0.0f;
                    float g4 = 0.0f, u4 = 0.0f, g5 = 0.0f, u5 = 0.0f;
                    float g6 = 0.0f, u6 = 0.0f, g7 = 0.0f, u7 = 0.0f;
                    if (valid_exp) {
                        if (is_shared) {
                            const device int8_t* wg_row = reinterpret_cast<const device int8_t*>(b.qs__op_w_sgu) + size_t(col) * size_t(k_dim);
                            const device int8_t* wu_row = wg_row + size_t(ns) * size_t(k_dim);
                            ::qs_moeu_verify_detail::BatchHelpers::hint4l_s1_shared_batch8(
                                wg_row, wu_row, reinterpret_cast<const device float*>(b.qs__op_ws_sgu),
                                col, ns, k_dim, x0, x1, x2, x3, x4, x5, x6, x7, bc, lane,
                                g0, u0, g1, u1, g2, u2, g3, u3, g4, u4, g5, u5, g6, u6, g7, u7
                            );
                        } else if (bc == 1u) {
                            RoutedDecoder::s1_gate_up_1tok(b, exp_id, col, inter, k_dim, x0, lane, g0, u0);
                        } else {
                            const size_t row_g = size_t(exp_id) * size_t(n_tot) + size_t(col);
                            const size_t row_u = row_g + size_t(inter);
                            const device uchar* wg_row = reinterpret_cast<const device uchar*>(b.qs__op_w_q) + row_g * size_t(k_half);
                            const device uchar* wu_row = reinterpret_cast<const device uchar*>(b.qs__op_w_q) + row_u * size_t(k_half);
                            const device ulong* msg = reinterpret_cast<const device ulong*>(b.qs__op_w_ms) + row_g * size_t(nb);
                            const device ulong* msu = reinterpret_cast<const device ulong*>(b.qs__op_w_ms) + row_u * size_t(nb);
                            const device float* wsg = reinterpret_cast<const device float*>(b.qs__op_w_s) + row_g * size_t(nb);
                            const device float* wsu = reinterpret_cast<const device float*>(b.qs__op_w_s) + row_u * size_t(nb);
                            ::qs_moeu_verify_detail::BatchHelpers::hint4l_s1_routed_batch8(
                                wg_row, wu_row, msg, msu, wsg, wsu, k_dim,
                                x0, x1, x2, x3, x4, x5, x6, x7, bc, lane,
                                g0, u0, g1, u1, g2, u2, g3, u3, g4, u4, g5, u5, g6, u6, g7, u7
                            );
                        }
                    }
                    if (lane == 0u) {
                        const auto store_sw = [&](uint my_id, float gv, float uv) __attribute__((always_inline)) {
                            const size_t dst_off = is_shared
                                ? (shared_act_base + size_t(my_id) * size_t(ns) + size_t(col))
                                : (size_t(my_id) * size_t(inter) + size_t(col));
                            sw_out[dst_off] = valid_exp ? ::qs_moeu_detail::CommonMath::swiglu_f32_hint(gv, uv) : 0.0f;
                        };
                        store_sw(id0, g0, u0);
                        if (bc > 1u) store_sw(id1, g1, u1);
                        if (bc > 2u) store_sw(id2, g2, u2);
                        if (bc > 3u) store_sw(id3, g3, u3);
                        if (bc > 4u) store_sw(id4, g4, u4);
                        if (bc > 5u) store_sw(id5, g5, u5);
                        if (bc > 6u) store_sw(id6, g6, u6);
                        if (bc > 7u) store_sw(id7, g7, u7);
                    }
                }
            }
        } else {
            // oQ4e (`Bf16IdentityEpilogue`): `TG = (32, 2, 1)` (2 SGs x 2 cols/SG = 4 cols/TG), 0 B SMEM, 0 barriers,
            // with folded `shared_expert_gate` (`[1, K]` Q8-G64 reading `g_w` ONCE across all M tokens!).
            device bfloat* act_out = reinterpret_cast<device bfloat*>(b.qs__op_act_out);
            const uint max_n = (inter > ns) ? inter : ns;
            const uint n_col_tiles = (max_n + 3u) >> 2u;
            if (tile_x == n_col_tiles) {
                if (is_shared && sgid == 0u) {
                    ::qs_moeu_verify_detail::BatchHelpers::oq4e_s1_gate_q8g64_batch8(
                        b, k_dim, x_in, m_rows, lane, reinterpret_cast<device bfloat*>(b.qs__op_gate_out)
                    );
                }
                return;
            }
            const uint col0 = (tile_x << 2u) + (sgid << 1u);
            if (col0 >= dim_lim) return;

            for (uint p0 = p_lo; p0 < p_hi; p0 += 4u) {
                const uint rem = p_hi - p0;
                const uint bc = (rem < 4u) ? rem : 4u;
                const uint id0 = is_shared ? (p0 + 0u) : b.qs__op_u_pairs[p0 + 0u];
                const uint id1 = (bc > 1u) ? (is_shared ? (p0 + 1u) : b.qs__op_u_pairs[p0 + 1u]) : id0;
                const uint id2 = (bc > 2u) ? (is_shared ? (p0 + 2u) : b.qs__op_u_pairs[p0 + 2u]) : id0;
                const uint id3 = (bc > 3u) ? (is_shared ? (p0 + 3u) : b.qs__op_u_pairs[p0 + 3u]) : id0;

                const uint t0 = is_shared ? id0 : (id0 >> 3u);
                const uint t1 = is_shared ? id1 : (id1 >> 3u);
                const uint t2 = is_shared ? id2 : (id2 >> 3u);
                const uint t3 = is_shared ? id3 : (id3 >> 3u);

                const device bfloat* x0 = x_in + size_t(t0) * size_t(k_dim);
                const device bfloat* x1 = x_in + size_t(t1) * size_t(k_dim);
                const device bfloat* x2 = x_in + size_t(t2) * size_t(k_dim);
                const device bfloat* x3 = x_in + size_t(t3) * size_t(k_dim);

                metal::float4 r0 = metal::float4(0.0f);
                metal::float4 r1 = metal::float4(0.0f);
                metal::float4 r2 = metal::float4(0.0f);
                metal::float4 r3 = metal::float4(0.0f);

                if (valid_exp) {
                    if (is_shared) {
                        ::qs_moeu_verify_detail::BatchHelpers::oq4e_s1_shared_batch4(
                            b, col0, k_dim, x0, x1, x2, x3, bc, lane, r0, r1, r2, r3
                        );
                    } else if (bc == 1u) {
                        r0 = RoutedDecoder::s1_gate_up_2rows(b, exp_id, col0, inter, k_dim, x0, lane);
                    } else {
                        ::qs_moeu_verify_detail::BatchHelpers::oq4e_s1_routed_batch4(
                            b, exp_id, col0, inter, k_dim, x0, x1, x2, x3, bc, lane, r0, r1, r2, r3
                        );
                    }
                }
                if (lane == 0u) {
                    const auto store_pair = [&](uint my_id, metal::float4 rv) __attribute__((always_inline)) {
                        device bfloat* yp = act_out + (is_shared
                            ? (shared_act_base + size_t(my_id) * size_t(ns) + size_t(col0))
                            : (size_t(my_id) * size_t(inter) + size_t(col0)));
                        yp[0] = valid_exp ? ::qs_moeu_detail::CommonMath::swiglu_bf16_mlx(rv.x, rv.z) : bfloat(0.0f);
                        yp[1] = valid_exp ? ::qs_moeu_detail::CommonMath::swiglu_bf16_mlx(rv.y, rv.w) : bfloat(0.0f);
                    };
                    store_pair(id0, r0);
                    if (bc > 1u) store_pair(id1, r1);
                    if (bc > 2u) store_pair(id2, r2);
                    if (bc > 3u) store_pair(id3, r3);
                }
            }
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

// =============================================================================
// Core 5: Unified MoE Verify Stage-2 Weighted Sum + Expert Dedup (`M = 2..8`)
// =============================================================================
struct MoeUnifiedVerifyS2WsumCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return qs_moeu_in_unwrap<typename Binding::in_t>::routed_t::kVerifyS2SmemBytes;
    }

    template <typename Binding>
    static constexpr ::qs_hooks::QsReductionOrder multirow_routed_order() {
        return qs_moeu_in_unwrap<typename Binding::in_t>::routed_t::kS2ReductionOrder;
    }

    template <typename Binding>
    static constexpr ::qs_hooks::QsReductionOrder multirow_shared_order() {
        return qs_moeu_in_unwrap<typename Binding::in_t>::shared_t::kS2ReductionOrder;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        #pragma clang fp reassociate(off)
        typedef typename qs_moeu_in_unwrap<typename Binding::in_t>::routed_t RoutedDecoder;
        typedef typename qs_moeu_in_unwrap<typename Binding::in_t>::shared_t SharedDecoder;

        static_assert(
            SharedDecoder::kPack == RoutedDecoder::kPack,
            "Verify S1 RoutedDecoder and SharedDecoder must belong to the same pack"
        );
        // Rule 1 as compile-time code via Slice 1's single-owner `QsAssertRowInvariantOrder`.
        static_assert(
            ::qs_hooks::QsAssertRowInvariantOrder<
                MoeUnifiedDecodeS2WsumCore::m1_routed_order<Binding>(),
                multirow_routed_order<Binding>()
            >::value,
            "Rule 1 violation: Verify S2 routed reduction order must equal M=1 Decode S2"
        );
        static_assert(
            ::qs_hooks::QsAssertRowInvariantOrder<
                MoeUnifiedDecodeS2WsumCore::m1_shared_order<Binding>(),
                multirow_shared_order<Binding>()
            >::value,
            "Rule 1 violation: Verify S2 shared reduction order must equal M=1 Decode S2"
        );
        QS_ASSERT_ROW_INVARIANT_ORDER(RoutedDecoder, RoutedDecoder);
        QS_ASSERT_ROW_INVARIANT_ORDER(SharedDecoder, SharedDecoder);

        constexpr uint TOPK = 8u;
        const uint m_rows = p.qs__op_m_rows;
        const uint n_pairs = m_rows << 3u;
        const uint h_dim = tnx_fc_moeu_s2_h;
        const uint inter = tnx_fc_moeu_s2_inter;
        const uint ns = tnx_fc_moeu_s2_ns;
        const uint e_dim = tnx_fc_moeu_s2_e;

        const uint sgid = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = (sgid << 5u) + lane;

        const device bfloat* act_in = reinterpret_cast<const device bfloat*>(b.qs__op_act_in);
        const device bfloat* scores = reinterpret_cast<const device bfloat*>(b.qs__op_scores);
        const device bfloat* gate = reinterpret_cast<const device bfloat*>(b.qs__op_gate);
        device bfloat* out = reinterpret_cast<device bfloat*>(b.qs__op_out);
        const size_t shared_act_base = size_t(n_pairs) * size_t(inter);

        if constexpr (RoutedDecoder::kPack == ::qs_moeu_detail::kPackHint8) {
            // HINT8 Verify S2: TG = 64 (2 SGs x 4 cols = 8 cols/TG -> 256 TGs at H=2048), 2,560 B SMEM.
            // Compact MAX_PARK = 8 4-token-group parked per-lane float dedup + hoisted W_sdn across all M tokens.
            constexpr uint NONE = 0xFFu;
            constexpr uint PARKED = 1u << 24u;
            constexpr uint MAX_PARK = 8u;
            threadgroup uint* pair_tg = reinterpret_cast<threadgroup uint*>(smem);
            threadgroup float* sc_tg = reinterpret_cast<threadgroup float*>(smem + 256u);
            threadgroup float* parked = reinterpret_cast<threadgroup float*>(smem + 512u);

            if (tid < n_pairs) {
                sc_tg[tid] = float(scores[tid]);
            }
            if (tid < 2u) {
                const uint first = tid << 5u;
                if (first < n_pairs) {
                    const uint end = ((first + 32u) < n_pairs) ? (first + 32u) : n_pairs;
                    uint park_cnt = 0u;
                    for (uint i = first; i < end; ++i) {
                        pair_tg[i] = (b.qs__op_inds[i] & 0xFFFFu) | (NONE << 16u);
                    }
                    for (uint i = first + TOPK; i < end; ++i) {
                        if (park_cnt >= MAX_PARK) break;
                        const uint ex = pair_tg[i] & 0xFFFFu;
                        uint head = NONE;
                        for (uint q = first; q < i; ++q) {
                            const uint qe = pair_tg[q];
                            if ((qe & 0xFFFFu) == ex && (qe & PARKED) == 0u) {
                                head = q;
                                break;
                            }
                        }
                        if (head != NONE) {
                            const uint head_e = pair_tg[head];
                            const uint old_next = (head_e >> 16u) & 0xFFu;
                            pair_tg[head] = (head_e & 0xFF00FFFFu) | (i << 16u);
                            pair_tg[i] = (ex & 0xFFFFu) | (old_next << 16u) | PARKED | (park_cnt << 25u);
                            park_cnt += 1u;
                        }
                    }
                }
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            const uint row_in_sg = lane >> 3u;
            const uint lane_in_row = lane & 7u;
            const uint col = (QS_BLOCK_IDX_X() << 3u) + (sgid << 2u) + row_in_sg;
            if (col >= h_dim) return;

            const uint nb = inter >> 8u;
            const uint nb_s = ns >> 8u;
            const uint lane_k = lane_in_row << 5u;

            // Hoist W_sdn ONCE across all M = 2..8 tokens when nb_s <= 2 (served NS = 512 -> nb_s = 2).
            uint4 ws00 = uint4(0u), ws01 = uint4(0u), ws10 = uint4(0u), ws11 = uint4(0u);
            float ss0 = 0.0f, ss1 = 0.0f;
            if (nb_s <= 2u) {
                const device int8_t* w_srow = reinterpret_cast<const device int8_t*>(b.qs__op_w_sdn) + size_t(col) * size_t(ns);
                const device float* s_sbase = reinterpret_cast<const device float*>(b.qs__op_ws_sdn) + size_t(col);
                const device uint4* wp0 = reinterpret_cast<const device uint4*>(w_srow + lane_k);
                ws00 = wp0[0]; ws01 = wp0[1]; ss0 = s_sbase[0];
                if (nb_s > 1u) {
                    const device uint4* wp1 = reinterpret_cast<const device uint4*>(w_srow + 256u + lane_k);
                    ws10 = wp1[0]; ws11 = wp1[1]; ss1 = s_sbase[h_dim];
                }
            }

            const device int8_t* w_base = reinterpret_cast<const device int8_t*>(b.qs__op_w_q);
            const device float* s_base = reinterpret_cast<const device float*>(b.qs__op_w_s);

            for (uint tok = 0u; tok < m_rows; ++tok) {
                const device bfloat* sh_act = act_in + shared_act_base + size_t(tok) * size_t(ns);
                const float sh_tot = (nb_s <= 2u)
                    ? ::qs_moeu_detail::CommonMath::reduce_xor8(
                        ::qs_moeu_verify_detail::BatchHelpers::hint8_s2_dot_nb2(
                            sh_act, lane_k, ws00, ws01, ss0, ws10, ws11, ss1, nb_s
                        ))
                    : SharedDecoder::s2_shared_tot(b, col, h_dim, ns, sh_act, lane_in_row);

                float total = 0.0f;
                for (uint s = 0u; s < TOPK; ++s) {
                    const uint pair = (tok << 3u) + s;
                    const uint entry = pair_tg[pair];
                    float acc = 0.0f;
                    if ((entry & PARKED) != 0u) {
                        const uint pslot = (entry >> 25u) & 0xFu;
                        acc = parked[(pslot << 6u) + tid];
                    } else {
                        const uint ex = entry & 0xFFFFu;
                        if (ex < e_dim) {
                            if (nb <= 2u) {
                                const size_t global_row = size_t(ex) * size_t(h_dim) + size_t(col);
                                const device int8_t* w_row = w_base + global_row * size_t(inter);
                                const device float* sr = s_base + size_t(ex) * size_t(nb) * size_t(h_dim) + size_t(col);
                                const device uint4* wp0 = reinterpret_cast<const device uint4*>(w_row + lane_k);
                                const uint4 w00 = wp0[0], w01 = wp0[1];
                                const float sc0 = sr[0];
                                uint4 w10 = uint4(0u), w11 = uint4(0u);
                                float sc1 = 0.0f;
                                if (nb > 1u) {
                                    const device uint4* wp1 = reinterpret_cast<const device uint4*>(w_row + 256u + lane_k);
                                    w10 = wp1[0]; w11 = wp1[1]; sc1 = sr[h_dim];
                                }
                                acc = ::qs_moeu_verify_detail::BatchHelpers::hint8_s2_dot_nb2(
                                    act_in + size_t(pair) * size_t(inter), lane_k, w00, w01, sc0, w10, w11, sc1, nb
                                );
                                for (uint q = (entry >> 16u) & 0xFFu; q != NONE; ) {
                                    const uint qe = pair_tg[q];
                                    const uint pslot = (qe >> 25u) & 0xFu;
                                    parked[(pslot << 6u) + tid] =
                                        ::qs_moeu_verify_detail::BatchHelpers::hint8_s2_dot_nb2(
                                            act_in + size_t(q) * size_t(inter), lane_k, w00, w01, sc0, w10, w11, sc1, nb
                                        );
                                    q = (qe >> 16u) & 0xFFu;
                                }
                            } else {
                                acc = RoutedDecoder::s2_routed_lane_acc(
                                    b, ex, col, h_dim, inter, act_in + size_t(pair) * size_t(inter), lane_in_row
                                );
                                for (uint q = (entry >> 16u) & 0xFFu; q != NONE; ) {
                                    const uint qe = pair_tg[q];
                                    const uint pslot = (qe >> 25u) & 0xFu;
                                    parked[(pslot << 6u) + tid] = RoutedDecoder::s2_routed_lane_acc(
                                        b, ex, col, h_dim, inter, act_in + size_t(q) * size_t(inter), lane_in_row
                                    );
                                    q = (qe >> 16u) & 0xFFu;
                                }
                            }
                        } else {
                            for (uint q = (entry >> 16u) & 0xFFu; q != NONE; ) {
                                const uint qe = pair_tg[q];
                                const uint pslot = (qe >> 25u) & 0xFu;
                                parked[(pslot << 6u) + tid] = 0.0f;
                                q = (qe >> 16u) & 0xFFu;
                            }
                        }
                    }
                    total = metal::fma(sc_tg[pair], acc, total);
                }
                total = ::qs_moeu_detail::CommonMath::reduce_xor8(total);
                if (lane_in_row == 0u) {
                    const float sg_w = ::qs_moeu_detail::CommonMath::sigmoid_f32(float(gate[tok]));
                    out[size_t(tok) * size_t(h_dim) + size_t(col)] = bfloat(total + sg_w * float(bfloat(sh_tot)));
                }
            }
        } else if constexpr (RoutedDecoder::kPack == ::qs_moeu_detail::kPackHint4l) {
            // HINT4L Verify S2: TG = 128 (4 SGs x 1 col = 4 cols/TG, 32 lanes/col), 5,632 B SMEM (5.5 KiB!).
            // Compact MAX_PARK = 8 4-token-group parked per-lane float dedup (2.5x occupancy vs 13.8 KiB).
            constexpr uint NONE = 0xFFu;
            constexpr uint PARKED = 1u << 24u;
            constexpr uint MAX_PARK = 8u;
            threadgroup float* lut_tg = reinterpret_cast<threadgroup float*>(smem);
            threadgroup uint* pair_tg = reinterpret_cast<threadgroup uint*>(smem + 1024u);
            threadgroup float* sc_tg = reinterpret_cast<threadgroup float*>(smem + 1280u);
            threadgroup float* parked = reinterpret_cast<threadgroup float*>(smem + 1536u);

            lut_tg[tid] = float(::qs_hint4_lut_g16[tid]);
            lut_tg[tid + 128u] = float(::qs_hint4_lut_g16[tid + 128u]);
            if (tid < n_pairs) {
                sc_tg[tid] = float(scores[tid]);
            }
            if (tid < 2u) {
                const uint first = tid << 5u;
                if (first < n_pairs) {
                    const uint end = ((first + 32u) < n_pairs) ? (first + 32u) : n_pairs;
                    uint park_cnt = 0u;
                    for (uint i = first; i < end; ++i) {
                        pair_tg[i] = (b.qs__op_inds[i] & 0xFFFFu) | (NONE << 16u);
                    }
                    for (uint i = first + TOPK; i < end; ++i) {
                        if (park_cnt >= MAX_PARK) break;
                        const uint ex = pair_tg[i] & 0xFFFFu;
                        uint head = NONE;
                        for (uint q = first; q < i; ++q) {
                            const uint qe = pair_tg[q];
                            if ((qe & 0xFFFFu) == ex && (qe & PARKED) == 0u) {
                                head = q;
                                break;
                            }
                        }
                        if (head != NONE) {
                            const uint head_e = pair_tg[head];
                            const uint old_next = (head_e >> 16u) & 0xFFu;
                            pair_tg[head] = (head_e & 0xFF00FFFFu) | (i << 16u);
                            pair_tg[i] = (ex & 0xFFFFu) | (old_next << 16u) | PARKED | (park_cnt << 25u);
                            park_cnt += 1u;
                        }
                    }
                }
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            const uint col = (QS_BLOCK_IDX_X() << 2u) + sgid;
            if (col >= h_dim) return;
            const uint half_sg = lane >> 4u;
            const uint sub = lane & 15u;
            const uint nb = inter >> 8u;
            const uint nb_s = ns >> 8u;
            const uint k0_s = (half_sg << 8u) + (sub << 4u);

            // Hoist W_sdn ONCE across all M = 2..8 tokens when nb_s <= 2 (served NS = 512).
            metal::float4 sw0 = metal::float4(0.0f), sw1 = metal::float4(0.0f);
            metal::float4 sw2 = metal::float4(0.0f), sw3 = metal::float4(0.0f);
            float ws_s = 0.0f;
            if (nb_s <= 2u && half_sg < nb_s) {
                const uint4 wqs = *reinterpret_cast<const device uint4*>(
                    reinterpret_cast<const device int8_t*>(b.qs__op_w_sdn) + size_t(col) * size_t(ns) + k0_s
                );
                sw0 = metal::float4(as_type<char4>(wqs.x));
                sw1 = metal::float4(as_type<char4>(wqs.y));
                sw2 = metal::float4(as_type<char4>(wqs.z));
                sw3 = metal::float4(as_type<char4>(wqs.w));
                ws_s = reinterpret_cast<const device float*>(b.qs__op_ws_sdn)[size_t(half_sg) * size_t(h_dim) + size_t(col)];
            }

            const device uchar* w_base = reinterpret_cast<const device uchar*>(b.qs__op_w_q);
            const device ulong* ms_base = reinterpret_cast<const device ulong*>(b.qs__op_w_ms);
            const device float* ws_base = reinterpret_cast<const device float*>(b.qs__op_w_s);

            for (uint tok = 0u; tok < m_rows; ++tok) {
                const device bfloat* sh_act = act_in + shared_act_base + size_t(tok) * size_t(ns);
                float sh_tot = 0.0f;
                if (nb_s <= 2u) {
                    const float sh_part = (half_sg < nb_s)
                        ? ::qs_moeu_detail::CommonMath::h4_s2_product(sh_act + k0_s, sw0, sw1, sw2, sw3, ws_s)
                        : 0.0f;
                    sh_tot = metal::simd_sum(sh_part);
                } else {
                    sh_tot = SharedDecoder::s2_shared_tot(b, col, h_dim, ns, sh_act, half_sg, sub);
                }

                float tok_acc = 0.0f;
                for (uint t = 0u; t < TOPK; ++t) {
                    const uint pair = (tok << 3u) + t;
                    const uint entry = pair_tg[pair];
                    float expert_acc = 0.0f;
                    if ((entry & PARKED) != 0u) {
                        const uint pslot = (entry >> 25u) & 0xFu;
                        expert_acc = parked[(pslot << 7u) + tid];
                    } else {
                        const uint ex = entry & 0xFFFFu;
                        if (ex < e_dim) {
                            if (nb <= 2u && half_sg < nb) {
                                const size_t row = size_t(ex) * size_t(h_dim) + size_t(col);
                                const device uchar* w_row = w_base + row * size_t(inter >> 1u);
                                const uint2 pw = *reinterpret_cast<const device uint2*>(w_row + (k0_s >> 1u));
                                const ulong m64 = ms_base[row * size_t(nb) + size_t(half_sg)];
                                const float ws = ws_base[row * size_t(nb) + size_t(half_sg)];
                                metal::float4 r0, r1, r2, r3;
                                ::qs_moeu_detail::CommonMath::decode_h4_tg_16(pw, m64, sub, lut_tg, r0, r1, r2, r3);
                                expert_acc = ::qs_moeu_detail::CommonMath::h4_s2_product(
                                    act_in + size_t(pair) * size_t(inter) + k0_s, r0, r1, r2, r3, ws
                                );
                                for (uint q = (entry >> 16u) & 0xFFu; q != NONE; ) {
                                    const uint qe = pair_tg[q];
                                    const uint pslot = (qe >> 25u) & 0xFu;
                                    parked[(pslot << 7u) + tid] =
                                        ::qs_moeu_detail::CommonMath::h4_s2_product(
                                            act_in + size_t(q) * size_t(inter) + k0_s, r0, r1, r2, r3, ws
                                        );
                                    q = (qe >> 16u) & 0xFFu;
                                }
                            } else if (nb > 2u) {
                                expert_acc = RoutedDecoder::s2_routed_lane_acc(
                                    b, ex, col, h_dim, inter, act_in + size_t(pair) * size_t(inter), lut_tg, half_sg, sub
                                );
                                for (uint q = (entry >> 16u) & 0xFFu; q != NONE; ) {
                                    const uint qe = pair_tg[q];
                                    const uint pslot = (qe >> 25u) & 0xFu;
                                    parked[(pslot << 7u) + tid] = RoutedDecoder::s2_routed_lane_acc(
                                        b, ex, col, h_dim, inter, act_in + size_t(q) * size_t(inter), lut_tg, half_sg, sub
                                    );
                                    q = (qe >> 16u) & 0xFFu;
                                }
                            } else {
                                for (uint q = (entry >> 16u) & 0xFFu; q != NONE; ) {
                                    const uint qe = pair_tg[q];
                                    const uint pslot = (qe >> 25u) & 0xFu;
                                    parked[(pslot << 7u) + tid] = 0.0f;
                                    q = (qe >> 16u) & 0xFFu;
                                }
                            }
                        } else {
                            for (uint q = (entry >> 16u) & 0xFFu; q != NONE; ) {
                                const uint qe = pair_tg[q];
                                const uint pslot = (qe >> 25u) & 0xFu;
                                parked[(pslot << 7u) + tid] = 0.0f;
                                q = (qe >> 16u) & 0xFFu;
                            }
                        }
                    }
                    tok_acc = metal::fma(expert_acc, sc_tg[pair], tok_acc);
                }
                const float total = metal::simd_sum(tok_acc);
                if (lane == 0u) {
                    const float sg_w = ::qs_moeu_detail::CommonMath::sigmoid_f32(float(gate[tok]));
                    out[size_t(tok) * size_t(h_dim) + size_t(col)] = bfloat(metal::fma(float(bfloat(sh_tot)), sg_w, total));
                }
            }
        } else {
            // oQ4e Verify S2: TG = 320 (10 SGs: Warps 0..7 dedup unique experts via u_exp/u_off/u_pairs,
            // Warps 8..9 2-warp K-split Q8-G128 shared expert across all M tokens), RPS = 2, 6,400 B SMEM, 1 barrier!
            const uint out_row = QS_BLOCK_IDX_X() << 1u;
            if (out_row >= h_dim) return;

            threadgroup bfloat* part = reinterpret_cast<threadgroup bfloat*>(smem); // [64][2] = 256 B
            threadgroup float* sh_lo = reinterpret_cast<threadgroup float*>(smem + 256u); // [8][2][32] = 2048 B
            threadgroup float* sh_hi0 = sh_lo + 512u; // 2048 B
            threadgroup float* sh_hi1 = sh_hi0 + 512u; // 2048 B

            if (sgid >= TOPK) {
                const bool is_hi = (sgid == TOPK + 1u);
                const uint n_passes = !is_hi ? 1u : ((ns == 512u) ? 1u : ((ns == 1024u) ? 2u : 0u));
                for (uint pass = 0u; pass < n_passes; ++pass) {
                    const uint k0 = !is_hi ? 0u : ((ns == 512u) ? 256u : (512u + (pass << 8u)));
                    const uint k1 = !is_hi ? ((ns == 512u) ? 256u : ((ns == 1024u) ? 512u : ns)) : (k0 + 256u);
                    threadgroup float* dst = !is_hi ? sh_lo : ((pass == 0u) ? sh_hi0 : sh_hi1);

                    for (uint t0 = 0u; t0 < m_rows; t0 += 4u) {
                        const uint rem = m_rows - t0;
                        const uint bc = (rem < 4u) ? rem : 4u;
                        const device bfloat* a0 = act_in + shared_act_base + size_t(t0 + 0u) * size_t(ns);
                        const device bfloat* a1 = (bc > 1u) ? (a0 + size_t(ns)) : a0;
                        const device bfloat* a2 = (bc > 2u) ? (a1 + size_t(ns)) : a0;
                        const device bfloat* a3 = (bc > 3u) ? (a2 + size_t(ns)) : a0;
                        metal::float2 r0, r1, r2, r3;
                        ::qs_moeu_verify_detail::BatchHelpers::oq4e_s2_shared_range_batch4(
                            b, out_row, ns, k0, k1, a0, a1, a2, a3, bc, lane, r0, r1, r2, r3
                        );
                        dst[((t0 + 0u) * 2u + 0u) * 32u + lane] = r0.x;
                        dst[((t0 + 0u) * 2u + 1u) * 32u + lane] = r0.y;
                        if (bc > 1u) {
                            dst[((t0 + 1u) * 2u + 0u) * 32u + lane] = r1.x;
                            dst[((t0 + 1u) * 2u + 1u) * 32u + lane] = r1.y;
                        }
                        if (bc > 2u) {
                            dst[((t0 + 2u) * 2u + 0u) * 32u + lane] = r2.x;
                            dst[((t0 + 2u) * 2u + 1u) * 32u + lane] = r2.y;
                        }
                        if (bc > 3u) {
                            dst[((t0 + 3u) * 2u + 0u) * 32u + lane] = r3.x;
                            dst[((t0 + 3u) * 2u + 1u) * 32u + lane] = r3.y;
                        }
                    }
                }
            } else {
                const uint n_uniq = b.qs__op_u_meta[0];
                for (uint ue = sgid; ue < n_uniq; ue += TOPK) {
                    const uint ex = b.qs__op_u_exp[ue];
                    const uint p_lo = b.qs__op_u_off[ue];
                    const uint p_hi = b.qs__op_u_off[ue + 1u];
                    for (uint p0 = p_lo; p0 < p_hi; p0 += 4u) {
                        const uint rem = p_hi - p0;
                        const uint bc = (rem < 4u) ? rem : 4u;
                        const uint id0 = b.qs__op_u_pairs[p0 + 0u];
                        const uint id1 = (bc > 1u) ? b.qs__op_u_pairs[p0 + 1u] : id0;
                        const uint id2 = (bc > 2u) ? b.qs__op_u_pairs[p0 + 2u] : id0;
                        const uint id3 = (bc > 3u) ? b.qs__op_u_pairs[p0 + 3u] : id0;

                        metal::float2 r0 = metal::float2(0.0f);
                        metal::float2 r1 = metal::float2(0.0f);
                        metal::float2 r2 = metal::float2(0.0f);
                        metal::float2 r3 = metal::float2(0.0f);
                        if (ex < e_dim) {
                            const device bfloat* a0 = act_in + size_t(id0) * size_t(inter);
                            if (bc == 1u) {
                                r0 = RoutedDecoder::s2_down_2rows(b, ex, out_row, h_dim, inter, a0, lane);
                            } else {
                                const device bfloat* a1 = act_in + size_t(id1) * size_t(inter);
                                const device bfloat* a2 = act_in + size_t(id2) * size_t(inter);
                                const device bfloat* a3 = act_in + size_t(id3) * size_t(inter);
                                ::qs_moeu_verify_detail::BatchHelpers::oq4e_s2_routed_batch4(
                                    b, ex, out_row, h_dim, inter, a0, a1, a2, a3, bc, lane, r0, r1, r2, r3
                                );
                            }
                        }
                        if (lane == 0u) {
                            part[id0 * 2u + 0u] = static_cast<bfloat>(r0.x);
                            part[id0 * 2u + 1u] = static_cast<bfloat>(r0.y);
                            if (bc > 1u) {
                                part[id1 * 2u + 0u] = static_cast<bfloat>(r1.x);
                                part[id1 * 2u + 1u] = static_cast<bfloat>(r1.y);
                            }
                            if (bc > 2u) {
                                part[id2 * 2u + 0u] = static_cast<bfloat>(r2.x);
                                part[id2 * 2u + 1u] = static_cast<bfloat>(r2.y);
                            }
                            if (bc > 3u) {
                                part[id3 * 2u + 0u] = static_cast<bfloat>(r3.x);
                                part[id3 * 2u + 1u] = static_cast<bfloat>(r3.y);
                            }
                        }
                    }
                }
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            // Parallel M-warp final reduction (1 warp per verify token `tok = sgid < m_rows`).
            if (sgid < m_rows) {
                const uint tok = sgid;
                float sh_v0 = sh_lo[(tok * 2u + 0u) * 32u + lane];
                float sh_v1 = sh_lo[(tok * 2u + 1u) * 32u + lane];
                if (ns == 512u || ns == 1024u) {
                    sh_v0 += sh_hi0[(tok * 2u + 0u) * 32u + lane];
                    sh_v1 += sh_hi0[(tok * 2u + 1u) * 32u + lane];
                    if (ns == 1024u) {
                        sh_v0 += sh_hi1[(tok * 2u + 0u) * 32u + lane];
                        sh_v1 += sh_hi1[(tok * 2u + 1u) * 32u + lane];
                    }
                }
                const float sh_s0 = metal::simd_sum(sh_v0);
                const float sh_s1 = metal::simd_sum(sh_v1);
                if (lane < 2u) {
                    const bfloat shared_val = (lane == 0u) ? static_cast<bfloat>(sh_s0) : static_cast<bfloat>(sh_s1);
                    const bfloat acc = ::qs_moeu_detail::CommonMath::col_reduce_topk8_bf16(
                        part + (tok << 4u), scores + (tok << 3u), lane
                    );
                    const bfloat sg = ::qs_moeu_detail::CommonMath::sigmoid_bf16(gate[tok]);
                    const bfloat sh = bfloat(float(sg) * float(shared_val));
                    out[size_t(tok) * size_t(h_dim) + size_t(out_row + lane)] = bfloat(float(acc) + float(sh));
                }
            }
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_MOE_UNIFIED_VERIFY_CORE_QKH_HPP
