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
//     zero compiler warnings, `SMEM < 16 KiB` on every core (`TG = 64` S1/HINT S2, `128` RoutePack, `320` oQ4e S2).
//
// Three canonical cores:
//   1. `MoeVerifyRoutePackCore` (`TG = 128`, 1 TG, `SMEM = 768 B`, 100% quant-agnostic):
//      Packs `(M, TOPK=8)` routed indices (`P <= 64`) into sorted unique active experts
//      `u_exp[64]`, CSR offsets `u_off[65]`, packed original pairs `u_pairs[64]`, and
//      `u_meta[4] = {n_uniq, P, M, 8}`.
//   2. `MoeUnifiedVerifyS1Core` (`Binding::in_t` = `QsChain<Id, RoutedDecoder, SharedDecoder>`,
//      `Binding::store_t` = `QsChain<Id, Store, MidEpilogue>`):
//      ZERO SMEM (`0 B`), ZERO barriers, ZERO scalar params (`FC_S1_M = 4`, `tnx_fc_moeu_s1_m`)!
//      * HINT4L: `TG = (32, 2, 1)`, 2 cols/TG -> `grid = (INTER/2, M*8 + 1, 1)` (`4,352 TGs` at `M=2`),
//        static-M dead-code elimination eliminates unused accumulators on `M = 2..4` while keeping
//        1-unpack full-M batch on `M = 5..8`; Gate-then-Up weight-reg reuse cuts live weight floats 32 -> 16;
//        writes `swiglu_f32_hint` to SLC-resident `sw_out` f32 (followed by `MoeUnifiedMidFwht256Core`).
//      * HINT8 : `TG = (32, 2, 1)`, 8 cols/TG -> `grid = (INTER/8, M*8 + 1, 1)` (`1,088 TGs` at `M=2`),
//        static-M specialized Gate-then-Up INT8 batch; writes `sw_out` f32.
//      * oQ4e  : `TG = (32, 2, 1)`, 4 cols/TG + folded `shared_expert_gate` (`[1, K]` Q8-G64 across all M),
//        writes `swiglu_bf16_mlx` directly to `act_out` bf16 + `gate_out` bf16.
//   3. `MoeUnifiedVerifyS2WsumCore` (`Binding::in_t` = `QsChain<Id, RoutedDecoder, SharedDecoder>`,
//      `Binding::store_t` = `MoeUnifiedVerifyS2OutStoreP24` / `P56` / `MoeUnifiedBf16OutStore`):
//      ZERO scalar params (`FC_S2_M = 14`, `tnx_fc_moeu_s2_m`) across ALL 3 packs!
//      - HINT8 (`TG = 64`, `256 TGs`) & HINT4L (`TG = 64`, `1,024 TGs` at `H=2048`, ZERO LUT SMEM!):
//        Parallel 64-thread `simd_ballot` dedup table build + strict `MAX_PARK` overflow fallback
//        + two static-SMEM policies: `m2_4` (`MAX_PARK=24`, `7,424 B` = 7.25 KiB) and
//        `m5_8` (`MAX_PARK=56`, `15,616 B` = 15.25 KiB < 16 KiB; covers all repeat pairs when each
//        token's top-8 experts are distinct; overflow falls back to unparked load).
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
    // ── HINT8 S1 1..M-token weight-reusing gate+up dot (static-M specialized, Gate-then-Up reg reuse, 0-ULP == M=1) ──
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
        uint m_rows,
        uint bc,
        uint lane_in_row,
        thread float& g0, thread float& u0, thread float& g1, thread float& u1,
        thread float& g2, thread float& u2, thread float& g3, thread float& u3,
        thread float& g4, thread float& u4, thread float& g5, thread float& u5,
        thread float& g6, thread float& u6, thread float& g7, thread float& u7
    ) {
        const uint nb = k_dim >> 8u;
        const uint lane_k = lane_in_row << 5u;

        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        float ag2 = 0.0f, au2 = 0.0f, ag3 = 0.0f, au3 = 0.0f;
        float ag4 = 0.0f, au4 = 0.0f, ag5 = 0.0f, au5 = 0.0f;
        float ag6 = 0.0f, au6 = 0.0f, ag7 = 0.0f, au7 = 0.0f;

        for (uint blk = 0u; blk < nb; ++blk) {
            const uint k_off = (blk << 8u) + lane_k;
            const uint k_off1 = k_off + 16u;
            const uint s_off = blk * n_tot;

            metal::float4 w0, w1, w2, w3;
            metal::float4 x0, x1, x2, x3;

            // Phase 1: Gate (4 float4 weight regs; dead-code eliminated beyond static m_rows!)
            {
                const device uint4* wgp = reinterpret_cast<const device uint4*>(wg_row + k_off);
                const uint4 wg0 = wgp[0];
                const uint4 wg1 = wgp[1];
                const float sg = sg_base[s_off];

                ::qs_hooks::Hint8RowDecoder<256, true>::decode_u4_to_f4(wg0, w0, w1, w2, w3);
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x0_row + k_off, x0, x1, x2, x3);
                const float d0 = (metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3));
                float d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
                if (m_rows > 1u && bc > 1u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x1_row + k_off, x0, x1, x2, x3);
                    d1 = (metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3));
                }
                if (m_rows > 2u && bc > 2u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x2_row + k_off, x0, x1, x2, x3);
                    d2 = (metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3));
                }
                if (m_rows > 3u && bc > 3u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x3_row + k_off, x0, x1, x2, x3);
                    d3 = (metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3));
                }
                if (m_rows > 4u && bc > 4u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x4_row + k_off, x0, x1, x2, x3);
                    d4 = (metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3));
                }
                if (m_rows > 5u && bc > 5u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x5_row + k_off, x0, x1, x2, x3);
                    d5 = (metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3));
                }
                if (m_rows > 6u && bc > 6u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x6_row + k_off, x0, x1, x2, x3);
                    d6 = (metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3));
                }
                if (m_rows > 7u && bc > 7u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x7_row + k_off, x0, x1, x2, x3);
                    d7 = (metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3));
                }

                ::qs_hooks::Hint8RowDecoder<256, true>::decode_u4_to_f4(wg1, w0, w1, w2, w3);
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x0_row + k_off1, x0, x1, x2, x3);
                ag0 = metal::fma(d0 + ((metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3))), sg, ag0);
                if (m_rows > 1u && bc > 1u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x1_row + k_off1, x0, x1, x2, x3);
                    ag1 = metal::fma(d1 + ((metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3))), sg, ag1);
                }
                if (m_rows > 2u && bc > 2u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x2_row + k_off1, x0, x1, x2, x3);
                    ag2 = metal::fma(d2 + ((metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3))), sg, ag2);
                }
                if (m_rows > 3u && bc > 3u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x3_row + k_off1, x0, x1, x2, x3);
                    ag3 = metal::fma(d3 + ((metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3))), sg, ag3);
                }
                if (m_rows > 4u && bc > 4u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x4_row + k_off1, x0, x1, x2, x3);
                    ag4 = metal::fma(d4 + ((metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3))), sg, ag4);
                }
                if (m_rows > 5u && bc > 5u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x5_row + k_off1, x0, x1, x2, x3);
                    ag5 = metal::fma(d5 + ((metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3))), sg, ag5);
                }
                if (m_rows > 6u && bc > 6u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x6_row + k_off1, x0, x1, x2, x3);
                    ag6 = metal::fma(d6 + ((metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3))), sg, ag6);
                }
                if (m_rows > 7u && bc > 7u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x7_row + k_off1, x0, x1, x2, x3);
                    ag7 = metal::fma(d7 + ((metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3))), sg, ag7);
                }
            }

            // Phase 2: Up (reuses the EXACT same 4 float4 weight regs w0..w3!)
            {
                const device uint4* wup = reinterpret_cast<const device uint4*>(wu_row + k_off);
                const uint4 wu0 = wup[0];
                const uint4 wu1 = wup[1];
                const float su = su_base[s_off];

                ::qs_hooks::Hint8RowDecoder<256, true>::decode_u4_to_f4(wu0, w0, w1, w2, w3);
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x0_row + k_off, x0, x1, x2, x3);
                const float d0 = (metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3));
                float d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
                if (m_rows > 1u && bc > 1u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x1_row + k_off, x0, x1, x2, x3);
                    d1 = (metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3));
                }
                if (m_rows > 2u && bc > 2u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x2_row + k_off, x0, x1, x2, x3);
                    d2 = (metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3));
                }
                if (m_rows > 3u && bc > 3u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x3_row + k_off, x0, x1, x2, x3);
                    d3 = (metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3));
                }
                if (m_rows > 4u && bc > 4u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x4_row + k_off, x0, x1, x2, x3);
                    d4 = (metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3));
                }
                if (m_rows > 5u && bc > 5u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x5_row + k_off, x0, x1, x2, x3);
                    d5 = (metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3));
                }
                if (m_rows > 6u && bc > 6u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x6_row + k_off, x0, x1, x2, x3);
                    d6 = (metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3));
                }
                if (m_rows > 7u && bc > 7u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x7_row + k_off, x0, x1, x2, x3);
                    d7 = (metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3));
                }

                ::qs_hooks::Hint8RowDecoder<256, true>::decode_u4_to_f4(wu1, w0, w1, w2, w3);
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x0_row + k_off1, x0, x1, x2, x3);
                au0 = metal::fma(d0 + ((metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3))), su, au0);
                if (m_rows > 1u && bc > 1u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x1_row + k_off1, x0, x1, x2, x3);
                    au1 = metal::fma(d1 + ((metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3))), su, au1);
                }
                if (m_rows > 2u && bc > 2u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x2_row + k_off1, x0, x1, x2, x3);
                    au2 = metal::fma(d2 + ((metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3))), su, au2);
                }
                if (m_rows > 3u && bc > 3u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x3_row + k_off1, x0, x1, x2, x3);
                    au3 = metal::fma(d3 + ((metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3))), su, au3);
                }
                if (m_rows > 4u && bc > 4u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x4_row + k_off1, x0, x1, x2, x3);
                    au4 = metal::fma(d4 + ((metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3))), su, au4);
                }
                if (m_rows > 5u && bc > 5u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x5_row + k_off1, x0, x1, x2, x3);
                    au5 = metal::fma(d5 + ((metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3))), su, au5);
                }
                if (m_rows > 6u && bc > 6u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x6_row + k_off1, x0, x1, x2, x3);
                    au6 = metal::fma(d6 + ((metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3))), su, au6);
                }
                if (m_rows > 7u && bc > 7u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x7_row + k_off1, x0, x1, x2, x3);
                    au7 = metal::fma(d7 + ((metal::dot(x0, w0) + metal::dot(x1, w1)) + (metal::dot(x2, w2) + metal::dot(x3, w3))), su, au7);
                }
            }
        }
        g0 = ::qs_moeu_detail::CommonMath::reduce_xor8(ag0);
        u0 = ::qs_moeu_detail::CommonMath::reduce_xor8(au0);
        g1 = (m_rows > 1u && bc > 1u) ? ::qs_moeu_detail::CommonMath::reduce_xor8(ag1) : 0.0f;
        u1 = (m_rows > 1u && bc > 1u) ? ::qs_moeu_detail::CommonMath::reduce_xor8(au1) : 0.0f;
        g2 = (m_rows > 2u && bc > 2u) ? ::qs_moeu_detail::CommonMath::reduce_xor8(ag2) : 0.0f;
        u2 = (m_rows > 2u && bc > 2u) ? ::qs_moeu_detail::CommonMath::reduce_xor8(au2) : 0.0f;
        g3 = (m_rows > 3u && bc > 3u) ? ::qs_moeu_detail::CommonMath::reduce_xor8(ag3) : 0.0f;
        u3 = (m_rows > 3u && bc > 3u) ? ::qs_moeu_detail::CommonMath::reduce_xor8(au3) : 0.0f;
        g4 = (m_rows > 4u && bc > 4u) ? ::qs_moeu_detail::CommonMath::reduce_xor8(ag4) : 0.0f;
        u4 = (m_rows > 4u && bc > 4u) ? ::qs_moeu_detail::CommonMath::reduce_xor8(au4) : 0.0f;
        g5 = (m_rows > 5u && bc > 5u) ? ::qs_moeu_detail::CommonMath::reduce_xor8(ag5) : 0.0f;
        u5 = (m_rows > 5u && bc > 5u) ? ::qs_moeu_detail::CommonMath::reduce_xor8(au5) : 0.0f;
        g6 = (m_rows > 6u && bc > 6u) ? ::qs_moeu_detail::CommonMath::reduce_xor8(ag6) : 0.0f;
        u6 = (m_rows > 6u && bc > 6u) ? ::qs_moeu_detail::CommonMath::reduce_xor8(au6) : 0.0f;
        g7 = (m_rows > 7u && bc > 7u) ? ::qs_moeu_detail::CommonMath::reduce_xor8(ag7) : 0.0f;
        u7 = (m_rows > 7u && bc > 7u) ? ::qs_moeu_detail::CommonMath::reduce_xor8(au7) : 0.0f;
    }

    // ── HINT8 S1 shared 1..M-token dot matching `NaxInt8GemvCore` (`LPR = 16`, 0-ULP == `encodeGemv` & `M=1`) ──
    // Two sequential passes (Gate then Up) keep only 16 FP32 accumulators live (`a0_lo..a7_lo, a0_hi..a7_hi`) -> 0 spills!
    static QS_DEVICE QS_FORCEINLINE void hint8_s1_shared_batch8(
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
        uint m_rows,
        uint bc,
        uint lane_in_row,
        thread float& g0, thread float& u0, thread float& g1, thread float& u1,
        thread float& g2, thread float& u2, thread float& g3, thread float& u3,
        thread float& g4, thread float& u4, thread float& g5, thread float& u5,
        thread float& g6, thread float& u6, thread float& g7, thread float& u7
    ) {
        const uint nb = k_dim >> 8u;
        const uint lane_k_lo = lane_in_row << 4u;

        // Pass 1: Gate (`l16 = l8` and `l16 = l8 + 8`, left-to-right `dot16_i8_u4_gemv` + `xor8(lo) + xor8(hi)`)
        {
            float a0_lo = 0.0f, a0_hi = 0.0f, a1_lo = 0.0f, a1_hi = 0.0f;
            float a2_lo = 0.0f, a2_hi = 0.0f, a3_lo = 0.0f, a3_hi = 0.0f;
            float a4_lo = 0.0f, a4_hi = 0.0f, a5_lo = 0.0f, a5_hi = 0.0f;
            float a6_lo = 0.0f, a6_hi = 0.0f, a7_lo = 0.0f, a7_hi = 0.0f;
            for (uint blk = 0u; blk < nb; ++blk) {
                const uint k_lo = (blk << 8u) + lane_k_lo;
                const uint k_hi = k_lo + 128u;
                const float sg = sg_base[blk * n_tot];
                metal::float4 w0, w1, w2, w3;
                metal::float4 x0, x1, x2, x3;

                ::qs_hooks::Hint8RowDecoder<256, true>::decode_u4_to_f4(*reinterpret_cast<const device uint4*>(wg_row + k_lo), w0, w1, w2, w3);
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x0_row + k_lo, x0, x1, x2, x3);
                a0_lo = metal::fma(((metal::dot(x0, w0) + metal::dot(x1, w1)) + metal::dot(x2, w2)) + metal::dot(x3, w3), sg, a0_lo);
                if (m_rows > 1u && bc > 1u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x1_row + k_lo, x0, x1, x2, x3);
                    a1_lo = metal::fma(((metal::dot(x0, w0) + metal::dot(x1, w1)) + metal::dot(x2, w2)) + metal::dot(x3, w3), sg, a1_lo);
                }
                if (m_rows > 2u && bc > 2u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x2_row + k_lo, x0, x1, x2, x3);
                    a2_lo = metal::fma(((metal::dot(x0, w0) + metal::dot(x1, w1)) + metal::dot(x2, w2)) + metal::dot(x3, w3), sg, a2_lo);
                }
                if (m_rows > 3u && bc > 3u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x3_row + k_lo, x0, x1, x2, x3);
                    a3_lo = metal::fma(((metal::dot(x0, w0) + metal::dot(x1, w1)) + metal::dot(x2, w2)) + metal::dot(x3, w3), sg, a3_lo);
                }
                if (m_rows > 4u && bc > 4u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x4_row + k_lo, x0, x1, x2, x3);
                    a4_lo = metal::fma(((metal::dot(x0, w0) + metal::dot(x1, w1)) + metal::dot(x2, w2)) + metal::dot(x3, w3), sg, a4_lo);
                }
                if (m_rows > 5u && bc > 5u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x5_row + k_lo, x0, x1, x2, x3);
                    a5_lo = metal::fma(((metal::dot(x0, w0) + metal::dot(x1, w1)) + metal::dot(x2, w2)) + metal::dot(x3, w3), sg, a5_lo);
                }
                if (m_rows > 6u && bc > 6u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x6_row + k_lo, x0, x1, x2, x3);
                    a6_lo = metal::fma(((metal::dot(x0, w0) + metal::dot(x1, w1)) + metal::dot(x2, w2)) + metal::dot(x3, w3), sg, a6_lo);
                }
                if (m_rows > 7u && bc > 7u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x7_row + k_lo, x0, x1, x2, x3);
                    a7_lo = metal::fma(((metal::dot(x0, w0) + metal::dot(x1, w1)) + metal::dot(x2, w2)) + metal::dot(x3, w3), sg, a7_lo);
                }

                ::qs_hooks::Hint8RowDecoder<256, true>::decode_u4_to_f4(*reinterpret_cast<const device uint4*>(wg_row + k_hi), w0, w1, w2, w3);
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x0_row + k_hi, x0, x1, x2, x3);
                a0_hi = metal::fma(((metal::dot(x0, w0) + metal::dot(x1, w1)) + metal::dot(x2, w2)) + metal::dot(x3, w3), sg, a0_hi);
                if (m_rows > 1u && bc > 1u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x1_row + k_hi, x0, x1, x2, x3);
                    a1_hi = metal::fma(((metal::dot(x0, w0) + metal::dot(x1, w1)) + metal::dot(x2, w2)) + metal::dot(x3, w3), sg, a1_hi);
                }
                if (m_rows > 2u && bc > 2u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x2_row + k_hi, x0, x1, x2, x3);
                    a2_hi = metal::fma(((metal::dot(x0, w0) + metal::dot(x1, w1)) + metal::dot(x2, w2)) + metal::dot(x3, w3), sg, a2_hi);
                }
                if (m_rows > 3u && bc > 3u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x3_row + k_hi, x0, x1, x2, x3);
                    a3_hi = metal::fma(((metal::dot(x0, w0) + metal::dot(x1, w1)) + metal::dot(x2, w2)) + metal::dot(x3, w3), sg, a3_hi);
                }
                if (m_rows > 4u && bc > 4u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x4_row + k_hi, x0, x1, x2, x3);
                    a4_hi = metal::fma(((metal::dot(x0, w0) + metal::dot(x1, w1)) + metal::dot(x2, w2)) + metal::dot(x3, w3), sg, a4_hi);
                }
                if (m_rows > 5u && bc > 5u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x5_row + k_hi, x0, x1, x2, x3);
                    a5_hi = metal::fma(((metal::dot(x0, w0) + metal::dot(x1, w1)) + metal::dot(x2, w2)) + metal::dot(x3, w3), sg, a5_hi);
                }
                if (m_rows > 6u && bc > 6u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x6_row + k_hi, x0, x1, x2, x3);
                    a6_hi = metal::fma(((metal::dot(x0, w0) + metal::dot(x1, w1)) + metal::dot(x2, w2)) + metal::dot(x3, w3), sg, a6_hi);
                }
                if (m_rows > 7u && bc > 7u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x7_row + k_hi, x0, x1, x2, x3);
                    a7_hi = metal::fma(((metal::dot(x0, w0) + metal::dot(x1, w1)) + metal::dot(x2, w2)) + metal::dot(x3, w3), sg, a7_hi);
                }
            }
            g0 = ::qs_moeu_detail::CommonMath::reduce_xor8(a0_lo) + ::qs_moeu_detail::CommonMath::reduce_xor8(a0_hi);
            g1 = (m_rows > 1u && bc > 1u) ? (::qs_moeu_detail::CommonMath::reduce_xor8(a1_lo) + ::qs_moeu_detail::CommonMath::reduce_xor8(a1_hi)) : 0.0f;
            g2 = (m_rows > 2u && bc > 2u) ? (::qs_moeu_detail::CommonMath::reduce_xor8(a2_lo) + ::qs_moeu_detail::CommonMath::reduce_xor8(a2_hi)) : 0.0f;
            g3 = (m_rows > 3u && bc > 3u) ? (::qs_moeu_detail::CommonMath::reduce_xor8(a3_lo) + ::qs_moeu_detail::CommonMath::reduce_xor8(a3_hi)) : 0.0f;
            g4 = (m_rows > 4u && bc > 4u) ? (::qs_moeu_detail::CommonMath::reduce_xor8(a4_lo) + ::qs_moeu_detail::CommonMath::reduce_xor8(a4_hi)) : 0.0f;
            g5 = (m_rows > 5u && bc > 5u) ? (::qs_moeu_detail::CommonMath::reduce_xor8(a5_lo) + ::qs_moeu_detail::CommonMath::reduce_xor8(a5_hi)) : 0.0f;
            g6 = (m_rows > 6u && bc > 6u) ? (::qs_moeu_detail::CommonMath::reduce_xor8(a6_lo) + ::qs_moeu_detail::CommonMath::reduce_xor8(a6_hi)) : 0.0f;
            g7 = (m_rows > 7u && bc > 7u) ? (::qs_moeu_detail::CommonMath::reduce_xor8(a7_lo) + ::qs_moeu_detail::CommonMath::reduce_xor8(a7_hi)) : 0.0f;
        }

        // Pass 2: Up (reuses the same 16 FP32 accumulator registers!)
        {
            float a0_lo = 0.0f, a0_hi = 0.0f, a1_lo = 0.0f, a1_hi = 0.0f;
            float a2_lo = 0.0f, a2_hi = 0.0f, a3_lo = 0.0f, a3_hi = 0.0f;
            float a4_lo = 0.0f, a4_hi = 0.0f, a5_lo = 0.0f, a5_hi = 0.0f;
            float a6_lo = 0.0f, a6_hi = 0.0f, a7_lo = 0.0f, a7_hi = 0.0f;
            for (uint blk = 0u; blk < nb; ++blk) {
                const uint k_lo = (blk << 8u) + lane_k_lo;
                const uint k_hi = k_lo + 128u;
                const float su = su_base[blk * n_tot];
                metal::float4 w0, w1, w2, w3;
                metal::float4 x0, x1, x2, x3;

                ::qs_hooks::Hint8RowDecoder<256, true>::decode_u4_to_f4(*reinterpret_cast<const device uint4*>(wu_row + k_lo), w0, w1, w2, w3);
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x0_row + k_lo, x0, x1, x2, x3);
                a0_lo = metal::fma(((metal::dot(x0, w0) + metal::dot(x1, w1)) + metal::dot(x2, w2)) + metal::dot(x3, w3), su, a0_lo);
                if (m_rows > 1u && bc > 1u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x1_row + k_lo, x0, x1, x2, x3);
                    a1_lo = metal::fma(((metal::dot(x0, w0) + metal::dot(x1, w1)) + metal::dot(x2, w2)) + metal::dot(x3, w3), su, a1_lo);
                }
                if (m_rows > 2u && bc > 2u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x2_row + k_lo, x0, x1, x2, x3);
                    a2_lo = metal::fma(((metal::dot(x0, w0) + metal::dot(x1, w1)) + metal::dot(x2, w2)) + metal::dot(x3, w3), su, a2_lo);
                }
                if (m_rows > 3u && bc > 3u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x3_row + k_lo, x0, x1, x2, x3);
                    a3_lo = metal::fma(((metal::dot(x0, w0) + metal::dot(x1, w1)) + metal::dot(x2, w2)) + metal::dot(x3, w3), su, a3_lo);
                }
                if (m_rows > 4u && bc > 4u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x4_row + k_lo, x0, x1, x2, x3);
                    a4_lo = metal::fma(((metal::dot(x0, w0) + metal::dot(x1, w1)) + metal::dot(x2, w2)) + metal::dot(x3, w3), su, a4_lo);
                }
                if (m_rows > 5u && bc > 5u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x5_row + k_lo, x0, x1, x2, x3);
                    a5_lo = metal::fma(((metal::dot(x0, w0) + metal::dot(x1, w1)) + metal::dot(x2, w2)) + metal::dot(x3, w3), su, a5_lo);
                }
                if (m_rows > 6u && bc > 6u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x6_row + k_lo, x0, x1, x2, x3);
                    a6_lo = metal::fma(((metal::dot(x0, w0) + metal::dot(x1, w1)) + metal::dot(x2, w2)) + metal::dot(x3, w3), su, a6_lo);
                }
                if (m_rows > 7u && bc > 7u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x7_row + k_lo, x0, x1, x2, x3);
                    a7_lo = metal::fma(((metal::dot(x0, w0) + metal::dot(x1, w1)) + metal::dot(x2, w2)) + metal::dot(x3, w3), su, a7_lo);
                }

                ::qs_hooks::Hint8RowDecoder<256, true>::decode_u4_to_f4(*reinterpret_cast<const device uint4*>(wu_row + k_hi), w0, w1, w2, w3);
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x0_row + k_hi, x0, x1, x2, x3);
                a0_hi = metal::fma(((metal::dot(x0, w0) + metal::dot(x1, w1)) + metal::dot(x2, w2)) + metal::dot(x3, w3), su, a0_hi);
                if (m_rows > 1u && bc > 1u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x1_row + k_hi, x0, x1, x2, x3);
                    a1_hi = metal::fma(((metal::dot(x0, w0) + metal::dot(x1, w1)) + metal::dot(x2, w2)) + metal::dot(x3, w3), su, a1_hi);
                }
                if (m_rows > 2u && bc > 2u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x2_row + k_hi, x0, x1, x2, x3);
                    a2_hi = metal::fma(((metal::dot(x0, w0) + metal::dot(x1, w1)) + metal::dot(x2, w2)) + metal::dot(x3, w3), su, a2_hi);
                }
                if (m_rows > 3u && bc > 3u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x3_row + k_hi, x0, x1, x2, x3);
                    a3_hi = metal::fma(((metal::dot(x0, w0) + metal::dot(x1, w1)) + metal::dot(x2, w2)) + metal::dot(x3, w3), su, a3_hi);
                }
                if (m_rows > 4u && bc > 4u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x4_row + k_hi, x0, x1, x2, x3);
                    a4_hi = metal::fma(((metal::dot(x0, w0) + metal::dot(x1, w1)) + metal::dot(x2, w2)) + metal::dot(x3, w3), su, a4_hi);
                }
                if (m_rows > 5u && bc > 5u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x5_row + k_hi, x0, x1, x2, x3);
                    a5_hi = metal::fma(((metal::dot(x0, w0) + metal::dot(x1, w1)) + metal::dot(x2, w2)) + metal::dot(x3, w3), su, a5_hi);
                }
                if (m_rows > 6u && bc > 6u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x6_row + k_hi, x0, x1, x2, x3);
                    a6_hi = metal::fma(((metal::dot(x0, w0) + metal::dot(x1, w1)) + metal::dot(x2, w2)) + metal::dot(x3, w3), su, a6_hi);
                }
                if (m_rows > 7u && bc > 7u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x7_row + k_hi, x0, x1, x2, x3);
                    a7_hi = metal::fma(((metal::dot(x0, w0) + metal::dot(x1, w1)) + metal::dot(x2, w2)) + metal::dot(x3, w3), su, a7_hi);
                }
            }
            u0 = ::qs_moeu_detail::CommonMath::reduce_xor8(a0_lo) + ::qs_moeu_detail::CommonMath::reduce_xor8(a0_hi);
            u1 = (m_rows > 1u && bc > 1u) ? (::qs_moeu_detail::CommonMath::reduce_xor8(a1_lo) + ::qs_moeu_detail::CommonMath::reduce_xor8(a1_hi)) : 0.0f;
            u2 = (m_rows > 2u && bc > 2u) ? (::qs_moeu_detail::CommonMath::reduce_xor8(a2_lo) + ::qs_moeu_detail::CommonMath::reduce_xor8(a2_hi)) : 0.0f;
            u3 = (m_rows > 3u && bc > 3u) ? (::qs_moeu_detail::CommonMath::reduce_xor8(a3_lo) + ::qs_moeu_detail::CommonMath::reduce_xor8(a3_hi)) : 0.0f;
            u4 = (m_rows > 4u && bc > 4u) ? (::qs_moeu_detail::CommonMath::reduce_xor8(a4_lo) + ::qs_moeu_detail::CommonMath::reduce_xor8(a4_hi)) : 0.0f;
            u5 = (m_rows > 5u && bc > 5u) ? (::qs_moeu_detail::CommonMath::reduce_xor8(a5_lo) + ::qs_moeu_detail::CommonMath::reduce_xor8(a5_hi)) : 0.0f;
            u6 = (m_rows > 6u && bc > 6u) ? (::qs_moeu_detail::CommonMath::reduce_xor8(a6_lo) + ::qs_moeu_detail::CommonMath::reduce_xor8(a6_hi)) : 0.0f;
            u7 = (m_rows > 7u && bc > 7u) ? (::qs_moeu_detail::CommonMath::reduce_xor8(a7_lo) + ::qs_moeu_detail::CommonMath::reduce_xor8(a7_hi)) : 0.0f;
        }
    }

    // ── HINT4L S1 routed 2..M-token weight-reusing gate+up dot (static-M specialized, Gate-then-Up reg reuse, no prefetch, 0-ULP == M=1) ──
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
        uint m_rows,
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

        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        float ag2 = 0.0f, au2 = 0.0f, ag3 = 0.0f, au3 = 0.0f;
        float ag4 = 0.0f, au4 = 0.0f, ag5 = 0.0f, au5 = 0.0f;
        float ag6 = 0.0f, au6 = 0.0f, ag7 = 0.0f, au7 = 0.0f;

        for (uint g0 = 0u; g0 < nb; g0 += 4u) {
            const uint g_idx = g0 + blk4;
            const uint w_off = (g0 << 7u) + w_lane_off;
            const uint xk = (g0 << 8u) + x_lane_off;
            const uint xk1 = xk + 16u;

            metal::float4 w0, w1, w2, w3;
            metal::float4 x0, x1, x2, x3;

            // Phase 1: Gate (4 float4 weight regs, zero double-buffered prefetch regs!)
            {
                const uint4 pwg = *reinterpret_cast<const device uint4*>(wg_row + w_off);
                const ulong msg_v = msg[g_idx];
                const float wsg_v = wsg[g_idx];
                const uint mg0 = uint((msg_v >> m_sh0) & 0xFul);
                const uint mg1 = uint((msg_v >> m_sh1) & 0xFul);

                ::qs_moeu_detail::CommonMath::h4_s1_decode16_const_f32(pwg.xy, mg0, w0, w1, w2, w3);
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x0_row + xk, x0, x1, x2, x3);
                const float d0 = ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3);
                float d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
                if (m_rows > 1u && bc > 1u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x1_row + xk, x0, x1, x2, x3);
                    d1 = ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3);
                }
                if (m_rows > 2u && bc > 2u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x2_row + xk, x0, x1, x2, x3);
                    d2 = ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3);
                }
                if (m_rows > 3u && bc > 3u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x3_row + xk, x0, x1, x2, x3);
                    d3 = ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3);
                }
                if (m_rows > 4u && bc > 4u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x4_row + xk, x0, x1, x2, x3);
                    d4 = ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3);
                }
                if (m_rows > 5u && bc > 5u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x5_row + xk, x0, x1, x2, x3);
                    d5 = ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3);
                }
                if (m_rows > 6u && bc > 6u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x6_row + xk, x0, x1, x2, x3);
                    d6 = ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3);
                }
                if (m_rows > 7u && bc > 7u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x7_row + xk, x0, x1, x2, x3);
                    d7 = ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3);
                }

                ::qs_moeu_detail::CommonMath::h4_s1_decode16_const_f32(pwg.zw, mg1, w0, w1, w2, w3);
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x0_row + xk1, x0, x1, x2, x3);
                ag0 = metal::fma(d0 + ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3), wsg_v, ag0);
                if (m_rows > 1u && bc > 1u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x1_row + xk1, x0, x1, x2, x3);
                    ag1 = metal::fma(d1 + ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3), wsg_v, ag1);
                }
                if (m_rows > 2u && bc > 2u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x2_row + xk1, x0, x1, x2, x3);
                    ag2 = metal::fma(d2 + ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3), wsg_v, ag2);
                }
                if (m_rows > 3u && bc > 3u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x3_row + xk1, x0, x1, x2, x3);
                    ag3 = metal::fma(d3 + ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3), wsg_v, ag3);
                }
                if (m_rows > 4u && bc > 4u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x4_row + xk1, x0, x1, x2, x3);
                    ag4 = metal::fma(d4 + ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3), wsg_v, ag4);
                }
                if (m_rows > 5u && bc > 5u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x5_row + xk1, x0, x1, x2, x3);
                    ag5 = metal::fma(d5 + ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3), wsg_v, ag5);
                }
                if (m_rows > 6u && bc > 6u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x6_row + xk1, x0, x1, x2, x3);
                    ag6 = metal::fma(d6 + ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3), wsg_v, ag6);
                }
                if (m_rows > 7u && bc > 7u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x7_row + xk1, x0, x1, x2, x3);
                    ag7 = metal::fma(d7 + ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3), wsg_v, ag7);
                }
            }

            // Phase 2: Up (reuses the EXACT same 4 float4 weight regs w0..w3!)
            {
                const uint4 pwu = *reinterpret_cast<const device uint4*>(wu_row + w_off);
                const ulong msu_v = msu[g_idx];
                const float wsu_v = wsu[g_idx];
                const uint mu0 = uint((msu_v >> m_sh0) & 0xFul);
                const uint mu1 = uint((msu_v >> m_sh1) & 0xFul);

                ::qs_moeu_detail::CommonMath::h4_s1_decode16_const_f32(pwu.xy, mu0, w0, w1, w2, w3);
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x0_row + xk, x0, x1, x2, x3);
                const float d0 = ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3);
                float d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
                if (m_rows > 1u && bc > 1u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x1_row + xk, x0, x1, x2, x3);
                    d1 = ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3);
                }
                if (m_rows > 2u && bc > 2u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x2_row + xk, x0, x1, x2, x3);
                    d2 = ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3);
                }
                if (m_rows > 3u && bc > 3u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x3_row + xk, x0, x1, x2, x3);
                    d3 = ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3);
                }
                if (m_rows > 4u && bc > 4u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x4_row + xk, x0, x1, x2, x3);
                    d4 = ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3);
                }
                if (m_rows > 5u && bc > 5u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x5_row + xk, x0, x1, x2, x3);
                    d5 = ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3);
                }
                if (m_rows > 6u && bc > 6u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x6_row + xk, x0, x1, x2, x3);
                    d6 = ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3);
                }
                if (m_rows > 7u && bc > 7u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x7_row + xk, x0, x1, x2, x3);
                    d7 = ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3);
                }

                ::qs_moeu_detail::CommonMath::h4_s1_decode16_const_f32(pwu.zw, mu1, w0, w1, w2, w3);
                ::qs_moeu_detail::CommonMath::load_x16_bf16(x0_row + xk1, x0, x1, x2, x3);
                au0 = metal::fma(d0 + ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3), wsu_v, au0);
                if (m_rows > 1u && bc > 1u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x1_row + xk1, x0, x1, x2, x3);
                    au1 = metal::fma(d1 + ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3), wsu_v, au1);
                }
                if (m_rows > 2u && bc > 2u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x2_row + xk1, x0, x1, x2, x3);
                    au2 = metal::fma(d2 + ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3), wsu_v, au2);
                }
                if (m_rows > 3u && bc > 3u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x3_row + xk1, x0, x1, x2, x3);
                    au3 = metal::fma(d3 + ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3), wsu_v, au3);
                }
                if (m_rows > 4u && bc > 4u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x4_row + xk1, x0, x1, x2, x3);
                    au4 = metal::fma(d4 + ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3), wsu_v, au4);
                }
                if (m_rows > 5u && bc > 5u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x5_row + xk1, x0, x1, x2, x3);
                    au5 = metal::fma(d5 + ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3), wsu_v, au5);
                }
                if (m_rows > 6u && bc > 6u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x6_row + xk1, x0, x1, x2, x3);
                    au6 = metal::fma(d6 + ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3), wsu_v, au6);
                }
                if (m_rows > 7u && bc > 7u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x7_row + xk1, x0, x1, x2, x3);
                    au7 = metal::fma(d7 + ::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3), wsu_v, au7);
                }
            }
        }
        g0_out = metal::simd_sum(ag0);
        u0_out = metal::simd_sum(au0);
        g1_out = (m_rows > 1u && bc > 1u) ? metal::simd_sum(ag1) : 0.0f;
        u1_out = (m_rows > 1u && bc > 1u) ? metal::simd_sum(au1) : 0.0f;
        g2_out = (m_rows > 2u && bc > 2u) ? metal::simd_sum(ag2) : 0.0f;
        u2_out = (m_rows > 2u && bc > 2u) ? metal::simd_sum(au2) : 0.0f;
        g3_out = (m_rows > 3u && bc > 3u) ? metal::simd_sum(ag3) : 0.0f;
        u3_out = (m_rows > 3u && bc > 3u) ? metal::simd_sum(au3) : 0.0f;
        g4_out = (m_rows > 4u && bc > 4u) ? metal::simd_sum(ag4) : 0.0f;
        u4_out = (m_rows > 4u && bc > 4u) ? metal::simd_sum(au4) : 0.0f;
        g5_out = (m_rows > 5u && bc > 5u) ? metal::simd_sum(ag5) : 0.0f;
        u5_out = (m_rows > 5u && bc > 5u) ? metal::simd_sum(au5) : 0.0f;
        g6_out = (m_rows > 6u && bc > 6u) ? metal::simd_sum(ag6) : 0.0f;
        u6_out = (m_rows > 6u && bc > 6u) ? metal::simd_sum(au6) : 0.0f;
        g7_out = (m_rows > 7u && bc > 7u) ? metal::simd_sum(ag7) : 0.0f;
        u7_out = (m_rows > 7u && bc > 7u) ? metal::simd_sum(au7) : 0.0f;
    }

    // ── HINT4L S1 shared INT8 2..M-token weight-reusing dot (static-M specialized, Gate-then-Up reg reuse, 0-ULP == M=1) ──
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
        uint m_rows,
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

        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        float ag2 = 0.0f, au2 = 0.0f, ag3 = 0.0f, au3 = 0.0f;
        float ag4 = 0.0f, au4 = 0.0f, ag5 = 0.0f, au5 = 0.0f;
        float ag6 = 0.0f, au6 = 0.0f, ag7 = 0.0f, au7 = 0.0f;

        for (uint g = half_sg; g < nb; g += 2u) {
            const uint k0 = (g << 8u) + (sub << 4u);
            const uint s_off = g * n_tot;

            metal::float4 w0, w1, w2, w3;
            metal::float4 x0, x1, x2, x3;

            // Phase 1: Gate (4 float4 weight regs)
            {
                const uint4 wqg = *reinterpret_cast<const device uint4*>(wg_row + k0);
                const float wsg = sg_col[s_off];
                ::qs_hooks::Hint8RowDecoder<256, true>::decode_u4_to_f4(wqg, w0, w1, w2, w3);

                ::qs_moeu_detail::CommonMath::load_x16_bf16(x0_row + k0, x0, x1, x2, x3);
                ag0 = metal::fma(::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3), wsg, ag0);
                if (m_rows > 1u && bc > 1u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x1_row + k0, x0, x1, x2, x3);
                    ag1 = metal::fma(::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3), wsg, ag1);
                }
                if (m_rows > 2u && bc > 2u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x2_row + k0, x0, x1, x2, x3);
                    ag2 = metal::fma(::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3), wsg, ag2);
                }
                if (m_rows > 3u && bc > 3u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x3_row + k0, x0, x1, x2, x3);
                    ag3 = metal::fma(::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3), wsg, ag3);
                }
                if (m_rows > 4u && bc > 4u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x4_row + k0, x0, x1, x2, x3);
                    ag4 = metal::fma(::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3), wsg, ag4);
                }
                if (m_rows > 5u && bc > 5u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x5_row + k0, x0, x1, x2, x3);
                    ag5 = metal::fma(::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3), wsg, ag5);
                }
                if (m_rows > 6u && bc > 6u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x6_row + k0, x0, x1, x2, x3);
                    ag6 = metal::fma(::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3), wsg, ag6);
                }
                if (m_rows > 7u && bc > 7u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x7_row + k0, x0, x1, x2, x3);
                    ag7 = metal::fma(::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3), wsg, ag7);
                }
            }

            // Phase 2: Up (reuses the EXACT same 4 float4 weight regs w0..w3!)
            {
                const uint4 wqu = *reinterpret_cast<const device uint4*>(wu_row + k0);
                const float wsu = su_col[s_off];
                ::qs_hooks::Hint8RowDecoder<256, true>::decode_u4_to_f4(wqu, w0, w1, w2, w3);

                ::qs_moeu_detail::CommonMath::load_x16_bf16(x0_row + k0, x0, x1, x2, x3);
                au0 = metal::fma(::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3), wsu, au0);
                if (m_rows > 1u && bc > 1u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x1_row + k0, x0, x1, x2, x3);
                    au1 = metal::fma(::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3), wsu, au1);
                }
                if (m_rows > 2u && bc > 2u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x2_row + k0, x0, x1, x2, x3);
                    au2 = metal::fma(::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3), wsu, au2);
                }
                if (m_rows > 3u && bc > 3u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x3_row + k0, x0, x1, x2, x3);
                    au3 = metal::fma(::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3), wsu, au3);
                }
                if (m_rows > 4u && bc > 4u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x4_row + k0, x0, x1, x2, x3);
                    au4 = metal::fma(::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3), wsu, au4);
                }
                if (m_rows > 5u && bc > 5u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x5_row + k0, x0, x1, x2, x3);
                    au5 = metal::fma(::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3), wsu, au5);
                }
                if (m_rows > 6u && bc > 6u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x6_row + k0, x0, x1, x2, x3);
                    au6 = metal::fma(::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3), wsu, au6);
                }
                if (m_rows > 7u && bc > 7u) {
                    ::qs_moeu_detail::CommonMath::load_x16_bf16(x7_row + k0, x0, x1, x2, x3);
                    au7 = metal::fma(::qs_moeu_detail::CommonMath::h4_s1_dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3), wsu, au7);
                }
            }
        }
        g0_out = metal::simd_sum(ag0);
        u0_out = metal::simd_sum(au0);
        g1_out = (m_rows > 1u && bc > 1u) ? metal::simd_sum(ag1) : 0.0f;
        u1_out = (m_rows > 1u && bc > 1u) ? metal::simd_sum(au1) : 0.0f;
        g2_out = (m_rows > 2u && bc > 2u) ? metal::simd_sum(ag2) : 0.0f;
        u2_out = (m_rows > 2u && bc > 2u) ? metal::simd_sum(au2) : 0.0f;
        g3_out = (m_rows > 3u && bc > 3u) ? metal::simd_sum(ag3) : 0.0f;
        u3_out = (m_rows > 3u && bc > 3u) ? metal::simd_sum(au3) : 0.0f;
        g4_out = (m_rows > 4u && bc > 4u) ? metal::simd_sum(ag4) : 0.0f;
        u4_out = (m_rows > 4u && bc > 4u) ? metal::simd_sum(au4) : 0.0f;
        g5_out = (m_rows > 5u && bc > 5u) ? metal::simd_sum(ag5) : 0.0f;
        u5_out = (m_rows > 5u && bc > 5u) ? metal::simd_sum(au5) : 0.0f;
        g6_out = (m_rows > 6u && bc > 6u) ? metal::simd_sum(ag6) : 0.0f;
        u6_out = (m_rows > 6u && bc > 6u) ? metal::simd_sum(au6) : 0.0f;
        g7_out = (m_rows > 7u && bc > 7u) ? metal::simd_sum(ag7) : 0.0f;
        u7_out = (m_rows > 7u && bc > 7u) ? metal::simd_sum(au7) : 0.0f;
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

    // ── oQ4e Q4-G64 S1 2..4-token weight-reusing 2-row gate+up (static-max_bc specialized, 0-ULP == M=1) ──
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
        uint max_bc,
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
            if (max_bc > 1u && bc > 1u) {
                const float sum = ::qs_moeu_detail::CommonMath::q4_load_vec16(x1_row + x_off, xv);
                r1.x += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(w_g0, xv, s_g0, b_g0, sum);
                r1.y += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(w_g1, xv, s_g1, b_g1, sum);
                r1.z += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(w_u0, xv, s_u0, b_u0, sum);
                r1.w += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(w_u1, xv, s_u1, b_u1, sum);
            }
            if (max_bc > 2u && bc > 2u) {
                const float sum = ::qs_moeu_detail::CommonMath::q4_load_vec16(x2_row + x_off, xv);
                r2.x += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(w_g0, xv, s_g0, b_g0, sum);
                r2.y += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(w_g1, xv, s_g1, b_g1, sum);
                r2.z += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(w_u0, xv, s_u0, b_u0, sum);
                r2.w += ::qs_moeu_detail::CommonMath::q4_qdot16_from_u2(w_u1, xv, s_u1, b_u1, sum);
            }
            if (max_bc > 3u && bc > 3u) {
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
        res1 = (max_bc > 1u && bc > 1u) ? metal::float4(metal::simd_sum(r1.x), metal::simd_sum(r1.y), metal::simd_sum(r1.z), metal::simd_sum(r1.w)) : metal::float4(0.0f);
        res2 = (max_bc > 2u && bc > 2u) ? metal::float4(metal::simd_sum(r2.x), metal::simd_sum(r2.y), metal::simd_sum(r2.z), metal::simd_sum(r2.w)) : metal::float4(0.0f);
        res3 = (max_bc > 3u && bc > 3u) ? metal::float4(metal::simd_sum(r3.x), metal::simd_sum(r3.y), metal::simd_sum(r3.z), metal::simd_sum(r3.w)) : metal::float4(0.0f);
    }

    // ── oQ4e Q8-G128 S1 shared 1..4-token weight-reusing 2-row gate+up (static-max_bc specialized, 0-ULP == M=1) ──
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void oq4e_s1_shared_batch4(
        QS_CONST_REF(Bindings) b,
        uint col0,
        uint k_dim,
        const device bfloat* x0_row,
        const device bfloat* x1_row,
        const device bfloat* x2_row,
        const device bfloat* x3_row,
        uint max_bc,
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
            if (max_bc > 1u && bc > 1u) {
                const float sum = ::qs_moeu_detail::CommonMath::q8_load_vec8(x1_row + x_off, xv);
                r1.x += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(w_g0, xv, s_g0, b_g0, sum);
                r1.y += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(w_g1, xv, s_g1, b_g1, sum);
                r1.z += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(w_u0, xv, s_u0, b_u0, sum);
                r1.w += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(w_u1, xv, s_u1, b_u1, sum);
            }
            if (max_bc > 2u && bc > 2u) {
                const float sum = ::qs_moeu_detail::CommonMath::q8_load_vec8(x2_row + x_off, xv);
                r2.x += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(w_g0, xv, s_g0, b_g0, sum);
                r2.y += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(w_g1, xv, s_g1, b_g1, sum);
                r2.z += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(w_u0, xv, s_u0, b_u0, sum);
                r2.w += ::qs_moeu_detail::CommonMath::q8_qdot8_from_u2(w_u1, xv, s_u1, b_u1, sum);
            }
            if (max_bc > 3u && bc > 3u) {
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
        res1 = (max_bc > 1u && bc > 1u) ? metal::float4(metal::simd_sum(r1.x), metal::simd_sum(r1.y), metal::simd_sum(r1.z), metal::simd_sum(r1.w)) : metal::float4(0.0f);
        res2 = (max_bc > 2u && bc > 2u) ? metal::float4(metal::simd_sum(r2.x), metal::simd_sum(r2.y), metal::simd_sum(r2.z), metal::simd_sum(r2.w)) : metal::float4(0.0f);
        res3 = (max_bc > 3u && bc > 3u) ? metal::float4(metal::simd_sum(r3.x), metal::simd_sum(r3.y), metal::simd_sum(r3.z), metal::simd_sum(r3.w)) : metal::float4(0.0f);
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

    // Exact 0-ULP `NaxInt8GemvCore` (`LPR = 16`) shared-down dot for hoisted `nb <= 2` weights.
    static QS_DEVICE QS_FORCEINLINE float hint8_s2_shared_tot_nb2(
        const device bfloat* act_row,
        uint lane_k_lo,
        uint4 w0_lo, uint4 w0_hi, float s0,
        uint4 w1_lo, uint4 w1_hi, float s1,
        uint nb
    ) {
        const uint lane_k_hi = lane_k_lo + 128u;
        metal::float4 x0, x1, x2, x3;
        ::qs_moeu_detail::CommonMath::load_x16_bf16(act_row + lane_k_lo, x0, x1, x2, x3);
        float acc_lo = metal::fma(::qs_moeu_detail::CommonMath::dot16_i8_u4_gemv(w0_lo, x0, x1, x2, x3), s0, 0.0f);
        ::qs_moeu_detail::CommonMath::load_x16_bf16(act_row + lane_k_hi, x0, x1, x2, x3);
        float acc_hi = metal::fma(::qs_moeu_detail::CommonMath::dot16_i8_u4_gemv(w0_hi, x0, x1, x2, x3), s0, 0.0f);
        if (nb > 1u) {
            ::qs_moeu_detail::CommonMath::load_x16_bf16(act_row + 256u + lane_k_lo, x0, x1, x2, x3);
            acc_lo = metal::fma(::qs_moeu_detail::CommonMath::dot16_i8_u4_gemv(w1_lo, x0, x1, x2, x3), s1, acc_lo);
            ::qs_moeu_detail::CommonMath::load_x16_bf16(act_row + 256u + lane_k_hi, x0, x1, x2, x3);
            acc_hi = metal::fma(::qs_moeu_detail::CommonMath::dot16_i8_u4_gemv(w1_hi, x0, x1, x2, x3), s1, acc_hi);
        }
        return ::qs_moeu_detail::CommonMath::reduce_xor8(acc_lo) +
               ::qs_moeu_detail::CommonMath::reduce_xor8(acc_hi);
    }

    // ── Parallel 64-thread `simd_ballot` Verify S2 dedup table build with strict `MAX_PARK` overflow guard ──
    // Eliminates the serial `tid==0` O(P^2) scan and 4-token-group cap across ALL M = 2..8 (`n_pairs <= 64`).
    // Overflow invariant: repeats with `pslot >= max_park` receive `pslot_tg = 0xFF` and `parked_head_tg = 0xFF`,
    // so they are NEVER added to any head's `followers_tg` bitmask and unpack for themselves (0 OOB, 0-ULP!).
    static QS_DEVICE QS_FORCEINLINE void build_dedup_table_64(
        const device uint* inds,
        const device bfloat* scores,
        uint n_pairs,
        uint max_park,
        uint sgid,
        uint lane,
        uint tid,
        threadgroup uint* ex_tg,
        threadgroup float* sc_tg,
        threadgroup uint64_t* followers_tg,
        threadgroup uchar* pslot_tg,
        threadgroup uchar* parked_head_tg,
        threadgroup uint* w0_cnt
    ) {
        // Step A: parallel load of expert IDs & routing scores
        if (tid < n_pairs) {
            ex_tg[tid] = inds[tid];
            sc_tg[tid] = float(scores[tid]);
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        // Step B: parallel scan to find each pair's earliest matching expert (`first_occ == tid` if head)
        uint first_occ = tid;
        if (tid < n_pairs) {
            const uint my_ex = ex_tg[tid];
            for (uint q = 0u; q < tid; ++q) {
                if (ex_tg[q] == my_ex) {
                    first_occ = q;
                    break;
                }
            }
        }

        // Step C: 2-warp `simd_ballot` exclusive prefix sum + strict `MAX_PARK` overflow guard
        const bool is_repeat = (tid < n_pairs) && (first_occ < tid);
        const uint w_mask = uint(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(is_repeat)));
        const uint local_r = uint(metal::popcount(w_mask & ((1u << lane) - 1u)));
        if (n_pairs > 32u) {
            if (sgid == 0u && lane == 0u) {
                w0_cnt[0] = uint(metal::popcount(w_mask));
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
        const uint pslot = (sgid == 0u || n_pairs <= 32u) ? local_r : (w0_cnt[0] + local_r);
        const bool can_park = is_repeat && (pslot < max_park);
        if (tid < n_pairs) {
            pslot_tg[tid] = can_park ? uchar(pslot) : uchar(0xFFu);
            parked_head_tg[tid] = can_park ? uchar(first_occ) : uchar(0xFFu);
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        // Step D: parallel head follower 64-bit bitmask build (only `can_park` repeats appear in bitmask!)
        if (tid < n_pairs) {
            uint64_t fmask = uint64_t(0);
            if (first_occ == tid) {
                for (uint q = tid + 1u; q < n_pairs; ++q) {
                    if (uint(parked_head_tg[q]) == tid) {
                        fmask |= (uint64_t(1) << q);
                    }
                }
            }
            followers_tg[tid] = fmask;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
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
//   - `u_meta[4]`   : `{ n_uniq, P, m_rows, 8 }`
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
//   - HINT4L: `TG = (32, 2, 1)` = 64 threads (2 cols/TG), `grid = (ceilDiv(max(INTER, NS), 2), M * 8 + 1, 1)`
//   - HINT8 : `TG = (32, 2, 1)` = 64 threads (8 cols/TG), `grid = (ceilDiv(max(INTER, NS), 8), M * 8 + 1, 1)`
//   - oQ4e  : `TG = (32, 2, 1)` = 64 threads (4 cols/TG), `grid = (ceilDiv(max(INTER, NS), 4) + 1, M * 8 + 1, 1)`
//   - `blockIdx.y == 0` : Shared expert strip (reads `W_sgu` ONCE per batch)
//   - `blockIdx.y >= 1` : Unique expert `ue = blockIdx.y - 1` (exits immediately if `ue >= n_uniq`;
//                         reads `W_gu[u_exp[ue]]` ONCE per colliding batch)
struct MoeUnifiedVerifyS1Core {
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
        #pragma clang fp reassociate(off)
        typedef typename qs_moeu_in_unwrap<typename Binding::in_t>::routed_t RoutedDecoder;
        typedef typename qs_moeu_in_unwrap<typename Binding::in_t>::shared_t SharedDecoder;
        typedef typename qs_moeu_store_unwrap<typename Binding::store_t>::mid_t MidEpilogue;

        static_assert(
            SharedDecoder::kPack == RoutedDecoder::kPack,
            "Verify S1 RoutedDecoder and SharedDecoder must belong to the same pack"
        );

        (void)p;
        const uint m_rows = tnx_fc_moeu_s1_m;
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

                for (uint p0 = p_lo; p0 < p_hi; p0 += m_rows) {
                    const uint rem = p_hi - p0;
                    const uint bc = (rem < m_rows) ? rem : m_rows;
                    const uint id0 = is_shared ? (p0 + 0u) : b.qs__op_u_pairs[p0 + 0u];
                    const uint id1 = (m_rows > 1u && bc > 1u) ? (is_shared ? (p0 + 1u) : b.qs__op_u_pairs[p0 + 1u]) : id0;
                    const uint id2 = (m_rows > 2u && bc > 2u) ? (is_shared ? (p0 + 2u) : b.qs__op_u_pairs[p0 + 2u]) : id0;
                    const uint id3 = (m_rows > 3u && bc > 3u) ? (is_shared ? (p0 + 3u) : b.qs__op_u_pairs[p0 + 3u]) : id0;
                    const uint id4 = (m_rows > 4u && bc > 4u) ? (is_shared ? (p0 + 4u) : b.qs__op_u_pairs[p0 + 4u]) : id0;
                    const uint id5 = (m_rows > 5u && bc > 5u) ? (is_shared ? (p0 + 5u) : b.qs__op_u_pairs[p0 + 5u]) : id0;
                    const uint id6 = (m_rows > 6u && bc > 6u) ? (is_shared ? (p0 + 6u) : b.qs__op_u_pairs[p0 + 6u]) : id0;
                    const uint id7 = (m_rows > 7u && bc > 7u) ? (is_shared ? (p0 + 7u) : b.qs__op_u_pairs[p0 + 7u]) : id0;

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
                            ::qs_moeu_verify_detail::BatchHelpers::hint8_s1_shared_batch8(
                                wg_row, wu_row, s_base + size_t(col), s_base + size_t(dim_lim + col),
                                n_tot, k_dim, x0, x1, x2, x3, x4, x5, x6, x7, m_rows, bc, lane_in_row,
                                g0, u0, g1, u1, g2, u2, g3, u3, g4, u4, g5, u5, g6, u6, g7, u7
                            );
                        } else if (bc == 1u) {
                            RoutedDecoder::s1_gate_up_1tok(b, exp_id, col, inter, k_dim, x0, lane_in_row, g0, u0);
                        } else {
                            ::qs_moeu_verify_detail::BatchHelpers::hint8_s1_batch8(
                                wg_row, wu_row, s_base + size_t(col), s_base + size_t(dim_lim + col),
                                n_tot, k_dim, x0, x1, x2, x3, x4, x5, x6, x7, m_rows, bc, lane_in_row,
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
                        if (m_rows > 1u && bc > 1u) store_sw(id1, g1, u1);
                        if (m_rows > 2u && bc > 2u) store_sw(id2, g2, u2);
                        if (m_rows > 3u && bc > 3u) store_sw(id3, g3, u3);
                        if (m_rows > 4u && bc > 4u) store_sw(id4, g4, u4);
                        if (m_rows > 5u && bc > 5u) store_sw(id5, g5, u5);
                        if (m_rows > 6u && bc > 6u) store_sw(id6, g6, u6);
                        if (m_rows > 7u && bc > 7u) store_sw(id7, g7, u7);
                    }
                }
            } else {
                // HINT4L: TG = (32, 2, 1), 32 lanes/col -> 1 `(gate, up)` pair/SG = 2 cols/TG (`4,352 TGs` at M=2).
                const uint col = (tile_x << 1u) + sgid;
                if (col >= dim_lim) return;

                const uint nb = k_dim >> 8u;
                const uint k_half = k_dim >> 1u;
                const uint n_tot = dim_lim << 1u;

                for (uint p0 = p_lo; p0 < p_hi; p0 += m_rows) {
                    const uint rem = p_hi - p0;
                    const uint bc = (rem < m_rows) ? rem : m_rows;
                    const uint id0 = is_shared ? (p0 + 0u) : b.qs__op_u_pairs[p0 + 0u];
                    const uint id1 = (m_rows > 1u && bc > 1u) ? (is_shared ? (p0 + 1u) : b.qs__op_u_pairs[p0 + 1u]) : id0;
                    const uint id2 = (m_rows > 2u && bc > 2u) ? (is_shared ? (p0 + 2u) : b.qs__op_u_pairs[p0 + 2u]) : id0;
                    const uint id3 = (m_rows > 3u && bc > 3u) ? (is_shared ? (p0 + 3u) : b.qs__op_u_pairs[p0 + 3u]) : id0;
                    const uint id4 = (m_rows > 4u && bc > 4u) ? (is_shared ? (p0 + 4u) : b.qs__op_u_pairs[p0 + 4u]) : id0;
                    const uint id5 = (m_rows > 5u && bc > 5u) ? (is_shared ? (p0 + 5u) : b.qs__op_u_pairs[p0 + 5u]) : id0;
                    const uint id6 = (m_rows > 6u && bc > 6u) ? (is_shared ? (p0 + 6u) : b.qs__op_u_pairs[p0 + 6u]) : id0;
                    const uint id7 = (m_rows > 7u && bc > 7u) ? (is_shared ? (p0 + 7u) : b.qs__op_u_pairs[p0 + 7u]) : id0;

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
                                col, ns, k_dim, x0, x1, x2, x3, x4, x5, x6, x7, m_rows, bc, lane,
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
                                x0, x1, x2, x3, x4, x5, x6, x7, m_rows, bc, lane,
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
                        if (m_rows > 1u && bc > 1u) store_sw(id1, g1, u1);
                        if (m_rows > 2u && bc > 2u) store_sw(id2, g2, u2);
                        if (m_rows > 3u && bc > 3u) store_sw(id3, g3, u3);
                        if (m_rows > 4u && bc > 4u) store_sw(id4, g4, u4);
                        if (m_rows > 5u && bc > 5u) store_sw(id5, g5, u5);
                        if (m_rows > 6u && bc > 6u) store_sw(id6, g6, u6);
                        if (m_rows > 7u && bc > 7u) store_sw(id7, g7, u7);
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

            const uint max_bc = (m_rows < 4u) ? m_rows : 4u;
            for (uint p0 = p_lo; p0 < p_hi; p0 += max_bc) {
                const uint rem = p_hi - p0;
                const uint bc = (rem < max_bc) ? rem : max_bc;
                const uint id0 = is_shared ? (p0 + 0u) : b.qs__op_u_pairs[p0 + 0u];
                const uint id1 = (max_bc > 1u && bc > 1u) ? (is_shared ? (p0 + 1u) : b.qs__op_u_pairs[p0 + 1u]) : id0;
                const uint id2 = (max_bc > 2u && bc > 2u) ? (is_shared ? (p0 + 2u) : b.qs__op_u_pairs[p0 + 2u]) : id0;
                const uint id3 = (max_bc > 3u && bc > 3u) ? (is_shared ? (p0 + 3u) : b.qs__op_u_pairs[p0 + 3u]) : id0;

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
                            b, col0, k_dim, x0, x1, x2, x3, max_bc, bc, lane, r0, r1, r2, r3
                        );
                    } else if (bc == 1u) {
                        r0 = RoutedDecoder::s1_gate_up_2rows(b, exp_id, col0, inter, k_dim, x0, lane);
                    } else {
                        ::qs_moeu_verify_detail::BatchHelpers::oq4e_s1_routed_batch4(
                            b, exp_id, col0, inter, k_dim, x0, x1, x2, x3, max_bc, bc, lane, r0, r1, r2, r3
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
                    if (max_bc > 1u && bc > 1u) store_pair(id1, r1);
                    if (max_bc > 2u && bc > 2u) store_pair(id2, r2);
                    if (max_bc > 3u && bc > 3u) store_pair(id3, r3);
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
        if constexpr (qs_moeu_in_unwrap<typename Binding::in_t>::routed_t::kPack == ::qs_moeu_detail::kPackOq4e) {
            return qs_moeu_in_unwrap<typename Binding::in_t>::routed_t::kVerifyS2SmemBytes;
        } else {
            return qs_moeu_store_unwrap<typename Binding::store_t>::store_t::kVerifyS2HintSmemBytes;
        }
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
        (void)p;
        typedef typename qs_moeu_in_unwrap<typename Binding::in_t>::routed_t RoutedDecoder;
        typedef typename qs_moeu_in_unwrap<typename Binding::in_t>::shared_t SharedDecoder;
        typedef typename qs_moeu_store_unwrap<typename Binding::store_t>::store_t StoreT;

        static_assert(
            SharedDecoder::kPack == RoutedDecoder::kPack,
            "Verify S2 RoutedDecoder and SharedDecoder must belong to the same pack"
        );

        constexpr uint TOPK = 8u;
        const uint m_rows = tnx_fc_moeu_s2_m;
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
            // HINT8 Verify S2: TG = 64 (2 SGs x 4 cols = 8 cols/TG -> 256 TGs at H=2048).
            // Parallel 64-thread `simd_ballot` dedup table + `MAX_PARK` parking with overflow fallback
            // (`24` for M=2..4, `56` for M=5..8).
            constexpr uint MAX_PARK = StoreT::kVerifyS2MaxPark;
            threadgroup uint* ex_tg = reinterpret_cast<threadgroup uint*>(smem);
            threadgroup float* sc_tg = reinterpret_cast<threadgroup float*>(smem + 256u);
            threadgroup uint64_t* followers_tg = reinterpret_cast<threadgroup uint64_t*>(smem + 512u);
            threadgroup uchar* pslot_tg = reinterpret_cast<threadgroup uchar*>(smem + 1024u);
            threadgroup uchar* parked_head_tg = reinterpret_cast<threadgroup uchar*>(smem + 1088u);
            threadgroup uint* w0_cnt = reinterpret_cast<threadgroup uint*>(smem + 1152u);
            threadgroup float* parked = reinterpret_cast<threadgroup float*>(smem + 1280u);

            ::qs_moeu_verify_detail::BatchHelpers::build_dedup_table_64(
                b.qs__op_inds, scores, n_pairs, MAX_PARK, sgid, lane, tid,
                ex_tg, sc_tg, followers_tg, pslot_tg, parked_head_tg, w0_cnt
            );

            const uint row_in_sg = lane >> 3u;
            const uint lane_in_row = lane & 7u;
            const uint col = (QS_BLOCK_IDX_X() << 3u) + (sgid << 2u) + row_in_sg;
            if (col >= h_dim) return;

            const uint nb = inter >> 8u;
            const uint nb_s = ns >> 8u;
            const uint lane_k = lane_in_row << 5u;
            const uint lane_k_lo = lane_in_row << 4u;

            // Hoist W_sdn ONCE across all M = 2..8 tokens when nb_s <= 2 (served NS = 512 -> nb_s = 2),
            // using exact 16-lane `NaxInt8GemvCore` layout (`lane_k_lo`, `lane_k_lo + 128`).
            uint4 ws0_lo = uint4(0u), ws0_hi = uint4(0u), ws1_lo = uint4(0u), ws1_hi = uint4(0u);
            float ss0 = 0.0f, ss1 = 0.0f;
            if (nb_s <= 2u) {
                const device int8_t* w_srow = reinterpret_cast<const device int8_t*>(b.qs__op_w_sdn) + size_t(col) * size_t(ns);
                const device float* s_sbase = reinterpret_cast<const device float*>(b.qs__op_ws_sdn) + size_t(col);
                ws0_lo = *reinterpret_cast<const device uint4*>(w_srow + lane_k_lo);
                ws0_hi = *reinterpret_cast<const device uint4*>(w_srow + lane_k_lo + 128u);
                ss0 = s_sbase[0];
                if (nb_s > 1u) {
                    ws1_lo = *reinterpret_cast<const device uint4*>(w_srow + 256u + lane_k_lo);
                    ws1_hi = *reinterpret_cast<const device uint4*>(w_srow + 256u + lane_k_lo + 128u);
                    ss1 = s_sbase[h_dim];
                }
            }

            const device int8_t* w_base = reinterpret_cast<const device int8_t*>(b.qs__op_w_q);
            const device float* s_base = reinterpret_cast<const device float*>(b.qs__op_w_s);

            for (uint tok = 0u; tok < m_rows; ++tok) {
                const device bfloat* sh_act = act_in + shared_act_base + size_t(tok) * size_t(ns);
                const float sh_tot = (nb_s <= 2u)
                    ? ::qs_moeu_verify_detail::BatchHelpers::hint8_s2_shared_tot_nb2(
                        sh_act, lane_k_lo, ws0_lo, ws0_hi, ss0, ws1_lo, ws1_hi, ss1, nb_s
                    )
                    : SharedDecoder::s2_shared_tot(b, col, h_dim, ns, sh_act, lane_in_row);

                float total = 0.0f;
                for (uint s = 0u; s < TOPK; ++s) {
                    const uint pair = (tok << 3u) + s;
                    const uint pslot = uint(pslot_tg[pair]);
                    float acc = 0.0f;
                    if (pslot != 0xFFu) {
                        acc = parked[(pslot << 6u) + tid];
                    } else {
                        const uint ex = ex_tg[pair];
                        uint64_t fm = followers_tg[pair];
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
                                while (fm != uint64_t(0)) {
                                    const uint q = uint(metal::ctz(fm));
                                    fm &= (fm - uint64_t(1));
                                    const uint qslot = uint(pslot_tg[q]);
                                    parked[(qslot << 6u) + tid] =
                                        ::qs_moeu_verify_detail::BatchHelpers::hint8_s2_dot_nb2(
                                            act_in + size_t(q) * size_t(inter), lane_k, w00, w01, sc0, w10, w11, sc1, nb
                                        );
                                }
                            } else {
                                acc = RoutedDecoder::s2_routed_lane_acc(
                                    b, ex, col, h_dim, inter, act_in + size_t(pair) * size_t(inter), lane_in_row
                                );
                                while (fm != uint64_t(0)) {
                                    const uint q = uint(metal::ctz(fm));
                                    fm &= (fm - uint64_t(1));
                                    const uint qslot = uint(pslot_tg[q]);
                                    parked[(qslot << 6u) + tid] = RoutedDecoder::s2_routed_lane_acc(
                                        b, ex, col, h_dim, inter, act_in + size_t(q) * size_t(inter), lane_in_row
                                    );
                                }
                            }
                        } else {
                            while (fm != uint64_t(0)) {
                                const uint q = uint(metal::ctz(fm));
                                fm &= (fm - uint64_t(1));
                                const uint qslot = uint(pslot_tg[q]);
                                parked[(qslot << 6u) + tid] = 0.0f;
                            }
                        }
                    }
                    if (ex_tg[pair] < e_dim) {
                        total = metal::fma(sc_tg[pair], acc, total);
                    }
                }
                total = ::qs_moeu_detail::CommonMath::reduce_xor8(total);
                if (lane_in_row == 0u) {
                    const float sg_w = ::qs_moeu_detail::CommonMath::sigmoid_f32(float(gate[tok]));
                    out[size_t(tok) * size_t(h_dim) + size_t(col)] = bfloat(total + sg_w * float(bfloat(sh_tot)));
                }
            }
        } else if constexpr (RoutedDecoder::kPack == ::qs_moeu_detail::kPackHint4l) {
            // HINT4L Verify S2: TG = 64 (2 SGs x 1 col = 2 cols/TG -> 1,024 TGs at H=2048!), ZERO LUT SMEM!
            // Uses `constant float TNX_MOEU_HINT4_LUT_G16_F32[256]`, parallel 64-thread `simd_ballot` dedup table,
            // and `MAX_PARK` parking with overflow fallback (`24` -> 7.25 KiB for M=2..4; `56` -> 15.25 KiB < 16 KiB for M=5..8).
            constexpr uint MAX_PARK = StoreT::kVerifyS2MaxPark;
            threadgroup uint* ex_tg = reinterpret_cast<threadgroup uint*>(smem);
            threadgroup float* sc_tg = reinterpret_cast<threadgroup float*>(smem + 256u);
            threadgroup uint64_t* followers_tg = reinterpret_cast<threadgroup uint64_t*>(smem + 512u);
            threadgroup uchar* pslot_tg = reinterpret_cast<threadgroup uchar*>(smem + 1024u);
            threadgroup uchar* parked_head_tg = reinterpret_cast<threadgroup uchar*>(smem + 1088u);
            threadgroup uint* w0_cnt = reinterpret_cast<threadgroup uint*>(smem + 1152u);
            threadgroup float* parked = reinterpret_cast<threadgroup float*>(smem + 1280u);

            ::qs_moeu_verify_detail::BatchHelpers::build_dedup_table_64(
                b.qs__op_inds, scores, n_pairs, MAX_PARK, sgid, lane, tid,
                ex_tg, sc_tg, followers_tg, pslot_tg, parked_head_tg, w0_cnt
            );

            const uint col = (QS_BLOCK_IDX_X() << 1u) + sgid;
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
                    const uint pslot = uint(pslot_tg[pair]);
                    float expert_acc = 0.0f;
                    if (pslot != 0xFFu) {
                        expert_acc = parked[(pslot << 6u) + tid];
                    } else {
                        const uint ex = ex_tg[pair];
                        uint64_t fm = followers_tg[pair];
                        if (ex < e_dim) {
                            if (nb <= 2u && half_sg < nb) {
                                const size_t row = size_t(ex) * size_t(h_dim) + size_t(col);
                                const device uchar* w_row = w_base + row * size_t(inter >> 1u);
                                const uint2 pw = *reinterpret_cast<const device uint2*>(w_row + (k0_s >> 1u));
                                const ulong m64 = ms_base[row * size_t(nb) + size_t(half_sg)];
                                const float ws = ws_base[row * size_t(nb) + size_t(half_sg)];
                                const uint m4 = uint((m64 >> (sub << 2u)) & 0xFul);
                                metal::float4 r0, r1, r2, r3;
                                ::qs_moeu_detail::CommonMath::h4_s1_decode16_const_f32(pw, m4, r0, r1, r2, r3);
                                expert_acc = ::qs_moeu_detail::CommonMath::h4_s2_product(
                                    act_in + size_t(pair) * size_t(inter) + k0_s, r0, r1, r2, r3, ws
                                );
                                while (fm != uint64_t(0)) {
                                    const uint q = uint(metal::ctz(fm));
                                    fm &= (fm - uint64_t(1));
                                    const uint qslot = uint(pslot_tg[q]);
                                    parked[(qslot << 6u) + tid] =
                                        ::qs_moeu_detail::CommonMath::h4_s2_product(
                                            act_in + size_t(q) * size_t(inter) + k0_s, r0, r1, r2, r3, ws
                                        );
                                }
                            } else if (nb > 2u) {
                                expert_acc = RoutedDecoder::s2_routed_lane_acc_const(
                                    b, ex, col, h_dim, inter, act_in + size_t(pair) * size_t(inter), half_sg, sub
                                );
                                while (fm != uint64_t(0)) {
                                    const uint q = uint(metal::ctz(fm));
                                    fm &= (fm - uint64_t(1));
                                    const uint qslot = uint(pslot_tg[q]);
                                    parked[(qslot << 6u) + tid] = RoutedDecoder::s2_routed_lane_acc_const(
                                        b, ex, col, h_dim, inter, act_in + size_t(q) * size_t(inter), half_sg, sub
                                    );
                                }
                            } else {
                                while (fm != uint64_t(0)) {
                                    const uint q = uint(metal::ctz(fm));
                                    fm &= (fm - uint64_t(1));
                                    const uint qslot = uint(pslot_tg[q]);
                                    parked[(qslot << 6u) + tid] = 0.0f;
                                }
                            }
                        } else {
                            while (fm != uint64_t(0)) {
                                const uint q = uint(metal::ctz(fm));
                                fm &= (fm - uint64_t(1));
                                const uint qslot = uint(pslot_tg[q]);
                                parked[(qslot << 6u) + tid] = 0.0f;
                            }
                        }
                    }
                    if (ex_tg[pair] < e_dim) {
                        tok_acc = metal::fma(expert_acc, sc_tg[pair], tok_acc);
                    }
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
