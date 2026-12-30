// SPDX-License-Identifier: Apache-2.0
// Single-owner register-only 32-lane Router Softmax + Top-8 inline prologue for
// `MoeUnifiedDecodeS1Core` across all 3 Qwen4 packs (HINT8, HINT4L, oQ4e).
//
// ZERO threadgroup SRAM (`0 B`), ZERO threadgroup barriers, ZERO stack allocas (`0`),
// ZERO raw non-finite-unsafe calls (`qs_nonfinite.h` compliant):
//   - HINT mode (`kAscending = false`, `MoeS1RouterHintPrologue`):
//       Exact 0-ULP bit-exact match to `MoeRouterSoftmaxCore` (`moe_router_softmax_core.qkh.hpp`,
//       `E <= 256, K = 8, BF16, NORM = 1`):
//         * Descending `(bf16_prob, idx)` order, highest expert index wins ties (stock MLX 0.33.0)
//         * Exact `VT = 64, SIMDS = 2` reduction tree (`0.0f + e.x + e.y + e.z + e.w`, `simd_sum`)
//         * Exact `qs_isfinite(snorm)` fallback (`myidx = e_dim - 1`, `v_last` via `logits_row[e_dim - 1u]`)
//         * Exact ascending BF16-rounded sum `tot` + `w / float(bfloat(tot))` -> `bfloat`
//   - oQ4e mode (`kAscending = true`, `MoeS1RouterOq4ePrologue`):
//       Exact 0-ULP bit-exact match to `MoeRouterTopkMlxCore` (`qwen4_moe_router_topk_mlx_bf16`,
//       `E <= 256, K = 8, BF16`):
//         * Ascending `(bf16_prob, idx)` order, highest expert index wins ties (stock MLX 0.33.0)
//         * Exact `simd_sum(((e.x + e.y) + e.z) + e.w)` + `1.0f / (pg0 + pg1)`
//         * Exact ascending BF16-rounded sum `total` + `prob / total` -> `bfloat`
//
// Single-writer guarantee (zero data races):
//   - Exactly ONE simdgroup per token (`tile_x == 0 && slot == 0 && sgid == 0`, `lane < 8`)
//     writes `inds[tok * 8 + lane]` (u32) and `scores[tok * 8 + lane]` (bf16) to global memory,
//     synchronized before S2 by the existing S1 -> S2 (or S1 -> MidFwht -> S2) barrier.
//   - Non-writer simdgroups (`!(tile_x == 0 && slot == 0 && sgid == 0)`) stop early after
//     `slot + 1` (HINT) or `8 - slot` (oQ4e) selection rounds (average 4.5 rounds instead of 8)
//     and skip the `tot` normalization / division / global stores completely.
//   - Slice 8 (`is_shared`) never invokes this prologue (zero wasted ALU on shared-expert TGs).

#ifndef QS_MOE_ROUTER_TOPK_INLINE_QKH_HPP
#define QS_MOE_ROUTER_TOPK_INLINE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

namespace qs_moeu_router_detail {

struct RouterTopkInline {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE float max4_nan(metal::float4 v) {
        float m = v.x;
        m = (v.y > m) ? v.y : m;
        m = (v.z > m) ? v.z : m;
        m = (v.w > m) ? v.w : m;
        const bool has_nan = qs_isnan_f32(v.x) | qs_isnan_f32(v.y) | qs_isnan_f32(v.z) | qs_isnan_f32(v.w);
        return has_nan ? qs_qnan_f32() : m;
    }

    static QS_DEVICE QS_FORCEINLINE uint4 max_u4(uint4 a, uint4 b) {
        return uint4(
            qs_max_u32(a.x, b.x),
            qs_max_u32(a.y, b.y),
            qs_max_u32(a.z, b.z),
            qs_max_u32(a.w, b.w));
    }

    static QS_DEVICE QS_FORCEINLINE uint simd_max_u32(uint v) {
        // Zero-overhead wrapper around `metal::simd_max(uint)` via `qs_nonfinite.h::qs_simd_absmax_f32`.
        return qs_f32_to_bits(qs_simd_absmax_f32(v));
    }

    static QS_DEVICE QS_FORCEINLINE metal::float4 load4_logits(
        const constant bfloat* logits_row,
        uint base_e,
        uint e_dim
    ) {
        if (e_dim == 256u) {
            const constant uint2* l4 = reinterpret_cast<const constant uint2*>(logits_row);
            return metal::float4(as_type<metal::vec<bfloat, 4>>(l4[base_e >> 2u]));
        }
        metal::float4 v = metal::float4(-INFINITY);
        if (base_e + 4u <= e_dim) {
            return metal::float4(
                float(logits_row[base_e + 0u]),
                float(logits_row[base_e + 1u]),
                float(logits_row[base_e + 2u]),
                float(logits_row[base_e + 3u]));
        }
        if (base_e + 0u < e_dim) v.x = float(logits_row[base_e + 0u]);
        if (base_e + 1u < e_dim) v.y = float(logits_row[base_e + 1u]);
        if (base_e + 2u < e_dim) v.z = float(logits_row[base_e + 2u]);
        return v;
    }

    static QS_DEVICE QS_FORCEINLINE uint4 pack_keys4(metal::float4 p, uint base_e, uint e_dim) {
        const uint4 idx = uint4(base_e, base_e + 1u, base_e + 2u, base_e + 3u);
        const uint4 bits = uint4(
            as_type<ushort>(static_cast<bfloat>(p.x)),
            as_type<ushort>(static_cast<bfloat>(p.y)),
            as_type<ushort>(static_cast<bfloat>(p.z)),
            as_type<ushort>(static_cast<bfloat>(p.w)));
        const uint4 k = ((bits + 1u) << 8u) | idx;
        if (e_dim == 256u) return k;
        return metal::select(uint4(0u), k, idx < e_dim);
    }

    template <bool kAscending, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint compute_topk8_and_select(
        QS_CONST_REF(Bindings) b,
        uint tok,
        uint slot,
        uint e_dim,
        uint lane,
        bool write_out
    ) {
        constexpr uint NK = 8u;
        const constant bfloat* logits_row =
            reinterpret_cast<const constant bfloat*>(b.qs__op_r_logits) + size_t(tok) * size_t(e_dim);
        const uint base0 = lane << 2u;
        const uint base1 = 128u + base0;
        const metal::float4 v0 = load4_logits(logits_row, base0, e_dim);
        const metal::float4 v1 = load4_logits(logits_row, base1, e_dim);

        if constexpr (!kAscending) {
            // Exact HINT8/HINT4L `MoeRouterSoftmaxCore` exp + sum tree (`VT=64, SIMDS=2`),
            // compact rolled form (single unified Top-8 loop, 0-ULP identical).
            const float smax = qs_simd_max_nan_f32(qs_max_nan_f32(max4_nan(v0), max4_nan(v1)));
            metal::float4 e0 = metal::float4(0.0f), e1 = metal::float4(0.0f);
            float pg0 = 0.0f, pg1 = 0.0f;
            #pragma clang loop unroll(disable)
            for (uint h = 0u; h < 2u; ++h) {
                const metal::float4 vh = (h == 0u) ? v0 : v1;
                const metal::float4 eh = metal::float4(
                    metal::fast::exp(vh.x - smax),
                    metal::fast::exp(vh.y - smax),
                    metal::fast::exp(vh.z - smax),
                    metal::fast::exp(vh.w - smax));
                float acc_h = 0.0f;
                acc_h += eh.x;
                acc_h += eh.y;
                acc_h += eh.z;
                acc_h += eh.w;
                const float pgh = metal::simd_sum(acc_h);
                if (h == 0u) { e0 = eh; pg0 = pgh; } else { e1 = eh; pg1 = pgh; }
            }
            const float lane_sum = (lane == 0u) ? pg0 : ((lane == 1u) ? pg1 : 0.0f);
            const float snorm = 1.0f / metal::simd_sum(lane_sum);

            uint4 k0 = uint4(0u), k1 = uint4(0u);
            #pragma clang loop unroll(disable)
            for (uint h = 0u; h < 2u; ++h) {
                const uint4 kh = pack_keys4(((h == 0u) ? e0 : e1) * snorm, (h == 0u) ? base0 : base1, e_dim);
                if (h == 0u) k0 = kh; else k1 = kh;
            }

            const uint n_rounds = write_out ? NK : (slot + 1u);
            uint mykey = 0u;
            uint last_best = 0u;
            #pragma clang loop unroll(disable)
            for (uint r = 0u; r < n_rounds; ++r) {
                const uint4 m = max_u4(k0, k1);
                const uint best = simd_max_u32(qs_max_u32(qs_max_u32(m.x, m.y), qs_max_u32(m.z, m.w)));
                k0 = metal::select(k0, uint4(0u), k0 == best);
                k1 = metal::select(k1, uint4(0u), k1 == best);
                last_best = best;
                if (write_out && lane == r) mykey = best;
            }

            const bool fin_norm = qs_isfinite(snorm);
            if (write_out) {
                const uint myidx = fin_norm ? (mykey & 255u) : (e_dim - 1u);
                float w = 0.0f;
                if (lane < NK) {
                    if (fin_norm) {
                        w = float(as_type<bfloat>(ushort((mykey >> 8u) - 1u)));
                    } else {
                        const float v_last = float(logits_row[e_dim - 1u]);
                        w = float(static_cast<bfloat>(metal::fast::exp(v_last - smax) * snorm));
                    }
                }
                float tot = 0.0f;
                #pragma clang loop unroll(disable)
                for (uint j = 0u; j < NK; ++j) {
                    tot = float(static_cast<bfloat>(metal::simd_shuffle(w, ushort(j)) + tot));
                }
                w = w / float(static_cast<bfloat>(tot));
                if (lane < NK) {
                    const size_t obase = size_t(tok) * size_t(NK) + size_t(lane);
                    b.qs__op_inds[obase] = myidx;
                    reinterpret_cast<device bfloat*>(b.qs__op_scores)[obase] = static_cast<bfloat>(w);
                }
                return metal::simd_shuffle(myidx, ushort(0));
            }
            return fin_norm ? (last_best & 255u) : (e_dim - 1u);
        } else {
            const float mg0 = qs_simd_max_nan_f32(max4_nan(v0));
            const float mg1 = qs_simd_max_nan_f32(max4_nan(v1));
            const float smax = qs_max_nan_f32(mg0, mg1);

            // Exact oQ4e `MoeRouterTopkMlxCore` exp + sum tree (preserved byte-exact for oQ4e AIR pin).
            const metal::float4 e0 = metal::fast::exp(v0 - smax);
            const metal::float4 e1 = metal::fast::exp(v1 - smax);
            const float pg0 = metal::simd_sum(((e0.x + e0.y) + e0.z) + e0.w);
            const float pg1 = metal::simd_sum(((e1.x + e1.y) + e1.z) + e1.w);
            const float snorm = 1.0f / (pg0 + pg1);

            uint4 k0 = pack_keys4(e0 * snorm, base0, e_dim);
            uint4 k1 = pack_keys4(e1 * snorm, base1, e_dim);

            if (write_out) {
                uint mykey = 0u;
                for (uint r = 0u; r < NK; ++r) {
                    const uint4 m = max_u4(k0, k1);
                    const uint best = simd_max_u32(qs_max_u32(qs_max_u32(m.x, m.y), qs_max_u32(m.z, m.w)));
                    k0 = metal::select(k0, uint4(0u), k0 == best);
                    k1 = metal::select(k1, uint4(0u), k1 == best);
                    const uint dst_lane = NK - 1u - r;
                    if (lane == dst_lane) mykey = best;
                }
                const uint myidx = mykey & 255u;
                const float prob = float(as_type<bfloat>(ushort((mykey >> 8u) - 1u)));
                float total = 0.0f;
                for (uint j = 0u; j < NK; ++j) {
                    total = float(static_cast<bfloat>(metal::simd_shuffle(prob, ushort(j)) + total));
                }
                if (lane < NK) {
                    const size_t obase = size_t(tok) * size_t(NK) + size_t(lane);
                    b.qs__op_inds[obase] = myidx;
                    reinterpret_cast<device bfloat*>(b.qs__op_scores)[obase] = static_cast<bfloat>(prob / total);
                }
                return metal::simd_shuffle(myidx, ushort(0));
            }

            const uint n_rounds = NK - slot;
            uint last_best = 0u;
            for (uint r = 0u; r < n_rounds; ++r) {
                const uint4 m = max_u4(k0, k1);
                const uint best = simd_max_u32(qs_max_u32(qs_max_u32(m.x, m.y), qs_max_u32(m.z, m.w)));
                k0 = metal::select(k0, uint4(0u), k0 == best);
                k1 = metal::select(k1, uint4(0u), k1 == best);
                last_best = best;
            }
            return last_best & 255u;
        }
    }
#endif
};

} // namespace qs_moeu_router_detail

namespace qs_hooks {

/// Zero-size KGDAG prologue hook for fused-router HINT8 & HINT4L Stage-1 (descending order).
struct MoeS1RouterHintPrologue {
    QS_STATIC_CONSTEXPR bool kFusedRouter = true;
    QS_STATIC_CONSTEXPR bool kAscending = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint resolve_exp_id(
        QS_CONST_REF(Bindings) b,
        uint tok,
        uint slot,
        uint pair,
        uint e_dim,
        uint lane,
        bool write_out
    ) {
        (void)pair;
        return ::qs_moeu_router_detail::RouterTopkInline::compute_topk8_and_select<false>(b, tok, slot, e_dim, lane, write_out);
    }
#endif
};

/// Zero-size KGDAG prologue hook for fused-router oQ4e Stage-1 (ascending stock MLX order).
struct MoeS1RouterOq4ePrologue {
    QS_STATIC_CONSTEXPR bool kFusedRouter = true;
    QS_STATIC_CONSTEXPR bool kAscending = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint resolve_exp_id(
        QS_CONST_REF(Bindings) b,
        uint tok,
        uint slot,
        uint pair,
        uint e_dim,
        uint lane,
        bool write_out
    ) {
        (void)pair;
        return ::qs_moeu_router_detail::RouterTopkInline::compute_topk8_and_select<true>(b, tok, slot, e_dim, lane, write_out);
    }
#endif
};

} // namespace qs_hooks

#endif // QS_MOE_ROUTER_TOPK_INLINE_QKH_HPP
