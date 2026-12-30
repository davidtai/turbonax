// SPDX-License-Identifier: Apache-2.0
// Single-owner split-attention non-finite contract (`QsSplitAttnRule`).
//
// Shared across `groups/qsa` and `groups/attn` so every split-KV attention producer and
// merge enforces one canonical state encoding and one finish rule:
//   1. Producer store (`canonical_ml_simd`, `canonical_ml_sg4`, `canonical_ml_qrow`,
//      `poison_zero_sum_simd`, `finish_rcp_qrow`):
//        - Normal active split (finite `l > 0`, finite `m`): `(m, l)` with zero query-scan cost.
//        - Empty split (`!any_visible` after masking, or finite `l == 0` with finite query):
//          `(-INFINITY, 0.0f)`.
//        - Poisoned / invalid split (non-finite `m` or `l`, `l < 0`, active non-finite `m`, or
//          `any_visible && l == 0.0f` with a non-finite query element): `(-INFINITY, qNaN)`.
//        - The raw 2-arg `canonical_ml_checked(m, l)` is `private:` so no producer can omit
//          post-mask visibility and lazy query-non-finite poisoning.
//   2. Merge validation & denominator (`ml_bad`, `ml_ok`, `merge_denom`):
//        - Producer-backed merges (`QsaDecodeMergeCore`, `QsaDecodeMergeGateCore`,
//          `SparseDecodeMergeCore`) accumulate `Z += w * l` unconditionally over all splits so
//          producer-marked `(-INFINITY, qNaN)` propagates naturally via `0 * qNaN = NaN` with
//          zero per-split checks in the `sg == 0` barrier path; `merge_denom(z, true)` turns
//          non-finite `z` into `qNaN`.
//        - Direct-merge unserved paths (`QsaSmallSMergeCore`, `AttnLaneMergeBf16Core`)
//          additionally check `ml_ok(m, l)` using bitwise IEEE-754 ops (zero selects, safe
//          under safe and fast math modes) to catch non-canonical `(l == 0, m == NaN)`,
//          `(l > 0, m non-finite)`, and `l < 0` or non-finite.
//   3. Merge finish (`finish`, `finish_rcp`):
//        - An empty split is `(-INFINITY, 0.0f)` while a poisoned split is `(-INFINITY, qNaN)`.
//          When any split is active (`l > 0`), the max split has `w = 1` so `Z > 0`; when any
//          split is poisoned, `Z` is `NaN`; `Z == 0.0f` holds iff every split is empty.
//        - `finish(num, denom)` returns `0.0f` on `denom == 0.0f` (v1 reference for an empty
//          head) and `num / denom` otherwise (so `Z == qNaN` or non-finite `num` yields `NaN`).
//        - A merge may skip `pacc` accumulation only when `l == 0.0f` (never on `w == 0.0f`, F4).

#ifndef QS_COMMON_SPLIT_ATTN_NONFINITE_QKH_HPP
#define QS_COMMON_SPLIT_ATTN_NONFINITE_QKH_HPP

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct QsSplitAttnRule {
    struct MlPair {
        float m;
        float l;
    };

    /// Tag for post-reduction uniform `(m, l)` passed to producer canonicalization entry points.
    struct ReducedMl {
        float m;
        float l;
    };

    static QS_DEVICE QS_FORCEINLINE ReducedMl reduced_ml(float m, float l) {
        return { m, l };
    }

private:
    static QS_DEVICE QS_FORCEINLINE MlPair canonical_ml_checked(float m, float l) {
        const bool l_fin = !qs_is_nonfinite_f32(l);
        const bool m_fin = !qs_is_nonfinite_f32(m);
        if (l_fin && l > 0.0f && m_fin) {
            return { m, l };
        }
        const qs_u32 m_bits = qs_f32_to_bits(m);
        const bool m_empty_ok = m_fin || (m_bits == 0xFF800000u);
        if (l_fin && l == 0.0f && m_empty_ok) {
            return { -INFINITY, 0.0f };
        }
        return { -INFINITY, qs_qnan_f32() };
    }

public:
#if defined(__METAL_VERSION__)
    /// Query non-finite helpers owned exclusively by `QsSplitAttnRule`.
    static QS_DEVICE QS_FORCEINLINE bool q_nonfinite_f32x2(float2 v) {
        return qs_is_nonfinite_f32(v.x) | qs_is_nonfinite_f32(v.y);
    }

    static QS_DEVICE QS_FORCEINLINE bool q_nonfinite_f32x8(float4 lo, float4 hi) {
        return qs_is_nonfinite_f32(lo.x) | qs_is_nonfinite_f32(lo.y) |
               qs_is_nonfinite_f32(lo.z) | qs_is_nonfinite_f32(lo.w) |
               qs_is_nonfinite_f32(hi.x) | qs_is_nonfinite_f32(hi.y) |
               qs_is_nonfinite_f32(hi.z) | qs_is_nonfinite_f32(hi.w);
    }

    static QS_DEVICE QS_FORCEINLINE bool q_nonfinite_arr8(const thread float (&q)[8]) {
        bool nf = false;
#pragma clang loop unroll(full)
        for (int d = 0; d < 8; ++d) nf |= qs_is_nonfinite_f32(q[d]);
        return nf;
    }

    template <typename T>
    static QS_DEVICE QS_FORCEINLINE bool q_nonfinite_row(const device T* q_row, int len) {
        bool nf = false;
        for (int d = 0; d < len; ++d) {
            nf |= qs_is_nonfinite_f32(float(q_row[d]));
        }
        return nf;
    }

    /// Rule 1 (32-lane SIMDgroup producer): `r` and `any_visible` MUST be post-reduction
    /// SIMDgroup-uniform. Evaluates `lane_q_nf_fn()` and `simd_any` only on `any_visible && l == 0`.
    template <typename LaneQNonFiniteFn>
    static QS_DEVICE QS_FORCEINLINE MlPair canonical_ml_simd(
        ReducedMl r, bool any_visible, LaneQNonFiniteFn lane_q_nf_fn
    ) {
        float l_eff = r.l;
        if (any_visible && r.l == 0.0f) {
            if (metal::simd_any(lane_q_nf_fn())) l_eff = qs_qnan_f32();
        }
        return canonical_ml_checked(r.m, l_eff);
    }

    /// Rule 1 (4-lane/row, 8-row SIMDgroup producer): `any_visible` MUST be SIMDgroup-uniform
    /// and `r` post-`sg_row_max`/`sg_row_sum` reduced; call before `if (row_ok)` so all 32 lanes
    /// converge across `simd_any` and `simd_shuffle_xor(1, 8)`.
    template <typename LaneQNonFiniteFn>
    static QS_DEVICE QS_FORCEINLINE MlPair canonical_ml_sg4(
        ReducedMl r, bool any_visible, bool row_ok, LaneQNonFiniteFn lane_q_nf_fn
    ) {
        float l_eff = r.l;
        if (any_visible && metal::simd_any(row_ok && r.l == 0.0f)) {
            uint q_nf = lane_q_nf_fn() ? 1u : 0u;
            q_nf |= metal::simd_shuffle_xor(q_nf, ushort(1));
            q_nf |= metal::simd_shuffle_xor(q_nf, ushort(8));
            if (row_ok && r.l == 0.0f && q_nf != 0u) l_eff = qs_qnan_f32();
        }
        return canonical_ml_checked(r.m, l_eff);
    }

    /// Rule 1 (single-lane / device-Q producer): scans `q_row[0..len)` only when
    /// `any_visible && r.l == 0.0f`.
    template <typename T>
    static QS_DEVICE QS_FORCEINLINE MlPair canonical_ml_qrow(
        ReducedMl r, bool any_visible, const device T* q_row, int len
    ) {
        float l_eff = r.l;
        if (any_visible && r.l == 0.0f && q_nonfinite_row(q_row, len)) {
            l_eff = qs_qnan_f32();
        }
        return canonical_ml_checked(r.m, l_eff);
    }

    /// Rule 1 (private `-FLT_MAX`-sentinel chain scratch in `AttnDenseSdpaUnifiedChainsCore`):
    /// `sum` and `any_visible` MUST be post-reduction SIMDgroup-uniform.
    template <typename LaneQNonFiniteFn>
    static QS_DEVICE QS_FORCEINLINE float poison_zero_sum_simd(
        float sum, bool any_visible, LaneQNonFiniteFn lane_q_nf_fn
    ) {
        if (any_visible && sum == 0.0f) {
            if (metal::simd_any(lane_q_nf_fn())) return qs_qnan_f32();
        }
        return sum;
    }

    /// Rule 1 + Rule 3c (single-pass / final-pass tiled NAX producer): composes
    /// `canonical_ml_qrow` -> `merge_denom` -> `finish_rcp`.
    template <typename T>
    static QS_DEVICE QS_FORCEINLINE float finish_rcp_qrow(
        ReducedMl r, bool any_visible, const device T* q_row, int len
    ) {
        const MlPair ml = canonical_ml_qrow(r, any_visible, q_row, len);
        return finish_rcp(merge_denom(ml.l, ml_ok(ml.m, ml.l)));
    }
#endif

    /// Rule 3a: True iff a split `(m, l)` violates the split-attention producer contract:
    /// `l` non-finite or `< 0` (allows `+/-0.0f`), `m` NaN, or `l > 0` with non-finite `m`.
    /// Pure bitwise IEEE-754 ops (zero selects) immune to `-fmetal-math-mode=fast`.
    static QS_DEVICE QS_FORCEINLINE bool ml_bad(float m, float l) {
        const qs_u32 um = qs_f32_to_bits(m);
        const qs_u32 ul = qs_f32_to_bits(l);
        const bool l_bad = (ul >= 0x7F800000u) & (ul != 0x80000000u);
        const bool m_nan = (um & 0x7FFFFFFFu) > 0x7F800000u;
        const bool m_act_nf = (l > 0.0f) & ((um & 0x7F800000u) == 0x7F800000u);
        return l_bad | m_nan | m_act_nf;
    }

    /// Rule 3a (positive form): True iff a split `(m, l)` obeys the split-attention contract.
    static QS_DEVICE QS_FORCEINLINE bool ml_ok(float m, float l) {
        return !ml_bad(m, l);
    }

    /// Rule 3b: Finalize merged denominator `z` (`!all_ml_ok` or non-finite `z` -> `qNaN`).
    static QS_DEVICE QS_FORCEINLINE float merge_denom(float z, bool all_ml_ok) {
        return (all_ml_ok && !qs_is_nonfinite_f32(z)) ? z : qs_qnan_f32();
    }

    /// Rule 3c: Finalize merged output (`denom == 0.0f` for an all-empty head returns `0.0f`
    /// matching v1; poisoned `denom == qNaN` returns `NaN`; finite `denom > 0` returns `num / denom`).
    static QS_DEVICE QS_FORCEINLINE float finish(float num, float denom) {
        return (denom == 0.0f) ? 0.0f : (num / denom);
    }

    /// Rule 3c (reciprocal form for tiled row-multiply cores): `denom == 0.0f` -> `0.0f`
    /// (all-empty head matches v1), finite `denom > 0` -> `1 / denom`, otherwise (`qNaN`,
    /// `+/-Inf`, `< 0`) -> `qNaN`.
    static QS_DEVICE QS_FORCEINLINE float finish_rcp(float denom) {
        if (denom == 0.0f) return 0.0f;
        return (!qs_is_nonfinite_f32(denom) && denom > 0.0f) ? (1.0f / denom) : qs_qnan_f32();
    }
};

} // namespace qs_hooks

#endif // QS_COMMON_SPLIT_ATTN_NONFINITE_QKH_HPP
