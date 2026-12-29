// SPDX-License-Identifier: Apache-2.0
// Single-owner split-attention non-finite contract (`QsSplitAttnRule`).
//
// Shared across `groups/qsa` and `groups/attn` so every split-KV attention producer and
// merge enforces one canonical state encoding and one finish rule:
//   1. Producer store (`canonical_ml`):
//        - Normal active split (finite `l > 0`, finite `m`): `(m, l)`.
//        - Empty split (finite `l == 0`, `m` finite sentinel or `-INFINITY`): `(-INFINITY, 0.0f)`.
//        - Poisoned / invalid split (non-finite `m` or `l`, `l < 0`, or active non-finite `m`):
//          `(-INFINITY, qNaN)`.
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

    /// Rule 1: Canonical producer `(m, l)` state before storing to `pml`/`ml`/`maxs+sums`.
    static QS_DEVICE QS_FORCEINLINE MlPair canonical_ml(float m, float l) {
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
