// SPDX-License-Identifier: Apache-2.0
// Single-owner split-attention non-finite contract (`QsSplitAttnRule`).
//
// Shared across `groups/qsa`, `groups/dflash2`, and `groups/attn` so every split-KV
// attention producer and merge enforces one canonical state encoding and one finish rule:
//   1. Producer store (`canonical_ml`):
//        - Normal active split (finite `l > 0`, finite `m`): `(m, l)`.
//        - Empty split (finite `l == 0`, `m` finite sentinel or `-INFINITY`): `(-INFINITY, 0.0f)`.
//        - Poisoned / invalid split (non-finite `m` or `l`, `l < 0`, or active non-finite `m`):
//          `(-INFINITY, qNaN)`.
//   2. Merge validation & denominator (`ml_ok`, `merge_denom`):
//        - Every merge accumulates `Z += w * l` unconditionally over all splits so `l = NaN`
//          propagates naturally via `0 * NaN = NaN`.
//        - `ml_ok(m, l)` additionally catches direct-merge contract violations `(l == 0, m == NaN)`,
//          `(l > 0, m non-finite)`, and `l < 0`.
//        - `merge_denom(z, all_ml_ok)` turns non-finite `z` or `!all_ml_ok` into `qNaN`.
//   3. Merge finish (`finish`, `finish_rcp`):
//        - `finish(num, denom)` returns `num / denom` with NO zero test: when all visible scores
//          were `-Inf` (or all splits empty), `Z == 0` and `num == 0` give `0 / 0 = NaN` (F1).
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

    /// Rule 3a: True iff a split `(m, l)` obeys the split-attention producer contract.
    /// Uses bit-level checks (`qs_nonfinite.h`) so `-fmetal-math-mode=fast` cannot fold them away.
    static QS_DEVICE QS_FORCEINLINE bool ml_ok(float m, float l) {
        const bool m_not_nan = !qs_isnan_f32(m);
        const bool m_active_ok = !(l > 0.0f) || !qs_is_nonfinite_f32(m);
        const bool l_nonneg = !(l < 0.0f);
        return m_not_nan && m_active_ok && l_nonneg;
    }

    /// Rule 3b: Finalize merged denominator `z` (`!all_ml_ok` or non-finite `z` -> `qNaN`).
    static QS_DEVICE QS_FORCEINLINE float merge_denom(float z, bool all_ml_ok) {
        return (all_ml_ok && !qs_is_nonfinite_f32(z)) ? z : qs_qnan_f32();
    }

    /// Rule 3c: Finalize merged output `num / denom` with NO zero test (`0 / 0 = NaN`, closes F1).
    static QS_DEVICE QS_FORCEINLINE float finish(float num, float denom) {
        return num / denom;
    }

    /// Rule 3c (reciprocal form for tiled row-multiply cores): finite `denom > 0` -> `1 / denom`,
    /// otherwise (`denom == 0`, `qNaN`, `<= 0`) -> `qNaN`.
    static QS_DEVICE QS_FORCEINLINE float finish_rcp(float denom) {
        return (!qs_is_nonfinite_f32(denom) && denom > 0.0f) ? (1.0f / denom) : qs_qnan_f32();
    }
};

} // namespace qs_hooks

#endif // QS_COMMON_SPLIT_ATTN_NONFINITE_QKH_HPP
