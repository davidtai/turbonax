# split_attn_nonfinite

`split_attn_nonfinite.qkh.hpp` is the single-owner device helper header in `groups/common/kernels/` defining `qs_hooks::QsSplitAttnRule` for all split-KV attention producers and merges across `groups/qsa`, `groups/dflash2`, and `groups/attn`.

## Contract

1. **Producer store (`QsSplitAttnRule::canonical_ml`)**:
   - Normal active split (`l > 0` finite and `m` finite): stores `(m, l)`.
   - Empty split (`l == 0` finite and `m` finite sentinel or `-INFINITY`): stores `(-INFINITY, 0.0f)`.
   - Any other state (non-finite `m` or `l`, `l < 0`, active split with non-finite `m`): stores `(-INFINITY, qNaN)`.
   - Exception: `AttnDenseSdpaUnifiedChainsCore` (`groups/qsa/kernels/qsa_dense_sdpa_unified_core.qkh.hpp`) stores raw `(max, sum)` with a `-FLT_MAX` sentinel into private scratch consumed solely by `AttnDenseSdpaUnifiedCombineCore` (`fast::exp(NaN) = NaN` and `0 * NaN = NaN` preserve NaN through the combine, and `qs_simd_max_nan_f32` preserves `+Inf` max).
2. **Producer update**: every visible score reaches `l` via `exp2(s - m)` (or `exp(s - m)`). Zero-weight guards test only the score (`y == -INFINITY`) or lane mask, never `m` or `fmax` output.
3. **Merge (`QsSplitAttnRule::ml_bad`, `ml_ok`, `merge_denom`, `finish`, `finish_rcp`)**:
   - Producer-backed QSA decode merges (`QsaDecodeMergeCore`, `QsaDecodeMergeGateCore`, `SparseDecodeMergeCore`) accumulate `Z += w * l` unconditionally so producer-marked `(-INFINITY, qNaN)` propagates via `0 * qNaN = NaN` with zero per-split checks in the `sg == 0` barrier path, then finalize `Z` via `merge_denom(Z, true)`. `Dflash2AttnMergeLoader` (backed by `Dflash2AttnPartCore`'s `canonical_ml`) propagates non-finite `s_sp` in pass 1 via `s_bad += 0.0f * s_sp` while skipping `m_sp` loads on empty splits, keeps a single `if (s_sp > 0.0f)` branch in pass 2, and finalizes via `merge_denom(den + s_bad, true)`. `AttnDenseSdpaUnifiedCombineCore` (`sum_exp <= n_keys <= 16384`) finalizes via `finish(v, sum_exp)` directly (`0 / 0 = NaN`, `v / NaN = NaN`).
   - Direct-merge unserved paths (`QsaSmallSMergeCore` and `AttnLaneMergeBf16Core`) validate each split with `ml_ok(m, l)`.
   - A merge may skip `pacc` accumulation only when `l == 0.0f`, never when `w == 0.0f`.
   - `finish(num, denom)` divides `num / denom` with no zero test (`0 / 0 = NaN` when all visible scores were `-Inf` or all splits empty).

## Included By

- `groups/qsa/kernels/`: `qsa_decode_core.qkh.hpp`, `qsa_merge_gate_unified_core.qkh.hpp`, `qsa_tree_decode_parts_core.qkh.hpp`, `qsa_bf16_decode_select_core.qkh.hpp`, `qsa_small_s_parts_core.qkh.hpp`, `qsa_small_s_merge_core.qkh.hpp`, `qsa_tree_dec_solo_multiq_core.qkh.hpp`, `qsa_dense_sdpa_unified_core.qkh.hpp`
- `groups/dflash2/kernels/`: `dflash2_attn_core.qkh.hpp`, `dflash2_map_hooks.qkh.hpp`
- `groups/attn/kernels/`: `attn_lane_bf16_core.qkh.hpp`, `attn_dense_nax_core.qkh.hpp`
