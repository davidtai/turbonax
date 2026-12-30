# split_attn_nonfinite

`split_attn_nonfinite.qkh.hpp` is the single-owner device helper header in `groups/common/kernels/` defining `qs_hooks::QsSplitAttnRule` for all split-KV attention producers and merges across `groups/qsa` and `groups/attn`. (`groups/dflash2` drafter attention intentionally keeps its existing minimal check: a NaN there only costs a rejected draft, never a wrong token.)

## Contract

1. **Producer store (`QsSplitAttnRule::canonical_ml_simd`, `canonical_ml_sg4`, `canonical_ml_qrow`, `poison_zero_sum_simd`, `finish_rcp_qrow`)**:
   - The raw 2-arg `canonical_ml_checked(m, l)` is `private:`. Every split-attention producer must pass post-reduction `(m, l)` (`ReducedMl`) together with its exact post-mask `any_visible` predicate and query check; no hand-written `qs_is_nonfinite_f32` query check is allowed in producer kernels (enforced by `tools/turbonax_air_check.zig`).
   - Normal active split (`l > 0` finite and `m` finite): stores `(m, l)` with zero query-scan cost.
   - Empty split (`!any_visible` after masking, or finite `l == 0` with finite query and `m` finite sentinel or `-INFINITY`): stores `(-INFINITY, 0.0f)`.
   - Poisoned / invalid split (non-finite `m` or `l`, `l < 0`, active split with non-finite `m`, or `any_visible && l == 0.0f` with any non-finite query element): stores `(-INFINITY, qNaN)`.
   - Exception: `AttnDenseSdpaUnifiedChainsCore` (`groups/qsa/kernels/qsa_dense_sdpa_unified_core.qkh.hpp`) stores raw `(max, sum)` with a `-FLT_MAX` sentinel into private scratch consumed solely by `AttnDenseSdpaUnifiedCombineCore` (`fast::exp(NaN) = NaN` and `0 * NaN = NaN` preserve NaN through the combine, `qs_simd_max_nan_f32` preserves `+Inf` max, and `poison_zero_sum_simd` poisons `any_visible && sum == 0` on non-finite queries).
2. **Producer update**: every visible score reaches `l` via `exp2(s - m)` (or `exp(s - m)`). Zero-weight guards test only the score (`y == -INFINITY`) or lane mask, never `m` or `fmax` output.
3. **Merge (`QsSplitAttnRule::ml_bad`, `ml_ok`, `merge_denom`, `finish`, `finish_rcp`)**:
   - Producer-backed QSA decode merges (`QsaDecodeMergeCore`, `QsaDecodeMergeGateCore`, `SparseDecodeMergeCore`) accumulate `Z += w * l` unconditionally so producer-marked `(-INFINITY, qNaN)` propagates via `0 * qNaN = NaN` with zero per-split checks in the `sg == 0` barrier path, then finalize `Z` via `merge_denom(Z, true)`. `AttnDenseSdpaUnifiedCombineCore` (`sum_exp <= n_keys <= 16384`) finalizes via `finish(v, sum_exp)` directly (`0.0f` when `sum_exp == 0`, `v / NaN = NaN`).
   - Direct-merge unserved paths (`QsaSmallSMergeCore` and `AttnLaneMergeBf16Core`) validate each split with `ml_ok(m, l)`.
   - A merge may skip `pacc` accumulation only when `l == 0.0f`, never when `w == 0.0f`.
   - `finish(num, denom)` returns `0.0f` when `denom == 0.0f` (all splits empty, matching v1) and `num / denom` otherwise (so poisoned `denom == qNaN` or non-finite `num` yields `NaN`). `finish_rcp(denom)` returns `0.0f` on `denom == 0.0f`, `1 / denom` on finite `denom > 0`, and `qNaN` otherwise.

## Included By

- `groups/qsa/kernels/`: `qsa_decode_core.qkh.hpp`, `qsa_merge_gate_unified_core.qkh.hpp`, `qsa_tree_decode_parts_core.qkh.hpp`, `qsa_bf16_decode_select_core.qkh.hpp`, `qsa_small_s_parts_core.qkh.hpp`, `qsa_small_s_merge_core.qkh.hpp`, `qsa_tree_dec_solo_multiq_core.qkh.hpp`, `qsa_dense_sdpa_unified_core.qkh.hpp`
- `groups/attn/kernels/`: `attn_lane_bf16_core.qkh.hpp`, `attn_dense_nax_core.qkh.hpp`
