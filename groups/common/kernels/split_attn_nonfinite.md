# split_attn_nonfinite

`split_attn_nonfinite.qkh.hpp` is the single-owner device helper header in `groups/common/kernels/` defining `qs_hooks::QsSplitAttnRule` for all split-KV attention producers and merges across `groups/qsa`, `groups/dflash2`, and `groups/attn`.

## Contract

1. **Producer store (`QsSplitAttnRule::canonical_ml`)**:
   - Normal active split (`l > 0` finite and `m` finite): stores `(m, l)`.
   - Empty split (`l == 0` finite and `m` finite sentinel or `-INFINITY`): stores `(-INFINITY, 0.0f)`.
   - Any other state (non-finite `m` or `l`, `l < 0`, active split with non-finite `m`): stores `(-INFINITY, qNaN)`.
2. **Producer update**: every visible score reaches `l` via `exp2(s - m)` (or `exp(s - m)`). Zero-weight guards test only the score (`y == -INFINITY`) or lane mask, never `m` or `fmax` output.
3. **Merge (`QsSplitAttnRule::ml_ok`, `merge_denom`, `finish`, `finish_rcp`)**:
   - Every merge accumulates `Z += w * l` unconditionally over all splits so `l = NaN` propagates naturally via `0 * NaN = NaN`.
   - `ml_ok(m, l)` validates `(m, l)` using bit-level checks (`qs_nonfinite.h`) so direct merge calls also reject `(l == 0, m == NaN)`, `(l > 0, m non-finite)`, and `l < 0`.
   - A merge may skip `pacc` accumulation only when `l == 0.0f`, never when `w == 0.0f`.
   - `finish(num, denom)` divides `num / denom` with no zero test (`0 / 0 = NaN` when all visible scores were `-Inf` or all splits empty).

## Included By

- `groups/qsa/kernels/`: `qsa_decode_core.qkh.hpp`, `qsa_merge_gate_unified_core.qkh.hpp`, `qsa_tree_decode_parts_core.qkh.hpp`, `qsa_bf16_decode_select_core.qkh.hpp`, `qsa_small_s_parts_core.qkh.hpp`, `qsa_small_s_merge_core.qkh.hpp`, `qsa_tree_dec_solo_multiq_core.qkh.hpp`, `qsa_dense_sdpa_unified_core.qkh.hpp`
- `groups/dflash2/kernels/`: `dflash2_attn_core.qkh.hpp`, `dflash2_map_hooks.qkh.hpp`
- `groups/attn/kernels/`: `attn_lane_bf16_core.qkh.hpp`, `attn_dense_nax_core.qkh.hpp`
