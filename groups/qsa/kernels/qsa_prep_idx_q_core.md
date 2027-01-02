# qsa_prep_idx_q_core

`QsaPrepIdxQCore` prepares the QSA indexer query for one layer. It takes a 512-element slice of the projection buffer `qk`, applies a per-head RMSNorm with the learned `q_norm` weights and an optional partial RoPE on 64 dimensions, and writes the result transposed to head-major layout `[1, 4, n_q, 128]`. The file also holds its slice loader, its norm/RoPE hook and its transpose store.

## Graph

Example graph: `qsa_prep_idx_q_bf16` (`groups/qsa/src/graphs.zig:288`). It is a `MapCore` with an `in` chain (loader, then one epilogue hook) and a `store` node.

```mermaid
flowchart LR
  subgraph G["graph qsa_prep_idx_q_bf16"]
    in_s["in slot<br/>QsaIdxQSliceLoader"]
    in_h["in epilogue<br/>QsaRmsNormRope64Hook"]
    core["QsaPrepIdxQCore<br/>MapCore"]
    st["store slot<br/>QsaIdxQTransposeStore"]
    in_s --> in_h
    in_h --> core
    core --> st
  end
  qk["qk bf16 [1, n_q, C]"] --> in_s
  qn["q_norm bf16 [128]"] --> in_h
  pos["pos i32 [n_q]"] --> in_h
  st --> out["out bf16 [1, 4, n_q, 128]"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `qk` | bfloat16 | `[1, n_q, C]`, `C >= 512` | Strided. The loader reads element `h*128 + lane + {0, 32, 64, 96}` of row `r` with strides `qk_s1` (row) and `qk_s2` (feature). The dispatch requires `qk_s2 == 1` and `qk_s1 >= C`. |
| `q_norm` | bfloat16 | `[128]` | Row-contiguous. |
| `pos` | int32 | `[n_q]` (a `[1]` dummy when `use_offset` is true) | Read at `pos[r * pos_s0]` only when `rope_dims == 64` and `use_offset == 0`. Bound but never read through `encodePrepIdxQ`, which requires `use_offset == true`. |
| `out` | bfloat16 | `[1, 4, n_q, 128]` | Row-contiguous. Written at `(h * n_q + r) * 128 + lane + {0, 32, 64, 96}`. |

`PrepIdxQParams` (`groups/qsa/src/graphs.zig:2219`) carries the scalars `n_q`, `rope_dims`, `rope_theta`, `eps`, `use_offset`, `offset`, `qk_s1`, `qk_s2` and `pos_s0`. A compile-time check asserts its size equals the derived layout.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` | A source loader with `load4(b, r, h, lane, qk_s1, qk_s2, v0..v3)`, and an epilogue hook with `transform4(b, r, lane, rope_dims, rope_theta, eps, use_offset, offset, pos_s0, v0..v3)`. | `groups/qsa/src/graphs.zig` (`MAP_SLOTS_QSA`, `node_qsa_idx_q_slice_loader`, `node_qsa_rms_norm_rope64_hook`) |
| `store` | A store hook with `store4(b, r, h, n_q, lane, v0..v3)`. | Same file (`node_qsa_idx_q_transpose_store`) |

The core reads its parts through `qs_qsa_prep_idx_q_unwrap_in` (`qsa_prep_idx_q_core.qkh.hpp:160`): from `QsChain<Pro, Mid, Epi>` it takes `Mid` as the loader and `Epi` as the norm/RoPE hook. The `apply` methods on the three hooks serve the slot contracts; the core calls the `load4`, `transform4` and `store4` methods instead.

## Dispatch

- Grid: `(n_q, 1, 1)` threadgroups. Threadgroup: `(128, 1, 1)` threads (4 simdgroups, one per indexer head, 4 elements per lane).
- Threadgroup memory: 0 bytes. No stack allocas.
- Template and compile-time constants: `TNX_QSA_IDX_HEADS` (4) and `TNX_QSA_IDX_DIM` (128), generated from `groups/qsa/src/graphs.zig` and asserted by the core.
- Function constants: the graph declares `rope_dims`, `use_offset`, `qk_s1`, `qk_s2` and `pos_s0` as function constants (`groups/qsa/src/graphs.zig:330`). A specialized pipeline reads them from the constants; an unspecialized pipeline reads them from `PrepIdxQParams`.
- Chips: Metal 4.0 (`__METAL_VERSION__ >= 400`). The dispatch checks the device is Metal, the SIMD width is 32 and the threadgroup limit is at least 128.
- Zig dispatch in `groups/qsa/src/prep.zig`: `encodePrepIdxQ` (`:285`, unspecialized pipeline), `encodePrepIdxQFc` (`:295`, specialized pipeline; it refuses when `prewarmPrepIdxQFc` (`:207`) has not compiled it) and `buildPrepIdxQFnConstants` (`:179`).

## Exactness

- Math mode: `mlx_safe`, from the served dispatch table entry for `qsa_prep_idx_q_bf16`.
- RMSNorm: `ss = simd_sum(v0*v0 + v1*v1 + v2*v2 + v3*v3)`, `inv_rms = metal::precise::rsqrt(ss * (1/128) + eps)`. Each value is rounded to bfloat16 after `(v * inv_rms) * q_norm[...]`.
- RoPE (only when `rope_dims == 64`; lanes 0..31 pair `v0` and `v1`): `inv_freq = precise::exp2((-2*lane/64) * precise::log2(rope_theta))`, `ang = pos * inv_freq`, `cs = precise::cos(ang)`, `sn = precise::sin(ang)`, `r0 = v0*cs - v1*sn`, `r1 = v0*sn + v1*cs`. `pos` is `offset + r` when `use_offset != 0`, else `pos[r * pos_s0]`.
- The store writes `bfloat(v)` (round to nearest even). `qs_f32_to_bf16_rne` appears only in `apply()`, which the core never calls.
- The file header states exact 0-ULP equivalence with `src/attention/qsa.metal` (`QSA_KERNEL == 19`, `tnx_qsa_prep_idx_q`). The GPU parity test requires bit equality with that kernel.

## Tests

- `qsa/prep: comptime ABI slots and fail-closed contracts` in `groups/qsa/src/prep.zig`.
- `runQsaRow` (the `.qsa_prep_idx_q` branch), `runQsaSyntheticAndOracleTests` and mutant M1 (`QsaPrepIdxQCore`, rsqrt divisor) in `runQsaKernelMutantTests`, all in `tests/qsa_served_gate.zig`. They run from the tests `gpu-parity: served-dispatch PR1 per-row bit-exact (distinct sentinels + guard) + derived f64 oracle` and `gpu-abba: served-dispatch PR1 per-row bit-exact + count-weighted A/B/B/A` in `tests/gpu_served_dispatch_gate.zig`.
- Zero-overhead proof `qsa_prep_idx_q_bf16` (proof 8, `tools/turbonax_air_check.zig:680`): the AIR of the generated kernel must equal that of a direct kernel calling `QsaPrepIdxQCore` with `QsaIdxQSliceLoader` and `QsaRmsNormRope64Hook`, and a `+ 1.0f` mutant must differ. It runs as part of `zig build v2-test` and `zig build test` (`run_air_check` in `build.zig`).

- `qsa_prep_idx_q_angles_bf16` swaps `QsaRmsNormRope64Hook` for `QsaRmsNormRope64AnglesHook`, reading `[n_q, 64]` F32 `[cos(32), sin(32)]` from `angles` instead of `pos`/`offset`/`rope_theta` (`encodePrepIdxQAngles`, `encodePrepIdxQAnglesFc`, `prewarmPrepIdxQAnglesFc` in `groups/qsa/src/prep.zig`; FC params `qk_s1`, `qk_s2`).

## Limits

- The dispatch refuses `rope_dims != 64`, `use_offset == false`, `qk_s2 != 1`, `qk_s1 < C`, `C < 512`, `n_q == 0`, and shapes that do not match `[1, n_q, C]` / `[1, 4, n_q, 128]`. `out` must not overlap any input (the contract's alias check refuses it).
- With `rope_dims != 64` the core skips rotation and writes the normed vector; the dispatch does not allow that value today.
- `pos` is never read when `use_offset` is true.
- The core compiles only for `IDX_HEADS == 4` and `IDX_DIM == 128`.
- Metal only; there is no fallback on other backends.
