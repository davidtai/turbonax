# qsa_small_s_merge_core

`QsaSmallSMergeCore` merges split-KV attention partials into the final attention output. It takes the per-split partial accumulators `pacc` and the per-split `(m, l)` pairs `pml`, computes the softmax weights `exp2(m_j - M)` normalized by `Z = sum(w_j * l_j)`, and writes the merged result to `out` in bfloat16 for 16 query heads, up to 32 query rows and up to 256 splits. The file also holds the loader (`QsaSmallSMergeLoader`) and the store hook struct (`QsaSmallSMergeStore`).

## Graph

Example graph: `qsa_small_s_merge_bf16` (`groups/qsa/src/graphs.zig:2005`, served base name `tnx_qsa_small_s_merge`). It is a `MapCore` with a loader in `in` and a store hook in `store`.

```mermaid
flowchart LR
  subgraph G["graph qsa_small_s_merge_bf16"]
    in_s["in slot<br/>QsaSmallSMergeLoader"]
    core["QsaSmallSMergeCore<br/>MapCore"]
    st["store slot<br/>QsaSmallSMergeStore"]
    in_s --> core
    core --> st
  end
  pacc["pacc f32 [16, q_len, n_splits, 256]"] --> in_s
  pml["pml f32 [16, q_len, n_splits, 2]"] --> in_s
  st --> out["out bf16 [1, 16, q_len, 256]"]
```

The core reads `pacc`, `pml` and `out` through `Bindings` directly. The loader and store structs declare the slot operands and carry `apply` methods for the slot contracts; the core does not call them.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `pacc` | float32 | `[16, q_len, n_splits, 256]` | Row-contiguous, 4-byte aligned. Partial result for `(hq, s, split)` at `((hq * q_len + s) * n_splits + split) * 256 + d`. |
| `pml` | float32 | `[16, q_len, n_splits, 2]` | Row-contiguous, 4-byte aligned. Pair `(m, l)` for `(hq, s, split)` at `((hq * q_len + s) * n_splits + split) * 2`; `l == 0` marks an empty split. |
| `out` | bfloat16 | `[1, 16, q_len, 256]` | Row-contiguous, 2-byte aligned. Written at `((hq * q_len + s) * 256 + d)`. |

`SmallSMergeParams` (`groups/qsa/src/graphs.zig:2372`) holds `q_len` and `n_splits` (u32).

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` | A source loader over `pacc` and `pml` (F32 rows). | `groups/qsa/src/graphs.zig` (`MAP_SLOTS_QSA`, `node_qsa_small_s_merge_loader`) |
| `store` | A store hook over `out` (BF16 row). | Same file (`node_qsa_small_s_merge_store`) |

The core ignores which structs fill the slots: it reads the bound buffers by name and uses no `Binding::in_t` or `Binding::store_t` typedef.

## Dispatch

- Grid: `(1, q_len, 16)` threadgroups (one per query row and head). Threadgroup: `(256, 1, 1)` threads (8 simdgroups; thread `d` handles element `d` of the 256 head dims).
- Threadgroup memory: 528 bytes: `float wts[128]` and `float zsum` (rounded up to a 16-byte multiple). Used only on the `NS <= 128` path.
- Template constants: none. No function constants.
- Chips: any Metal 4.0 device (uses `simd_max`, `simd_sum`, `threadgroup_barrier`). The dispatch checks the device is Metal, the SIMD width is 32 and the threadgroup limit is at least 256.
- Zig dispatch: `encodeSmallSMerge` and `encodeSmallSMergeWithPso` in `groups/qsa/src/verify_tree_sdpa.zig`.

## Exactness

- Math mode: `mlx_safe` (served row `tnx_qsa_small_s_merge`).
- `NS <= 128` path: warp 0 loads the `(m, l)` pairs (4 per lane, `-INFINITY` / `0` for `j >= NS`), takes `M = max` / `simd_max` over `l > 0`, computes `w_j = (l_j > 0) ? exp2(m_j - M) : 0`, stores `wts[j] = (l_j > 0) ? w_j : -1.0f` and an `any_empty` flag in `zsum[1]` (marking empty splits negative so stale `NaN`/`Inf` in empty `pacc` slices is never read or multiplied by `0`), checks `m_ok` (`l > 0 ? m >= -FLT_MAX : m == m`), and reduces `Z = simd_sum(m_ok ? Z : qs_qnan_f32())` with non-finite `Z` mapped to `qs_qnan_f32()`. After the barrier, an all-active fast path (`zsum[1] == 0.0f`) runs the branchless 4-way FMA loop, while the empty-split path skips `w < 0.0f`; each thread writes `(denom == 0.0f) ? bfloat(0.0f) : bfloat(((a0 + a1) + (a2 + a3)) / denom)`.
- `NS > 128` path: scalar loop over all splits: `M` over `l_j > 0` with identical `bad` checks, then `Z += w * l_j` and `acc += w * pacc[j, d]` skipping `l_j <= 0`, writing `bfloat(qs_qnan_f32())` on `bad` / non-finite `Z` or `qs_safe_div_or_zero_f32(acc, Z)`. No shared memory.
- The file header states exact 0-ULP equivalence with `tnx_qsa_small_s_merge` (`src/attention/qsa.metal`, `QSA_KERNEL == 10`) on finite inputs, plus NaN/Inf propagation and empty-split stale-`pacc` isolation.

## Tests

- `qsa/verify_tree_sdpa: W=2..8 routing, L49 merge domain, and PSO guards` in `groups/qsa/src/verify_tree_sdpa.zig`.
- `verifyTreeSdpaAndMerge` (standalone NS=16, 40, 65, 130, 256 and chained with the tree kernel) and the mutant `small_s_merge_w0_scale` in `tests/gpu_pr14_mtp_verify_gate.zig`, run from `gpu-pr14-mtp-verify-parity: 8 MTP verify kernels 0-ULP + oracles + 8 GPU mutants` and `gpu-pr14-mtp-verify-abba: ...` in the same file.
- Zero-overhead proof: none found.

## Limits

- `H = 16` and head dim `256` are fixed; `pacc` and `pml` shapes are checked against them exactly.
- `q_len` must be in 1..32; `n_splits` in 1..256.
- `out` must not overlap `pacc` or `pml` (the contract's alias check refuses it); the dispatch refuses non-Metal devices and a wrong PSO.
- Shared-memory weights `wts[128]` cover `n_splits <= 128`; larger `n_splits` use the scalar path.
- The caller must insert a buffer barrier between the kernel that wrote `pacc`/`pml` and this merge; the dispatch does not.
- Metal only; no fallback on other backends.
