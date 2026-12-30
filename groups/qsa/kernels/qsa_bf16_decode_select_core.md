# qsa_bf16_decode_select_core

This file holds three BF16 sparse attention (QSA) cores for the oQ4e route and their slot hooks. `SparseSelectPackedCore` picks the top 512 key blocks per query row from FP32 block scores with a radix select. `SparseDecodePartsCore` runs S=1 decode attention over one split of the selected blocks plus the tail and writes unnormalized partial outputs `pacc` and `(max, sum)` pairs `pml`. `SparseDecodeMergeCore` combines the splits into the BF16 output. Shared helpers (`ord_f32`, `unpack8_f32`, `pack8_elem`, `reduce8`, `scan_packed`) live in namespace `qs_qsa_served_detail`.

## Graph

All three graphs are built in `groups/qsa/src/bf16_qsa_graphs.zig` (`makeMapGraph` / `makeMapGraphConvert`): one `MapCore` with a loader in `in` and a store in `store`. Example, the decode pair `qsa_gather_decode_partial_bf16` and `qsa_gather_decode_merge_bf16`:

```mermaid
flowchart LR
  subgraph P["graph qsa_gather_decode_partial_bf16"]
    in1["in slot<br/>SparseDecodePartsKvLoader"]
    c1["SparseDecodePartsCore<br/>MapCore"]
    st1["store slot<br/>SparseDecodePartsStore"]
    in1 --> c1 --> st1
  end
  subgraph M["graph qsa_gather_decode_merge_bf16"]
    in2["in slot<br/>SparseDecodeMergeLoader (kNs = 65)"]
    c2["SparseDecodeMergeCore<br/>MapCore"]
    st2["store slot<br/>SparseDecodeMergeBf16Store"]
    in2 --> c2 --> st2
  end
  q["q bf16 [hq, 1, 256]"] --> in1
  k["k, v bf16 [hkv, kv_cap, 256]"] --> c1
  bl["blocks i32 [kb]"] --> c1
  st1 --> pacc["pacc f32 [hq, ns, 256]"]
  c1 --> pml["pml f32 [hq, ns, 2]"]
  pacc --> in2
  pml --> c2
  st2 --> out["out bf16 [hq, 1, 256]"]
```

`qsa_select_topk` (`graph_qsa_select_topk`) uses `SparseSelectPackedCore` with `SparseSelectPackedScoreLoader` in `in` (reads `scores`) and `SparseSelectPackedIdStore` in `store` (writes `ids`).

The cores call named helpers on the slot types (`row_ptr`, `load_vec4`, `write_id`, `load_block`, `load_q_vec8`, `load_k_pack8`, `load_v_pack8`, `store_partial`, `load_pml`, `pacc_col_ptr`, `store_elem`) and read loader constants (`kGqa`, `kCh`, `kRatioDivCh`, `kNs`). The `apply()` functions are not used on the Metal path.

## Inputs and outputs

| Graph | Buffer | Type | Shape | Notes |
|---|---|---|---|---|
| select | `scores` | f32 | `[seq_len, nb]` or `[1, seq_len, nb]` | Row-contiguous, read-only. 16-byte aligned rows take the `float4` path. |
| select | `ids` | int32 | `[seq_len, 512]` or `[1, seq_len, 512]` | Row-contiguous, written. Padding id `2147483647`. |
| partial | `q` | bf16 | `[hq, 1, 256]` or `[1, hq, 1, 256]` | Layout `inner_unit`; strides `q_s1`, `q_s3`. |
| partial | `k`, `v` | bf16 | `[hkv, kv_cap, 256]` or `[1, hkv, kv_cap, 256]` | Layout `inner_unit`; `kv_cap >= k_len`; strides `k_s1..3`, `v_s1..3`. |
| partial | `blocks` | int32 | `[kb]`, `[1, kb]` or `[1, 1, kb]` | Layout `inner_unit`; stride `bl_s2`. Ascending selected block ids, padded with `0x7fffffff`. |
| partial | `pacc` | f32 | at least `hq * ns * 256` elements | Row-contiguous, written. Partial for (head, split) at `(head * ns + split) * 256`. |
| partial | `pml` | f32 | at least `hq * ns * 2` elements | Row-contiguous, written. `(max, sum)` at `(head * ns + split) * 2`. |
| merge | `pacc`, `pml` | f32 | at least `hq * 65 * 256`, `hq * 65 * 2` | Read-only. |
| merge | `out` | bf16 | `[hq, 1, 256]` or `[1, hq, 1, 256]` | Row-contiguous, written. |

Params:
- `QsaSelectTopKParams { seq_len, nb, q_offset, ratio }`, 16 bytes. `q_offset` is an `i32` option stored by `@bitCast`.
- `QsaGatherDecodePartialParams { ratio, k_len, kb, scale, ns, q_s1, q_s3, k_s1, k_s2, k_s3, v_s1, v_s2, v_s3, bl_s2 }`, 56 bytes.
- `qsa_gather_decode_merge_bf16` has no params binding (3 buffers; checked at compile time in `bf16_qsa_graphs.zig` and `encodeQsaGatherDecodeMerge`).

Host options: `QsaSelectTopKOptions { q_offset, ratio }`, `QsaGatherDecodePartialOptions { ratio, k_len, n_splits, scale }`.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| select `in` | `row_ptr`, `is_vec16_aligned`, `load_vec4`, `load_scalar` over `scores` | `groups/qsa/src/bf16_qsa_graphs.zig` (`node_qsa_select_packed_loader`) |
| select `store` | `row_ptr`, `write_id` over `ids` | Same file (`node_qsa_select_packed_store`) |
| partial `in` | `kGqa`, `kCh`, `kRatioDivCh`; `load_block`, `load_q_vec8`, `load_k_pack8`, `load_v_pack8` | Same file (`node_qsa_decode_parts_loader`) |
| partial `store` | `store_partial` over `pacc`, `pml` | Same file (`node_qsa_decode_parts_store`) |
| merge `in` | `kNs`; `load_pml`, `pacc_col_ptr` | Same file (`node_qsa_decode_merge_loader`) |
| merge `store` | `store_elem` over `out` | Same file (`node_qsa_decode_merge_store`) |

Each slot has one part. `SparseSelectPackedScoreLoader` also declares `kTgs`, `kTopK`, `kDigits` and `kItemsThr`, but `SparseSelectPackedCore` uses its own constants (`TGN = 512`, `KTOP = 512`, `ITEMS_PER_THR = 16`) and does not read them.

## Dispatch

- `SparseSelectPackedCore`: grid `(1, seq_len, 1)`, threadgroup `(512, 1, 1)` (16 simdgroups), 8352 bytes SMEM (`hist[2048]` 8192 + `sgs` 128 + `sh` 32).
- `SparseDecodePartsCore`: grid `(n_splits, hkv, 1)`, threadgroup `(256, 1, 1)` (8 simdgroups, one per GQA head), 0 bytes SMEM.
- `SparseDecodeMergeCore`: grid `(hq, 1, 1)`, threadgroup `(256, 1, 1)`, 272 bytes SMEM (`wts[65]` plus `zsum`, rounded to 16 bytes); one `threadgroup_barrier`.
- Zig dispatchers: `encodeQsaSelectTopK`, `encodeQsaGatherDecodePartial`, `encodeQsaGatherDecodeMerge` in `groups/qsa/src/bf16_qsa.zig`. Each validates its `op_contract` (`QSA_SELECT_TOPK_CONTRACT`, `QSA_GATHER_DECODE_PARTIAL_CONTRACT`, `QSA_GATHER_DECODE_MERGE_CONTRACT`) and checks the PSO with `validatePsoOccupancy` before it binds.
- Chips: Metal only. NAX is not required.
- Ordering: the caller places `enc.memoryBarrierBuffers()` between partial and merge.

## Callers

Production, qwen4 e7d3741f:
- `encodeQsaSelectTopK`: `src/routes/forward_dataflow.zig:1655`, in `encodeQsaScoreSelectTiledBf16Fallback`, which `encodeForwardStepIntoEncoder` calls at `src/routes/forward_dataflow.zig:7986` in the branch guarded by `guardSlowFallback(.qsa_sparse_fallback, ...)` (`:7973`).
- `encodeQsaGatherDecodePartial`: `src/routes/forward_dataflow.zig:8022`, same branch, when `m_u32 == 1`, with `n_splits = QSA_DECODE_MERGE_NS`.
- `encodeQsaGatherDecodeMerge`: `src/routes/forward_dataflow.zig:8036`, same branch.
- `encodeQsaSelectTopK` is also called at `src/routes/gpu_step.zig:385` (`executeHint8SingleCmdBufStep`) and `src/routes/gpu_step.zig:631` (`executeOq4eSingleCmdBufStep`). Only tests call these two functions (`tests/gpu_qwen4_model_parity_test.zig:864`, `:924`, `:1009`).

No production caller in turbonax main 7ce97898.

Tests:
- turbonax: `tests/gpu_attn_nonfinite_test.zig:391` (partial), `:333`, `:345`, `:393` (merge). No turbonax test calls `encodeQsaSelectTopK`.
- qwen4: `tests/gpu_qwen4_model_parity_test.zig:3415` (partial) and `:3429` (merge), as the BF16 reference; `:11133` and `:11151` reach `encodeQsaSelectTopK` through `encodeQsaScoreSelectTiledBf16Fallback`.

## Exactness

- Math mode: `mlx_safe` for all three graphs (`math_mode` in `BF16_GRAPHS`).
- Select keys: `ord_f32` maps each score to an ordered `uint`; NaN maps to `0xFFFFFFFF` (above every finite value) and both zeros map to `0x80000000`. The valid block count is `vb = min((q_offset + row + 1) / ratio, nb)`, or 0 when `q_offset + row + 1 <= 0`.
- Select with `vb <= 512`: ids `0 .. vb - 1`, then `2147483647`.
- Select with `vb > 512`: a 3-level radix select (11, 11 and 10 bits) on a 2048-bin threadgroup histogram finds the threshold key and the number of ties to keep. The histogram adds integer counts with relaxed atomics, so the counts do not depend on order. All ids above the threshold and the lowest-index ties are written in ascending block order through a prefix scan (`scan_packed`). With `vb <= 8192` each thread keeps 16 keys in registers; above that the core reads the scores again for each level.
- Partial: the core forms `scale * log2(e)` (`1.44269504088896340736`) first, then multiplies `q` by it. A binary search over `kb` entries counts selected blocks (`!= 0x7fffffff`). `L = nsel * ratio + (k_len - (k_len / ratio) * ratio)`. Split `split` covers positions `[split * 32, min(split * 32 + 32, L))`. Selected tokens map to `block_id * ratio + offset`, tail tokens to `tail_start + (j - sel_len)`. Positions outside `[0, k_len)` are masked; the load clamps to `k_len - 1`.
- Partial math: per lane two `fma` chains over the even and the odd dims, summed, then `reduce8` across lanes. The softmax is in base 2 (`exp2`), `m_acc` starts at `-INFINITY` with `p_wt = (y == -INFINITY) ? 0 : exp2(y - m_new)`, and `acc = fma(p, v, acc)`. `store_partial` canonicalizes `(m_acc, l_acc)` through `QsSplitAttnRule::canonical_ml` (`(-INFINITY, 0)` when empty, `(-INFINITY, qNaN)` when non-finite).
- Merge: simdgroup 0 takes `M = max` over splits with `l > 0`, `w_j = exp2(m_j - M)` (0 when `l_j <= 0`), accumulates `Z = simd_sum(w_j * l_j)` unconditionally so producer-marked `(-INFINITY, qNaN)` propagates via `0 * qNaN = NaN` with zero per-split checks before the barrier, and finalizes via `QsSplitAttnRule::merge_denom`. All 256 threads accumulate `a[j & 3] = fma(w_j, pacc[j], a[j & 3])` and write `bfloat(QsSplitAttnRule::finish((a0 + a1) + (a2 + a3), Z))` (`0` when `Z == 0`, `NaN` when poisoned).
- The header states 0-ULP matches with `v1_qsa_select_packed_f32_k512_d11` (select) and `v1_qsa_decode_merge_ns65` (merge). No test in turbonax or qwen4 names these v1 kernels.

## Tests

- `attn bf16: occupancy gate and zero-default contracts` in `groups/qsa/src/bf16_qsa.zig`.
- `gpu-attn-nonfinite: SparseDecodeMergeCore propagates NaN and Inf` and `gpu-attn-nonfinite: SparseDecodeParts+Merge propagates K=NaN and Q=-Inf all-scores -Inf` in `tests/gpu_attn_nonfinite_test.zig`.
- qwen4: `qwen4 Step 3 live GPU: turbonax_qsa NAX INT8 prefill + split-KV decode (NS=64 & NS=65) parity vs BF16 QSA` (partial and merge as the reference) and `qwen4-1m: tiled QSA score+select bit-exact vs untiled on NAX INT8 and BF16 fallback paths` (select, tiled against untiled).
- `tools/turbonax_air_check.zig`: `STACK_ALLOCA_BUDGETS` allows 6 (`qsa_select_topk`), 12 (`qsa_gather_decode_partial_bf16`) and 3 (`qsa_gather_decode_merge_bf16`) stack allocas. `NONFINITE_ALLOWLIST` allows 14 calls in this file that the non-finite lint counts (`min`, `max`, `clamp`, `simd_max`, `isnan`).

## Limits

- Select: `ids` last dim must be 512 (`QSA_SELECT_K`); `ratio > 0`; `scores` rank 2 or 3 with a leading 1.
- Partial: head dim 256 (`QSA_MAX_HEAD_DIM`), one query position, `hq == 8 * hkv` (`QSA_GQA_SERVED`), `k_len > 0`, `n_splits > 0`, `kv_len >= k_len`.
- Partial: the dispatcher does not check that `n_splits * 32 >= L`. Positions past the last split are dropped. With `kb = 512`, `ratio = 4` and `n_splits = 65`, `L <= 2051` fits in 2080.
- Partial: the block-prefetch path (`kRatioDivCh = 1`) fills `bp[0 .. CH / ratio - 1]` and reads `bp[jj / ratio]` for `jj < 32`. When `ratio` does not divide 32, the last reads use entries the loop did not fill. The dispatcher accepts any `ratio > 0`; the qwen4 callers pass the ratio from the model config.
- Merge reads exactly 65 splits (`kNs`, `QSA_DECODE_MERGE_NS`). The partial dispatcher accepts other `n_splits`; the caller must pass 65.
- `psoMetrics` sets `static_tg_memory_bytes` to 0, so the SRAM part of `validatePsoOccupancy` cannot fail on a real PSO.
- Metal only.
