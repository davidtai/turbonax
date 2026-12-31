# qsa_decode_core

The file holds two cores for S=1 sparse attention decode with a split KV cache (head dim 256, GQA 8, 2 KV heads). `QsaDecodePartsCore` computes online softmax attention over one split of the selected blocks plus the tail and writes unnormalized partial outputs `pacc` and `(max, sum)` pairs `pml`. `QsaDecodeMergeCore` combines the splits into the final bf16 output `out`. The file also holds their loaders and stores, including the swappable `QsaDecodeMergeNs65Loader` and `QsaDecodeMergeNs64Loader`.

## Graph

Example graphs: `qsa_decode_parts_gqa8_ch32_bf16` (`groups/qsa/src/graphs.zig:1018`) and `qsa_decode_merge_ns65_bf16` / `qsa_decode_merge_ns64_bf16` (`graphs.zig:1158`). They serve the recorded dispatch rows L262 (parts), L271 (merge, NS=65) and L759 (merge, NS=64). Each is a `MapCore` with a loader in `in` and a store in `store`. The merge graph's loader picks `ns` via its `kNs` constant (65 or 64).

```mermaid
flowchart LR
  subgraph P["graph qsa_decode_parts_gqa8_ch32_bf16"]
    in1["in slot<br/>QsaDecodeKvBf16Loader"]
    c1["QsaDecodePartsCore<br/>MapCore"]
    st1["store slot<br/>QsaDecodePartialStore"]
    in1 --> c1
    c1 --> st1
  end
  subgraph M["graph qsa_decode_merge_ns65_bf16 / ns64"]
    in2["in slot<br/>QsaDecodeMergeNs65Loader (NS=65)<br/>or QsaDecodeMergeNs64Loader (NS=64)"]
    c2["QsaDecodeMergeCore<br/>MapCore"]
    st2["store slot<br/>QsaDecodeMergeBf16Store"]
    in2 --> c2
    c2 --> st2
  end
  q["q bf16 [1, 16, 1, 256]"] --> in1
  k["k bf16 [1, 2, kv_cap, 256]"] --> in1
  v["v bf16 [1, 2, kv_cap, 256]"] --> in1
  bl["blocks i32 [1, 1, 512]"] --> in1
  st1 --> pacc["pacc f32 [16, ns, 256]"]
  st1 --> pml["pml f32 [16, ns, 2]"]
  pacc --> in2
  pml --> in2
  st2 --> out["out bf16 [1, 16, 1, 256]"]
```

The core calls hook helpers on `Bindings` and the loader constants (`kGqa`, `kCh`, `kRatioDivCh`, `kNs`); the slot `apply()` functions are not used on the Metal path.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `q` | bf16 | `[1, 16, 1, 256]` | Row-contiguous, read-only, 16B aligned. |
| `k`, `v` | bf16 | `[1, 2, kv_cap, 256]` | Strided view, read-only, 16B aligned; `s3 = 1`, `s2 = 256`, `s1 >= kv_cap * 256`, `kv_cap >= kv_len`. |
| `blocks` | int32 | `[1, 1, 512]` | Row-contiguous, read-only; selected block ids in ascending order, padded with `0x7fffffff`. |
| `pacc` | f32 | `[16, ns, 256]` | Row-contiguous, written by parts, 16B aligned; read-only for merge. Partial for (head, split) at `(head * ns + split) * 256`. |
| `pml` | f32 | `[16, ns, 2]` | Row-contiguous, written by parts; `(max, sum)` at `(head * ns + split) * 2`; read-only for merge. |
| `out` | bf16 | `[1, 16, 1, 256]` | Row-contiguous, written by merge. |

`ns` is `plan.n_splits`, 64 or 65; `kb` is fixed at 512.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| parts `in` | Loader over `q`, `k`, `v`, `blocks` (and `nk`, `nv`, `ancb` for tree verify) with `kGqa`, `kCh`, `kRatioDivCh`, `kHasTree`. | `groups/qsa/src/graphs.zig` (`node_qsa_decode_kv_bf16_loader`, `node_qsa_decode_kv_bf16_batched_loader`, `node_qsa_decode_kv_bf16_tree_loader`) |
| parts `store` | Store hook over `pacc`, `pml`. | Same file (`node_qsa_decode_partial_store`) |
| merge `in` | Loader over `pacc`, `pml` with `kNs`. | Same file (`node_qsa_decode_merge_ns65_loader`, `node_qsa_decode_merge_ns64_loader`, `node_qsa_decode_merge_ns65_batched_loader`) |
| merge `store` | Store hook over `out`. | Same file (`node_qsa_decode_merge_bf16_store`) |

`QsaDecodeSplitPlan` in `groups/qsa/src/decode.zig` is the single owner of `ns` that ties `encodeDecodeParts` and `encodeDecodeMerge` together.

## Dispatch

- Parts: grid `(ns, 2, 1)`, threadgroup `(256, 1, 1)` (8 simdgroups, one per GQA head); threadgroup memory 0. Template macros `TNX_QSA_HEAD_DIM` (256), `TNX_QSA_GQA_SERVED` (8), `TNX_QSA_DECODE_CH` (32), all `static_assert` checked. Kernel params: `ratio`, `k_len`, `kb`, `scale`, `ns`, `bl_s2`, `q_s1`, `q_s3`, `k_s1..3`, `v_s1..3`.
- Merge: grid `(16, 1, 1)`, threadgroup `(256, 1, 1)`; threadgroup memory `roundUp16((ns + 1) * 4)` = 272 bytes; one `threadgroup_barrier`. `TNX_QSA_DECODE_NS_65` / `TNX_QSA_DECODE_NS_64` set `kNs`. Kernel param: `hq`.
- Chips: Metal 4.0 (`__METAL_VERSION__ >= 400`). The dispatch refuses non-Metal devices and a PSO with SIMD width != 32 or fewer than 256 threads per threadgroup.
- Zig dispatch: `encodeDecodeParts`, `encodeDecodeMerge`, `QsaDecodeSplitPlan.init(kv_len, kb, ratio)` in `groups/qsa/src/decode.zig`. The plan accepts only `kb = 512`, `ratio = 4`, `kv_len >= 2048` and `ns` in {64, 65}; each encoder re-derives the plan and refuses a forged one.

## Many requests

`qsa_decode_parts_requests_bf16` attends the rows of many requests in one launch. It runs `QsaDecodePartsCore` with the loads of `QsaDecodeKvBf16TreeLoader`; `QsaDecodeKvBf16RequestsLoader` only tells the core to read the values of each request from the [request table](../../common/kernels/request_table.md). The launch form comes from v1's pooled attention (`QSA_KERNEL 40`, one threadgroup per split, KV head and row).

- Grid: `(65, 2, m_tot)`. Threadgroup: `(256, 1, 1)`. `m_tot` counts the rows of all requests.
- `k` and `v` are pools `[places, 2, kv_cap, 256]`. `nk` and `nv` are the K and V of the step, `[1, 2, m_tot, 256]`: a request reads only its own rows.
- `ancb` has one mask per row. Bit `j` is row `j` of the same request. A chain is a tree in which every row sees all rows before it, so there is no other mode.
- A request with `pos` tokens and `extra_blocks` new blocks reads blocks below `pos / 4 + extra_blocks`.
- `pacc` is `[m_tot, 16, 65, 256]`, about 1 MiB per row. `encodeDecodeMergeGateWithPso` with `many_requests = true` merges all rows in one launch.
- Every row has the bits that its request has alone.
- Zig dispatch: `encodeAttentionRequestsWithPso` in `groups/qsa/src/many_requests.zig`. Limits per request: those of `QsaDecodeTreeSplitPlan`, so 1 to 8 rows and at least 512 blocks.

## Exactness

- Math mode: `mlx_safe` (served rows `tnx_qsa_decode_parts`, `tnx_qsa_decode_merge`).
- Parts: `q * scale * log2(e)` (`1.44269504088896340736`). A binary search counts selected blocks (`blocks != 0x7fffffff`); `L = nsel * ratio + (k_len % ratio)`. Split `split` covers positions `[split * 32, min(split * 32 + 32, L))`. Selected tokens take positions `block_id * 4 + (j & 3)`, tail tokens `tail_start + (j - sel_len)`; out-of-range positions are masked. Dot product over the 8 dims per lane in `fma` order, reduced across the 32 lanes by `reduce8`; softmax in base 2 (`exp2`), `m_acc` starts at `-INFINITY` with `p_wt = (y == -INFINITY) ? 0 : exp2(y - m_new)`; `acc = fma(p_wt, v, acc)`. Served fast path for `ratio == 4` with 16B aligned contiguous `k`/`v`; a general strided loop gives the same arithmetic. `pml` is canonicalized through `QsSplitAttnRule::canonical_ml` (`groups/common/kernels/split_attn_nonfinite.qkh.hpp`): `(-INFINITY, 0)` when empty, `(m, l)` when finite and `l > 0`, `(-INFINITY, qNaN)` otherwise.
- Merge: warp 0 computes `M = max` over splits with `l > 0`, `w_j = exp2(m_j - M)`, accumulates `Z = sum(w_j * l_j)` unconditionally by `simd_sum` (so producer-marked `(-INFINITY, qNaN)` propagates via `0 * qNaN = NaN` with zero per-split checks before the barrier), and finalizes `Z` via `QsSplitAttnRule::merge_denom`. All 256 threads accumulate `a0..a3` with `fma(w_j, pacc[j], a_k)` cycling `j & 3`, then write `bfloat(QsSplitAttnRule::finish((a0 + a1) + (a2 + a3), Z))` (`0` when all splits are empty, `NaN` when poisoned).
- The file header states 0-ULP equivalence with `tnx_qsa_decode_parts` and `tnx_qsa_decode_merge` (`src/attention/qsa.metal`).

## Tests

- `qsa/decode: single-owner QsaDecodeSplitPlan ties parts and merge NS=64/65 (A2)` in `groups/qsa/src/decode.zig`.
- `tests/qsa_served_gate.zig` families `qsa_decode_parts` and `qsa_decode_merge` (`runQsaRow`, `runQsaSyntheticAndOracleTests` and mutants M8 and M9 in `runQsaKernelMutantTests`): 0-ULP against the verbatim kernels, guarded buffers, f64 oracle for NS 64 and 65. They run from `gpu-parity: served-dispatch PR1 per-row bit-exact (distinct sentinels + guard) + derived f64 oracle` and `gpu-abba: served-dispatch PR1 per-row bit-exact + count-weighted A/B/B/A` in `tests/gpu_served_dispatch_gate.zig`.
- Many requests: `gpu-qsa-requests-attention-parity` in `tests/gpu_qsa_requests_attention_parity.zig`, against `encodeDecodePartsTree` for one request at a time, with seven broken kernels.
- Zero-overhead proofs 13 (`qsa_decode_parts_gqa8_ch32_bf16`) and 14 (`qsa_decode_merge_ns65_bf16`) in `tools/turbonax_air_check.zig`.

## Limits

- Parts: `q` must be `[1, 16, 1, 256]`; `k`, `v` must be capacity-strided with `s3 = 1`, `s2 = 256`, `s1 >= kv_cap * 256`; `blocks` must be `[1, 1, 512]`.
- Plan refuses `kv_len == 0`, `kb != 512`, `ratio != 4`, `complete_nb < kb`, and `ns` not in {64, 65}.
- Merge checks `pacc [16, ns, 256]`, `pml [16, ns, 2]`, `out [1, 16, 1, 256]`. No NS=64 zero-overhead proof found.
- The caller must issue `enc.memoryBarrierBuffers()` before parts and between parts and merge.
- Metal only; no fallback on other backends.
