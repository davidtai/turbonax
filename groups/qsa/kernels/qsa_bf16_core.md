# qsa_bf16_core

This file holds two BF16 cores for sparse attention (QSA) prefill and their four slot hooks. `SparseBlockScoreCore` scores each key block against the index queries: `scores[s, blk] = sum over h of relu(dot(q_idx[h, s, :], k_pool[blk, :]))`, with an optional causal block mask. `SparseGatherSdpaPrefillCore` runs attention for each query row and query head over the keys of its selected blocks plus a causal local tail. It uses an online FP32 softmax and writes a BF16 output.

## Graph

Both graphs are built by `makeMapGraph` in `groups/qsa/src/bf16_qsa_graphs.zig`: one `MapCore` with a loader in `in` and a store in `store`. Example, `qsa_score_bf16` (`graph_qsa_score_bf16`):

```mermaid
flowchart LR
  subgraph G1["graph qsa_score_bf16"]
    q["q_idx bf16 [h_idx, s_len, 128]"]
    kp["k_pool bf16 [nb, 128]"]
    in1["in slot<br/>SparseScoreBf16Policy"]
    c1["SparseBlockScoreCore<br/>MapCore"]
    st1["store slot<br/>SparseScoreStore"]
    out1["scores f32 [s_len, nb]"]
    q --> in1 --> c1
    kp --> c1
    c1 --> st1 --> out1
  end
```

`qsa_gather_prefill_bf16` (`graph_qsa_gather_prefill_bf16`) uses `SparseGatherSdpaPrefillCore` with `SparseGatherBf16Loader` in `in` (reads `q`) and `SparseGatherBf16Store` in `store` (writes `out`). The core reads `k`, `v` and `blk_ids` directly through the bindings.

The score core reads `Policy::kIdxDim` (128) from the `in` part and reads `q_idx` and `k_pool` through the bindings; it writes through `Binding::eval_store`. The gather core reads `q` through `Binding::eval_in` and writes through `Binding::eval_store`.

## Inputs and outputs

| Graph | Buffer | Type | Shape | Notes |
|---|---|---|---|---|
| score | `q_idx` | bf16 | `[h_idx, s_len, 128]` or `[1, h_idx, s_len, 128]` | Row-contiguous, read-only. |
| score | `k_pool` | bf16 | `[nb, 128]` or `[1, nb, 128]` | Row-contiguous, read-only. |
| score | `scores` | f32 | `[s_len, nb]` | Row-contiguous, written. Masked blocks get `-INFINITY`. |
| gather | `q` | bf16 | `[hq, s_len, d_head]` or `[1, hq, s_len, d_head]` | Row-contiguous, read-only. |
| gather | `k`, `v` | bf16 | `[hkv, kv_len, d_head]` or `[1, hkv, kv_len, d_head]` | Layout `inner_unit` (strided rows allowed); strides go in `k_s1`, `k_s2`, `v_s1`, `v_s2`. |
| gather | `blk_ids` | int32 | `[s_len, ktop]` | Row-contiguous, read-only. Block ids per query row; negative ids are skipped. |
| gather | `out` | bf16 | same as `q` | Row-contiguous, written. |

Params (derived by `params.HostParamsType`, sizes checked at compile time):
- `QsaScoreParams { nb, s_len, h_idx, blk_size, q_offset, is_causal }`, 24 bytes.
- `QsaGatherPrefillParams { hq, hkv, s_len, kv_len, d_head, ktop, blk_size, q_offset, local_tail, scale, k_s1, k_s2, v_s1, v_s2 }`, 56 bytes.

Host options: `QsaScoreOptions { blk_size, q_offset, is_causal }` and `QsaGatherPrefillOptions { blk_size, q_offset, local_tail, scale }`.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| score `in` | `kIdxDim` constant and `apply()` over `q_idx` | `groups/qsa/src/bf16_qsa_graphs.zig` (`node_sparse_score_bf16_policy`) |
| score `store` | `apply()` that writes `scores` | Same file (`node_sparse_score_store`) |
| gather `in` | `apply()` over `q` | Same file (`node_sparse_gather_bf16_loader`) |
| gather `store` | `apply()` that writes `out` | Same file (`node_sparse_gather_bf16_store`) |

Each slot has one part. The graph catalog is `BF16_GRAPHS` in the same file; `groups/qsa/src/graphs.zig` adds it to `GRAPHS`.

## Dispatch

- `SparseBlockScoreCore`: grid `(ceil(nb / 4), s_len, 1)`, threadgroup `(128, 1, 1)` (4 simdgroups, one block per simdgroup), 0 bytes SMEM.
- `SparseGatherSdpaPrefillCore`: grid `(s_len, hq, 1)`, threadgroup `(32, 1, 1)` (one simdgroup per query row and head), 0 bytes SMEM.
- Zig dispatchers: `encodeQsaScore` and `encodeQsaGatherPrefill` in `groups/qsa/src/bf16_qsa.zig`. Each validates its `op_contract` (`QSA_SCORE_BF16_CONTRACT`, `QSA_GATHER_PREFILL_CONTRACT`), compiles the bundle and checks the PSO with `validatePsoOccupancy` before it binds.
- Chips: Metal only (`compileAndValidatePipeline` refuses other device kinds). NAX is not required.
- Ordering: the caller places `enc.memoryBarrierBuffers()` after the score and before the select that reads `scores`.

## Callers

Production, qwen4 e7d3741f:
- `encodeQsaScore`: `src/routes/forward_dataflow.zig:1649`, in `encodeQsaScoreSelectTiledBf16Fallback`. That function is called from `encodeForwardStepIntoEncoder` at `src/routes/forward_dataflow.zig:7986`, in the branch guarded by `guardSlowFallback(.qsa_sparse_fallback, ...)` (`:7973`).
- `encodeQsaGatherPrefill`: `src/routes/forward_dataflow.zig:8006`, same branch, when `m_u32 > 1`.
- `encodeQsaScore` is also called at `src/routes/gpu_step.zig:377` (`executeHint8SingleCmdBufStep`) and `src/routes/gpu_step.zig:623` (`executeOq4eSingleCmdBufStep`). Only tests call these two functions (`tests/gpu_qwen4_model_parity_test.zig:864`, `:924`, `:1009`).

No production caller in turbonax main 7ce97898.

Tests:
- turbonax: `tests/gpu_qsa_relu_nonfinite_test.zig:245`, `:257`; `tests/qsa_1m_context_gate.zig:845` (score). `tests/gpu_attn_nonfinite_test.zig:471`, `:485`, `:503` (gather).
- qwen4: `tests/gpu_qwen4_model_parity_test.zig:3375` (gather, as the BF16 reference); `:11133` and `:11151` call `encodeQsaScoreSelectTiledBf16Fallback`.

## Exactness

- Math mode: `precise` for both graphs (`GraphEntry.math_mode` default in `BF16_GRAPHS`, passed as `unserved_math_mode` in `groups/qsa/src/graphs.zig:2735` and resolved by `resolveGraphMathMode` in `tools/turbonax_fusion_gen.zig`).
- Score: each lane forms one 4-product sum from its 4 `bfloat` dims in FP32, `simd_sum` reduces the 32 lanes, and `qs_relu_nan_f32` clamps the result (NaN passes through). Heads add in order `h = 0 .. h_idx - 1`. With `is_causal != 0`, a block whose last key `blk * blk_size + blk_size - 1` is after `q_offset + s` gets `-INFINITY`.
- Gather: per key, `dot = fma(q, k, dot)` over the lane's `d_head / 32` dims, then `simd_sum(dot) * scale`. The softmax uses natural `exp`; the rescale factor is 0 while the running max is still `-INFINITY`. Updates are `l = l * e1 + e2` and `o = o * e1 + e2 * v`.
- Gather keys: first the selected blocks in `blk_ids` order, each `[bid * blk_size, min(bid * blk_size + blk_size, q_pos + 1, kv_len))`. With `local_tail != 0`, keys at or after `tail_start = (q_pos / blk_size) * blk_size` are skipped there and attended afterwards, from `tail_start` to `min(q_pos + 1, kv_len)`.
- Gather output: NaN if any lane's `q` is not finite or `l` is not finite. Otherwise `o * (1 / l)` when `l > 0`, and 0 when `l == 0` (a non-finite `o` is kept). The result is rounded to BF16 with `qs_f32_to_bf16_rne`.
- The header makes no 0-ULP claim against another kernel for these two cores.

## Tests

- `attn bf16: occupancy gate and zero-default contracts` and `attn bf16: qsa_score_bf16 contract refuses 32-bit score-grid and causal overflow` in `groups/qsa/src/bf16_qsa.zig`.
- `gpu-qsa-relu-nonfinite: SparseBlockScore propagates NaN and +Inf` in `tests/gpu_qsa_relu_nonfinite_test.zig`.
- `gpu-attn-nonfinite: SparseGatherSdpaPrefillCore propagates K=NaN and Q=-Inf all-scores -Inf` in `tests/gpu_attn_nonfinite_test.zig`.
- `qsa-1m: encodeQsaScore BF16 at nb=262144 and KvStats+KvPrep256+Prefill >256K` in `tests/qsa_1m_context_gate.zig` (Part A runs the score core at `nb = 262144`).
- qwen4: `qwen4 Step 3 live GPU: turbonax_qsa NAX INT8 prefill + split-KV decode (NS=64 & NS=65) parity vs BF16 QSA` uses the gather core as a reference (tolerance `3e-2`); `qwen4-1m: tiled QSA score+select bit-exact vs untiled on NAX INT8 and BF16 fallback paths` covers the score core.
- `tools/turbonax_air_check.zig`: `STACK_ALLOCA_BUDGETS` allows 2 stack allocas for `qsa_gather_prefill_bf16`; the comment above that list states that `qsa_score_bf16` is held to 0. `NONFINITE_ALLOWLIST` allows 4 min/max calls in this file.

## Limits

- Score: index dim is fixed at 128 (`QSA_IDX_DIM`, `kIdxDim`). `blk_size > 0`. `s_len * nb` must fit in u32, because the core indexes `scores` with a 32-bit `Coord.col_idx`. With `is_causal`, `q_offset + s_len - 1` and `nb * blk_size` must fit in u32.
- Gather: `d_head` must be a multiple of 32 and at most 256 (`QSA_MAX_HEAD_DIM`; the core holds 8 values per lane). `hq % hkv == 0`; `k` and `v` must have the same shape; `blk_ids` must be `[s_len, ktop]`.
- Gather skips only negative ids. The padding id `0x7fffffff` from `SparseSelectPackedCore` gives an empty key range because `k_end` is capped at `min(q_pos + 1, kv_len)`. qwen4 passes `blk_size = max(cfg.qsa.compress_ratio, 1)`.
- `psoMetrics` sets `static_tg_memory_bytes` to 0, so the SRAM part of `validatePsoOccupancy` cannot fail on a real PSO.
- Metal only.
