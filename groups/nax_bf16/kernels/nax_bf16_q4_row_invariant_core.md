# nax_bf16_q4_row_invariant_core

`Q4G64RowInvariantGemvCore` is a SIMT GEMV for MLX affine Q4-G64 weights: `y_out [M, N] = x_in [M, K] @ dequant(w_q)^T`. Each threadgroup owns one row `m` and 8 output columns. Every row runs the same lane-to-K assignment, the same ascending K order, the same FP32 FMA sequence and the same `simd_shuffle_xor` butterfly, whatever the value of `M`. So row `m` of an `M`-row call is bit-identical to an `M = 1` call; speculative decode verification depends on this. The file defines three activation loaders and three stores for BF16, F16 and F32.

## Graph

The three graphs come from `makeQ4RowInvGraph` in `groups/nax_bf16/src/oq4e_graphs.zig`. Each is a `MapCore` graph with slots `in` and `store`. Example, `nax_bf16_q4_g64_row_inv_bf16`:

```mermaid
flowchart LR
  subgraph G["graph nax_bf16_q4_g64_row_inv_bf16"]
    in["in slot<br/>Q4RowInvActBf16Loader<br/>(node q4_row_inv_act_bf16)"]
    core["MapCore kind<br/>Q4G64RowInvariantGemvCore"]
    st["store slot<br/>Q4RowInvStoreBf16"]
    in --> core --> st
  end
  x["x_in bf16 [M, K]"] --> in
  s["scales, biases bf16 [N, K/64]"] --> in
  wq["w_q u32 [N, K/8]"] --> core
  st --> y["y_out bf16 [M, N]"]
```

`nax_bf16_q4_g64_row_inv_f16` uses `Q4RowInvActF16Loader` and `Q4RowInvStoreF16`. `nax_bf16_q4_g64_row_inv_f32` uses `Q4RowInvActF32Loader` and `Q4RowInvStoreF32`. The nibble decode comes from `qs_q4_decode_word8` in `groups/nax_bf16/kernels/q4_decode_word8.qkh.hpp`.

## Inputs and outputs

| Buffer | Type | Shape | Notes |
|---|---|---|---|
| `x_in` | bf16, f16 or f32 | `[M, K]` | Read as 8-value vectors when the base address is 16-byte aligned, element by element otherwise (`is_x_aligned16`). |
| `w_q` | uint32 | `[N, K / 8]` | Q4, 8 nibbles per word, LSB first. Read as `uint4` when 16-byte aligned. |
| `scales`, `biases` | same dtype as `x_in` | `[N, K / 64]` | One per group of 64. |
| `y_out` | same dtype as `x_in` | `[M, N]` | One value per `(m, n)`; written by lane `lk == 0` of each column group. |

`Params` is `Q4RowInvParams` with `m_dim`, `n_dim`, `k_dim` (u32). The graphs mark `n_dim` and `k_dim` as Metal function constants (`withFnConstParams`, slots 0 and 1). `buildQ4RowInvFnConstants` fails at compile time if `m_dim` is ever marked as a function constant.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` | `is_x_aligned16(b)`, `load_x8(b, row_base, k_idx, aligned16, x0, x1)` (8 values as two `float4`), `load_sb(b, idx, ws, wb)` (scale and bias as `float`) | `makeQ4RowInvActNode` and the three `node_q4_row_inv_act_*` in `groups/nax_bf16/src/oq4e_graphs.zig` |
| `store` | `store(b, idx, float v)` writing `y_out[idx]` | `makeQ4RowInvStoreNode` and the three `node_q4_row_inv_store_*` in the same file |

The slot contracts in `makeQ4RowInvGraph` accept one tile, `{1, 8, 64}`, and the same dtype for the `in` slot input and output.

## Dispatch

- Grid: `(M, ceil(N / 8), 1)`. Threadgroup: `(64, 1, 1)`, 2 simdgroups. Threadgroup memory: 0 bytes. The header comment and the dispatcher agree.
- Layout inside a threadgroup: 8 lanes per output column (`LPR = 8`), 4 columns per simdgroup, 8 columns per threadgroup (`BN = 8`). Column `n = n_blk * 8 + sgi * 4 + (lane >> 3)`.
- Work per lane: in each 256-value block, lane `lk = lane & 7` handles 32 values (4 words) at `bi * 256 + lk * 32` with group index `bi * 4 + (lk >> 1)`. The next block's words and scales are loaded before the current block is summed. When `K / 64` is not a multiple of 4, the lanes `lk < 2 * tail_g` handle the last `tail_g` groups.
- Zig dispatchers in `groups/nax_bf16/src/q4_row_inv_dispatch.zig`: `encode` (runtime params), `encodeFc` (requires a prewarmed `(n_dim, k_dim)` pipeline, binds it with `requireAndBindSpecialized`, returns `PipelineNotPrepared` if it is missing), `prewarmQ4RowInvFc`, `kernelBundle`, `buildQ4RowInvFnConstants`. `groups/nax_bf16/src/root.zig` exports `prewarmQ4RowInvFc` and `encodeQ4RowInvFc`. All paths refuse a pipeline with `max_tg_threads < 64` (`OccupancyFloorViolated`).

## Callers

- turbonax production: none. `groups/nax_bf16/src/root.zig:91` to `:93` list the three bundles in `OQ4E_BUNDLES` for AOT capture.
- qwen4 production: `src/shared/fc_dispatch.zig:116` (`encodeQ4RowInv`) calls `encode` at `:123` when FC is not required, otherwise `encodeFc` at `:124`; on `PipelineNotPrepared` it calls `prewarmQ4RowInvFc` at `:130` and retries `encodeFc` at `:131`. `encodeQ4RowInv` is called by `src/shared/linear_dispatch.zig:250` (`.q4_g64` linears at `M == 1`) and `:283` (`M` 2 to 16 when the MLX Q4 GEMM cannot run, or always when `scratch.q4_force_row_inv` is set, see `:255`). `src/metal_executor.zig:570` prewarms the BF16 pipeline at model load.
- qwen4 test-only paths: `src/routes/gpu_step.zig:617` and `:699` call `encode` inside `executeOq4eSingleCmdBufStep`, which is called only by `tests/gpu_qwen4_model_parity_test.zig:1009`.
- turbonax tests: `tests/gpu_fn_const_parity.zig:563`, `:571`, `:576`, `:583`.
- qwen4 tests: `tests/gpu_qwen4_model_parity_test.zig:6216`, `tests/gpu_fc_prewarm_test.zig:596`.

## Exactness

- Math mode: `mlx_safe` (set by `.math_mode = "mlx_safe"` in the `GRAPHS` entries of `groups/nax_bf16/src/oq4e_graphs.zig`). The accumulation runs under `#pragma clang fp reassociate(off)`.
- Decode: `as_type<half4>(nibble | 0x6400) - 1024.0h` gives the nibble value 0 to 15 exactly, then it is widened to `float4`.
- Per 32-value chunk (`qs_q4ri_accum32`): `dp = fma(x, w, dp)` over four 8-value words in `float4` lanes, `xs += x`; then `d = (dp.x + dp.y) + (dp.z + dp.w)`, `sx = (xs.x + xs.y) + (xs.z + xs.w)` and `acc = fma(d, ws, fma(sx, wb, acc))`.
- Lane reduction: `acc += simd_shuffle_xor(acc, 1)`, then 2, then 4.
- Store: `bfloat(v)`, `half(v)` or the F32 value.
- The header claims 0-ULP row invariance for any `M`. It does not claim a bit match with MLX `qmv`.

## Tests

- `gpu-fn-const-parity: comptime contract for specialized vs runtime-kept graphs (Tier 1 + Tier 2)` in `tests/gpu_fn_const_parity.zig` (`n_dim` and `k_dim` are function constants; `m_dim` stays runtime).
- `gpu-fn-const-parity: live Metal 0-ULP parity, fail-closed refusal, and zero request compile (Tier 1 + Tier 2)` in the same file, Rank 5b: shapes `N = 2048, K = 512` and `N = 1024, K = 2048` at `M = 1` and `M = 8`. It checks `PipelineNotPrepared` before prewarm, a bit-identical FC result against `encode`, and no new pipeline on the FC encode.
- The comptime slot checks in `buildQ4RowInvFnConstants`.
- qwen4: `tests/gpu_qwen4_model_parity_test.zig:6216` (Part C, `encode` on GPU-quantized weights against a BF16 matmul) and `tests/gpu_fc_prewarm_test.zig:596` (`encodeFc` refuses an unprepared cache).
- No turbonax test compares the output with stock MLX or checks row invariance across `M` directly.

## Limits

- `K >= 64` and `K % 64 == 0`. The kernel also returns early for other `K`, and the contract refuses them.
- `x_in`, `scales`, `biases` and `y_out` must have the same dtype (bf16, f16 or f32). Mixed output dtypes are refused; the dispatcher header names v1 `gemvQ4G64RowInvariantWithDtype` as the mixed form it does not cover.
- `prewarmQ4RowInvFc` refuses `n_dim == 0` and invalid `k_dim` with `InvalidShape`.
- One threadgroup per row, so the grid grows linearly with `M`; there is no weight reuse across rows.
- Metal only (the body compiles only under `__METAL_VERSION__`).
