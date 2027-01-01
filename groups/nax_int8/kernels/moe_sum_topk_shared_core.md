# moe_sum_topk_shared_core

`MoeSumTopkCore` adds the 8 selected expert outputs for each token into one row and then adds the shared expert contribution `shared * sigmoid(gate)`. It is the final step of the HINT8 MoE block. It is a KGDAG `MapCore`. The same file holds the two input loaders, the epilogue hook and the store that fill its slots.

## Graph

This is the graph `nax_int8_moe_sum_topk_shared_inv_v4_bf16` from `groups/nax_int8/src/graphs.zig` (`makeSumTopkGraph`). The stack is `InvPairTopk8Bf16Loader` then `MoeSumTopkCore` then a store chain `SharedSigmoidGateAddHook` (prologue) and `Bf16Vec8Store` (leaf). Small-M contiguous decode/verify reduction is served by `moe_unified_decode_core.qkh.hpp`.

```mermaid
flowchart LR
  subgraph G["graph nax_int8_moe_sum_topk_shared_v4_bf16"]
    yp["y_pairs<br/>BF16 [M*8, 2048]"]
    inp["inv_pair<br/>U32 [M*8] (inv graph only)"]
    sh["shared<br/>BF16 [M, 2048]"]
    gt["gate<br/>BF16 [M]"]
    in["in slot<br/>ContigTopk8Bf16Loader"]
    core["MoeSumTopkCore<br/>map core, 256 threads"]
    pre["store prologue<br/>SharedSigmoidGateAddHook"]
    st["store slot<br/>Bf16Vec8Store"]
    out["out<br/>BF16 [M, 2048]"]
    yp --> in --> core
    sh --> pre
    gt --> pre
    core --> pre --> st --> out
  end
```

The core reads no buffer directly. In `makeSumTopkGraph` the `store` slot holds node `nax_int8_bf16_vec8_store_with_shared_gate` (`Bf16Vec8Store`) whose `prologue` is node `nax_int8_shared_sigmoid_gate_add_hook` (`SharedSigmoidGateAddHook`). The generated store type is `QsChain<SharedSigmoidGateAddHook, ..., Bf16Vec8Store>`, which the core unwraps into a prologue part and a leaf store.

- `ContigTopk8Bf16Loader` (node `nax_int8_contig_topk8_bf16_loader`, `TG = 256`, verbatim plugin `src/w8a8/hint8_moe_fused.metal` `FUSED_MOE_MODE == 43` `SUM_TOPK_VEC8 == 1`): reads `y_pairs[tok*8 + k, col8]` for `k = 0..7` at `grid = (1, M, 1)`, `tg = (32, 8, 1)`.
- `ContigTopk8Bf16Tg32Loader` (node `nax_int8_contig_topk8_bf16_tg32_loader`, **our addition**, not in plugin): delegates 0-ULP identically to `ContigTopk8Bf16Loader` with `kTgThreads = 32` (`graph_nax_int8_moe_sum_topk_shared_v4_tg32_bf16`, `encodeSumTopkSharedTg32`), launching `grid = (8, M, 1)`, `tg = (32, 1, 1)` so `M = 4..16` fills 32..128 TGs instead of 4..16 TGs while keeping the existing `TG = 256` graphs' AIR byte-identical.
- `InvPairTopk8Bf16Loader` (node `nax_int8_inv_pair_topk8_bf16_loader`): reads `r = inv_pair[tok*8 + k]` and then `y_pairs[r, col8]` for `k = 0..7`.
- `SharedSigmoidGateAddHook`: preloads `sigmoid(gate[tok])` and `shared[tok, col8..col8+7]`, then `apply8` writes `fma(shared, sigmoid(gate), acc)`.
- `Bf16Vec8Store` (node `nax_int8_bf16_vec8_store_with_shared_gate`): stores 8 BF16 values at `out[tok, col8]`.

## Inputs and outputs

| Buffer | Graph | Type | Shape | Layout |
|---|---|---|---|---|
| `y_pairs` | both | BF16 | `[M * 8, 2048]` | Row-contiguous |
| `inv_pair` | inv | U32 | `[M * 8]` | Contiguous |
| `shared` | both | BF16 | `[M, 2048]` | Row-contiguous |
| `gate` | both | BF16 | `[M]` | 1D, contiguous |
| `out` | both | BF16 | `[M, 2048]` | Row-contiguous, non-aliasing |
| Params | both | `SumTopkParams` | `.m_tokens: u32` | Inline parameter buffer |

Buffer slots for the contig graph: 0 `y_pairs`, 1 `shared`, 2 `gate`, 3 `out`, params at 4. For the inv graph: 0 `y_pairs`, 1 `inv_pair`, 2 `shared`, 3 `gate`, 4 `out`, params at 5 (`sum_topk_shared.zig` test). The core tile is `m = 1, n = 2048, k = 8` (`TILES_SUM_TOPK`).

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | `kOut`, `RowState`, `preload_indices`, `load_topk8`, `apply`; BF16 in, FP32 out | `groups/nax_int8/src/graphs.zig` |
| `store` | `store8(b, tok, col8, k_out, out0, out1)`; an optional prologue hook with `preload_gate`, `preload_shared`, `apply8` | Same file |

`MAP_SLOTS_SUM_TOPK` in `src/graphs.zig` holds the slot contracts: `in` maps BF16 to FP32 and `store` maps FP32 to BF16 or FP32 at row-segment granularity. The bound `kOut` comes from `TNX_SUPPORTED_K_OUT`, passed to the core header by the generator from `SUPPORTED_K_OUT = 2048`. `build.zig` passes every `.qkh.hpp` file under `groups/` to the generator.

## Dispatch

- Grid: `(ceil(K_OUT / 8 / 256), M, 1)`, which is `(1, M, 1)` for `K_OUT = 2048`. Threadgroup: `(32, 8, 1)` (256 threads). Threadgroup memory: 0 bytes; no barrier.
- Scalar param: `SumTopkParams { m_tokens }`. `tok = QS_BLOCK_IDX_Y()` and tokens past `m_tokens` return at once.
- Chips: Metal 4.0. `encodeSumTopkSharedInv` in `groups/nax_int8/src/sum_topk_shared.zig` refuses a non-Metal device and checks SIMD width 32 and at least 256 threads per threadgroup.
- Zig dispatcher: `encodeSumTopkSharedInv` (re-exported from `root.zig`). `SUM_TOPK_INV_CONTRACT` validates shapes and dtypes first. Callers must issue `enc.memoryBarrierBuffers()` before the call when an input was written earlier in the same encoder; the inv form takes no dummy `DEP` buffer.

## Exactness

- Math mode: `mlx_safe` (`resolveGraphMathMode` in `tools/turbonax_fusion_gen.zig`).
- The 8 expert rows are added in fixed order `k = 0..7` with FP32 accumulation and `#pragma clang fp reassociate(off)`, matching `FUSED_MOE_MODE == 43` (`SUM_TOPK_VEC8 == 1`, `TOPK == 8`) in `src/w8a8/hint8_moe_fused.metal` bit for bit.
- The shared term is `fma(shared, sigmoid(gate), acc)` in FP32, then one BF16 round-to-nearest-even store (`static_cast<bfloat>` on the vector and `qs_f32_to_bf16_rne` in `apply`).
- `gate` is read once per row on lane 0 and broadcast with `simd_broadcast`; `inv_pair` is preloaded on lanes 0 to 7 before the column guard so all 32 lanes stay active.

## Tests

- `gpu-parity: served-dispatch PR1 per-row bit-exact (distinct sentinels + guard) + derived f64 oracle` and `gpu-abba: served-dispatch PR1 per-row bit-exact + count-weighted A/B/B/A` in `tests/gpu_served_dispatch_gate.zig` cover the four `moe_sum_topk_shared` rows.
- `host: SUM_TOPK_CONTRACT accepts every covered moe_sum_topk_shared row and refuses uncovered widths/dtypes` in `tests/gpu_served_dispatch_gate.zig`.
- `nax_int8/sum_topk_shared: comptime ABI slots and fail-closed shape/dtype contracts` in `groups/nax_int8/src/sum_topk_shared.zig`.
- The all-shader AIR lint and fast-math check in `tools/turbonax_air_check.zig` compiles and checks both generated shaders.

## Limits

- `K_OUT` must be 2048 (`SUPPORTED_K_OUT`; any other value is `error.InvalidShape`).
- `M` must be at least 1, and `M * 8` must fit `u32`. `y_pairs` rows must equal `M * 8`.
- `inv_pair` must be `[M * 8]` U32; an out-of-range row index in it is not checked by the kernel.
- `gate` is `[M]` (1D); `inv_pair` is 1D. Rank mismatches are refused.
- Metal only.
