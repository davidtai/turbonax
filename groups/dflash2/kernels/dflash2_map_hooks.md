# dflash2_map_hooks

`dflash2_map_hooks.qkh.hpp` is a header of loader hooks for DFlash2 operations that run on the shared `qs_cores::MapCore`, not a kernel with its own launch. It holds two families:

- `Dflash2DynConvV2Loader<kStage, kFixedLb>` and its named variants: the grouped dynamic convolution V2 for stage 0 and stage 1, generic `lb_len` or fixed `L in {2, 3, 4, 8}`.
- `Dflash2AttnMergeLoader`: the split-K attention merge.

The store for all of these graphs is the shared `StoreBf16HwElem` node from `packages/groups/fusion/kernels/drf04_hooks.qkh.hpp`.

## Graph

Built from the KGDAG. Each loader fills the `in` slot of a shared `MapCore` graph in `groups/dflash2/src/graphs.zig`; the `store` slot is `node_store_bf16_hw_elem` (`StoreBf16HwElem`). The example is the generic stage-0 conv graph `dflash2_dyn_conv_v2_s0_bf16`.

```mermaid
flowchart LR
  subgraph G["graph dflash2_dyn_conv_v2_s0_bf16"]
    act["in slot<br/>Dflash2DynConvV2S0Loader"]
    core["MapCore kind<br/>(shared qs_cores::MapCore)"]
    st["store slot<br/>StoreBf16HwElem"]
    act --> core
    core --> st
  end
  x["x bf16 [L, 2048]"] --> act
  dyn["dyn_flat bf16"] --> act
  base["base bf16"] --> act
  st --> y["act bf16 [L, 2048]"]
```

| Graphs | `in` node | Extra inputs | Served steps |
|---|---|---|---|
| `dflash2_dyn_conv_v2_s0_bf16` | `Dflash2DynConvV2S0Loader` | `x`, `dyn_flat`, `base`, `lb_len` | `msv_q4dflash2_dyn_conv_v2` stage 0 |
| `dflash2_dyn_conv_v2_s1_bf16` | `Dflash2DynConvV2S1Loader` | plus `res` | stage 1 |
| `dflash2_dyn_conv_v2_s0_lb{2,3,4,8}_bf16` | `Dflash2DynConvV2S0Lb*Loader` | `x`, `dyn_flat`, `base` (no `lb_len` param) | fixed-length stage 0 |
| `dflash2_dyn_conv_v2_s1_lb{2,3,4,8}_bf16` | `Dflash2DynConvV2S1Lb*Loader` | plus `res` | fixed-length stage 1 |
| `dflash2_attn_merge_bf16` | `Dflash2AttnMergeLoader` | `part`, `ml`, `splits`, `rows` | `msv_q4dflash2_attn_merge` |

In `graphs.zig` the generic conv graphs use `makeSharedMapGraph` (element granularity, `splits` operands as `scalar_u32`), and `dflash2_attn_merge_bf16` uses the same helper with `elemRoBuf("part", VT_F32)`, `elemRoBuf("ml", VT_F32)` and scalar `splits`, `rows`.

## Inputs and outputs

DynConv V2 (`H = 2048`, `KS = 2`, `GS = 16`, `GROUPS = 128`):

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x` | bfloat16 | `[L, 2048]` | Row-contiguous, input rows. |
| `dyn_flat` | bfloat16 | `[L, 2, KS, 128]` (checked length `L * 2 * KS * GROUPS`) | Per-row dynamic scales, indexed `((t * 2 + stage) * 2 + tap) * 128 + g`. |
| `base` | bfloat16 | `[2, KS, 2048]` | Static convolution taps for stages 0 and 1, indexed `(stage * 2 + tap) * 2048 + c`. |
| `res` (stage 1 only) | bfloat16 | `[L, 2048]` | Residual added at the start of stage 1. |
| `y` (`act` binding) | bfloat16 | `[L, 2048]` | Output. Must not alias inputs. |

AttnMerge: `part` float32 `[splits, rows, 128]`, `ml` float32 `[splits, rows, 2]`, `out` (`act` binding) bfloat16 `[rows, 128]`.

`MapCore`'s `Params` is `total_elems` (and `lb_len` for generic conv). For fixed-length conv graphs `DynConvFixedParams` has `total_elems` only. AttnMerge `Params` is `total_elems`, `splits`, `rows`.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` (DynConv) | `apply(ctx)` returning F32 from `ctx.col_idx`, `ctx.qs__op_x`, `dyn_flat`, `base`, (`res`), `lb_len` | `groups/dflash2/src/graphs.zig` (`makeSharedMapGraph`, `makeDynConvFixedGraph`, `graph_dflash2_dyn_conv_v2_*`); template `Dflash2DynConvV2Loader` in this file |
| `in` (AttnMerge) | `apply(ctx)` returning F32 from `ctx.col_idx`, `qs__op_part`, `qs__op_ml`, `splits`, `rows` | `groups/dflash2/src/graphs.zig` (`graph_dflash2_attn_merge_bf16`); struct `Dflash2AttnMergeLoader` in this file |
| `store` | `apply(float, ctx)` writing BF16 (`StoreBf16HwElem`) | `packages/groups/fusion/src/graphs.zig` (`node_store_bf16_hw_elem`) |

## Dispatch

The calling graphs use `qs_cores::MapCore`, which maps each thread to one output element `idx = blockIdx.x * blockDim.x + threadIdx.x`, with `coord.col_idx = idx` and `coord.row_len = total_elems`.

| Graph | Grid | Threadgroup | Threadgroup memory | Template args |
|---|---|---|---|---|
| DynConv (all) | `(ceil(total_elems / 256), 1, 1)`, `total_elems = L * 2048` | 256 | 0 | `kStage in {0,1}`, `kFixedLb in {0,2,3,4,8}` on `Dflash2DynConvV2Loader` |
| AttnMerge | `(rows, 1, 1)` | 128 | 0 | none (`kHeadDim = 128` constant) |

- Chips: Metal 4.0; `METAL_ONLY_BACKEND`; dispatcher requires SIMD width 32 and threadgroup limit `>= 256` (DynConv) or `>= 128` (AttnMerge).
- Zig dispatch: `encodeDynConvWithPso` (with `dynConvBundleFor(stage, lb_len)` selecting fixed-length bundles for 2, 3, 4, 8 and generic otherwise) and `encodeAttnMergeWithPso` in `groups/dflash2/src/dispatch.zig`.

## Exactness

- Math mode: `mlx_safe` for the served rows and the default for unserved helper graphs.
- DynConv V2: for output index `idx`, `t = idx >> 11`, `c = idx & 2047`, `g = c >> 4`. Ring position `pos` = `t` when `t < lb` else `t & (lb - 1)` (power-of-two `lb`) or `t % lb`. Accumulator starts at `0.0f` for stage 0 or `qs_f32_from_bf16_hw(res[idx])` for stage 1. For `tap = 0, 1`: `v` is `x[(t - tap) * 2048 + c]` when `pos >= tap`, else `0.0f`; `bv = base[(stage * 2 + tap) * 2048 + c]`; `dv = dyn_flat[((t * 2 + stage) * 2 + tap) * 128 + g]`; `acc += bv * v + dv * v`, in that order, in F32 after `qs_f32_from_bf16_hw` conversion. `StoreBf16HwElem` writes `qs_bf16_from_f32_hw(acc)`.
- AttnMerge: for `col_idx`, `row = col_idx >> 7`, `col = col_idx & 127`. `gmax` is the max of `ml[sp, row, 0]` over splits with `ml[sp, row, 1] > 0`, starting at `-INFINITY` (empty splits have `ml == {-INFINITY, 0.0f}`). Because `Dflash2AttnPartCore` stores every split through `QsSplitAttnRule::canonical_ml` (`(-INFINITY, qNaN)` on any bad split), pass 1 propagates non-finite `s_sp` via `s_bad += 0.0f * s_sp` while skipping `m_sp` loads on empty splits. Pass 2 keeps a single `if (s_sp > 0.0f)` branch accumulating `num += part[sp, row, col] * w` and `den += s_sp * w`, with `w = metal::fast::exp2(ml[sp, row, 0] - gmax)`; the final value uses `QsSplitAttnRule::merge_denom(den + s_bad, true)` and `QsSplitAttnRule::finish` (finite positive `den` -> `num / den`; all-empty, zero, or non-finite `den`, or any poisoned split -> `NaN`). The store writes BF16 via `qs_bf16_from_f32_hw`.
- File header states exact 0-ULP port of the v1 DFlash2 steps.

## Tests

- `dflash2: planAttnSplits matches v1 computeSplitsAndKps across small and full windows` and `dflash2: fail-closed domain, alignment, and alias checks` in `groups/dflash2/src/dispatch.zig` (includes `dynConvBundleFor` and `validateDynConv` fixed-length assertions).
- `gpu-pr15-dflash2-verify-parity: ...` and `gpu-pr15-dflash2-verify-abba: ...` in `tests/gpu_pr15_dflash2_verify_gate.zig`.
- `gpu-dflash2-kgdag-parity: ...` and `gpu-dflash2-kgdag-abba: ...` in the same file.

## Limits

- DynConv V2: `stage` must be 0 or 1, `l_len > 0`, `lb_len > 0`, and `l_len % lb_len == 0`. Shapes are fixed to `H = 2048`, `KS = 2`, `GS = 16`; `l_len * 2048` must fit in a `u32`.
- AttnMerge requires `splits >= 2` and `rows >= 1` with `rows * 128` fitting in a `u32`; `part` and `ml` must be 4-byte aligned, `out` 2-byte aligned, and `out` must not alias them.
- Fixed-length conv graphs have no `lb_len` parameter buffer; only lengths 2, 3, 4 and 8 select them.
- Only a plain BF16 store is applied after the loader.
