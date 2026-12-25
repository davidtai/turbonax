# dense_splitk_reduce_core

`DenseSplitKReduceCore` reduces split-K partial output slices `part [n_splits * M, N]` in ascending split order `s = 0 .. n_splits - 1` and applies one of three epilogues matching `src/kernels/reduce.metal`: plain FP32 sum (`WROW=0, INT8=0`), B/R column-scaled sum (`WROW=1, INT8=0`), or row/column-scaled INT32 sum (`INT8=1`). It writes row-contiguous `y [M, N]` in `bfloat16`, `float16`, or `float32`.

## Graph

Built from the KGDAG as a `MapCore` root (`tree.MapCore.initMinimalMetal`) with `in` and `store` slots from `groups/dense_int8/kernels/dense_splitk_reduce_core.qkh.hpp`.

```mermaid
flowchart LR
  subgraph G["graph dense_splitk_reduce_f32_bf16"]
    in["in slot<br/>SplitKPartF32Loader"]
    core["MapCore kind<br/>DenseSplitKReduceCore"]
    st["store slot<br/>SplitKReducePlainBf16Store"]
    in --> core
    core --> st
  end
  part["part f32 [S*M, N]"] --> in
  st --> y["y bf16 [M, N]"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `part` | float32 or int32 | `[n_splits * M, N]` | Row-contiguous slice-major partials (`s * M + m`). |
| `xs` | float32 | `[M]` | Optional; required only for `i32_scale` (`INT8=1`). |
| `ws` | float32 | `[N]` | Optional; required for `wrow_f32` (`WROW=1`) and `i32_scale`. |
| `y` | bfloat16, float16, or float32 | `[M, N]` | Row-contiguous, non-aliasing. |

`Params` is `DenseSplitKReduceParams` (`m_rows`, `n_cols`, `n_splits`, 12 bytes).

## Parts that can be swapped

| Slot | What a part must provide | Owner |
|---|---|---|
| `in` | `AccT` typedef + `load_sum(b, idx, total, n_splits)` | `groups/dense_int8/src/graphs.zig`, `dense_splitk_reduce_core.qkh.hpp` |
| `store` | `store_elem(b, idx, n_cols, acc)` | Same files (`SplitKReduce{Plain,Wrow,I32Scale}{Bf16,F16,F32}Store`) |

## Dispatch

- Grid: 1D `(ceil(M * N / 256), 1, 1)` threadgroups.
- Threadgroup: `(256, 1, 1)` threads.
- Threadgroup memory: `0` bytes; stack allocas: `0`.
- Zig dispatch: `encodeDenseSplitKReduce` and `encodeDenseFoldSplitKAndReduce` in `groups/dense_int8/src/dense_splitk.zig`.

## Exactness

- Math mode: `mlx_safe`.
- Accumulates slices strictly in order `s = 0, 1, ..., n_splits - 1` (`0-ULP` identical to `src/kernels/reduce.metal`).

## Limits

- `n_splits` must be in `2..16`; `M * N` must fit in `u32`; `part` rows must equal `n_splits * M`.
- Output `y` must not alias any input buffer; `part`/`xs`/`ws` must be 4-byte aligned, `y` element-aligned.
