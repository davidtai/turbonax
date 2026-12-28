# dense_int8_fold_core

`DenseInt8FoldCore` is the dense INT8 x INT8 matrix multiply core that follows the B256F block-fold schedule. It multiplies row-contiguous INT8 activations `x [M, K]` by row-contiguous INT8 weights `w [N, K]`, folds each 256-element block with its F32 activation scale `xs` and weight scale `ws`, and stores the output `y [M, N]`. With BF16 output it is used for the streamed dense projection shapes recorded from the served model, for example `(N=12288, K=2048)` and `(N=2048, K=512)`. With F32 output it computes the logits of DeepSeek's LM head and draft head (K 5120 or 7168, any N).

## Graph

Built from the KGDAG. The root is a `MapCore` kind graph (built with `tree.MapCore.initMinimalMetal`) whose slots `in` and `store` are filled by `dense_int8_hooks.qkh.hpp` loaders and store. The example below is the real graph `dense_i8_fold_128x64_sg8_s3_k2048_bf16` in `groups/dense_int8/src/graphs.zig`. Its nine sibling fold graphs `dense_i8_fold_*_bf16` differ only in the loader's tile and swizzle constants and in `K` (512, 1024, 2048 or 4096). The four graphs `dense_i8_fold_{64x128_sg8_s0,128x64_sg8_s3}_{k5120,k7168}_f32` have the store `DenseFoldF32Store`.

```mermaid
flowchart LR
  subgraph G["graph dense_i8_fold_128x64_sg8_s3_k2048_bf16"]
    act["in slot<br/>DenseFold128x64S3K2048Loader"]
    core["MapCore kind<br/>DenseInt8FoldCore"]
    st["store slot<br/>DenseFoldBf16Store"]
    act --> core
    core --> st
  end
  x["x i8 [M, K]"] --> act
  w["w i8 [N, K]"] --> act
  xs["xs f32 [K/256, M]"] --> act
  ws["ws f32 [K/256, N]"] --> act
  st --> y["y bf16 [M, N]"]
```

The core itself reads no buffer directly. It gets tile coordinates and pointers from the `in` node's `Impl` (`decode_tile`, `x_tile_ptr`, `w_tile_ptr`, `stage_scales`). The C++ core does not call the node's per-element `apply`; it calls the `Loader` methods, and `Store::Impl::store_tile` writes `y`.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x` | int8 | `[M, K]` | Row-contiguous. |
| `w` | int8 | `[N, K]` | Row-contiguous. |
| `xs` | float32 | `[K/256, M]` | Block-major: one row per 256-element block. |
| `ws` | float32 | `[K/256, N]` | Block-major: one row per 256-element block. |
| `y` | bfloat16; float32 for K 5120 and 7168 | `[M, N]` | Row-contiguous, must not alias an input. |

`Params` is `DenseFoldParams` with `m_rows`, `n_cols`, `k_dim` (u32, 12 bytes). In `graphs.zig` the `in` node declares operands `x`, `w`, `xs`, `ws` and output type int8 to float32; the `store` node declares `y` and float32 to the output type.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` | A struct with `Impl` holding `kBm`, `kBn`, `kNsg`, `kSwz`, `kOrder2d`, `kK`, `kFb`, `kNb = kK/256`, `kSgB` (`kNb` up to 16, else 8), and static `decode_tile`, `stage_scales`, `stage_scales_chunk`, `x_tile_ptr`, `w_tile_ptr` | `groups/dense_int8/src/graphs.zig` (`makeLoaderNode`, `node_fold_*`); implementations in `groups/dense_int8/kernels/dense_int8_hooks.qkh.hpp` |
| `store` | A struct with `Impl` holding `store_tile<BM, BN, CAP>(b, op, a0, b0, hm, all_held, over, acc, m0, n0, rows, cols, m_rows, n_cols)` | Same files (`makeStoreNode`, `node_fold_store_bf16`, `node_fold_store_f32`); `DenseFoldBf16Store` and `DenseFoldF32Store` share `DenseFoldTileStore` |

The slot contracts are in `DENSE_MAP_SLOTS` in `groups/dense_int8/src/graphs.zig`. The `in` type pair is int8 to float32 and the `store` pair is float32 to bfloat16 or float32; both are row-segment granularity with tile `{ m = 1, n = 256, k = 256 }`. Loader constants `BM`, `BN`, `NSG`, `SWZ`, `ORDER2D`, `K` are fixed per graph by `DenseFoldB256LoaderImpl` template arguments.

## Dispatch

- Grid: 1D `foldGridTgs(bm, bn, swz, order2d, M, N)` threadgroups, where `tm = ceil(M/bm)`, `tn = ceil(N/bn)`, `grp = min(2^swz, tm)`, `m_groups = ceil(tm/grp) * grp`. For `order2d = false` the count is `m_groups * tn`; for `order2d = true` it is `m_groups * ceil(tn/gc) * gc` with `gc = min(2^swz, tn)`.
- Threadgroup: `FOLD_TG_THREADS = 8 * 32 = 256` threads.
- Threadgroup memory: `foldSmemBytes(K) = kSgB * (128 + 64) * 4` bytes (scale staging for `sx` and `sw`). Up to 16 blocks, all scales are staged once before the K loop. K 5120 (20 blocks) and 7168 (28 blocks) stage them in chunks of 8 in `run_body_chunked`: a barrier follows each staging, and another precedes every chunk after the first. The core also asserts `smem_bytes() <= 32768` and `CAP = BM*BN/256 <= 64` and `NB >= 2` even.
- Template arguments: `BM`, `BN`, `NSG`, `SWZ`, `ORDER2D`, `K` on the loader `Impl`; `FB = 256` is fixed. Graph ids are listed in `GRAPHS` in `groups/dense_int8/src/graphs.zig`.
- Chips: Metal 4.0 (`__METAL_VERSION__ >= 400`) with NAX `matmul2d`; the group is `METAL_ONLY_BACKEND`. The dispatcher requires SIMD width 32 and `max_total_threads_per_threadgroup >= 256`.
- Zig dispatch: `encodeDenseFold` in `groups/dense_int8/src/dense_fold.zig`, with `resolveAutoSchedule(M, N, K)` selecting one of `.m2_128x64_sg8_s3`, `.m2_64x128_sg8_s3_2d`, `.m2_64x128_sg8_s4_2d`, `.m2_64x128_sg8_s0` when `schedule == .auto`. The F32 graphs take the generic rows of `tune.block_rows`: `.m2_64x128_sg8_s0` below 8192 rows, `.m2_128x64_sg8_s3` from there on.

## Exactness

- Math mode: `mlx_safe` for all served rows (from the served dispatch table and the generator's default for unserved helper graphs).
- Each tile loads `tA` and `tB` as inline `int8_t` device tensors with K-major stride `K_DIM`. For each 256-element block `bi`, `op.run` accumulates into an int32 cooperative tensor `c0`, then the core folds with `acc[i] = metal::fma(float(c0[i]), sxb[r] * swb[n], acc[i])`; `acc` starts at `0.0f`.
- The BF16 store converts each F32 accumulator with `bfloat(acc[i])` (and `qs_f32_to_bf16_rne` in `apply`); the F32 store writes it as it is. A cooperative-tensor capacity overflow writes `TNX_NAN`.
- The file header states exact 0-ULP equivalence with `src/kernels/gemm.metal` (`MODE == 2, INT8 == 1, FB == 256, WROW == 0, SPLIT == 1, MODE2_PIPE == 0, NO_DEAD_TG == 0`, `T = bfloat` or `float`).

## Tests

- `dense_int8/fold: contract accepts valid B256F shapes and refuses bad K/scales/aliasing` in `groups/dense_int8/src/dense_fold.zig` (also checks `foldGridTgs` counts against recorded shapes).
- `dense_int8/fold: F32 heads take any N, only their K, and v1's tile` in `groups/dense_int8/src/dense_fold.zig`.
- `gpu-dense-fold-f32-parity` and `gpu-dense-fold-f32-paired` in `tests/gpu_dense_fold_f32_gate.zig`: the four F32 graphs against v1's `gemm.metal`, a host fold, three GPU mutants, and the paired speed gate (`zig build gpu-dense-fold-f32-parity`, `zig build gpu-dense-fold-f32-gate`).
- `dense_int8/graphs: all graphs validate comptime ABI layout` in `groups/dense_int8/src/graphs.zig`.
- `host: generated served-dispatch table invariants and coverage accounting` in `tests/gpu_served_dispatch_gate.zig` (calls `runDenseInt8HostContractTests` from `tests/gpu_dense_int8_gate.zig`).
- `gpu-parity: served-dispatch PR1 per-row bit-exact (distinct sentinels + guard) + derived f64 oracle` and `gpu-abba: served-dispatch PR1 per-row bit-exact + count-weighted A/B/B/A` in `tests/gpu_served_dispatch_gate.zig` (both call `runDenseInt8PerRowVerification` in `tests/gpu_dense_int8_gate.zig`).
- `gpu-dense-int8-parity: served-dispatch PR2 dense_int8 17-row bit-exact + edge + oracle + GPU mutants` and `gpu-dense-int8-abba: served-dispatch PR2 dense_int8 17-row bit-exact + >=60ms warmup A/B/B/A` in `tests/gpu_served_dispatch_gate.zig` (same body).

## Limits

- `M` must be from `FOLD_MIN_M = 1` to `FOLD_MAX_M = 70_892`.
- With F32 output, K must be 5120 or 7168. N is free, as long as neither `w` (`N * K`) nor `y` (`M * N`) has more than 2^32 - 1 elements; above that the contract returns `ElementLimitExceeded`.
- With BF16 output, `(N, K)` must be one of the eight entries in `FOLD_SUPPORTED_SHAPES` (`{1664,2048}`, `{2048,512}`, `{2048,2048}`, `{2048,4096}`, `{9856,2048}`, `{10240,1024}`, `{10240,2048}`, `{12288,2048}`). Other shapes are refused with `error.InvalidShape`.
- `xs` must be block-major `[K/256, M]`; a row-major `xs [M, K/256]` is refused.
- `xs` and `ws` must be 4-byte aligned and `y` aligned to its element; `y` must not alias an input.
- An explicit `schedule` must have a graph for the given `K` (for example `.m2_64x128_sg8_s4_2d` only exists for `K = 2048`).
- The store is plain BF16 or F32 (`DenseFoldBf16Store`, `DenseFoldF32Store`) for `SPLIT = 1`, or FP32 slice partials `part [n_splits * M, N]` (`DenseFoldSplitF32Store`) for `SPLIT in {2, 4}` (`encodeDenseFoldSplitK` / `encodeDenseFoldSplitKAndReduce` in `groups/dense_int8/src/dense_splitk.zig`, paired with `DenseSplitKReduceCore`). There is no residual or bias epilogue in this core.
- Metal only: another backend returns `error.UnsupportedOperation`; a SIMD width other than 32 or a threadgroup limit below 256 returns `error.OccupancyFloorFailed`.
