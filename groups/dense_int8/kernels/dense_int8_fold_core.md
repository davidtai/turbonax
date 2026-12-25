# dense_int8_fold_core

`DenseInt8FoldCore` is the dense INT8 x INT8 matrix multiply core that follows the B256F block-fold schedule. It multiplies row-contiguous INT8 activations `x [M, K]` by row-contiguous INT8 weights `w [N, K]`, folds each 256-element block with its F32 activation scale `xs` and weight scale `ws`, and stores a BF16 output `y [M, N]`. It is used for the streamed dense projection shapes recorded from the served model, for example `(N=12288, K=2048)` and `(N=2048, K=512)`.

## Graph

Built from the KGDAG. The root is a `MapCore` kind graph (built with `tree.MapCore.initMinimalMetal`) whose slots `in` and `store` are filled by `dense_int8_hooks.qkh.hpp` loaders and store. The example below is the real graph `dense_i8_fold_128x64_sg8_s3_k2048_bf16` in `groups/dense_int8/src/graphs.zig`. Its nine sibling fold graphs `dense_i8_fold_*` differ only in the loader's tile and swizzle constants and in `K` (512, 1024, 2048 or 4096).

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

The core itself reads no buffer directly. It gets tile coordinates and pointers from the `in` node's `Impl` (`decode_tile`, `x_tile_ptr`, `w_tile_ptr`, `stage_scales`). The C++ core does not call the node's per-element `apply`; it calls the `Loader` methods, and `Store::store_tile` writes `y`.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x` | int8 | `[M, K]` | Row-contiguous. |
| `w` | int8 | `[N, K]` | Row-contiguous. |
| `xs` | float32 | `[K/256, M]` | Block-major: one row per 256-element block. |
| `ws` | float32 | `[K/256, N]` | Block-major: one row per 256-element block. |
| `y` | bfloat16 | `[M, N]` | Row-contiguous, must not alias an input. |

`Params` is `DenseFoldParams` with `m_rows`, `n_cols`, `k_dim` (u32, 12 bytes). In `graphs.zig` the `in` node declares operands `x`, `w`, `xs`, `ws` and output type int8 to float32; the `store` node declares `y` and float32 to bfloat16.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` | A struct with `Impl` holding `kBm`, `kBn`, `kNsg`, `kSwz`, `kOrder2d`, `kK`, `kFb`, `kNb = kK/256`, `kSgB = kNb`, and static `decode_tile`, `stage_scales`, `x_tile_ptr`, `w_tile_ptr` | `groups/dense_int8/src/graphs.zig` (`makeLoaderNode`, `node_fold_*`); implementations in `groups/dense_int8/kernels/dense_int8_hooks.qkh.hpp` |
| `store` | A struct with `store_tile<BM, BN, CAP>(b, op, a0, b0, hm, all_held, over, acc, m0, n0, rows, cols, m_rows, n_cols)` | Same files (`makeStoreNode`, `node_fold_store_bf16`, `DenseFoldBf16Store`) |

The slot contracts are in `DENSE_MAP_SLOTS` in `groups/dense_int8/src/graphs.zig`. The `in` type pair is int8 to float32 and the `store` pair is float32 to bfloat16; both are row-segment granularity with tile `{ m = 1, n = 256, k = 256 }`. Loader constants `BM`, `BN`, `NSG`, `SWZ`, `ORDER2D`, `K` are fixed per graph by `DenseFoldB256LoaderImpl` template arguments.

## Dispatch

- Grid: 1D `foldGridTgs(bm, bn, swz, order2d, M, N)` threadgroups, where `tm = ceil(M/bm)`, `tn = ceil(N/bn)`, `grp = min(2^swz, tm)`, `m_groups = ceil(tm/grp) * grp`. For `order2d = false` the count is `m_groups * tn`; for `order2d = true` it is `m_groups * ceil(tn/gc) * gc` with `gc = min(2^swz, tn)`.
- Threadgroup: `FOLD_TG_THREADS = 8 * 32 = 256` threads.
- Threadgroup memory: `foldSmemBytes(K) = (K/256) * (128 + 64) * 4` bytes (scale staging for `sx` and `sw`). The core also asserts `smem_bytes() <= 32768` and `CAP = BM*BN/256 <= 64` and `NB >= 2` even.
- Template arguments: `BM`, `BN`, `NSG`, `SWZ`, `ORDER2D`, `K` on the loader `Impl`; `FB = 256` is fixed. Graph ids are listed in `GRAPHS` in `groups/dense_int8/src/graphs.zig`.
- Chips: Metal 4.0 (`__METAL_VERSION__ >= 400`) with NAX `matmul2d`; the group is `METAL_ONLY_BACKEND`. The dispatcher requires SIMD width 32 and `max_total_threads_per_threadgroup >= 256`.
- Zig dispatch: `encodeDenseFold` in `groups/dense_int8/src/dense_fold.zig`, with `resolveAutoSchedule(M, N, K)` selecting one of `.m2_128x64_sg8_s3`, `.m2_64x128_sg8_s3_2d`, `.m2_64x128_sg8_s4_2d`, `.m2_64x128_sg8_s0` when `schedule == .auto`.

## Exactness

- Math mode: `mlx_safe` for all served rows (from the served dispatch table and the generator's default for unserved helper graphs).
- Each tile loads `tA` and `tB` as inline `int8_t` device tensors with K-major stride `K_DIM`. For each 256-element block `bi`, `op.run` accumulates into an int32 cooperative tensor `c0`, then the core folds with `acc[i] = metal::fma(float(c0[i]), sxb[r] * swb[n], acc[i])`; `acc` starts at `0.0f`.
- The store converts each F32 accumulator to BF16 with `bfloat(acc[i])` (and `qs_f32_to_bf16_rne` in `apply`). A cooperative-tensor capacity overflow writes `TNX_NAN`.
- The file header states exact 0-ULP equivalence with `src/kernels/gemm.metal` (`MODE == 2, INT8 == 1, FB == 256, WROW == 0, SPLIT == 1, MODE2_PIPE == 0, NO_DEAD_TG == 0, T = bfloat`).

## Tests

- `dense_int8/fold: contract accepts valid B256F shapes and refuses bad K/scales/aliasing` in `groups/dense_int8/src/dense_fold.zig` (also checks `foldGridTgs` counts against recorded shapes).
- `dense_int8/graphs: all 12 graphs validate comptime ABI layout` in `groups/dense_int8/src/graphs.zig`.
- `host: generated served-dispatch table invariants and coverage accounting` in `tests/gpu_served_dispatch_gate.zig` (calls `runDenseInt8HostContractTests` from `tests/gpu_dense_int8_gate.zig`).
- `gpu-parity: served-dispatch PR1 per-row bit-exact (distinct sentinels + guard) + derived f64 oracle` and `gpu-abba: served-dispatch PR1 per-row bit-exact + count-weighted A/B/B/A` in `tests/gpu_served_dispatch_gate.zig` (both call `runDenseInt8PerRowVerification` in `tests/gpu_dense_int8_gate.zig`).
- `gpu-dense-int8-parity: served-dispatch PR2 dense_int8 17-row bit-exact + edge + oracle + GPU mutants` and `gpu-dense-int8-abba: served-dispatch PR2 dense_int8 17-row bit-exact + >=60ms warmup A/B/B/A` in `tests/gpu_served_dispatch_gate.zig` (same body).

## Limits

- `M` must be from `FOLD_MIN_M = 1` to `FOLD_MAX_M = 70_892`.
- `(N, K)` must be one of the eight entries in `FOLD_SUPPORTED_SHAPES` (`{1664,2048}`, `{2048,512}`, `{2048,2048}`, `{2048,4096}`, `{9856,2048}`, `{10240,1024}`, `{10240,2048}`, `{12288,2048}`). Other shapes are refused with `error.InvalidShape`.
- `xs` must be block-major `[K/256, M]`; a row-major `xs [M, K/256]` is refused.
- `xs` and `ws` must be 4-byte aligned and `y` 2-byte aligned; `y` must not alias an input.
- An explicit `schedule` must have a graph for the given `K` (for example `.m2_64x128_sg8_s4_2d` only exists for `K = 2048`).
- The store is plain BF16 (`DenseFoldBf16Store`) for `SPLIT = 1`, or FP32 slice partials `part [n_splits * M, N]` (`DenseFoldSplitF32Store`) for `SPLIT in {2, 4}` (`encodeDenseFoldSplitK` / `encodeDenseFoldSplitKAndReduce` in `groups/dense_int8/src/dense_splitk.zig`, paired with `DenseSplitKReduceCore`). There is no residual or bias epilogue in this core.
- Metal only: another backend returns `error.UnsupportedOperation`; a SIMD width other than 32 or a threadgroup limit below 256 returns `error.OccupancyFloorFailed`.
