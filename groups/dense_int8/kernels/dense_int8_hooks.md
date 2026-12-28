# dense_int8_hooks

`dense_int8_hooks.qkh.hpp` is a header of hooks and loaders, not a kernel with its own launch. It fills the `in` and `store` slots of `DenseInt8FoldCore` and `DenseInt8NarrowCore` with the shared scale-fold helper, the tile/schedule loaders and the BF16 stores. It also holds `DenseFoldB256LoaderImpl` and `DenseNarrowB256LoaderImpl`, the parameterized loader policies that the named loader structs wrap.

## Graph

Built from the KGDAG. The file holds nodes for two cores, both `MapCore` kind in `groups/dense_int8/src/graphs.zig`:

- For `DenseInt8FoldCore`, the `in` slot takes one of the `DenseFold*Loader` structs, and the `store` slot takes `DenseFoldBf16Store` or `DenseFoldF32Store`, which share the tile store `DenseFoldTileStore`. The example is the graph `dense_i8_fold_128x64_sg8_s3_k2048_bf16`.
- For `DenseInt8NarrowCore`, the `in` slot takes `DenseNarrowRowXsLoader` or `DenseNarrowBlkXsLoader`, and the `store` slot takes `DenseNarrowBf16Store`. The graphs are `dense_i8_narrow_16x64_sg4_bf16` and `dense_i8_narrow_16x64_sg4_xsbm_bf16`.

```mermaid
flowchart LR
  subgraph F["DenseInt8FoldCore graphs (dense_int8_fold_core.qkh.hpp)"]
    fi["in slot<br/>DenseFold*Loader"] --> fcore["DenseInt8FoldCore"]
    fcore --> fs["store slot<br/>DenseFoldBf16Store<br/>or DenseFoldF32Store"]
  end
  subgraph N["DenseInt8NarrowCore graphs (dense_int8_narrow_core.qkh.hpp)"]
    ni["in slot<br/>DenseNarrowRowXsLoader<br/>or DenseNarrowBlkXsLoader"] --> ncore["DenseInt8NarrowCore"]
    ncore --> ns["store slot<br/>DenseNarrowBf16Store"]
  end
  h1["qs_dense_i8_held_mask, qs_dense_i8_acc, qs_dense_i8_acc_zero"] -.-> fcore
  h1 -.-> ncore
```

The loader structs' `apply` reads `ctx.qs__op_x[0]` (fold) or `ctx.qs__op_xq[0]` (narrow), which the cores do not call for compute; the cores call the `Impl` static methods instead. The BF16 stores' `apply` converts with `qs_f32_to_bf16_rne` and writes `y[0]`; the F32 store's writes the value.

## Inputs and outputs

The hooks read and write only the buffers the core's graph binds.

| Part | Buffers touched | Type | Shape | Layout |
|---|---|---|---|---|
| `DenseFold*Loader` | `x`, `w`, `xs`, `ws` | int8, int8, float32, float32 | `[M,K]`, `[N,K]`, `[K/256, M]`, `[K/256, N]` | Row-contiguous; scales block-major. |
| `DenseFoldBf16Store` | `y` | bfloat16 | `[M, N]` | Row-contiguous. |
| `DenseFoldF32Store` | `y` | float32 | `[M, N]` | Row-contiguous. |
| `DenseNarrow*Loader` | `xq`, `wq`, `xs`, `ws` | int8, int8, float32, float32 | `[M,K]`, `[N,K]`; `xs` is `[M, K/256]` (row-major) or `[K/256, M]` (block-major); `ws` is `[K/256, N]` | Row-contiguous. |
| `DenseNarrowBf16Store` | `y` | bfloat16 | `[M, N]` | Row-contiguous. |

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `DenseInt8FoldCore` `in` | A struct with `Impl` (tile constants and `decode_tile`, `stage_scales`, `x_tile_ptr`, `w_tile_ptr`), `is_direct_tensor = true`, `uses_tgp_staging = true`, and `apply` | `groups/dense_int8/src/graphs.zig` (`makeLoaderNode`, `node_fold_*`); structs defined in this file |
| `DenseInt8FoldCore` `store` | A struct with `Impl` holding `store_tile<BM, BN, CAP>(...)`, `is_direct_tensor = true`, and `apply` | `groups/dense_int8/src/graphs.zig` (`DenseFoldBf16Store`, `DenseFoldF32Store`) |
| `DenseInt8NarrowCore` `in` | A struct with `Impl` (`kBm = 16`, `kBn = 64`, `kNsg = 4`, `kXsBlkMajor`, `xq_ptr`, `wq_ptr`, `load_xs`, `load_ws`), `apply` | `groups/dense_int8/src/graphs.zig` (`node_narrow_row_xs`, `node_narrow_blk_xs`) |
| `DenseInt8NarrowCore` `store` | A struct with `store_tile<CAP>(b, ct_c, hm, all_held, over, acc, m0, n0, m_rows, n_cols)` and `apply` | `groups/dense_int8/src/graphs.zig` (`DenseNarrowBf16Store`) |

The slot contracts are in `DENSE_MAP_SLOTS` in `groups/dense_int8/src/graphs.zig`: row-segment granularity, tile `{ m = 1, n = 256, k = 256 }`.

## Dispatch

None for this header. Grid, threadgroup size and threadgroup memory are set by the calling core's dispatch; `smem_bytes()` in each core computes the static threadgroup memory from the loader's `Impl` constants.

| Item | Value |
|---|---|
| Grid | Set by `encodeDenseFold` / `encodeDenseNarrow` in `groups/dense_int8/src/dense_fold.zig` and `dense_narrow.zig`. |
| Threadgroup | Fold: 256 threads; narrow: 128 threads. |
| Threadgroup memory | Fold: `kSgB * 192 * 4` bytes, with `kSgB = K/256` up to 16 blocks, else 8; narrow: `(4 - 1) * 16 * 64 * 4 = 12,288` bytes. |
| Template arguments | Loader policy template arguments (`BM_V, BN_V, NSG_V, SWZ_V, ORDER2D_V, K_V` for fold; `XS_BLK_MAJOR_V` for narrow). |
| Chips | Metal 4.0 (`__METAL_VERSION__ >= 400`), NAX `matmul2d` in the cores. |
| Zig dispatcher | The cores' dispatchers in `groups/dense_int8/src/`. |

## Exactness

- Math mode: `mlx_safe` for the served graphs; the header has no math-mode setting of its own.
- `DenseFold*Loader::stage_scales` (and `stage_scales_chunk`, for more than 16 blocks) converts `xs` and `ws` elements to float32 and clamps the row and column index to `m_rows - 1` / `n_cols - 1`, so padding lanes repeat the last valid scale.
- `qs_dense_i8_held_mask<CAP>` builds one bit per valid element of the cooperative tensor and sets `over` when the capacity exceeds `CAP`.
- `DenseFoldTileStore::store_tile` and `DenseNarrowBf16Store::store_tile` write `acc[i]` in the output type for held elements; for an overflowing tensor (`over == true`) they write `TNX_NAN`. The fold edge tile writes only elements with `m < m_rows && n < n_cols`.
- `DenseNarrowB256LoaderImpl::load_xs` returns `0.0f` when `row >= m_rows`.
- Files state exact 0-ULP equivalence with `src/kernels/gemm.metal` (MODE 2) for the fold loaders and `src/w8a8/hint8_decode_narrow.metal` (NARROW_OP 1) for the narrow loaders.

## Tests

The header is tested through its two cores:

- `dense_int8/fold: contract accepts valid B256F shapes and refuses bad K/scales/aliasing` in `groups/dense_int8/src/dense_fold.zig`.
- `dense_int8/narrow: contract validates row-major & block-major xs and refuses M>32/bad N/alias` in `groups/dense_int8/src/dense_narrow.zig`.
- `dense_int8/graphs: all 12 graphs validate comptime ABI layout` in `groups/dense_int8/src/graphs.zig`.
- `host: generated served-dispatch table invariants and coverage accounting` in `tests/gpu_served_dispatch_gate.zig` (calls `runDenseInt8HostContractTests` in `tests/gpu_dense_int8_gate.zig`).
- `gpu-parity: ...`, `gpu-abba: ...`, `gpu-dense-int8-parity: ...` and `gpu-dense-int8-abba: ...` in `tests/gpu_served_dispatch_gate.zig` (body `runDenseInt8PerRowVerification` in `tests/gpu_dense_int8_gate.zig`), which run the fold and narrow graphs against verbatim v1 kernels, f64 oracles and GPU mutants.

## Limits

- The tile methods and stores need Metal 4.0; the constants and `apply` fallbacks do not.
- `DenseFoldB256LoaderImpl` asserts only the multiple-of-NT rule for scale staging (`kNb * kBm` and `kNb * kBn` must divide `NT = kNsg * 32` in the branches that use it). The `NB` even and at least 2, and `smem_bytes() <= 32768` assertions are in `DenseInt8FoldCore::run`.
- The fold loaders read int8 tensors through NAX tensor views; the narrow loader reads 4-byte `uint` words, so the dispatch contract requires `xq` to be 4-byte aligned.
- `DenseNarrowB256LoaderImpl` is fixed to `BM = 16`, `BN = 64`, `NSG = 4`; the narrow core asserts this.
