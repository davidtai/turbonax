# dense_int8_narrow_core

`DenseInt8NarrowCore` is the small-M narrow INT8 x INT8 matrix multiply core in the B256F block-fold schedule. It computes `y [M, N] = fold_blocks(x [M, K] @ w [N, K]^T)` for `1 <= M <= 32`, using row-contiguous INT8 `xq` and `wq`, F32 activation scales `xs` and weight scales `ws`, and writing BF16 `y`. It is used for the small-batch dense projection shapes, for example `M = 32, N = 12288, K = 2048` with `narrowGridTgs(32, 12288) = 384` threadgroups.

## Graph

Built from the KGDAG. The root is a `MapCore` kind graph whose `in` and `store` slots are filled by `dense_int8_hooks.qkh.hpp`. The example below is the graph `dense_i8_narrow_16x64_sg4_bf16` in `groups/dense_int8/src/graphs.zig`. Its sibling `dense_i8_narrow_16x64_sg4_xsbm_bf16` swaps the `in` node to `DenseNarrowBlkXsLoader` (block-major `xs [K/256, M]`) and keeps `DenseNarrowBf16Store`.

```mermaid
flowchart LR
  subgraph G["graph dense_i8_narrow_16x64_sg4_bf16"]
    act["in slot<br/>DenseNarrowRowXsLoader"]
    core["MapCore kind<br/>DenseInt8NarrowCore"]
    st["store slot<br/>DenseNarrowBf16Store"]
    act --> core
    core --> st
  end
  xq["xq i8 [M, K]"] --> act
  wq["wq i8 [N, K]"] --> act
  xs["xs f32 [M, K/256]"] --> act
  ws["ws f32 [K/256, N]"] --> act
  st --> y["y bf16 [M, N]"]
```

The core takes no buffer directly. It reads tile constants and buffer pointers from `Binding::in_t::Impl` (`Loader::kBm`, `kBn`, `kNsg`, `xq_ptr`, `wq_ptr`, `load_xs`, `load_ws`) and calls `Store::store_tile<CAP>`. It reads `m_rows`, `n_cols`, `k_dim` from `Params`.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `xq` | int8 | `[M, K]` | Row-contiguous, 4-byte aligned (4-byte `uint` loads). |
| `wq` | int8 | `[N, K]` | Row-contiguous. |
| `xs` | float32 | `[M, K/256]` (row-major) or `[K/256, M]` (block-major) | Row-contiguous; selected by `xs_blk_major` in dispatch and by the `in` node in the graph. |
| `ws` | float32 | `[K/256, N]` | Block-major, row-contiguous. |
| `y` | bfloat16 | `[M, N]` | Row-contiguous, must not alias an input. |

`Params` is `DenseNarrowParams` with `m_rows`, `n_cols`, `k_dim` (u32, 12 bytes).

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` | A struct with `Impl` (`kBm = 16`, `kBn = 64`, `kNsg = 4`, `kXsBlkMajor`, `xq_ptr`, `wq_ptr`, `load_xs(b, g, row, m_rows, nb)`, `load_ws(b, g, col, n_cols)`), `is_direct_tensor = true`, `uses_tgp_staging = true`, `apply` | `groups/dense_int8/src/graphs.zig` (`node_narrow_row_xs`, `node_narrow_blk_xs`); structs in `groups/dense_int8/kernels/dense_int8_hooks.qkh.hpp` |
| `store` | A struct with `store_tile<CAP>(b, ct_c, hm, all_held, over, acc, m0, n0, m_rows, n_cols)`, `is_direct_tensor = true`, `apply` | `groups/dense_int8/src/graphs.zig` (`node_narrow_store_bf16`, `DenseNarrowBf16Store`) |

Slot contracts `DENSE_MAP_SLOTS` live in `groups/dense_int8/src/graphs.zig` (row-segment granularity, tile `{ m = 1, n = 256, k = 256 }`).

## Dispatch

- Grid: `narrowGridTgs(M, N) = ceil(M / 16) * (N / 64)` threadgroups, 1D.
- Threadgroup: `NARROW_TG_THREADS = NARROW_NSG * 32 = 128` threads (4 simdgroups).
- Threadgroup memory: `NARROW_SMEM_BYTES = (4 - 1) * 16 * 64 * 4 = 12,288` bytes for the simdgroup partial reduction.
- Template arguments: `BM = 16`, `BN = 64`, `NSG = 4`, `cap = 32` (from the tile), `xs_blk_major` chosen by which graph is dispatched. `FB = 256` for the block size; every loop step is 32 elements with `matmul2d_descriptor(16, BN, 32, false, true, false, multiply_accumulate)`.
- Chips: Metal 4.0 NAX; `METAL_ONLY_BACKEND`. The dispatcher requires SIMD width 32 and threadgroup limit `>= 128`.
- Zig dispatch: `encodeDenseNarrow` in `groups/dense_int8/src/dense_narrow.zig`. It validates through `DENSE_NARROW_CONTRACT` and dispatches `graph_dense_i8_narrow_16x64_sg4_xsbm_bf16` when `xs_blk_major` is true, else `graph_dense_i8_narrow_16x64_sg4_bf16`.

## Exactness

- Math mode: `mlx_safe` (served rows and the default for unserved helper graphs).
- Each simdgroup handles `per = ceil(nb / 4)` blocks of 256 K-elements, starting at `g0 = sg * per` while `g0 < g1 = min(nb, g0 + per)`. Each block does 8 `matmul2d` steps of 32 elements into `ct_c` (int32), then folds `acc[idx] = metal::fma(float(ct_c[idx]), xsv * wsv, acc[idx])` and resets `ct_c[idx] = 0`.
- `qs_dense_i8_held_mask<CAP>` builds the per-element held mask. For `CAP = 32` the mask covers all 1024 elements of the 16x64 tile (32 per lane).
- After the block loop, simdgroups `1..3` write `acc` into threadgroup memory and simdgroup 0 adds them in order `s = 1, 2, 3`: `acc[idx] = acc[idx] + red[...]`. Then `Store::store_tile` writes `bfloat(acc[idx])` for held, in-bounds elements, or `bfloat(TNX_NAN)` when the cooperative tensor overflowed.
- The file header states exact 0-ULP equivalence with `src/w8a8/hint8_decode_narrow.metal` (`NARROW_OP == 1, IS_BLOCK == 1, WS_BLK_MAJOR == 1, BN == 64, NSG == 4, T = bfloat`).

## Tests

- `dense_int8/narrow: contract validates row-major & block-major xs and refuses M>32/bad N/alias` in `groups/dense_int8/src/dense_narrow.zig`.
- `dense_int8/graphs: all 12 graphs validate comptime ABI layout` in `groups/dense_int8/src/graphs.zig`.
- `gpu-dense-int8-parity: ...` and `gpu-dense-int8-abba: ...` in `tests/gpu_served_dispatch_gate.zig` (body in `tests/gpu_dense_int8_gate.zig`), covering the 17 served dense rows including the narrow row and its block-major scale variant.

## Limits

- `M` is `1..32` (`NARROW_MIN_M`, `NARROW_MAX_M`). `M > 32` is refused.
- `(N, K)` must be one of `{9856,2048}`, `{10240,2048}`, `{12288,2048}` (`NARROW_SUPPORTED_SHAPES`). The file comment says `N >= 64` and `N % 64 == 0`, but the dispatch contract lists only these three shapes.
- `xq`, `xs`, `ws` must be 4-byte aligned and `y` 2-byte aligned; `y` must not alias an input.
- `xs` shape must match `xs_blk_major`: `[M, K/256]` for row-major, `[K/256, M]` for block-major.
- Plain BF16 store only, no other epilogue.
- Metal only; non-Metal device returns `error.UnsupportedOperation`; wrong SIMD width or a threadgroup limit below 128 returns `error.OccupancyFloorFailed`.
