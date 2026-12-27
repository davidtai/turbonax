# nax_bf16_row_exact_bf16_gemv_core

`RowExactBf16GemvCore` is a dense BF16 GEMV for `M = 1..16`: `y_out [M, N] = x_in [M, K] @ w_nk [N, K]^T`. Each row runs the same lane loads, products and reduction order whatever the value of `M`, so the result of row `m` does not depend on the batch size. For `M = 1` it repeats the reduction order of the three stock MLX 0.33.0 `bf16GemmNt` kernels: `qs_bf16_mlx_dot_product_bf16` for `N == 1`, `qs_bf16_mlx_gemv_bm1_bn8_sm1_sn32_tm{1,4}_tn4` for `K >= 16 * N`, and `qs_bf16_mlx_gemv_bm4_bn1_sm1_sn32_tm4_tn4` otherwise. The loader hook selects the path at compile time through `RowExactBf16Traits<ROWS, RPS, SPLIT_K>`.

## Graph

The five graphs come from `makeGraph` in `groups/nax_bf16/src/row_exact_bf16_gemv_graphs.zig`. Each is a `MapCore` graph with slots `in` and `store`. Example, `nax_bf16_row_exact_bf16_r4_rps4_bf16`:

```mermaid
flowchart LR
  subgraph G["graph nax_bf16_row_exact_bf16_r4_rps4_bf16"]
    in["in slot<br/>RowExactBf16R4Rps4Loader<br/>(node re_bf16_r4_rps4)"]
    core["MapCore kind<br/>RowExactBf16GemvCore"]
    st["store slot<br/>RowExactBf16StoreBf16"]
    in --> core --> st
  end
  x["x_in bf16 [M, K]"] --> in
  w["w_nk bf16 [N, K]"] --> core
  st --> y["y_out bf16 [M, N]"]
```

The other graphs differ only in the loader: `nax_bf16_row_exact_bf16_dot1_bf16` (`RowExactBf16Dot1Loader`, `SPLIT_K = 16`), `nax_bf16_row_exact_bf16_splitk8_bf16` (`RowExactBf16SplitK8Loader`, `SPLIT_K = 8`), `nax_bf16_row_exact_bf16_r1_rps4_bf16` (`RowExactBf16R1Rps4Loader`) and `nax_bf16_row_exact_bf16_r2_rps4_bf16` (`RowExactBf16R2Rps4Loader`). The core writes `y_out` directly with `static_cast<bfloat>`; it does not call `RowExactBf16StoreBf16::apply`.

## Inputs and outputs

| Buffer | Type | Shape | Notes |
|---|---|---|---|
| `x_in` | bfloat16 | `[M, K]` | `M` 1 to 16, `K % 128 == 0`. Row-contiguous. |
| `w_nk` | bfloat16 | `[N, K]` | Row-contiguous. |
| `y_out` | bfloat16 | `[M, N]` | Row-contiguous. |

`Params` is `RowExactBf16Params` with `m_dim`, `n_dim`, `k_dim` (u32). All five graphs share this layout; a comptime block in `groups/nax_bf16/src/row_exact_bf16_gemv_dispatch.zig` checks the size.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` | A member `typedef RowExactBf16Traits<ROWS, RPS, SPLIT_K> Traits` (`ROWS` 1 to 4, `RPS` 1, 2 or 4, `SPLIT_K` 1, 8 or 16, `ROWS * RPS <= 16`) | `makeLoader` and the five `node_*` in `groups/nax_bf16/src/row_exact_bf16_gemv_graphs.zig` |
| `store` | Marker hook; `apply(float, ctx)` is not called | `node_store_bf16` in the same file |

The slot contracts are `SLOTS` in the same file (one tile, `{1, 8, 128}`).

## Dispatch

`encodeRowExactBf16Gemv` in `groups/nax_bf16/src/row_exact_bf16_gemv_dispatch.zig` picks the graph:

| Condition | Graph | Grid | Threadgroup | SMEM | PSO floor |
|---|---|---|---|---|---|
| `N == 1` | `dot1` | `(1, M, 1)` | `(512, 1, 1)` | 64 B (`DOT1_SMEM_BYTES`) | 512 |
| `N > 1` and `K >= 16 * N` | `splitk8` | `(1, M, N)` | `(32, 8, 1)` | 32 B (`SPLITK8_SMEM_BYTES`) | 256 |
| otherwise, `M == 1` | `r1_rps4` | `(1, M, ceil(N / 8))` | `(32, 2, 1)` | 0 | 64 |
| otherwise, `M == 2` | `r2_rps4` | `(1, ceil(M / 2), ceil(N / 8))` | `(32, 2, 1)` | 0 | 64 |
| otherwise, `M >= 3` | `r4_rps4` | `(1, ceil(M / 4), ceil(N / 8))` | `(32, 2, 1)` | 0 | 64 |

- The dispatcher refuses a pipeline below the PSO floor with `OccupancyFloorViolated`. It validates `CONTRACT` (bf16 only, rank 2, row-contiguous, exact extents) before it binds.
- In the `rps4` graphs each simdgroup owns 4 output columns (`out_row = tile * 8 + simd_gid * 4`) and up to `ROWS` rows. Each lane reads 4 values per 128-value K step.
- Chips: Metal (the body compiles only under `__METAL_VERSION__`).
- `allServedBundles` lists the five bundles; `groups/nax_bf16/src/root.zig:115` adds them to the group list. `root.zig` exports `encodeRowExactBf16Gemv`.

## Callers

- turbonax production: none.
- qwen4 production, all in `src/routes/forward_dataflow.zig`:
  - `:3784`: `shared_expert_gate` logit (`N = 1`) in `encodeStockRouting`, when `1 <= M <= 16`, `K >= 128`, `K % 128 == 0` and the gate is BF16.
  - `:3792`: router logits in `encodeStockRouting`, when `1 <= M <= 16`, `K % 128 == 0` and the router weight `w_ek_opt` is present (`:3791`); otherwise `bf16GemmNn` runs (`:3798`). It does not depend on the gate.
  - `:3873`: router logits in `encodeOq4eMoeDecodeFolded`, when `1 <= M <= 16`, `K >= 128` and `K % 128 == 0` (`:3872`).
- turbonax tests: `tests/gpu_oq4e_verify_parity_gate.zig:158`, `:184`, `:235`, `:257`, `:294`, `:311`.
- qwen4 tests: none call it directly.

## Exactness

- Math mode: `mlx_safe`. These graphs set no `unserved_math_mode` and no served TSV row names them, so the generator default applies.
- `dot1` (`SPLIT_K == 16`): each thread handles 32 values in chunks of `VEC = 8`; `c += va * vb` in `float4`, `sum = c[0] + c[1] + c[2] + c[3]`, `simd_sum`, one partial per simdgroup in threadgroup memory, a second `simd_sum` over the 16 partials, and `total += sum` per 512-thread block.
- `splitk8` (`SPLIT_K == 8`): each lane adds 4 products in order (`mac4`) per 1024-value step; `reduce_sg32` uses `simd_shuffle_down` by 16, 8, 4, 2, 1; then lane 0 of simdgroup 0 adds the partials of simdgroups 1 to 7 in order.
- `rps4` (`SPLIT_K == 1`): each lane adds 4 products in order per 128-value step for each of its 4 columns; `reduce_sg32` as above.
- All products and sums are F32 (`float(bf16)`); the output is `static_cast<bfloat>`.
- The header claims 0-ULP across `M = 1..16` and 0-ULP against stock MLX 0.33.0 `bf16GemmNt(M = 1)` in all three regimes.

## Tests

- `gpu-oq4e-verify-parity: MoE router & shared-gate BF16 GEMV 0-ULP M=1..8 == stock M=1 (RED on bf16GemmMlxNax)` in `tests/gpu_oq4e_verify_parity_gate.zig`. It covers `N = 256, K = 2048` (the `rps4` graphs), `N = 1` (`dot1`) and `N = 4` (`splitk8`) against stock `bf16GemmNt` at `M = 1`. The batched check runs at `M` in {2, 4, 8}, plus a per-row `M = 1` reference. It also shows that the old `bf16GemmMlxNax` path and `bf16GemmNt` at `M > 1` differ from `M = 1`.
- No test runs `M = 9..16`.

## Limits

- `1 <= M <= 16`, `K >= 128`, `K % 128 == 0`, `w_nk.shape[1] == K`, `y_out` shape `[M, N]`. Other shapes fail with `InvalidShape`.
- BF16 only for all three buffers.
- `dot1` needs pipelines with at least 512 threads per threadgroup and `splitk8` at least 256.
- The `splitk8` grid has one threadgroup per `(row, column)`, so it is meant for small `N`.
- Metal only.
