# nax_bf16_moe_prefill_route_core

This file holds three KGDAG map cores that build the routing plan for the compact MoE prefill pipeline. Together they do a deterministic counting sort of the `TA = num_tokens * topk` expert assignments in `r_inds` and build a single list of active tiles (`BM=128` for `M <= 1024`, verbatim `main` `BM=64` for `M > 1024`). `NaxBf16MoePrefillRouteHistCore` counts the assignments per expert in each block of 256 assignments. `NaxBf16MoePrefillRouteScanTilesCore` turns the counts into exclusive prefix sums and writes one tile descriptor for each `Bm` (`64` or `128`) rows of each expert. `NaxBf16MoePrefillRouteScatterCore` gives each assignment its sorted position: it writes `inv_order[i] = pos` and `row_map[pos] = i / topk`. The compact GEMM core (`nax_bf16_moe_compact_q4g64_core.qkh.hpp`) reads `tiles`, `tile_count` and `row_map`. The gather-reduce core (`nax_bf16_moe_gather_reduce_core.qkh.hpp`) reads `inv_order`.

## Graph

The four route graphs are in `groups/nax_bf16/src/moe_prefill_graphs.zig`. Each is a `MapCore.initTypedSmem` graph with one hook in the `in` slot and one in the `store` slot. Example, `nax_bf16_moe_prefill_route_scatter`:

```mermaid
flowchart LR
  subgraph G["graph nax_bf16_moe_prefill_route_scatter"]
    src["r_inds, offsets"]
    in1["in slot<br/>NaxBf16MoeRouteScatterLoader"]
    c1["NaxBf16MoePrefillRouteScatterCore"]
    st1["store slot<br/>NaxBf16MoeRouteScatterStore"]
    out1["inv_order, row_map"]
    src --> in1 --> c1 --> st1 --> out1
  end
```

`nax_bf16_moe_prefill_route_hist` uses `NaxBf16MoePrefillRouteHistCore` with `NaxBf16MoeRouteHistLoader` (reads `r_inds`) and `NaxBf16MoeRouteHistStore` (writes `counts`). `nax_bf16_moe_prefill_route_scan_tiles` (`BM=64`, verbatim `main`) and `nax_bf16_moe_prefill_route_scan_tiles_bm128` (`BM=128`) use `NaxBf16MoePrefillRouteScanTilesCore` with `NaxBf16MoeRouteScanTilesLoader` / `NaxBf16MoeRouteScanTilesBm128Loader` (reads `counts`, supplying `kBm`/`kBmShift`) and `NaxBf16MoeRouteScanTilesStore` (writes `offsets`, `tiles`, `tile_count`).

The hooks are buffer accessors. The cores call `loadInd`, `loadCount`, `loadOffset`, `storeCount`, `storeOffset`, `storeTile`, `storeTileCount` and `storePair`. The per-element `apply` and `store` members of the hooks are not called by the cores.

## Inputs and outputs

| Graph | Buffer | Type | Shape | Notes |
|---|---|---|---|---|
| hist, scatter | `r_inds` | U32 | `[TA]` | Expert id of each assignment, token-major: assignment `i` belongs to token `i / topk` |
| hist | `counts` | U32 | at least `[nb * E]` | `counts[blk * E + e]`; `nb = ceil(TA / 256)` |
| scan_tiles | `counts` | U32 | as above | Input |
| scan_tiles | `offsets` | U32 | at least `[nb * E]` | First sorted row of block `blk` for expert `e` |
| scan_tiles | `tiles` | U32 | `[max_tiles, 4]` or `[max_tiles * 4]` | `uint4(row_start, expert, tile_rows, 0)` per tile, 16-byte aligned |
| scan_tiles | `tile_count` | U32 | at least `[1]` | Number of tiles written |
| scatter | `offsets` | U32 | as above | Input |
| scatter | `inv_order` | U32 | at least `[TA]` | Sorted position of assignment `i` |
| scatter | `row_map` | U32 | at least `[TA]` | Token id of sorted row `pos` |

`max_tiles` is `maxActiveTilesBound(TA, E)` (the `BM=64` upper bound, unchanged from `main` so scratch buffers do not grow). Callers must size `tiles` with `maxActiveTilesBound(TA, E)` in both regimes (both `M <= 1024` and `M > 1024`; smaller buffers are refused with `error.InvalidShape`); `BM=128` active tiles are strictly fewer and fit inside the same buffer. Sorted rows of one expert are in ascending assignment order (block order first, then lane order in the block).

Params, per graph: `MoePrefillRouteHistParams { ta, num_experts }`; `MoePrefillRouteScanTilesParams { num_blocks, num_experts }`; `MoePrefillRouteScatterParams { ta, num_experts, topk }`. `encodeMoePrefillRoutePack` selects `scan_tiles_bm128` for `M <= COMPACT_BM128_MAX_TOKENS` (`1024`) and verbatim `main` `scan_tiles` (`BM=64`) above `1024` via `selectCompactTilePolicy(num_tokens)`. The tile is `m = 1, n = 256, k = 256` (`TILES_ROUTE`).

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` (hist) | Member alias `Impl` with `loadInd(b, i)` | `node_route_hist_loader` in `groups/nax_bf16/src/moe_prefill_graphs.zig` |
| `store` (hist) | `Impl` with `storeCount(b, idx, v)` | `node_route_hist_store`, same file |
| `in` (scan_tiles) | `Impl` with `loadCount(b, idx)` | `node_route_scan_tiles_loader`, same file |
| `store` (scan_tiles) | `Impl` with `storeOffset`, `storeTile(b, tile_idx, row_start, expert, tile_rows)`, `storeTileCount(b, total)` | `node_route_scan_tiles_store`, same file |
| `in` (scatter) | `Impl` with `loadInd(b, i)` and `loadOffset(b, idx)` | `node_route_scatter_loader`, same file |
| `store` (scatter) | `Impl` with `storePair(b, src_idx, pos, tok_id)` | `node_route_scatter_store`, same file |

The cores read `Binding::in_t::Impl`. For the store, `qs_nax_bf16_route_unwrap_store` takes the last hook of a `QsChain`, then its `Impl`. The slot contracts come from `makeMapSlots(&TILES_ROUTE, VT_U32, VT_U32, VT_U32)` (row-segment granularity). The graph list is `GRAPHS` in `groups/nax_bf16/src/moe_prefill_graphs.zig`; `groups/nax_bf16/src/graphs.zig` appends it to the group `GRAPHS` that `tools/turbonax_fusion_gen.zig` generates.

## Dispatch

All three launches come from one call, `encodeMoePrefillRoutePack` in `groups/nax_bf16/src/moe_prefill_dispatch.zig`. It encodes them on one encoder with `enc.memoryBarrierBuffers()` between them.

- `hist`: grid `(nb, 1, 1)`, threadgroup `(256, 1, 1)`, 1024 bytes SMEM (`hist`, 256 `atomic_u32`).
- `scan_tiles`: grid `(1, 1, 1)`, threadgroup `(256, 1, 1)`, 2048 bytes SMEM (`totals` and `ntiles`, 256 `u32` each).
- `scatter`: grid `(nb, 1, 1)`, threadgroup `(256, 1, 1)`, 1024 bytes SMEM (`keys`, 256 `u32`).
- There is no barrier after `scatter`. The caller places one before the next stage reads `row_map` or `inv_order`.
- `compileAndCheckPso` checks each PSO: Metal device with `supportsNax()`, 256 threads, 8 simdgroups, static SMEM at most `MAX_STATIC_TG_SRAM_BYTES = 16384`.
- `routeDims` validates the shapes (see Limits). The function returns `MoePrefillRoutePlan { num_tokens, topk, total_assignments, num_experts, max_active_tiles }`. The other three entry points in the file require this plan.
- Chips: Metal 4.0 (`__METAL_VERSION__ >= 400`); `METAL_ONLY_BACKEND`.

## Callers

Zig dispatcher: `encodeMoePrefillRoutePack` (`groups/nax_bf16/src/moe_prefill_dispatch.zig:318`).

- turbonax production: none. `groups/nax_bf16/src/root.zig:21` exports the module, and `:104` adds all four route bundles via `moe_prefill_dispatch.allServedBundles()` to `allServedBundles`.
- qwen4 production: `src/routes/forward_dataflow.zig:9068` in `encodeForwardStepIntoEncoder`, on the oq4e compact MoE prefill branch. That branch needs `hasOq4eCompactMoe` (`:1758`, tokens in step above `moe_decode.MAX_ROWS`), `isOq4eCompactMoeCapable` (`:1775`, NAX device, Q4 G64 experts, a sigtab) and `hasOq4eCompactMoeSlots` (`:1784`), and BF16 `r_scores` and `r_sg` (`:9048`). `src/routes/forward_dataflow.zig:2889` (`buildScratchBufferPlan`) calls `maxActiveTilesBound` to size the tile buffer.
- turbonax tests: `tests/gpu_nax_bf16_moe_prefill_gate.zig:390`, `:473`, `:616`, `:1118`.
- qwen4 tests: `src/shared/served_capture.zig:2975` checks that the three route bundles are captured (`:2992` to `:2994`).

## Exactness

- Integer work only. Math mode: `mlx_safe` (the `GraphEntry` default in `moe_prefill_graphs.zig`, passed to the generator as `unserved_math_mode`; these graphs have no served row).
- `hist` uses threadgroup `atomic_fetch_add_explicit` on integer counters. The counts do not depend on thread order.
- `scatter` computes the rank of assignment `i` as the number of lower lanes in the same block with the same expert id. The positions are stable and do not depend on scheduling.
- The outputs equal a CPU counting sort bit for bit (see Tests).

## Tests

- `gpu-nax-bf16-moe-prefill-parity: route pack, 0-ULP parity, determinism, and mutants` in `tests/gpu_nax_bf16_moe_prefill_gate.zig`. Section 1 compares `tiles`, `tile_count`, `inv_order` and `row_map` with a CPU counting sort (`buildCpuRouteRef`) for `M` in {1, 17, 64, 65, 256, 1024}, `E` in {16, 256}, `topk = 8`, uniform and skewed routes (24 cases). Guard words after each output must stay untouched. `gpu-nax-bf16-moe-prefill-speed: Qwen4 M-sweep standard speed gate` runs the same checks before it times the pipeline.
- `moe_prefill_dispatch: negative contract tests fail closed` (refuses `E = 257`, `TA % topk != 0`, and `row_map` aliasing `r_inds`) and `moe_prefill_dispatch: comptime ABI slots and maxActiveTilesBound` in `groups/nax_bf16/src/moe_prefill_dispatch.zig`.
- `TURBONAX_AIR_PROOFS` in `tools/turbonax_air_check.zig` has entries for `nax_bf16_moe_prefill_route_scan_tiles` (`BM=64`) and `nax_bf16_moe_prefill_route_scan_tiles_bm128` (`BM=128`). Each compares the generated kernel with a hand-written direct kernel and checks that a mutant (`total_tiles + 1u`) changes the AIR. None of the four graphs is in `STACK_ALLOCA_BUDGETS`, so their stack alloca budget is 0.

## Limits

- `1 <= E <= 256` (`ROUTE_MAX_EXPERTS`), `topk >= 1`, `TA >= 1` and `TA % topk == 0`.
- `counts` and `offsets` must hold at least `nb * E` entries; `tiles` at least `maxActiveTilesBound(TA, E)` entries of 4 words and 16-byte aligned (required in both `BM=128` and `BM=64` regimes); `inv_order` and `row_map` at least `TA` entries.
- Expert ids in `r_inds` must be below `E`. The kernels skip an id at or above `E` without an error: it is not counted, and `inv_order[i]` and its `row_map` entry are not written. The dispatcher cannot check buffer contents on the GPU.
- `scan_tiles` runs in one threadgroup. Each expert lane loops over all `nb` blocks and over all lower experts.
- The PSO check needs a NAX device, although these cores do no matrix work.
- Metal only.
