# moe_route_par_core

This file holds three KGDAG map cores for the HINT4L deterministic parallel MoE prefill route (`E = 256`, `TILE_BM = 32`, `TOPK = 8`, `HOT_MIN_M = 17`). Together they assign each routed pair to its expert group and build the expert tiles, tile metadata, token map and inverse pair map. `MoeRouteParPass1Core` is the per-block counting pass that writes `local_rank` and `block_hist`. `MoeRouteParFastCore` is the single-threadgroup scatter pass (`initTypedSmem`, `.minimal_tidx`) for up to 512 pairs, and `MoeRouteParCore` is the two-pass scatter core for 513 to 8192 pairs.

## Graph

The three graphs in `groups/nax_int8/src/graphs.zig` are `nax_int8_moe_route_par_pass1_e256`, `nax_int8_moe_route_par_fast_inv_e256_bm32_k8_h17` and `nax_int8_moe_route_par_pass2_inv_e256_bm32_k8_h17`. Pass 1:

```mermaid
flowchart LR
  subgraph G1["graph nax_int8_moe_route_par_pass1_e256"]
    inds["inds<br/>U32 [P]"]
    in1["in slot<br/>RouteParIndsLoader"]
    c1["MoeRouteParPass1Core"]
    st1["store slot<br/>RouteParPass1Store"]
    lr["local_rank<br/>U8 [P]"]
    bh["block_hist<br/>U32 [B, 256]"]
    inds --> in1 --> c1 --> st1
    st1 --> lr
    st1 --> bh
  end
```

Single-pass graph (`fast_inv`):

```mermaid
flowchart LR
  subgraph G2["graph nax_int8_moe_route_par_fast_inv_e256_bm32_k8_h17"]
    inds2["inds<br/>U32 [P]"]
    in2["in slot<br/>RouteParIndsLoader"]
    sp["in epilogue<br/>RouteParSinglePassHook"]
    c2["MoeRouteParFastCore<br/>single pass"]
    st2["store slot<br/>RouteParInvStore"]
    out2["sorted_pair, rmap, tiles, tile_meta, inv_pair"]
    inds2 --> in2 --> sp --> c2 --> st2 --> out2
  end
```

Two-pass scatter graph (`pass2_inv`):

```mermaid
flowchart LR
  subgraph G3["graph nax_int8_moe_route_par_pass2_inv_e256_bm32_k8_h17"]
    src3["inds, local_rank, block_hist"]
    in3["in slot<br/>RouteParPass2Loader"]
    tp["in epilogue<br/>RouteParTwoPassHook"]
    c3["MoeRouteParCore<br/>two pass"]
    st3["store slot<br/>RouteParInvStore"]
    out3["sorted_pair, rmap, tiles, tile_meta, inv_pair"]
    src3 --> in3 --> tp --> c3 --> st3 --> out3
  end
```

The hooks in `qs_hooks` in this file:

- `RouteParIndsLoader` (nodes `nax_int8_route_par_inds_pass1_loader` and `nax_int8_route_par_inds_fast_loader`) and `RouteParPass2Loader` (node `nax_int8_route_par_pass2_loader`) fill `in`. They carry `kE`, `kTileBm`, `kTopK`, `kHotMinM`.
- `RouteParSinglePassHook` (node `nax_int8_route_par_single_pass_hook`) and `RouteParTwoPassHook` (node `nax_int8_route_par_two_pass_hook`) are the loader epilogue markers (`kSinglePass`).
- `RouteParPass1Store` and `RouteParInvStore` are empty marker structs for `store`. The cores read and write buffers directly through `Binding`.

## Inputs and outputs

Pass 1 (`P` in 513 to 8192, `B = ceil(P / 256)`):

| Buffer | Type | Shape | Notes |
|---|---|---|---|
| `inds` | U32 | `[P]` | Input expert index per pair |
| `local_rank` | U8 | `[P]` | Rank of the pair within its block and expert |
| `block_hist` | U32 | `[B, 256]` | Count per block and expert |

`MoeRouteParFastCore` (`P` in 1 to 512 single pass) and `MoeRouteParCore` (`P` in 513 to 8192 two pass):

| Buffer | Type | Shape | Notes |
|---|---|---|---|
| `inds` | U32 | `[P]` | Input |
| `local_rank` | U8 | `[P]` | Two-pass input from pass 1 |
| `block_hist` | U32 | `[B, 256]` | Two-pass input from pass 1 |
| `sorted_pair` | U32 | `[P]` | Pair position in the sorted output |
| `rmap` | U32 | `[P]` | Token index `pair / 8` at each sorted position |
| `tiles` | U32 | `[max_t, 4]` | Tiles `(expert, pair start, rows, 0)`, 16-byte aligned; `max_t = parMaxTiles(P)` when `TILE_BM = 32` and `HOT_MIN_M <= 17`, else `min(256, P) + P / 16` |
| `tile_meta` | U32 | `[4]` | `[0]` active experts, `[1]` total tiles, `[2]` big tiles (32 rows), `[3]` small tiles (16 rows) |
| `inv_pair` | U32 | `[P]` | Inverse of `sorted_pair` |

All cores take `MoeGroupSmallMParams { total_pairs }`. Core tile in all three graphs: `m = 1, n = 256, k = 8192` (`TILES_ROUTE_PAR`).

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | `kE`, `kTileBm`, `kTopK`, `kHotMinM` | `groups/nax_int8/src/graphs.zig` |
| `in` epilogue | `kSinglePass` (`RouteParSinglePassHook` = true, `RouteParTwoPassHook` = false) | Same file |
| `store` | Empty marker; output buffers are declared by the node operands | Same file |

`MAP_SLOTS_ROUTE_PAR` in `src/graphs.zig` holds the U32 slot contracts. Defines from `graphs.zig`: `TNX_SUPPORTED_EXPERTS = 256`, `TNX_PREFILL_ROUTER_TOPK = 8`, `TNX_ROUTE_PAR_TILE_BM = 32`, `TNX_ROUTE_PAR_HOT_MIN_M = 17`. `makeRouteParGraph` builds the two scatter graphs from a loader node and an SMEM size. `build.zig` passes every `.qkh.hpp` file under `groups/` to the generator.

## Dispatch

- Threadgroup: `(256, 1, 1)` in all four encoders (`encodeMoeRouteParFastInv`, `encodeMoeRouteParPass1`, `encodeMoeRouteParPass2Inv` in `src/prefill_route_sort.zig`). Grid: `fast_inv` `(1, 1, 1)`; `pass1` and `pass2_inv` `(B, 1, 1)` where `B = (P + 255) / 256`.
- Threadgroup memory:
  - Pass 1: 8192 bytes (`sg_mask[8][256]` atomic u32 bitmasks).
  - Single-pass scatter: 17536 bytes: `masks[16][256]` atomics (16384 B), then `exp_off[256]` and four 8-word warp tables `w_pair`, `w_tbig`, `w_tsml`, `w_act`.
  - Two-pass scatter: 1152 bytes: `exp_off[256]` and the four 8-word warp tables.
- Chips: Metal 4.0 (atomics, `simd_prefix_exclusive_sum`). The encoders refuse a non-Metal device and check at least 256 threads per threadgroup; no SIMD-width check is present there.
- Contracts: `ROUTE_PAR_FAST_INV_CONTRACT` accepts `1 <= P <= 512`; `ROUTE_PAR_PASS1_CONTRACT` and `ROUTE_PAR_PASS2_INV_CONTRACT` accept `513 <= P <= 8192`. `tiles` must be 16-byte aligned in the scatter graphs.
- Ordering: pass 1 -> `memoryBarrierBuffers()` -> pass 2 with the same `inds`, `local_rank` and `block_hist`; barrier after any producer of `inds` and before downstream reads.

## Exactness

- Math mode: `mlx_safe` via `resolveGraphMathMode` in `tools/turbonax_fusion_gen.zig`.
- All integer work. Expert order in `sorted_pair` is by ascending expert index (unlike the B256 route, which sorts by descending count); experts are ordered by `exp_off` prefix sums over `tid`.
- Tile split: with `TILE_BM = 32`, a count has `count >> 5` full 32-row tiles; a remainder `r >= HOT_MIN_M` adds one big tile, and a remainder `r < HOT_MIN_M` adds `(r + 15) >> 4` small 16-row tiles. `tiles` lists big tiles before small tiles, so `tile_meta[2]` is the big-tile count and `[3]` the small-tile count (`qs_rpar_compute_tile_counts` and `qs_rpar_emit_tiles_and_meta`).
- The header states exact match with `src/hint4l/moe.metal`: `L313` `HINT4_MOE_MODE == 38`, `L303` `HINT4_MOE_MODE == 39` `PAR_SINGLE_PASS = 1` `EMIT_INV_PAIR = 1`, `L314` `HINT4_MOE_MODE == 39` `PAR_SINGLE_PASS = 0` `EMIT_INV_PAIR = 1`.

## Tests

- `gpu-prefill-router-sort-parity: served-dispatch PR8 prefill router/sort 12-row bit-exact + CPU oracles + GPU mutants` and `gpu-prefill-router-sort-abba: served-dispatch PR8 prefill router/sort 12-row bit-exact + paired A/B/B/A` in `tests/gpu_served_dispatch_gate.zig`, which call `runPrefillRouterSortPerRowVerification` in `tests/gpu_prefill_router_sort_gate.zig`.
- `runPrefillRouterSortHostContractTests` in `tests/gpu_prefill_router_sort_gate.zig`, called from `host: generated served-dispatch table invariants and coverage accounting` in `tests/gpu_served_dispatch_gate.zig`.
- `prefill_route_sort: ABI slots and fail-closed contracts` in `groups/nax_int8/src/prefill_route_sort.zig`.
- Zero-overhead AIR proofs `nax_int8_moe_route_par_pass1_e256` and `nax_int8_moe_route_par_pass2_inv_e256_bm32_k8_h17`, and the all-shader AIR lint, in `tools/turbonax_air_check.zig`.

## Limits

- `E` in 1 to 256, `TILE_BM` in {16, 32}, `TOPK >= 1`, `HOT_MIN_M` in 1 to 32 (`static_assert` in the header); the served graphs fix `E = 256`, `TILE_BM = 32`, `HOT_MIN_M = 17`.
- Single pass covers `1 <= P <= 512`; pass 1 and pass 2 cover `513 <= P <= 8192`. Each contract refuses the other range.
- Expert indices `>= 256` are skipped: their `sorted_pair`, `rmap` and `inv_pair` entries are left unwritten.
- Tiles past `max_tiles` are dropped (`dst_t < max_tiles`); slots `tiles[tile_meta[1] .. max_t)` are left unwritten.
- Metal only.
