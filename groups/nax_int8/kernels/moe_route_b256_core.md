# moe_route_b256_core

This file holds four KGDAG map cores for the HINT8 prefill B256 MoE routing path (`E = 256`, `TOPK = 8`, `BM = 64`, `NTG = 16`). They sort the routed expert indices by descending count, split each expert's pairs into tiles of at most 64 rows, and scatter every pair into `rmap` (token) and `order` (source position). `MoeRouteTilesB256Core` does all of this in one threadgroup for up to 8192 pairs. `MoeRouteHistB256Core`, `MoeRouteScanB256Core` and `MoeRouteScatterB256Core` are the three parallel stages for 8192 to 1,048,576 pairs.

## Graph

The four graphs in `groups/nax_int8/src/graphs.zig` are `nax_int8_moe_route_tiles_b256_e256_k8_bm64`, `nax_int8_moe_route_hist_b256_e256_ntg16`, `nax_int8_moe_route_scan_b256_e256_bm64_ntg16` and `nax_int8_moe_route_scatter_b256_e256_k8_ntg16`. First the single-pass graph `nax_int8_moe_route_tiles_b256_e256_k8_bm64`:

```mermaid
flowchart LR
  subgraph G1["graph nax_int8_moe_route_tiles_b256_e256_k8_bm64"]
    inds["inds<br/>U32 [P]"]
    in1["in slot<br/>RouteB256IndsLoader"]
    c1["MoeRouteTilesB256Core"]
    st1["store slot<br/>RouteTilesB256Store"]
    tiles["tiles<br/>U32 [max_t, 4]"]
    tcount["tcount<br/>U32 [1]"]
    rmap["rmap<br/>U32 [P]"]
    order["order<br/>U32 [P]"]
    inds --> in1 --> c1 --> st1
    st1 --> tiles
    st1 --> tcount
    st1 --> rmap
    st1 --> order
  end
```

The three parallel graphs:

```mermaid
flowchart LR
  subgraph G2["hist: nax_int8_moe_route_hist_b256_e256_ntg16"]
    inds2["inds U32 [P]"]
    in2["in slot<br/>RouteB256IndsLoader"]
    c2["MoeRouteHistB256Core"]
    st2["store slot<br/>RouteHistB256Store"]
    tgc["tg_cnt U32 [4096]"]
    sgo["sg_off U32 [65536]"]
    inds2 --> in2 --> c2 --> st2
    st2 --> tgc
    st2 --> sgo
  end
  subgraph G3["scan: nax_int8_moe_route_scan_b256_e256_bm64_ntg16"]
    tgc2["tg_cnt U32 [4096]"]
    in3["in slot<br/>RouteB256TgCntLoader"]
    c3["MoeRouteScanB256Core"]
    st3["store slot<br/>RouteScanB256Store"]
    tiles2["tiles U32 [max_t, 4]"]
    tcount2["tcount U32 [1]"]
    tgb["tg_base U32 [4096]"]
    tgc2 --> in3 --> c3 --> st3
    st3 --> tiles2
    st3 --> tcount2
    st3 --> tgb
  end
  subgraph G4["scatter: nax_int8_moe_route_scatter_b256_e256_k8_ntg16"]
    inds4["inds, tg_base, sg_off"]
    in4["in slot<br/>RouteB256ScatterLoader"]
    c4["MoeRouteScatterB256Core"]
    st4["store slot<br/>RouteScatterB256Store"]
    rmap4["rmap U32 [P]"]
    order4["order U32 [P]"]
    inds4 --> in4 --> c4 --> st4
    st4 --> rmap4
    st4 --> order4
  end
```

The hooks in `qs_hooks` in this file:

- `RouteB256IndsLoader` (nodes `nax_int8_route_b256_inds_loader` in tiles and hist), `RouteB256TgCntLoader` (node `nax_int8_route_b256_tg_cnt_loader` in scan) and `RouteB256ScatterLoader` (node `nax_int8_route_b256_scatter_loader` in scatter) fill `in`. They carry the compile-time `kE`, `kTopK`, `kBM`, `kNTG` constants.
- `RouteTilesB256Store`, `RouteHistB256Store`, `RouteScanB256Store` and `RouteScatterB256Store` are empty marker structs for the `store` slot. The cores read and write the buffers directly through `Binding`.

## Inputs and outputs

| Graph | Buffer | Type | Shape | Notes |
|---|---|---|---|---|
| tiles | `inds` | U32 | `[P]` | Input, `1 <= P <= 8192` |
| tiles | `tiles` | U32 | `[max_t, 4]` | Tiles `(row0, expert, rows, 0)`, 16-byte aligned; `max_t = ceil(P / 64) + min(256, P)` |
| tiles | `tcount` | U32 | `[1]` | Number of tiles written |
| tiles | `rmap`, `order` | U32 | `[P]` | Token index `i / 8` and source pair `i` per sorted position |
| hist | `inds` | U32 | `[P]` | Input, `8192 < P <= 1,048,576` |
| hist | `tg_cnt` | U32 | `[16 * 256]` | Per-threadgroup, per-expert counts |
| hist | `sg_off` | U32 | `[16 * 16 * 256]` | Per-threadgroup, per-simdgroup, per-expert offsets |
| scan | `tg_cnt` | U32 | `[16 * 256]` | Input from hist |
| scan | `tiles` | U32 | `[max_t, 4]` | As tiles above, 16-byte aligned |
| scan | `tcount` | U32 | `[1]` | Number of tiles |
| scan | `tg_base` | U32 | `[16 * 256]` | Per-threadgroup base position per expert |
| scatter | `inds`, `tg_base`, `sg_off` | U32 | `[P]`, `[4096]`, `[65536]` | Inputs from hist and scan, same `inds` |
| scatter | `rmap`, `order` | U32 | `[P]` | Same meaning as in tiles |

Params: tiles, hist and scatter take `MoeGroupSmallMParams { total_pairs }`. Scan takes no scalar params (`!abi.hasParamsBinding()` asserted at comptime). Core tile in all four: `m = 1, n = 256, k = 8192` (`TILES_ROUTE_B256`).

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | For tiles and hist: `kE`, `kTopK`, `kBM`, `kNTG`. For scan: `kE`, `kBM`, `kNTG`. For scatter: `kE`, `kTopK`, `kNTG`. | `groups/nax_int8/src/graphs.zig` |
| `store` | Empty marker; output buffers are declared by the node operands | Same file |

`MAP_SLOTS_ROUTE_B256` in `src/graphs.zig` holds the U32 slot contracts. Defines from `graphs.zig`: `TNX_SUPPORTED_EXPERTS = 256`, `TNX_PREFILL_ROUTER_TOPK = 8`, `TNX_ROUTE_B256_BM = 64`, `TNX_ROUTE_B256_NTG = 16`. `build.zig` passes every `.qkh.hpp` file under `groups/` to the generator.

## Dispatch

- Threadgroup: `(512, 1, 1)` in all four encoders (`{ 512, 1, 1 }` in `src/prefill_route_sort.zig`). Grid: tiles `(1, 1, 1)`; hist `(16, 1, 1)`; scan `(1, 1, 1)`; scatter `(16, 1, 1)`.
- Threadgroup memory, from the `SmemArrayDecl` lists in `src/graphs.zig` and passed with `initTypedSmem`:
  - tiles (`SMEM_ROUTE_TILES_B256`): `sg_cnt[16 * 256]` atomic u32, `sort_cnt[256]`, `sort_ex[256]`, `warp_e[8]`, `warp_t[8]` = 18496 bytes.
  - hist and scatter (`SMEM_ROUTE_HIST_SCATTER_B256`): `sg_cnt[16 * 256]` atomic u32 = 16384 bytes.
  - scan (`SMEM_ROUTE_SCAN_B256`): `sort_cnt[256]`, `sort_ex[256]`, `warp_e[8]`, `warp_t[8]` = 2112 bytes.
- Chips: Metal 4.0. Encoders in `groups/nax_int8/src/prefill_route_sort.zig` refuse a non-Metal device and check 512 as the threadgroup size. `encodeMoeRouteTilesB256` checks `pso.max_tg_threads < 512`; no SIMD-width check is present there.
- Zig dispatchers: `encodeMoeRouteTilesB256`, `encodeMoeRouteHistB256`, `encodeMoeRouteScanB256`, `encodeMoeRouteScatterB256`. The contracts `ROUTE_TILES_B256_CONTRACT`, `ROUTE_HIST_B256_CONTRACT`, `ROUTE_SCAN_B256_CONTRACT`, `ROUTE_SCATTER_B256_CONTRACT` validate sizes, dtypes and alignment.
- Ordering: hist -> barrier -> scan (passing the same `total_pairs`) -> barrier -> scatter, with the same `inds`. `tiles` base offset must be 16-byte aligned (`uint4` store).

## Exactness

- Math mode: `mlx_safe` via `resolveGraphMathMode` in `tools/turbonax_fusion_gen.zig`.
- All integer work. Experts sort by descending count with ascending expert index on ties (`qs_b256_sort_experts_desc`). A count of zero produces no tiles. Within an expert, pairs are in source position order: tiles and hist/scatter walk `inds` in order per simdgroup (`s_lo + lane`, stride 32) and scatter uses the per-simdgroup start offset `sg_off` plus `atomic_fetch_add` per simdgroup slot, so positions follow `(tg, sg)` order. In the parallel path the block assignment is fixed, not the global order; the prefill gate compares against v1 bit for bit and checks block order.
- The header states exact match with `src/w8a8/hint8_moe_fused.metal` modes: `L369` `MODE 7`, `L159` `MODE 8`, `L160` `MODE 9`, `L161` `MODE 10`.

## Tests

- `gpu-prefill-router-sort-parity: served-dispatch PR8 prefill router/sort 12-row bit-exact + CPU oracles + GPU mutants` and `gpu-prefill-router-sort-abba: served-dispatch PR8 prefill router/sort 12-row bit-exact + paired A/B/B/A` in `tests/gpu_served_dispatch_gate.zig`, which call `runPrefillRouterSortPerRowVerification` in `tests/gpu_prefill_router_sort_gate.zig`. The B256 rows use `verifyB256ScatterAgainstV1` and `verifyB256TilesCpuOracle` there.
- `runPrefillRouterSortHostContractTests` in `tests/gpu_prefill_router_sort_gate.zig`, called from `host: generated served-dispatch table invariants and coverage accounting` in `tests/gpu_served_dispatch_gate.zig`.
- Zero-overhead AIR proofs `nax_int8_moe_route_tiles_b256_e256_k8_bm64` and `nax_int8_moe_route_scan_b256_e256_bm64_ntg16`, and the all-shader AIR lint, in `tools/turbonax_air_check.zig`.

## Limits

- `E` in 1 to 256, `BM` in {32, 64, 128}, `NTG >= 1`, `TOPK >= 1` (`static_assert` in the header); the served graphs fix `E = 256`, `BM = 64`, `NTG = 16`, `TOPK = 8`.
- Tiles graph: `P` in 1 to 8192. Hist, scan and scatter: `8192 < P <= 1,048,576`; each refuses the other range.
- Expert indices `>= 256` are skipped: their entries are left unwritten in `rmap` and `order`, and slots above `tcount[0]` in `tiles` are left unwritten.
- The scan graph has no scalar params and cannot be sized from the kernel; the host passes `total_pairs` to the contract only.
- Metal only.
