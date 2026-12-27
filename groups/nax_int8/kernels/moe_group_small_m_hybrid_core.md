# moe_group_small_m_hybrid_core

`MoeGroupSmallMHybridCore` groups the expert index list `inds` of the mid-size M MoE path (hint4l hybrid). It counts each expert, sorts the 256 experts by descending count, writes the active experts and pair offsets, marks the hot experts (count `>= 4`) as 64-pair tiles in `hot_tiles`, and writes both `sorted_pair` and its inverse `inv_pair`. It is a KGDAG map core. The same file holds `RouteHybridStore`; its input loader is `RouteIndsU32Loader` from `moe_group_small_m_core.qkh.hpp`.

## Graph

This is the graph `nax_int8_moe_group_small_m_hybrid_e256_th4` from `groups/nax_int8/src/graphs.zig`.

```mermaid
flowchart LR
  subgraph G["graph nax_int8_moe_group_small_m_hybrid_e256_th4"]
    inds["inds<br/>U32 [total_pairs]"]
    in["in slot<br/>RouteIndsU32Loader<br/>(moe_group_small_m_core)"]
    core["MoeGroupSmallMHybridCore<br/>map core, 256 threads"]
    st["store slot<br/>RouteHybridStore"]
    ae["active_exp<br/>U32 [max_u]"]
    eo["exp_off<br/>U32 [max_u + 1]"]
    na["num_active<br/>U32 [1]"]
    sp["sorted_pair<br/>U32 [total_pairs]"]
    ip["inv_pair<br/>U32 [total_pairs]"]
    ht["hot_tiles<br/>U32 [max_ht, 4]"]
    hm["hot_meta<br/>U32 [2]"]
    inds --> in --> core
    core --> st
    st --> ae
    st --> eo
    st --> na
    st --> sp
    st --> ip
    st --> ht
    st --> hm
  end
```

- `RouteIndsU32Loader` (node `nax_int8_route_inds_u32_loader`): reads `inds[p]`.
- `RouteHybridStore` (node `nax_int8_route_hybrid_store`): `emit_active`, `emit_hot_tile`, `emit_totals`, `emit_inv_zero` and `emit_pair_and_inv` write the seven output buffers. `emit_hot_tile` writes `uint4(ex_id, p_t, cnt_t, 0)`.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `inds` | U32 | `[total_pairs]` | Contiguous, read-only |
| `active_exp` | U32 | `[max_u]` | Contiguous, `max_u = min(256, total_pairs)` |
| `exp_off` | U32 | `[max_u + 1]` | Contiguous prefix offsets |
| `num_active` | U32 | `[1]` | Count of distinct in-range experts |
| `sorted_pair` | U32 | `[total_pairs]` | Grouped pair positions, ascending within an expert |
| `inv_pair` | U32 | `[total_pairs]` | Inverse of `sorted_pair`; 0 for an out-of-range expert index |
| `hot_tiles` | U32 | `[max_ht, 4]` | One tile per 64 pairs of a hot expert: `expert, pair start, count, 0`. 16-byte aligned base. |
| `hot_meta` | U32 | `[2]` | `[0]` number of hot experts, `[1]` number of hot tiles |
| Params | `MoeGroupSmallMParams` | `.total_pairs: u32` | Inline parameter buffer |

`max_ht = max(1, min(256, total_pairs / 4) + total_pairs / 64)` (`hybridMaxHotTiles` in `src/moe_route_gate.zig`). Buffer slots: 0 `inds`, 1 `active_exp`, 2 `exp_off`, 3 `num_active`, 4 `sorted_pair`, 5 `inv_pair`, 6 `hot_tiles`, 7 `hot_meta`, params at 8 (`moe_route_gate.zig` test). The core tile is `m = 1, n = 256, k = 8192` (`TILES_GROUP_SMALL_M_HYBRID`).

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | `kExperts`, `load_ind(b, p)` | `groups/nax_int8/src/graphs.zig` |
| `store` | `kTHot`, `kMaxPairs`, and the `emit_*` functions listed above | Same file |

`MAP_SLOTS_GROUP_SMALL_M_HYBRID` in `src/graphs.zig` gives the slot contracts (U32 to U32, row segment). Defines from `graphs.zig`: `TNX_SUPPORTED_EXPERTS = 256`, `TNX_ROUTE_HYBRID_MAX_PAIRS = 8192`, `TNX_ROUTE_HYBRID_T_HOT = 4`, `TNX_ROUTE_HYBRID_SMEM_BYTES = 16384`. `build.zig` passes every `.qkh.hpp` file under `groups/` to the generator.

## Dispatch

- Grid: `(1, 1, 1)`. Threadgroup: `(256, 1, 1)`.
- Threadgroup memory: 16384 bytes (`ROUTE_HYBRID_SMEM_BYTES`). The core declares a union: `hist` holds `cnt[256]` atomics, `sort_cnt[256]`, `sort_ex[256]` and four 8-word warp tables; `masks[16][256]` atomics holds 512 pairs per pass as one bitmask per expert. A barrier separates the two uses.
- Chips: Metal 4.0 (atomics and `simd_prefix_exclusive_sum`). `encodeMoeGroupSmallMHybrid` in `groups/nax_int8/src/moe_route_gate.zig` refuses a non-Metal device and checks SIMD width 32 and at least 256 threads per threadgroup.
- Zig dispatcher: `encodeMoeGroupSmallMHybrid` (re-exported from `root.zig`). `GROUP_SMALL_M_HYBRID_CONTRACT` validates shapes, dtypes, 16-byte `hot_tiles` alignment and aliasing first. Callers must place `enc.memoryBarrierBuffers()` before the call when `inds` was written earlier in the same encoder.

## Exactness

- Math mode: `mlx_safe` (`resolveGraphMathMode` in `tools/turbonax_fusion_gen.zig`).
- All integer work. The count sort orders by descending count, ascending expert index. Out-of-range expert indices (`>= 256`) write `inv_pair[p] = 0` and are left out of grouping.
- Hot experts are those with count `>= T_HOT` (4). Each gets `ceil(count / 64)` tiles of up to 64 pairs starting at `p_base + t * 64`.
- Pair emission is chunked in 512-pair bitmask passes, so `sorted_pair` within an expert is in ascending pair order with no scatter atomics. The header states bit-exact match with `HINT4_MOE_MODE == 23` (`EMIT_INV = 1`, `EMIT_HOT = 1`) in `src/hint4l/moe.metal`.

## Tests

- `gpu-router-sort-parity: served-dispatch PR7 decode router/sort 3-row bit-exact (distinct sentinels + guard) + oracles + GPU mutants` and `gpu-router-sort-abba: served-dispatch PR7 decode router/sort 3-row bit-exact + paired A/B/B/A` in `tests/gpu_served_dispatch_gate.zig`; `runRouterSortPerRowVerification` in `tests/gpu_router_sort_gate.zig` checks the `moe_group_small_m_hybrid` row (`verifyGroupSmallMHybridRow`).
- `gpu-hint4l-moe-hybrid-parity: 0-ULP + f64 oracle + 4 GPU mutants across M=17..511` and `gpu-hint4l-moe-hybrid-abba: 0-ULP + A/B/B/A timing across M=17..511` in `tests/gpu_hint4l_moe_hybrid_gate.zig`, which calls `encodeMoeGroupSmallMHybrid`.
- `moe_route_gate: GROUP_SMALL_M_HYBRID_CONTRACT accepts 1..8192 pairs and refuses 0, 8193, aliasing, bad hot_tiles, misaligned hot_tiles` and `moe_route_gate: comptime ABI slots and single-owner dimensions` in `groups/nax_int8/src/moe_route_gate.zig`.
- The all-shader AIR lint in `tools/turbonax_air_check.zig` compiles and checks the generated shader.

## Limits

- `total_pairs` must be 1 to 8192 (`ROUTE_HYBRID_MAX_PAIRS`); the core returns without writing when 0 or above the cap, and the contract refuses those shapes.
- Hot tile count above `max_ht` is dropped (`dst_t < max_ht`), though `hot_meta` still reports the full count.
- `hot_tiles` base byte offset must be 16-byte aligned (`uint4` store).
- The kernel reads `inds` twice (once for the histogram, once per 512-pair pass for the bitmasks); the input must not change during the launch.
- Metal only.
