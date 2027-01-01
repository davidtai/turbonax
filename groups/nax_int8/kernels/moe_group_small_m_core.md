# moe_group_small_m_core

`MoeGroupSmallMCore` groups the expert index list `inds` of a small-M MoE step by expert. It counts each expert, sorts the active experts by descending count (ascending expert index on ties), writes their exclusive pair offsets `exp_off`, and writes the pair indices grouped per expert in ascending source position. It is a KGDAG map core. The same file holds the input loader, the sort policy hook and the store; the loader `RouteIndsU32Loader` is shared with `moe_group_small_m_hybrid_core`.

## Graph

This is the graph `nax_int8_moe_group_small_m_desc_e256` from `groups/nax_int8/src/graphs.zig`. The `in` slot holds `RouteIndsU32Loader` whose epilogue is `DescCountSortPolicyHook`. The `store` slot holds `RouteGroupedStore`.

```mermaid
flowchart LR
  subgraph G["graph nax_int8_moe_group_small_m_desc_e256"]
    inds["inds<br/>U32 [total_pairs]"]
    in["in slot<br/>RouteIndsU32Loader"]
    pol["in epilogue<br/>DescCountSortPolicyHook"]
    core["MoeGroupSmallMCore<br/>map core, 256 threads"]
    st["store slot<br/>RouteGroupedStore"]
    ae["active_exp<br/>U32 [max_u]"]
    eo["exp_off<br/>U32 [max_u + 1]"]
    na["num_active<br/>U32 [1]"]
    sp["sorted_pair<br/>U32 [total_pairs]"]
    inds --> in --> pol --> core
    core --> st
    st --> ae
    st --> eo
    st --> na
    st --> sp
  end
```

- `RouteIndsU32Loader` (node `nax_int8_route_inds_u32_loader`): `load_ind(b, p)` reads `inds[p]`.
- `DescCountSortPolicyHook` (node `nax_int8_desc_count_sort_policy_hook`): `sort_experts` is the swappable ordering policy, an in-register and threadgroup bitonic sort over 256 experts. `SORT_DESC = true` also turns on the `sorted_pair` emission in the core.
- `RouteGroupedStore` (node `nax_int8_route_grouped_store`): `emit_active`, `emit_totals` and `emit_pair` write `active_exp`, `exp_off`, `num_active` and `sorted_pair`.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `inds` | U32 | `[total_pairs]` | Contiguous, read-only |
| `active_exp` | U32 | `[max_u]` | Contiguous, `max_u = min(256, total_pairs)` |
| `exp_off` | U32 | `[max_u + 1]` | Contiguous; `exp_off[u]` is the start offset, `exp_off[num_active]` the end |
| `num_active` | U32 | `[1]` | Scalar count of distinct in-range experts |
| `sorted_pair` | U32 | `[total_pairs]` | Contiguous pair positions |
| Params | `MoeGroupSmallMParams` | `.total_pairs: u32` | Inline parameter buffer |

Buffer slots: 0 `inds`, 1 `active_exp`, 2 `exp_off`, 3 `num_active`, 4 `sorted_pair`, params at 5 (`moe_route_gate.zig` test). The core tile is `m = 1, n = 256, k = 1024` (`TILES_GROUP_SMALL_M`).

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | `kExperts`, `kMaxPairs`, `load_ind(b, p)` | `groups/nax_int8/src/graphs.zig` |
| `in` epilogue | `SORT_DESC` and `sort_experts(tid, cnt, ex, s_cnt, s_ex)` | Same file |
| `store` | `emit_active(b, u_idx, ex_id, p_base)`, `emit_totals(b, tot_u, max_u, tot_p)`, `emit_pair(b, wp, p)` | Same file |

`MAP_SLOTS_GROUP_SMALL_M` in `src/graphs.zig` gives the slot contracts (U32 to U32, row segment). Defines come from `graphs.zig`: `TNX_SUPPORTED_EXPERTS = 256`, `TNX_ROUTE_SMALL_M_MAX_PAIRS = 1024`. `build.zig` passes every `.qkh.hpp` file under `groups/` to the generator.

## Dispatch

- Grid: `(1, 1, 1)`. Threadgroup: `(256, 1, 1)`. One launch handles the whole pair list.
- Threadgroup memory: `smem_bytes<Binding>()` = `(256 * 3 + 16 + 1024) * 4` = 7232 bytes: `cnt[256]` atomics, `w_act[8]`, `w_cnt[8]`, `sort_cnt[256]`, `sort_ex[256]`, `s_inds[1024]`.
- Chips: Metal 4.0 (uses `metal::atomic_uint` and `simd_prefix_exclusive_sum`). `encodeMoeGroupSmallMDesc` in `groups/nax_int8/src/moe_route_gate.zig` refuses a non-Metal device and checks SIMD width 32 and at least 256 threads per threadgroup.
- Zig dispatcher: `encodeMoeGroupSmallMDesc` (re-exported from `root.zig`). `GROUP_SMALL_M_CONTRACT` validates shapes and dtypes first. The caller must place `enc.memoryBarrierBuffers()` before the call when `inds` was written earlier in the same encoder.

## Exactness

- Math mode: `mlx_safe` (`resolveGraphMathMode` in `tools/turbonax_fusion_gen.zig`).
- All integer work. Histogram is `atomic_fetch_add` of 1 for each index below 256. The sort compares `(oc > c) || (oc == c && oe < ex)` (descending count, ascending expert index).
- Pair emission has no scatter atomics: each active thread scans `s_inds[0..total_pairs)` in order and writes `pi` when it matches its expert.
- The header states 0-ULP equivalence with `FUSED_MOE_MODE == 11` (`SORT_DESC = 1`, `EMIT_INV = 0`) in `src/w8a8/hint8_moe_fused.metal`.

## Tests

- `gpu-parity: served-dispatch PR1 per-row bit-exact (distinct sentinels + guard) + derived f64 oracle` and `gpu-abba: served-dispatch PR1 per-row bit-exact + count-weighted A/B/B/A` in `tests/gpu_served_dispatch_gate.zig`.
- `host: GROUP_SMALL_M_CONTRACT and ROT_ROUTER_GATE_CONTRACT accept every covered row and refuse out-of-range shapes` in `tests/gpu_served_dispatch_gate.zig`.
- `moe_route_gate: GROUP_SMALL_M_CONTRACT accepts 1..1024 pairs and refuses 0, 1025, bad shapes, wrong dtype, aliasing` and `moe_route_gate: comptime ABI slots and single-owner dimensions` in `groups/nax_int8/src/moe_route_gate.zig`.
- The all-shader AIR lint in `tools/turbonax_air_check.zig` compiles and checks the generated shader.

## Limits

- `total_pairs` must be 1 to 1024 (`ROUTE_SMALL_M_MAX_PAIRS`); the core returns without writing when 0 or above the cap, and the contract refuses those shapes.
- Expert indices `>= 256` are ignored for counting and grouping; they are not reported.
- `total_pairs` is capped at 1024 because `s_inds` holds one cached index per pair.
- Only the descending-count policy is defined. There is no ascending policy in the code.
- Metal only.
