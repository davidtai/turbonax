# hint4l_moe_grouped_s1_core

`Hint4lMoeGroupedS1Core` computes the HINT4L-G16 expert stage-1 projection for cold experts (`count < 4`) in the hybrid `M = 17..511` MoE path (`nax_int8_hint4l_moe_s1_sorted_out_cold_bf16`, dispatched by `groups/nax_int8/src/hint4l_moe_hybrid.zig`). Small-M decode/verify `M = 1..16` is served by the unified `moe_unified_decode_core.qkh.hpp`.

## Graph

This is the cold hybrid graph `nax_int8_hint4l_moe_s1_sorted_out_cold_bf16` from `groups/nax_int8/src/graphs.zig`.

```mermaid
flowchart LR
  subgraph G["graph nax_int8_hint4l_moe_s1_sorted_out_cold_bf16"]
    inb["x_rot [M, 2048] BF16, w [E, 1024, 1024] U8, ms [E, 1024, 8] U64,<br/>ws [E, 1024, 8] FP32"]
    lk["active_exp [max_u] U32, exp_off [max_u+1] U32,<br/>num_active [1] U32, sorted_pair [M*8] U32, hot_meta [4] U32"]
    in["in slot<br/>Hint4lColdS1Bf16Loader<br/>(expert_u = z + hot_meta[0])"]
    core["Hint4lMoeGroupedS1Core<br/>map core, 8 simdgroups, zero SMEM"]
    st["store slot<br/>Hint4lColdS1Bf16Store<br/>(out_row = p_cur, sorted output)"]
    y["y<br/>BF16 [M*8, 1024]"]
    inb --> in --> core
    lk --> core
    core --> st --> y
  end
```

The loader and store structs are compile-time carriers; the core reads the buffers through the generated `Bindings`:

- `Hint4lColdS1Bf16Loader` (node `nax_int8_h4_cold_s1_loader`) fills `in` as a `source_loader`. Its `expert_u(b, z)` reads `hot_meta[0]` and returns `z + hot_meta[0]`; `is_cold_offset = true`.
- `Hint4lGroupedS1Bf16Loader` / `Hint4v2S16D16GroupedS1Bf16Loader` (nodes `nax_int8_h4_grouped_s1_loader`, `nax_int8_h4v2_s16d16_grouped_s1_loader`) fill `in` for the row-order `M = 4..16` route (`is_cold_offset = false`, `expert_u(b, z) = z`, paired with `Hint4lGroupedS1Bf16Store` where `out_row = pair_id`, dispatched by `groups/nax_int8/src/hint4l_moe_grouped.zig`).
  - **Verbatim plugin lineage vs additions:** The 1-pair / 8-pair / 4-pair loops and accumulation order follow verbatim plugin `src/hint4l/moe.metal:6510-6765` (`HINT4_MOE_MODE == 17`, `hint4l_moe_grouped_gemv_fast`). **Our additions (gated on `!is_cold_offset && kHint4Format == 2u`, leaving Cold and HINT4L AIR byte-identical):** `Hint4v2S16D16GroupedS1Bf16Loader` (`Hint4v2S16D16Params::decode_sd` + `HalfBitsDecode::decode16_scale_shift`), direct lane-0 32-bit packed `uint` (`vec<bfloat, 2>`) stores replacing scalar `bfloat` stores and removing the 3 stack allocas (`ids_o/v0_o/v1_o`, 0 allocas total), enforced by 4-byte `y` offset alignment in `hint4l_moe_grouped.zig`.
- `Hint4lMoeGroupedS1Core` calls `Loader::expert_u(b, block_z)` to get the active-expert slot and `Store::out_row(p_cur, pair_id)` to get the output row.
- `Hint4lColdS1Bf16Store` (node `nax_int8_h4_cold_s1_store`) fills `store`. Its `out_row(p_cur, pair_id)` returns `p_cur`; `is_out_sorted = true`.
- The hot stage-1 core in `hint4l_moe_hot_s1_ws_bf16_core.qkh.hpp` carries its own loader and store structs; it does not use this file.

## Inputs and outputs

From `groups/nax_int8/src/hint4l_moe_hybrid.zig` (`encodeHint4lMoeColdS1`). M is the token count (17 to 511), E the expert count, `total_pairs = 8 * M`, `max_u = min(total_pairs, E)`.

| Buffer | Role | Type | Shape | Layout |
|---|---|---|---|---|
| `x_rot` | read only | BF16 | `[M, 2048]` | Row-contiguous, 16-byte aligned offset. Pair `id` reads token row `id / 8` |
| `w` | read only | U8 | `[E, 1024, 1024]` | Row-contiguous packed 4-bit HINT4L-G16, 16-byte aligned |
| `ms` | read only | U64 | `[E, 1024, 8]` | Eight 64-bit selector bitmaps per output row, 8-byte aligned |
| `ws` | read only | FP32 | `[E, 1024, 8]` | Block scales, 8 per output row |
| `active_exp` | read only | U32 | `[max_u]` | Active expert index for each active-expert slot `u` |
| `exp_off` | read only | U32 | `[max_u + 1]` | Offsets into `sorted_pair`: expert slot `u` owns pairs `exp_off[u] .. exp_off[u + 1]` |
| `num_active` | read only | U32 | `[1]` | Number of active experts |
| `sorted_pair` | read only | U32 | `[M * 8]` | Pair id per sorted position |
| `hot_meta` | read only | U32 | `[4]` | Hybrid split metadata (`hot_meta[0]` = number of hot experts skipped by cold grid) |
| `y` | write only | BF16 | `[M * 8, 1024]` | Row-contiguous, written in sorted position order |

The graph declares no scalar operands and has no params binding. Buffer slots are read from the graph ABI with `bufSlot`.

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | A loader struct with `expert_u(b, z)` and `is_cold_offset` | Node declaration in `groups/nax_int8/src/graphs.zig` (`node_h4_cold_s1_loader`) |
| `store` | A store struct with `out_row(p_cur, pair_id)` and `is_out_sorted` | Same file (`node_h4_cold_s1_store`) |

`MAP_SLOTS_H4_GROUPED_S1` in `src/graphs.zig` gives the slot contracts: `in` and `store` are BF16 to BF16 at row-segment granularity with the tile `m = 1, n = 1024, k = 2048` (`TILES_H4_GROUPED_S1`). `build.zig` passes every `.qkh.hpp` file under `groups/` to the generator.

## Dispatch

- Grid: `(1, 64, max_u)` threadgroups (`S1_N_BLOCKS = 1024 / (8 * 2) = 64`). Threadgroup: `(32, 8, 1)` (`S1_SGS = 8`), eight simdgroups.
- Threadgroup memory: 0 bytes (`smem_bytes()` returns 0); no barrier.
- Mapping: `u = expert_u(block_z)`; if `u >= num_active[0]` the threadgroup returns. `ex = active_exp[u]`, and the pair range is `p_lo = exp_off[u]` to `p_hi = exp_off[u + 1]`. Output rows `n0 = (block_y * 8 + simdgroup) * 2`, so each simdgroup owns two adjacent output rows `n0` and `n0 + 1`.
- Weight decode: lane `lane` takes `blk4 = lane >> 3` (one 256-value block group per loop pass of 4 blocks) and `chunk32 = lane & 7` (a 32-value slice). It reads one `uint4` (16 bytes) pack per output row per 4-block step, a `ulong` selector bitmap and an FP32 scale per 256-value block. Selectors index the private `constant float TNX_H4_GRP_S1_LUT_G16_F32[256]` table. Activations are loaded as two `uint4` per 16 values and converted to `float4`.
- Pair loops, chosen by `p_hi - p_lo`:
  - 1 pair (`p_lo + 1 == p_hi`): one accumulator pair, one activation row per threadgroup.
  - Main loop: 8 pairs at a time, `p0 += 8`, decoding the weights once and reading 8 activation rows, 16 accumulators `a00..a71`.
  - Tail loop: up to 4 pairs per pass with `p_cnt` guards, `p0 += 4`.
- Fold: per 256-value block, `fma(d0 + d1, ws, acc)`, where `d0` and `d1` are two `dot16` sums. A row is reduced across the 32 lanes with `metal::simd_sum`; lane 0 writes `bfloat(t)` for each of the two rows to `y[Store::out_row(p, id) * 1024 + n0]`.
- Defines from the build: `TNX_H4_DECODE_S1_K`, `TNX_H4_DECODE_S1_N`, `TNX_H4_DECODE_S1_TOPK`, emitted by `turbonax-fusion-gen` from `graphs.H4_DECODE_S1_*`.
- Chips: Metal 4.0 only (`__METAL_VERSION__ >= 400`).
- Zig dispatcher: `encodeHint4lMoeColdS1` in `groups/nax_int8/src/hint4l_moe_hybrid.zig`.

## Exactness

- Math mode: `nax_int8_hint4l_moe_s1_sorted_out_cold_bf16` compiles under `.mlx_safe`.
- Accumulation order matches verbatim v1 (`HINT4_MOE_MODE == 17`): inside a 256-value block, `d0` (lower 16 values) and `d1` (upper 16 values) are each `dot + dot`; the block is `d0 + d1`, then `fma(..., ws, acc)` block by block. The 32 lanes reduce only at the end with `metal::simd_sum`; there are no intermediate cross-lane adds. `t00..t71` are summed per pair row.
- Output rounding: `bfloat(total)` per row.
- `H4_S1_SWIGLU == 0`, so the core does not apply SwiGLU: it writes the raw gate/up projection rows.
- The header lists zero static SMEM. The all-shader AIR lint in `tools/turbonax_air_check.zig` allows 3 stack allocas for the generated shader (the lane-0 output arrays `ids_o[8]`, `v0_o[8]`, `v1_o[8]`, kept as in v1); no pinned alloca type is set for this shader.

## Tests

- `gpu-hint4l-moe-hybrid-parity: 0-ULP + f64 oracle + 4 GPU mutants across M=17..511` and `gpu-hint4l-moe-hybrid-abba: 0-ULP + A/B/B/A timing across M=17..511` in `tests/gpu_hint4l_moe_hybrid_gate.zig`. `runHybridCase` compares the cold and hot graphs bit for bit with verbatim v1 (with GPU mutants) and runs `encodeSwigluRot` between the stages.
- The all-shader AIR lint in `tools/turbonax_air_check.zig` compiles `nax_int8_hint4l_moe_s1_sorted_out_cold_bf16`.

## Limits

- `M` must be in the hybrid range `17..511` (dispatched via `encodeHint4lMoeColdS1`; small-M `1..16` is served by `moe_unified_decode_core.qkh.hpp`).
- `E` must be 1 to 256 (`SUPPORTED_EXPERTS`). K = 2048, N = 1024 and top-K = 8 are fixed.
- `max_u` must equal `min(8 * M, E)`; `active_exp` has length `max_u`, `exp_off` length `max_u + 1`.
- Byte offsets: `x_rot` and `w` 16-byte aligned; `ms` 8-byte aligned.
- The dispatcher does not check that `exp_off` is sorted or that `num_active[0]` is at most `max_u`; malformed routing metadata is the caller's responsibility.
- The `sorted_pair` values must be pair ids below `8 * M`; the core divides them by 8 to find the token row of `x_rot`.
- Metal only.
