# hint4l_moe_grouped_s2_core

`Hint4lMoeGroupedS2Core` computes the HINT4L-G16 expert stage-2 down projection for cold experts (`count < 4`) in the hybrid `M = 17..511` MoE path (`nax_int8_hint4l_moe_s2_reuse2_sorted_io_cold_bf16`, dispatched by `groups/nax_int8/src/hint4l_moe_hybrid.zig`). Small-M decode/verify `M = 1..16` is served by the unified `moe_unified_decode_core.qkh.hpp`.

## Graph

This is the cold hybrid graph `nax_int8_hint4l_moe_s2_reuse2_sorted_io_cold_bf16` from `groups/nax_int8/src/graphs.zig`.

```mermaid
flowchart LR
  subgraph G["graph nax_int8_hint4l_moe_s2_reuse2_sorted_io_cold_bf16"]
    inb["x_rot [M*8, 512] BF16, w [E, 2048, 256] U8, ms [E, 2048, 2] U64,<br/>ws [E, 2048, 2] FP32, scores [M*8] BF16"]
    lk["active_exp [max_u] U32, exp_off [max_u+1] U32,<br/>num_active [1] U32, sorted_pair [M*8] U32, hot_meta [4] U32"]
    in["in slot<br/>Hint4lColdS2Bf16Loader<br/>(expert_u = z + hot_meta[0], sorted-order input)"]
    core["Hint4lMoeGroupedS2Core<br/>map core, 8 simdgroups, zero SMEM"]
    st["store slot<br/>Hint4lColdS2Bf16Store<br/>(sorted-order output)"]
    y["y<br/>BF16 [M*8, 2048]"]
    inb --> in --> core
    lk --> core
    core --> st --> y
  end
```

The loader and store structs are compile-time carriers; the core reads the buffers through the generated `Bindings`:

- `Hint4lColdS2Bf16Loader` (node `nax_int8_h4_cold_s2_loader`) fills `in` as a `source_loader`. Its `expert_u(b, z)` returns `z + hot_meta[0]`; it sets `is_cold_offset = true` and `is_sorted_x = true`.
- `Hint4lGroupedS2Bf16Loader` / `Hint4v2S16D16GroupedS2Bf16Loader` (nodes `nax_int8_h4_grouped_s2_loader`, `nax_int8_h4v2_s16d16_grouped_s2_loader`) fill `in` for the row-order `M = 4..16` route (`is_cold_offset = false`, `is_sorted_x = false`, paired with `Hint4lGroupedS2Bf16Store` where `is_out_sorted = false`, dispatched by `groups/nax_int8/src/hint4l_moe_grouped.zig`).
  - **Verbatim plugin lineage vs additions:** The 2-row weight-reuse loops, 4/2/1 unrolling, and XOR-butterfly reduction (`8, 4, 2, 1`) follow verbatim plugin `src/hint4l/moe.metal:6770-6940` (`HINT4_MOE_MODE == 17`, `hint4l_moe_s2_reuse2`). **Our additions (gated on `!is_out_sorted && !is_f32_out && kHint4Format == 2u`, leaving Cold and HINT4L AIR byte-identical):** `Hint4v2S16D16GroupedS2Bf16Loader` (`Hint4v2S16D16Params::decode_sd` + `HalfBitsDecode::decode16_scale_shift`), plus lane-0 `simd_shuffle(v, 16)` single `SCORES[id]` load and packed 32-bit `uint` (`vec<bfloat, 2>`) store (matching the sorted Cold store path instead of two scalar `sub16 == 0` loads/stores), enforced by 4-byte `y` offset alignment in `hint4l_moe_grouped.zig`.
- `Hint4lMoeGroupedS2Core` calls `Loader::expert_u(b, block_z)`, checks `Loader::is_sorted_x` and reads `Store::is_out_sorted` as compile-time flags.
- `Hint4lColdS2Bf16Store` (node `nax_int8_h4_cold_s2_store`) fills `store`; `is_out_sorted = true`.

## Inputs and outputs

From `groups/nax_int8/src/hint4l_moe_hybrid.zig` (`encodeHint4lMoeColdS2`). M is the token count (17 to 511), E the expert count, `total_pairs = 8 * M`, `max_u = min(total_pairs, E)`.

| Buffer | Role | Type | Shape | Layout |
|---|---|---|---|---|
| `x_rot` | read only | BF16 | `[M * 8, 512]` | Row-contiguous, 16-byte aligned offset. One row per pair, or per sorted position in the cold form |
| `w` | read only | U8 | `[E, 2048, 256]` | Row-contiguous packed 4-bit HINT4L-G16 (512 nibbles per row), 16-byte aligned |
| `ms` | read only | U64 | `[E, 2048, 2]` | Two 64-bit selector bitmaps per output row, 8-byte aligned |
| `ws` | read only | FP32 | `[E, 2048, 2]` | Block scales, 2 per output row |
| `active_exp` | read only | U32 | `[max_u]` | Active expert index for each active-expert slot |
| `exp_off` | read only | U32 | `[max_u + 1]` | Pair range `exp_off[u] .. exp_off[u + 1]` of slot `u` |
| `num_active` | read only | U32 | `[1]` | Number of active experts |
| `sorted_pair` | read only | U32 | `[M * 8]` | Pair id per sorted position |
| `hot_meta` | read only | U32 | `[4]` | Hybrid split metadata (`hot_meta[0]` = number of hot experts skipped by cold grid) |
| `scores` | read only | BF16 | `[M * 8]` or `[M, 8]` | `scores[pair_id]` is the routing score of that pair; the contract accepts rank 1 or 2 (contiguous, same element count) |
| `y` | write only | BF16 | `[M * 8, 2048]` | Row-contiguous, written in sorted position order |

The graph declares no scalar operands and has no params binding. Buffer slots are read from the graph ABI with `bufSlot`.

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | A loader struct with `expert_u(b, z)`, `is_cold_offset` and `is_sorted_x` | Node declaration in `groups/nax_int8/src/graphs.zig` (`node_h4_cold_s2_loader`) |
| `store` | A store struct with `is_out_sorted` | Same file (`node_h4_cold_s2_store`) |

`MAP_SLOTS_H4_GROUPED_S2` in `src/graphs.zig` gives the slot contracts: `in` and `store` are BF16 to BF16 at row-segment granularity with the tile `m = 1, n = 2048, k = 512` (`TILES_H4_GROUPED_S2`). In the cold form `Store::is_out_sorted` is true, so the output rows are written in sorted position order and hold two adjacent output columns per 32-bit store. `build.zig` passes every `.qkh.hpp` file under `groups/` to the generator.

## Dispatch

- Grid: `(1, 64, max_u)` threadgroups (`S2_N_BLOCKS = 2048 / (8 * 4) = 64`). Threadgroup: `(32, 8, 1)` (`S2_SGS = 8`), eight simdgroups.
- Threadgroup memory: 0 bytes (`smem_bytes()` returns 0); no barrier.
- Mapping: `u = expert_u(block_z)`; if `u >= num_active[0]` the threadgroup returns. `n0_base = (block_y * 8 + simdgroup) * 4`; the core loops `it = 0, 1` with `n0 = n0_base + it * 2`, so each simdgroup owns four adjacent output columns. Within the simdgroup, `half_sg = lane >> 4` selects output row `n0 + half_sg`, and `sub16 = lane & 15` selects a 16-value slice of the weight row (`w_off = sub16 * 16` bytes, `x_off = sub16 * 32` elements) and one of the two 256-value blocks (`g = sub16 >> 3`).
- Weight decode: `pw` is one `uint4` for the 32 values of this slice; the two 16-value halves use `m0` and `m1` from the row's `ulong` bitmap (`chunk32 = sub16 & 7` selects the 8-bit byte). `decode16_const_f32` decodes each half with the private `constant float TNX_H4_GRP_S2_LUT_G16_F32[256]`.
- Pair loops per `it`:
  - Two or more pairs (`p_hi - p_idx >= 2`): the 32 decoded weights (`a..h4`, eight `float4`) stay in registers across pairs. Pairs run in unrolled groups of 4, then 2, then 1. Each pair computes `lo` and `hi` dots (`dot16_wregs_f32`), `v = (lo + hi) * ws`.
  - Single pair: `dot16_const_f32_dev` on the two 16-value halves directly from device memory.
- Reduction: `v += simd_shuffle_xor(v, 8)`, then 4, 2, 1; each half-simdgroup (16 lanes) has the same total afterwards.
- Pair-order store (`is_out_sorted == false`): `sub16 == 0` writes `bfloat(v * float(SCORES[id]))` to `y[id * 2048 + n0 + half_sg]`.
- Sorted store (`is_out_sorted == true`): `v1 = simd_shuffle(v, 16)` gives the other half-simdgroup's total; lane 0 writes the BF16 pair `(v * score, v1 * score)` to `y[p_cur * 2048 + n0]`, where `score = float(SCORES[SORTED_PAIR[p_cur]])`.
- Defines from the build: `TNX_H4_DECODE_S2_K_OUT`, `TNX_H4_DECODE_S2_INTER`, `TNX_H4_DECODE_S2_TOPK`, emitted by `turbonax-fusion-gen` from `graphs.H4_DECODE_S2_*`.
- Chips: Metal 4.0 only (`__METAL_VERSION__ >= 400`).
- Zig dispatcher: `encodeHint4lMoeColdS2` in `groups/nax_int8/src/hint4l_moe_hybrid.zig`.

## Exactness

- Math mode: `nax_int8_hint4l_moe_s2_reuse2_sorted_io_cold_bf16` compiles under `.mlx_safe`.
- Accumulation order matches verbatim v1 `hint4l_moe_s2_reuse2_sorted_io_cold` (`HINT4_MOE_MODE == 17`): each (output row, 256-value block) is `(lo + hi) * ws`, where `lo` sums the lower 16 values and `hi` the upper 16 values. The 16 lanes reduce with XOR shuffles in order 8, 4, 2, 1 (not `simd_sum`). The routing score multiplies the reduced value once: `v * score`. The scores are read as BF16 and widened to FP32.
- Output rounding: `bfloat(...)`; the sorted store uses `vec<bfloat, 2>(bfloat(o0), bfloat(o1))`.
- The header lists zero static SMEM and no stack allocas. The all-shader AIR lint in `tools/turbonax_air_check.zig` gives `nax_int8_hint4l_moe_s2_reuse2_sorted_io_cold_bf16` the default budget of 0 allocas.

## Tests

- `gpu-hint4l-moe-hybrid-parity: 0-ULP + f64 oracle + 4 GPU mutants across M=17..511` and `gpu-hint4l-moe-hybrid-abba: 0-ULP + A/B/B/A timing across M=17..511` in `tests/gpu_hint4l_moe_hybrid_gate.zig`. `runHybridCase` covers the cold graph (`nax_int8_hint4l_moe_s2_reuse2_sorted_io_cold_bf16`) against verbatim v1 with GPU mutants.
- The all-shader AIR lint in `tools/turbonax_air_check.zig` compiles the generated cold shader.

## Limits

- `M` must be in the hybrid range `17..511`, derived as `x_rot.shape[0] / 8` (dispatched via `encodeHint4lMoeColdS2`; small-M `1..16` is served by `moe_unified_decode_core.qkh.hpp`). A pair count not divisible by 8 or outside `17..511` is refused.
- `E` must be 1 to 256 (`SUPPORTED_EXPERTS`). `INTER = 512`, `K_OUT = 2048` and top-K = 8 are fixed.
- `max_u` must equal `min(8 * M, E)`; `active_exp` has length `max_u`, `exp_off` length `max_u + 1`.
- `scores` may be rank 1 or rank 2 only; other ranks are refused.
- Byte offsets: `x_rot` and `w` 16-byte aligned; `ms` 8-byte aligned.
- The dispatcher does not check that `exp_off` is sorted or that `num_active[0]` is at most `max_u`; malformed routing metadata is the caller's responsibility.
- Metal only.
