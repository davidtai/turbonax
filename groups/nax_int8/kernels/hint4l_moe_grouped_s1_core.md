# hint4l_moe_grouped_s1_core

`Hint4lMoeGroupedS1Core` computes the HINT4L-G16 expert stage-1 projection for a grouped decode batch of M = 4 to 16 tokens. It walks the active-expert list: each threadgroup takes one active expert and loads its weight rows once, then multiplies them by the rotated BF16 activations of every routed pair that uses that expert, and writes BF16 gate/up rows `[total_pairs, 1024]`. It is the v2 form of v1 `hint4l_moe_grouped_gemv_fast` (`HINT4_MOE_MODE == 17`, `HINT4_N_LUT == 16`, `GROUP_SIZE == 16`, `K == 2048`, `N == 1024`, `K_TOP == 8`, `IS_STAGE1 == 1`, `APPLY_SCORE == 0`, `S2_ITERS == 1`, `H4_S1_REUSE == 0`, `H4_S1_SWIGLU == 0`, `H4_CNT1_FAST == 0`), the served row `L9`. It is a KGDAG map core. The same file holds two loader variants (grouped and cold-offset) and two store variants (pair order and sorted order).

## Graph

This is the graph `nax_int8_hint4l_moe_grouped_gemv_fast_bf16` from `groups/nax_int8/src/graphs.zig`.

```mermaid
flowchart LR
  subgraph G["graph nax_int8_hint4l_moe_grouped_gemv_fast_bf16"]
    inb["x_rot [M, 2048] BF16, w [E, 1024, 1024] U8, ms [E, 1024, 8] U64,<br/>ws [E, 1024, 8] FP32"]
    lk["active_exp [max_u] U32, exp_off [max_u+1] U32,<br/>num_active [1] U32, sorted_pair [M*8] U32"]
    in["in slot<br/>Hint4lGroupedS1Bf16Loader<br/>(expert_u = z, no cold offset)"]
    core["Hint4lMoeGroupedS1Core<br/>map core, 8 simdgroups, zero SMEM"]
    st["store slot<br/>Hint4lGroupedS1Bf16Store<br/>(out_row = pair_id)"]
    y["y<br/>BF16 [M*8, 1024]"]
    inb --> in --> core
    lk --> core
    core --> st --> y
  end
```

The loader and store structs are compile-time carriers; the core reads the buffers through the generated `Bindings`:

- `Hint4lGroupedS1Bf16Loader` (node `nax_int8_h4_grouped_s1_loader`) fills `in` as a `source_loader`. Its `expert_u(b, z)` returns `z`; `is_cold_offset = false`. Its `apply(ctx)` reads `x_rot` (not called by this core).
- `Hint4lMoeGroupedS1Core` calls `Loader::expert_u(b, block_z)` to get the active-expert slot and `Store::out_row(p_cur, pair_id)` to get the output row.
- `Hint4lGroupedS1Bf16Store` (node `nax_int8_h4_grouped_s1_store`) fills `store`. Its `out_row(p_cur, pair_id)` returns `pair_id`; `is_out_sorted = false`.

Two other graph forms are built from the same core in `graphs.zig`:

- `nax_int8_hint4l_moe_s1_sorted_out_cold_bf16` uses `Hint4lColdS1Bf16Loader` (node `nax_int8_h4_cold_s1_loader`, reads `hot_meta[0]` and returns `z + hot_meta[0]`) and `Hint4lColdS1Bf16Store` (node `nax_int8_h4_cold_s1_store`, `out_row` returns `p_cur`, sorted output). Both structs are in this file.
- The hot stage-1 core in `hint4l_moe_hot_s1_ws_bf16_core.qkh.hpp` carries its own loader and store structs; it does not use this file.

## Inputs and outputs

From `Hint4lGroupedS1Spec` and `HINT4L_GROUPED_S1_CONTRACT` in `groups/nax_int8/src/hint4l_moe_grouped.zig`. M is the token count (4 to 16), E the expert count, `total_pairs = 8 * M`, `max_u = min(total_pairs, E)`.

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
| `y` | write only | BF16 | `[M * 8, 1024]` | Row-contiguous, written in pair order |

The graph declares no scalar operands and has no params binding (`assertZeroParams` in `src/hint4l_moe_grouped.zig`). Buffer slots are read from the graph ABI with `bufSlot`.

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | A loader struct with `expert_u(b, z)` and `is_cold_offset` | Node declarations in `groups/nax_int8/src/graphs.zig` (`node_h4_grouped_s1_loader`, `node_h4_cold_s1_loader`) |
| `store` | A store struct with `out_row(p_cur, pair_id)` and `is_out_sorted` | Same file (`node_h4_grouped_s1_store`, `node_h4_cold_s1_store`) |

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
- Zig dispatcher: `encodeHint4lMoeGroupedS1` and `encodeHint4lMoeGroupedS1WithPso` in `groups/nax_int8/src/hint4l_moe_grouped.zig` (re-exported as `nax_int8.encodeHint4lMoeGroupedS1`). It validates `HINT4L_GROUPED_S1_CONTRACT`, refuses a PSO whose `kernel_id` is not `GROUPED_S1_BUNDLE` (`UnvalidatedDispatch`), refuses SIMD width other than 32 and fewer than 256 threads per threadgroup (`OccupancyFloorFailed`).

## Exactness

- Math mode: the graph `nax_int8_hint4l_moe_grouped_gemv_fast_bf16` is not a served v2 row in the dispatch table; `resolveGraphMathMode` defaults it to `.mlx_safe`. The hybrid gate reads the v1 served row `hint4l_moe_grouped_gemv_fast` math mode (`.mlx_safe`) for the v1 control.
- The header states 0-ULP equivalence with v1 `hint4l_moe_grouped_gemv_fast` (`HINT4_MOE_MODE == 17`). The comment quotes 19,000 served calls across M = 4..12 and `max_u = 32..96`.
- Accumulation order follows v1: inside a 256-value block, `d0` (lower 16 values) and `d1` (upper 16 values) are each `dot + dot`; the block is `d0 + d1`, then `fma(..., ws, acc)` block by block. The 32 lanes reduce only at the end with `metal::simd_sum`; there are no intermediate cross-lane adds. `t00..t71` are summed per pair row.
- Output rounding: `bfloat(total)` per row.
- `H4_S1_SWIGLU == 0`, so the core does not apply SwiGLU: it writes the raw gate/up projection rows.
- The header lists zero static SMEM. The all-shader AIR lint in `tools/turbonax_air_check.zig` allows 3 stack allocas for the generated shader (the lane-0 output arrays `ids_o[8]`, `v0_o[8]`, `v1_o[8]`, kept as in v1); no pinned alloca type is set for this shader.

## Tests

- `gpu-hint4l-moe-hybrid-parity: 0-ULP + f64 oracle + 4 GPU mutants across M=17..511` and `gpu-hint4l-moe-hybrid-abba: 0-ULP + A/B/B/A timing across M=17..511` in `tests/gpu_hint4l_moe_hybrid_gate.zig`. `runHybridCase` compares the cold and hot graphs bit for bit with verbatim v1 (with GPU mutants) and runs `encodeSwigluRot` between the stages. In the same file, a grouped section routes M = 13 to 16 tokens with `encodeMoeGroupSmallMDesc`, compares `encodeHint4lMoeGroupedS1` bit for bit with verbatim v1 `hint4l_moe_grouped_gemv_fast` (`grouped_m13_16_s1`), and times `encodeHint4lMoeGroupedS1WithPso` in A/B/B/A against v1.
- `nax_int8/hint4l_moe_grouped: S1 (L9) and S2 (L10) contracts, boundaries, alignment, and aliasing` in `groups/nax_int8/src/hint4l_moe_grouped.zig`.
- The all-shader AIR lint in `tools/turbonax_air_check.zig` compiles `nax_int8_hint4l_moe_grouped_gemv_fast_bf16` and `nax_int8_hint4l_moe_s1_sorted_out_cold_bf16`.

## Limits

- `M` must be 4 to 16 (`GROUPED_MAX_M`). M = 0 to 3 or M = 17 or more is refused.
- `E` must be 1 to 256 (`SUPPORTED_EXPERTS`). K = 2048, N = 1024 and top-K = 8 are fixed.
- `max_u` must equal `min(8 * M, E)`; `active_exp` has length `max_u`, `exp_off` length `max_u + 1`.
- Byte offsets: `x_rot` and `w` 16-byte aligned; `ms` 8-byte aligned.
- The dispatcher does not check that `exp_off` is sorted or that `num_active[0]` is at most `max_u`; malformed routing metadata is the caller's responsibility.
- The `sorted_pair` values must be pair ids below `8 * M`; the core divides them by 8 to find the token row of `x_rot`.
- Metal only.
