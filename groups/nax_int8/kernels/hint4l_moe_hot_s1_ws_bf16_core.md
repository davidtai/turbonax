# hint4l_moe_hot_s1_ws_bf16_core

`Hint4lMoeHotS1WsBf16Core` computes the HINT4L-G16 expert stage-1 gate/up projection for the hottest experts of a hybrid decode batch (M = 17 to 511). Each hot expert holds at least `T_HOT = 4` routed pairs. The core uses the BF16 matrix units (`matmul2d`, MPP): it decodes the 4-bit weights to BF16 into threadgroup memory once per 64-value slice and multiplies them with BF16 activations. It folds the block scale once per 256-value group. It writes the gate/up rows of sorted pairs `[0, exp_off[num_hot])` directly into `y`. It is the v2 form of v1 `hint4l_moe_hot_s1_ws_bf16` (`HINT4_MOE_MODE == 24`) and is a KGDAG map core. The same file holds its loader, store and MPP helpers.

## Graph

This is the graph `nax_int8_hint4l_moe_hot_s1_ws_bf16` from `groups/nax_int8/src/graphs.zig`.

```mermaid
flowchart LR
  subgraph G["graph nax_int8_hint4l_moe_hot_s1_ws_bf16"]
    inb["x_rot [M, 2048] BF16, w [E, 1024, 1024] U8, ms [E, 1024, 8] U64, ws [E, 1024, 8] FP32"]
    lk["hot_tiles [max_hot_tiles, 4] U32, hot_meta [2] U32, sorted_pair [M*8] U32"]
    in["in slot<br/>Hint4lHotS1Bf16Loader"]
    core["Hint4lMoeHotS1WsBf16Core<br/>map core, 4 simdgroups, 16384 B SMEM"]
    st["store slot<br/>Hint4lHotS1Bf16Store"]
    y["y<br/>BF16 [M*8, 1024] (disjoint rows)"]
    inb --> in --> core
    lk --> core
    core --> st --> y
  end
```

The core reads every buffer directly through the generated `Bindings`; the hooks are compile-time carriers:

- `Hint4lHotS1Bf16Loader` (node `nax_int8_h4_hot_s1_loader`) fills `in`. Its `apply(ctx)` reads `x_rot` and is not called by this core. The core uses `mpp::tensor_ops` tensors over `x_rot` and the threadgroup weight tiles directly.
- `Hint4lHotS1Bf16Store` (node `nax_int8_h4_hot_s1_store`) fills `store`. Its `apply(v, ctx)` writes `y` and is not called by this core; the core stores through `y_out`.
- The table is the private `constant bfloat TNX_H4_HOT_S1_LUT_G16_BF16[256]`, not `hint4l_lut_g16.qkh.hpp`.

## Inputs and outputs

From `Hint4lHotS1Spec` and `HINT4L_HOT_S1_CONTRACT` in `groups/nax_int8/src/hint4l_moe_hybrid.zig`. M is the token count (17 to 511), E must be 256, `total_pairs = 8 * M`, `max_hot_tiles = hybridMaxHotTiles(total_pairs)`.

| Buffer | Role | Type | Shape | Layout |
|---|---|---|---|---|
| `x_rot` | read only | BF16 | `[M, 2048]` | Row-contiguous, 16-byte aligned offset |
| `w` | read only | U8 | `[E, 1024, 1024]` | Row-contiguous packed 4-bit HINT4L-G16, 16-byte aligned |
| `ms` | read only | U64 | `[E, 1024, 8]` | Eight 64-bit selector bitmaps per output row, 8-byte aligned |
| `ws` | read only | FP32 | `[E, 1024, 8]` | Block scales, 8 per output row |
| `hot_tiles` | read only | U32 | `[max_hot_tiles, 4]` | Four `u32` per hot tile: `[0]` expert, `[1]` first sorted position `p0`, `[2]` pair count, `[3]` unused (not read) |
| `hot_meta` | read only | U32 | `[2]` | `[0] = num_hot`, `[1] = num_ht` (number of hot tiles present) |
| `sorted_pair` | read only | U32 | `[M * 8]` | Pair id per sorted position; token row is `sorted_pair[p0 + r] / 8` |
| `y` | write only | BF16 | `[M * 8, 1024]` | Row-contiguous, 16-byte aligned. Writes rows `p0 .. p0 + cnt - 1` of each hot tile |

`hybridMaxHotTiles(total_pairs)` (`moe_route_gate.zig`) returns `max(1, min(256, total_pairs / 4) + (total_pairs >> 6))`; at `total_pairs = 4088` that is `1022 + 63 = 1085`. The graph has no scalar operands and no params binding (`assertZeroParams`).

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | A source loader of BF16 for this map core; the core does not call the loader | Node declarations in `groups/nax_int8/src/graphs.zig` (`node_h4_hot_s1_loader`) |
| `store` | A hook with `apply(v, ctx)`; the core does not call it | Same file (`node_h4_hot_s1_store`) |

`MAP_SLOTS_H4_GROUPED_S1` gives the slot contracts: `in` and `store` are BF16 to BF16 at row-segment granularity with the tile `m = 1, n = 1024, k = 2048` (`TILES_H4_GROUPED_S1`). `build.zig` passes every `.qkh.hpp` file under `groups/` to the generator.

## Dispatch

- Grid: `(16, max_hot_tiles, 1)` threadgroups (`S1_HOT_N_TILES = 1024 / 64`). Threadgroup: `(128, 1, 1)` (`HOT_TG_THREADS`), four simdgroups.
- Threadgroup memory: 16384 bytes (`H4_HOT_WS_SMEM_BYTES`, `smem_bytes()` returns 16384), a union: `comp { w_tg[64 * 64] bfloat; x_tg[64 * 64] bfloat; }` (8192 + 8192 bytes), `s_tok[64]` (prologue only) or `ot[16][68]` float (epilogue only).
- Threadgroup ids: `n_tile = tgid.x`, `ht_idx = tgid.y`. If `ht_idx >= hot_meta[1]` return. For the tile: expert `ex = hot_tiles[ht_idx * 4]`, `p0 = ... + 1`, `cnt = ... + 2`. If `cnt <= 0` return. `n0 = n_tile * 64`. The 16-row M steps are `n_msteps = ceil(cnt / 16)`, up to four (accumulators `cT0..cT3`, covering up to 64 rows).
- Prologue: `s_tok[0..63]` holds `sorted_pair[p0 + min(tid, cnt - 1)] / 8` for token rows, then a barrier and the four M-step token rows are read into registers.
- Main loop over 32 slices `sl = 0..31` (`K / BK = 2048 / 64`): `g = sl >> 2` is the 256-value group and `hk = sl & 3` the quarter within it. Each of 128 threads decodes 32 weights: two threads per output row (`r_w = tid >> 1`, `h_w = tid & 1`), each reading one `uint4` pack, selecting a 4-bit selector from the 8-bit `ms` byte of its 32-value half, and writing four `uint4` outputs with `decode8_bf16_u4` into `smem.comp.w_tg`. Threads copy the BF16 activation rows for the M steps (`x_tg`). After a barrier, `matmul2d` with `execution_simdgroups<4>` runs: `op_m` (`multiply`) when `hk == 0`, `op_a` (`multiply_accumulate`) otherwise, once per M step and accumulator `cT0..cT3`.
- Scale fold: when `hk == 3` (end of each 256-value group), for each held accumulator element `acc[i] = cT[i] * WS` for `g == 0`, and `metal::fma(cT[i], WS, acc[i])` for later groups. `WS[ws_tile_base + g + n_c * 8]`.
- Epilogue: per M step, `ot` is filled from the accumulator under a barrier and written with `bfloat` as one `uint4` of 8 BF16 values per thread to `y_out + (p0 + row) * 1024 + n0 + c0` for `row < cnt`.
- Defines from the build: `TNX_H4_DECODE_S1_K`, `TNX_H4_DECODE_S1_N`, `TNX_H4_DECODE_S1_TOPK`, emitted from `graphs.H4_DECODE_S1_*`; MPP blocks are included by `turbonax-fusion-gen` when the unit names `mpp::tensor_ops`.
- Chips: Metal 4.0 with matrix units (NAX) only (`__METAL_VERSION__ >= 400`).
- Zig dispatcher: `encodeHint4lMoeHotS1` and `encodeHint4lMoeHotS1WithPso` in `groups/nax_int8/src/hint4l_moe_hybrid.zig` (re-exported as `nax_int8.encodeHint4lMoeHotS1`). It validates `HINT4L_HOT_S1_CONTRACT`, refuses a PSO whose `kernel_id` is not `HOT_S1_BUNDLE` (`UnvalidatedDispatch`), refuses SIMD width other than 32 and fewer than 128 threads per threadgroup (`OccupancyFloorFailed`).

## Exactness

- Math mode: the graph `nax_int8_hint4l_moe_hot_s1_ws_bf16` is not a served v2 row; `resolveGraphMathMode` defaults it to `.mlx_safe`. The v1 served row `hint4l_moe_hot_s1_ws_bf16` in the dispatch table is `.mlx_safe`.
- The header states 0-ULP equivalence with v1 `hint4l_moe_hot_s1_ws_bf16` (`src/hint4l/moe.metal:8332-8575`, `HINT4_MOE_MODE == 24`): `HINT4_LUT_G16_BF16`, `K = 2048`, `N = 1024`, `K_TOP = 8`.
- Accumulation: the weights are decoded to BF16, so each `matmul2d` multiplies BF16 × BF16 and accumulates into a float cooperative tensor per `BK = 64` slice; per 256-value group the result is multiplied by `ws` and folded in group order with `fma` from group 1 up.
- Output: `bfloat(...)` per element; the header lists 4 float[8] stack arrays and the all-shader AIR lint in `tools/turbonax_air_check.zig` allows 4 allocas, each pinned as `[8 x float]` (`acc0..acc3`).
- No dummy `SYNC` buffer: the header states that its disjoint output rows make a concurrent dispatch with the cold stage-1 safe after a caller `memoryBarrierBuffers()`.

## Tests

- `gpu-hint4l-moe-hybrid-parity: 0-ULP + f64 oracle + 4 GPU mutants across M=17..511` and `gpu-hint4l-moe-hybrid-abba: 0-ULP + A/B/B/A timing across M=17..511` in `tests/gpu_hint4l_moe_hybrid_gate.zig`. It compares the hot S1 graph bit for bit with verbatim v1 `hint4l_moe_hot_s1_ws_bf16` (`MODE 24`) and kills mutant `hot_s1_ws_half` (halves the block scale on the first fold).
- `nax_int8/hint4l_moe_hybrid: Cold/Hot S1 & S2 contracts, boundaries, alignment, and aliasing` in `groups/nax_int8/src/hint4l_moe_hybrid.zig`.
- The all-shader AIR lint in `tools/turbonax_air_check.zig` compiles and checks `nax_int8_hint4l_moe_hot_s1_ws_bf16`.

## Limits

- `M` must be 17 to 511 (`HYBRID_MIN_M`, `HYBRID_MAX_M`). M below 17 goes to the decode or grouped forms.
- `E` must be exactly 256 (`HINT4L_HYBRID_DOMAIN`), pinned to match `hybridMaxHotTiles`.
- `hot_tiles` must be `[max_hot_tiles, 4]` with `max_hot_tiles = hybridMaxHotTiles(8 * M)`; `hot_meta` is `[2]`. `y` must have total pairs = `8 * M`.
- Byte offsets: `x_rot`, `w`, `hot_tiles` and `y` 16-byte aligned; `ms` 8-byte aligned.
- The core assumes `cnt` up to 64 per hot tile (`s_tok[64]` and the four M-step accumulators cover rows `0..63`); the dispatcher does not check `hot_tiles[2] <= 64`.
- The core only writes the rows of its hot tiles; the cold graph writes the remaining rows. Both must run on the same `y`.
- Metal with matrix units (NAX) only.
