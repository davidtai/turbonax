# hint4l_moe_hot_s2_ws_bf16_core

`Hint4lMoeHotS2WsBf16Core` computes the HINT4L-G16 expert stage-2 down projection for the hottest experts of a hybrid decode batch (M = 17 to 511). Each hot expert holds at least `T_HOT = 4` routed pairs. The core uses the BF16 matrix units (`matmul2d`, MPP): it double-buffers decoded 4-bit weights in threadgroup memory, reads the sorted activations straight from global memory, multiplies each row by its routing score in the epilogue, and writes the disjoint sorted rows `[0, exp_off[num_hot])` of `y`. It is the v2 form of v1 `hint4l_moe_hot_s2_ws_bf16` (`HINT4_MOE_MODE == 25`) and is a KGDAG map core. The same file holds its loader, store and MPP helpers.

## Graph

This is the graph `nax_int8_hint4l_moe_hot_s2_ws_bf16` from `groups/nax_int8/src/graphs.zig`.

```mermaid
flowchart LR
  subgraph G["graph nax_int8_hint4l_moe_hot_s2_ws_bf16"]
    inb["act_rot [M*8, 512] BF16 (sorted rows), w [E, 2048, 256] U8,<br/>ms [E, 2048, 2] U64, ws [E, 2048, 2] FP32"]
    lk["hot_tiles [max_hot_tiles, 4] U32, hot_meta [2] U32,<br/>sorted_pair [M*8] U32, scores [M*8] BF16"]
    in["in slot<br/>Hint4lHotS2Bf16Loader"]
    core["Hint4lMoeHotS2WsBf16Core<br/>map core, 4 simdgroups, 16384 B SMEM"]
    st["store slot<br/>Hint4lHotS2Bf16Store"]
    y["y<br/>BF16 [M*8, 2048] (disjoint rows)"]
    inb --> in --> core
    lk --> core
    core --> st --> y
  end
```

The core reads every buffer directly through the generated `Bindings`; the hooks are compile-time carriers:

- `Hint4lHotS2Bf16Loader` (node `nax_int8_h4_hot_s2_loader`) fills `in`. Its `apply(ctx)` reads `act_rot` and is not called by this core. The core builds a `tensor` over `act_rot + p0 * 512` itself.
- `Hint4lHotS2Bf16Store` (node `nax_int8_h4_hot_s2_store`) fills `store`. Its `apply(v, ctx)` writes `y` and is not called by this core; the core stores through `y_out`.
- The table is the private `constant bfloat TNX_H4_HOT_S2_LUT_G16_BF16[256]`, not `hint4l_lut_g16.qkh.hpp`.

## Inputs and outputs

From `Hint4lHotS2Spec` and `HINT4L_HOT_S2_CONTRACT` in `groups/nax_int8/src/hint4l_moe_hybrid.zig`. M is the token count (17 to 511), E must be 256, `total_pairs = 8 * M`, `max_hot_tiles = hybridMaxHotTiles(total_pairs)`.

| Buffer | Role | Type | Shape | Layout |
|---|---|---|---|---|
| `act_rot` | read only | BF16 | `[M * 8, 512]` | Row-contiguous, 16-byte aligned offset. Row `p0 + r` is the activation of sorted position `p0 + r` |
| `w` | read only | U8 | `[E, 2048, 256]` | Row-contiguous packed 4-bit HINT4L-G16 (512 nibbles per row), 16-byte aligned |
| `ms` | read only | U64 | `[E, 2048, 2]` | Two 64-bit selector bitmaps per output row, 8-byte aligned |
| `ws` | read only | FP32 | `[E, 2048, 2]` | Block scales, 2 per output row |
| `hot_tiles` | read only | U32 | `[max_hot_tiles, 4]` | `[0]` expert, `[1]` first sorted position `p0`, `[2]` pair count, `[3]` not read |
| `hot_meta` | read only | U32 | `[2]` | `[0] = num_hot`, `[1] = num_ht` |
| `sorted_pair` | read only | U32 | `[M * 8]` | Pair id per sorted position; `scores[sorted_pair[p0 + row]]` is the routing score |
| `scores` | read only | BF16 | `[M * 8]` or `[M, 8]` | `scores[pair_id]`, the same layout the grouped stage-2 accepts |
| `y` | write only | BF16 | `[M * 8, 2048]` | Row-contiguous, 16-byte aligned. Writes rows `p0 .. p0 + cnt - 1` of each hot tile |

The graph has no scalar operands and no params binding (`assertZeroParams`). `max_hot_tiles = max(1, min(256, total_pairs / 4) + (total_pairs >> 6))` (`hybridMaxHotTiles` in `moe_route_gate.zig`).

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | A source loader of BF16 for this map core; the core does not call the loader | Node declarations in `groups/nax_int8/src/graphs.zig` (`node_h4_hot_s2_loader`) |
| `store` | A hook with `apply(v, ctx)`; the core does not call it | Same file (`node_h4_hot_s2_store`) |

`MAP_SLOTS_H4_GROUPED_S2` gives the slot contracts: `in` and `store` are BF16 to BF16 at row-segment granularity with the tile `m = 1, n = 2048, k = 512` (`TILES_H4_GROUPED_S2`). `build.zig` passes every `.qkh.hpp` file under `groups/` to the generator.

## Dispatch

- Grid: `(32, max_hot_tiles, 1)` threadgroups (`S2_HOT_N_TILES = 2048 / 64`). Threadgroup: `(128, 1, 1)` (`HOT_TG_THREADS`), four simdgroups.
- Threadgroup memory: 16384 bytes (`H4_HOT_WS_SMEM_BYTES`, `smem_bytes()` returns 16384). In the main loop it is `w_tg[2][64 * 64]` BF16 (double buffer, 8192 bytes each). In the epilogue it is `epi { ot[16][68] float; s_sc[64] float; }` (4352 + 256 bytes, inside the same 16384 bytes).
- Threadgroup ids: `n_tile = tgid.x`, `ht_idx = tgid.y`. If `ht_idx >= hot_meta[1]` return. Tile: `ex = hot_tiles[ht_idx * 4]`, `p0 = ... + 1`, `cnt = ... + 2`. If `cnt <= 0` return. `n0 = n_tile * 64`. 16-row M steps `n_msteps = ceil(cnt / 16)`, up to four (`cT0..cT3`, up to 64 rows).
- Weight decode: 128 threads; `r_w = tid >> 1` is an output row within the 64-row tile and `h_w = tid & 1` a 32-value half of a 64-value slice. Each thread reads one `uint4` pack, selects a 4-bit selector per 16 values from the 8-bit `ms` byte (`m64_0` covers the two `g = 0` blocks and `m64_1` the two `g = 1` blocks; `chunk32 = (hk << 1) | h_w` indexes the byte within the block), and writes four `uint4` with `decode8_bf16_u4` into `w_tg[cur]`.
- Pipeline over `sl = 0..7` (`K / BK = 512 / 64`): `g = sl >> 2` (0 or 1), `hk = sl & 3`. The prologue unpacks slice 0. Each iteration runs `op_m` (`multiply`) for `hk == 0` and `op_a` (`multiply_accumulate`) otherwise, for each M step, then unpacks slice `sl + 1` into the other buffer, then at `hk == 3` folds `WS[ws_tile_base + g + n_c * 2]`: `acc = cT * ws` for `g == 0`, `metal::fma(cT, ws, acc)` for `g == 1`. One `threadgroup_barrier(mem_threadgroup)` per slice.
- Epilogue: threads below `cnt` load `s_sc[tid] = float(scores[sorted_pair[p0 + tid]])`. Per M step, `ot` receives the accumulator under a barrier; then each thread takes row `lr = tid >> 3`, columns `c0 = (tid & 7) * 8`, multiplies the 8 values by `s_sc[row]`, rounds to BF16 and writes one `uint4` to `y_out + (p0 + row) * 2048 + n0 + c0`.
- Defines from the build: `TNX_H4_DECODE_S2_INTER`, `TNX_H4_DECODE_S2_K_OUT`, emitted from `graphs.H4_DECODE_S2_*`; MPP blocks are included when the unit names `mpp::tensor_ops`.
- Chips: Metal 4.0 with matrix units (NAX) only (`__METAL_VERSION__ >= 400`).
- Zig dispatcher: `encodeHint4lMoeHotS2` and `encodeHint4lMoeHotS2WithPso` in `groups/nax_int8/src/hint4l_moe_hybrid.zig` (re-exported as `nax_int8.encodeHint4lMoeHotS2`). It validates `HINT4L_HOT_S2_CONTRACT`, refuses a PSO whose `kernel_id` is not `HOT_S2_BUNDLE` (`UnvalidatedDispatch`), refuses SIMD width other than 32 and fewer than 128 threads per threadgroup (`OccupancyFloorFailed`).

## Exactness

- Math mode: the graph `nax_int8_hint4l_moe_hot_s2_ws_bf16` is not a served v2 row; `resolveGraphMathMode` defaults it to `.mlx_safe`. The v1 served row `hint4l_moe_hot_s2_ws_bf16` is `.mlx_safe`.
- The header states 0-ULP equivalence with v1 `hint4l_moe_hot_s2_ws_bf16` (`src/hint4l/moe.metal:8577-8835`, `HINT4_MOE_MODE == 25`): `DIRECT_X`, `w_tg[2]`, `K = 512`, `N = 2048`, `GROUP_SIZE = 16`.
- Accumulation: BF16 × BF16 products from the decoded weights accumulate in float per `BK = 64` slice; the score multiplies the finished projection once: `bfloat(src * sc)` with `sc = float(scores[sorted_pair[p0 + row]])`.
- Output rounding: `bfloat(...)`; the header lists 4 float[8] stack arrays and the all-shader AIR lint in `tools/turbonax_air_check.zig` allows 4 allocas pinned as `[8 x float]` (`acc0..acc3`).
- No dummy `SYNC` buffer: the core states that its disjoint output rows make a concurrent dispatch with the cold stage-2 safe after a caller `memoryBarrierBuffers()`.

## Tests

- `gpu-hint4l-moe-hybrid-parity: 0-ULP + f64 oracle + 4 GPU mutants across M=17..511` and `gpu-hint4l-moe-hybrid-abba: 0-ULP + A/B/B/A timing across M=17..511` in `tests/gpu_hint4l_moe_hybrid_gate.zig`. It compares the hot S2 graph bit for bit with verbatim v1 `hint4l_moe_hot_s2_ws_bf16` (`MODE 25`) and kills mutant `hot_s2_score_half` (halves the routing score in the epilogue).
- `nax_int8/hint4l_moe_hybrid: Cold/Hot S1 & S2 contracts, boundaries, alignment, and aliasing` in `groups/nax_int8/src/hint4l_moe_hybrid.zig`.
- The all-shader AIR lint in `tools/turbonax_air_check.zig` compiles and checks `nax_int8_hint4l_moe_hot_s2_ws_bf16`.

## Limits

- `M` must be 17 to 511, derived as `act_rot.shape[0] / 8`. A pair count not divisible by 8, M below 17 or above 511 is refused.
- `E` must be exactly 256 (`HINT4L_HYBRID_DOMAIN`). `INTER = 512`, `K_OUT = 2048` and top-K = 8 are fixed.
- `hot_tiles` must be `[max_hot_tiles, 4]` with `max_hot_tiles = hybridMaxHotTiles(8 * M)`; `hot_meta` is `[2]`; `scores` may be rank 1 or rank 2.
- Byte offsets: `act_rot`, `w`, `hot_tiles` and `y` 16-byte aligned; `ms` 8-byte aligned.
- The core assumes `cnt` up to 64 per hot tile (`s_sc[64]` and four M steps); the dispatcher does not check `hot_tiles[2] <= 64`.
- The core only writes the rows of its hot tiles; the cold graph writes the remaining rows. Both must read the same sorted `act_rot`. The caller must place `enc.memoryBarrierBuffers()` after the stage-1 kernels and `encodeSwigluRot` before this dispatch.
- Metal with matrix units (NAX) only.
