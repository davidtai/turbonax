# moe_coop_stage1_b256_core

`MoeCoopStage1DirectB256Core` computes the prefill HINT8 MoE expert gate/up projection (stage 1) over sorted expert tiles. Each threadgroup takes one tile of up to 64 routed pairs of one expert and one 64-column block of the 1024-wide gate/up output, gathers the INT8 activation rows the pairs map to, multiplies them by the expert's gate and up weight tiles on the matrix units, folds the activation and weight block scales, applies SwiGLU, and writes BF16 output rows `act_sw [total_pairs, 512]` at sorted positions. It is the v2 form of v1 `hint8_moe_coop_stage1_split_sw_direct_b256` (`FUSED_MOE_MODE == 36`, `L157`, single weight) and its split-weight form (`SPLIT_W = 1, E_HALF = 1`, `L315`), plus the inline 4-bit HINT4L-G16 weight form. It is a KGDAG map core. The same file holds the loaders, the three weight hooks, the store and the inline-unpack helpers.

## Graph

This is the graph `nax_int8_moe_coop_stage1_direct_b256_bf16` from `groups/nax_int8/src/graphs.zig`.

```mermaid
flowchart LR
  subgraph G["graph nax_int8_moe_coop_stage1_direct_b256_bf16"]
    inb["xq [M, 2048] INT8, w_gu [E, 1024, 2048] INT8, xs [8, M] FP32,<br/>ws_gu [E, 1024, 8] FP32, rmap [total_pairs] U32"]
    lk["tiles [max_tiles, 4] U32, tcount [1] U32"]
    in["in slot<br/>MoeCoopStage1Loader"]
    epi["in epilogue<br/>Stage1SingleWeightHook"]
    core["MoeCoopStage1DirectB256Core<br/>map core, 8 simdgroups, 14592 B SMEM"]
    st["store slot<br/>MoeCoopStage1Bf16Store<br/>(act_sw_ptr)"]
    out["act_sw<br/>BF16 [total_pairs, 512]"]
    inb --> in --> core
    lk --> core
    in -.-> epi -.-> core
    core --> st --> out
  end
```

The core reads every buffer directly through the generated `Bindings`. The slots carry compile-time parts:

- Loaders fill `in` (role `hook_prologue`, with the weight hook as epilogue):
  - `MoeCoopStage1Loader` (node `nax_int8_coop_s1_loader`) for the single-weight graph. Its constants are `kK = 2048`, `kInter = 512`, `kBM = 64`, `kBN = 64`, `kNSG = 8`, `kFG = 256`, `kBK = 128`, `is_direct_tensor = true`.
  - `MoeCoopStage1SplitWLoader` (node `nax_int8_coop_s1_splitw_loader`) for the split-weight graph `nax_int8_moe_coop_stage1_direct_b256_splitw_bf16`; same constants.
  - `MoeCoopStage1Hint4lLoader` (node `nax_int8_coop_s1_hint4l_loader`) for the inline 4-bit graph `nax_int8_moe_coop_stage1_direct_b256_hint4l_bf16`; `is_direct_tensor = false`, `uses_tgp_staging = true`.
- Weight hooks are the `in` epilogue. The core unwraps them with `qs_coop_s1_unwrap_in` and calls their static helpers:
  - `Stage1SingleWeightHook` (node `nax_int8_coop_s1_single_w_hook`): `is_split_w = false`, `uses_tgp_b = false`. `weight_base_for_expert(b, p, ex, inter, k)` returns `w_gu + ex * 2 * inter * k`. `weight_type_ptr(b)` returns `w_gu`.
  - `Stage1SplitWeightHook` (node `nax_int8_coop_s1_split_w_hook`): `is_split_w = true`, `uses_tgp_b = false`. `weight_base_for_expert` returns the row in `w_lo` when `ex < e_half` (`p.qs__op_e_half`), else in `w_hi` at `ex - e_half`.
  - `Stage1Hint4lWeightHook` (node `nax_int8_coop_s1_hint4l_hook`): `is_split_w = false`, `uses_tgp_b = true`. Its `unpack_tile` calls `tnx_hint4l_g16_unpack_chunk16` from `hint4l_lut_g16.qkh.hpp` and writes the decoded INT8 bytes into the threadgroup tiles `wb_g` / `wb_u`.
- `MoeCoopStage1Bf16Store` (node `nax_int8_coop_s1_bf16_store`) fills `store`. Its `act_sw_ptr(b)` returns `b.qs__op_act_sw` as `device bfloat*`; the core writes through it.

## Inputs and outputs

From `CoopStage1Spec`, `CoopStage1SplitWSpec`, `CoopStage1Hint4lSpec` and their contracts in `groups/nax_int8/src/moe_coop_b256.zig`. M is the token count, E the expert count, `total_pairs = 8 * M` (`TOPK = 8`). `tiles` has `max_tiles` rows of four `u32`: `row_s0` (first sorted row), `ex` (expert), `tr0` (tile height, at most 64), and an unused fourth.

| Buffer | Graphs | Role | Type | Shape | Layout |
|---|---|---|---|---|---|
| `xq` | all | read only | INT8 | `[M, 2048]` | Row-contiguous, 16-byte aligned offset |
| `w_gu` | single-W | read only | INT8 | `[E, 1024, 2048]` | Row-contiguous; for output column `col` (0 to 511) the gate row is `col` and the up row is `INTER + col` (rows `0..511` gate, `512..1023` up) |
| `w_lo`, `w_hi` | split-W | read only | INT8 | `w_lo [e_half, 1024, 2048]`, `w_hi [E - e_half, 1024, 2048]` | Same layout as `w_gu`, partitioned at `e_half` |
| `w_gu_pack` | hint4l | read only | U8 | `[E, 1024, 1024]` | Packed 4-bit HINT4L-G16, 16-byte aligned |
| `ms_gu` | hint4l | read only | U64 | `[E, 1024, 8]` | Eight 64-bit selector bitmaps per output row |
| `xs` | all | read only | FP32 | `[8, M]` | Block-major activation scales: `xs[g, token]` |
| `ws_gu` | all | read only | FP32 | `[E, 1024, 8]` | Weight block scales per output row; `ws_gu[ex, row, g]` |
| `tiles` | all | read only | U32 | `[max_tiles, 4]` | Tile descriptors, 16-byte aligned (`uint4` load) |
| `tcount` | all | read only | U32 | `[1]` | Number of tiles in use, in the `constant` address space |
| `rmap` | all | read only | U32 | `[total_pairs]` | Token index per sorted row |
| `act_sw` | all | write only | BF16 | `[total_pairs, 512]` | Row-contiguous sorted-position output, 16-byte aligned |

Scalar parameters: the single-W and hint4l graphs take one `u32` `m_rows` (`MoeRotRouterGateParams` in `graphs.zig`, same ABI size as `SumTopkParams`); the split-W graph takes `MoeCoopStage1SplitWParams { m_rows, e_half }`. The hint4l loader does not read the parameter struct. Buffer slots come from the graph ABI with `bufSlot`.

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | A loader with constants `kK`, `kInter`, `kBM`, `kBN`, `kNSG`, `kFG`, `kBK` and the flags `is_direct_tensor`, `uses_tgp_staging` | Node declarations in `groups/nax_int8/src/graphs.zig` |
| `in` epilogue | A weight hook: `uses_tgp_b`, `weight_base_for_expert`, `weight_type_ptr`, and for threadgroup staging `unpack_tile` | Same file |
| `store` | A struct with `act_sw_ptr(b)` | Same file (`node_coop_s1_store`) |

`MAP_SLOTS_COOP_S1` in `src/graphs.zig` gives the slot contracts: `in` is INT8 to INT8 and `store` BF16 to BF16 at row-segment granularity with tiles `m = 64, n = 64, k = 256` (`TILES_COOP_S1`). The weight hook selects the SMEM size through `uses_tgp_b` in `smem_bytes()`: `14592` bytes without threadgroup weight staging, `30976` bytes with it. The source unit list is `v2_kernel_units` in `build.zig`.

## Dispatch

- Grid: `(max_tiles, 8, 1)` threadgroups (`S1_N_TILES = INTER / BN = 512 / 64`). Threadgroup: `(256, 1, 1)` (`S1_NT = S1_NSG * 32`). `tgid.x` is the tile index, `tgid.y` the 64-column output block `nblk`.
- Threadgroup memory (single-W / split-W): 14592 bytes (`COOP_S1_SMEM_BYTES` in `graphs.zig`): `xa` (`64 x 128` INT8 gathered activations, 8192 bytes), `rmap_s` (`64` U32, 256 bytes), `sw0` (`8 x 64` FP32 gate scales, 2048 bytes), `sw1` (`8 x 64` FP32 up scales, 2048 bytes), `sx` (`8 x 64` FP32 activation scales, 2048 bytes).
- Threadgroup memory (hint4l): 30976 bytes (`COOP_S1_HINT4L_SMEM_BYTES`) = the same 14592 bytes plus `wb_g` and `wb_u` (`64 x 128` INT8 each, 16384 bytes).
- Early exits: `tcount[0] == 0`, `nblk >= 8` or `tile_i >= tcount[0]` returns; a tile with `tr0 <= 0` returns.
- Gather: threads 0..63 load `rmap_s[tid] = rmap[row_s0 + min(tid, tr0 - 1)]`; threads load `sw0` and `sw1` for the 64 columns; after a barrier, threads compute `sx` for the tile's tokens and copy `xa` for `BK = 128` in two passes of 128 threads (`ROWS_PER_PASS = 256 / (128 / 16) = 32`, `N_PASSES = 2`).
- Matrix loop: `matmul2d` with `execution_simdgroups<8>`, descriptor `(BM = 64, BN = 64, BK = 128, multiply)`. For each of the 8 groups `b_i = 0..7` (`FG = 256`) and 2 half-steps `hk = 0, 1`: reload `xa` for `k_off = b_i * 256 + hk * 128` (with a barrier before and after the reload), then run `op_m` with the gate weight slice (`tWg`) and with the up weight slice (`tWu`). The cooperative tensor `c0` is an `int` accumulator. Each element is folded: first pass `float(c0) * (sx * sw)`, later passes `metal::fma(float(c0), sx * sw, acc)`.
  - Single-W / split-W: `tWg` and `tWu` slice the expert's `w_gu`/`w_lo`/`w_hi` rows directly (`wg_off = col_base * K`, `wu_off = (INTER + col_base) * K`).
  - Hint4l: before the barrier, threads decode `wb_g` (gate rows) and `wb_u` (up rows) with `unpack_tile` from `w_gu_pack` and `ms_gu`; `op_m` reads the threadgroup tensors `sWg` and `sWu`.
- Epilogue: if `tr0 == 64`, a `bfloat` cooperative tensor receives `siLU(gate) * up` (`gv / (1 + exp(-gv)) * acc_u`) and is stored with `dT.store(tY)` to `act_sw[row_s0.., col_base..]`; otherwise threads write the rows `r_c < tr0` in a loop. `hover` elements get NaN (`TNX_NAN`).
- Defines from the build: `TNX_SUPPORTED_K_OUT`, `TNX_SUPPORTED_INTER`, `TNX_COOP_S1_BM`, `TNX_COOP_S1_BN`, `TNX_COOP_S1_NSG`, `TNX_COOP_S1_FG`, `TNX_COOP_S1_BK`, emitted by `turbonax-fusion-gen` from `graphs.COOP_S1_*`.
- Chips: Metal 4.0 with matrix units (NAX) only.
- Zig dispatchers: `encodeMoeCoopStage1DirectB256`, `encodeMoeCoopStage1DirectB256SplitW` and `encodeMoeCoopStage1Hint4lB256` (each with a `WithPso` form) in `groups/nax_int8/src/moe_coop_b256.zig` (re-exported from `groups/nax_int8/src/root.zig`). They validate `COOP_STAGE1_CONTRACT`, `COOP_STAGE1_SPLITW_CONTRACT` or `COOP_STAGE1_HINT4L_CONTRACT`, bind the graph's buffers and params and launch. The single-W and split-W `WithPso` forms refuse fewer than 256 threads per threadgroup with `error.InvalidShape`. The hint4l `WithPso` form refuses a PSO whose `kernel_id` is not the hint4l bundle (`UnvalidatedDispatch`), refuses SIMD width other than 32 and fewer than 256 threads per threadgroup (`OccupancyFloorFailed`).

## Exactness

- Math mode: the single-W and split-W graphs are served rows and resolve to `.mlx_safe` from the dispatch table; the hint4l graph is unserved and defaults to `.mlx_safe`.
- The header states 0-ULP equivalence with v1 `src/w8a8/hint8_moe_fused.metal` (`FUSED_MOE_MODE == 36`) for `L157` (`hint8_moe_coop_stage1_split_sw_direct_b256`, `OUT_T=bfloat16, K=2048, INTER=512, BM_T=64, BN_T=64, NSG_T=8, TILE_X=1, FAST_SILU=0, PIPE_T=0, M36_OPA=0, M36_OVERLAP_T=0`) and `L315` (`..._splitw`, `SPLIT_W=1, E_HALF=1`). The hint4l path states 0-ULP equivalence with `L157`.
- Accumulation: the matrix unit returns an exact integer sum of products per `BK = 128` slice (`int` cooperative tensor). The float fold is `(int) * (xs[r] * ws[n])` accumulated in ascending `b_i`, `hk` order with `metal::fma` after the first pass. The gate and up accumulators are separate (`acc_g`, `acc_u`).
- SwiGLU: `gv / (1.0f + metal::exp(-gv)) * acc_u` in FP32 (`qs_coop_s1_silu_exact`), then rounded to BF16.
- The header lists 2 float[16] stack arrays (`acc_g`, `acc_u`) for single-W and split-W; the all-shader AIR lint in `tools/turbonax_air_check.zig` allows 2 allocas per generated shader, pinned as `[16 x float]`.

## Tests

- `gpu-coop-b256-parity: served-dispatch PR10 Coop B256 Stage 1+2 4-row bit-exact + GPU mutants` and `gpu-coop-b256-abba: served-dispatch PR10 Coop B256 Stage 1+2 4-row bit-exact + paired A/B/B/A` in `tests/gpu_served_dispatch_gate.zig`, through `tests/gpu_moe_coop_b256_gate.zig` (the per-row gate against verbatim v1 for `L157`, `L315`, `L187` and `L213`, with GPU mutants).
- `gpu-moe-inline-s1-parity: 0-ULP inline 4-bit Coop Stage-1 (f1) M in 512..4096 + boundaries + 2 GPU mutants` and `gpu-moe-inline-s1-gate: M5 Ultra paired A/B/B/A inline 4-bit Coop Stage-1 (f1) M in 512..4096 gate` in `tests/gpu_moe_inline_s1_gate.zig`.
- `gpu-moe-inline-crossover-parity: 0-ULP S1 (dual-wb) & S2 (bm64) parity + boundaries + 3 S1 mutants` and `gpu-moe-inline-crossover-gate: ...` in `tests/gpu_moe_inline_crossover_gate.zig`.
- `host: Coop Stage-1 contracts accept min/max domain bounds and refuse one-past + alignment` and `host: Coop Stage-1 HINT4L inline contract accepts min/max bounds and refuses one-past, alignment, dtype, aliasing` in `groups/nax_int8/src/moe_coop_b256.zig`.
- The all-shader AIR lint in `tools/turbonax_air_check.zig` compiles and checks the three generated shaders.

## Limits

- Single-W and split-W domains: `M` in 1 to 65536, `E` in 1 to 256 (`SUPPORTED_EXPERTS`), `total_pairs = 8 * M`, `max_tiles` in 1 to 8192. The split-W domain requires `E = 2` with `e_half = 1` (`pinned_e_half`).
- Hint4l domain: `M` in 512 to 4608 (`STAGE1_HINT4L_MIN_M`, `STAGE1_HINT4L_MAX_M`, pinned from crossover measurements cited in `graphs.zig`); `total_pairs` in `512 * 8` to `4608 * 8`; `E` 1 to 256; `max_tiles` 1 to 8192.
- K = 2048, INTER = 512 and top-K = 8 are fixed; the header asserts `FG == 256`, `BK == 128`, `BM == 64`, `BN == 64`, `NSG == 8`.
- Alignment: the contracts check `mpp_align_bytes = 16` for `w_gu`, `w_lo`, `w_hi`, `w_gu_pack` and `act_sw`, `xq_align_bytes = 16` for `xq`, and `tiles_align_bytes = 16` for `tiles` (read as `uint4`).
- `rmap` values must be token indices below `M`; the core does not check them. `tiles` rows beyond `tcount[0]` are not read.
- Metal with matrix units (NAX) only.
