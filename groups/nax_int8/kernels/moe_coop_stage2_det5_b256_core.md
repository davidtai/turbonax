# moe_coop_stage2_det5_b256_core

`MoeCoopStage2Det5B256Core` computes the prefill HINT8 MoE expert down projection (stage 2) over sorted expert tiles, with deterministic fixed-point accumulation (DET5) and row checking. Each threadgroup takes a tile of up to 64 routed pairs of one expert (one slice per pass) and one 128-column block of the 2048-wide output, multiplies the INT8 stage-1 activations by the expert's INT8 down-weight tile on the matrix units, folds the activation and weight block scales, multiplies by the routing score, and adds the result into the token's INT32 accumulator row `y [M, 2048]` with relaxed atomics. It is the v2 form of v1 `hint8_moe_coop_stage2_det_i32_det5_rc_b256` (`FUSED_MOE_MODE == 2`, `DET_I32_MODE == 5`, `DET5_ROWCHECK == 1`) at two tile heights: `L187` (`BM_T = 32`, `BM_IN = 64`, `SUB_N = 2`) and `L213` (`BM_T = 64`, `BM_IN = 64`, `SUB_N = 1`), plus an inline 4-bit HINT4L-G16 weight form. It is a KGDAG map core. The same file holds the loaders, the weight and policy hooks, the atomic store and the inline-unpack hook.

## Graph

This is the graph `nax_int8_moe_coop_stage2_det5_rc_b256_bm64` from `groups/nax_int8/src/graphs.zig` (`makeCoopS2Graph`). The `bm32`, `hint4l_bm32` and `hint4l_bm64` graphs fill the same slots with other loader and policy hooks.

```mermaid
flowchart LR
  subgraph G["graph nax_int8_moe_coop_stage2_det5_rc_b256_bm64"]
    inb["act_q [total_pairs, 512] INT8, w_dn [E, 2048, 512] INT8,<br/>act_s [2, total_pairs] FP32, ws_dn [E, 2048, 2] FP32"]
    lk["tiles [max_tiles, 4] U32, tcount [1] U32,<br/>order [total_pairs] U32, scores [total_pairs] BF16"]
    in["in slot<br/>MoeCoopStage2Det5Loader"]
    epi["in epilogue<br/>Stage2Bm64PolicyHook<br/>(BM = 64, SUB_N = 1, weight_t = Stage2Int8WeightHook)"]
    core["MoeCoopStage2Det5B256Core<br/>map core, 8 simdgroups, 17024 B SMEM"]
    st["store slot<br/>MoeCoopStage2Det5Store<br/>(y_atomic_ptr, det5_atomic_scatter)"]
    y["y [M, 2048] INT32<br/>ovf_idx, ovf_val, ovf_cnt"]
    inb --> in --> core
    lk --> core
    in -.-> epi -.-> core
    core --> st --> y
  end
```

The core reads every buffer directly through the generated `Bindings`. The slots carry compile-time parts:

- Loaders fill `in` (role `hook_prologue`, with the policy hook as epilogue):
  - `MoeCoopStage2Det5Loader` (nodes `nax_int8_coop_s2_bm32_loader`, `nax_int8_coop_s2_bm64_loader`) for the two int8-weight graphs. Constants: `kKIn = 512`, `kNOut = 2048`, `kTopK = 8`, `kBN = 128`, `kNSG = 8`, `kOtRows = 32`, `kFG = 256`; `is_direct_tensor = true`.
  - `MoeCoopStage2Det5Hint4lLoader` (nodes `nax_int8_coop_s2_bm32_hint4l_loader`, `nax_int8_coop_s2_bm64_hint4l_loader`) for the inline 4-bit graphs; same constants; `is_direct_tensor = false`, `uses_tgp_staging = true`.
- Policy hooks are the `in` epilogue. The core unwraps them with `qs_coop_s2_unwrap_in` into a `bm_t` policy and its `weight_t`:
  - `Stage2Bm32PolicyHook` (node `nax_int8_coop_s2_bm32_hook`): `kBM = 32`, `kBMIn = 64`, `kSubN = 2`, `weight_t = Stage2Int8WeightHook`.
  - `Stage2Bm64PolicyHook` (node `nax_int8_coop_s2_bm64_hook`): `kBM = 64`, `kSubN = 1`, `weight_t = Stage2Int8WeightHook`.
  - `Stage2Bm32Hint4lPolicyHook` and `Stage2Bm64Hint4lPolicyHook` (nodes `nax_int8_coop_s2_bm32_hint4l_hook`, `nax_int8_coop_s2_bm64_hint4l_hook`): same `kBM` and `kSubN`, `weight_t = Stage2Hint4lWeightHook`.
- `Stage2Int8WeightHook`: `uses_tgp_b = false`, `kBK = TNX_COOP_S2_FG = 256`; the matrix unit reads `w_dn` directly from device memory.
- `Stage2Hint4lWeightHook`: `uses_tgp_b = true`, `kBK = 128`; `unpack_tile` calls `tnx_hint4l_g16_unpack_chunk16` from `hint4l_lut_g16.qkh.hpp` four times (rows `r_local`, `+32`, `+64`, `+96`) and writes the decoded INT8 bytes into the threadgroup tile `wb`.
- `MoeCoopStage2Det5Store` (node `nax_int8_coop_s2_det5_store`) fills `store`. `y_atomic_ptr(b)` returns `b.qs__op_y` as `device metal::atomic_int*`; `det5_atomic_scatter(b, y_ptr, fv, hover)` adds one value (and logs an overflow when needed). The core calls both.

## Inputs and outputs

From `CoopStage2Det5Spec` and `COOP_STAGE2_DET5_CONTRACT` in `groups/nax_int8/src/moe_coop_b256.zig`. M is the token count, E the expert count, `total_pairs = M * 8`. `tiles` rows hold `[row_start, ex, tile_rows, unused]`; `tcount[0]` is the number of tiles. For `SUB_N = 2` the grid launches two threadgroups per tile, each owning 32 of the tile's 64 rows (`sub_off = (tile_raw % SUB_N) * BM`).

| Buffer | Graphs | Role | Type | Shape | Layout |
|---|---|---|---|---|---|
| `act_q` | all | read only | INT8 | `[total_pairs, 512]` | Row-contiguous stage-1 output (sorted positions), 16-byte aligned |
| `w_dn` | int8 | read only | INT8 | `[E, 2048, 512]` | Row-contiguous, 16-byte aligned |
| `w_dn_pack` | hint4l | read only | U8 | `[E, 2048, 256]` | Packed 4-bit HINT4L-G16, 16-byte aligned |
| `ms_dn` | hint4l | read only | U64 | `[E, 2048, 2]` | Two 64-bit selector bitmaps per output row, 8-byte aligned |
| `act_s` | all | read only | FP32 | `[2, total_pairs]` | Block-major: `act_s[g, sorted_row]` for `g = 0, 1` |
| `ws_dn` | all | read only | FP32 | `[E, 2048, 2]` | Weight block scales per output row; read as `float2`, 8-byte aligned |
| `tiles` | all | read only | U32 | `[max_tiles, 4]` | Tile descriptors, 16-byte aligned (`uint4` load) |
| `tcount` | all | read only | U32 | `[1]` | Number of tiles, `constant` address space |
| `order` | all | read only | U32 | `[total_pairs]` | Original pair id for each sorted row: `tok = order[row] / 8`, score `scores[order[row]]` |
| `scores` | all | read only | BF16 | `[total_pairs]` | Routing score per pair id |
| `y` | all | read-write | INT32 | `[M, 2048]` | Row-contiguous atomic fixed-point accumulator in Q31.22 (`2^22`); must be pre-zeroed |
| `ovf_idx` | all | read-write | U32 | `[262144]` | Overflow log: flat index in `y`; pre-zeroed |
| `ovf_val` | all | read-write | INT32 | `[262144]` | Overflow log: high part; pre-zeroed |
| `ovf_cnt` | all | read-write | U32 | `[1]` | Overflow count; bit 31 is a NaN flag; pre-zeroed |

Scalar parameters: one `u32` `total_pairs` (`MoeGroupSmallMParams` in `graphs.zig`, read in the core as `p.qs__op_total_pairs`; `m_rows = total_pairs / 8` in the core). Buffer slots come from the graph ABI with `bufSlot`.

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | A loader with constants `kKIn`, `kNOut`, `kTopK`, `kBN`, `kNSG`, `kOtRows`, `kFG` | Node declarations in `groups/nax_int8/src/graphs.zig` (`makeCoopS2Loader`, `makeCoopS2Hint4lLoader`) |
| `in` epilogue | A policy with `kBM`, `kBMIn`, `kSubN` and `typedef weight_t`; the weight hook provides `uses_tgp_b`, `kBK`, and for threadgroup staging `unpack_tile` | Same file |
| `store` | A store with `y_atomic_ptr(b)` and `det5_atomic_scatter(b, y_ptr, fv, hover)` | Same file (`node_coop_s2_store`) |

`MAP_SLOTS_COOP_S2` in `src/graphs.zig` gives the slot contracts: `in` INT8 to INT8 and `store` INT32 to INT32 at row-segment granularity with tiles `m = 32` and `m = 64`, `n = 128`, `k = 256` (`TILES_COOP_S2`). `smem_bytes()` picks the budget from the weight hook: `16768` bytes (`BM = 32`) or `17024` bytes (`BM = 64`) for int8 weights; `17920` or `18432` bytes for hint4l weights. The source unit list is `v2_kernel_units` in `build.zig`.

## Dispatch

- Grid: `(max_tiles * SUB_N, 16, 1)` threadgroups (`S2_N_BLOCKS = 2048 / 128`). Threadgroup: `(256, 1, 1)` (`S2_NT = S2_NSG * 32`). `tgid.x` is the tile (and sub-tile), `tgid.y` the 128-column block `n_blk`.
- Early exits: `n_blk * 128 >= 2048`, `tile_raw >= tcount[0] * SUB_N`, or `tile_rows <= 0` returns. `tile_rows = min(BM, tiles[tile].z + tiles[tile].w - sub_off)`.
- Threadgroup memory (int8): `OT_BYTES = 32 * 129 * 4 = 16512` bytes for `ot`, plus `BM * 8` bytes for `tok_t` (`BM` INT32) and `wt_t` (`BM` FP32) at offset `16512`; total 16768 bytes (`BM = 32`) or 17024 bytes (`BM = 64`).
- Threadgroup memory (hint4l): phase 1 uses `xs_t` and `ws_t` (`(BM + 128) * 2 * 4` bytes) plus the weight tile `wb` (`128 * 128` INT8 = 16384 bytes); phase 2 reuses the same bytes for `ot`; total 17920 bytes (`BM = 32`) or 18432 bytes (`BM = 64`).
- Prologue per threadgroup: load `xs_t` (scales of the tile's rows, clamped to the last valid row for padding rows), `tok_t[tid] = order[row_start + tid] / 8` and `wt_t[tid] = float(scores[orig_pair])` for `tid < tile_rows`, and `ws_t` for the 128 columns (`ws_dn` as `float2`: `[g = 0, g = 1]`).
- Int8 weight path: `matmul2d` with descriptor `(BM, 128, 256, multiply)`, `execution_simdgroups<8>`. `op_m.run(sa0, sb0, cT)` and `op_m.run(sa1, sb1, cT1)` run the two 256-value groups (`KG = 2`): `acc = float(cT) * (xs_t[0] * ws_t[0])`, then `acc = fma(float(cT1), xs_t[1] * ws_t[1], acc)`. `cT` and `cT1` are `int` cooperative tensors.
- Hint4l weight path: each 256-value group is split into two 128-value `matmul2d` runs on the threadgroup tile `wb` (`op_m` for `hk = 0`, `op_ma` `multiply_accumulate` for `hk = 1`) so `cT` alone holds the exact int32 group sum; `unpack_tile` is called before each run and separated by barriers. Then the same fold: `acc = float(cT) * (xs * ws)` for group 0 and `metal::fma(float(cT), xs * ws, acc)` for group 1.
- Scatter: the accumulator is written to `ot` in passes of 32 rows (`OT_ROWS = 32`) with barriers. Each simdgroup owns `ROWS_PER_SG = 4` rows of the pass; lane `lane` takes columns `lane + 0, +32, +64, +96` (four columns), multiplies each by `wt_t[row]` and adds it into `y[tok, n0 + column]` as a Q31.22 atomic: `atomic_fetch_add(y_ptr, int(rint(v * 4194304.0f)), relaxed)`.
  - Fast path: if none of the four values has `|v| >= 32` (`!simd_any(any_ovf)`) and not `hover`, the four plain atomic adds run.
  - Overflow path: `det5_atomic_scatter` adds the clamped low part `lo = rint((fc - hi * 32) * 2^22)` with `hi = trunc(fc / 32)` and logs `(index, hi)` at the position returned by `atomic_fetch_add(ovf_cnt, 1)` while the position is below `262144`. A NaN or `hover` value sets bit 31 of `ovf_cnt` with `atomic_fetch_or`.
  - `hover` (a held element whose capacity exceeds `CAP`) writes NaN (`TNX_NAN`) to `ot`.
- Defines from the build: `TNX_SUPPORTED_INTER`, `TNX_SUPPORTED_K_OUT`, `TNX_SUPPORTED_TOPK`, `TNX_COOP_S2_BM_IN`, `TNX_COOP_S2_BN`, `TNX_COOP_S2_NSG`, `TNX_COOP_S2_OT_ROWS`, `TNX_COOP_S2_FG`, `TNX_COOP_S2_MAX_OVF`, emitted from `graphs.COOP_S2_*`.
- Chips: Metal 4.0 with matrix units (NAX) and atomics (`metal_atomic`).
- Zig dispatchers: `encodeMoeCoopStage2Det5B256` and `encodeMoeCoopStage2Det5Hint4lB256` (each with a `WithPso` form) in `groups/nax_int8/src/moe_coop_b256.zig`. `spec.variant` is `.bm32` or `.bm64`; the dispatcher validates `COOP_STAGE2_DET5_CONTRACT` or `COOP_STAGE2_DET5_HINT4L_CONTRACT` with that variant, picks the matching bundle, and launches. Both refuse fewer than 256 threads per threadgroup (`InvalidShape` for int8, `OccupancyFloorFailed` for hint4l, which also checks `kernel_id` and SIMD width).

## Exactness

- Math mode: the four graphs are unserved helper graphs; `resolveGraphMathMode` defaults them to `.mlx_safe`. The served v2 rows `nax_int8_moe_coop_stage2_det5_rc_b256_bm32` (`L187`) and `..._bm64` (`L213`) resolve to `.mlx_safe` from the dispatch table.
- The header states 0-ULP equivalence with v1 `src/w8a8/hint8_moe_fused.metal` for `L187` (`BM_T=32, BM_IN=64, SUB_N=2`) and `L213` (`BM_T=64, BM_IN=64, SUB_N=1`) with `K_IN=512, N_OUT=2048, TOPK=8, SC_T=bf16, ORD_T=u32, BN_T=128, NSG_T=8, OT_ROWS_T=32, OT_F16_T=0, TILE_X=1, EXPERT_PERSIST=0, COALESCE_TILES=0, TILE_PAIR_T=1, DIRECT_SCATTER_T=0, N_REP_T=1, COMPACT_SMEM_T=0, KG2_OVERLAP_T=1`. The hint4l path states it matches `unpack(w2) + CoopStage2Det5B256` 0-ULP.
- Determinism (DET5): the per-group matrix result is an exact integer sum; the float fold is `(float)int * (xs * ws)` for group 0 and `fma` for group 1; the score multiplies once: `ot * wt_t[row]`. Integer additions in `y` are exactly commutative and associative. Values with `|v| < 32` are added as `rint(v * 2^22)`; overflows split into `hi = trunc(fc / 32)` and a logged low part. In the `y` layout there is one accumulator per `(token, output column)` in Q31.22; the overflow table is finalized separately (see `moe_det5_finalize_core`).
- Outputs: `y`, `ovf_idx`, `ovf_val` and `ovf_cnt` are written with relaxed atomics. The caller must zero them before the dispatch and place `enc.memoryBarrierBuffers()` after it.
- The header lists one accumulator array `float acc[CAP]` per shader (`CAP = 16` for `BM = 32`, `CAP = 32` for `BM = 64`); the all-shader AIR lint in `tools/turbonax_air_check.zig` allows 1 alloca for each of the four generated shaders, pinned as `[16 x float]` for the `bm32` graphs and `[32 x float]` for the `bm64` graphs.

## Tests

- `gpu-coop-b256-parity: served-dispatch PR10 Coop B256 Stage 1+2 4-row bit-exact + GPU mutants` and `gpu-coop-b256-abba: served-dispatch PR10 Coop B256 Stage 1+2 4-row bit-exact + paired A/B/B/A` in `tests/gpu_served_dispatch_gate.zig`, through `tests/gpu_moe_coop_b256_gate.zig` (the per-row gate against verbatim v1 for `L157`, `L315`, `L187`, `L213` with GPU mutants).
- `gpu-moe-inline-s2-parity: 0-ULP inline 4-bit Coop Stage-2 DET5 (bm32 & bm64) + edge rows + boundaries + 3 GPU mutants` and `gpu-moe-inline-s2-gate: M5 Ultra paired A/B/B/A inline 4-bit Coop Stage-2 DET5 (bm32 + bm64) M in 512..4096 gate` in `tests/gpu_moe_inline_s2_gate.zig`.
- `gpu-moe-inline-crossover-parity: 0-ULP S1 (dual-wb) & S2 (bm64) parity + boundaries + 3 S1 mutants` and `gpu-moe-inline-crossover-gate: M5 Ultra crossover sweep for S1 (dual-wb) & S2 (bm64) across 3402..8192` in `tests/gpu_moe_inline_crossover_gate.zig`.
- `host: Coop Stage-2 DET5 contracts accept min/max bounds for BM32 & BM64 and refuse one-past + alignment` and `host: Coop Stage-2 DET5 HINT4L inline contract accepts min/max bounds for BM32 & BM64 and refuses one-past, alignment, dtype, aliasing` in `groups/nax_int8/src/moe_coop_b256.zig`.
- The all-shader AIR lint in `tools/turbonax_air_check.zig` compiles and checks the four generated shaders.

## Limits

- Int8 graphs: `M` in 1 to 65536, `E` in 1 to 256, `max_tiles` in 1 to 8192. Hint4l graphs: `M` in 512 to 7168 (`STAGE2_HINT4L_MIN_M`, `STAGE2_HINT4L_MAX_M`), `E` 1 to 256, `max_tiles` 1 to 8192.
- `INTER = 512`, `K_OUT = 2048` and top-K = 8 are fixed; the header asserts `FG == 256`, `BN == 128`, `NSG == 8`, `OT_ROWS == 32`, `BM_IN == 64`, `MAX_OVF == 262144`, and for the hint4l path `BK == 128`.
- The tile height in `tiles[tile][2] + tiles[tile][3]` must not exceed `BM_IN = 64` for the `SUB_N` split to cover all rows; the dispatcher does not check the tile contents.
- Alignment: `act_q`, `w_dn`, `w_dn_pack` 16-byte aligned (`mpp_align_bytes`); `ws_dn` 8-byte aligned; `ms_dn` 8-byte aligned; `tiles` 16-byte aligned.
- `y`, `ovf_idx`, `ovf_val`, `ovf_cnt` must be pre-zeroed by the caller; the kernel only adds to them. On overflow beyond `262144` logged entries the counter still increments and bit 31 of `ovf_cnt` is not changed by the plain overflow path; NaN sets bit 31.
- Metal with matrix units (NAX) and device atomics only.
