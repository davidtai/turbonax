# nax_int8_moe_core

`NaxInt8MoeCore` is a grouped INT8 MoE GEMM on matrix units (`matmul2d`, `BM = 32`, `BN = 64`, `BK = 32`, `NSG = 4`). Each threadgroup takes one expert, one 32-row tile of that expert's rows and one 64-column tile of `N`. It gathers the INT8 activation rows through `token_indices`, stages the expert's weights in threadgroup memory, folds per-256-block activation and weight scales, and hands the FP32 tile to the `store` slot. The file also holds four store hooks: `NaxInt8MoeDetI32ScatterStore` and `NaxInt8MoeDet5ScatterStore` add the weighted tile into a per-token INT32 fixed-point accumulator (DET_I32 modes 2 and 5, see [docs/det-i32.md](../../../docs/det-i32.md)), and `NaxInt8MoeDetI32OvfFlags` and `NaxInt8MoeDet5OvfLog` are chain heads that declare their overflow buffers.

## Graph

All six graphs come from `makeMoeGraph` in `groups/nax_int8/src/generic_graphs.zig`. Example, `nax_int8_moe_i8_b256f_scatter_det_i32` (the Stage-2 graph of qwen4's generic MoE fallback for HINT8 experts):

```mermaid
flowchart LR
  subgraph G["graph nax_int8_moe_i8_b256f_scatter_det_i32"]
    ro["expert_offsets, token_indices"]
    x["x_in INT8 [T, K]"]
    act["act slot<br/>Int8DenseActLoader"]
    w["w_q INT8 [E*N, K]"]
    wl["weight slot<br/>Int8TileWeightLoader"]
    s["x_s, w_s FP32"]
    kf["k_fold slot<br/>B256fScaleFold"]
    core["NaxInt8MoeCore<br/>BM=32, BN=64, FG=256, NSG=4, SG_B=4"]
    st["store slot<br/>NaxInt8MoeDetI32OvfFlags -> NaxInt8MoeDetI32ScatterStore"]
    sc["scatter_indices U32, route_weights FP32"]
    out["y_acc, y_hi INT32 [M, N]<br/>y_ovf, y_row_ovf U32"]
    ro --> core
    x --> act --> core
    w --> wl --> core
    s --> kf --> core
    sc --> st
    core --> st --> out
  end
```

| Graph | `weight` slot | `store` slot |
|---|---|---|
| `nax_int8_moe_i8_b256f_bf16` | `Int8TileWeightLoader` | `NaxStoreBf16` |
| `nax_int8_moe_hint4l_g16_bf16` | `Hint4lG16TgpWeightLoader` | `NaxStoreBf16` |
| `nax_int8_moe_i8_b256f_scatter_det_i32` | `Int8TileWeightLoader` | `NaxInt8MoeDetI32OvfFlags` -> `NaxInt8MoeDetI32ScatterStore` |
| `nax_int8_moe_hint4l_g16_scatter_det_i32` | `Hint4lG16TgpWeightLoader` | same |
| `nax_int8_moe_i8_b256f_scatter_det5` | `Int8TileWeightLoader` | `NaxInt8MoeDet5OvfLog` -> `NaxInt8MoeDet5ScatterStore` |
| `nax_int8_moe_hint4l_g16_scatter_det5` | `Hint4lG16TgpWeightLoader` | same |

All six use `Int8DenseActLoader` in `act` and `B256fScaleFold` in `k_fold`. `qs_i8_moe_unwrap_store` takes the last member of a `QsChain`, so the core calls `store_tile` of the scatter store. The chain heads declare `y_ovf` / `y_row_ovf` or `ovf_idx` / `ovf_cnt` with their own dtypes. On Metal the scatter stores write those buffers; the host `apply` of `NaxInt8MoeDetI32OvfFlags` also writes `y_ovf[0]` and `y_row_ovf[dst >> 5]`.

## Inputs and outputs

| Buffer | Type | Shape | Notes |
|---|---|---|---|
| `expert_offsets` | U32 | `[E + 1]` | CSR row ranges of the expert-sorted rows. |
| `token_indices` | U32 | `[TA]` | Source row of `x_in` for each sorted row. |
| `x_in` | INT8 | `[T, K]` | `T = num_tokens`. Read with `uint4` loads. |
| `x_s` | FP32 | `[K / 256, T]` | Activation scale at `x_s[g * T + token]`. |
| `w_q` (i8 graphs) | INT8 | `[E * N, K]` | Expert `e` owns rows `e * N` to `e * N + N - 1`. |
| `w_packed`, `mscales` (hint4l graphs) | U8, U64 | `[E * N, K / 2]`, `[E * N, K / 256]` | HINT4L G16 codes and group selectors. |
| `w_s` | FP32 | `E * (K / 256) * N` elements | Read as `[E, K / 256, N]`. The contract checks only the element count. qwen4 transposes its `[E, N, nb]` checkpoint scales to this order (`maybeTransposeMoeScalesEnbToEbn`). |
| `y_out` (grouped) | BF16 | `[TA, N]` | One row per sorted row. |
| `scatter_indices`, `route_weights` (scatter) | U32, FP32 | `[TA]` | Destination token and route weight of each sorted row. |
| `y_acc` (scatter) | INT32 | `[M, N]`, `M <= T` | The dispatcher binds its `y_out` argument to this slot. Must be zero before the call. |
| `y_hi`, `y_ovf`, `y_row_ovf` (det_i32) | INT32, U32, U32 | `[M, N]`, `[>= 1]`, `[>= ceil(M / 32)]` | Zero before the call. |
| `ovf_idx`, `ovf_val`, `ovf_cnt` (det5) | U32, INT32, U32 | `[>= 262144]`, `[>= 262144]`, `[>= 1]` | Overflow log; `ovf_cnt` zero before the call. |

Params: `NaxInt8MoeParams { num_experts, num_tokens, total_assignments, n_dim, k_dim }` (`params.HostParamsType` of the core operands). The dispatcher arguments are `MoeRoutingSpec`, `Int8ActSpec`, `WeightSpec`, `MoeEpilogueSpec`, `y_out` and `max_m_tiles_per_expert`.

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `act` | `is_direct_tensor == true`, `uses_tgp_staging == false` (static-asserted); the core reads `x_in` itself | `makeMoeGraph` in `groups/nax_int8/src/generic_graphs.zig` |
| `weight` | `k_quantum == FG` and exactly one of `is_direct_tensor` / `uses_tgp_staging`. Direct: `data_ptr(b)`. Staged: `stage_tgp<BN, BK, BK_PAD, NT>(...)` and `tgp_bk` | Same file (`node_int8_tile_weight_loader`, `node_hint4l_g16_tgp_weight_loader`) |
| `k_fold` | `uses_smem`, `uses_w_scales`, `stage_moe_scales<BM, BN, SG_B, NT>(...)` and `fold_elem(acc, c, sxb, swb, r, n)` | Same file (`node_b256f_scale_fold`) |
| `store` | `store_tile<BM, BN, CAP>(op, a0, b0, acc, rn_pack, hm, all_held, over, b, row_end, N, m0, n0, rows, cols, ks)`, directly or as the last member of a `QsChain` | Same file (`node_nax_store_bf16`, `node_nax_int8_moe_det_i32_ovf_flags`, `node_nax_int8_moe_det5_ovf_log`) |

Slot contracts are `NAX_INT8_SLOT_CONTRACTS`; the store slot accepts FP32 to BF16, FP32, U32 and INT32, and U32 to INT32 pairs. The tile is `{ bm = 32, bn = 64, fg = 256, nsg = 4, sg_b = 4 }` in `makeMoeGraph`.

## Dispatch

- Grid `(ceil(N / 64), max_m_tiles_per_expert, E)`, threadgroup `(32, 4, 1)`. This matches the header comment. A threadgroup returns early when its tile starts past the expert's rows or past `N`.
- Threadgroup memory (`smem_bytes()`): scale staging `SG_B * (BM + BN) * 4 = 1536` bytes plus double-buffered padded A and W tiles `2 * (BM + BN) * (BK + 16) = 9216` bytes (A 3072, W 6144), 10752 bytes in total for both weight loaders (both have a 32-byte K step). The core static-asserts at most 16384.
- Zig dispatcher: `encodeMoe` in `groups/nax_int8/src/generic_dispatch.zig:1026`, which calls `encodeMoeCommon` (`:857`). It picks the graph from the weight format (`i8_b256f` or `hint4l_g16`) and the epilogue (`grouped_bf16`, `det_i32_scatter`, `det5_scatter`); `weighted_scatter_f32` and the other formats return `error.UnsupportedComposition`. `validateMoeDims` checks ranks, dtypes and element counts; `compileAndValidate` refuses a device without NAX and checks 128 threads and at most 16384 bytes of static threadgroup memory.
- Chips: Metal 4.0 with NAX (`dev.info.supportsNax()`); `matmul2d` on INT8 threadgroup tensors with `execution_simdgroups<4>`.

## Callers

Turbonax main 7ce97898: no caller of `generic_dispatch.encodeMoe` in `src/`, `groups/` or `tests/`. Only the host contract tests below use the graphs.

qwen4 e7d3741f, production (`src/routes/forward_dataflow.zig`). Both paths are guarded slow fallbacks, which strict mode refuses on the real 35B model:
- `:4512` (`.grouped_bf16`, Stage 1) and `:4526` (`.det_i32_scatter`, Stage 2) in `encodeMoeM1Impl`, after `guardSlowFallback(.moe_m1_generic, ...)` (`:4458`). `encodeMoeM1Impl` is called at `:3382` (in `encodeMoeM1`, declared at `:3369`, which only tests call) and `:3730` (in `encodeMoeM1Cursor`, declared at `:3716`). `src/shared/drafter_mtp.zig:2024` calls `encodeMoeM1Cursor` for the MTP head.
- `:9192` (`.grouped_bf16`) and `:9216` (`.det_i32_scatter`) in `encodeForwardStepIntoEncoder`, on the generic MoE trunk path after `guardSlowFallback(.moe_trunk_generic, ...)` (`:9167`).

qwen4, only reached from tests: `src/routes/gpu_step.zig:421`, `:437` and `:467` (`.det5_scatter`) in `executeHint8SingleCmdBufStep`, which only `tests/gpu_qwen4_model_parity_test.zig:864` and `:924` call.

qwen4 tests: `tests/gpu_qwen4_model_parity_test.zig:3730` (`.det5_scatter`), `:3760` (`.det_i32_scatter`), `:4382` (`.grouped_bf16`), `:4394` (`.det_i32_scatter`); `tests/gpu_issue51_coverage_test.zig` through `encodeMoeM1`.

The two `*_scatter_det5` graphs have no production caller.

## Exactness

- Math mode: the four scatter graphs are `mlx_safe` (`math_mode` in `GRAPHS` of `generic_graphs.zig`). The two grouped BF16 graphs set no `math_mode`, so they take the `GraphEntry` default `"fast"`.
- Each 256-block runs `FG / BK = 8` steps of `matmul2d`: the first in `mode::multiply`, the rest in `mode::multiply_accumulate`, so the cooperative tensor holds the exact INT32 dot of one block. `B256fScaleFold::fold_elem` then folds `acc = fma(float(c), sx[r] * sw[n], acc)`, the scale product first in FP32, in ascending block order.
- If the cooperative tensor holds more than `CAP = 16` elements per thread (`over`): `NaxStoreBf16` stores the whole tile as qNaN; `NaxInt8MoeDetI32ScatterStore` adds nothing and sets no flag; `NaxInt8MoeDet5ScatterStore` sets bit 31 of `ovf_cnt[0]`.
- `NaxInt8MoeDetI32ScatterStore`: `val = acc * route_weight`. If `|val| < 32` it adds `int(rint(val * 2^22))` to `y_acc` with a relaxed integer atomic. Otherwise it clamps to `[-2^31, 2^31]`, splits `hi = int(trunc(fc / 32))` and `lo = int(rint((fc - 32 * hi) * 2^22))`, adds `lo` to `y_acc` and `hi` to `y_hi`, stores `y_ovf[0] = 1` and sets bit `dst & 31` of `y_row_ovf[dst >> 5]`.
- `NaxInt8MoeDet5ScatterStore`: when no lane of the simdgroup overflows (`simd_any`), all lanes add `rint(val * 2^22)`. A NaN value or `over` sets bit 31 of `ovf_cnt[0]`. A value with `|val| >= 32` adds `lo` to `y_acc` and appends `(off, hi)` to `ovf_idx` / `ovf_val` at `pos = atomic_fetch_add(ovf_cnt, 1)` if `pos < 262144`.
- Integer atomic adds are associative, so `y_acc` and `y_hi` do not depend on threadgroup order. The det5 overflow log slots come from `atomic_fetch_add`, so the order of entries in `ovf_idx` / `ovf_val` does. The header states that both scatter stores match v1 `DET_I32_MODE == 2` and `== 5` bit for bit.
- Grouped BF16 output: `bfloat(acc)` round to nearest even.

## Tests

- Turbonax: `turbonax-nax-int8 generic_dispatch: every fusion_gen symbol comes from its single-owner graphs.GRAPHS entry` and `turbonax-nax-int8 dispatch: Stage-2 scatter contracts accept y_rows = M <= ta (num_tokens) without 8x over-allocation` in `groups/nax_int8/src/generic_dispatch.zig`. These are host tests; turbonax has no GPU test of these six graphs.
- AIR lint in `tools/turbonax_air_check.zig`: each of the six graphs may have at most two stack arrays (`STACK_ALLOCA_BUDGETS` is an upper limit; the check fails only when the count is above the budget).
- qwen4 GPU tests: `qwen4 MoE Stage-2 DET_I32=2 vs bounded det5 overflow: >262144 Q22 overflows poison det5 with NaN while unbounded DET_I32=2 stays exact`, `qwen4 Stage 3 + #54 Decode MoE live GPU: StepScope.flushAsync + HINT4L-G16 inline-shared (M=1,2)` and `qwen4 single-CommandBuffer E2E GPU step: BOTH routes/hint8 AND routes/oq4e (cmd_bufs==1, drains==0, CallTelemetry)` in `tests/gpu_qwen4_model_parity_test.zig`; `qwen4 #51 GPU: encodeMoeM1 generic .hint8 branch matches F64 CPU oracle` in `tests/gpu_issue51_coverage_test.zig`.

## Limits

- `K % 256 == 0`; `E >= 1`; `max_m_tiles_per_expert >= 1`, and it must cover `ceil(rows / 32)` of the largest expert (qwen4 passes `ceil(M / 32)` or the expert count).
- Grouped: `y_out` BF16 with exactly `TA` rows. Scatter: `y_acc` INT32 with `1 <= M <= T` rows.
- The dispatcher checks no byte-offset alignment, although the core reads `x_in` and `w_q` with `uint4` loads.
- The kernel does not check device data: `token_indices` below `T`, `scatter_indices` below `M`, and monotone `expert_offsets`.
- det5: `uint(off)` is the log key, so `M * N` must stay below 2^32; the dispatcher does not check this.
- Only the `i8_b256f` and `hint4l_g16` weight formats have graphs, although the header comment lists six loaders.
- Metal only.
