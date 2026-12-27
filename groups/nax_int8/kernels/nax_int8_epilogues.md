# nax_int8_epilogues

This header holds store and epilogue hooks for the INT8 NAX cores, in namespace `qs_hooks`. It has no core. `NaxStoreBf16` rounds the FP32 accumulator to BF16 and writes it, as a full cooperative-tensor tile store, a bounds-checked element store, or a single GEMV element. It is the only struct here that a graph names. The file also defines a row-scaled store, residual-add and bias-add stores, a split-K partials store with its reduce loader, and the paired SwiGLU + FWHT256 + INT8 quantize store; none of these has a graph node.

## Graphs and cores that include it

`node_nax_store_bf16` in `groups/nax_int8/src/generic_graphs.zig` (`cpp_symbol = "NaxStoreBf16"`, operand `y_out`) is the `store` slot of:

- `nax_int8_gemm_i8_b256f_bf16`, `nax_int8_gemm_hint4l_g16_bf16` (`NaxMatmulCore`, single-weight body, `store_tile<BM, BN, CAP>`);
- `nax_int8_narrow_m16_bn64_bf16` (`NaxMatmulCore`, narrow body, `store_tile<CAP>`);
- `nax_int8_gemv_hint4l_g16_m1_bf16` (`NaxInt8GenericGemvCore`, `store_gemv_elem`);
- `nax_int8_moe_i8_b256f_bf16`, `nax_int8_moe_hint4l_g16_bf16` (`NaxInt8MoeCore`, `store_tile<BM, BN, CAP>` with `M = row_end`).

```mermaid
flowchart LR
  subgraph G["graph nax_int8_moe_hint4l_g16_bf16"]
    act["act slot<br/>Int8DenseActLoader"]
    w["weight slot<br/>Hint4lG16TgpWeightLoader"]
    kf["k_fold slot<br/>B256fScaleFold"]
    core["NaxInt8MoeCore<br/>BM=32, BN=64, NSG=4"]
    st["store slot<br/>NaxStoreBf16"]
    y["y_out BF16 [total_assignments, N]"]
    act --> core
    w --> core
    kf --> core
    core --> st --> y
  end
```

The four MoE scatter graphs use `NaxInt8MoeDetI32OvfFlags` and `NaxInt8MoeDet5OvfLog` from `nax_int8_moe_core.qkh.hpp` instead. `graphs.zig` has a different `NaxStoreBf16` in `nax_int8_gemv_core.qkh.hpp` for the `NaxInt8GemvCore` graphs; a shader includes only one of the two headers.

## Inputs and outputs

| Struct | Buffer | Type | Shape | Notes |
|---|---|---|---|---|
| `NaxStoreBf16` | `y_out` | BF16 | `[M, N]` | Row-contiguous, written. |
| `NaxRowScaleStoreBf16` | `w_s`, `y_out` | FP32, BF16 | `[N]`, `[M, N]` | `y = bf16(acc * w_s[n])`. |
| `NaxResidualAddStoreBf16` | `residual`, `y_out` | BF16 | `[M, N]` each | `y = bf16(acc + float(residual[m, n]))`. |
| `NaxBiasAddStoreBf16` | `bias`, `y_out` | BF16 | `[N]`, `[M, N]` | `y = bf16(acc + float(bias[n]))`. |
| `NaxStoreSplitKPartials` | `y_part` | FP32 | `[SPLIT * M, N]` | Slice `ks` starts at `ks * M * N`. |
| `SplitKReduceLoader` | `part_in`, `split_k` | FP32, u32 | `[split_k, row_len]` | Host `apply` only; sums slices `0 .. split_k - 1` in order. |
| `NaxSwigluFwhtScale` | `act_s`, `floor_s` | FP32 | per row | Host `apply` only. |
| `NaxSwigluFwhtQuantStore` | `act_q`, `act_s`, `floor_s` | INT8, FP32, FP32 | `[M, INTER]`, `[INTER/256, M]` | Paired gate/up store: SwiGLU, sign flip, `fwht256_in_reg`, per-256 INT8 quantize. |

## Parts that can be swapped

Each struct is one choice for the `store` slot. `store_tile<BM, BN, CAP>(op, a0, b0, acc, rn_pack, hm, all_held, over, b, M, N, m0, n0, rows, cols, ks)` serves the single-weight `NaxMatmulCore` body and `NaxInt8MoeCore`; `store_tile<CAP>(ct_c, acc, hm, all_held, over, b, M, N, m0, n0)` serves the narrow body and `NaxW8a16Core`; `store_gemv_elem(b, m, n, N, val)` serves GEMV cores; `store_paired_tile<BM, NSG, CAP>(...)` serves the paired body. Which struct has which method:

| Struct | `store_tile<BM,BN,CAP>` | `store_tile<CAP>` | `store_gemv_elem` | `store_paired_tile` |
|---|---|---|---|---|
| `NaxStoreBf16` | yes | yes | yes | |
| `NaxRowScaleStoreBf16` | yes | | | |
| `NaxResidualAddStoreBf16`, `NaxBiasAddStoreBf16` | yes | yes | yes | |
| `NaxStoreSplitKPartials` | yes | | | |
| `NaxSwigluFwhtQuantStore` | | | | yes |

The list of choices is the `node_*` declarations in `groups/nax_int8/src/generic_graphs.zig`.

## Used by

No launch of its own. In `NaxStoreBf16::store_tile<BM, BN, CAP>`, a full tile (`rows == BM && cols == BN`) is stored through a `bfloat` destination cooperative tensor and `dT.store(tC)`. A partial tile is written element by element with `m < M && n < N`. `store_tile<CAP>` writes element by element from `ct_c` indices with the same bounds check. `store_gemv_elem` writes without a bounds check; the GEMV core checks `n_row < N` and `m < M`. `NaxSwigluFwhtQuantStore::store_paired_tile` uses `BM / min(NSG, BM)` passes through `OT_ROWS * 256` FP32 values of the core's threadgroup buffer with barriers.

## Callers

`NaxStoreBf16` runs in graphs dispatched by `encodeDense` (`groups/nax_int8/src/generic_dispatch.zig:622`), `encodeGemv` (`:649`, `.hint4l_g16` path only) and `encodeMoe` (`:1026`, `.grouped_bf16` only).

- turbonax production: none.
- turbonax tests: `tests/gpu_generic_gemv_parity.zig:394`, `:483` (`encodeDense`), `:453` (a refusal case that launches nothing), and a raw launch of the narrow kernel at `:420` to `:438`, outside `encodeDense`.
- qwen4 production, `encodeDense`: `src/shared/linear_dispatch.zig:431`, `src/routes/forward_dataflow.zig:6683`, `:6879`.
- qwen4 production, `encodeMoe` with `.grouped_bf16`: `src/routes/forward_dataflow.zig:4512`, `:9192`; `src/routes/gpu_step.zig:421` (in `executeHint8SingleCmdBufStep`, which only `tests/gpu_qwen4_model_parity_test.zig:864` and `:924` call).
- qwen4 tests: `tests/gpu_qwen4_model_parity_test.zig:3646` (`encodeDense`), `:4382` (`encodeMoe`, `.grouped_bf16`).

The other structs in this file: no caller outside tests in turbonax main 7ce97898 or qwen4 e7d3741f (no graph names them).

## Exactness

- `NaxStoreBf16` rounds with `bfloat(acc)` (round to nearest even), the host `apply` with `qs_f32_to_bf16_rne`.
- When the cooperative tensor holds more elements than `CAP` (`over`), the BF16 tile stores write qNaN (`0x7fc00000`) to the whole tile, so a wrong tile size fails loudly instead of leaving stale values. The `store_gemv_elem` methods have no `over` path. `NaxSwigluFwhtQuantStore` sets `acc_g` to qNaN and passes `over` to `block256_quant_scale`; its output is INT8, which cannot hold a NaN.
- `NaxResidualAddStoreBf16` and `NaxBiasAddStoreBf16` add in FP32 and round once. `NaxRowScaleStoreBf16` multiplies in FP32 and rounds once.
- `NaxSwigluFwhtQuantStore::store_paired_tile` computes SiLU with `metal::fast::divide` and `metal::fast::exp`. That is fast-math by construction and would not match an `mlx_safe` reference. No graph uses it.
- The math mode comes from the graph: `fast` for the six graphs that use `NaxStoreBf16` (default `math_mode` in `generic_graphs.GraphEntry`).

## Tests

- `gpu-generic-dense-n-tail: narrow_m16_bn64 refuses N%64!=0 while dense_bm64 writes partial tail (#145)` in `tests/gpu_generic_gemv_parity.zig` checks the partial-tile path of `store_tile<BM, BN, CAP>` through `dense_bm64` (N = 80) and `store_tile<CAP>` through `narrow_m16_bn64` (N = 128), with guard sentinels after the output. No turbonax test runs the full-tile `dT.store` path at `M = 64`.
- qwen4: `qwen4#174: a HINT8 linear with a partial column tile writes every column, M=13 and 16` and `qwen4 Stage 3 + #54 Decode MoE live GPU: StepScope.flushAsync + HINT4L-G16 inline-shared (M=1,2)` in `tests/gpu_qwen4_model_parity_test.zig`.
- The all-shader AIR lint in `tools/turbonax_air_check.zig` compiles every shader that includes the header. `NONFINITE_ALLOWLIST` allows 2 integer `min` calls in this file.
- No test runs the `over` (qNaN) path or any struct other than `NaxStoreBf16`.

## Limits

- Only `NaxStoreBf16` has a graph node. `NaxRowScaleStoreBf16`, `NaxStoreSplitKPartials`, `SplitKReduceLoader`, `NaxSwigluFwhtScale`, `NaxSwigluFwhtQuantStore`, `NaxResidualAddStoreBf16` and `NaxBiasAddStoreBf16` are not named by any graph in turbonax or qwen4.
- `generic_dispatch` declares `EpilogueKind.residual_add` and `.bias_add`, but `encodeDense` and `encodeGemv` refuse any epilogue other than `.none` with `error.UnsupportedComposition`.
- Output is BF16 only (`NaxStoreSplitKPartials` writes FP32 partials).
- `rn_pack` packs the row in the high byte and the column in the low byte, so `BM` and `BN` must be at most 256.
- Metal 4.0 only for the device methods.
