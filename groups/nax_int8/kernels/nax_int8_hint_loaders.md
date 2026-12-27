# nax_int8_hint_loaders

This header holds weight loaders that decode packed HINT weights to INT8 inside the K loop of an INT8 NAX core, plus two scale folds, in namespace `qs_hooks`. It has no core. `Hint4lG16TgpWeightLoader` decodes HINT4L-G16 nibbles through the 256-entry table `qs_hint4_lut_g16` into a padded threadgroup INT8 tile (`stage_tgp`) or into registers for a GEMV (`load_gemv_16`). It is the only struct here that a graph names. `Hint4mG32TgpWeightLoader`, `Hint8PackedTgpWeightLoader`, `Hint8InlineScaleFold` and `Hint8GemvScaleFold` have no graph node.

## Graphs and cores that include it

`node_hint4l_g16_tgp_weight_loader` in `groups/nax_int8/src/generic_graphs.zig` (`cpp_symbol = "Hint4lG16TgpWeightLoader"`, operands `w_packed`, `mscales`) is the `weight` slot of:

- `nax_int8_gemm_hint4l_g16_bf16` (`NaxMatmulCore`, staged body: `stage_tgp<BN, 32, 48, 128>`);
- `nax_int8_gemv_hint4l_g16_m1_bf16` (`NaxInt8GenericGemvCore`: `load_gemv_16`, `load_gemv_scale`);
- `nax_int8_moe_hint4l_g16_bf16`, `nax_int8_moe_hint4l_g16_scatter_det_i32`, `nax_int8_moe_hint4l_g16_scatter_det5` (`NaxInt8MoeCore`: `stage_tgp` through `stage_expert_w`, with `expert_n0` as the first row and `expert_n_end` as the row limit).

```mermaid
flowchart LR
  subgraph G["graph nax_int8_gemm_hint4l_g16_bf16"]
    xin["x_in INT8 [M, K]"]
    act["act slot<br/>Int8DenseActLoader"]
    wp["w_packed U8 [N, K/2]<br/>mscales U64 [N, K/256]"]
    w["weight slot<br/>Hint4lG16TgpWeightLoader<br/>stage_tgp, tgp_bk = 32"]
    lut["qs_hint4_lut_g16[256]<br/>(qs_kernel.h)"]
    sc["x_s, w_s FP32"]
    kf["k_fold slot<br/>B256fScaleFold"]
    core["NaxMatmulCore<br/>double-buffered INT8 tiles"]
    st["store slot<br/>NaxStoreBf16"]
    y["y_out BF16 [M, N]"]
    xin --> act --> core
    wp --> w --> core
    lut --> w
    sc --> kf --> core
    core --> st --> y
  end
```

The table `qs_hint4_lut_g16` is not declared in this file. It comes from Quicksilver's `qs_kernel.h`, which the generator puts at the top of every shader (`emitOneGraph` in `tools/turbonax_fusion_gen.zig`). The file does not include `nax_int8_luts.qkh.hpp`.

## Inputs and outputs

| Struct | Buffer | Type | Shape | Layout |
|---|---|---|---|---|
| `Hint4lG16TgpWeightLoader` | `w_packed` | U8 | `[N, K/2]` | Read as `uint2` per 16 values: `w_packed[n * K/16 + k/16]`. Nibble `i` of the 64-bit chunk is K offset `i`, low nibble first. |
| | `mscales` | U64 | `[N, K/256]` | 16 selectors of 4 bits per 256-block. Group `(k >> 4) & 15` uses bits `4 * group .. 4 * group + 3`. |
| | `w_s` | FP32 | `[K/256, N]` | Read by `load_gemv_scale` only (`w_s[blk * N + n]`). |
| `Hint4mG32TgpWeightLoader` | `w_packed`, `mscales`, `w_s` | U8, U32, FP32 | `[N, K/2]`, `[N, K/256]`, `[K/256, N]` | 8 selectors per 256-block, one per 32 values; table `qs_hint4_lut_g32`. |
| `Hint8PackedTgpWeightLoader`, `Hint8InlineScaleFold` | `w_packed` | U8 | `[N, K/256]` blocks of 260 bytes | 256 INT8 values then one FP32 scale at byte 256. Read with 4-byte loads. |
| `Hint8InlineScaleFold` | `x_s` | FP32 | `[K/256, M]` | Block-major. |

A decoded value is `qs_hint4_lut_g16[(m4 << 4) | nibble]`, where `m4` is the 4-bit selector.

## Parts that can be swapped

Each loader is one choice for the `weight` slot; each fold is one choice for `k_fold`.

| Struct | Flags | Methods |
|---|---|---|
| `Hint4lG16TgpWeightLoader`, `Hint4mG32TgpWeightLoader` | `is_direct_tensor = false`, `uses_tgp_staging = true`, `has_inline_w_scales = false`, `k_quantum = 256`, `tgp_bk = 32` | `stage_tgp`, `load_gemv_16`, `load_gemv_scale`, host `apply` |
| `Hint8PackedTgpWeightLoader` | same, but `has_inline_w_scales = true` | same |
| `Hint8InlineScaleFold` | `uses_w_scales = true`, `uses_smem = true` | `stage_scales_inline`, `stage_moe_scales`, `fold_elem`, `fold_gemv`; `stage_scales` is empty, `load_scale_prod` returns 0.0 |
| `Hint8GemvScaleFold` | `uses_w_scales = true`, `uses_smem = false` | `fold_gemv`, host `apply` |

The list of choices is the `node_*` declarations in `groups/nax_int8/src/generic_graphs.zig`; `NAX_INT8_SLOT_CONTRACTS` checks them.

## Used by

No launch of its own. In `stage_tgp`, the core's threads walk `BN * (BK / 16)` chunks of 16 values with stride `NT` (128 threads in all three core uses). Each chunk becomes one `uint4` in the threadgroup tile at row stride `BK_PAD = tgp_bk + 16 = 48` bytes. Rows at or past the row limit `N` are written as zeros. The staged `NaxMatmulCore` body and `NaxInt8MoeCore` double-buffer these tiles and place a barrier after each stage. In the GEMV core, each of 16 lanes per row decodes its own 16 values per block in registers.

## Callers

`Hint4lG16TgpWeightLoader` runs in graphs reached through `.hint4l_g16` weights in `encodeDense` (`groups/nax_int8/src/generic_dispatch.zig:622`), `encodeGemv` (`:649`) and `encodeMoe` (`:1026`).

- turbonax production and tests: none pass `.hint4l_g16`.
- qwen4 production: `encodeMoe` at `src/routes/forward_dataflow.zig:4512`, `:4526` (in `encodeMoeM1Impl`) and `:9192`, `:9216` (in `encodeForwardStepIntoEncoder`) when `moe.experts` is `.hint4l` (weight specs built at `:4504`, `:4509`, `:9184`, `:9189`).
- qwen4 tests: `tests/gpu_qwen4_model_parity_test.zig:4382` and `:4394` (weight specs at `:4372`, `:4377`).
- No caller in either repository passes `.hint4l_g16` to `encodeDense` or `encodeGemv`, so `nax_int8_gemm_hint4l_g16_bf16` and `nax_int8_gemv_hint4l_g16_m1_bf16` are not dispatched.

The other four structs have no caller, in tests or production, in turbonax main 7ce97898 or qwen4 e7d3741f (no graph names them).

## Exactness

- Decoding is integer only: a nibble and a selector index the table, and the signed byte goes to the tile in K order. The decoded INT8 tile then feeds the exact INT8 x INT8 -> INT32 `matmul2d`.
- `stage_tgp` and `load_gemv_16` take nibble `k & 1` of byte `k >> 1` and selector `(k >> 4) & 15` of `mscales[n * K/256 + k/256]`. The host `apply` reads `mscales[ctx.col_idx]` and `w_packed[k_idx >> 1]` instead.
- `Hint8InlineScaleFold::fold_elem` returns `fma(c_val, sxb[r] * swb[n], acc)` and `fold_gemv` returns `fma(d, ws, acc)`, the same as `B256fScaleFold`.
- The math mode is set by the graph: `fast` for `nax_int8_gemm_hint4l_g16_bf16`, `nax_int8_gemv_hint4l_g16_m1_bf16` and `nax_int8_moe_hint4l_g16_bf16`; `mlx_safe` for the two HINT4L scatter graphs.

## Tests

- No turbonax test runs a graph that uses this header.
- qwen4: `qwen4 Stage 3 + #54 Decode MoE live GPU: StepScope.flushAsync + HINT4L-G16 inline-shared (M=1,2)` in `tests/gpu_qwen4_model_parity_test.zig` dispatches `nax_int8_moe_hint4l_g16_bf16` and `nax_int8_moe_hint4l_g16_scatter_det_i32`.
- The all-shader AIR lint in `tools/turbonax_air_check.zig` compiles the five shaders. `STACK_ALLOCA_BUDGETS` allows 2 stack allocas for `nax_int8_gemm_hint4l_g16_bf16` and each `nax_int8_moe_hint4l_g16_*` shader. `NONFINITE_ALLOWLIST` allows 3 integer `min` calls in this file.

## Limits

- Only `Hint4lG16TgpWeightLoader` has a graph node. `Hint4mG32TgpWeightLoader`, `Hint8PackedTgpWeightLoader`, `Hint8InlineScaleFold` and `Hint8GemvScaleFold` are not named by any graph in turbonax or qwen4.
- `K % 256 == 0`; the loaders assume `tgp_bk = 32`, so each staged step covers two 16-value groups.
- The file comment calls `qs_hint4_lut_g16` "single-owner". The same G16 values also exist as `qs_hint4_lut_g16` in `nax_int8_luts.qkh.hpp` (behind a guard), `TNX_HINT4_LUT_G16_I8` in `hint4l_lut_g16.qkh.hpp` and `TNX_HINT4_LUT_G16_PAIR` in `hint4l_lut_g16_pair.qkh.hpp`.
- No byte-offset alignment check exists in the dispatchers; the loaders read `uint2` from `w_packed` and `qs_u64` from `mscales`.
- Metal 4.0 only for the device methods.
