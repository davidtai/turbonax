# nax_int8_k_fold_hooks

This header holds activation loaders, weight loaders and K-block scale folds in namespace `qs_hooks`. It has no core. The hooks fill the `act`, `weight` and `k_fold` slots of the `NaxMatmulCore`, `NaxInt8GenericGemvCore` and `NaxInt8MoeCore` graphs in `groups/nax_int8/src/generic_graphs.zig`. Five of its thirteen structs are named by a graph node: `Int8DenseActLoader`, `Bf16DenseActLoader`, `Int8TileWeightLoader`, `B256fScaleFold` and `W8a16B256fScaleFold`. The other eight have no node (see Limits).

## Graphs and cores that include it

The header is pulled in through the `cpp_header` of these nodes in `groups/nax_int8/src/generic_graphs.zig`:

| Node | C++ struct | Slot | Graphs |
|---|---|---|---|
| `node_int8_dense_act_loader` | `Int8DenseActLoader` | `act` | `nax_int8_gemm_i8_b256f_bf16`, `nax_int8_gemm_hint4l_g16_bf16`, `nax_int8_narrow_m16_bn64_bf16`, and the six MoE graphs `nax_int8_moe_{i8_b256f,hint4l_g16}_{bf16,scatter_det_i32,scatter_det5}` |
| `node_bf16_gemv_act_loader` | `Bf16DenseActLoader` | `act` | `nax_int8_gemv_hint4l_g16_m1_bf16` |
| `node_int8_tile_weight_loader` | `Int8TileWeightLoader` | `weight` | `nax_int8_gemm_i8_b256f_bf16`, `nax_int8_narrow_m16_bn64_bf16`, `nax_int8_moe_i8_b256f_{bf16,scatter_det_i32,scatter_det5}` |
| `node_b256f_scale_fold` | `B256fScaleFold` | `k_fold` | The three `NaxMatmulCore` graphs and the six MoE graphs |
| `node_w8a16_b256f_scale_fold` | `W8a16B256fScaleFold` | `k_fold` | `nax_int8_gemv_hint4l_g16_m1_bf16` |

```mermaid
flowchart LR
  subgraph G["graph nax_int8_gemm_i8_b256f_bf16"]
    xin["x_in INT8 [M, K]"]
    act["act slot<br/>Int8DenseActLoader"]
    wq["w_q INT8 [N, K]"]
    w["weight slot<br/>Int8TileWeightLoader"]
    sc["x_s FP32 [K/256, M]<br/>w_s FP32 [K/256, N]"]
    kf["k_fold slot<br/>B256fScaleFold"]
    core["NaxMatmulCore"]
    st["store slot<br/>NaxStoreBf16<br/>(nax_int8_epilogues.qkh.hpp)"]
    y["y_out BF16 [M, N]"]
    xin --> act --> core
    wq --> w --> core
    sc --> kf --> core
    core --> st --> y
  end
```

How each core uses the hooks:

- `NaxMatmulCore`, single-weight body: `Int8DenseActLoader::make_tensor` (direct weights) or `stage_tgp` (staged weights), `Int8TileWeightLoader::make_tensor`, `B256fScaleFold::stage_scales` and `fold_elem`.
- `NaxMatmulCore`, narrow body: `Int8DenseActLoader::data_ptr`, `Int8TileWeightLoader::make_fixed_tensor<32, BN>`, `B256fScaleFold::load_scale_prod`.
- `NaxInt8MoeCore`: `Int8TileWeightLoader::data_ptr`, `B256fScaleFold::stage_moe_scales` and `fold_elem`. It reads `x_in` itself (`stage_gathered_a`); it only checks the act loader's flags.
- `NaxInt8GenericGemvCore`: `W8a16B256fScaleFold::fold_gemv`. It reads `x_in` itself and never calls `Bf16DenseActLoader`.

`groups/nax_int8/src/graphs.zig` also has nodes named `Bf16DenseActLoader`, `Int8TileWeightLoader` and `W8a16B256fScaleFold` whose `cpp_header` is `nax_int8_gemv_core.qkh.hpp`. That file defines different structs with the same names in `qs_hooks`. The generator includes only the headers a graph's nodes name (`unique_headers` in `tools/turbonax_fusion_gen.zig`), so the two copies never meet in one shader.

## Inputs and outputs

| Buffer | Read by | Type | Shape | Notes |
|---|---|---|---|---|
| `x_in` | `Int8DenseActLoader` | INT8 | `[M, K]` | Row-contiguous. `stage_tgp` copies 16-byte chunks into a padded threadgroup tile and writes zeros for rows past `M`. |
| `x_rot` | `Bf16DenseActLoader` | BF16 | `[M, K]` | The struct names `qs__op_x_rot`; its node declares `x_in`. No core calls these methods. |
| `w_q` | `Int8TileWeightLoader` | INT8 | `[N, K]` | `make_tensor`, `make_fixed_tensor`; `load_gemv_16` reads one `uint4` at `n * K + blk * 256 + lk * 16`. |
| `x_s` | `B256fScaleFold` | FP32 | `[K/256, M]` | Block-major. `stage_scales` clamps the row to `M - 1`; `stage_moe_scales` clamps it to `tile_m_len - 1`, maps it through `token_indices` and indexes by `num_tokens`; `load_scale_prod` gives 0.0 for rows past `M`. |
| `w_s` | `B256fScaleFold`, `W8a16B256fScaleFold` | FP32 | `[K/256, N]` | Block-major. `B256fScaleFold` clamps the column to `N - 1`; `W8a16B256fScaleFold::load_w_scale` returns 0.0 for `col >= N`. In MoE, expert `e` starts at `e * (K/256) * N`. |

The hooks take no params struct. They read `m_dim`, `n_dim` from the calling core's params where needed (`load_scale_prod`).

## Parts that can be swapped

Each struct is one choice for one slot. The members a slot needs are listed on the core pages (`nax_int8_matmul_core.md`, `nax_int8_generic_gemv_core.md`). The flags these structs set:

| Struct | Flags |
|---|---|
| `Int8DenseActLoader`, `Bf16DenseActLoader` | `is_direct_tensor = true`, `uses_tgp_staging = false` |
| `Int8TileWeightLoader`, `W8a16Int8WeightLoader`, `Int8PairedGateUpLoader` | `is_direct_tensor = true`, `uses_tgp_staging = false`, `has_inline_w_scales = false`, `k_quantum = 256`, `tgp_bk = 0` |
| `B256fScaleFold` | `uses_w_scales = true`, `uses_smem = true`, `is_paired = false` |
| `RowScaleFold` | `uses_w_scales = false`, `uses_smem = true` |
| `B256fRowMajorScaleFold`, `B256fMixedScaleFold`, `B256fBlkMajorDirectScaleFold` | `uses_w_scales = true`, `uses_smem = false` |
| `GgufQ80InlineScaleFold` | `uses_w_scales = true`, `uses_smem = true` |
| `B256fPairedScaleFold`, `W8a16B256fScaleFold` | `is_paired` true and false; no `uses_smem` |

The list of choices is the `node_*` declarations in `groups/nax_int8/src/generic_graphs.zig`; `NAX_INT8_SLOT_CONTRACTS` checks them.

## Used by

No launch of its own. Grid, threadgroup and threadgroup memory come from the calling core. `B256fScaleFold::stage_scales` and `stage_moe_scales` write `cnt * BM` activation scales and `cnt * BN` weight scales into the core's threadgroup buffer once per `SG_B` blocks. The Metal methods are inside `#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400`; the host `apply` methods are plain C++14 for host signature checks.

## Callers

The hooks run inside graphs dispatched by `encodeDense` (`groups/nax_int8/src/generic_dispatch.zig:622`), `encodeGemv` (`:649`, only the `.hint4l_g16` path reaches a graph with these hooks) and `encodeMoe` (`:1026`).

- turbonax production: none.
- turbonax tests: `tests/gpu_generic_gemv_parity.zig:394`, `:453`, `:483` (`encodeDense`). No turbonax test calls `generic_dispatch.encodeMoe`.
- qwen4 production, `encodeDense`: `src/shared/linear_dispatch.zig:431`, `src/routes/forward_dataflow.zig:6683`, `:6879`.
- qwen4 production, `encodeMoe`: `src/routes/forward_dataflow.zig:4512` and `:4526` (in `encodeMoeM1Impl`), `:9192` and `:9216` (in `encodeForwardStepIntoEncoder`); `src/routes/gpu_step.zig:421`, `:437`, `:467` (in `executeHint8SingleCmdBufStep`, which only `tests/gpu_qwen4_model_parity_test.zig:864` and `:924` call).
- qwen4 tests: `tests/gpu_qwen4_model_parity_test.zig:3646` (`encodeDense`), `:3730`, `:3760`, `:4382`, `:4394` (`encodeMoe`).

## Exactness

- `B256fScaleFold::fold_elem` returns `fma(c_val, sxb[r] * swb[n], acc)`: the scale product rounds to FP32, then one FMA. `load_scale_prod` returns the same product `xsv * wsv`, and the narrow core applies the same FMA.
- `fold_gemv` in `B256fScaleFold` and `W8a16B256fScaleFold` returns `fma(d, ws, acc)`.
- The loaders move bytes only; no arithmetic.
- The math mode is set by the graph: `fast` for `nax_int8_gemm_*`, `nax_int8_narrow_m16_bn64_bf16`, `nax_int8_gemv_hint4l_g16_m1_bf16` and the two grouped MoE graphs; `mlx_safe` for the four MoE scatter graphs (`math_mode` in `generic_graphs.GRAPHS`).

## Tests

No test targets this header alone. It is covered through its graphs:

- `gpu-generic-dense-n-tail: narrow_m16_bn64 refuses N%64!=0 while dense_bm64 writes partial tail (#145)` in `tests/gpu_generic_gemv_parity.zig`.
- qwen4: `qwen4#174: a HINT8 linear with a partial column tile writes every column, M=13 and 16`, `qwen4 MoE Stage-2 DET_I32=2 vs bounded det5 overflow: >262144 Q22 overflows poison det5 with NaN while unbounded DET_I32=2 stays exact` and `qwen4 Stage 3 + #54 Decode MoE live GPU: StepScope.flushAsync + HINT4L-G16 inline-shared (M=1,2)` in `tests/gpu_qwen4_model_parity_test.zig`.
- The all-shader AIR lint in `tools/turbonax_air_check.zig` compiles every shader that includes the header. `NONFINITE_ALLOWLIST` allows 9 integer `min` calls in this file.

## Limits

- Eight structs have no node in any graph in turbonax or qwen4: `W8a16Int8WeightLoader`, `Int8PairedGateUpLoader`, `RowScaleFold`, `B256fPairedScaleFold`, `B256fRowMajorScaleFold`, `B256fMixedScaleFold`, `B256fBlkMajorDirectScaleFold` and `GgufQ80InlineScaleFold`.
- The comment on `GgufQ80InlineScaleFold` names a companion `GgufQ80Int8TgpWeightLoader`; no struct of that name exists.
- `Bf16DenseActLoader` here reads `qs__op_x_rot`, but `node_bf16_gemv_act_loader` declares `x_in`. It compiles only because no core instantiates its methods.
- Every weight loader here has `k_quantum = 256`; only K-block size 256 is served by these hooks.
- No byte-offset alignment check exists in the dispatchers; `stage_tgp` and `load_gemv_16` read `uint4` values.
- Metal 4.0 only for the device methods.
