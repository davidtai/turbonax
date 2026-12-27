# moe_router_prefill_i8_core

This file holds three KGDAG map cores for the INT8 prefill MoE router. `MoeRouterTopkGatePrefillI8Core` is the fused single-launch router: it computes the INT8 router logits with the NAX matrix units, the rotated shared-expert gate dot, softmax over 256 experts, top-8 selection and renormalization. `MoeRouterSplitNGemmI8Core` and `MoeRouterSplitNSoftmaxI8Core` are the two-stage split-N alternative: the first writes FP32 logits, the second folds the split-K parts, computes the gate and runs the same softmax and top-8. The file also holds the loaders, the Split-K policy hooks and the two stores.

## Graph

The four graphs in `groups/nax_int8/src/graphs.zig` are `nax_int8_moe_router_topk_gate_prefill_i8_k2048_e256_k8_bf16`, `nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk4`, `nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk1`, `nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk4_bf16` and `nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk1_bf16`.

Fused graph:

```mermaid
flowchart LR
  subgraph G1["graph nax_int8_moe_router_topk_gate_prefill_i8_k2048_e256_k8_bf16"]
    xq["xq I8 [M, 2048]"]
    xs["xs F32 [8, M]"]
    wrq["wr_q I8 [256, 2048]"]
    wrs["wr_s F32 [8, 256]"]
    wsg["wsg_rot F32 [2048]"]
    in1["in slot<br/>RouterPrefillI8Loader"]
    c1["MoeRouterTopkGatePrefillI8Core"]
    st1["store slot<br/>RouterPrefillTopkGateStore"]
    inds["inds U32 [M*8]"]
    scores["scores BF16 [M, 8]"]
    sgl["sg_logit BF16 [M]"]
    xq --> in1
    xs --> in1
    wrq --> in1
    wrs --> in1
    wsg --> in1
    in1 --> c1 --> st1
    st1 --> inds
    st1 --> scores
    st1 --> sgl
  end
```

Split-N GEMM graph (`sk4` uses `SplitK4PolicyHook`; `sk1` uses `SplitK1PolicyHook`):

```mermaid
flowchart LR
  subgraph G2["graph nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk4"]
    xq2["xq, xs, wr_q, wr_s"]
    in2["in slot<br/>RouterSplitNGemmI8Loader"]
    sk2["in epilogue<br/>SplitK4PolicyHook"]
    c2["MoeRouterSplitNGemmI8Core"]
    st2["store slot<br/>RouterLogitsF32Store"]
    logits["logits F32 [M, 256] or [4, M, 256]"]
    xq2 --> in2 --> sk2 --> c2 --> st2 --> logits
  end
```

Split-N softmax graph (`sk4` uses `SplitK4PolicyHook`; `sk1` uses `SplitK1PolicyHook`):

```mermaid
flowchart LR
  subgraph G3["graph nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk4_bf16"]
    src3["logits, xq, xs, wsg_rot"]
    in3["in slot<br/>RouterSplitNSoftmaxI8Loader"]
    sk3["in epilogue<br/>SplitK4PolicyHook"]
    c3["MoeRouterSplitNSoftmaxI8Core"]
    st3["store slot<br/>RouterPrefillTopkGateStore"]
    out3["inds, scores, sg_logit"]
    src3 --> in3 --> sk3 --> c3 --> st3 --> out3
  end
```

The hooks in `qs_hooks` in this file:

- `RouterPrefillI8Loader`, `RouterSplitNGemmI8Loader`, `RouterSplitNSoftmaxI8Loader` fill `in` (nodes `nax_int8_router_prefill_i8_loader`, `nax_int8_router_splitn_gemm_sk{1,4}_loader`, `nax_int8_router_splitn_softmax_sk{1,4}_loader`). They carry `kK`, `kE`, `kNK`, `kFG`.
- `SplitK1PolicyHook` and `SplitK4PolicyHook` (nodes `nax_int8_splitk1_policy_hook`, `nax_int8_splitk4_policy_hook`) are the loader epilogue; `kSplitK` selects 1 or 4.
- `RouterPrefillTopkGateStore` (node `nax_int8_router_prefill_topk_gate_store`) fills `store` for the fused and split-N softmax graphs; `RouterLogitsF32Store` (node `nax_int8_router_logits_f32_store`) fills `store` for the split-N GEMM graphs.

## Inputs and outputs

| Buffer | Graphs | Type | Shape | Notes |
|---|---|---|---|---|
| `xq` | all | INT8 | `[M, 2048]` | Row-contiguous; 16-byte aligned in fused and GEMM, 8-byte aligned in split softmax |
| `xs` | all | F32 | `[8, M]` | Per-256-block activation scales |
| `wr_q` | fused, GEMM | INT8 | `[256, 2048]` | Router weight |
| `wr_s` | fused, GEMM | F32 | `[8, 256]` | Router block scales, 16-byte aligned |
| `wsg_rot` | fused, split softmax | F32 | `[2048]` | Rotated shared-expert gate weight, 16-byte aligned |
| `logits` | GEMM out | F32 | `[M, 256]` (`sk1`) or `[4, M, 256]` (`sk4`) | |
| `logits` | split softmax in | F32 | same | Output of `encodeMoeRouterSplitNGemmI8` |
| `inds` | fused, split softmax | U32 | `[M * 8]` | Top-8 expert indices per row |
| `scores` | fused, split softmax | BF16 | `[M, 8]` | Normalized weights |
| `sg_logit` | fused, split softmax | BF16 | `[M]` | Shared-expert gate logit |

All graphs take `MoeRotRouterGateParams { m_rows }`. Core tile: `m = 32, n = 256, k = 2048` (`TILES_PREFILL_ROUTER`). Constants from `graphs.zig`: `SUPPORTED_K_OUT = 2048`, `SUPPORTED_EXPERTS = 256`, `PREFILL_ROUTER_TOPK = 8`, `PREFILL_ROUTER_FG = 256`, `PREFILL_ROUTER_BM = 32`, `PREFILL_ROUTER_SPLITN_BN = 32`.

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | `kK`, `kE`, `kFG`, plus `kNK` for fused and split softmax; `apply` is unused by the cores | `groups/nax_int8/src/graphs.zig` |
| `in` epilogue | `kSplitK` (1 or 4) | Same file |
| `store` | `store_logit(b, off, v)` or `store_topk(b, off, idx, bf)` and `store_sg_logit(b, row, bf)` | Same file |

`MAP_SLOTS_PREFILL_ROUTER` in `src/graphs.zig` gives the slot contracts. Defines from `graphs.zig`: `TNX_SUPPORTED_K_OUT`, `TNX_SUPPORTED_EXPERTS`, `TNX_PREFILL_ROUTER_TOPK`, `TNX_PREFILL_ROUTER_FG`. `build.zig` passes every `.qkh.hpp` file under `groups/` to the generator. The top-K and softmax helper `qs_prefill_router_topk8_softmax_sg` is shared between the fused and split-softmax cores; the Split-K hook is shared between the GEMM and softmax graphs.

## Dispatch

- Fused (`encodeMoeRouterTopkGatePrefillI8`): grid `(ceil(M / 32), 1, 1)`, threadgroup `(256, 1, 1)`, 16384 bytes SMEM.
- Split-N GEMM (`encodeMoeRouterSplitNGemmI8`): grid `(256 / 32, ceil(M / 32), split_k)`, threadgroup `(128, 1, 1)`, SMEM 512 bytes (`split_k = 4`) or 2048 bytes (`split_k = 1`).
- Split-N softmax (`encodeMoeRouterSplitNSoftmaxI8`): grid `(M, 1, 1)`, threadgroup `(32, 1, 1)` (one simdgroup per token), 0 bytes SMEM.
- Chips: Metal 4.0 (NAX `matmul2d` matrix units, `simd_*`). The encoders in `groups/nax_int8/src/prefill_router_i8.zig` refuse a non-Metal device and check threadgroup limits against the pipeline.
- Contracts: `PREFILL_ROUTER_I8_CONTRACT` (`1 <= M <= 65536`), `ROUTER_SPLITN_GEMM_CONTRACT` and `ROUTER_SPLITN_SOFTMAX_CONTRACT` (`16 <= M <= 256` for `split_k = 4`, `16 <= M <= 1024` for `split_k = 1`). They check alignment (16-byte on `xq`, `wr_s`, `wsg_rot`; 8-byte on `xq` in split softmax) and aliasing.
- Ordering: split path `encodeMoeRouterSplitNGemmI8` -> `memoryBarrierBuffers()` -> `encodeMoeRouterSplitNSoftmaxI8` with the same `M`, `split_k` and `logits`; barrier before any read of `inds`, `scores`, `sg_logit` or `logits`.

## Exactness

- Math mode: `mlx_safe` via `resolveGraphMathMode` in `tools/turbonax_fusion_gen.zig`.
- Logits: INT8 products on the NAX matrix units per 256-block, each block scaled by `xs[r] * wr_s[col]` and accumulated in FP32 in ascending block order (`fma` after the first block).
- Shared gate dot: per stored element `fma(q, wsg_rot, acc)`, multiplied by `xs` per block, reduced with `simd_shuffle_xor` across the `TPR = NT / BM` lanes; `TNX_NAN` on tensor overflow.
- Softmax and top-8 (`qs_prefill_router_topk8_softmax_sg`): `metal::fast::exp(v - smax)` for the softmax sum, top-8 ranked on BF16-rounded probabilities (`static_cast<bfloat>(exp(v - smax) * snorm)`) via packed keys `((bf16_bits + 1) << 8) | idx` with highest-index tie-break (matching stock MLX; non-finite `snorm` rows clamp to `E - 1`), then `metal::exp(my_sel_val - smax) * snorm`, divided by the plain sum of the 8 `simd_shuffle` values and rounded to BF16 for the store. No per-expert BF16 rounding before the renorm sum (unlike `MoeRouterSoftmaxCore`).
- Split-K fold: the 4 slices are added in fixed order `sk = 1..3` per lane before top-8. The header states 0-ULP equivalence with `src/w8a8/hint8_moe_fused.metal`: `L132` `MODE 35`, `L300`/`L751` `MODE 51`, `L301`/`L752` `MODE 52`.

## Tests

- `gpu-prefill-router-sort-parity: served-dispatch PR8 prefill router/sort 12-row bit-exact + CPU oracles + GPU mutants` and `gpu-prefill-router-sort-abba: served-dispatch PR8 prefill router/sort 12-row bit-exact + paired A/B/B/A` in `tests/gpu_served_dispatch_gate.zig`, which call `runPrefillRouterSortPerRowVerification` in `tests/gpu_prefill_router_sort_gate.zig`. The `moe_prefill_router_i8` rows call `encodeMoeRouterTopkGatePrefillI8`, `encodeMoeRouterSplitNGemmI8` and `encodeMoeRouterSplitNSoftmaxI8` there.
- `runPrefillRouterSortHostContractTests` in `tests/gpu_prefill_router_sort_gate.zig`, called from `host: generated served-dispatch table invariants and coverage accounting` in `tests/gpu_served_dispatch_gate.zig`.
- `prefill_router_i8: ABI slots and fail-closed contracts` in `groups/nax_int8/src/prefill_router_i8.zig`.
- Zero-overhead AIR proofs `nax_int8_moe_router_topk_gate_prefill_i8_k2048_e256_k8_bf16`, `nax_int8_moe_router_splitn_gemm_i8_k2048_e256_sk4` and `nax_int8_moe_router_splitn_softmax_i8_k2048_e256_k8_sk4_bf16`, and the all-shader AIR lint, in `tools/turbonax_air_check.zig`. The proof rows allow one `float acc[...]` alloca.

## Limits

- `FG` must be 256, `K` a multiple of 256 and at least 256, `NK` in 1 to 16 and `NK <= E <= 256` (`static_assert` in the header). The cores fix `K = 2048`, `E = 256`, `NK = 8` (the softmax helper asserts `E == 256 && NK == 8`).
- Fused graph: `M` in 1 to 65536. Split-N graphs take only `split_k` 1 or 4; `split_k` must divide `K / 256`.
- `scores` and `sg_logit` are BF16 only; there is no F32 score output.
- Metal only.
