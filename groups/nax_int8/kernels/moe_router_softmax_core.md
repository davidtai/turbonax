# moe_router_softmax_core

`MoeRouterSoftmaxCore` runs softmax over 256 router logits for each token, selects the top 8 experts with a highest-index tie-break (as stock MLX), and writes the expert indices and BF16 routing weights. An optional shared-expert gate dot runs in the same launch on simdgroups 1 to 7. It is a KGDAG map core. The same file holds the two logit loaders, the two gate hooks and the two stores that fill its slots.

## Graph

This is the graph `nax_int8_moe_router_softmax_gate_k2048_e256_k8_bf16` from `groups/nax_int8/src/graphs.zig`. `SharedGateDotHook` is the epilogue of the in loader `RouterLogitsAndGateBf16Loader`; `RouterTopkGateStore` fills `store`.

```mermaid
flowchart LR
  subgraph G["graph nax_int8_moe_router_softmax_gate_k2048_e256_k8_bf16"]
    logits["logits<br/>BF16 [M, 256]"]
    gx["gx<br/>BF16 [M, 2048]"]
    gw["gw<br/>BF16 [2048]"]
    in["in slot<br/>RouterLogitsAndGateBf16Loader"]
    gate["in epilogue<br/>SharedGateDotHook"]
    core["MoeRouterSoftmaxCore<br/>map core, 256 threads"]
    st["store slot<br/>RouterTopkGateStore"]
    inds["inds<br/>U32 [M, 8]"]
    scores["scores<br/>BF16 [M, 8]"]
    gl["glogit<br/>BF16 [M]"]
    logits --> in --> core
    gx --> in
    gw --> in
    in --> gate --> core
    core --> st
    st --> inds
    st --> scores
    st --> gl
  end
```

The plain graph `nax_int8_moe_router_softmax_e256_k8_bf16` fills the same slots with `RouterLogitsBf16Loader`, `NoSharedGateHook` and `RouterTopkStore`. Its output buffers are only `inds` and `scores`.

The hooks in this file (namespace `qs_hooks`):

- `RouterLogitsBf16Loader` (node `nax_int8_router_logits_bf16_loader`) and `RouterLogitsAndGateBf16Loader` (node `nax_int8_router_logits_and_gate_bf16_loader`) fill `in`. They read `logits`, and the second also reads `gx` and `gw`.
- `NoSharedGateHook` and `SharedGateDotHook` are the loader node's epilogue (nodes `nax_int8_no_shared_gate_hook` and `nax_int8_shared_gate_dot_hook`). `SharedGateDotHook` computes the gate dot on threads 32 to 255 while simdgroup 0 runs softmax and top-K.
- `RouterTopkStore` (node `nax_int8_router_topk_store`) and `RouterTopkGateStore` (node `nax_int8_router_topk_gate_store`) fill `store`. `store_gate` is a no-op in the plain store and writes `glogit[row]` in the gate store.

## Inputs and outputs

| Buffer | Graph | Type | Shape | Layout |
|---|---|---|---|---|
| `logits` | both | BF16 | `[M, 256]` | Row-contiguous, read-only (`constant` address space in the loader) |
| `gx` | gate | BF16 | `[M, 2048]` | Row-contiguous, read-only |
| `gw` | gate | BF16 | `[2048]` or `[2048, 1]` | Row-contiguous, read-only |
| `inds` | both | U32 | `[M, 8]` | Row-contiguous |
| `scores` | both | BF16 | `[M, 8]` | Row-contiguous |
| `glogit` | gate | BF16 | `[M]` or `[M, 1]` | Row-contiguous |

Neither graph declares scalar operands (`.operands = &.{}`), and the dispatchers pass no parameter buffer. The core tile is `m = 1, n = 256, k = 256` (`TILES_ROUTER_SOFTMAX` in `src/graphs.zig`). `SUPPORTED_EXPERTS = 256`, `SUPPORTED_TOPK = 8` and `SUPPORTED_K_OUT = 2048` in the same file are passed to the core header as `TNX_SUPPORTED_*` defines by the generator.

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | A loader with `kExperts`, `kTopK`, `load_logit(b, rbase, e)`; the gate loader adds `kGateK`, `load_gx` and `load_gw` | `groups/nax_int8/src/graphs.zig` |
| `in` epilogue | `HAS_GATE`, `compute_gate_partial`, `finalize_gate`, `apply` | Same file |
| `store` | `store_topk(b, row, lane, myidx, w_bf)` and `store_gate(b, row, g_bf)` | Same file |

`MAP_SLOTS_ROUTER_SOFTMAX` in `src/graphs.zig` gives the slot contracts: `in` returns FP32 from BF16 (or FP32), `store` returns BF16, both at row-segment granularity. The two graphs are declared directly, not through a helper; adding a third hook means adding a node and a graph there. `build.zig` passes every `.qkh.hpp` file under `groups/` to the generator.

## Dispatch

- Grid: `(1, M, 1)`. Threadgroup: `(256, 1, 1)`. One 256-thread threadgroup per row.
- Threadgroup memory: 1024 bytes plain (`ROUTER_SOFTMAX_SMEM_BYTES`, `rk[256]`), 1056 bytes gate (`ROUTER_SOFTMAX_GATE_SMEM_BYTES`, plus `gp[8]`). `smem_bytes<Binding>()` returns these from `HAS_GATE`.
- Defines from the build: `TNX_SUPPORTED_EXPERTS`, `TNX_SUPPORTED_TOPK`, `TNX_SUPPORTED_K_OUT`, emitted by `turbonax-fusion-gen` from `graphs.zig`.
- Chips: Metal 4.0. `encodeMoeRouterSoftmax` and `encodeMoeRouterSoftmaxGate` in `groups/nax_int8/src/moe_route_gate.zig` refuse a non-Metal device and check SIMD width 32 and at least 256 threads per threadgroup.
- Zig dispatchers: `encodeMoeRouterSoftmax` and `encodeMoeRouterSoftmaxGate` (re-exported from `groups/nax_int8/src/root.zig`). `ROUTER_SOFTMAX_CONTRACT` and `ROUTER_SOFTMAX_GATE_CONTRACT` check shapes, dtypes and layouts first. M is 1 to `ROUTER_MAX_M = 16`. Both require the caller to place `enc.memoryBarrierBuffers()` before the call if an input was written earlier in the same encoder.

## Exactness

- Math mode: `mlx_safe` (`resolveGraphMathMode` in `tools/turbonax_fusion_gen.zig`). The core header states `allocas = 0`, no outlined helpers, and 0-ULP equivalence with `mlxserve_moe_router_softmax` (`L29`) and `mlxserve_moe_router_softmax_gate` (`L12`).
- Softmax uses `metal::fast::exp` over `v - smax`, matching stock MLX `softmax_single_row` (`VT = 64`, `SIMDS = 2`). The sum is one `1.0f / simd_sum` division.
- Top-K ranks on BF16-rounded probabilities (`static_cast<bfloat>(exp(logit - smax) * snorm)`) using packed keys `((bf16_bits + 1) << 8) | idx` across 8 rounds of single-instruction `simd_max(uint)` then mask, matching stock MLX (`argpartition` on BF16 softmax probabilities with highest-index tie-break). Non-finite `snorm` rows clamp to `NE - 1`.
- For finite rows, each selected expert's BF16 probability is unpacked directly from its winning key (no second `exp` or SMEM reload), summed in ascending lane order with BF16 rounding, then divided by the BF16-rounded total.
- The gate dot sums `gx * gw` on threads 32 to 255 with stride 224, uses `simd_sum`, and folds `gp[1]` to `gp[7]` in ascending order before casting to BF16.

## Tests

- `gpu-router-sort-parity: served-dispatch PR7 decode router/sort 3-row bit-exact (distinct sentinels + guard) + oracles + GPU mutants` and `gpu-router-sort-abba: served-dispatch PR7 decode router/sort 3-row bit-exact + paired A/B/B/A` in `tests/gpu_served_dispatch_gate.zig`, which call `runRouterSortPerRowVerification` in `tests/gpu_router_sort_gate.zig`. They run both graphs, the gate graph and the plain graph, against v1.
- `runRouterSortHostContractTests` in `tests/gpu_router_sort_gate.zig`, called from `host: generated served-dispatch table invariants and coverage accounting` in `tests/gpu_served_dispatch_gate.zig`, validates `ROUTER_SOFTMAX_CONTRACT` and `ROUTER_SOFTMAX_GATE_CONTRACT` against every table row.
- Zero-overhead AIR proofs `nax_int8_moe_router_softmax_e256_k8_bf16` and `nax_int8_moe_router_softmax_gate_k2048_e256_k8_bf16` (proofs 20 and 21), and the all-shader AIR lint and fast-math check, in `tools/turbonax_air_check.zig`.

## Limits

- `NE` must be 256 and `NK` must be 8 (`static_assert` in the header; `TNX_SUPPORTED_TOPK == 8` is enforced in the file's own static asserts).
- M is 1 to 16 (`ROUTER_MAX_M` in `src/graphs.zig`). M = 0 is refused.
- The gate graph fixes `GK = 2048` in its contract (`ROUTER_K_DIM`); `gw` must be `[2048]` or `[2048, 1]`, and `glogit` `[M]` or `[M, 1]`.
- `NoSharedGateHook` has no gate buffers; the plain graph refuses `gx`, `gw` or `glogit`.
- Metal only.
