# moe_rot_router_gate_ek_core

`MoeRotRouterGateEkCore` is the MoE prologue on the router matrix as the checkpoint stores it. In one launch it rotates the hidden rows `x_in` into `x_rot`, computes the shared-expert gate `x_in · w_sg` into `sg_logit`, and computes the router logits into `r_logits`. It writes the same bits as [`MoeRotRouterGateCore`](moe_rot_router_gate_core.md), which reads the transposed matrix.

## Graph

This is the graph `nax_int8_moe_rot_router_gate_ek_e256_k2048_bf16` from `groups/nax_int8/src/graphs.zig`. Only the core and the input loader are new.

```mermaid
flowchart LR
  subgraph G["graph nax_int8_moe_rot_router_gate_ek_e256_k2048_bf16"]
    x["x_in<br/>BF16 [M, 2048]"]
    wr["w_r<br/>BF16 [256, 2048]"]
    wsg["w_sg<br/>BF16 [2048]"]
    in["in slot<br/>RotRouterGateEkInputLoader"]
    fwht["in epilogue<br/>Fwht256TransformHook<br/>from fwht256_row_core"]
    core["MoeRotRouterGateEkCore<br/>map core, 32 threads"]
    pro["store prologue<br/>RouterGateLogitsStoreHook"]
    st["store slot<br/>XRotBf16Vec8Store"]
    xr["x_rot<br/>BF16 [M, 2048]"]
    rl["r_logits<br/>BF16 [M, 256]"]
    sg["sg_logit<br/>BF16 [M]"]
    x --> in
    wr --> in
    wsg --> in
    in --> fwht --> core
    core --> pro --> st --> xr
    pro --> rl
    pro --> sg
  end
```

- `RotRouterGateEkInputLoader` (node `nax_int8_rot_router_gate_ek_input_loader`): fills `in`; reads `x_in` with a row of `w_r` (`load_x_and_wr_8`) and takes the shared-gate load from `RotRouterGateInputLoader`.
- The rotation and both store hooks are those of `moe_rot_router_gate_core`.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `x_in` | BF16 | `[M, 2048]` | Row-contiguous, read-only, 16-byte aligned base offset |
| `w_r` | BF16 | `[256, 2048]`, as stored | Row-contiguous, read-only, 16-byte aligned base offset |
| `w_sg` | BF16 | `[2048]` or `[2048, 1]` | Row-contiguous, read-only, 16-byte aligned base offset |
| `x_rot` | BF16 | `[M, 2048]` | Row-contiguous, output, 16-byte aligned base offset |
| `r_logits` | BF16 | `[M, 256]` | Row-contiguous, output |
| `sg_logit` | BF16 | `[M]` or `[M, 1]` | Row-contiguous, output |

The kernel has no parameter buffer.

## Dispatch

- Grid: `(265, M, 1)`. Threadgroup: `(32, 1, 1)`. No threadgroup memory and no barrier.
- Groups 0 to 7 each rotate one 256-element block. Group 8 computes the shared gate. Groups 9 to 264 each compute one router logit from one matrix row.
- `encodeMoeRotRouterGateEk` in `groups/nax_int8/src/moe_route_gate.zig` checks `ROT_ROUTER_GATE_EK_CONTRACT` and launches. `prewarmMoeRotRouterGateEk` compiles the pipeline at load.
- `selectRotRouterGate` in the same file picks this kernel when the caller holds the stored matrix, and `encodeMoeRotRouterGate` when it holds only the transposed one. Ask it for the launch and for the prewarm.
- The caller must place `enc.memoryBarrierBuffers()` before the call when `x_in` was written earlier in the same encoder.

## Exactness

- Router logits: lane `g` adds the products of `k = 64 g` to `64 g + 63` with `metal::fma`, and the 32 partial sums are added in ascending order.
- Shared gate: one `simd_sum` for each 256-element block, added in ascending block order.
- Math mode: `mlx_safe`.

## Tests

- `gpu-router-ek-parity: the stored [E, K] router writes the bits of the transposed one for M = 1..16` in `tests/gpu_served_dispatch_gate.zig` calls `runParity` in `tests/gpu_router_ek_gate.zig`. The inputs include sums that cancel: the BF16 round hides another order of adding for ordinary inputs.
- `gpu-router-ek-parity: a row has the same bits in a launch of 1 to 16 rows` checks each row against its own one-row launch.
- `gpu-router-ek-parity: a changed order of adding, sign or bound shows in the output it belongs to` runs six mutants, two of them on the order inside a lane.
- `moe_route_gate: ROT_ROUTER_GATE_EK_CONTRACT takes the stored [E, K] matrix and refuses the transposed one` and `moe_route_gate: selectRotRouterGate prefers the stored matrix for every row count` in `groups/nax_int8/src/moe_route_gate.zig`.

## Limits

- `K = 2048` and `E = 256` are fixed. `M` is 1 to 16 (`ROUTER_MAX_M`).
- Metal only.
