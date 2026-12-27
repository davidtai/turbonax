# moe_add_shared_gate_core

`MoeAddSharedGateCore` is the composable Apple Metal 4.0 fused MoE Stage-2 cast + shared sigmoid gate + residual add core in `groups/nax_int8/`. It covers legacy plugin row `L366` (`hint8_moe_add_shared_gate`, `FUSED_MOE_MODE == 14`).

## Graph

Built from the KGDAG as a `MapCore` root (`tree.MapCore.initMinimalMetal`) with `MoeAddSharedGateF32Bf16Loader` and `MoeAddSharedGateBf16Store` from `groups/nax_int8/kernels/moe_add_shared_gate_core.qkh.hpp`.

```mermaid
flowchart LR
  subgraph G["graph nax_int8_moe_add_shared_gate_bf16"]
    in["in slot<br/>MoeAddSharedGateF32Bf16Loader"]
    core["MapCore kind<br/>MoeAddSharedGateCore"]
    st["store slot<br/>MoeAddSharedGateBf16Store"]
    in --> core
    core --> st
  end
  rt["routed f32 [M, K]"] --> in
  sh["shared bf16 [M, K]"] --> in
  gt["gate bf16 [M]"] --> in
  st --> out["out bf16 [M, K]"]
```

## Dispatch

- Grid: `(ceil((K / 8) / tg_x), M, 1)` threadgroups, Threadgroup: `(min(256, K / 8), 1, 1)`.
- Threadgroup memory: `0 B`.
- Zig dispatch: `encodeMoeAddSharedGate` in `groups/nax_int8/src/legacy_moe.zig`.

## Exactness

- Math mode: `mlx_safe`.
- 0-ULP identical sigmoid broadcast and `fma(shared, sigmoid(gate), routed)` to `src/w8a8/hint8_moe_fused.metal` (`FUSED_MOE_MODE == 14`).
