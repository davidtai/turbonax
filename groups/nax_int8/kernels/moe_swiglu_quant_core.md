# moe_swiglu_quant_core

`MoeSwigluQuantCore` is the composable Apple Metal 4.0 standalone MoE fused `SwiGLU + SplitMix64 + FWHT-256 + Block-256 INT8 Quantize` core in `groups/nax_int8/`. It covers legacy plugin row `L370` (`hint8_moe_swiglu_quant`, `FUSED_MOE_MODE == 3`, `SWQ_4ROW=0, SWQ_FAST=0, SWQ_RPS=1`).

## Graph

Built from the KGDAG as a `MapCore` root (`tree.MapCore.initMinimalMetal`) with `MoeSwigluQuantBf16Loader` and `MoeSwigluQuantI8Store` from `groups/nax_int8/kernels/moe_swiglu_quant_core.qkh.hpp`.

```mermaid
flowchart LR
  subgraph G["graph nax_int8_moe_swiglu_quant_bf16"]
    in["in slot<br/>MoeSwigluQuantBf16Loader"]
    core["MapCore kind<br/>MoeSwigluQuantCore"]
    st["store slot<br/>MoeSwigluQuantI8Store"]
    in --> core
    core --> st
  end
  y1["y1 bf16 [R, 2*INTER]"] --> in
  st --> aq["act_q i8 [R, INTER]"]
  st --> as["act_s f32 [INTER/256, R]"]
```

## Dispatch

- Grid: `(R, 1, 1)` threadgroups, Threadgroup: `(256, 1, 1)` (8 SGs/TG).
- Threadgroup memory: `0 B`.
- Zig dispatch: `encodeMoeSwigluQuant` in `groups/nax_int8/src/legacy_moe.zig`.

## Exactness

- Math mode: `mlx_safe`.
- 0-ULP identical SiLU, SplitMix64 sign flip, FWHT-256, and symmetric INT8 quantization to `src/w8a8/hint8_moe_fused.metal` (`FUSED_MOE_MODE == 3`).
