# moe_gather_x_core

`MoeGatherXCore` is the composable Apple Metal 4.0 MoE pre-gathered activation gather core in `groups/nax_int8/`. It covers legacy plugin row `L368` (`hint8_moe_gather_x`, `FUSED_MOE_MODE == 19`).

## Graph

Built from the KGDAG as a `MapCore` root (`tree.MapCore.initMinimalMetal`) with `MoeGatherXI8Loader` and `MoeGatherXI8Store` from `groups/nax_int8/kernels/moe_gather_x_core.qkh.hpp`.

```mermaid
flowchart LR
  subgraph G["graph nax_int8_moe_gather_x_i8"]
    in["in slot<br/>MoeGatherXI8Loader"]
    core["MapCore kind<br/>MoeGatherXCore"]
    st["store slot<br/>MoeGatherXI8Store"]
    in --> core
    core --> st
  end
  xq["xq i8 [M, K]"] --> in
  xs["xs f32 [KG, M]"] --> in
  rm["rmap u32 [P]"] --> in
  st --> xqs["xq_s i8 [P, K]"]
  st --> xss["xs_s f32 [KG, P]"]
```

## Dispatch

- Grid: `(ceil(P / 8), 1, 1)` threadgroups, Threadgroup: `(256, 1, 1)` (8 SGs = 8 rows/TG).
- Threadgroup memory: `32 B` (`uint s_src[8]`).
- Zig dispatch: `encodeMoeGatherX` in `groups/nax_int8/src/legacy_moe.zig`.

## Exactness

- Math mode: `mlx_safe`.
- Bit-identical gather of quantized activations and scales to `src/w8a8/hint8_moe_fused.metal` (`FUSED_MOE_MODE == 19`).
