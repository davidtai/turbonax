# hc_smallm_silu_quant_rf_core

`HcSmallMSiluQuantRfCore` is the composable Apple Metal 4.0 Hyper-Connection small-M split-K partial reduction + SiLU + optional PLE injection + RF INT8 quantization core in `groups/hc/`. It covers legacy plugin rows `L245` (`inj`) and `L283` (`no_inj`) (`HC_MODE == 23`, `PART_F16=1`).

## Graph

Built from the KGDAG as a `MapCore` root (`tree.MapCore.initMinimalMetal`) with swappable injection loader hooks and `store` hooks from `groups/hc/kernels/hc_smallm_silu_quant_rf_core.qkh.hpp`.

```mermaid
flowchart LR
  subgraph G["graph hc_smallm_silu_quant_rf_{no_inj,inj}_bf16"]
    in["in slot<br/>HcSmallMSiluQuantRf*Loader"]
    core["MapCore kind<br/>HcSmallMSiluQuantRfCore"]
    st["store slot<br/>HcSmallMSiluQuantRfStore"]
    in --> core
    core --> st
  end
  part["part f16 [split_k, M, N_DOWN]"] --> in
  inj["inj bf16 [M, N_DOWN] (optional)"] --> in
  st --> actq["act_q i8 [M, N_DOWN]"]
  st --> acts["act_s f32 [M]"]
```

## Dispatch

- Grid: `(M, 1, 1)` threadgroups, Threadgroup: `(256, 1, 1)`.
- Threadgroup memory: `32 B`.
- Zig dispatch: `encodeHcSmallMSiluQuantRf` in `groups/hc/src/legacy_hc.zig`.

## Exactness

- Math mode: `mlx_safe`.
- 0-ULP identical split-K sum, SiLU, optional PLE injection, and INT8 row quantization to `src/qwen4/hc.metal` (`HC_MODE == 23`).
