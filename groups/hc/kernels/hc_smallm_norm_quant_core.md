# hc_smallm_norm_quant_core

`HcSmallMNormQuantCore` is the composable Apple Metal 4.0 Hyper-Connection small-M fused `RMSNorm + H256 FWHT + INT8 Quantize` core in `groups/hc/`. It covers legacy plugin rows `L280`, `L281`, `L282`, and the base `n_down=16` variant (`HC_MODE == 21`).

## Graph

Built from the KGDAG as a `MapCore` root (`tree.MapCore.initMinimalMetal`) with swappable `in` loader/variant hooks and `store` output hooks from `groups/hc/kernels/hc_smallm_norm_quant_core.qkh.hpp`, reusing `hc/hc_fwht256.qkh.hpp`.

```mermaid
flowchart LR
  subgraph G["graph hc_smallm_norm_quant_*_bf16"]
    in["in slot<br/>HcSmallMNormQuant*Loader"]
    core["MapCore kind<br/>HcSmallMNormQuantCore"]
    st["store slot<br/>HcSmallMNormQuantStore"]
    in --> core
    core --> st
  end
  h["h bf16 [M, 4, H]"] --> in
  w["w bf16 [H]"] --> in
  st --> hq["h_q i8 [M, 4*H]"]
  st --> hs["h_s f32 [M]"]
```

## Dispatch

- Grid: `(M, 1, 1)` threadgroups, Threadgroup: `(256, 1, 1)`.
- Threadgroup memory: `32 B` (`float sg_ss[8]`).
- Zig dispatch: `encodeHcSmallMNormQuant` in `groups/hc/src/legacy_hc.zig`.

## Exactness

- Math mode: `mlx_safe`.
- 0-ULP identical arithmetic, reduction order, and SplitMix64+FWHT256 scaling to `src/qwen4/hc.metal` (`HC_MODE == 21`).
