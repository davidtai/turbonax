# hc_silu_rot_up_mix2_core

`HcSiluRotUpMix2Core` is the composable Apple Metal 4.0 Hyper-Connection L2 fused `SiLU + H256 FWHT + Up-Projection + 2-Stage Residual Mix` core in `groups/hc/`. It covers legacy plugin rows `L44`, `L61`, `L205`, and `L225` (`HC_MODE == 3`, `UP_VEC=1, UP_JHS=1, NSG=8, COL_SG=1, DEC_V2=1`, `BM in {1, 4}`, `INJ in {0, 1}`).

## Graph

Built from the KGDAG as a `MapCore` root (`tree.MapCore.initMinimalMetal`) with swappable `(BM, INJ)` loader hooks and `store` hooks from `groups/hc/kernels/hc_silu_rot_up_mix2_core.qkh.hpp`, reusing `hc/hc_fwht256.qkh.hpp`.

```mermaid
flowchart LR
  subgraph G["graph hc_silu_rot_up_mix2_bm{1,4}_{no_inj,inj}_bf16"]
    in["in slot<br/>HcSiluRotUpMix2*Loader"]
    core["MapCore kind<br/>HcSiluRotUpMix2Core"]
    st["store slot<br/>HcSiluRotUpMix2Store"]
    in --> core
    core --> st
  end
  d["down bf16 [M, N_DOWN]"] --> in
  h["h bf16 [M, 4, H]"] --> in
  wuq["w_up_q i8 [20, N_DOWN]"] --> in
  wus["w_up_s f32 [20]"] --> in
  st --> hmix["h_mix bf16 [M, 4, H]"]
  st --> hred["h_red bf16 [M, H]"]
```

## Dispatch

- Grid: `(ceil(H / 8), ceil(M / BM), 1)` threadgroups, Threadgroup: `(256, 1, 1)` (8 SGs/TG).
- Threadgroup memory: `BM * (N_DOWN * 4 + 20 * 4)` B (`<= 16 KiB`).
- Zig dispatch: `encodeHcSiluRotUpMix2` in `groups/hc/src/legacy_hc.zig`.

## Exactness

- Math mode: `mlx_safe`.
- 0-ULP identical 8-lane (`^1,^2,^4`) output reduction order to `src/qwen4/hc.metal` (`HC_MODE == 3`, `COL_SG=1`).
