# hc_norm_rot_down_core

`HcNormRotDownCore` is the composable Apple Metal 4.0 Hyper-Connection L1 fused `RMSNorm + H256 FWHT + Down-Projection` decode/small-M core in `groups/hc/`. It covers legacy plugin rows `L144`, `L196`, `L346`, and `L749` (`HC_MODE == 8`, `DEC_V2=1, L1_V3=0, NSG=4, ROWS_SG=2, KSPLIT=1`, `BM in {1, 2}`, `WRITE_NORM in {0, 1}`).

## Graph

Built from the KGDAG as a `MapCore` root (`tree.MapCore.initMinimalMetal`) with swappable `(BM, WRITE_NORM)` loader and store hooks from `groups/hc/kernels/hc_norm_rot_down_core.qkh.hpp`, reusing `hc/hc_fwht256.qkh.hpp`.

```mermaid
flowchart LR
  subgraph G["graph hc_norm_rot_down_bm{1,2}_{no_write,write}_bf16"]
    in["in slot<br/>HcNormRotDown*Loader"]
    core["MapCore kind<br/>HcNormRotDownCore"]
    st["store slot<br/>HcNormRotDown*Store"]
    in --> core
    core --> st
  end
  h["h bf16 [M, 4, H]"] --> in
  w["w bf16 [H]"] --> in
  wdq["w_down_q i8 [N_DOWN, 4*H]"] --> in
  wds["w_down_s f32 [N_DOWN]"] --> in
  st --> y["y bf16 [M, N_DOWN]"]
  st --> hn["h_norm bf16 [M, 4, H] (optional)"]
```

## Dispatch

- Grid: `(ceil(N_DOWN / 8), ceil(M / BM), 1)` threadgroups, Threadgroup: `(128, 1, 1)` (4 SGs/TG).
- Threadgroup memory: `BM * 16 B` (`sg_ss`) + `BM * 16,384 B` (staged rotated float blocks).
- Zig dispatch: `encodeHcNormRotDown` in `groups/hc/src/legacy_hc.zig`.

## Exactness

- Math mode: `mlx_safe`.
- 0-ULP identical 4-SG/2-row reduction order to `src/qwen4/hc.metal` (`HC_MODE == 8`, `NSG=4, ROWS_SG=2`).
