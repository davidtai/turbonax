# hc_smallm_down_splitk_core

`HcSmallMDownSplitKCore` is the composable Apple Metal 4.0 Hyper-Connection small-M split-K INT8 down-projection core in `groups/hc/`. It covers legacy plugin rows `L268`, `L269`, and `L307` (`HC_MODE == 22`, `PART_F16=1`, `BM in {32, 64}`, runtime `split_k`).

## Graph

Built from the KGDAG as a `MapCore` root (`tree.MapCore.initMinimalMetal`) with swappable `BM` loader hooks and `store` partial hooks from `groups/hc/kernels/hc_smallm_down_splitk_core.qkh.hpp`.

```mermaid
flowchart LR
  subgraph G["graph hc_smallm_down_splitk_bm{32,64}_bf16"]
    in["in slot<br/>HcSmallMDownSplitKBm*Loader"]
    core["MapCore kind<br/>HcSmallMDownSplitKCore"]
    st["store slot<br/>HcSmallMDownSplitKStore"]
    in --> core
    core --> st
  end
  hq["h_q i8 [M, 4*H]"] --> in
  hs["h_s f32 [M]"] --> in
  wq["w_q i8 [N_DOWN, 4*H]"] --> in
  ws["w_s f32 [N_DOWN]"] --> in
  st --> part["part f16 [split_k, M, N_DOWN]"]
```

## Dispatch

- Grid: `(split_k, ceil(M / BM), 1)` threadgroups, Threadgroup: `(256, 1, 1)`.
- Threadgroup memory: `16,384 B` (staged `h_q` tile + `w_q` tile).
- Zig dispatch: `encodeHcSmallMDownSplitK` in `groups/hc/src/legacy_hc.zig`.

## Exactness

- Math mode: `mlx_safe`.
- 0-ULP identical NAX `int8 -> int32` accumulation and fp16 partial output to `src/qwen4/hc.metal` (`HC_MODE == 22`).
