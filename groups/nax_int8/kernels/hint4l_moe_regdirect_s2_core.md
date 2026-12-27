# hint4l_moe_regdirect_s2_core

`Hint4lMoeRegdirectS2Core` is the composable Apple Metal 4.0 zero-SMEM register-direct HINT4L-G16 MoE Stage-2 Sorted core in `groups/nax_int8/`. It covers legacy plugin row `L278` (`hint4l_moe_regdirect_s2_sorted`, `HINT4_MOE_MODE == 37`, `TILE_BM_T=32, BN_SG_T=16, NSG_T=4, GRID_SWAP_T=1`).

## Graph

Built from the KGDAG as a `MapCore` root (`tree.MapCore.initMinimalMetal`) with `Hint4lMoeRegdirectS2Loader` and `Hint4lMoeRegdirectS2Bf16Store` from `groups/nax_int8/kernels/hint4l_moe_regdirect_s2_core.qkh.hpp`, reusing `nax_int8/hint4l_lut_g16.qkh.hpp` and `nax_int8/hint4l_lut_g16_pair.qkh.hpp` (the core decodes with `tnx_hint4l_g16_decode4_pair`).

```mermaid
flowchart LR
  subgraph G["graph nax_int8_hint4l_moe_regdirect_s2_sorted_bf16"]
    in["in slot<br/>Hint4lMoeRegdirectS2Loader"]
    core["MapCore kind<br/>Hint4lMoeRegdirectS2Core"]
    st["store slot<br/>Hint4lMoeRegdirectS2Bf16Store"]
    in --> core
    core --> st
  end
  x["act_q i8, act_s f32, tiles/tile_meta/sorted_pair u32, scores bf16"] --> in
  w["w_dn_q u8, w_dn_m u64, ws_dn f32"] --> in
  st --> y["y2_sorted bf16 [P, 2048]"]
```

## Dispatch

- Grid: `(max_tiles, N_OUT / 64, 1)` threadgroups, Threadgroup: `(128, 1, 1)` (4 SGs/TG).
- Threadgroup memory: `0 B` (zero barriers, zero atomics).
- Zig dispatch: `encodeHint4lMoeRegdirectS2` in `groups/nax_int8/src/legacy_moe.zig`.

## Exactness

- Math mode: `mlx_safe`.
- 0-ULP identical register-direct `16x16x32` INT8 NAX MMA, dual-M-step weight reuse (`17..32` rows), and score-weighted epilogue to `src/hint4l/moe.metal` (`HINT4_MOE_MODE == 37`).
