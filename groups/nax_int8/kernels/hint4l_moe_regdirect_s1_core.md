# hint4l_moe_regdirect_s1_core

`Hint4lMoeRegdirectS1Core` is the composable Apple Metal 4.0 zero-SMEM register-direct HINT4L-G16 MoE Stage-1 SwiGLU core in `groups/nax_int8/`. It covers legacy plugin row `L277` (`hint4l_moe_regdirect_s1_swiglu`, `HINT4_MOE_MODE == 36`, `TILE_BM_T=32, BN_SG_T=16, NSG_T=4, GRID_SWAP_T=1`).

## Graph

Built from the KGDAG as a `MapCore` root (`tree.MapCore.initMinimalMetal`) with `Hint4lMoeRegdirectS1Loader` and `Hint4lMoeRegdirectS1Bf16Store` from `groups/nax_int8/kernels/hint4l_moe_regdirect_s1_core.qkh.hpp`, reusing `nax_int8/hint4l_lut_g16.qkh.hpp` and `nax_int8/hint4l_lut_g16_pair.qkh.hpp` (the core decodes with `tnx_hint4l_g16_decode4_pair`).

```mermaid
flowchart LR
  subgraph G["graph nax_int8_hint4l_moe_regdirect_s1_swiglu_bf16"]
    in["in slot<br/>Hint4lMoeRegdirectS1Loader"]
    core["MapCore kind<br/>Hint4lMoeRegdirectS1Core"]
    st["store slot<br/>Hint4lMoeRegdirectS1Bf16Store"]
    in --> core
    core --> st
  end
  x["xq i8, xs f32, rmap/tiles/tile_meta u32"] --> in
  w["w_q u8, w_m u64, ws f32"] --> in
  st --> y["act_sw bf16 [P, 512]"]
```

## Dispatch

- Grid: `(max_tiles, INTER / 32, 1)` threadgroups, Threadgroup: `(128, 1, 1)` (4 SGs/TG).
- Threadgroup memory: `0 B` (zero barriers, zero atomics).
- Zig dispatch: `encodeHint4lMoeRegdirectS1` in `groups/nax_int8/src/legacy_moe.zig`.

## Exactness

- Math mode: `mlx_safe`.
- 0-ULP identical register-direct `16x16x32` INT8 NAX MMA, dual-M-step weight reuse (`17..32` rows), and `lane^8` SwiGLU epilogue to `src/hint4l/moe.metal` (`HINT4_MOE_MODE == 36`).
