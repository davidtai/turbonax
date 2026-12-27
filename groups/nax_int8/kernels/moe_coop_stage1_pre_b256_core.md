# moe_coop_stage1_pre_b256_core

`MoeCoopStage1PreB256Core` is the composable Apple Metal 4.0 pre-gathered cooperative B256 MoE Stage-1 + SwiGLU + FWHT-256 + INT8 quantize core in `groups/nax_int8/`. It covers legacy plugin row `L367` (`hint8_moe_coop_stage1_pre_b256`, `FUSED_MOE_MODE == 20`, `HALF_REG=1, BM_SUB=32, BM_IN=64, BN_T=256`).

## Graph

Built from the KGDAG as a `MapCore` root (`tree.MapCore.initMinimalMetal`) with `MoeCoopStage1PreB256Loader` and `MoeCoopStage1PreB256Store` from `groups/nax_int8/kernels/moe_coop_stage1_pre_b256_core.qkh.hpp`, reusing `nax_int8/moe_coop_stage1_b256_core.qkh.hpp` and `hc/hc_fwht256.qkh.hpp`.

```mermaid
flowchart LR
  subgraph G["graph nax_int8_moe_coop_stage1_pre_b256"]
    in["in slot<br/>MoeCoopStage1PreB256Loader"]
    core["MapCore kind<br/>MoeCoopStage1PreB256Core"]
    st["store slot<br/>MoeCoopStage1PreB256Store"]
    in --> core
    core --> st
  end
  x["xq i8, xs f32 (pre-gathered)"] --> in
  w["w_gu i8, ws_gu f32, tiles/tcount u32"] --> in
  st --> aq["act_q i8 [P, 512]"]
  st --> as["act_s f32 [2, P]"]
```

## Dispatch

- Grid: `(INTER / 256, max_tiles * 2, 1)` threadgroups (`TILE_X=0, SUB_N=2`), Threadgroup: `(256, 1, 1)` (8 SGs/TG).
- Threadgroup memory: `25,600 B` (`s_gate` 16,384 B + `hr_sx`/`hr_sw` 9,216 B, aliased with `s_ot`).
- Zig dispatch: `encodeMoeCoopStage1PreB256` in `groups/nax_int8/src/legacy_moe.zig`.

## Exactness

- Math mode: `mlx_safe`.
- 0-ULP identical `32x256x256` NAX INT8 Gate/Up, BF16 gate staging, fast SiLU, and FWHT-256 quant epilogue to `src/w8a8/hint8_moe_fused.metal` (`FUSED_MOE_MODE == 20`).
