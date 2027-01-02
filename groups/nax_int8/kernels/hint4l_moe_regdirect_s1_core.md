# hint4l_moe_regdirect_s1_core

`Hint4lMoeRegdirectS1Core` is the composable Apple Metal 4.0 zero-SMEM register-direct MoE Stage-1 SwiGLU core in `groups/nax_int8/`. It covers legacy plugin row `L277` (`hint4l_moe_regdirect_s1_swiglu`, `HINT4_MOE_MODE == 36`, `TILE_BM_T=32, BN_SG_T=16, NSG_T=4, GRID_SWAP_T=1`) and serves `HINT4L` (`Hint4lMoeRegdirectS1Loader`, `w_m [E, 1024, 8] u64`), `HINT4v2` (`Hint4v2S16D16MoeRegdirectS1Loader`, `hint4v2-g16-m8`, `w_m [E, 1024, 128] u8`), and the `b256-plane` HINTv2 formats (`Hint5v2S16D16MoeRegdirectS1Loader`, `Hint6v2S16D16MoeRegdirectS1Loader`, `Hint3v2S16D16MoeRegdirectS1Loader`, `Hint2v2G8M5MoeRegdirectS1Loader`) via a zero-overhead `LoaderT` slot.

## Graph

Built from the KGDAG as a `MapCore` root (`tree.MapCore.initMinimalMetal`) with a format-specific loader (`Hint4lMoeRegdirectS1Loader`, `Hint4v2S16D16MoeRegdirectS1Loader`, or `Hint{5v2S16D16,6v2S16D16,3v2S16D16,2v2G8M5}MoeRegdirectS1Loader`) and `Hint4lMoeRegdirectS1Bf16Store` from `groups/nax_int8/kernels/hint4l_moe_regdirect_s1_core.qkh.hpp`, reusing `nax_int8/hint4l_lut_g16.qkh.hpp`, `nax_int8/hint4l_lut_g16_pair.qkh.hpp`, and `nax_int8/hint4v2_halfbits_decode.qkh.hpp`.

```mermaid
flowchart LR
  subgraph G["graphs nax_int8_hint{4l,4v2_s16d16,5v2_s16d16,6v2_s16d16,3v2_s16d16,2v2_g8m5}_moe_regdirect_s1_swiglu_bf16"]
    in["in slot<br/>Hint{4l,4v2S16D16,5v2S16D16,6v2S16D16,3v2S16D16,2v2G8M5}MoeRegdirectS1Loader"]
    core["MapCore kind<br/>Hint4lMoeRegdirectS1Core"]
    st["store slot<br/>Hint4lMoeRegdirectS1Bf16Store"]
    in --> core
    core --> st
  end
  x["xq i8, xs f32, rmap/tiles/tile_meta u32"] --> in
  w["w_q u8, w_m u64 (HINT4L) / u8 (HINTv2), ws f32"] --> in
  st --> y["act_sw bf16 [P, 512]"]
```

## Dispatch

- Grid: `(max_tiles, INTER / 32, 1)` threadgroups, Threadgroup: `(128, 1, 1)` (4 SGs/TG).
- Threadgroup memory: `0 B` (zero barriers, zero atomics, zero stack allocas).
- Zig dispatch: `encodeHint4lMoeRegdirectS1`, `encodeHint4v2MoeRegdirectS1`, and `encodeHintV2MoeRegdirectS1` (switch-gated, off by default for 5v2/6v2/3v2/2v2) in `groups/nax_int8/src/legacy_moe.zig`.

## Exactness

- Math mode: `mlx_safe`.
- `HINT4L`: byte-for-byte identical LLVM AIR and 0-ULP identical output to `src/hint4l/moe.metal` (`HINT4_MOE_MODE == 36`).
- `HINT4v2` / `HINT5v2` / `HINT6v2` / `HINT3v2` / `HINT2v2`: 0-ULP bit-exact weight decode against `encodeHint4v2Unpack` + `f64` INT8 NAX / SwiGLU oracle.
