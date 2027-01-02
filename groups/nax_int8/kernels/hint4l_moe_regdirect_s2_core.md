# hint4l_moe_regdirect_s2_core

`Hint4lMoeRegdirectS2Core` is the composable Apple Metal 4.0 zero-SMEM register-direct MoE Stage-2 Sorted core in `groups/nax_int8/`. It covers legacy plugin row `L278` (`hint4l_moe_regdirect_s2_sorted`, `HINT4_MOE_MODE == 37`, `TILE_BM_T=32, BN_SG_T=16, NSG_T=4, GRID_SWAP_T=1`) and serves `HINT4L` (`Hint4lMoeRegdirectS2Loader`, `w_dn_m [E, 2048, 2] u64`), `HINT4v2` (`Hint4v2S16D16MoeRegdirectS2Loader`, `hint4v2-g16-m8`, `w_dn_m [E, 2048, 32] u8`), and the `b256-plane` HINTv2 formats (`Hint5v2S16D16MoeRegdirectS2Loader`, `Hint6v2S16D16MoeRegdirectS2Loader`, `Hint3v2S16D16MoeRegdirectS2Loader`, `Hint2v2G8M5MoeRegdirectS2Loader`) via a zero-overhead `LoaderT` slot.

## Graph

Built from the KGDAG as a `MapCore` root (`tree.MapCore.initMinimalMetal`) with a format-specific loader (`Hint4lMoeRegdirectS2Loader`, `Hint4v2S16D16MoeRegdirectS2Loader`, or `Hint{5v2S16D16,6v2S16D16,3v2S16D16,2v2G8M5}MoeRegdirectS2Loader`) and `Hint4lMoeRegdirectS2Bf16Store` from `groups/nax_int8/kernels/hint4l_moe_regdirect_s2_core.qkh.hpp`, reusing `nax_int8/hint4l_lut_g16.qkh.hpp`, `nax_int8/hint4l_lut_g16_pair.qkh.hpp`, and `nax_int8/hint4v2_halfbits_decode.qkh.hpp`.

```mermaid
flowchart LR
  subgraph G["graphs nax_int8_hint{4l,4v2_s16d16,5v2_s16d16,6v2_s16d16,3v2_s16d16,2v2_g8m5}_moe_regdirect_s2_sorted_bf16"]
    in["in slot<br/>Hint{4l,4v2S16D16,5v2S16D16,6v2S16D16,3v2S16D16,2v2G8M5}MoeRegdirectS2Loader"]
    core["MapCore kind<br/>Hint4lMoeRegdirectS2Core"]
    st["store slot<br/>Hint4lMoeRegdirectS2Bf16Store"]
    in --> core
    core --> st
  end
  x["act_q i8, act_s f32, tiles/tile_meta/sorted_pair u32, scores bf16"] --> in
  w["w_dn_q u8, w_dn_m u64 (HINT4L) / u8 (HINTv2), ws_dn f32"] --> in
  st --> y["y2_sorted bf16 [P, 2048]"]
```

## Dispatch

- Grid: `(max_tiles, N_OUT / 64, 1)` threadgroups, Threadgroup: `(128, 1, 1)` (4 SGs/TG).
- Threadgroup memory: `0 B` (zero barriers, zero atomics; `HINT4v2` / `HINT5v2` / `HINT6v2` / `HINT3v2` / `HINT2v2` emit zero private stack allocas).
- Zig dispatch: `encodeHint4lMoeRegdirectS2`, `encodeHint4v2MoeRegdirectS2`, and `encodeHintV2MoeRegdirectS2` (switch-gated, off by default for 5v2/6v2/3v2/2v2) in `groups/nax_int8/src/legacy_moe.zig`.

## Exactness

- Math mode: `mlx_safe`.
- `HINT4L`: byte-for-byte identical LLVM AIR and 0-ULP identical output to `src/hint4l/moe.metal` (`HINT4_MOE_MODE == 37`).
- `HINT4v2` / `HINT5v2` / `HINT6v2` / `HINT3v2` / `HINT2v2`: 0-ULP bit-exact weight decode against `encodeHint4v2Unpack` + `f64` INT8 NAX / score-weighted epilogue oracle.
