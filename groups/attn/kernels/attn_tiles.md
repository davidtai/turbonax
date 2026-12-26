# attn_tiles

Shared Apple Metal 4.0 NAX 16x16 cooperative tile primitives (`qs_attn::NAXFrag`, `qs_attn::NAXTile`, `Exp2SubOp`, `SumOp`, `MulOp`, `unpack_i64`) and KGDAG prologue markers (`AttnNaxTilePrologue`, `AttnNaxTileF16Prologue`, `AttnNaxTileI8Prologue`) used by `groups/attn/` NAX attention cores.

Adapted from Apple MLX `steel/{attn,gemm}/nax.h` and `steel/utils/integral_constant.h` (MIT, see `LICENSE-MIT` and `NOTICE`) via oMLX (`src/attention/nax_tiles.metal`).

```mermaid
flowchart LR
  pro["AttnNaxTile{Prologue,F16Prologue,I8Prologue}"] --> ld["Core Loader Slot"]
  ld --> core["AttnDenseNaxCore / AttnDenseNax256Q8Core / AttnLane*Core / AttnQkvMppCore / AttnFlashInt8D128Core"]
```
