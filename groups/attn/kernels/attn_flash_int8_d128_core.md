# attn_flash_int8_d128_core

Composable Apple Metal 4.0 NAX general bidirectional Flash-INT8 SDPA core (`AttnFlashInt8D128Core`, `D = 128`, `BK = 32`, `SM = 16`, `NSG = 4`, `0 B` SMEM), ported from `src/dit/int8_attn.metal` (SageAttention recipe for media DiTs). Both `Q @ K^T` (`16x32x128`) and `P @ V` (`16x128x32`) run on the NAX INT8 tensor unit with register-resident `qT` and `pT` cooperative tensors (`0` mixed device/threadgroup `matmul2d` operands).

## Graph

Graphs: `attn_flash_int8_d128_bf16` and `attn_flash_int8_d128_f16` (`groups/attn/src/graphs.zig`).

```mermaid
flowchart LR
  subgraph G["graph attn_flash_int8_d128_{bf16,f16}"]
    pro["prologue<br/>AttnNaxTileI8Prologue"]
    ld["in slot<br/>AttnFlashInt8D128QkvLoader"]
    core["AttnFlashInt8D128Core<br/>MapCore (0 B SMEM)"]
    st["store slot<br/>AttnFlashInt8{Bf16,F16}Store"]
    pro --> ld --> core --> st
  end
  qkv["qi, ki, vi int8 + qs, ks, vm f32"] --> ld
  st --> out["out bf16/f16 [LQ, H * 128]"]
```

## Dispatch & Exactness

- Grid: `(ceilDiv(LQ, 64), H, 1)`, TG: `(128, 1, 1)` (4 simdgroups).
- Static threadgroup SRAM: `0 B`. Zero private stack allocas.
- Zig dispatch: `encodeFlashInt8D128` in `groups/attn/src/int8_attn.zig` (refuses `L < 32` or `H % KVH != 0`).
- Math mode: `.mlx_safe`. 0-ULP bit-identical to v1 `src/dit/int8_attn.metal` (`msv_i8attn`).
