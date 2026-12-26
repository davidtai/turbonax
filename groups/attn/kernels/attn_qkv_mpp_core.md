# attn_qkv_mpp_core

Composable Apple Metal 4.0 NAX packed-KV attention core (`AttnQkvMppCore`) for affine 4-bit and 8-bit KV caches (`DK = 256`, `PAGE = 32`, `GS in {32, 64, 128, 256}`, `MPAD in {8, 16, 24, 32, 40, 48, 56}`, `TQ in 1..8`, `T in {bfloat16, float16}`), ported from `src/attention/qkv_mpp.metal` (after Inco Splash Apache-2.0 and mlx-serve MIT).

Per 32-key page, threads dequantize affine K into threadgroup memory, run `Q @ K^T` via `execution_simdgroups<8>` `matmul2d` with register-hoisted `qT` (zero mixed device/threadgroup operands), update natural-log online softmax (`metal::exp`), dequantize V into the same tile, rescale the cooperative running output, and accumulate `P @ V`. Emits `(m_out, l_out, o_out)` f32 partials per split.

## Graph

Graphs: `attn_qkv_mpp_b{4,8}_m{8,16,24,32,40,48,56}_{bf16,f16}` (28 graphs in `groups/attn/src/graphs.zig`).

```mermaid
flowchart LR
  subgraph G["graph attn_qkv_mpp_b{4,8}_m{8..56}_{bf16,f16}"]
    pro["prologue<br/>AttnNaxTile{Prologue,F16Prologue}"]
    ld["in slot<br/>AttnQkvMppB{4,8}M{8..56}{Bf16,F16}Loader"]
    core["AttnQkvMppCore<br/>MapCore (SMEM: 18,528..31,392 B)"]
    st["store slot<br/>AttnQkvMppPartialStore"]
    pro --> ld --> core --> st
  end
  q["q [Hkv, MPAD, 256]"] --> ld
  kv["kq, ksc, kbi, vq, vsc, vbi"] --> ld
  st --> m["m_out f32 [Hkv, nsplit, MPAD]"]
  st --> l["l_out f32 [Hkv, nsplit, MPAD]"]
  st --> o["o_out f32 [Hkv, nsplit, MPAD, 256]"]
```

## Dispatch & Exactness

- Grid: `(1, h_kv, nsplit)`, TG: `(256, 1, 1)` (8 simdgroups).
- Static threadgroup SRAM: `roundUp16(16384 + 256*MPAD + 12*MPAD)` (`18,528 B` at `MPAD=8` up to `31,392 B <= 32 KiB` at `MPAD=56`). Zero private stack allocas.
- Zig dispatch: `encodeQkvMpp`, `splits`, `paddedRows` in `groups/attn/src/qkv_mpp.zig`.
- Math mode: `.mlx_safe`. 0-ULP bit-identical to v1 `src/attention/qkv_mpp.metal` (`msv_qkv_mpp`).
