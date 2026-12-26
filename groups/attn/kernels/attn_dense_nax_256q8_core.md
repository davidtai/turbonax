# attn_dense_nax_256q8_core

Composable Apple Metal 4.0 NAX 256-wide INT8 Q/K prefill attention core (`AttnDenseNax256Q8Core`) for `DK = DV = 256`, `WM = 4 (BQ = 64)`, `WN = 2 (TG = 256)`, `QT = int8_t`, and `T in {bfloat16, float16}` (SageAttention `--int8-qk` prefill path). Computes `Q @ K^T` on the NAX INT8 tensor unit in `int32`, applies per-Q-tile and per-32-key-block float32 scales, and runs `P @ V` in `T`.

## Graph

Graphs: `attn_dense_nax_256q8_wm4_bf16` and `attn_dense_nax_256q8_wm4_f16` (`groups/attn/src/graphs.zig`).

```mermaid
flowchart LR
  subgraph G["graph attn_dense_nax_256q8_wm4_{bf16,f16}"]
    pro["prologue<br/>AttnNaxTileI8Prologue"]
    ld["in slot<br/>AttnDenseNax256Q8Wm4{Bf16,F16}Loader"]
    epi["epilogue<br/>AttnCausalWindowScoreI8Hook"]
    core["AttnDenseNax256Q8Core<br/>MapCore (SMEM: 16,384 B)"]
    st["store slot<br/>AttnDenseNax256Q8{Bf16,F16}Store"]
    pro --> ld --> epi --> core --> st
  end
  qi["qi int8 [B,H,qL,256]"] --> ld
  ki["ki int8 [B,HKV,kL,256]"] --> ld
  qs["qs f32 [B*H*NQ]"] --> ld
  ks["ks f32 [B*HKV*NK]"] --> ld
  v["v bf16/f16 [B,HKV,kL,256]"] --> ld
  st --> out["out bf16/f16 [B,qL,H,256]"]
```

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `qi` | int8 | `[B, H, qL, 256]` | Row-contiguous quantized queries (`AttnInt8QuantCore` `q64_d256`). |
| `ki` | int8 | `[B, HKV, kL, 256]` | Row-contiguous mean-removed quantized keys (`k32_d256_mean`). |
| `qs`, `ks` | f32 | `[B*H*NQ]`, `[B*HKV*NK]` | Per-64-row Q tile and per-32-key K block scales. |
| `v` | bf16 / f16 | `[B, HKV, kL, 256]` | Arbitrary 3D strides (`v_str0..2`). |
| `sinks`, `state_in` | bf16/f16, f32 | 1-elem dummy | Reserved pass/sink bindings. |
| `out` | bf16 / f16 | `[B, qL, H, 256]` | Written via `o_str0..2`. |

## Dispatch & Exactness

- Grid: `(ceilDiv(qL, 64), H, B)`, TG: `(256, 1, 1)` (8 simdgroups = `WM=4 x WN=2`).
- Static threadgroup SRAM: `16,384 B`. Zero private stack allocas.
- Zig dispatch: `encodeDenseNax256Q8` in `groups/attn/src/nax_attention.zig` (refuses `qL < 64`).
- Math mode: `.mlx_safe`. 0-ULP bit-identical to v1 `src/attention/nax_attention_256q8_entry.metal` (`msv_nax_attn_256_q8`).
