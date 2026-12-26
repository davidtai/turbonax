# attn_int8_quant_core

Composable Apple Metal 3.2+ symmetric block INT8 quantizer core (`AttnInt8QuantCore`, `0 B` SMEM), ported from `src/dit/int8_attn_quant.metal`. Quantizes `[B, H, L, D]` BF16 or FP16 tensors per `ROWS`-row block with optional per-channel mean subtraction (`HAS_MEAN`), `DIVIDE` (`v / sc`) or reciprocal multiply (`v * (1 / sc)`), and both vectorized contiguous (`CONTIG = true, SG = 8`) and general strided (`CONTIG = false, SG = 1`) layouts.

## Graph

Graphs: `attn_int8_quant_{q1_d128,k32_d128_mean,q16_d128_mul,k32_d128_mul,q64_d256,k32_d256_mean}_{bf16,f16}` (12 graphs in `groups/attn/src/graphs.zig`).

```mermaid
flowchart LR
  subgraph G["graph attn_int8_quant_*_{bf16,f16}"]
    ld["in slot<br/>AttnInt8Quant*{Bf16,F16}Loader<br/>(D, ROWS, HAS_MEAN, DIVIDE, ElemT)"]
    core["AttnInt8QuantCore<br/>MapCore (0 B SMEM, 0 allocas)"]
    st["store slot<br/>AttnInt8QuantStore"]
    ld --> core --> st
  end
  x["x bf16/f16 [B, H, L, D]"] --> ld
  mean["mean bf16/f16 [B, H, D]"] --> ld
  st --> q["q int8 [B, H, L, D]"]
  st --> sc["scales f32 [B*H*nb]"]
```

## Dispatch & Exactness

- Grid: `(ceilDiv(B * H * ceilDiv(L, ROWS), sg_per_tg), 1, 1)`, TG: `(sg_per_tg * 32, 1, 1)` (`sg_per_tg = 8` when `contig`, `1` when strided).
- Uses `KEEP = (ROWS == 1)` so multi-row blocks re-read from L1 cache with zero private stack allocas and bit-identical arithmetic.
- Zig dispatch: `encodeInt8Quant` in `groups/attn/src/int8_attn.zig`.
- Math mode: `.mlx_safe`. Matches all 4 pinned FNV-1a hashes of v1 `nax_attention.zig:caseQuantizersPinned`, matches `groups/qsa` `Int8RowQuantCore` 0-ULP on `(D=128, ROWS=1, bf16)`, and matches v1 `msv_int8_quant_rows[_contig]` 0-ULP on all Inkling 2, DiT, and 256-Q8 arms.
