# attn_int8_vprep_core

Composable Apple Metal 3.2+ per-channel V INT8 quantization core (`AttnInt8VprepCore`, `D = 128`, `0 B` SMEM), ported from `src/dit/int8_attn_vprep.metal`. One simdgroup quantizes one `(kvh, row)` of contiguous `v [1, KVH, L, 128]` (BF16 or FP16) against per-channel absmax `vm [KVH, 128]` into `vi [1, KVH, L, 128]` int8.

## Graph

Graphs: `attn_int8_vprep_d128_bf16` and `attn_int8_vprep_d128_f16` (`groups/attn/src/graphs.zig`).

```mermaid
flowchart LR
  subgraph G["graph attn_int8_vprep_d128_{bf16,f16}"]
    ld["in slot<br/>AttnInt8VprepD128{Bf16,F16}Loader"]
    core["AttnInt8VprepCore<br/>MapCore (0 B SMEM)"]
    st["store slot<br/>AttnInt8VprepStore"]
    ld --> core --> st
  end
  v["v bf16/f16 [1, KVH, L, 128]"] --> ld
  vm["vm f32 [KVH, 128]"] --> ld
  st --> vi["vi int8 [1, KVH, L, 128]"]
```

## Dispatch & Exactness

- Grid: `(ceilDiv(kvh * L, 8), 1, 1)`, TG: `(256, 1, 1)` (8 simdgroups per TG).
- Zig dispatch: `encodeInt8Vprep` in `groups/attn/src/int8_attn.zig`.
- Math mode: `.mlx_safe`. 0-ULP bit-identical to v1 `src/dit/int8_attn_vprep.metal` (`msv_i8attn_vprep`).
