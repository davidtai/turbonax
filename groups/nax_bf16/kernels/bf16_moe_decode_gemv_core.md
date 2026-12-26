# BF16 3D MoE Decode GEMV Cores (`bf16_moe_decode_gemv_core`)

Composable Metal 4.0 KGDAG cores porting `src/w8a8/bf16_moe.metal` (`BF16_MOE_MODE == 1` and `BF16_MOE_MODE == 2` with optional shared-expert gate add) for dense BF16 3D MoE decode (`M = 1..4`).

## Graph Topology

```mermaid
flowchart LR
  subgraph Stage1["Bf16MoeDecodeS1SwigluCore (SMEM 0 B, TG 256)"]
    S1L["Bf16MoeS1IndU32Loader<br/>(x, w, inds: u32)"] --> S1C["Bf16MoeDecodeS1SwigluCore<br/>FC: K, INTER, K_TOP<br/>double-buffered vec&lt;bfloat,4&gt; + simd_sum"]
    S1C --> S1S["Bf16MoeS1SwigluStore<br/>bf16((g / (1 + exp(-g))) * u) -> act"]
  end

  subgraph Stage2["Bf16MoeDecodeS2WsumCore (SMEM 128 B, TG 256)"]
    S2L["Bf16MoeS2U32Bf16Loader<br/>(act, w_dn, inds: u32, scores: bf16)"] --> S2C["Bf16MoeDecodeS2WsumCore<br/>FC: K_OUT, INTER, TOPK<br/>INTER==512 fast path + general path"]
    S2C --> S2P["Bf16MoeS2PlainStore<br/>out = bf16(tok_acc)"]
    S2C --> S2Sh["Bf16MoeS2SharedBf16Store<br/>out = bf16(tok_acc + shared * sig(gate: bf16))"]
  end
```

## Contracts & Numerics

- **Math mode:** `.mlx_safe` (0-ULP bit-identical to `src/w8a8/bf16_moe.metal`).
- **Alignment:** `x`, `w`, `act`, `w_dn`: 8-byte aligned (`vec<bfloat, 4>`); `inds` (`u32`): 4-byte aligned; `scores`, `gate`, `shared`, `out` (`bf16`): 2-byte aligned.
- **Function constants (fail-closed):** S1 uses `0..2` (`K, INTER, K_TOP`); S2 uses `3..5` (`K_OUT, INTER, TOPK`).
- **Divisibility:** `K % 256 == 0 && K >= 256`, `INTER >= 1` (S1); `INTER % 256 == 0 && INTER >= 256` (S2 only), `K_OUT >= 1`, `TOPK >= 1`.
