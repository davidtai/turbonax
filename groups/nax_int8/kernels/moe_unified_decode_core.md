# moe_unified_decode_core

`MoeUnifiedDecodeS1Core`, `MoeUnifiedMidFwht256Core`, and `MoeUnifiedDecodeS2WsumCore` are the unified Metal 4.0 MoE decode/verify cores across HINT8, HINT4L, and oQ4e packs (`TOPK = 8`, `MAX_EXPERTS = 256`). HINT8 and HINT4L run Form-2 (`M = 1..16`) through S1 -> MidFwht256 -> S2; oQ4e `M = 1` runs 2-launch S1 -> S2 (while oQ4e `M = 2..16` delegates to `turbonax_nax_bf16.moe_decode`).

## Graphs

Ten graphs in `groups/nax_int8/src/moe_unified_graphs.zig` (7 base + 3 fused-router Stage 1):

- **Stage 1 (`MoeUnifiedDecodeS1Core`):**
  - `nax_int8_moe_unified_decode_s1_hint8_bf16` (SMEM `0 B`, `.in = MoeHint8Decoder -> MoeHint8SharedDecoder`, `.store = MoeUnifiedS1SwF32Store -> Fwht256RotEpilogue`)
  - `nax_int8_moe_unified_decode_s1_hint4l_bf16` (SMEM `1024 B` `lut_tg[256]`, `.in = MoeHint4lDecoder -> MoeHint4lSharedI8Decoder`, `.store = MoeUnifiedS1SwF32Store -> Fwht256RotEpilogue`)
  - `nax_int8_moe_unified_decode_s1_oq4e_bf16` (SMEM `0 B`, `.in = MoeAffineQ4G64Decoder -> MoeAffineQ8G128SharedDecoder`, `.store = MoeUnifiedS1Oq4eStore -> Bf16IdentityEpilogue`)
- **Stage 1 with folded 0-ULP Router Softmax + Top-8 prologue (`MoeUnifiedDecodeS1Core` + `moe_router_topk_inline.qkh.hpp`):**
  - `nax_int8_moe_unified_decode_s1_router_hint8_bf16` (SMEM `0 B`, `MoeS1RouterHintPrologue`, descending order, exact match to `MoeRouterSoftmaxCore`)
  - `nax_int8_moe_unified_decode_s1_router_hint4l_bf16` (SMEM `1024 B` `lut_tg[256]`, `MoeS1RouterHintPrologue`, descending order, exact match to `MoeRouterSoftmaxCore`)
  - `nax_int8_moe_unified_decode_s1_router_oq4e_bf16` (SMEM `0 B`, `MoeS1RouterOq4ePrologue`, ascending order, exact match to `MoeRouterTopkMlxCore`)
- **Mid FWHT256 (`MoeUnifiedMidFwht256Core`, 0 B SMEM, HINT8/4L):**
  - `nax_int8_moe_unified_mid_fwht256_bf16` (`.in = MoeUnifiedMidSwF32Loader`, `.store = MoeUnifiedS1ActStore -> Fwht256RotEpilogue`)
- **Stage 2 (`MoeUnifiedDecodeS2WsumCore`):**
  - `nax_int8_moe_unified_decode_s2_hint8_bf16` (SMEM `64 B`)
  - `nax_int8_moe_unified_decode_s2_hint4l_bf16` (SMEM `1088 B`, includes 1024 B LUT)
  - `nax_int8_moe_unified_decode_s2_oq4e_bf16` (SMEM `800 B`)

```mermaid
flowchart LR
  subgraph S1["MoeUnifiedDecodeS1Core (3 graphs)"]
    x1["x_in BF16, inds U32<br/>routed + shared weights"]
    in1["in slot<br/>RoutedDecoder -> SharedDecoder"]
    c1["MoeUnifiedDecodeS1Core<br/>TG (32, 2, 1), 0 B / 1024 B HINT4L SMEM"]
    st1["store slot<br/>S1Store -> Epilogue"]
    y1["HINT8/4L: sw_out F32<br/>oQ4e: act_out + gate_out BF16"]
    x1 --> in1 --> c1 --> st1 --> y1
  end
  subgraph MID["MoeUnifiedMidFwht256Core (HINT8/4L)"]
    m1["sw_in F32 -> MoeUnifiedMidFwht256Core -> act_out BF16"]
  end
  subgraph S2["MoeUnifiedDecodeS2WsumCore (3 graphs)"]
    x2["act_in BF16, inds, scores, gate<br/>routed + shared down weights"]
    in2["in slot<br/>RoutedDecoder -> SharedDecoder"]
    c2["MoeUnifiedDecodeS2WsumCore"]
    st2["store slot<br/>MoeUnifiedBf16OutStore -> Bf16IdentityEpilogue"]
    y2["out BF16 [M, H]"]
    x2 --> in2 --> c2 --> st2 --> y2
  end
  y1 -->|HINT8/4L| m1 --> x2
  y1 -->|oQ4e direct| x2
```

## Inputs, outputs, and function constants

- **S1:** Core RO `x_in (bf16)`, `inds (u32)`; pack-specific routed + shared RO weights; WO `sw_out (f32)` (HINT8/4L) or `act_out (bf16), gate_out (bf16)` (oQ4e). Zero scalar params; Metal FCs: `0: k, 1: inter, 2: ns, 3: e, 4: m` (`m` omitted for oQ4e `M = 1`).
- **MidFwht256:** Slot 0 RO `sw_in (f32)`, slot 1 WO `act_out (bf16)`, slot 2 params `MoeUnifiedMidFwhtParams { m_rows }`; Metal FCs: `20: inter, 21: ns`.
- **S2:** Core RO `act_in (bf16)`, `inds (u32)`, `scores (bf16)`, `gate (bf16)`; pack-specific routed + shared down RO weights; WO `out (bf16)`. Zero scalar params; Metal FCs: `10: h, 11: inter, 12: ns, 13: e, 14: m`.

## Dispatch

- Dispatcher (`groups/nax_int8/src/moe_unified.zig`): `encodeMoeUnifiedDecodeS1` (`MOE_UNIFIED_S1_CONTRACT`), `encodeMoeUnifiedDecodeS1FusedRouter`, `encodeMoeUnifiedDecodeS2` (`MOE_UNIFIED_S2_CONTRACT`), `encodeMoeUnifiedVerify`, `prewarmMoeUnifiedPack`, `prewarmMoeUnifiedAll` (`MOE_UNIFIED_PREWARM_LIST` = 106 entries).
- S1 HINT8/4L (`M = 1..16`): grid `(M, ceilDiv(max(inter, ns), n_tile), 9)` (`n_tile = 8` HINT8, `2` HINT4L), TG `(32, 2, 1)`. S1 oQ4e (`M = 1`): grid `(ceilDiv(max(inter, ns), 4) + 1, 9, 1)`, TG `(32, 2, 1)`.
- MidFwht256: grid `(ceilDiv(max(inter, ns), 256), M * 9, 1)`, TG `(32, 1, 1)`.
- S2: HINT8 grid `(M, ceilDiv(H, 8), 1)`, TG `(32, 2, 1)`, SMEM `64 B`; HINT4L grid `(M, ceilDiv(H, 8), 1)`, TG `(32, 8, 1)`, SMEM `1088 B`; oQ4e grid `(ceilDiv(H, 2), 1, 1)`, TG `(32, 10, 1)` (8 routed + 2-warp K-split shared), SMEM `800 B`.

## Exactness and limits

- Math mode: `mlx_safe`. Zero LLVM AIR stack allocas (`allocas = 0`), zero runtime division.
- Pack-exact 0-ULP parity: HINT8 (8-lane routed + 16-lane GEMV-order shared), HINT4L (32-lane G16 LUT `TNX_MOEU_HINT4_LUT_G16_F32[256]` + double-buffered prefetch), oQ4e (MLX `qmv_fast` + `Sigmoid<bfloat>` + `col_reduce_topk8_bf16`).
- `TOPK == 8`, `MAX_EXPERTS == 256`, `M in 1..16`. Metal 4.0 only.

## Tests

- Host: `groups/nax_int8/src/moe_unified.zig` (5 unit tests) and `tools/turbonax_air_check.zig`.
- GPU: `tests/gpu_moe_unified_parity_gate.zig` (`zig build gpu-moe-unified-parity`).
