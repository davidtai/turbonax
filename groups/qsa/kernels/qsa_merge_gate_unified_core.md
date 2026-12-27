# `qsa_merge_gate_unified_core.qkh.hpp`

Unified attention merge+gate and standalone attention gate epilogue cores for Qwen 4 decode and speculative verify (`M = 1..8` per launch, sliced for `M = 9..16`), plus shared attention output store hooks (`BF16`, fused `FWHT-256` rotation, and fused `FWHT-256 + INT8` quantization).

## Overview

- **Cores**:
  - `QsaDecodeMergeGateCore`: reduces `ns` split-K attention partials (`partials`, `lse`), applies the attention output gate, and stores via the configured output epilogue.
  - `AttnGateEpilogueUnifiedCore`: applies the attention output gate directly to a pre-merged `[M, 16, 256]` attention output and stores via the configured output epilogue.
- **Shared helpers & hooks**:
  - `QsaUnifiedGateHelper`, `AttnOutBf16Store`, `AttnOutFwht256RotStore`, `AttnOutFwht256QuantI8Store`
  - `QsaDecodeMergeGateLoader`, `AttnGateEpilogueLoader`
- **Graphs** (`groups/qsa/src/unified_graphs.zig`):
  - `qsa_decode_merge_gate_bf16` (`SMEM = 528 B`)
  - `qsa_decode_merge_gate_rot_bf16` (`SMEM = 1040 B`)
  - `qsa_attn_gate_epi_bf16` (`SMEM = 0 B`)
  - `qsa_attn_gate_epi_rot_bf16` (`SMEM = 0 B`)
  - `qsa_attn_gate_epi_quant_i8` (`SMEM = 0 B`)
- **Dispatch** (`groups/qsa/src/qsa_unified.zig`):
  - `encodeDecodeMergeGate` (`DECODE_MERGE_GATE_CONTRACT`)
  - `encodeAttnGateEpilogue` (`ATTN_GATE_EPI_CONTRACT`)
- **Numeric invariants**: `mlx_safe`, 0 private stack allocas, `QsReductionOrder::kQsaMergeGateSimd32` (row-invariant reduction across `M = 1..8`).

## Dataflow

```mermaid
flowchart LR
    subgraph MergeGate["Decode Merge + Gate"]
        P["partials + lse + gate"] --> ML["QsaDecodeMergeGateLoader"]
        ML --> MC["QsaDecodeMergeGateCore<br/>Grid (16, M, 1), TG (256, 1, 1)"]
        MC --> MS["AttnOutBf16Store / AttnOutFwht256RotStore"]
        MS --> MY["y BF16 [M, 4096]"]
    end
    subgraph GateEpi["Standalone Gate Epilogue"]
        A["attn_out + gate"] --> EL["AttnGateEpilogueLoader"]
        EL --> EC["AttnGateEpilogueUnifiedCore<br/>Grid (16, ceil(M/rpt), 1), TG (32*rpt, 1, 1)"]
        EC --> ES["AttnOut{Bf16,Fwht256Rot,Fwht256QuantI8}Store"]
        ES --> EY["y BF16 [M, 4096] or (I8, F32 scales)"]
    end
```

## Contract & ABI

### Function Constants

| Slot | Name | Domain / Role |
|---:|---|---|
| 0 | `tnx_fc_qsa_q_stride` | `4096`, `8192`, or `9856` — stride for packed gate extraction |
| 1 | `tnx_fc_qsa_gate_mode` | `0` = no gate, `1` = separate gate buffer, `2` = packed gate in joined projection |
| 2 | `tnx_fc_qsa_mg_ns` | `1..128` split-K count for `QsaDecodeMergeGateCore` (specialized unroll for `64` and `65`) |
| 4 | `tnx_fc_qsa_ge_rpt` | `1` or `8` rows per threadgroup for `AttnGateEpilogueUnifiedCore` |

### Launch Geometry & SMEM

| Graph | Grid | Threadgroup | Static SMEM |
|---|---|---|---:|
| `qsa_decode_merge_gate_bf16` | `(16, M, 1)` | `(256, 1, 1)` | `528 B` |
| `qsa_decode_merge_gate_rot_bf16` | `(16, M, 1)` | `(256, 1, 1)` | `1040 B` |
| `qsa_attn_gate_epi_{bf16,rot_bf16,quant_i8}` | `(16, ceilDiv(M, rpt), 1)` | `(32 * rpt, 1, 1)` | `0 B` |

## Verification

- Contract, FC-domain, and dispatch tests in `groups/qsa/src/qsa_unified.zig`.
- Bit-exact multi-M (`M = 1..16`) and cross-epilogue parity in `gpu-qsa-unified-parity`.
