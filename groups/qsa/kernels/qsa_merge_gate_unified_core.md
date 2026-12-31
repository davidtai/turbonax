# `qsa_merge_gate_unified_core.qkh.hpp`

Unified attention merge+gate (`M = 1..8` per launch, sliced for `M = 9..16`; with `many_requests`, up to 2,048 rows of many requests in one launch) and standalone attention gate epilogue (`M` up to `MAX_PREFILL_ROWS = 65536`, unsliced) cores for Qwen 4, plus shared attention output store hooks (`BF16` and fused `FWHT-256` rotation).

## Overview

- **Cores**:
  - `QsaDecodeMergeGateCore`: reduces `ns` split-K attention partials (`pacc`, `pml`), applies the attention output gate, and stores via the configured output epilogue.
  - `AttnGateEpilogueUnifiedCore`: applies the attention output gate directly to a pre-merged `[1, 16, M, 256]` attention output and stores via the configured output epilogue.
- **Shared helpers & hooks**:
  - `QsaUnifiedGateHelper`, `AttnOutBf16Store`, `AttnOutFwht256RotStore`
  - `QsaDecodeMergeGateLoader`, `AttnGateEpilogueLoader`
- **Graphs** (`groups/qsa/src/unified_graphs.zig`):
  - `qsa_decode_merge_gate_bf16` (`SMEM = 528 B`)
  - `qsa_decode_merge_gate_rot_bf16` (`SMEM = 1040 B`)
  - `qsa_attn_gate_epi_bf16` (`SMEM = 0 B`)
  - `qsa_attn_gate_epi_rot_bf16` (`SMEM = 0 B`)
- **Dispatch** (`groups/qsa/src/qsa_unified.zig`):
  - `encodeDecodeMergeGate` (`DECODE_MERGE_GATE_CONTRACT`)
  - `encodeAttnGateEpilogue` (`ATTN_GATE_EPI_CONTRACT`)
- **Numeric invariants**: `mlx_safe`, 0 private stack allocas, `QsReductionOrder::kQsaMergeGateSimd32` (row-invariant reduction across `M = 1..8`).

## Dataflow

```mermaid
flowchart LR
    subgraph MergeGate["Decode Merge + Gate"]
        P["pacc + pml + gate"] --> ML["QsaDecodeMergeGateLoader"]
        ML --> MC["QsaDecodeMergeGateCore<br/>Grid (16, M, 1), TG (256, 1, 1)"]
        MC --> MS["AttnOutBf16Store / AttnOutFwht256RotStore"]
        MS --> MY["y BF16 [M, 4096]"]
    end
    subgraph GateEpi["Standalone Gate Epilogue"]
        A["attn_out [1, 16, M, 256] + gate"] --> EL["AttnGateEpilogueLoader"]
        EL --> EC["AttnGateEpilogueUnifiedCore<br/>Grid (16, ceil(M/rpt), 1), TG (32*rpt, 1, 1)"]
        EC --> ES["AttnOut{Bf16,Fwht256Rot}Store"]
        ES --> EY["y BF16 [M, 4096]"]
    end
```

## Contract & ABI

### Function Constants

| Slot | Name | Domain / Role |
|---:|---|---|
| 0 | `tnx_fc_qsa_q_stride` | `4096`, `8192`, or `9856` — stride for packed gate extraction |
| 1 | `tnx_fc_qsa_gate_mode` | `0` = `pre_sigmoid_bf16` (multiply by pre-sigmoided gate), `1` = `raw_exact_exp` (exact sigmoid), `2` = `raw_fast_exp` (fast sigmoid) |
| 2 | `tnx_fc_qsa_mg_ns` | `1..128` split-K count for `QsaDecodeMergeGateCore` (specialized unroll for `64` and `65`) |
| 4 | `tnx_fc_qsa_ge_rpt` | `1` or `8` rows per threadgroup for `AttnGateEpilogueUnifiedCore` |

### Launch Geometry & SMEM

| Graph | Grid | Threadgroup | Static SMEM |
|---|---|---|---:|
| `qsa_decode_merge_gate_bf16` | `(16, M, 1)` | `(256, 1, 1)` | `528 B` |
| `qsa_decode_merge_gate_rot_bf16` | `(16, M, 1)` | `(256, 1, 1)` | `1040 B` |
| `qsa_attn_gate_epi_{bf16,rot_bf16}` | `(16, ceilDiv(M, rpt), 1)` | `(32 * rpt, 1, 1)` | `0 B` |

## Verification

- Contract, FC-domain, and dispatch tests in `groups/qsa/src/qsa_unified.zig`.
- Bit-exact multi-M (`M = 1..16`) and cross-epilogue parity in `gpu-qsa-unified-parity`.
- `QsaDecodeMergeGateCore` (`M = 1..16`) against the frozen v1 texts and stock MLX's multiply in `gpu-hint-verify-v1-parity`.
