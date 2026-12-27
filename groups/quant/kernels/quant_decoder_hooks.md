# `quant_decoder_hooks.qkh.hpp`

Shared Slice-1 header defining row-invariant reduction-order contracts, quantized weight row decoders, and output epilogue hooks reused across unified TurboNAX cores. This header defines no standalone core or KGDAG graph; it is included directly by consumer cores.

## Overview

- **Consumers**: `hc_unified_core.qkh.hpp`, `gdn_norm_gate_unified_core.qkh.hpp`, `gdn_step_unified_core.qkh.hpp`, `qsa_merge_gate_unified_core.qkh.hpp` (transitively included by `qsa_dense_sdpa_unified_core.qkh.hpp`), `moe_unified_decode_core.qkh.hpp`.
- **Companion Zig registry**: `groups/quant/src/decoder_hooks.zig` (`WeightDecoderKind` — 7 variants, `OutEpilogueKind` — 2 variants, `ReductionOrder` — 13 variants).
- **Numeric invariants**: `mlx_safe`, 0 private stack allocas, 0 integer div/rem. `QsAssertRowInvariantOrder<>` (and the `QS_ASSERT_ROW_INVARIANT_ORDER` macro used in `gdn_step_unified_core.qkh.hpp`) provides a compile-time check that `BM = 1` and `BM = 2..8` share the same `QsReductionOrder` (`QS_QUANT_MAX_DECODE_VERIFY_M = 8u`).

## Dataflow

```mermaid
flowchart LR
    subgraph Contracts["Row-Invariant Contracts"]
        RO["QsReductionOrder (13 values)<br/>QS_ASSERT_ROW_INVARIANT_ORDER"]
    end
    subgraph Decoders["Weight Row Decoders"]
        D1["Hint8RowDecoder"]
        D2["Hint8B256RowDecoder"]
    end
    subgraph Epilogues["Output Epilogues"]
        E1["Bf16IdentityEpilogue"]
        E2["Fwht256RotEpilogue"]
    end
    Contracts --> Consumers["Unified Cores:<br/>HC / GDN / QSA / MoE"]
    Decoders --> Consumers
    Epilogues --> Consumers
```

## Key Declarations

| Symbol | Category | Purpose |
|---|---|---|
| `QS_QUANT_MAX_DECODE_VERIFY_M` | Constant (`8u`) | Maximum row count per unified decode/verify launch |
| `QsReductionOrder` | Enum (`0..12`) | Named deterministic reduction order for each unified kernel family |
| `QsAssertRowInvariantOrder` / `QS_ASSERT_ROW_INVARIANT_ORDER` | Compile-time assertion | Guards row-invariant accumulation across `M = 1..8` |
| `Hint8RowDecoder` | Decoder hook | Per-block INT8 (`Hint8`) row dequantization hook |
| `Hint8B256RowDecoder` | Decoder hook | `B = 256` specialized INT8 (`Hint8`) row dequantization hook |
| `Bf16IdentityEpilogue` | Epilogue hook | Identity `f32 -> bfloat` store epilogue |
| `Fwht256RotEpilogue` | Epilogue hook | In-register 256-point Fast Walsh-Hadamard Transform + `bfloat` store epilogue |

## Verification

- Registry completeness and enum mapping unit tests (4 tests) in `groups/quant/src/decoder_hooks.zig`.
- End-to-end GPU bit-exactness verified across all consumer unified parity gates (`gpu-hc-unified-parity`, `gpu-gdn-unified-parity`, `gpu-qsa-unified-parity`, `gpu-moe-unified-parity`).
