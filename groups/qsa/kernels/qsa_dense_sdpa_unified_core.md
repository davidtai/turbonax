# `qsa_dense_sdpa_unified_core.qkh.hpp`

Unified two-stage dense scaled dot-product attention (SDPA) for Qwen 4 decode and speculative verify (`M = 1..8` per launch, sliced for `M = 9..16`) with online softmax, optional candidate-KV separation/tree masking, and fused output gate/FWHT256 rotation epilogues.

## Overview

- **Cores**:
  - `AttnDenseSdpaUnifiedChainsCore` (Stage 1: split-K partial attention chains over KV cache)
  - `AttnDenseSdpaUnifiedCombineCore` (Stage 2: merges partial chains, applies the output gate — multiply by pre-sigmoided gate in mode `0`, or sigmoid+multiply in modes `1`/`2` — and optionally applies FWHT-256 rotation)
- **Graphs** (`groups/qsa/src/unified_graphs.zig`):
  - **Stage 1 Chains (0 B SMEM, 0 barriers)**:
    - `qsa_dense_sdpa_u_p1_chains_bf16` (`AttnDenseSdpaUnifiedP1ChainsHook` -> `AttnDenseSdpaUnifiedP1ChainsStore`)
    - `qsa_dense_sdpa_u_p2_chains_bf16` (`AttnDenseSdpaUnifiedP2ChainsHook` -> `AttnDenseSdpaUnifiedP2ChainsStore`)
    - `qsa_dense_sdpa_u_p1_sep_chains_bf16` (`AttnDenseSdpaUnifiedP1SepChainsHook` -> `AttnDenseSdpaUnifiedP1ChainsStore`)
    - `qsa_dense_sdpa_u_p1_sep_tree_chains_bf16` (`AttnDenseSdpaUnifiedP1SepTreeChainsHook` -> `AttnDenseSdpaUnifiedP1ChainsStore`)
  - **Stage 2 Combine**:
    - `qsa_dense_sdpa_u_p1_combine_bf16` (`AttnDenseSdpaUnifiedP1CombineHook` -> `AttnOutBf16Store`, `SMEM = 8192 B`)
    - `qsa_dense_sdpa_u_p1_combine_rot_bf16` (`AttnDenseSdpaUnifiedP1CombineHook` -> `AttnOutFwht256RotStore`, `SMEM = 8704 B`)
    - `qsa_dense_sdpa_u_p2_combine_bf16` (`AttnDenseSdpaUnifiedP2CombineHook` -> `AttnOutBf16Store`, `SMEM = 8192 B`)
- **Dispatch** (`groups/qsa/src/qsa_unified.zig`): `encodeDenseSdpaUnified`, issuing an internal `memoryBarrierBuffers()` between Stage 1 and Stage 2 and slicing `M = 9..16` into `<= 8`-row slices.
- **Numeric invariants**: `mlx_safe`, 0 private stack allocas, fixed geometry `HQ = 16, HKV = 2, GQA = 8, D = 256`, `QsReductionOrder::kQsaDenseVerifyCoopAsc`, Rule O4 NaN propagation (`qs_max_nan_f32` / `qs_simd_max_nan_f32`), online softmax using `metal::fast::exp`.

## Dataflow

```mermaid
flowchart LR
    Q["Q / K_cache / V_cache<br/>(+ optional sep cand KV & tree mask)"] --> H1["AttnDenseSdpaUnified*ChainsHook"]
    H1 --> C1["AttnDenseSdpaUnifiedChainsCore<br/>P1: grid (32,2,rows) TG (128,1,1)<br/>P2: grid (2,128,rows) TG (256,1,1)"]
    C1 --> S1["AttnDenseSdpaUnified{P1,P2}ChainsStore"]
    S1 --> Scratch["Partial outputs + (m, l) stats<br/>memoryBarrierBuffers()"]
    Scratch --> H2["AttnDenseSdpaUnified{P1,P2}CombineHook"]
    Gate["Gate source (FC gate_mode)"] --> H2
    H2 --> C2["AttnDenseSdpaUnifiedCombineCore<br/>BF16: grid (16,4,rows) SMEM 8192 B<br/>Rot: grid (16,1,rows) SMEM 8704 B"]
    C2 --> S2["AttnOutBf16Store / AttnOutFwht256RotStore"]
    S2 --> Out["y BF16 [M, 4096]"]
```

## Contract & ABI

### Regime Selection & Launch Geometry

| Stage / Variant | Condition | Grid | Threadgroup | Static SMEM |
|---|---|---|---|---:|
| P1 Chains (`p1`, `p1_sep`, `p1_sep_tree`) | `n_keys < 1024` for `.bf16` (any KV form), or any `n_keys` in `1..16383` for `.fwht256_rot`; `.bf16` with `sep_cand` or `tree` at `1024` keys or more is refused | `(32, 2, slice_rows)` | `(128, 1, 1)` | `0 B` |
| P2 Chains (`p2`) | `1024 <= n_keys < 16384` (contiguous linear `.bf16` only; refuses `sep_cand`, `tree`, and `.fwht256_rot`) | `(2, 128, slice_rows)` | `(256, 1, 1)` | `0 B` |
| Combine BF16 (`p1_combine_bf16`, `p2_combine_bf16`) | Plain BF16 store | `(16, 4, slice_rows)` | `(256, 1, 1)` | `8192 B` |
| Combine Rot (`p1_combine_rot_bf16`) | Fused FWHT-256 rotation | `(16, 1, slice_rows)` | `(256, 1, 1)` | `8704 B` |

### Params & Function Constants

- **Chains params**: `DenseSdpaUnifiedChainsParams { rows, n_keys, kv_pos, kv_max_seq, cand_kv_cap, h_total, scale, q_row_off, q_total_rows }` (no function constants).
- **Combine params**: `DenseSdpaUnifiedCombineParams { h_total, out_row_off, out_total_rows }`.
- **Combine function constants**:
  - Slot `0`: `q_stride` (source stride for packed gate extraction)
  - Slot `1`: `gate_mode` (`0` = `pre_sigmoid_bf16` multiply by pre-sigmoided gate, `1` = `raw_exact_exp` exact sigmoid, `2` = `raw_fast_exp` fast sigmoid)
- **Shared output stores**: `AttnOutBf16Store` and `AttnOutFwht256RotStore` are imported from `qsa_merge_gate_unified_core.qkh.hpp`.

## Verification

- Contract, slicing, and regime boundary tests in `groups/qsa/src/qsa_unified.zig`.
- Bit-exact multi-M parity (`M = 1..16`, plain, separated KV, tree-masked, and rotated) in `gpu-qsa-unified-parity` and `gpu_oq4e_gdn_attn_lm_gate.zig`.
