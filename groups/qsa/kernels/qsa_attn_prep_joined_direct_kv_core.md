# `qsa_attn_prep_joined_direct_kv_core.qkh.hpp`

Fused attention preparation kernel for Qwen 4 joined projection (`Q`, `K`, `V`, `k_raw`, `idx_q`) that writes post-RoPE `K` and raw `V` directly into the paged/ring KV cache, eliminating 10 standalone KV-append dispatches per step.

## Overview

- **Core**: `QsaAttnPrepJoinedDirectKvCore`
- **Hooks**: `QsaAttnPrepJoinedDirectKvKrawIdxQLoader` (`kHasIdxQ = true`), `QsaAttnPrepJoinedDirectKvKrawIdxQStore`
- **Graphs** (`groups/qsa/src/unified_graphs.zig`):
  - `qsa_attn_prep_joined_direct_kv_kraw_idxq_bf16`
- **Dispatch** (`groups/qsa/src/qsa_unified.zig`): `encodeAttnPrepJoinedDirectKv` (`ATTN_PREP_DIRECT_KV_CONTRACT`)
- **Numeric invariants**: `mlx_safe`, 0 private stack allocas, 0 integer div/rem. Uses `precise::rsqrt` for `Q`/`K` RMSNorm and `rsqrt` for `idx_q` RMSNorm; rounds normalized `Q`/`K` to `bfloat` prior to partial RoPE (`64` pairs).

## Dataflow

```mermaid
flowchart LR
    j_all["j_all BF16 [S, 9856]"] --> L["QsaAttnPrepJoinedDirectKvKrawIdxQLoader"]
    qw["qw / kw / iqw BF16"] --> L
    ang["angles F32 [S, 64]"] --> L
    L --> C["QsaAttnPrepJoinedDirectKvCore<br/>Grid (25, S, 1), TG (64, 1, 1), SMEM 16 B"]
    C --> S["QsaAttnPrepJoinedDirectKvKrawIdxQStore"]
    S --> oq["oq BF16 [1, 16, S, 256] (TG x 0..15)"]
    S --> kv["kv_k_cache / kv_v_cache [1, 2, kv_max_seq, 256] (TG x 16..19)"]
    S --> kraw["ok_raw BF16 [S, 128] (TG x 20)"]
    S --> idxq["oq_idx BF16 [4, S, 128] (TG x 21..24)"]
```

## Contract & ABI

### Buffers & Params

| Slot | Name | Type / Shape | Access | Role |
|---:|---|---|---|---|
| 0 | `j_all` | `bfloat [S, 9856]` | RO | Joined projection (`16*256` Q, `2*256` K, `2*256` V, `128` k_raw, `4*128` idx_q, plus gate slice) |
| 1 | `qw` | `bfloat [256]` | RO | Q RMSNorm weight |
| 2 | `kw` | `bfloat [256]` | RO | K RMSNorm weight |
| 3 | `iqw` | `bfloat [128]` | RO | Index-Q RMSNorm weight |
| 4 | `angles` | `float [S, 64]` | RO | Precomputed RoPE angles |
| 5 | `oq` | `bfloat [1, 16, S, 256]` | WO | Normalized, RoPE-rotated queries |
| 6 | `kv_k_cache` | `bfloat [1, 2, kv_max_seq, 256]` | RW | Direct-written post-RoPE keys at `kv_write_off + s` |
| 7 | `kv_v_cache` | `bfloat [1, 2, kv_max_seq, 256]` | RW | Direct-written values at `kv_write_off + s` |
| 8 | `ok_raw` | `bfloat [S, 128]` | WO | Unpooled raw index keys |
| 9 | `oq_idx` | `bfloat [4, S, 128]` | WO | Normalized index queries |
| 10 | `params` | `AttnPrepJoinedDirectKvParams` | RO | `{ seq_len, kv_write_off, kv_max_seq, eps_bits }` |

- **Function constants**: none.
- **Launch geometry**: `grid = (25, S, 1)`, `tg = (64, 1, 1)` (2 simdgroups), `SMEM = 16 B` (1 threadgroup barrier for cross-simdgroup RMS reduction).

## Verification

- Host contract and layout tests in `groups/qsa/src/qsa_unified.zig`.
- Bit-exact GPU parity against standalone `attn_prep` + `kv_append` in `gpu-qsa-unified-parity`.
