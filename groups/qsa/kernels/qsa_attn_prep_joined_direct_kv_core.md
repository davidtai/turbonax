# `qsa_attn_prep_joined_direct_kv_core.qkh.hpp`

Fused attention preparation kernel for Qwen 4 joined projection (`Q`, `K`, `V`, `idx_q`, `k_raw`) that writes post-RoPE `K` and raw `V` directly into the contiguous KV cache (`[1, 2, kv_max_seq, 256]` at `kv_write_off + seq`), eliminating 10 standalone KV-append dispatches per step.

## Overview

- **Core**: `QsaAttnPrepJoinedDirectKvCore`
- **Hooks**: `QsaAttnPrepJoinedDirectKvKrawIdxQLoader` (`kHasIdxQ = true`), `QsaAttnPrepJoinedDirectKvKrawIdxQStore`
- **Graphs** (`groups/qsa/src/unified_graphs.zig`):
  - `qsa_attn_prep_joined_direct_kv_kraw_idxq_bf16`
- **Dispatch** (`groups/qsa/src/qsa_unified.zig`): `encodeAttnPrepJoinedDirectKv` (`ATTN_PREP_DIRECT_KV_CONTRACT`)
- **Numeric invariants**: `mlx_safe`, 0 private stack allocas, 0 integer div/rem. Uses `precise::rsqrt` for `Q`/`K` RMSNorm and `rsqrt` for `idx_q` RMSNorm; rounds normalized `Q`/`K` to `bfloat` prior to partial RoPE (`64` rotary dims = `32` pairs).

## Dataflow

```mermaid
flowchart LR
    j_all["j_all BF16 [S, 9856]"] --> C["QsaAttnPrepJoinedDirectKvCore<br/>Grid (25, S, 1), TG (64, 1, 1), SMEM 16 B"]
    qw["qw / kw BF16 [256]"] --> C
    ang["angles F32 [S, 64]"] --> C
    iqw["iqw BF16 [128]"] --> L["QsaAttnPrepJoinedDirectKvKrawIdxQLoader<br/>(iqwPtr)"] --> C
    C --> oq["oq BF16 [1, 16, S, 256] (TG x 0..15)"]
    C --> kv["kv_k_cache / kv_v_cache [1, 2, kv_max_seq, 256] (TG x 16..19)"]
    C --> kraw["ok_raw BF16 [S, 128] (TG x 20)"]
    C --> S["QsaAttnPrepJoinedDirectKvKrawIdxQStore<br/>(oqIdxPtr)"] --> idxq["oq_idx BF16 [1, 4, S, 128] (TG x 21..24)"]
```

## Contract & ABI

### Buffers & Params

| Slot | Name | Type / Shape | Access | Role |
|---:|---|---|---|---|
| 0 | `j_all` | `bfloat [S, 9856]` | RO | Joined projection: `16` interleaved `(Q[256], gate[256])` pairs (`0..8191`, stride `512`/head), `K` (`8192..8703`), `V` (`8704..9215`), `idx_q` (`9216..9727`), `k_raw` (`9728..9855`) |
| 1 | `qw` | `bfloat [256]` | RO | Q RMSNorm weight |
| 2 | `kw` | `bfloat [256]` | RO | K RMSNorm weight |
| 3 | `iqw` | `bfloat [128]` | RO | Index-Q RMSNorm weight |
| 4 | `angles` | `float [S, 64]` | RO | Precomputed RoPE angles |
| 5 | `oq` | `bfloat [1, 16, S, 256]` | WO | Normalized, RoPE-rotated queries |
| 6 | `kv_k_cache` | `bfloat [1, 2, kv_max_seq, 256]` | RW | Direct-written post-RoPE keys at `kv_write_off + s` |
| 7 | `kv_v_cache` | `bfloat [1, 2, kv_max_seq, 256]` | RW | Direct-written values at `kv_write_off + s` |
| 8 | `ok_raw` | `bfloat [S, 128]` | WO | Unpooled raw index keys |
| 9 | `oq_idx` | `bfloat [1, 4, S, 128]` | WO | Normalized index queries |
| 10 | `params` | `AttnPrepJoinedDirectKvParams` | RO | `{ seq_len, kv_write_off, kv_max_seq, eps_bits }` |

- **Function constants**: none.
- **Launch geometry**: `grid = (25, S, 1)` (`1 <= S <= 256`, `MAX_PREP_SEQ`), `tg = (64, 1, 1)` (2 simdgroups), `SMEM = 16 B` (1 threadgroup barrier for cross-simdgroup RMS reduction).

## Verification

- Host contract and layout tests in `groups/qsa/src/qsa_unified.zig` (including `S == 256` accept and `S == 257` fail-closed).
- Bit-exact GPU parity against digests (`qsa_dkv_s{1,4,8}` in `tests/n4_sha256_fixture.zig`) recorded from standalone `attn_prep` + `kv_append`, plus wide `S = 64, 128, 256` 0-ULP row parity vs `S = 1` in `gpu-qsa-unified-parity`.
- Bit-exact GPU parity (`S = 1..8` and 32) against the frozen v1 text in `gpu-hint-verify-v1-parity`.
