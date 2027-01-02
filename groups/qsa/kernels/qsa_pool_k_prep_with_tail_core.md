# `qsa_pool_k_prep_with_tail_core.qkh.hpp`

Single-dispatch fused key-pooling, RMSNorm, partial RoPE, and in-place rolling-tail update for Qwen 4 Sparse Attention (QSA) indexer keys.

## Overview

- **Core**: `QsaPoolKPrepWithTailCore`
- **Hooks**: `QsaPoolKPrepWithTailLoader` (`device_k_commit = false`), `QsaPoolKPrepWithTailAnglesLoader` (`uses_angle_table = true`, reads per-block `[>= max(n_blocks, 1), 64]` F32 `angles` for `rope_dims in {0, 64}`), `QsaPoolKPrepWithTailDynLoader` (`device_k_commit = true`), `QsaPoolKPrepWithTailRequestsLoader` (`device_k_commit = true`, `request_table = true`), `QsaPoolKPrepWithTailStore`
- **Graphs** (`groups/qsa/src/unified_graphs.zig`):
  - `qsa_pool_k_prep_with_tail_bf16`
  - `qsa_pool_k_prep_with_tail_angles_bf16` (per-block precomputed `[cos(32), sin(32)]` angle table for 3D mRoPE; `encodePoolKPrepWithTailAngles`)
  - `qsa_pool_k_prep_with_tail_dyn_bf16` (device-driven `k_commit = n_path[0]`; `n_path[0] <= 0` returns immediately with zero writes; clamps written pool blocks against `pool_cap - nb_cached`)
  - `qsa_pool_k_prep_with_tail_requests_bf16` (many requests, see [below](#many-requests))
- **Dispatch**: `encodePoolKPrepWithTail` (`POOL_K_PREP_WITH_TAIL_CONTRACT`) and `encodePoolKPrepWithTailDyn` (`POOL_K_PREP_WITH_TAIL_DYN_CONTRACT`) in `groups/qsa/src/qsa_unified.zig`, `encodeCommitRequests` (`COMMIT_REQUESTS_CONTRACT`) in `groups/qsa/src/many_requests.zig`
- **Numeric invariants**: `mlx_safe`, 0 private stack allocas, 0 bytes SMEM, 0 threadgroup barriers.
- **Wave fusion**: Fuses 3 waves (`concatAxis2` of old tail + new `k_raw`, `PoolKPrepCore`, and `copyStrided` tail update) into one launch. Race-free in-place update on `raw_tail`: only TG `0` reads the previous `raw_tail[0..t_len)`, writes pooled block `0` (if `n_blocks > 0`), and overwrites `raw_tail[0..rem)` with the new remainder.

## Dataflow

```mermaid
flowchart LR
    tail_in["raw_tail BF16 [>= ratio, 128] (RW)"] --> L["QsaPoolKPrepWithTailLoader"]
    kraw["k_raw BF16 [k_commit, 128] (RO)"] --> L
    nw["norm_w BF16 [128] (RO)"] --> L
    L --> C["QsaPoolKPrepWithTailCore<br/>Grid (max(1, n_blocks), 1, 1), TG (32, 1, 1)<br/>SMEM 0 B, 0 barriers"]
    C --> S["QsaPoolKPrepWithTailStore"]
    S --> kpool["k_pool BF16 [>= nb_cached + n_blocks, 128] (RW)"]
    C --> tail_out["raw_tail[0..rem) updated in-place by TG 0"]
```

## Contract & ABI

### Buffers & Params

| Slot | Name | Type / Shape | Access | Role |
|---:|---|---|---|---|
| 0 | `raw_tail` | `bfloat [>= ratio, 128]` | RW | Previous unpooled remainder on input; updated remainder `[0..rem)` on output (TG 0 only) |
| 1 | `k_raw` | `bfloat [k_commit, 128]` | RO | Newly committed raw indexer keys |
| 2 | `norm_w` | `bfloat [128]` | RO | Indexer K RMSNorm weight |
| 3 | `k_pool` | `bfloat [>= nb_cached + n_blocks, 128]` | RW | Pooled, normalized, RoPE-rotated indexer K cache |
| 4 | `params` | `PoolKPrepWithTailParams` (`32 B`) | RO | `{ t_len, k_commit, n_blocks, rem, nb_cached, pos_base, eps_bits, log2_base_bits }` |

### Function Constants

| Slot | Name | Domain / Role |
|---:|---|---|
| 0 | `tnx_fc_qsa_pk_ratio` | Pooling ratio (block size) |
| 1 | `tnx_fc_qsa_pk_rope_dims` | `0`, `64`, or `128` — partial RoPE dimensions |

- **Launch geometry**: `grid = (max(1, n_blocks), 1, 1)`, `tg = (32, 1, 1)` (1 simdgroup), `SMEM = 0 B`.

### Many requests

`qsa_pool_k_prep_with_tail_requests_bf16` commits all requests of a step in one launch. The arithmetic is that of the graph for one request, so the results are bit-equal. The launch form comes from the v1 kernel `tnx_qsa_pool_commit_tails_blocks` (`QSA_KERNEL == 42`).

- **Launch geometry**: `grid = (max(1, most blocks of a request), requests, 1)`, `tg = (32, 1, 1)`, `SMEM = 0 B`.
- `grid.y` picks the line of the [request table](../../common/kernels/request_table.md). A request at `pos` tokens has `pos / ratio` pooled blocks and `pos % ratio` rows in its tail.
- **Main model only.** The table has no `pos_base`: block `b` stands at position `b * ratio`. An MTP head with its own offset must not use this graph.
- The host refuses a request whose blocks do not fit its place, so the shader does not clamp them.

| Slot | Name | Type / Shape | Access | Role |
|---:|---|---|---|---|
| 0 | `raw_tail` | `bfloat [places, >= 4, 128]` | RW | Tails of all places |
| 1 | `k_raw` | `bfloat [m_tot, 128]` | RO | Raw indexer keys of the step, rows of all requests |
| 2 | `norm_w` | `bfloat [128]` | RO | Indexer K RMSNorm weight |
| 3 | `requests` | `uint [>= requests, 4]` | RO | Request table |
| 4 | `acc_lens` | `int [>= requests]` | RO | Accepted rows of each request |
| 5 | `path` | `int [m_tot]` | RO | Accepted rows in order |
| 6 | `k_pool` | `bfloat [places, pool_cap, 128]` | RW | Pooled indexer keys of all places |
| 7 | `params` | `PoolKPrepWithTailRequestsParams` | RO | `{ tail_cap, pool_cap, eps_bits, log2_base_bits }` |

## Verification

- Host contract validation (`n_blocks = 2, rem = 0`) and `t_len >= ratio` refusal tests in `groups/qsa/src/qsa_unified.zig`.
- Bit-exact GPU parity (including `n_blocks == 0` and tail rollover) against a host 4-row mean followed by GPU `qs_fus__ops_rms_norm_bf16` and `qs_fus__ops_rope_mlx_bf16` in `gpu-qsa-unified-parity`.
- Many requests: whole pools against one `encodePoolKPrepWithTail` per request, for 1 to 256 requests, plus five broken kernels, in `gpu-qsa-requests-parity`.
