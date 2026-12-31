# `qsa_kv_append_requests_core.qkh.hpp`

Appends the accepted K and V rows of many requests to their places in the K/V pools, in one launch.

## Overview

- **Core**: `QsaKvAppendRequestsCore`
- **Hooks**: `QsaKvAppendRequestsLoader`, `QsaKvAppendRequestsStore` (they only declare the buffers)
- **Graph** (`groups/qsa/src/unified_graphs.zig`): `qsa_kv_append_requests_bf16`
- **Dispatch** (`groups/qsa/src/many_requests.zig`): `encodeCommitRequests` (`COMMIT_REQUESTS_CONTRACT`), together with [`qsa_pool_k_prep_with_tail_requests_bf16`](qsa_pool_k_prep_with_tail_core.md). The two launches write different buffers and need no barrier between them.
- **Origin**: the v1 kernels `tnx_qsa_kv_pool_append_batch` and `tnx_qsa_kv_pool_append_batch_pathpack` (`QSA_KERNEL == 41`). The grid and the 16-byte copies are the same. K and V are two pools here, and `path` holds up to 16 accepted rows where v1 packed at most 4 into one integer.

## Dataflow

```mermaid
flowchart LR
    knew["k_new, v_new BF16 [1, 2, m_tot, 256] (RO)"] --> C["QsaKvAppendRequestsCore<br/>Grid (most rows of a request, 2 * hkv, requests), TG (32, 1, 1)<br/>SMEM 0 B, 0 barriers"]
    table["requests, acc_lens, path (RO)"] --> C
    C --> pools["k_pool, v_pool BF16 [places, 2, kv_cap, 256] (RW)"]
```

One threadgroup copies one row of one head. Row `path[row0 + j]` of the request goes to position `pos + j` of its place. A threadgroup past the accepted rows returns without a write.

## Contract & ABI

| Slot | Name | Type / Shape | Access | Role |
|---:|---|---|---|---|
| 0 | `k_new` | `bfloat [1, 2, m_tot, 256]`, 16-byte aligned | RO | K of the step, rows of all requests |
| 1 | `v_new` | `bfloat [1, 2, m_tot, 256]`, 16-byte aligned | RO | V of the step |
| 2 | `requests` | `uint [>= requests, 4]` | RO | [Request table](../../common/kernels/request_table.md) |
| 3 | `acc_lens` | `int [>= requests]` | RO | Accepted rows of each request |
| 4 | `path` | `int [m_tot]` | RO | Accepted rows in order |
| 5 | `k_pool` | `bfloat [places, 2, kv_cap, 256]`, 16-byte aligned | RW | K of all places |
| 6 | `v_pool` | `bfloat [places, 2, kv_cap, 256]`, 16-byte aligned | RW | V of all places |
| 7 | `params` | `KvAppendRequestsParams` | RO | `{ hkv, m_tot, kv_cap }` |

No function constants.

## Verification

- `gpu-qsa-requests-parity`: whole pools against a host copy, for 1 to 256 requests, places with gaps, almost full places and 1M tokens, plus four broken kernels (`zig build gpu-qsa-requests-parity`).
- `gpu-qsa-requests-paired`: append and commit together against v1's `QSA_KERNEL` 41 and 42 (`zig build gpu-qsa-requests-gate`).
