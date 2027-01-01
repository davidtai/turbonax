# qsa_score_decode_core

`QsaScoreDecodeCore` computes the QSA indexer block scores for a decode or verify step. It has two paths chosen at compile time by the loader: the base path scores `n_q` queries against `nb_hist` pooled history blocks, and the extra path (loader `QsaScoreDecodeExtraLoader`) also scores `n_extra` dynamic blocks built from a tail and raw keys through RMSNorm, optional RoPE and a gather list. The file also holds the two loaders and the store hook struct.

## Graph

Example graph: `qsa_score_decode_bf16` (`groups/qsa/src/graphs.zig:1871`, served base name `tnx_qsa_score_decode`). The extra variant is `qsa_score_decode_extra_bf16` (`groups/qsa/src/graphs.zig:1905`, `tnx_qsa_score_decode_extra`) and differs only in the loader node and its operands.

```mermaid
flowchart LR
  subgraph G["graph qsa_score_decode_bf16"]
    in_s["in slot<br/>QsaScoreDecodeLoader"]
    core["QsaScoreDecodeCore<br/>MapCore, kHasExtra=false"]
    st["store slot<br/>QsaScoreDecodeStore"]
    in_s --> core
    core --> st
  end
  q["q bf16 [4, n_q, 128]"] --> in_s
  pool["pool bf16 [nb_hist, 128]"] --> in_s
  st --> out["out f32 [n_q, nb_hist]"]
```

In `qsa_score_decode_extra_bf16` the loader is `QsaScoreDecodeExtraLoader` (`kHasExtra = true`), which adds the operands `tail`, `kraw`, `knorm`, `gids` and `vflags`. The core reads all buffers through `Bindings` directly and does not call the loader or store structs; their `apply` methods exist for the slot contracts.

## Inputs and outputs

Base path (`tnx_qsa_score_decode`):

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `q` | bfloat16 | `[1, 4, n_q, 128]` or `[4, n_q, 128]` | Row-contiguous, 2-byte aligned. A 16-byte-aligned base enables `uint4` loads. |
| `pool` | bfloat16 | `[1, nb_hist, 128]` or `[nb_hist, 128]` | Row-contiguous, 2-byte aligned. Same alignment rule. |
| `out` | float32 | `[1, n_q, nb_hist]` or `[n_q, nb_hist]` | Row-contiguous, 4-byte aligned. Score `(r, blk)` at `r * nb_hist + blk`. |

Extra path (`tnx_qsa_score_decode_extra`): the same `q` and `pool` (`nb_hist` complete blocks), plus `tail` bf16 `[tail_rows, 128]`, `kraw` bf16 `[kraw_rows, 128]`, `knorm` bf16 `[128]`, `gids` i32 `[n_extra * n_q * 4]` (4 gather indices per query and block into `[tail; kraw]`), `vflags` i32 `[n_extra * n_q]`, and `out` f32 `[n_q, nb_hist + n_extra]`.

`ScoreDecodeParams` (`groups/qsa/src/graphs.zig:2355`) has `n_q`, `nb_hist`. `ScoreDecodeExtraParams` (`:2360`) adds `n_extra`, `ratio`, `n_htail`, `rope_dims`, `abs_blk0`, `rope_theta_bits`, `eps_bits`, `norm_add` (the norm scale is `norm_add + knorm` in F32).

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` | A source loader with `kHasExtra` set to false or true. The core tests `Loader::kHasExtra` with `if constexpr` and takes a different `Params` layout from the graph. | `groups/qsa/src/graphs.zig` (`node_qsa_score_decode_loader`, `node_qsa_score_decode_extra_loader`) |
| `store` | A store hook; the core writes `out` directly when the extra path stores `-INFINITY` for a hidden block. | Same file (`node_qsa_score_decode_store`) |

The base and extra paths are two graphs over one core. Swapping in another loader with `kHasExtra` is the only switch the core reads.

## Dispatch

- Grid: base `(ceil(nb_hist / 16), 1, 1)`; extra `(ceil(nb_hist / 16) + n_extra, 1, 1)`. Threadgroup: `(256, 1, 1)` threads (8 simdgroups).
- Threadgroup memory: 0 bytes. No stack allocas.
- Template constants: `TNX_QSA_RATIO_SERVED` (4), asserted in the extra path. No function constants.
- Chips: Metal 4.0. The dispatch checks the device is Metal, the SIMD width is 32 and the threadgroup limit is at least 256.
- Zig dispatch: `encodeScoreDecode` and `encodeScoreDecodeExtra` (and their `...WithPso` forms) in `groups/qsa/src/verify_score_decode.zig`.

## Many requests

`qsa_score_decode_requests_bf16` (loader `QsaScoreDecodeRequestsLoader`) scores the rows of many requests in one launch. The arithmetic is that of the graphs for one request, so the scores are bit-equal. The launch form comes from v1's `tnx_qsa_score_dec_pooled` (`QSA_KERNEL == 43`).

- Grid: `(most threadgroups of a request, requests, 1)`; a request needs `ceil(nb_hist / 16) + extra blocks`. Threadgroup: `(256, 1, 1)` threads.
- `grid.y` picks the line of the [request table](../../common/kernels/request_table.md). A request at `pos` tokens has `pos / 4` pooled blocks and `pos % 4` rows in its tail.
- **Main model only.** The table has no offset between the cache length and the position, so new blocks start at position `pos - pos % 4`. An MTP head with its own offset must not use this graph.
- Zig dispatch: `encodeScoreRequestsWithPso` in `groups/qsa/src/many_requests.zig` (`SCORE_SELECT_REQUESTS_CONTRACT`).

| Slot | Name | Type / Shape | Role |
|---:|---|---|---|
| 0 | `q` | bf16 `[1, 4, m_tot, 128]` | Block queries of the step, rows of all requests |
| 1 | `pool` | bf16 `[places, pool_cap, 128]` | Pooled block keys of all places |
| 2 | `tail` | bf16 `[places, >= 4, 128]` | Raw tails of all places |
| 3 | `kraw` | bf16 `[m_tot, 128]` | Raw block keys of the step |
| 4 | `knorm` | bf16 `[128]` | RMSNorm weight of the block keys |
| 5 | `gids` | i32 `[m_tot, max_extra, 4]` | Raw keys of each new block: first the tail, then the rows of the request |
| 6 | `vflags` | i32 `[m_tot, max_extra]` | Visible new blocks |
| 7 | `requests` | u32 `[>= requests, 4]` | Request table |
| 8 | `extra_blocks` | u32 `[>= requests]` | New blocks of each request |
| 9 | `out` | f32 `[requests, w_max, nb_max]` | Scores. Columns past the blocks of a request keep their old values |

The `gids` and `vflags` entries of a request start at row `row0`. Inside, new block `b` of row `r` is entry `b * rows + r`, the order of the extra path for one request.

## Exactness

- Math mode: `mlx_safe` (served rows of `tnx_qsa_score_decode` and `tnx_qsa_score_decode_extra`; the graph for many requests has the same mode).
- Base path: each history block is handled by one half-simdgroup (16 lanes, 8 bf16 values each). The dot product starts with `d0 = q0*p0` and `d1 = q1*p1`, then adds six more terms with `fma` alternating between `d0` and `d1` (`q2*p2` and `q3*p3` first, up to `q6*p6` and `q7*p7`); `d = d0 + d1`, reduced with `simd_shuffle_xor` steps 1, 2, 4, 8, then `qs_relu_nan_f32(d)` per head (`max(d, 0)`, and NaN stays NaN). The four head scores are summed with plain `+=` in a fixed order; on the `uint4` paths the first head starts the sum, which has the same bits as `0.0f + relu` because the ReLU never gives `-0.0`. `n_q == 3` and `n_q == 4` have unrolled fast paths that do the same arithmetic.
- Extra path: the four gathered rows per block are added as `(((s0 + s1) + s2) + s3)`, multiplied by 0.25 and rounded to bfloat16. RMSNorm adds the squares in groups of 8 values, then over the groups, uses `rsqrt(ss / 128 + eps)` and rounds each element to bfloat16 after the weight multiply. With `rope_dims == 64`, `inv_freq = exp2(-(lane/32) * log2(rope_theta))` at position `abs_blk0 + b_idx*4`; `fast::cos` and `fast::sin` rotate the pairs `v0`, `v1`, and both are rounded to bfloat16. The key is then rearranged to the layout of the base path, so the dot product has the same order of terms as there. A hidden block (`vflags == 0`) writes `-INFINITY`.
- The file header states exact 0-ULP equivalence with `src/attention/qsa.metal` (`tnx_qsa_score_decode` and `tnx_qsa_score_decode_extra`). This holds when every head's dot product is not NaN: v1 clamps with `max` and drops a NaN.

## Tests

- `qsa/verify_score_decode: base and extra domains, boundaries, and PSO guards` in `groups/qsa/src/verify_score_decode.zig`.
- `qsa-1m: verify_score_decode base & extra at nb_hist=65537 and 262144 (1M)` in `tests/qsa_1m_context_gate.zig`.
- `verifyScoreDecode` and the mutants `score_decode_relu_sign` and `score_decode_extra_relu_sign` in `tests/gpu_pr14_mtp_verify_gate.zig`, run from `gpu-pr14-mtp-verify-parity: 8 MTP verify kernels 0-ULP + oracles + 8 GPU mutants` and `gpu-pr14-mtp-verify-abba: ...` in the same file.
- Many requests: `gpu-qsa-requests-score-parity` in `tests/gpu_qsa_requests_score_parity.zig` compares scores and block ids with single requests, and has eight broken score kernels.
- Zero-overhead proof: none found.

## Limits

- `n_q` must be in 1..12; `nb_hist` in 1..262144 (1,048,576 tokens at `ratio == 4`). Extra: `n_extra` in 1..8, `n_htail < ratio` (4), `rope_dims` 0 or 64, `ratio == 4`, `abs_blk0 >= 0`, finite `rope_theta > 0`, finite `eps >= 0`.
- `out` must not overlap any input buffer; the contract's alias check refuses any written-argument overlap.
- Exact head count 4 and head dim 128; each history threadgroup handles 16 blocks.
- The extra path's gather list and visibility flags must have exactly `n_extra * n_q * 4` and `n_extra * n_q` elements.
- Metal only; no fallback on other backends.
