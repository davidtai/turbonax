# q2_lm_head_core

This file holds four KGDAG map cores for the 2-bit Q2-G64 LM-head path and the HINT8 top-32 rerank. `Hint8ToQ2G64Core` quantizes an INT8 LM-head weight to a 2-bit copy with per-64 scales and biases. `Q2G64NaxSmallMCore` (matrix units, M 1 to 12) and `Q2G64GemvTop32Core` (GEMV, M = 1) scan the 2-bit weights with the FP16 rotated hidden state and keep the top-4 candidates per tile plus an optional log-sum-exp summary. `Q2Top32RerankBlkCore` merges the candidates across tiles, rescores them with the exact INT8 weight rows, and writes the top-k ids and log-probabilities.

## Graph

All graphs come from `makeQ2MapGraph` in `groups/nax_int8/src/graphs.zig`: one map core with a marker loader in `in` and a marker store in `store`. Example, `nax_int8_q2_g64_gemv_top32_bm1_lse1_f16` (`bm1` and `lse{0,1}` give two such graphs; `nax_smallm_lse{0,1}_f16` give two more):

```mermaid
flowchart LR
  subgraph G1["graph nax_int8_q2_g64_gemv_top32_bm1_lse1_f16"]
    src["x_rot, wq_q2, ws_q2, wb_q2, mask"]
    in1["in slot<br/>Q2G64GemvBm1Lse1Loader"]
    c1["Q2G64GemvTop32Core"]
    st1["store slot<br/>Q2G64Pass1Store"]
    out1["out_v, out_i, out_max, out_sum"]
    src --> in1 --> c1 --> st1 --> out1
  end
```

`nax_int8_hint8_to_q2_g64` uses `Hint8ToQ2G64Core` with `Hint8ToQ2G64Loader`, `Hint8ToQ2G64Store` and outputs `wq_q2`, `ws_q2`, `wb_q2`. `nax_int8_q2_top32_rerank_blk_lse_f16` uses `Q2Top32RerankBlkCore` with `Q2Top32RerankBlkLseLoader`, `Q2Top32RerankStore` and outputs `top_ids`, `top_lps`; `nax_int8_q2_top32_rerank_blk_nolse_k16_f16` uses `Q2Top32RerankBlkNoLseK16Loader` and outputs `top_ids`.

The hooks in `qs_hooks` in this file are markers carrying compile-time flags; the cores read the bound buffers directly through `Binding`. The loaders are `Q2G64NaxSmallMLse{0,1}Loader` (`Impl::kNeedLse`), `Q2G64GemvBm1Lse{0,1}Loader` (`Impl::kBm`, `Impl::kNeedLse`), `Q2Top32RerankBlk{Lse,NoLseK16}Loader` (`Impl::kNeedLse`, `Impl::kRerankK` = 32 or 16); the stores are `Q2G64Pass1Store` and `Q2Top32RerankStore`.

## Inputs and outputs

| Core | Buffer | Type | Shape | Notes |
|---|---|---|---|---|
| Hint8ToQ2 | `wq`, `ws` | INT8, F32 | `[N, K]`, `[K/256, N]` | Inputs; `wq` 16-byte, `ws` 4-byte aligned |
| Hint8ToQ2 | `wq_q2` | U8 | `[N, K/4]` | 2-bit packed, 4 values per byte |
| Hint8ToQ2 | `ws_q2`, `wb_q2` | F16 | `[N, K/64]` | Per-64 scale and bias |
| Pass 1 | `x_rot` | F16 | `[M, K]` | Rotated hidden state, 16-byte aligned |
| Pass 1 | `wq_q2`, `ws_q2`, `wb_q2` | U8, F16, F16 | as above | 2-bit weights |
| Pass 1 | `mask` | U8 or bool | `[vocab]` if `has_mask` | Nonzero masks a column |
| Pass 1 | `out_v`, `out_i` | F32, I32 | `[M, NUM_TGS, 4]` | Top-4 values and ids per tile |
| Pass 1 (lse) | `out_max`, `out_sum` | F32 | `[M, NUM_TGS]` | Tile log-sum-exp summary |
| Rerank (lse) | `x_rot`, `wq`, `ws`, `out_v`, `out_i`, `out_max`, `out_sum` | as above | | `wq` `[N_TOT, K]` INT8, `ws` `[K/256, N_TOT]` |
| Rerank (lse) | `top_ids`, `top_lps` | I32, F32 | `[M, TOPK]` | Top token ids and log-probabilities |
| Rerank (nolse) | same inputs without `out_max`, `out_sum` | | | Output `top_ids` I32 `[M]` |

Params, per graph: `Hint8ToQ2Params { n_rows, k_dim }`; `Q2NaxSmallMParams { m_rows, k_dim, vocab, num_tgs, has_mask }`; `Q2GemvTop32Params { k_dim, vocab, num_tgs, has_mask }`; `Q2RerankBlkParams { vocab, num_tgs, n_tot, k_dim, topk }`. The tile is `m = 1, n = 64, k = 2048` in `makeQ2MapGraph`.

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | Marker type; for the pass-1 and rerank cores a member alias `Impl` with `kNeedLse` (`kBm` for GEMV, `kRerankK` 16 or 32 for rerank) | `makeQ2MapGraph` in `groups/nax_int8/src/graphs.zig` |
| `store` | Marker type; output buffers declared by node operands | Same file |

The graph list is the `makeQ2MapGraph` calls in `groups/nax_int8/src/graphs.zig`. `build.zig` passes every `.qkh.hpp` file under `groups/` to the generator. The host dispatchers live in `groups/nax_int8/src/q2_lm_head.zig` (`validateHint8ToQ2`, `validateQ2NaxSmallM`, `validateQ2GemvTop32`, `validateQ2RerankBlk`; `encode*WithPso`).

## Dispatch

- `Hint8ToQ2`: grid `(ceil(N * (K / 64) / 256), 1, 1)`, threadgroup `(256, 1, 1)`, 0 bytes SMEM.
- `Q2G64NaxSmallMCore` (`bm` 1 to 16): grid `(NUM_TGS = ceil(vocab / 64), 1, 1)`, threadgroup `(128, 1, 1)`, 9216 bytes SMEM.
- `Q2G64GemvTop32Core` (`bm = 1`): grid `(NUM_TGS = ceil(vocab / 128), 1, 1)`, threadgroup `(256, 1, 1)`, `4480` bytes SMEM.
- `Q2Top32RerankBlkCore`: grid `(1, M, 1)`, threadgroup `(256, 1, 1)`, 2512 bytes SMEM (lse) or 1152 bytes (nolse k16).
- Chips: Metal 4.0; `Q2G64NaxSmallMCore` uses `matmul2d` matrix units on half. `checkPso` in `src/q2_lm_head.zig` checks the kernel id, SIMD width 32 and the threadgroup size.
- Zig dispatchers: `encodeHint8ToQ2WithPso`, `encodeQ2NaxSmallMWithPso`, `encodeQ2GemvTop32WithPso`, `encodeQ2RerankBlkWithPso`. Each validates dtypes, byte alignment, buffer size and output aliasing before it binds. `NUM_TGS` must be at least `MIN_NUM_TGS = 8`.
- Ordering: caller places `enc.memoryBarrierBuffers()` between the quantize, pass-1 and rerank stages and before reading outputs.

## Exactness

- Math mode: `mlx_safe` via `resolveGraphMathMode` in `tools/turbonax_fusion_gen.zig`.
- Quantize: per 64-block min and max of the INT8 row times the 256-block scale `ws[g64 >> 2, n]`; `qs = half(span / 3)` and `qb = half(w_min)`; each value rounds to nearest (`rint`), clamps to 0 to 3, and packs 2 bits. The decode in pass 1 is the bit-exact inverse (`half4` mask `0x6400` minus `1024.0h`, then `fma(h, qs, qb)` in half).
- Pass 1: products accumulate in half (`half4` `fma`, lane sum in FP32) and are scaled in FP32 by `fma(d, qs, fma(sx, qb, acc))`; the score is rounded to BF16 (`float(bfloat(acc))`) before the top-4 compare, lowest index on ties. The lse path sums `exp(v - pmax)` per pass and merges with the shift rule.
- Rerank: exact HINT8 block-256 dot per candidate in FP32 (`fma(d, ws_cur, acc)`), lane reduction with `simd_shuffle_xor`, BF16 rounding of the score; the lse path computes the log-sum-exp over the 32 candidates plus the tail of the other tiles (`max(0, gsum - s32)`). Top-k ties break by lowest token id.
- The header states 0-ULP ports of `src/w8a8/hint8_decode.metal` (`HINT8_STEP` 14, 15, 17).

## Tests

- `gpu-pr15-dflash2-verify-parity: 0-ULP + oracles + 21 sentinel GPU mutants across all 4 families` and `gpu-pr15-dflash2-verify-abba: 0-ULP + 1-process M5 Ultra speed gate across 477 served (row, shape) entries` in `tests/gpu_pr15_dflash2_verify_gate.zig`. Family D there runs all four cores at full VOCAB = 248320 with sentinel mutants.
- `q2_lm_head: fail-closed domain, alignment, and alias checks` in `groups/nax_int8/src/q2_lm_head.zig`.
- The all-shader AIR lint in `tools/turbonax_air_check.zig` compiles and checks all 11 generated shaders; the header states zero user stack allocas across them.

## Limits

- Quantize: `K >= 256` and `K % 256 == 0`, `N >= 1`.
- Pass 1: `M` 1 to 12 (`lse0`) or 1 to 8 (`lse1`) and `K` 256 to 65536 for the NAX small-M core; `M = 1` and `K` 256 to 2048 for the GEMV core; `K % 256 == 0`; `vocab` 1 to `n_tot`; `NUM_TGS >= 8`. Only `M` values with a compiled graph are accepted (`q2GemvBundleFor` refuses others).
- Rerank: lse `TOPK` in 1 to 32 and at most `vocab`; nolse requires `topk == 1`, `K >= 256`, `K % 256 == 0`.
- `mask` must be U8 or bool; an out-of-range mask index is not checked by the kernel beyond `col_n < vocab`.
- Metal only.
