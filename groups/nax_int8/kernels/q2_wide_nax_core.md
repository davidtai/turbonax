# q2_wide_nax_core

This file holds the two wide-M KGDAG map cores for the 2-bit Q2-G64 draft LM-head Pass-1 scan, covering `M > 12` (`lse0`) / `M > 8` (`lse1`) up to `M = 1024`:

- `Q2G64WideNaxCore` (`BM_CHUNK = 64`, `BN = 128`, `NSG = 4`, `18,432 B` SMEM): served for `M = 13..64` (`lse0`) and `M = 9..64` (`lse1`).
- `Q2G64WideNaxM128Bn64Core` (`BM_CHUNK = 128`, `BN = 64`, `NSG = 4`, `9,216 B` SMEM): served for `M = 65..1024`.

Both cores are kept in a standalone header (including `nax_int8/q2_lm_head_core.qkh.hpp`) so the 45 pre-existing Q2 and dense-trunk pipelines remain byte-for-byte identical in LLVM AIR.

## Graph

The 4 graphs in `groups/nax_int8/src/graphs.zig` come from `makeQ2MapGraph`:

- `nax_int8_q2_g64_wide_nax_lse0_f16` (`Q2G64WideNaxCore` + `Q2G64WideNaxLse0Loader`)
- `nax_int8_q2_g64_wide_nax_lse1_f16` (`Q2G64WideNaxCore` + `Q2G64WideNaxLse1Loader`)
- `nax_int8_q2_g64_wide_nax_m128_bn64_lse0_f16` (`Q2G64WideNaxM128Bn64Core` + `Q2G64WideNaxM128Bn64Lse0Loader`)
- `nax_int8_q2_g64_wide_nax_m128_bn64_lse1_f16` (`Q2G64WideNaxM128Bn64Core` + `Q2G64WideNaxM128Bn64Lse1Loader`)

Each uses `Q2G64Pass1Store` as its store marker.

## Inputs and outputs

| Buffer | Type | Shape | Notes |
|---|---|---|---|
| `x_rot` | F16 | `[M, K]` | Rotated hidden state, 16-byte aligned |
| `wq_q2` | U8 | `[N_TOT, K/4]` | 2-bit packed weights, 4 values per byte |
| `ws_q2`, `wb_q2` | F16 | `[N_TOT, K/64]` | Per-64 group scales and biases |
| `mask` | U8 or bool | `[vocab]` if `has_mask` | Nonzero masks a column |
| `out_v`, `out_i` | F32, I32 | `[M, NUM_TGS, 4]` | Top-4 values and ids per tile |
| `out_max`, `out_sum` | F32 | `[M, NUM_TGS]` | Tile log-sum-exp summary (`lse1` only) |

Params: `Q2NaxSmallMParams { m_rows, k_dim, vocab, num_tgs, has_mask }`.

## Dispatch

Single-owner selection lives in `groups/nax_int8/src/q2_lm_head.zig`: `selectQ2Pass1Kernel(m_rows, k_dim, need_lse)`, `numTgsForPass1Kernel(kernel, vocab)`, `q2Pass1BundleFor(kernel, need_lse)`, `encodeQ2WideNaxWithPso`, `encodeQ2WideNaxM128Bn64WithPso`, and `encodeQ2Pass1WithPso`.

- `Q2G64WideNaxCore`: grid `(NUM_TGS = ceil(vocab / 128), ceil(M / 64), 1)`, threadgroup `(128, 1, 1)`, `18,432 B` SMEM.
- `Q2G64WideNaxM128Bn64Core`: grid `(NUM_TGS = ceil(vocab / 64), ceil(M / 128), 1)`, threadgroup `(128, 1, 1)`, `9,216 B` SMEM.
- `NUM_TGS` must be at least `MIN_NUM_TGS = 8`. Output feeds directly into Pass-2 `Q2Top32RerankBlkCore` (which accepts arbitrary `M >= 1` and `num_tgs >= 8`).

## Exactness

- Math mode: `mlx_safe`.
- Decode matches `Q2G64NaxSmallMCore` bit-for-bit (`half4` mask `0x6400` minus `1024.0h`, `fma(h, qs, qb)` in FP16), NAX `matmul2d` `half -> float` accumulation across `K/64` chunks, BF16 score rounding (`float(bfloat(acc))`), lowest index on ties.
- Non-finite propagation uses IEEE-754 bit-level `Q2FiniteBits::is_finite`, `qs_simd_max_nan_f32`, and `qs_simd_min_u32_fast` (zero non-finite-unsafe intrinsics under fast-math).

## Tests

- `gpu-q2-wide-nax:` in `tests/gpu_q2_wide_nax_gate.zig`: 0-ULP cross-core parity against `Q2G64NaxSmallMCore`, 0-ULP tile-merge parity (`BN=128` vs `BN=64` across `M in {16, 17, 32, 64, 65, 128, 192}`, tail `vocab=1025`), Pass-2 rerank check, repeat determinism, and strict NaN/+Inf/-Inf/f16-dequant-overflow propagation with per-row isolation.
- `gpu-q2-wide-nax-paired:` in `tests/gpu_q2_wide_nax_gate.zig`: 4-case standard `-Dmicrobench` `PairedGate` (`M = 16, 24, 32, 64`, `V = 248320, K = 2048, lse0`) for M5 Ultra under `paired.py` (`-Dprecompile-metal=false`).
- `turbonax-air-check`: 0 stack allocas and 0 outlined functions across all 4 shaders; 45/45 pre-existing Q2 and trunk pipelines unchanged.

## Limits

- `1 <= M <= 1024`, `256 <= K <= 65536`, `K % 256 == 0`, `1 <= vocab <= n_tot`, `NUM_TGS >= 8`.
- Metal 4.0 (NAX) only.
