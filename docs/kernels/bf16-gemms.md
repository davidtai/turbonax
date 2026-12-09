# Batched, MLX-order and 32-column bf16 GEMMs

Date: 2026-12-08. Source: TurboNAX `main` at 563004a. "We" are the TurboNAX maintainers.

## What problem it solves

Some products stay in bf16: per-head projections, router GEMMs whose bits must match MLX, and very narrow outputs.
Three small modules cover these cases on the matrix units. None of them uses int8.

## How it works

`batched.bmmBf16` runs one bf16 GEMM a batch for up to 1,024 batches in one launch, with the batches on the grid's z
axis. It computes y[b] = x[b] · w[b] with f32 sums. It reads every operand through its strides, so a strided view,
such as the heads of a projection's output, goes in with no copy. The weight can be [B, N, K] (y = x · wᵀ) or
[B, K, N] (y = x · w), and the output can be [B, M, N] or [M, B × N], with each row's batches side by side. The
products are the ones MLX's batched matmul takes; only the order of each sum's terms differs. Its configs come from
the tuning table `tune.bmm_rows`.

`mlx_gemm` is MLX's fused NAX GEMM (MLX 0.32.3, `steel_gemm_fused_nax.h`) as one custom kernel at a tile that the
caller gives. At every tile that `admitted` takes, each output's K order is MLX's, so the words are those of MLX's
regular kernel. A `blocked` form sums each BK block apart and then adds the blocks.

`narrow.gemmN32` computes y [L, 32] = x [L, K] · w [32, K]ᵀ in bf16 with f32 sums, with 16 partials a column added
as a tree and rounded once. It is shaped for DeepSeek-V4.1's 32 indexer head weights over a prompt pass. K must be a
multiple of 256.

## Operands and shapes

| Entry point | x | w | Output | Limits |
|---|---|---|---|---|
| `batched.bmmBf16` | bf16 [B, M, K] or [1, B, M, K], any strides | bf16 [B, N, K] or [B, K, N], any strides | [B, M, N] or [M, B × N] in bf16, f16 or f32 | B up to 1,024; K a multiple of 64; strides below 2^31 |
| `mlx_gemm.launch` | float [M, K] | float [N, K] | f32 [M, N], rounded to `out_r` | the tiles `admitted` takes |
| `narrow.gemmN32` | bf16 [L, K] | bf16 [32, K] | [L, 32] | K a multiple of 256 |

## Integer math

These kernels have no integer math. Their order rules are the ones above: MLX's K order for `mlx_gemm`, a fixed tree
for `gemmN32`.

## How we know it is right

| Test (`src/tests.zig`) | What it checks |
|---|---|
| `gpu-nax: bmm bf16 correct` | Strided views, both weight layouts and both output layouts, every candidate config; the table's path against MLX's float64 distance; two plants; the refusals. |
| `gpu-nax: mlx_gemm_f64: ...` | Against float64 at DeepSeek-V4.1's router and `wo_a` group shapes, single and blocked sums; planted errors fail. |
| `gpu-nax: narrow_f64: ...` | Against float64 at K 5,120 and 1,024, f32 and bf16 out, a partial row tile; planted errors fail. |

The repository README gives measured speeds of the batched GEMM against the served MLX call (batched slot-shape bench,
M5 Ultra, 2026-11-30).

## Entry points

| Function | Location |
|---|---|
| `batched.bmmBf16`, `.bmmWith`, `.refusal` | `src/batched/batched.zig:61`, `:95`, `:67` |
| `mlx_gemm.admitted`, `.mlxRegular`, `.launch` | `src/mlx_gemm/mlx_gemm.zig:25`, `:37`, `:122` |
| `narrow.gemmN32` | `src/narrow/narrow.zig:25` |
