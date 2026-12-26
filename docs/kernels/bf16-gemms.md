# MLX-order and 32-column bf16 GEMMs

[Kernel catalog](README.md) · [Dense projections](dense-gemm.md) · [Checks](#how-we-know-it-is-right) · [Entry points](#entry-points)

## What problem it solves

Some products stay in bf16: router GEMMs whose bits must match MLX, and very narrow outputs.
Two small modules cover these cases on the matrix units. Neither uses int8.

## How it works

`mlx_gemm` is MLX's fused NAX GEMM (MLX 0.32.3, `steel_gemm_fused_nax.h`) as one custom kernel at a tile that the
caller gives. At every tile that `admitted` takes, each output's K order is MLX's, so each output has the bits of MLX's
regular kernel. A `blocked` form sums each BK block apart and then adds the blocks.

`narrow.gemmN32` computes y [L, 32] = x [L, K] · w [32, K]ᵀ in bf16 with f32 sums, with 16 partials per column added as
a tree and rounded once. It is shaped for DeepSeek-V4.1's 32 indexer head weights over a prompt pass. K must be a
multiple of 256. The module is named `narrow` for its 32-column output. It is not related to the narrow int8 GEMMs of
[narrow.md](narrow.md), which take few activation rows.

## Operands and shapes

The table gives the operands, output and limits of each entry point.

| Entry point | x | w | Output | Limits |
|---|---|---|---|---|
| `mlx_gemm.launch` | float [M, K] | float [N, K] | f32 [M, N], rounded to `out_r` | the tiles `admitted` takes |
| `narrow.gemmN32` | bf16 [L, K] | bf16 [32, K] | [L, 32] | K a multiple of 256 |

## Integer math

These kernels have no integer math. Their order rules are the ones above: MLX's K order for `mlx_gemm`, a fixed tree
for `gemmN32`.

## How we know it is right

| Test (`src/tests.zig`) | What it checks |
|---|---|
| `gpu-nax: mlx_gemm_f64: ...` | Against float64 at DeepSeek-V4.1's router and `wo_a` group shapes, single and blocked sums; planted errors fail. |
| `gpu-nax: narrow_f64: ...` | Against float64 at K 5,120 and 1,024, f32 and bf16 out, a partial row tile; planted errors fail. |

## Entry points

| Function | Location |
|---|---|
| `mlx_gemm.admitted`, `.mlxRegular`, `.launch` | [`src/mlx_gemm/mlx_gemm.zig`](../../src/mlx_gemm/mlx_gemm.zig) |
| `narrow.gemmN32` | [`src/narrow/narrow.zig`](../../src/narrow/narrow.zig) |
