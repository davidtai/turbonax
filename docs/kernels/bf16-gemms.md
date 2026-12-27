# MLX-order and 32-column bf16 GEMMs

[Kernel catalog](README.md) · [Dense projections](dense-gemm.md) · [Checks](#how-we-know-it-is-right) · [Entry points](#entry-points)

## What problem it solves

Some products stay in floating point: router GEMMs whose bits must match MLX, and very narrow outputs.
Two small modules of the kernel group `groups/gemm_gather` cover these cases on the matrix units. Neither uses int8.

## How it works

`encodeMlxGemmNt` is MLX's fused NAX GEMM (MLX 0.32.3, `steel_gemm_fused_nax.h`) as one kernel at a fixed 64 x 128 tile.
Each output's K order is MLX's, so each output has the bits of MLX's regular kernel. A `blocked` form sums each block of
256 K values apart and then adds the blocks. `admitted` says which tiles keep MLX's order, and `mlxRegular` says for
which shapes MLX itself runs its regular kernel.

`encodeNarrowGemmN32` computes y [L, 32] = x [L, K] · w [32, K]ᵀ in bf16 with f32 sums, with 16 partials per column added
as a tree and rounded once. It is shaped for DeepSeek-V4.1's 32 indexer head weights over a prompt pass. K must be a
multiple of 256. It is named narrow for its 32-column output. It is not related to the narrow int8 GEMMs of
[narrow.md](narrow.md), which take few activation rows.

## Operands and shapes

The table gives the operands, output and limits of each entry point.

| Entry point | x | w | Output | Limits |
|---|---|---|---|---|
| `encodeMlxGemmNt` | bf16, f16 or f32 [M, K] | bf16, f16 or f32 [N, K] | f32 [M, N], rounded to `out_round` | row-contiguous operands |
| `encodeNarrowGemmN32` | bf16 [L, K] | bf16 [32, K] | bf16, f16 or f32 [L, 32] | K a multiple of 256 |

The kernel pages give every buffer, grid and limit:
[mlx_gemm_nt_core](../../groups/gemm_gather/kernels/mlx_gemm_nt_core.md) and
[narrow_gemm_n32_core](../../groups/gemm_gather/kernels/narrow_gemm_n32_core.md).

## Integer math

These kernels have no integer math. Their order rules are the ones above: MLX's K order for `encodeMlxGemmNt`, a fixed
tree for `encodeNarrowGemmN32`.

## How we know it is right

| Test | What it checks |
|---|---|
| `gpu-pkg-c-parity: 1/5 narrow gemmN32 ...` | Bit for bit against v1's kernel text and against float64, at K 256, 1,024 and 5,120, with each output type and partial row tiles. |
| `gpu-pkg-c-parity: 2/5 mlx_gemm NT ...` | Bit for bit against v1's kernel text and against float64, at DeepSeek-V4.1's router and `wo_a` group shapes, with mixed types and unaligned sizes. |
| `gpu-pkg-c-parity: 5/5 compiled GPU mutants ...` | Planted errors in the kernels fail the comparison. |
| `refusal-parity: ...` (`zig build v2-test`) | The contracts take and refuse the same boundary shapes as v1, except for the differences that the test names. |

`zig build gpu-pkg-c-parity -Dsuite` runs the GPU tests, and `gpu-pkg-c-compile` only builds them.

## Entry points

| Function | Location |
|---|---|
| `encodeMlxGemmNt`, `admitted`, `mlxRegular` | [`mlx_gemm.zig`](../../groups/gemm_gather/src/mlx_gemm.zig) |
| `encodeNarrowGemmN32` | [`narrow.zig`](../../groups/gemm_gather/src/narrow.zig) |
