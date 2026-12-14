# Gathered MoE GEMMs over MLX and GGUF formats

[Kernel catalog](README.md) · [Routed experts](hint8-moe.md) · [Example](#worked-example) · [Checks](#how-we-know-it-is-right) · [Entry points](#entry-points)

## What problem it solves

Models that are not stored in HINT8 or HINT4 still have MoE layers: banks in MLX's affine formats, MXFP4, NVFP4, or a
GGUF block format. MLX's `gather_qmm` serves them, but not on the matrix units for every shape. These modules run the
gathered GEMMs of such banks on the matrix units. They came from mlx-serve on 2026-11-29, unchanged except for their
imports ([NOTICE](../../NOTICE) lists them and their oMLX parts).

## How it works

`src/gather/gather.zig` holds the sorted gather, the row-mapped gather, the paired gate/up with its SwiGLU epilogues,
and a staged schedule with a scatter of the down projection back to token order. One kernel text serves every format.
The format and the group size are compile-time parameters, such as `GS`, `BITS` and `MX`. The formats are affine 2, 3, 4
and 8 bits at groups of 32, 64 and 128, MXFP4 (one e8m0 scale per 32 values) and NVFP4 (one e4m3 scale per 16 values,
with optional per-expert scales). Each entry point returns null where it does not take a call, and the caller then runs
MLX's own gather. The first call of each kernel and shape class runs a canary against MLX's gather, and a canary that
fails turns that class off.

`src/decoded_gather/` is the gathered MoE GEMM and fused gate+up over a decoder that the consumer supplies, for GGUF
banks. The consumer composes the kernel from this module's body and its own block decoders. Each K step, every
thread decodes two units of its weight row into a padded threadgroup tile, and each SIMD group multiplies 32 outputs
through `matmul2d`. The pairs are sorted by expert, and each threadgroup takes one 64-row tile.

### Worked example

Eight tokens routed to four experts each give 32 pairs, even when many tokens choose the same expert. That is below the 64-pair minimum for `decoded_gather`. When comparing a sorted gather with a reference, undo the row permutation before comparing each pair.

## Operands and shapes

The table gives the operands and output of each module.

| Module | x | Weights | Output |
|---|---|---|---|
| `gather` | rows of each (token, expert) pair, sorted by expert or through a row map | affine 2/3/4/8-bit, MXFP4 or NVFP4 banks [E, N, K] | [pairs, N], or token order after the scatter |
| `decoded_gather` | x [pairs ≥ 64, K], sorted by expert, with `offs` and `tiles` [E + 1] | a bank in the consumer's block format | [pairs, N] |

## Integer math

These kernels decode to float and multiply on the float matrix units. They use none of the int8 techniques. The fp4
scales are decoded by the consumer's shared header (`sdk.nax_host.fp4_scale_header`).

## How we know it is right

| Test (`src/tests.zig`) | What it checks |
|---|---|
| `gpu-nax: gather: ...` (14) | Bit for bit against MLX's gather and the composed projections, every fp4 code and scale code, NaN rows, per-expert scales, the staged schedule, a planted plan mismatch, the planner and the canary latch. |
| `gpu-nax: gather: ... float64 ...` (2), `gather_fp4_f64` (3) | Against float64 on every format, and at DeepSeek-V4.1's served shapes in NVFP4 and MXFP4; planted errors fail. |
| `gpu-nax: decoded_gather: ...` | The gathered GEMM and the fused gate+up, with and without the clip, against float64 on ragged expert runs; planted errors fail. |

## Entry points

| Function | Location |
|---|---|
| `plan`, `scanTiles` | [`src/gather/gather.zig`](../../src/gather/gather.zig) |
| `sortedGather`, `sortedGatherPrompt` | [`src/gather/gather.zig`](../../src/gather/gather.zig) |
| `sortedGatherMapped` | [`src/gather/gather.zig`](../../src/gather/gather.zig) |
| `sortedGateUp` and its scaled, weighted and fused forms | [`src/gather/gather.zig`](../../src/gather/gather.zig) |
| `sortedGateUpRouted`, `sortedGateUpRoutedStaged` | [`src/gather/gather.zig`](../../src/gather/gather.zig) |
| `sortedGatherPromptStaged`, `sortedGatherPromptStagedTok` | [`src/gather/gather.zig`](../../src/gather/gather.zig) |
| `decoded_gather` kernel bodies (`BODY`, `BODY_GU`) | [`src/decoded_gather/decoded_gather.zig`](../../src/decoded_gather/decoded_gather.zig) |
