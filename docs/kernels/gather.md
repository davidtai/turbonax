# Gathered MoE GEMMs over MLX and GGUF formats

[Kernel catalog](README.md) · [Routed experts](hint8-moe.md) · [Example](#worked-example) · [Checks](#how-we-know-it-is-right) · [Entry points](#entry-points)

## What problem it solves

Models that are not stored in HINT8 or HINT4 still have MoE layers: banks in MLX's affine formats, MXFP4, NVFP4, or a
GGUF block format. The kernel group `groups/gemm_gather` runs the gathered GEMMs of such banks on the matrix units. Its
kernels are ports of the v1 kernels that came from mlx-serve ([NOTICE](../../NOTICE) lists them and their oMLX parts).

## How it works

[`gather_qmm.zig`](../../groups/gemm_gather/src/gather_qmm.zig) holds the sorted gather, the row-mapped gather, the
paired gate/up with its SwiGLU epilogues, and a staged schedule with a scatter of the down projection back to token
order. A tile scan first turns the sorted expert ids into tiles of rows, and the gather reads those tiles. One core
serves every format; the format, the group size and the tile are compile-time parts of the graph. The formats are affine
2, 3, 4 and 8 bits at groups of 32, 64 and 128, MXFP4 (one e8m0 scale per 32 values) and NVFP4 (one e4m3 scale per 16
values, with optional per-expert scales). `plan` and `stagedPlan` choose the tile from the shape.

[`decoded_gather.zig`](../../groups/gemm_gather/src/decoded_gather.zig) is the gathered MoE GEMM and fused gate+up over a
row decoder, for GGUF banks. The group ships an f16 decoder; another block format plugs in as a new decoder hook. Each K
step, every thread decodes two units of its weight row into a padded threadgroup tile, and each SIMD group multiplies 32
outputs through `matmul2d`. The pairs are sorted by expert, and each threadgroup takes one 64-row tile.

Each entry point checks its operands against a contract and returns an error for a call that it does not take. The caller
then picks another route.

### Worked example

Eight tokens routed to four experts each give 32 pairs, even when many tokens choose the same expert. That is below the 64-pair minimum of `encodeDecodedGather`. When comparing a sorted gather with a reference, undo the row permutation before comparing each pair.

## Operands and shapes

The table gives the operands and output of each module.

| Module | x | Weights | Output |
|---|---|---|---|
| `gather_qmm` | rows of each (token, expert) pair, sorted by expert or through a row map | affine 2/3/4/8-bit, MXFP4 or NVFP4 banks [E, N, K] | [pairs, N], or token order after the scatter |
| `decoded_gather` | x [pairs ≥ 64, K], sorted by expert, with `offs` and `tiles` [E + 1] | a bank in the decoder's block format | [pairs, N] |

The kernel pages give every buffer, grid and limit:
[gather_qmm_nax_core](../../groups/gemm_gather/kernels/gather_qmm_nax_core.md) and
[decoded_gather_core](../../groups/gemm_gather/kernels/decoded_gather_core.md).

## Integer math

These kernels decode to float and multiply on the float matrix units. They use none of the int8 techniques.

## How we know it is right

| Test | What it checks |
|---|---|
| `gpu-pkg-c-parity: 3/5 decoded_gather ...` | The gathered GEMM and the fused gate+up, with and without the clip, bit for bit against v1's kernel text and against float64. |
| `gpu-pkg-c-parity: 4/5 gather_qmm ...` | The tile scan, every format, plan and epilogue, and the staged tiles with the scatter, bit for bit against v1's kernel text. |
| `gpu-pkg-c-parity: 5/5 compiled GPU mutants ...` | Planted errors in the kernels fail the comparison. |
| `refusal-parity: ...` (`zig build v2-test`) | The contracts take and refuse the same boundary shapes as v1, except for the differences that the test names. |

`zig build gpu-pkg-c-parity -Dsuite` runs the GPU tests, and `gpu-pkg-c-compile` only builds them.

## Entry points

| Function | Location |
|---|---|
| `plan`, `stagedPlan`, `stagedDownWide`, `maxTilesFor` | [`gather_qmm.zig`](../../groups/gemm_gather/src/gather_qmm.zig) |
| `encodeTileScan` | [`gather_qmm.zig`](../../groups/gemm_gather/src/gather_qmm.zig) |
| `encodeGatherQmm`, `encodeGatherQmmPaired` | [`gather_qmm.zig`](../../groups/gemm_gather/src/gather_qmm.zig) |
| `encodeGatherQmmStaged`, `encodeGatherQmmStagedPaired` | [`gather_qmm.zig`](../../groups/gemm_gather/src/gather_qmm.zig) |
| `encodeDecodedGather`, `encodeDecodedGatherGu` | [`decoded_gather.zig`](../../groups/gemm_gather/src/decoded_gather.zig) |
