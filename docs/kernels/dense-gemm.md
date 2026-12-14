# Dense GEMMs and the int8 quantizer

[Kernel catalog](README.md) · [Scale layouts](../README.md#scale-layouts) · [Example](#worked-example) · [Checks](#how-we-know-it-is-right) · [Entry points](#entry-points)

## What problem it solves

A linear layer at prefill width multiplies many activation rows by one weight, and the matrix units do this work. The
dense GEMMs compute y = x · wᵀ with the weight stored as [N, K], for any number of rows M. They come in three kinds:
int8 with row scales, int8 with block scales, and bf16. The int8 kinds compute the folds of [HINT8](../formats/hint8.md)
exactly, and the quantizer `quantizeI8` makes their int8 operands.

## How it works

`gemmI8` multiplies int8 x [M, K] by int8 w [N, K] into int32 sums and scales each output once, as
`y = T(float(sum) × xs[m] × ws[n])`. The specification calls the f32 steps after the integer sums the fold, and this
one is the `RF` fold. `gemmBf16` multiplies bf16 operands into f32 sums. Both
run one kernel text, `src/kernels/gemm.metal`. One threadgroup computes one BM × BN output tile, and NSG SIMD groups
share one `matmul2d` op. M is read at run time, so one pipeline serves every row count. The kernel config (tile,
SIMD-group count, tile order, split-K) comes from a table keyed by machine, kind, N, K and M (`src/tune.zig`). The
repository README describes the table and the rows it holds.

Under split-K, each threadgroup stores the raw sums of its K slice, and `src/kernels/reduce.metal` adds the slices in
slice order and applies the scales. Int32 slices add exactly, so a split-K `gemmI8` gives the bits of the unsplit GEMM.

`gemmI8Block` computes the block folds `B<b>F` and `B<b>F/RF` for b of 32, 64, 128 or 256. Its caller passes a config,
usually from `blockConfigFor(format, M, N, K)`, which takes the tile from the table `tune.block_rows`. `blockConfigFor`
returns null for a row-scaled format, which goes through `gemmI8` instead. It sums each K-block in int32 and folds it
into an f32 accumulator with `fma`, in block order. It has two layouts. Layout C (config mode 2) runs the cooperative
tile of `gemm.metal`, stages the block scales in threadgroup memory, and supports split-K. Layout S (config mode 3,
`src/w8a8/w8a8_fold.metal`) gives each of 8 SIMD groups its own 16 × 64 × 32 int8 MMA, so one SIMD group can fold while
the others multiply. Layout S needs N to be a multiple of 64.

`src/w8a8/w8a8.zig` holds a second int8 tile GEMM, the W8A8 tile that mlx-serve used for its linears. It uses the
`gemmI8` formula and order, so it gives the same bits, and it has a SwiGLU epilogue. It uses one tile shape per
row count: BM 128 × BN 64 below 8,192 rows, and 64 × 128 from 8,192 rows.

`quantizeI8` makes the int8 operands. It applies the `H<h>` rotation and the `F` quantizer to a bf16 or f32 operand,
one row per threadgroup (`src/w8a8/w8a8_quant.metal`). `src/w8a8/rq.metal` holds the same quantizer for `I8-H256-RF`
as Metal functions (`RQ_HEADER`) that a consumer's own kernels can include.

### Worked example

With M = 32, N = 128 and K = 512, `gemmI8` consumes 32 activation scales and 128 weight scales. If the two 256-wide halves have different scales, use the block path. Test with unequal scales so a single final multiply cannot accidentally pass.

## Operands and shapes

The table lists the main operands. T is bf16, f16 or f32.

| Entry point | x | w | Scales | Limits |
|---|---|---|---|---|
| `gemmI8` | int8 [M, K] | int8 [N, K] | f32 `xs` [M], `ws` [N] | K a multiple of 64, 64 to 65,536 |
| `gemmBf16` | bf16 [M, K] | bf16 [N, K] | none | as above |
| `gemmI8Block` | int8 [M, K] | int8 [N, K] | f32 block-major [K/b, M] and [K/b, N], or `ws` [N] for `/RF` | b of 32 to 256; layout S needs N a multiple of 64 |
| `w8a8.gemm` | int8 [M, K] | int8 [N, K] | f32 [M] and [N] | N even with the SwiGLU epilogue |
| `quantizeI8` | bf16 or f32 [rows, K] | | writes `gemmI8Block` or `gemmI8` layouts | the format must be valid for K |

A call outside the limits fails with `error.TurboNaxBadShape`. Each entry point has a refusal function that returns
the reason in words. `gemmWith` and the HINT8 entry points also print the reason to stderr.

## Integer math

The kernels use exact int32 sums, the K ≤ 65,536 bound that keeps them in range, the exact block sums of `B<b>F`,
the fixed fold order and the exact split-K reduce. [integer-math.md](../integer-math.md) sections 1, 4 and 5 describe
each one.

## How we know it is right

The host oracle `w8a8_block_f64` computes every format to the bit, with no MLX. The GPU tests compare against it or
against exact integer sums. The tests are in `src/suite.zig` and run from `src/tests.zig`.

| Test | What it checks |
|---|---|
| `gpu-nax: gemm int8 correct` (`suite.correctness`, `suite.zig`) | Every candidate config, full and edge tiles. With unit scales every f32 output equals its int32 sum. A planted shifted row fails. |
| `gpu-nax: gemmI8Block: ...` (`suite.zig`) | Every B and B/R fold on layouts C and S, split-K and one row, against the oracle's bits. Planted late rows and wrong block scales fail. |
| `gpu-nax: quantizeI8: ...` (`suite.zig`) | Codes and scales against the oracle bit for bit at K 1,152, 2,304 and 3,072. An unrotated reference fails. |
| `gpu-nax: rq reference: ...` (`suite.zig`) | `rq.metal`, `quantizeI8` and `quantizeActSmallM` give the same bits. |
| `gpu-nax: w8a8 tile matches gemmI8` (`suite.zig`) | The W8A8 tile gives `gemmI8`'s bits at both tile heights. |
| `gpu-nax: mpp layout: ...` | The destination layout of every launched `matmul2d` op on the running OS. |

The correctness tests of `gemmI8` and `gemmBf16` use three bounds. With unit scales, each f32 output of `gemmI8` must
equal its int32 sum exactly. With random scales, the CPU computes T(float(sum) × xs × ws) in f32, and each output must
be within one unit in the last place of T of that value. Each `gemmBf16` output must be within 1e-3 × Σ|xₖ·wₖ| of the
float64 product, plus the output type's own rounding.

## Entry points

| Function | Location |
|---|---|
| `gemmI8` | [`src/root.zig`](../../src/root.zig) |
| `gemmBf16` | [`src/root.zig`](../../src/root.zig) |
| `gemmWith` (explicit config) | [`src/root.zig`](../../src/root.zig) |
| `blockConfigFor` | [`src/root.zig`](../../src/root.zig) |
| `gemmI8Block` | [`src/root.zig`](../../src/root.zig) |
| `quantizeI8` | [`src/root.zig`](../../src/root.zig) |
| `w8a8.gemm` | [`src/w8a8/w8a8.zig`](../../src/w8a8/w8a8.zig) |
| `tune.pick`, `tune.candidates` | [`src/tune.zig`](../../src/tune.zig) |
| `w8a8_block_f64.fold`, `.quantize` | [`src/w8a8/w8a8_block_f64.zig`](../../src/w8a8/w8a8_block_f64.zig) |
