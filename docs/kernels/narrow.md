# Narrow int8 GEMMs and the small-M quantizer (1 to 64 rows)

[Kernel catalog](README.md) · [Row ranges](../README.md#which-kernel-at-which-width) · [Example](#worked-example) · [Checks](#how-we-know-it-is-right) · [Entry points](#entry-points)

## What problem it solves

Between decode and prefill width, a call has 1 to 64 rows. The dense GEMM's tiles are too tall for so few rows, and a
W8A16 GEMV does not use the int8 rate of the matrix units. The narrow kernels quantize the few activation rows to int8
and run a short int8 × int8 tile.

## How it works

`quantizeActSmallM` rotates and quantizes 1 to 64 rows in one pass. It always uses the H256 rotation, so K must be a
multiple of 256. It writes `I8-H256-RF` (one scale per row) or `I8-H256-B256F` (one scale per row for each 256-block,
stored row-major [M, K/256]). Its codes and scales match the host oracle `quantizeActSmallMOracle` bit for bit.

`gemmI8Narrow` multiplies those codes by int8 weights on a BM × BN tile, which is BM rows by BN columns. NSG, the number
of SIMD groups in a threadgroup, is 2 or 4. `selectNarrowBmFor` picks BM from M alone: 16 for M up to 16, 32 for M 17 to
32 and 64 for M 33 to 64. At BM 16 each SIMD group runs its own `matmul2d(16, BN, 32)` and the groups add in threadgroup
memory. At BM 32 and 64 the SIMD groups share one cooperative op. With RF scales the output has the same bits at every
tile, because the sums are int32 and the epilogue is the same. With B256F scales, BM 16 folds `NSG` block slices apart
and then adds the slices in order, while BM 32 and 64 fold every block in one order. So B256F outputs at M 17 to 64 can
differ in the last bits from those at M 1 to 16. BM 32 and BM 64 fold in the same order. `gemmI8NarrowMulti3` runs one
launch over three quantized inputs that share one weight, split by column ranges.

The B256F scales of `gemmI8Narrow` and `gemmI8NarrowMulti3` are row-major. The dense GEMM, `quantizeI8` and the GEMV use
block-major scales. The shape checks cannot tell the two layouts apart when M or N equals K/256, so a caller must pass
only `quantizeActSmallM`'s scales and row-major weight scales.

`src/w8a8/hint8_decode.zig` adds three related forms. `gemmI8NarrowB256F` takes block-major `ws` [K/256, N] at M 1
to 32 in 16-row tiles. `gemvI8B256SmallM` is a SIMD int8 × int8 GEMV with int32 sums per 256-block at M 1 to 16.
`gemmI8NarrowFused` rotates, quantizes per 256-block and multiplies by row-scaled weights in one launch at M 1 to 16.
It folds `NSG` contiguous block slices, adds the slices in order and multiplies by `ws[n]` once.

### Worked example

At M = 3 and K = 1,024, block quantization produces twelve activation scales in `[3,4]` order. Row quantization produces three. Match the layout when handing the result to `gemmI8Narrow` and use three distinct rows to detect accidental broadcasting.

## Operands and shapes

The table gives the operands, row range and other limits of each entry point.

| Entry point | xq, xs | wq, ws | M | Other limits |
|---|---|---|---|---|
| `quantizeActSmallM` | bf16 or f32 x [M, K] in; int8 [M, K] and f32 [M] or [M, K/256] out | | 1 to 64 | K a multiple of 256 |
| `gemmI8Narrow`, `gemmI8NarrowWithOpts` | from `quantizeActSmallM` | int8 [N, K]; f32 [N] or row-major [N, K/256] | 1 to 64 | BN 32, 64 or 128; NSG 2 or 4 |
| `gemmI8NarrowMulti3` | three inputs of one shape | as above | 1 to 64 | `n0` and `n01` multiples of BN |
| `gemmI8NarrowB256F` | int8 [M, K], f32 [M, K/256] | int8 [N, K], block-major f32 [K/256, N] | 1 to 32 | BN 32 or 64; NSG 2 or 4 |
| `gemmI8NarrowFused` | bf16, f16 or f32 x [M, K] | int8 [N, K], f32 [N] | 1 to 16 | K a multiple of 256; N a multiple of 64 |

## Integer math

The kernels use exact int32 sums, the H256 rotation, the `F` quantizer with correctly rounded division, and fixed
fold orders ([integer-math.md](../integer-math.md) sections 1 to 5). `gemmI8NarrowFused` also quantizes inside the
GEMM's own launch (section 6).

## How we know it is right

| Test (`src/tests.zig`) | What it checks |
|---|---|
| `gpu-nax: hint8_nax_narrow: ...` | `quantizeActSmallM` against its oracle bit for bit (M 1 to 64, K 256 to 9,216). `gemmI8Narrow` and `Multi3` against `foldNarrowRowMajor` bit for bit, and against float64 within 3% relative l2, for RF and B256F, BM 16, 32 and 64, BN 32 to 128 and NSG 2 and 4. Plants and refusals. |
| `gpu-nax: rq reference: ...` | `quantizeActSmallM` (RF) gives the bits of `rq.metal` and `quantizeI8`. |
| `gpu-nax: hint8_decode: gemmI8NarrowFused's host oracle ...` | The host oracle against float64, MLX-free. |
| `gpu-nax: hint8_decode: gemmI8NarrowFused (M 1 to 16, RF) ...` | The GPU kernel against its host oracle bit for bit; late rows and scales fail. |

`gemmI8NarrowB256F` and `gemvI8B256SmallM` have no test in the repository.

## Entry points

| Function | Location |
|---|---|
| `selectNarrowBmFor` | [`src/w8a8/hint8_gemv.zig`](../../src/w8a8/hint8_gemv.zig) |
| `quantizeActSmallM` | [`src/w8a8/hint8_gemv.zig`](../../src/w8a8/hint8_gemv.zig), [`src/root.zig`](../../src/root.zig) |
| `gemmI8NarrowWithOpts`, `gemmI8Narrow` | [`src/w8a8/hint8_gemv.zig`](../../src/w8a8/hint8_gemv.zig) |
| `gemmI8NarrowMulti3WithOpts`, `gemmI8NarrowMulti3` | [`src/w8a8/hint8_gemv.zig`](../../src/w8a8/hint8_gemv.zig) |
| `gemmI8NarrowB256F` | [`src/w8a8/hint8_decode.zig`](../../src/w8a8/hint8_decode.zig) |
| `gemvI8B256SmallM` | [`src/w8a8/hint8_decode.zig`](../../src/w8a8/hint8_decode.zig) |
| `gemmI8NarrowFused` | [`src/w8a8/hint8_decode.zig`](../../src/w8a8/hint8_decode.zig) |
| `quantizeActSmallMOracle`, `foldNarrowRowMajor` | [`tests/ref/w8a8_block_f64.zig`](../../tests/ref/w8a8_block_f64.zig) |
| Kernel text | [`src/w8a8/hint8_nax_narrow.metal`](../../src/w8a8/hint8_nax_narrow.metal), [`src/w8a8/hint8_decode_narrow.metal`](../../src/w8a8/hint8_decode_narrow.metal) |
