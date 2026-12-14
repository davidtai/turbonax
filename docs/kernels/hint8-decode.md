# HINT8 decode GEMVs (1 to 16 rows)

[Kernel catalog](README.md) · [Decode modes](modes.md#decode-and-token-selection) · [Example](#worked-example) · [Checks](#how-we-know-it-is-right) · [Entry points](#entry-points)

## What problem it solves

A decode step, or the verify step of speculative decoding, multiplies 1 to 16 activation rows by each weight. At
these widths every weight byte is read for very few products, so memory reads set the time. These kernels read HINT8
int8 weights directly. Most of them keep the activation in float (W8A16), so no activation quantizer runs and the
activation keeps its precision.

## How it works

The caller first rotates the activation with the weight's `H<h>` (`rotateHint8`, h of 64, 128 or 256). The result
`x_rot` is f32, bf16 or f16. `gemvHint8PreRotated` takes the f32 and bf16 forms, and the HINT8 and HINT4 MoE decode
GEMVs also take the f16 form. Several weights that share one input can reuse one `x_rot`. `gemvHint8` rotates x itself
and rounds `x_rot` to bf16, even when x is f32 (`src/root.zig`). To keep an f32 `x_rot`, call
`rotateHint8XWithDtype(x, .float32)` and then `gemvHint8PreRotated`.

`gemvHint8` is the general HINT8 GEMV. Each output row is split over B_BLK / 16 lanes, where B_BLK is the GEMV's inner
block. Each lane reads 16 consecutive int8 weights of every block with one `uint4` load. The lane converts them to f32
and forms four 4-wide dot products with `x_rot`. With block scales it folds each block as `fma(dot, ws[g, n], acc)`.
With a row scale it adds the dots and multiplies by `ws[n]` once at the end. The lanes of a row then add with
`simd_shuffle_xor`. No threadgroup memory and no barrier are used. The kernel finds the scale layout from the shape of
`ws`. A `ws` of [K/B_BLK, N] is block-scaled and block-major, and a `ws` of [N] is row-scaled. [HINT8, "Kernels with
their own layout or order"](../formats/hint8.md#kernels-with-their-own-layout-or-order) specifies this sum order.

B_BLK is the rotation size h of `HINT8` at K, except for row-scaled weights with h = 256 at M ≥ 4, where it is 128
(`resolveRowBBlk`). So on those weights the same row can give different last bits at M ≤ 3 and at M ≥ 4.

`Multi3` forms run one launch over three inputs, for example the q, k and v projections of one layer: output rows
[0, n0) read the first input, [n0, n01) the second and the rest the third.

`src/w8a8/hint8_decode.zig` adds the Qwen4 decode forms. One GEMV takes an explicit SIMD-group count and prefetches
the weight. Another rotates in threadgroup memory within a single launch, and the code marks it experimental.
`gemvHint8SwigluRotInput` applies SwiGLU, the H256 rotation and a B256F GEMV in one launch (M 1 to 4, K 512). The
LM-head GEMVs return an argmax or a top-k. One of them quantizes the HINT8 weight to a 4-bit copy (Q4-G64). Another
scans a 2-bit copy (Q2-G64) for 32 candidates and rescores them with the exact HINT8 rows. `gemvQ4G64PreRotated` is
a GEMV over MLX's affine 4-bit packing.

Two kernels put the product on the matrix units with a bf16 × int8 `matmul2d`. `gemvHint8W8a16HwPreRotated` takes
row-scaled weights. `gemvW8a16B256PreRotated` (module `hint8_w8a16_b256`) takes `I8-H256-B256F` weights. It runs one
16 × 32 × 256 op per 256-block, scales each block's result by `ws[g, n]`, and adds the blocks and the K splits in
threadgroup memory.

### Worked example

For a single token with K = 2,048 and B_BLK = 256, the block scale tensor has eight rows and N columns. If the caller already rotated the input to f32, pass that result to `gemvHint8PreRotated`. Compare against `gemvHint8` on the original input to catch a second rotation.

## Operands and shapes

The table gives the operands, scales and row range of each entry point.

| Entry point | x | w | Scales | M |
|---|---|---|---|---|
| `gemvHint8`, `gemvHint8PreRotated` | f32 or bf16 [M, K] (`x_rot` for `PreRotated`); K a multiple of 64 up to 65,536 (h 64 to 256) | int8 [N, K], HINT8 or HINT8-RF | [K/B_BLK, N] or [N] | 1 to 16 |
| `gemvHint8W8a16HwPreRotated` | bf16 `x_rot` [M, K] | int8 [N, K] | [N] | 1 to 16 |
| `gemvW8a16B256PreRotated` | bf16 `x_rot` [M, K] | int8 [N, K], `I8-H256-B256F` | [K/256, N] | 1 to 16 |
| `gemvQ4G64PreRotated` | `x_rot` [M, K] | MLX affine 4-bit [N, K/8] u32 | scales and biases [N, K/64] | 1 to 16 |

## Integer math

These kernels use W8A16 products with fixed fold orders ([integer-math.md](../integer-math.md) sections 5 and 9) and
the signed Hadamard rotation (section 2). The 2-bit LM-head scan with an exact rerank is in section 10.

## How we know it is right

| Test (`src/tests.zig`) | What it checks |
|---|---|
| `gpu-nax: hint8_gemv` | `gemvHint8` against float64 at M 1 to 16 and K 64 to 3,072, block and row scales; NSG 2 against NSG 4 bit for bit; plants and refusals. |
| `gpu-nax: rotateHint8 (...)` | The rotation at H 64 and 256, M 1, 8 and 64. |
| `gpu-nax: hint8_decode: gemvQ4G64PreRotated ...` | Against MLX's `quantized_matmul` and the float64 sum. |
| `gpu-nax: hint8_decode: gemvHint8W8a16HwPreRotated ...` | Against float64 and `gemvHint8PreRotated`; a planted late row fails. |
| `gpu-nax: hint8_w8a16_b256: ...` | Against `gemvHint8PreRotated` (relative l2 at most 1e-4 with f32 output, 5e-3 otherwise) and `gemmI8Block` (at most 0.03) (`src/w8a8/hint8_w8a16_b256.zig`). |

The repository has no test for the prefetch and fused GEMVs, `gemvHint8SwigluRotInput`, or the LM-head argmax, top-k
and Q2 forms.

## Entry points

| Function | Location |
|---|---|
| `rotateHint8`, `rotateHint8XWithDtype`, `rotateHint8X` | [`src/w8a8/hint8_gemv.zig`](../../src/w8a8/hint8_gemv.zig) |
| `resolveRowBBlk` | [`src/w8a8/hint8_gemv.zig`](../../src/w8a8/hint8_gemv.zig) |
| `gemvHint8PreRotatedWithOptsNsg`, `gemvHint8PreRotated`, `gemvHint8` | [`src/w8a8/hint8_gemv.zig`](../../src/w8a8/hint8_gemv.zig) |
| `gemvHint8PreRotatedMulti3` | [`src/w8a8/hint8_gemv.zig`](../../src/w8a8/hint8_gemv.zig) |
| `gemvHint8PreRotatedWithPipe`, `gemvHint8Fused` | [`src/w8a8/hint8_decode.zig`](../../src/w8a8/hint8_decode.zig) |
| `gemvHint8BlockArgmax`, `gemvQ4G64TopK`, `gemvQ2G64Top32RerankHint8` | [`src/w8a8/hint8_decode.zig`](../../src/w8a8/hint8_decode.zig) |
| `gemvHint8SwigluRotInput` | [`src/w8a8/hint8_decode.zig`](../../src/w8a8/hint8_decode.zig) |
| `gemvQ4G64PreRotated` | [`src/w8a8/hint8_decode.zig`](../../src/w8a8/hint8_decode.zig) |
| `gemvHint8W8a16HwPreRotated` | [`src/w8a8/hint8_decode.zig`](../../src/w8a8/hint8_decode.zig) |
| `gemvW8a16B256PreRotated`, `gemvW8a16B256` | [`src/w8a8/hint8_w8a16_b256.zig`](../../src/w8a8/hint8_w8a16_b256.zig) |
| `q2Pass1Scan`, `q2Top32RerankPass2`, `greedyArgmaxQ2G64Fast` | [`src/w8a8/hint8_decode.zig`](../../src/w8a8/hint8_decode.zig) |
