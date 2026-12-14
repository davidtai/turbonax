# Quantized matmuls over MLX affine banks

[Kernel catalog](README.md) · [Scale layouts](../README.md#scale-layouts) · [Example](#worked-example) · [Checks](#how-we-know-it-is-right) · [Entry points](#entry-points)

## What problem it solves

Many packs store their linears in MLX's affine format: codes of 2 to 8 bits with a scale and a bias per group. MLX's
`quantized_matmul` serves them, but at verify widths and at prefill width it leaves parts of the matrix units unused,
and its bits for a row can depend on how many other rows the same call holds. These four modules came from mlx-serve.
They run affine banks on the matrix units for those cases.

## How it works

`lane_qmm` is a row-exact matmul for 4-, 5-, 6- and 8-bit weights at 1 to 128 rows. It ports TensorFold's
`lane_qmm.py`, by way of mlx-serve (TensorFold is an open-source kernel project; see [NOTICE](../../NOTICE)). Each 64- or 32-value input
group runs one fixed 16-row `matmul2d` over the packed codes, or 32 rows at a time past 16 rows. P is the result of that
`matmul2d`, the product of the activation group and the raw codes. XS is the sum of the activation group. The kernel
then computes `C = s × P + b × XS` in group order in fp32, where s and b are the group's scale and bias. K slices are
added in slice order, and the slice count follows the weight's shape only. So a row's bits never depend on the number of
rows in the call, and a verify window gives the one-row step's bits. `tileInPlace` can reorder a weight in its own
buffer so that each column tile's group is one contiguous block. Past 128 rows, a tiled weight takes `PREFILL`, MLX's
NAX qmm with the tiled addressing. An optional int8 prefill quantizes the activation rows and multiplies them as int8.

`qmm_int8` is an opt-in, lossy int8-activation prefill for 2-bit Prism packs, whose linears hold 2-bit MLX affine codes,
such as the Bonsai packs ([Terms](../README.md#terms)). It quantizes the activation to int8 per 128-group and expands
the 2-bit codes to int8 in registers as the right operand of a 32 × 32 × 128 int8 multiply. The affine bias needs the
activation codes' sum, so the output is `y = Σ_g as[m, g] × (s[n, g] × C[m, n, g] + b[n, g] × rs[m, g])` with `rs` the
group's code sum. The register layout reads K in a fixed 4 × 4 transposed order inside each 16-value block, and the
quantizer writes the activation in the same order, so the integer products do not change. An option rotates the
activation by a signed Hadamard transform over 1,024-value blocks first.

`qmv_nax2` is the 2-bit route at verify widths 6 to 16. Every 16-value K step dequantizes directly into the right
operand of one 16 × 32 × 16 multiply-accumulate, with the scale and bias folded in f32, so the codes never reach memory.

`vqmm_nax` is the verify GEMM's m16 tile over affine banks of 4, 5, 6 and 8 bits at groups of 32, 64 and 128. Its body
is the kernel of MTPLX, an open-source MLX project, unchanged ([NOTICE](../../NOTICE)). Eight SIMD groups each take a
K/8 chunk, dequantize a 16 × 32 tile into threadgroup memory, run a 16 × 32 × 16 `matmul2d` into fp32, and the
threadgroup adds the 8 partial tiles.

### Worked example

A four-bit affine weight with group size 64 and M = 8 fits the bit, group and row limits of `lane_qmm`. A two-bit weight fails the first check even at the same width. Inspect the two-bit path and its activation grouping before reusing a buffer.

## Operands and shapes

The table gives the weight bits, group sizes and row range of each module.

| Module | Bits | Groups | Rows |
|---|---|---|---|
| `lane_qmm` | 4, 5, 6, 8 | 32 or 64 | 1 to 128; any with a tiled weight |
| `qmm_int8` | 2 | 128 (activation) | prefill width |
| `qmv_nax2` | 2 | the pack's | 6 to 16 |
| `vqmm_nax` | 4, 5, 6, 8 | 32, 64, 128 | the m16 tile (rows padded by the caller) |

## Integer math

`qmm_int8` uses exact int32 products, integer code sums for the affine bias, and a shared K permutation of both
operands ([integer-math.md](../integer-math.md) section 10). `lane_qmm` keeps a fixed group and slice order, which
makes it row-exact (section 10).

## How we know it is right

| Test (`src/tests.zig`) | What it checks |
|---|---|
| `gpu-nax: lane_qmm: ...` (5), `lane_qmm_f64` | Every row of an R-row call equals its one-row call bit for bit up to 128 rows, at 4, 5, 6 and 8 bits, tiled or not; past 128 rows MLX's qmm bits; the int8 prefill is the int8 activation's fp32 product; against float64. |
| `gpu-nax: qmm_int8: ...` (9) | Error within a small multiple of stock at prefill width; the fused rotation equals rotating first, bit for bit; declines and caches. |
| `gpu-nax: qmv_nax2: ...` (6) | Routing; no worse than stock `quantized_matmul` against f32 truth at M 6 to 16; the half dequant equals the f32 dequant bit for bit. |
| `gpu-nax: vqmm_nax_f64: ...` | Against float64 at 4, 5, 6 and 8 bits and groups 32, 64 and 128; planted errors fail. |

## Entry points

| Function | Location |
|---|---|
| `lane_qmm.qmm`, `.tiledQmm`, `.tileInPlace` | [`src/qmm/lane_qmm.zig`](../../src/qmm/lane_qmm.zig) |
| `lane_qmm.int8QuantizeRows` | [`src/qmm/lane_qmm.zig`](../../src/qmm/lane_qmm.zig) |
| `qmm_int8.qmm`, `.qmmRotated` | [`src/qmm/qmm_int8.zig`](../../src/qmm/qmm_int8.zig) |
| `qmm_int8.quantizeRows`, `.rotateQuantizeRows` | [`src/qmm/qmm_int8.zig`](../../src/qmm/qmm_int8.zig) |
| `qmv_nax2.formFor`, `.qmm` | [`src/qmm/qmv_nax2.zig`](../../src/qmm/qmv_nax2.zig) |
| `vqmm_nax.launch` | [`src/linear/vqmm_nax.zig`](../../src/linear/vqmm_nax.zig) |
