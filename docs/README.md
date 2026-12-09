# TurboNAX documentation

Date: 2026-12-08. Source: TurboNAX `main` at 563004a. "We" are the TurboNAX maintainers. These pages describe the
code on `main`; where a page uses a branch, it says so.

TurboNAX is a Zig library of integer and low-bit GEMM kernels for Apple M5-class GPUs, whose matrix units MLX calls
NAX. It also holds the attention, mixture-of-experts and model-specific kernels that run around those GEMMs. Where a
page says that a kernel is bit-identical, it names the oracle or the other kernel that it matches, and the test that
checks it. The repository [README](../README.md) covers building, the `sdk` contract, the tuning table and the
measured format rates.

## The problem

A large language model spends most of its time in matrix products, and on an M5 GPU those products run on the matrix
units. These units multiply int8 operands at twice the rate of bf16: on the M5 Ultra the int8 × int8 compute ceiling
is 260.2 TOP/s and the bf16 ceiling is 130.6 TFLOP/s (repository README, "Measured format rates", compute-ceiling
test, M5 Ultra, 2026-11-29). The fp8 and fp4 operand formats run at the bf16 rate or below. So the fastest way to
multiply is in int8. The difficulty is to put weights and activations into int8 without losing too much accuracy, and
to do it so that every kernel gives the same bits as a reference that anyone can run.

## The idea

TurboNAX first rotates both operands along K with a signed block Hadamard transform. A large value in one column then
spreads over its whole block, so the block's largest value is closer to the rest and the int8 grid fits it better. The
rotation is orthogonal, so the product of the rotated operands equals the product of the originals. Next, each row,
or each 256-value block of a row, is quantized to int8 with one f32 scale. The matrix units multiply the int8 codes and
add them into int32, which is exact. Finally, a few f32 operations apply the scales in an order that the specification
fixes. A host oracle computes the same operations, and the tests compare the GPU output with it bit for bit.

## The formats

The formats follow from that idea. `HINT8` is the int8 format: the rotation, int8 codes and f32 scales per 256-value
block, or per row in `HINT8-RF`. `HINT4L` stores weights in 4 bits, and a lookup table decodes each code to an int8
value in the units of a HINT8 block scale. So a HINT4L weight multiplies the same activations on the same int8 units,
and a model can hold a HINT8 trunk beside HINT4L experts.

| Format | What it is | Specification |
|---|---|---|
| `HINT8` | Signed Hadamard rotation, int8 codes, one f32 scale a 256-value block (`I8-H256-B256F`), or a row-scaled form for narrow K | [formats/hint8.md](formats/hint8.md) |
| `HINT8-RF` | The same rotation with one f32 scale a row (`I8-H<h>-RF`); the form of the `hint8-rf` pack | [formats/hint8.md](formats/hint8.md) |
| `HINT4L` | 4-bit codes decoded by a lookup table to int8, one f32 scale a 256-value block; variants `L4G16`, `L4G32` and `L4G16-M8` | [formats/hint4.md](formats/hint4.md) |

The old path [int8-formats.md](int8-formats.md) points to the HINT8 specification.

## The kernels

The kernels run these formats at every width a model needs. Prompt-width GEMMs use full int8 tiles. Decode and verify
steps of 1 to 16 rows read the int8 weights with the activation kept in float, because there the weight bytes, not the
arithmetic, set the time. Between them, narrow kernels quantize a few rows and run short int8 tiles. The
mixture-of-experts kernels fuse routing, both expert projections, SwiGLU and the activation quantizer. Other modules
came from mlx-serve and serve formats outside HINT8, such as MLX's affine and fp4 banks.

| Family | What it does | Page |
|---|---|---|
| Dense GEMMs | `gemmI8`, `gemmI8Block` and `gemmBf16` at any row count, split-K, the W8A8 tile, and the `quantizeI8` quantizer | [kernels/dense-gemm.md](kernels/dense-gemm.md) |
| HINT8 decode GEMVs | W8A16 GEMVs at 1 to 16 rows, the rotation, LM-head argmax and top-k, and the bf16 × int8 matrix-unit GEMVs | [kernels/hint8-decode.md](kernels/hint8-decode.md) |
| Narrow int8 GEMMs | The small-M quantizer and int8 GEMMs at 1 to 64 rows, including the fused rotate, quantize and GEMM | [kernels/narrow.md](kernels/narrow.md) |
| HINT8 MoE | Router, expert sort, fused Stage 1 with SwiGLU and quantizer, Stage 2 with the weighted sum, and the decode forms | [kernels/hint8-moe.md](kernels/hint8-moe.md) |
| HINT4L MoE | The same MoE stages over 4-bit lookup-table experts, at prefill and decode | [kernels/hint4l-moe.md](kernels/hint4l-moe.md) |
| Qwen4 kernels | Hyper-connections, GDN and attention epilogues, per-layer embedding and the chunked GDN prefill | [kernels/qwen4.md](kernels/qwen4.md) |
| Attention | Query-sparse attention, NAX prefill attention, row-exact decode attention, packed-KV attention and the DiTs' int8 attention | [kernels/attention.md](kernels/attention.md) |
| Gathered MoE GEMMs | Expert-indexed GEMMs over MLX affine, MXFP4, NVFP4 and GGUF banks | [kernels/gather.md](kernels/gather.md) |
| Affine quantized matmuls | Row-exact affine matmul, the 2-bit int8 prefill and verify routes, and the verify tile | [kernels/qmm.md](kernels/qmm.md) |
| bf16 GEMMs | The strided batched GEMM, MLX's fused GEMM at a given tile, and the 32-column GEMM | [kernels/bf16-gemms.md](kernels/bf16-gemms.md) |
| Pack and converters | The `hint8-rf` pack reader and writer, and the GPU converters from NVFP4, MXFP8 and 8-bit affine | [kernels/pack.md](kernels/pack.md) |

## Exact and deterministic math

The kernels share a small set of numeric techniques. Int32 sums are exact, and the code bounds K so that they cannot
overflow. A 256-value block sum is small enough that its f32 value is exact. One quantizer rule with correctly
rounded division gives the same codes on the host and the GPU. The f32 steps after the integer sums run in a fixed
order, and split-K slices add in a fixed order. Several producer kernels quantize their own output. The MoE Stage-2
sums, which use atomic adds, can run in fixed-point int32 (`DET_I32`), so that their result does not depend on the
order of the adds. [integer-math.md](integer-math.md) describes each technique with the kernels that use it, and
[det-i32.md](det-i32.md) gives the full treatment of `DET_I32`.

## How the pieces fit

A HINT8 model layer runs as follows. The producer of an activation, such as a norm, an epilogue or a MoE Stage 1,
rotates the activation and either quantizes it to int8 or keeps it in float. At prompt width, the int8 codes go to a
dense, narrow or MoE int8 GEMM. At decode width, the float activation goes to a W8A16 GEMV. The weights come from a
`hint8-rf` pack or are converted at load time by the same converters, so both paths hold the same bits. The host
oracle `w8a8_block_f64` defines every format's bits, and the GPU tests in `src/tests.zig` check the kernels against
it, against float64, or against the kernel they replace.

## Gaps in these pages

| Gap | What closes it |
|---|---|
| The HINT4L quantizer is on the branch `quantize/yaqa-64k`, which is not on the public remote. | Push or merge the branch. |
| Several entry points have no test in the repository; each kernel page lists them. | A test for each, called from `src/tests.zig`. |
| The repository README says that TurboNAX does not fuse a quantizer into a producer; the MoE and Qwen4 kernels now do. | An update of that README section. |
