# TurboNAX documentation

[Kernel table of contents](kernels/README.md) · [Mode reference](kernels/modes.md) · [Formats](#the-formats) · [Scale layouts](#scale-layouts) · [Integer math](integer-math.md) · [Research report](paper/README.md)

Start with the [kernel catalog](kernels/README.md) to find an operation, its Zig entry point and its Metal source.
If you already have a mode number from a trace, use the [mode reference](kernels/modes.md).
For a model pack, start with the weight format and scale layout below. Historical measurements refer to the
revisions and workloads identified in the individual reports.

TurboNAX is a Zig library of integer and low-bit GEMM kernels for Apple M5-class GPUs, whose matrix units MLX calls
NAX. It also holds the attention, mixture-of-experts and model-specific kernels that run around those GEMMs. Where a
page says that a kernel is bit-identical, it names the oracle or the other kernel that it matches, and the test that
checks it. The repository [README](../README.md) covers building, the `sdk` contract, the tuning table and the
measured format rates. The [Terms](#terms) table at the end explains the names that these pages use. The [research report](paper/README.md) gives the motivation and the measured results on Inkling 2 Mini
and Qwen4-35B-A3B.

## The problem

A large language model spends most of its time in matrix products, and on an M5 GPU the matrix units run them. These
units multiply int8 operands at twice the bf16 rate, and the fp8 and fp4 operand formats run at the bf16 rate or below
([repository README, "Measured format rates"](../README.md#measured-format-rates)). So int8 is the fastest format. The
difficulty is to put weights and activations into int8 with little loss of accuracy. A second goal is that a kernel
gives the same bits as a reference that anyone can run.

## The idea

TurboNAX first rotates both operands along K with a signed block Hadamard transform. A large value in one column then
spreads over its whole block, so the block's largest value is closer to the rest and the int8 grid fits it better. The
rotation is orthogonal, so the product of the rotated operands equals the product of the originals in exact arithmetic.
Next, each row, or each 256-value block of a row, is quantized to int8 with one f32 scale. The matrix units multiply the
int8 codes and add them into int32, which is exact. Finally, a few f32 operations apply the scales in an order that the
[HINT8 specification](formats/hint8.md#accumulation-and-fold) fixes. A host oracle computes the same operations, and the
tests compare the GPU output with it bit for bit.

The rotation has two steps. First it multiplies each column k by a fixed sign, +1 or −1, from the low bit of
`splitmix64(k)`. Then it runs a Walsh-Hadamard transform on each block of h values, with h a power of two from 32
to 256. Without the signs, an input that is aligned with one Hadamard row, such as a block of equal values, would collect
into one output value. The sign step and the transform together form a randomized Hadamard transform, as in QuIP# (Tseng
et al., 2024). One SIMD group of 32 lanes holds a 256-value block in registers, 8 values per lane, and rotates it with
no threadgroup memory (`TNX_FWHT256`). In every HINT8 block format the rotation block and the scale block have the same
size, so each scale covers whole rotation blocks. The quantizer rotates each weight once, before it stores the weight.
At run time, the kernel that produces an activation also rotates it.

## The formats

Each int8 format has a name of three parts, `<element>-<rotation>-<scale>`, for example `I8-H256-B256F`:

- `I8` is the element, a signed int8 code in [−127, 127].
- `H<h>` is the rotation, which is the sign step and a Hadamard transform on blocks of h values.
- `RF` is a scale term with one f32 scale per row over all of K.
- `B<b>F` is a scale term with one f32 scale per row for each block of b values along K.

The final `F` in `RF` and `B<b>F` marks the f32 scale and the quantizer rule that computes it. The specification
calls the f32 steps that turn the integer sums into the output the "fold". For `RF` the fold multiplies the int32 sum
by both row scales once. For `B<b>F` it adds each block's sum, times its scales, into an f32 accumulator, block after
block.

`HINT8` and `HINT8-RF` are short names. `HINT8` is `I8-H256-B256F` when K is larger than 256 and 256 divides K, and
`HINT8-RF` is `I8-H256-RF` when 256 divides K. Other K take smaller blocks, as
[formats/hint8.md](formats/hint8.md#names) sets out. `HINT4` stores weights in 4 bits, and a lookup table decodes each
code to an int8 value in the units of a HINT8 block scale. So a HINT4 weight multiplies the same activations on the
same int8 units, and a model can hold a HINT8 trunk beside HINT4 experts.

| Format | What it is | Specification |
|---|---|---|
| `HINT8` | Signed Hadamard rotation, int8 codes, one f32 scale per 256-value block (`I8-H256-B256F`), or per row when K is a power of two from 32 to 256 | [formats/hint8.md](formats/hint8.md) |
| `HINT8-RF` | The same rotation with one f32 scale per row (`I8-H<h>-RF`); the form of the `hint8-rf` pack | [formats/hint8.md](formats/hint8.md) |
| `HINT4` | 4-bit codes decoded by a lookup table to int8, one f32 scale per 256-value block; variants HINT4M, HINT4L and HINT4XL | [formats/hint4.md](formats/hint4.md) |

### Row scales or block scales

`RF` and `B256F` trade storage and arithmetic against accuracy. `RF` stores 4 bytes per row, and `gemmI8` sums all of
K in int32 and applies the scales once. But one large region of a row then sets the scale for the whole row. `B256F`
stores 4 bytes per 256 values, which is 0.125 bits per weight, and the kernel does one f32 fold per block. In
exchange, a large value changes the scale of its own block only. The oracle's test `caseUneven`
(`src/w8a8/w8a8_block_f64.zig:812`) uses rows in which one 256-value region is 3 times larger than the rest. On them,
the `B256F` error is at least 1.65 times smaller than the `RF` error. HINT4 needs a block scale, because its table
levels are in the units of that scale.

## How the pieces fit

A model layer runs as follows. The kernel that produces an activation rotates it. Such a kernel can be a norm, an
epilogue or a MoE Stage 1, which is a MoE layer's gate-and-up projection with SwiGLU. At prefill width the producer also
quantizes the activation to int8. At decode width the W8A16 GEMVs take the rotated activation in float, while the narrow
int8 kernels and the W8A8 decode GEMVs quantize it. The weight was rotated and quantized once, before the run. The host
oracle `w8a8_block_f64` defines every format's bits. The GPU tests in `src/tests.zig` check the kernels against it,
against float64, or against the kernel they replace.

The output projection of a Qwen4 full-attention layer shows each format by name. The quantizer
[`tools/quantize/quantize_hint4l.py`](../tools/quantize/README.md) writes the Qwen4 packs. In those packs this weight is
`I8-H256-B256F`, with block-major scales [K/256, N] (`quantize_hint8_2d_from_rot`,
`tools/quantize/quantize_hint4l.py:237-247`).

1. At prefill width, `attnGateMulQuantPrefill` applies the output gate to the attention output, rotates it with `H256`,
   and quantizes it. It writes x as `I8-H256-B256F`: int8 [M, K] and block-major scales [K/256, M].
2. `gemmI8Block` multiplies these codes by the weight's codes. It sums each 256-value block in int32 and folds the
   blocks into f32, in block order.
3. At decode width (M 1 to 16), `attnGateMulRot` applies the same gate and rotation but does not quantize. It writes
   a float `x_rot` [M, K].
4. `gemvHint8PreRotated` reads the same int8 weight and its block-major scales, and multiplies them by `x_rot` in f32.

The MoE layers need expert banks in `I8-H256-B256F` or HINT4, with row-major scales. The same quantizer writes these
banks (`tools/quantize/quantize_hint4l.py:250-258` for HINT8 and `tools/quantize/formats/block_lut.py:903-1027` for
HINT4). Some models ship in NVFP4, MXFP8 or 8-bit affine form instead. For them, the retrofit converters write
`I8-H<h>-RF`, at load time or into a `hint8-rf` pack, and both paths hold the same bits. `convertBank` writes only
`I8-H<h>-RF` banks [E, N, K] with row scales [E, N]. No MoE kernel in TurboNAX reads such banks, so the consumer runs
them with its own expert kernels.

## The kernels

Input format and row count narrow the choice of kernel. Dense int8 tiles amortize weight reads over many rows.
For a few rows, a GEMV can keep the activation in floating point and avoid quantization. Narrow kernels instead
quantize a small batch and run short int8 tiles. Expert kernels combine selected parts of routing, projection,
activation and reduction. The [mode reference](kernels/modes.md) shows which boundaries remain between launches.
Other modules support formats such as MLX affine and fp4 banks.

| Family | What it does | Page |
|---|---|---|
| Dense GEMMs | `gemmI8`, `gemmI8Block` and `gemmBf16` at any row count, split-K, the W8A8 tile, and the `quantizeI8` quantizer | [kernels/dense-gemm.md](kernels/dense-gemm.md) |
| HINT8 decode GEMVs | W8A16 GEMVs at 1 to 16 rows, the rotation, LM-head argmax and top-k, and the bf16 × int8 matrix-unit GEMVs | [kernels/hint8-decode.md](kernels/hint8-decode.md) |
| Narrow int8 GEMMs | The small-M quantizer and int8 GEMMs at 1 to 64 rows, including the fused rotate, quantize and GEMM | [kernels/narrow.md](kernels/narrow.md) |
| HINT8 MoE | Router, expert sort, fused Stage 1 with SwiGLU and quantizer, Stage 2 with the weighted sum, and the decode forms | [kernels/hint8-moe.md](kernels/hint8-moe.md) |
| HINT4 MoE | The same MoE stages over 4-bit lookup-table experts, at prefill and decode | [kernels/hint4-moe.md](kernels/hint4-moe.md) |
| Qwen4 kernels | Hyper-connections, GDN and attention epilogues, per-layer embedding and the chunked GDN prefill | [kernels/qwen4.md](kernels/qwen4.md) |
| Attention | Query-sparse attention, NAX prefill attention, row-exact decode attention, packed-KV attention and the DiTs' int8 attention | [kernels/attention.md](kernels/attention.md) |
| Gathered MoE GEMMs | Expert-indexed GEMMs over MLX affine, MXFP4, NVFP4 and GGUF banks | [kernels/gather.md](kernels/gather.md) |
| Affine quantized matmuls | Row-exact affine matmul, the 2-bit int8 prefill and verify routes, and the verify tile | [kernels/qmm.md](kernels/qmm.md) |
| bf16 GEMMs | The strided batched GEMM, MLX's fused GEMM at a given tile, and the 32-column GEMM | [kernels/bf16-gemms.md](kernels/bf16-gemms.md) |
| Pack and converters | The `hint8-rf` pack reader and writer, and the GPU converters from NVFP4, MXFP8 and 8-bit affine | [kernels/pack.md](kernels/pack.md) |

### Which kernel at which width

The consumer chooses a family and its public entry point. The wrapper can then choose a specialization.
Row ranges overlap. The decode GEMVs `gemvHint8` and
`gemvW8a16B256PreRotated` take M 1 to 16, and so does `gemmI8NarrowFused`. `gemmI8Narrow` takes M 1 to 64, and the dense
GEMMs `gemmI8` and `gemmI8Block` take any M. So at M = 12 all six accept the row count, each for its own operand
formats.

The families do not give the same bits for a row. The GEMVs multiply a float activation by the int8 weight, and the int8
GEMMs multiply quantized activation codes. Within one family, the bits of a row can also change with M. The GEMV's inner
block changes at M = 4 for row-scaled weights with h = 256 (`resolveRowBBlk`). The B256F fold order of `gemmI8Narrow`
changes at M = 17, where the 16-row tile gives way to the 32-row tile. With row scales, `gemmI8` and `gemmI8Narrow`
compute the same formula in the same order. A consumer that wants a row's bits to stay the same as M changes must keep
one family, and one fold order, across that range of M.

## Scale layouts

The format fixes the value of each scale. Each kernel fixes how the scales lie in memory. Block scales are either
block-major, `[K/b, rows]`, with the scales of one block side by side, or row-major, `[rows, K/b]`. The refusal checks
look at shapes only. When the row count equals K/b, they cannot tell the two layouts apart, so a caller must pass each
kernel the layout that it reads. Scale indices are written [block, row] whatever the memory layout, for example
`ws[g, n]`. The table gives the main kernels.

| Kernel family | Rows (M) | Activation x | Weight w | Scale layouts |
|---|---|---|---|---|
| `gemmI8` | any | int8 codes, any rotation, row scales | int8, row scales | `xs` [M], `ws` [N] |
| `gemmI8Block` | any | `B<b>F` | `B<b>F`, or `RF` for `B<b>F/RF` | `xs` [K/b, M] and `ws` [K/b, N], block-major; or `ws` [N] |
| `gemvHint8` | 1 to 16 | rotated f32 or bf16, not quantized | `HINT8` or `HINT8-RF` | `ws` block-major [K/b, N], or [N] |
| `quantizeActSmallM` + `gemmI8Narrow` | 1 to 64 | `I8-H256-RF` or `I8-H256-B256F` | the same format | `xs` [M] and `ws` [N], or row-major [M, K/256] and [N, K/256] |

<details>
<summary>The other kernel families</summary>

H is the hidden size of a model, and inter is the width of an expert's intermediate layer. In an expert bank [E, N, K],
K is H for Stage 1 and inter for Stage 2.

| Kernel family | Rows (M) | Activation x | Weight w | Scale layouts |
|---|---|---|---|---|
| `quantizeI8` (writes) | any | `RF` or `B<b>F` | `RF` or `B<b>F` | [rows] or block-major [K/b, rows] |
| `gemvW8a16B256PreRotated` | 1 to 16 | rotated bf16 | `I8-H256-B256F` | `ws` block-major [K/256, N] |
| `gemmI8NarrowB256F`, `gemvI8B256SmallM` | 1 to 32, 1 to 16 | `I8-H256-B256F` | `I8-H256-B256F` | `xs` row-major [M, K/256]; `ws` block-major [K/256, N] |
| `gemmI8NarrowFused` | 1 to 16 | float, quantized inside the kernel | `I8-H256-RF` | `ws` [N] |
| HINT8 MoE, prefill | any | `I8-H256-B256F` | expert banks `I8-H256-B256F` | `xs` block-major [H/256, M]; banks row-major [E, N, K/256] |
| HINT8 MoE, decode | 1 to 8, or 1 to 16 with the shared expert | rotated f32, bf16 or f16 | expert banks `I8-H256-B256F`; shared expert `I8-H256-B256F` | banks row-major [E, N, K/256]; shared expert block-major [H/256, 2 × inter] |
| HINT4 MoE, prefill | any | `I8-H256-B256F` | HINT4 banks | `xs` block-major [K/256, rows]; banks row-major [E, N, K/256] |
| HINT4 MoE, W8A8 decode | 1 to 16 | `I8-H256-B256F` | HINT4 banks | `xs` row-major [M, K/256]; banks row-major [E, N, K/256] |
| Qwen4 prefill epilogues (write) | any | `I8-H256-B256F`, or `I8-H256-RF` at K 256 | | block-major [K/256, M], or [M] |
| `convertBank` (writes) | weights only | | `I8-H<h>-RF` banks | [E, N] |
| `convertLinear` (writes) | weights only | | `I8-H<h>-RF` or the HINT8 block format | [N] or block-major [K/b, N] |

</details>

The pages for each family give the full shapes.

## Exact and deterministic math

The kernels share a small set of numeric techniques. Int32 sums are exact, and the code bounds K so that they cannot
overflow. A 256-value block sum is small enough that its f32 value is exact. One quantizer rule with correctly
rounded division gives the same codes on the host and the GPU. The f32 steps after the integer sums run in a fixed
order, and split-K slices add in a fixed order. Several producer kernels quantize their own output. The MoE Stage-2
sums, which use atomic adds, can run in fixed-point int32 (`DET_I32`), so that their result does not depend on the
order of the adds. [integer-math.md](integer-math.md) describes each technique with the kernels that use it, and
[det-i32.md](det-i32.md) gives the full treatment of `DET_I32`.

## Test coverage limits

| Gap | What closes it |
|---|---|
| Several entry points have no test in the repository; each kernel page lists them. | A test for each, called from `src/tests.zig`. |

## Terms

| Term | Meaning |
|---|---|
| NAX | MLX's name for the matrix units of M5-class GPUs, which Metal's `matmul2d` tensor op drives. |
| K, N, M | The reduction width, the weight's output rows, and the activation rows of y = x · wᵀ. |
| H | The hidden size of a model; the MoE pages use it for the width of a token's row. |
| fold | The f32 steps that turn the int32 sums into the output, in a fixed order. |
| W8A8, W8A16 | An int8 weight times an int8 activation, or times a float activation. |
| prefill width | Many rows in one call, as in a prompt pass; the dense GEMMs and the MoE prefill kernels serve it. |
| decode, verify width | M counts scheduled rows. A verify batch can combine multiple proposed tokens from several requests. |
| Stage 1, Stage 2 | A MoE layer's gate-and-up projection with SwiGLU, and its down projection with the weighted sum. |
| `topk` | The number of experts that each token uses. |
| GDN, WY | The gated delta network layer of Qwen4, and the WY form that its chunked prefill uses to apply many rank-one updates at once. |
| hyper-connections | Qwen4's residual of 4 streams, which learned weights mix at each layer. |
| PLE | Qwen4's per-layer embedding. |
| Prism packs | The code's name for packs whose linears hold 2-bit MLX affine codes, such as the Bonsai packs; `qmm_int8` and `qmv_nax2` serve them. |
| Bonsai packs | The 2-bit packs that Layr-Labs' `mlxfast-bonsai2-27b-engine` serves; `qmm_int8` and `qmv_nax2` follow parts of that engine ([NOTICE](../NOTICE)). |
| DiT | A diffusion transformer. The media DiTs are the diffusion models that mlx-serve serves, and `src/dit/int8_attn.zig` holds their int8 attention. |
| MTPLX, oMLX, TensorFold | Open-source projects. mlx-serve ported some of their Metal kernels, and TurboNAX now holds those ports; [NOTICE](../NOTICE) lists the files from each. |
| GPTQ, YAQA | Two rounding methods that use second-order statistics of the calibration data; the quantizer in `tools/quantize/` uses GPTQ by default. |

## Source map

The old specification path [int8-formats.md](int8-formats.md) now points to the HINT8 specification.

| Path | What it holds | Page |
|---|---|---|
| `src/root.zig` | The entry points, the shape limits, the kernel cache, the machine key, and the module exports | [kernels/dense-gemm.md](kernels/dense-gemm.md) |
| `src/tune.zig` | The tuning tables, their choice rule and the candidate configs | repository [README](../README.md#the-tuning-table) |
| `src/kernels/` | The library GEMM kernel and the split-K reduce | [kernels/dense-gemm.md](kernels/dense-gemm.md) |
| `src/w8a8/w8a8*.zig`, `w8a8_*.metal`, `rq.metal`, `sign_lut.zig` | The W8A8 tile, layout S of `gemmI8Block`, `quantizeI8`, the reference row quantizer, the sign table, and the formats' host oracle | [kernels/dense-gemm.md](kernels/dense-gemm.md) |
| `src/w8a8/hint8_gemv*`, `hint8_decode*`, `hint8_w8a16_*`, `hint8_nax_narrow.metal` | The rotation, the decode GEMVs and the narrow GEMMs | [kernels/hint8-decode.md](kernels/hint8-decode.md), [kernels/narrow.md](kernels/narrow.md) |
| `src/w8a8/hint8_moe*`, `bf16_moe*` | The HINT8 and bf16 MoE kernels | [kernels/hint8-moe.md](kernels/hint8-moe.md) |
| `src/w8a8/hint8_convert*`, `src/pack/` | The retrofit converters and the `hint8-rf` pack | [kernels/pack.md](kernels/pack.md) |
| `src/hint4l/` | The HINT4 tables and MoE kernels | [kernels/hint4-moe.md](kernels/hint4-moe.md) |
| `src/qwen4/` | The hyper-connection, epilogue, per-layer embedding and GDN chunk kernels | [kernels/qwen4.md](kernels/qwen4.md) |
| `src/attention/`, `src/dit/` | QSA, the NAX prefill attention, the lane decode attention, the packed-KV attention and the DiTs' int8 attention | [kernels/attention.md](kernels/attention.md) |
| `src/gather/`, `src/decoded_gather/` | The gathered MoE GEMMs | [kernels/gather.md](kernels/gather.md) |
| `src/qmm/`, `src/linear/` | The affine quantized matmuls and the verify tile | [kernels/qmm.md](kernels/qmm.md) |
| `src/batched/`, `src/mlx_gemm/`, `src/narrow/` | The bf16 GEMMs | [kernels/bf16-gemms.md](kernels/bf16-gemms.md) |
| `src/mpp.metal`, `src/mpp_layout.*`, `src/sources.zig` | The shared header of every tensor-op kernel, its layout test, and the embedded Metal texts | repository [README](../README.md#tests) |
| `src/digests.txt`, `src/digests.zig` | The sha256 of every .metal file and its test | repository [README](../README.md#tests) |
| `tools/quantize/` | The HINT4 quantizer, which also writes the HINT8 trunk and HINT8 expert banks | [tools/quantize/README.md](../tools/quantize/README.md), [formats/hint4.md](formats/hint4.md#the-quantizer) |
| `src/suite.zig`, `src/tests.zig`, `src/pack_test.zig`, `src/host.zig`, `src/arrays.zig` | The tests as functions, the GPU test root, the MLX-free pack test root, and the CPU references and operands | repository [README](../README.md#tests) |
