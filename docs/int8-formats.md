# Int8 GEMM formats

2026-11-30. This is a standard: it names the int8 GEMM formats and gives their exact numerics. "We" means the
maintainers of TurboNAX and its consumers. We mark a format "design" when no kernel computes it yet. The section
"Sources" lists the code and papers, with commits.

## Summary

We name an int8 GEMM format with three terms: `<element>-<rotation>-<scale>`. For example, `I8-H256-RF` means int8
values after a 256-point Hadamard rotation, with one f32 scale per row; its short name is HINT8 (see "Short names"). A name fixes every step, from the input values
to the output bits. The one freedom is the order in which the `B` rows add their K-blocks in f32 (rule 2). We
standardize four format families: row-scaled, block f32, block e8m0 and two-level. We benchmark them against each other
and against the GEMMs that Inkling 2 Mini serves. One format is served today, `I8-H256-RF`; the other
three are designs. Inkling 2's grouped experts run two block-f32 formats in a draft mlx-serve branch. Not all of today's code follows the exact steps yet, and the section
"Conformance" lists where it differs. For published formats such as OCP MXINT8, the section "Published names" gives
the nearest of our names.

## Terms

| Term | Meaning |
|---|---|
| NAX | The matrix units of Apple's M5-class GPUs (MLX's name). |
| K-block | A run of b consecutive values along K that share one scale. b is a power of two and divides K. |
| Fold | The step at the end of each K-block that adds the block's int32 sum into the accumulator. |
| e8m0 | An 8-bit scale with exponent bits only: the code c means 2^(c − 127). |
| MXINT8 | OCP's int8 microscaling format: int8 elements with an e8m0 scale per 32 values. |
| Composition | What a result was measured on: the model pack, the projections that run int8, and the format. |

## Names

```
<element>-<rotation>-<scale>
```

A name has three terms, all required, in this order, in uppercase, separated by hyphens. The scale term covers both
operands. When the activations and the weights have different scale terms, the third term is `<activation>/<weight>`.
The name still has three terms.

| Term | Values | Meaning |
|---|---|---|
| element | `I8` | int8 values from −127 to 127. Other element types get a row here when a kernel needs one. |
| rotation | `R0` | No rotation. |
| | `H<h>` | A Walsh-Hadamard rotation of each h-value block of K, on both operands (see "Rotation"). |
| scale | `R<t>` | One scale per row over all of K. |
| | `B<b><t>` | One scale per row per K-block of b values. |
| | `L<b>X<ux>W<uw>` | One f32 scale per row, times a power-of-two offset per K-block of b values. The activations' offsets go from 0 to ux, the weights' from 0 to uw. |
| scale type `t` | `F` | f32. |
| | `E` | e8m0, set by the OCP MX rule. |

The second term is always the rotation and the third is always the scale, so `R0` (no rotation) and `RF` (row scale)
do not collide.

A name is valid only when the fold table ("How the blocks combine") has a row for its scale terms:

- `R<t>` on both sides, with one t;
- `B<b><t>` on both sides, with one b and one t;
- the split `B<b><t>/R<t>`, with one t;
- `L<b>X<ux>W<uw>` on both sides, as one term, with ux + uw ≤ U(K) (see "The L budget").

In code identifiers and switch values, names are lowercase with underscores, and a split scale replaces the slash with
an underscore. For example, `I8-H128-B128F/RF` is `i8_h128_b128f_rf`, and `I8-H128-L128X3W2` is `i8_h128_l128x3w2`.

### Short names

A short name is an alias for exactly one name, for charts, cards and titles. A short name never replaces the name in a
definition, a test or a result's composition.

| Short name | Name | Meaning |
|---|---|---|
| HINT8 | `I8-H256-RF` | Hadamard INT8: int8 values after a 256-point Hadamard rotation, one f32 scale per row on both sides. |

A blocked variant takes the block as a suffix, for example HINT8-B128 for `I8-H128-B128F`, once that format has a row
here.

## Rules

1. A name defines the numerics, not a kernel. Tiles, launch plans and memory layouts are not part of a name.
2. Two kernels with one name may differ only in the f32 order in which the `B` rows add their K-blocks.
3. Write every number, also when the rotation size equals the block size (`H128` with `B128`).
4. For each published format, the table "Published names" gives the nearest of our names and how the two differ. We
   do not use published names as our names.
5. This file is the one definition of the grammar, the rotation and the mapping table. A change to any of them is a
   change to this file.

## Definitions

The GEMM computes y = x · wᵀ. The activations x are [M, K] with row index m. The weights w are [N, K] with row index
n, one row per output column.

- **Block index.** K-block g of size b holds the columns g·b to g·b + b − 1.
- **Arithmetic.** The rotation, the quantization and the fold run in f32. Rotated values are never rounded back to
  bf16 or f16. Every f32 operation is IEEE 754 binary32, rounded to nearest with ties to even. This covers division,
  the conversion float(C) and the output conversion T(…). Kernels compile without fast-math division.
- **Constants.** The scale floor 1e-20 is the f32 0x1E3CE508.
- **Inputs.** A bf16 or f16 input converts to f32 exactly. An input that holds NaN or Inf is outside the format.

### Rotation

`H<h>` applies three steps to every row of both operands. h is a power of two and divides K.

1. Multiply the value at column k by σ[k]. σ[k] is +1 when `splitmix64(k)` is even, and −1 when it is odd. k counts
   over all of K, so one sign vector serves every h.
2. Transform each h-value block with radix-2 butterflies on the index bits 0, 1, …, log₂h − 1, in that order. A
   butterfly on bit j takes each pair: p at index i, and r at index i + 2^j, where bit j of i is clear. It writes p + r
   at i and p − r at i + 2^j.
3. Multiply every value, once, after the last stage, by the f32 nearest to 1/√h. For h = 32, 64, 128 and 256 this
   is 0x3E3504F3, 0x3E000000, 0x3DB504F3 and 0x3D800000.

```
splitmix64(k): z = k + 0x9E3779B97F4A7C15
               z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
               z = (z ^ (z >> 27)) * 0x94D049BB133111EB
               return z ^ (z >> 31)          (unsigned 64-bit, wrapping)
```

Steps 2 and 3 give the natural-order (Sylvester) Walsh-Hadamard transform. The rotation is orthogonal, so x · wᵀ is
unchanged in exact arithmetic. `R0` skips all three steps.

### Quantization

Each group of values gets one scale. A group is a whole row (`R`) or one K-block of a row (`B`, `L`). v is one value
of the group after the rotation, and a is the group's largest absolute value. rint rounds half to even.

**`F`.** The scale is s = max(a / 127, 1e-20), and inv = 1 / s. Each value becomes
q = clamp(rint(v × inv), −127, 127). The stored scale is s.

**`E`.** This is the OCP MXINT8 rule, in its symmetric form.

1. Flush subnormal values to zero. Then e is the unbiased exponent field of a, which is floor(log₂ a). A group with
   a = 0 gets e = −127.
2. Each value becomes q = clamp(rint(ldexp(v, 6 − e)), −127, 127). The scaling by a power of two is exact.
3. The stored scale is the e8m0 code c = e + 127, from 0 to 254.
4. The fold uses s = 2^(c − 133) as an f32, flushed to zero below 2^−126.

Because |v| × 2^(6 − e) is below 128, only a value from 127.5 × s to 128 × s clips, to 127.

**`L<b>X<ux>W<uw>`** uses two levels. Each operand side has its own offset limit u: ux for the activations and uw for
the weights.

1. The row scale is s_row = max(a_row / 127, 1e-20), from the whole row's largest absolute value a_row.
   inv = 1 / s_row.
2. Block g gets e_g, the largest integer e from 0 to u for which a_g × 2^e ≤ a_row. Here a_g is the block's largest
   absolute value. The test is exact in f32. A block of zeros gets e_g = u.
3. Each value of block g becomes q = clamp(rint(v × inv × 2^e_g), −127, 127).
4. The stored row scale is s_row × 2^−u. The stored block offset is o_g = u − e_g, from 0 to u.

### How the blocks combine

C_g is the exact int32 sum of block g's b products q_x × q_w. C is the exact int32 sum over all of K. xs and ws are
the stored scales: per row for `R`, per row and block for `B`, and the stored row scale for `L`. For `L`, ox and ow are
the stored block offsets. T is the output type: bf16, f16 or f32.

| Scale | Accumulator | Output |
|---|---|---|
| `R` on both sides | C, in int32 | y = T((float(C) × xs[m]) × ws[n]) |
| `B` on both sides | acc = fma(float(C_g), xs[m, g] × ws[n, g], acc), in f32, for each g | y = T(acc) |
| `B` / `R` | acc = fma(float(C_g), xs[m, g], acc), in f32, for each g | y = T(acc × ws[n]) |
| `L` on both sides | acc = acc + C_g × 2^(ox[m, g] + ow[n, g]), exact in int32 | y = T((float(acc) × xs[m]) × ws[n]) |

In the `B` rows, acc starts at +0.0, and the reference order is g = 0, 1, …, K/b − 1, with one fma per block. A kernel
that folds in this order gives the reference's bits. A kernel that folds in another order also conforms (rule 2), for
example with split-K partial accumulators added at the end. Its test must then name its order. The `R` and `L`
accumulators are exact integer sums, so their output bits do not depend on the order.

The scale product xs × ws, and float(C) × xs in the `R` and `L` rows, is flushed to zero when its magnitude is below
2^−126. This affects only groups near zero. An input whose scale product, accumulator or output overflows f32 is outside the
format; for `E` codes the scale product overflows when c_x + c_w > 393. `R` stays exact while K × 127² < 2^31, that is, for K up to 133,144.
`gemmI8` takes K from 64 to 65,536, in multiples of 64.

### The L budget

The int32 accumulator of `L` must stay below 2^31 in magnitude. There are K / b blocks. Each block sum is at most
b × 127², and each block's factor 2^(ox + ow) is at most 2^(ux + uw). So |acc| ≤ 127² × K × 2^(ux + uw), and b
cancels. U(K) is the largest integer U with K × 127² × 2^U < 2^31, and a valid name has ux + uw ≤ U(K). `L` needs
U(K) ≥ 0.

| K | U(K) (bits) |
|---|---|
| 1,280 | 6 |
| 2,304 | 5 |
| 4,096 | 5 |
| 5,120 | 4 |
| 8,192 | 4 |

## The four standard formats

We standardize four int8 GEMM formats. Each is one family of names. The benchmark below fixes one block size b for each
of the three block families. Until then, every b in 32, 64 and 128 is a candidate, with the rotation size equal to b.

| Family | Name | Scale | Fold | State |
|---|---|---|---|---|
| 1. Row-scaled | `I8-H256-RF` (HINT8) | One f32 scale per row on both sides. | One int32 sum over all of K, one scale at the end. | Served (see "Formats in use"). |
| 2. Block f32 | `I8-H<b>-B<b>F` | One f32 scale per row per K-block. | An f32 fold per block. | Design. |
| 3. Block e8m0 | `I8-H<b>-B<b>E` | One power-of-two scale per row per K-block. At b = 32 this is rotated MXINT8. | An f32 fold per block. | Design. |
| 4. Two-level | `I8-H<b>-L<b>X<ux>W<uw>` | One f32 scale per row, times a power-of-two offset per K-block. | An int32 shift-add per block, one scale at the end. | Design. The benchmark also fixes ux and uw. |

### The benchmark

The four formats are compared with each other and with the GEMMs that Inkling 2 Mini serves today: its trunk
projections (affine 8-bit with group 64 in the 8-bit pack, bf16 in the release) and its routed experts (NVFP4, and
MXFP8 in layers 20 to 23). Inkling's pack is small enough to hold every format's weights at once, experts
included. Every arm runs at Inkling's real shapes, on operands and routing captured from a served prompt, and reports
two numbers.

- **Speed:** the GEMM time and its rate against the machine's int8 or bf16 floor, from llm-test-infra's `race: int8`
  (the one timing harness), on the races in `microbench/races/inkling2.zig`. The time of each format's quantizers is
  reported beside it.
- **Accuracy:** the relative l2 and max error against the float64 product of the bf16 input and the exact pack weight,
  on inputs captured from a served prompt.

The results choose b, ux and uw for families 2 to 4. A format that serves a model is then decided by that model's
standard A/B and its KLD, as for any lossy option.

## Formats in use

| Name | What it is | State |
|---|---|---|
| `I8-H256-RF` | One f32 scale per row on both sides; one int32 sum over all of K. | Served. Its weight quantizer does not conform yet (see "Conformance"). mlx-serve's W8A8 tile computes the GEMM, with `gemmI8`'s bits. The TurboNAX port replaces that tile with `turbonax.w8a8`. User: mlx-serve's media DiT W8A8, on by default with NAX and 64 GiB of RAM. An unreleased DeepSeek-V4.1 option, `MLX_SERVE_DSV41_PF_INT8` (in an open mlx-serve pull request), also uses it. |
| `I8-R0-B128F` (gate/up), `I8-R0-B64F` (down) | Inkling 2's grouped experts: unrotated, an f32 scale per block, its own kernel `w8a8_gqmm`. Family 2 without the rotation. | In a draft mlx-serve branch. Its quantizer does not conform yet. |

A result names its composition. We quote a KLD or perplexity figure only for the composition that we measured, for
example "DeepSeek-V4.1-1017 MXFP4 lossy, PF_INT8 level-4 projections, `I8-H256-RF`".

## Conformance

These are the places where today's code differs from the definitions above. Each difference can change output bits.
Each row is an open item: change the code to the definition, with its own test against these definitions. A change to
served weights is a numerics change, and we measure it like any lossy change.

| Code | Differs in | What the definition says |
|---|---|---|
| mlx-serve's load-time weight quantizer (`w8a8.zig`, `quantizeRowsHost`) | Its scale is a × f32(1/127), and its value is v / s. | s = a / 127 and q = rint(v × (1/s)). The activation kernel `msv_w8a8_rq` already does this. |
| The same quantizer's rotation, through MLX's `hadamard_transform` | Not checked bit for bit against the butterfly order above. | The rotation steps above. |
| The activation kernel `msv_w8a8_rq` | Its compile options are not checked for fast-math division. | Correctly rounded division ("Definitions"). |
| Inkling 2's quantizers (`w8a8_grouped.zig`, `i8_rows.metal`, `i8_gqmm_act.metal`) | Its value is rint(v × (127 / a)), and a zero group stores scale 0. | The `F` steps above. |

## Published names

| Published name | Nearest of our names | How it differs |
|---|---|---|
| OCP MXINT8 (OCP MX spec v1.0) | `I8-R0-B32E` | Equal when the MXINT8 leaves q = −128 unused, which OCP allows. When −128 is used, a v at or below −127.5 × s becomes −128. |
| Rotated MXINT8 in "INT v.s. FP" (arXiv 2510.25602) | `I8-H32-B32E` | The paper rounds the scale up, s = 2^ceil(log₂(a / 127)), so no value clips. It uses a random Hadamard. |
| QuaRot W8A8 (arXiv 2404.00456) | `I8-H<K>-RF`, when K is a power of two | QuaRot uses random full-width Hadamards (Kronecker products for other widths), clip ratios and GPTQ weights. |
| MX9 (arXiv 2302.08007) | none | MX9 has a shared 8-bit exponent per 16 values and a 1-bit shift per pair. `L` has an f32 row scale and no per-pair level. |

## Open items

| Item | What is needed |
|---|---|
| The `L` offset limits ux and uw are in the name until one rule is chosen. | One rule here, after the accuracy study. Then the name can drop `X<ux>W<uw>`. |
| The rows of "Conformance". | Each fixed as that section says. |
| The grammar has no term for a weight scale shared by a 128 × 128 tile (DeepSeek-V3's FP8 weight layout). | A term, if a kernel needs one. |

## Sources

- TurboNAX at be5c3ab: `src/root.zig` (`gemmI8`, `refusal`), `src/kernels/gemm.metal` (its epilogue).
- [mlx-serve](https://github.com/ddalcu/mlx-serve) at 30bd697d1: `src/sdk/blocks/dit/w8a8.zig` (`signsFor`, `splitmix64`,
  `rotateRows`, `quantizeRowsHost`, `defaultOn`) and `src/kernels/dit/w8a8_rq.metal`.
- Inkling 2's grouped int8 experts: branch `inkling2/int8-accel` of davidtai's mlx-serve fork, at 90c2ba7ba.
- [OCP Microscaling Formats (MX) Specification v1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf/).
- B. Darvish Rouhani et al., Microscaling Data Formats for Deep Learning, arXiv 2310.10537.
- M. Chen et al., INT v.s. FP, arXiv 2510.25602.
- S. Ashkboos et al., QuaRot, arXiv 2404.00456.
- B. Darvish Rouhani et al., With Shared Microexponents, A Little Shifting Goes a Long Way, arXiv 2302.08007.
