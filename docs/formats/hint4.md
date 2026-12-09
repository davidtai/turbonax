# HINT4L: the 4-bit lookup-table weight formats

Date: 2026-12-08. Source: TurboNAX `main` at 563004a for the format and the kernels. The quantizer is in
`tools/quantize/` on the branch `quantize/yaqa-64k` at f1b8a0c, which is not on the public remote. "We" are the
TurboNAX maintainers.

## Summary

HINT4L stores a weight in 4 bits per value, and a lookup table turns each 4-bit code into a signed int8 value in
[−127, 127]. The quantizer's design note calls the format `HINT4-LUT16×16`: a 4-bit code into a table of 16 rows of
16 levels. All the int8 values of one 256-value block share one f32 scale. So a decoded HINT4L block is a HINT8 block,
with the same `H256` rotation, the same int8 range and the same one scale per 256-block (`B256F`, see
[hint8.md](hint8.md)). Because of this, a HINT4L weight multiplies the same quantized activations as a HINT8 weight on
the int8 × int8 matrix units, and its per-block sums are exact int32 values. A small selector stored beside the codes
picks the table row that decodes each group of 16 or 32 codes. The selector does the work of a per-group scale. It
changes only which int8 values the codes decode to, so no extra float multiply enters the sum. `main` has kernels for
the mixture-of-experts (MoE) banks of three variants. The quantizer that makes the packs is on the branch.

## Why a lookup table

A 4-bit format with a float scale per 16 values, such as NVFP4, needs a float multiply every 16 values. TurboNAX's
int8 kernels want one scale per 256 values, because they fold one exact int32 block sum at a time
([integer-math.md](../integer-math.md)). HINT4L moves the per-group scale into the table: each table row is a
16-level codebook at a different width, and every level is an integer in the units of the block scale. A group picks
the row that fits its size. The decoded values are plain int8, so the sum of a block stays an exact int32
(`|C_g| ≤ 256 × 127² < 2^24`).

## Names

The names follow the HINT8 pattern `<element>-<rotation>-<scale>`. `L4G<g>` is a 4-bit lookup element with one
selector per g values. `M8` marks an 8-bit selector into a 256-row table. The bits per weight include the selectors
and the f32 block scale.

| Name | Selector | Table | Bits per weight |
|---|---|---|---:|
| `L4G16-H256-B256F` (HINT4L-G16) | 4 bits per 16 values | `HINT4_LUT_G16`, 16 rows × 16 levels | 4.375 |
| `L4G32-H256-B256F` (HINT4L-G32) | 4 bits per 32 values | `HINT4_LUT_G32`, 16 rows × 16 levels | 4.250 |
| `L4G16-M8` (HINT4L-M8) | 8 bits per 16 values | `HINT4_LUT_G16_M8`, 256 rows × 16 levels | 4.625 |

`L4G16-M8` is the code's short name on `main` (`src/hint4l/hint4l.zig:1`, `src/root.zig:67`). Its full name, which
the branch quantizer writes, is `L4G16M8-H256-B256F`.

## Decoding

For weight row n and column k, let g = k / 256 be the block, c the 4-bit code and m the selector of the group that
holds k. The decoded weight is

```
w[n, k] = s[n, g] × LUT[m][c]        (LUT[m][c] an int8 in [−127, 127], s an f32)
```

The kernels never form this product. They multiply the int8 values `LUT[m][c]` and apply `s[n, g]` once per block, in
the `B256F` fold of [hint8.md](hint8.md#accumulation-and-fold).

The codes pack two to a byte, the even column in the low nibble (`src/hint4l/lut.metal:330`). The selectors pack in
block order. For G16, nibble s of a u64 is sub-block s of the 256-block; for G32, nibble s of a u32 is sub-block s
(`lut.metal:383`). For M8, one u8 holds the selector of each 16 values (`lut.metal:686`). All three take a block of 256
values, so K must be a multiple of 256 (`src/hint4l/moe.metal:105`).

The MoE kernels on `main` read expert banks in this layout (the doc comments in `src/hint4l/moe.zig`, for example
`moe.zig:1520`). The selectors and block scales of a bank are row-major, with the K-blocks last. `validateGroupAndMs`
(`moe.zig:863`) checks the selector dtype, and for M8 the selector's last dimension; it does not check the other
dimensions.

| Tensor | G16 | G32 | M8 |
|---|---|---|---|
| codes | u8 [E, N, K/2] | u8 [E, N, K/2] | u8 [E, N, K/2] |
| selectors (`mscales`) | u64 [E, N, K/256] | u32 [E, N, K/256] | u8 [E, N, K/16] |
| block scales (`scales`) | f32 [E, N, K/256] | f32 [E, N, K/256] | f32 [E, N, K/256] |

## The lookup tables

`src/hint4l/lut.metal` holds the tables as Metal constants, and `src/hint4l/moe.zig:24` holds the same values for
the host tests. The G16 and G32 tables have 16 rows. Each row is sorted and odd-symmetric (`LUT[m][15 − i] =
−LUT[m][i]`), so a row has no bias. Row 0 is the narrowest, ±36 for G16 and ±56 for G32, and row 15 spans ±127. The
rows mostly grow wider with the row index, but not always. In G16, row 10 spans ±100 and row 11 ±94, and row 12 spans
±110 and row 13 ±104. In G32, row 13 spans ±127 and row 14 ±116. The M8 table has 256 rows of 16 sorted levels, and
most M8 rows are not symmetric. The sha256 of its 4,096 bytes is
`5cce5a5b38e18face23b78ce6d3c4cdc6789b6e736924a7b72293bfc9fdccafc`.

`HINT4_LUT_G16_BF16` is the G16 table as bf16 (`lut.metal:52`). Every integer in [−127, 127] is exact in bf16, so a
kernel that multiplies in bf16 gets the same values with no cast.

## How the kernels use the format

Three kinds of kernel read HINT4L banks. [kernels/hint4l-moe.md](../kernels/hint4l-moe.md) describes each one.

1. The prefill grouped GEMM decodes 32 codes at a time into int8 in threadgroup memory. It multiplies them by the
   `HINT8` activation codes on the int8 matrix units, and folds each 256-block with
   `acc = fma(float(C_g), xs[g, m] × ws[n, g], acc)` (`src/hint4l/moe.metal:1101`).
2. The W4A16 decode GEMV reads rotated activations in f32, bf16 or f16. It decodes each group of 16 codes to f32,
   forms four 4-wide dot products, and folds each block with `fma(dot, ws, acc)` (`src/hint4l/moe.metal:304`).
3. The W8A8 decode GEMV reads int8 activations with block scales and sums int32 products per 256-block
   (`src/hint4l/moe.zig:1521`).

A HINT4L block and a HINT8 block use the same rotation and the same scale unit, so one model can hold both.
`moeGemvHint4lB256WithShared` runs the HINT8 shared expert and the HINT4L routed experts in one launch over the same
rotated activation (`moe.zig:1003`).

## The quantizer (unpublished branch f1b8a0c)

The branch has two quantizers. `quantize_hint4l.py` makes the Qwen4 packs. By default it writes the trunk linears as
`HINT8` and the MoE experts as HINT4L-G16. The trunk linears are attention, the dense MLP, the shared expert,
hyper-connections, the per-layer embedding and the LM head. `quantize_hint.py` makes recipe-driven packs that choose
HINT8 or HINT4L-M8 for each tensor. This section describes `quantize_hint4l.py`.

The quantizer rotates each weight row with `H256`, exactly as [hint8.md](hint8.md#rotation-hh) defines it. Then it
picks the codes, the selectors and the block scales. It has three ways to round: round to nearest (RTN), GPTQ and
YAQA. GPTQ is the default and the recommended rounding. YAQA is an opt-in research option, because it lost to GPTQ on
the held-out Fisher check that the quantizer's README records.

The shipped Qwen4 pack HINT4L-GPTQ-RP is such a pack. Its `hint4l_quant` marker has `"trunk_format": "hint8"`,
`"expert_format": "hint4l-g16"`, `"hadamard": 256` and `"block_size": 256`. So its experts are HINT4L-G16 and its
trunk is HINT8. Its experts were rounded with GPTQ. These values come from the pack's `config.json`, and the pack is
not in this repository.

<details>
<summary>Quantizer details</summary>

`--expert-format` picks another HINT4L variant, and `--mixed-hint8-layers` keeps the experts of named layers in
HINT8. The pack's `config.json` gains a `hint4l_quant` object. It records the trunk and expert formats, `hadamard`
256, `block_size` 256, the rounding settings and the tool's commit. Each converted tensor `<base>` is stored as
`<base>.weight` (U8 codes), `<base>.mscales` (the selectors) and `<base>.scales` (F32). The quantizer writes 2-D
(linear) HINT4L tensors with block-major selectors and scales, [K/256, N]. No kernel on `main` reads a 2-D HINT4L
tensor. The quantizer requires the M8 table's sha256 above for the table it calls `g16-m8-v1`.

RTN is the rule without calibration data. For each 256-block it sets a start scale from the largest sub-block RMS.
For each group it tries every table row, takes the nearest level for each value, and keeps the row with the smallest
squared error. Then it refits the block scale by least squares, `s = Σ b·q / Σ q²`, with the floor `1e-20`. The
default settings try the start scales 0.90, 1.0 and 1.10 and run two passes; `--fast` runs one pass at 1.0.

`--rounding gptq` is the default. It runs GPTQ when `--hessians <dir>` gives collected Hessians, or when a YAQA sketch
gives them with `--sketch <dir>`. Without either, it rounds by RTN. GPTQ feeds each column's rounding error forward
through the Cholesky factor of the inverse Hessian. With `--hessians`, it uses the 256 × 256 diagonal blocks of the
rotated Hessian by default. A full K × K Hessian is possible there only for a Hessian shared by the whole bank. With
`--sketch`, it rounds each expert on the sketch's own H1, which the sketch keeps as a full K × K matrix by default. It
picks each block scale from a few multiples of the start scale. It runs two coordinate-descent passes with a
closed-form scale refit after the sweep.

Each routed expert is rounded on its own Hessian by default. An expert with too few routed tokens takes the bank
Hessian, and the report counts each such fallback. A Hessian shared by all experts needs `--shared-bank-hessian`.

YAQA (`--rounding yaqa --sketch <dir>`) rounds each expert against a Kronecker-factored sketch of the model's KL
Hessian (Tseng, Sun and De Sa, "Model-Preserving Adaptive Rounding", arXiv 2505.22988). The held-out Fisher check
measures each rounding's error, weighted by the Fisher information, on tokens that the rounding did not use. On
Qwen4, YAQA in its paper mode scored 19.3% ± 7.2% worse than GPTQ with the full H1. The quantizer's README records
this result for 2026-12-08.

</details>

## Gaps

| Gap | What closes it |
|---|---|
| The quantizer, its README and `hint_spec.py` are on the branch `quantize/yaqa-64k`, which is not on the public remote. | Merge or push the branch, so that readers can check this page's quantizer facts. |
| `quantize_hint.py` writes HINT4L-M8 with a 128-value block when 256 does not divide K (`L4G16M8-H128-B128F`). The kernels on `main` take only 256-value blocks. | A kernel for the 128-value block, or a quantizer rule that refuses it. |
| `main` has no kernel for 2-D (linear) HINT4L tensors. | Linear HINT4L kernels, or a statement that HINT4L is for expert banks only. |
