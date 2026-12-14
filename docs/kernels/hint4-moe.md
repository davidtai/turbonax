# HINT4 mixture-of-experts kernels

[Kernel catalog](README.md) · [HINT4 modes](modes.md#hint4-expert-pipeline) · [Example](#worked-example) · [Checks](#how-we-know-it-is-right) · [Entry points](#entry-points)

## What problem it solves

In a large MoE model, the expert weights are most of the bytes. Storing them in 4 bits instead of 8 roughly halves the
bytes that decode must read. These kernels read expert banks in the [HINT4](../formats/hint4.md) formats HINT4M,
HINT4L and HINT4XL, and use the same activations, rotation and fold as the [HINT8 MoE kernels](hint8-moe.md). So a
model can keep its trunk in HINT8 and its experts in HINT4.

## How it works

The projection kernels decode the 4-bit codes with the lookup table in `src/hint4l/lut.metal`. A code and its group's
selector give one int8 value in [−127, 127], in the units of the 256-block's f32 scale.

At prefill width, `coopGemmHint4lB256` decodes 32 codes at a time into int8 in threadgroup memory. It runs the int8 MMA
against HINT8 activation codes, two 128-deep steps per block, and folds each 256-block with
`acc = fma(float(C_g), xs[g, m] × ws[g, n], acc)`. This is the B256F fold of HINT8. The fused Stage-1 kernel, which runs
the gate-and-up projection of the experts, adds SwiGLU, the H256 rotation and the `F` quantizer in its epilogue. The
Stage-2 kernel multiplies each row by its routing score and adds it into the token's output row, using fixed point by
default with `TNX_HINT4L_MOE_S2_DET_I32=2` ([det-i32.md](../det-i32.md)). For compatible G16 and M8 banks, paired-M forms
pair two consecutive 64-row tiles of one expert so that one threadgroup reads the expert's weights once for 128 rows
(`routePairTilesHint4l`).

At decode width, two GEMV forms exist. Check the selected wrapper for its row limit. The W4A16 GEMV reads rotated activations in f32, bf16 or f16. Each
lane decodes 16 codes to f32, forms four 4-wide dot products, and folds each block with `fma(dot, ws, acc)`; the lanes
then add with `simd_sum`. The W8A8 GEMV reads int8 activations with block scales and sums int32 products per 256-block.
Stage-2 forms add the `topk` rows with their scores in the same launch. Some HINT4XL forms also apply SwiGLU and the
rotation to the Stage-1 output inline. A `WithShared` form runs the HINT8 shared expert, whose weights are int8, in the
same launch as the HINT4 routed experts.

The table can sit in constant memory or be copied once into threadgroup memory. `TNX_HINT4_M8_LUT_MODE` picks one of
four ways to hold the HINT4XL table (`src/hint4l/moe.metal`).

### Worked example

For one 256-weight block, all three formats read 128 code bytes. HINT4M adds four selector bytes, HINT4L eight and HINT4XL sixteen. Check columns 15/16 and 31/32 with distinct selectors. Those boundaries distinguish the two group widths even when every code byte is identical.

## Operands and shapes

The table gives the shape and type of each operand of the HINT4 MoE kernels.

| Operand | Shape and type |
|---|---|
| Codes | u8 [E, N, K/2], two codes per byte, the even column in the low nibble |
| Selectors | u64 [E, N, K/256] (HINT4L), u32 [E, N, K/256] (HINT4M) or u8 [E, N, K/16] (HINT4XL) |
| Block scales | f32 [E, N, K/256] |
| Prefill activation | int8 `xq` [rows, K] with block-major f32 `xs` [K/256, rows] |
| Decode activation | `x_rot` [rows, K] in f32, bf16 or f16, or int8 with f32 [M, K/256] |
| Limits | K a multiple of 256; group size 16 or 32; HINT4XL only with group size 16 |

## Integer math

The kernels use lookup-table decode to int8 ([integer-math.md](../integer-math.md) section 8), exact int32 block sums
with the B256F fold (sections 1 and 4), the fused Stage-1 quantizer (section 6) and fixed-point Stage-2
sums (section 7).

## How we know it is right

`gpu-nax: hint4l: ...` in `src/tests.zig` runs `hint4l.moe.suiteParity` (`src/hint4l/moe.zig`). For HINT4L, HINT4M
and HINT4XL banks, with f32 and bf16 outputs, it decodes the banks on the host with the same tables and compares the
unpack, the decode GEMV, the Stage-2 weighted sum, the prefill GEMM and the Stage-2 scatter with the HINT8 kernels over
the unpacked int8 weights. The unpack kernel must give the host's int8 values exactly. The test also covers the shared
expert path at M 1, 3, 4 and 8, and the paired-M forms. The suite also calls the G16 fast decode, single-expert and rotating activation
checks, plus the Wave 5B and 5D parity helpers. These checks cover selected shapes. For the newer direct int8
pipeline, trace [both projection stages](modes.md#following-one-direct-int8-call) and compare codes, scales and final
outputs separately. Use the [stage comparison procedure](modes.md#checking-the-direct-path)
to isolate the first difference.

## Entry points

| Function | Location |
|---|---|
| `unpackHint4lMoeToI8` | [`src/hint4l/moe.zig`](../../src/hint4l/moe.zig) |
| `moeGemvHint4lB256`, `moeGemvHint4lB256WithShared` | [`src/hint4l/moe.zig`](../../src/hint4l/moe.zig) |
| `moeGemvHint4lStage1Swiglu` | [`src/hint4l/moe.zig`](../../src/hint4l/moe.zig) |
| `moeGroupedGemvHint4lB256` | [`src/hint4l/moe.zig`](../../src/hint4l/moe.zig) |
| `moeGemvHint4lStage2WeightedSum` and its shared and rotating forms | [`src/hint4l/moe.zig`](../../src/hint4l/moe.zig) |
| `moeGemvHint4lB256I8`, `moeGemvHint4lStage2WeightedSumI8` | [`src/hint4l/moe.zig`](../../src/hint4l/moe.zig) |
| `coopGemmHint4lB256` | [`src/hint4l/moe.zig`](../../src/hint4l/moe.zig) |
| `coopGemmHint4lStage1SwigluQuantB256` | [`src/hint4l/moe.zig`](../../src/hint4l/moe.zig) |
| `coopGemmHint4lStage2ScatterB256` | [`src/hint4l/moe.zig`](../../src/hint4l/moe.zig) |
| `routePairTilesHint4l`, `...Stage1SwigluQuantPairM`, `...Stage2ScatterPairM` | [`src/hint4l/moe.zig`](../../src/hint4l/moe.zig) |
| Tables and decode helpers | [`src/hint4l/lut.metal`](../../src/hint4l/lut.metal) |
| `moeGroupSmallMHybrid`, `moeRouteNaxV2` | [`src/hint4l/moe.zig`](../../src/hint4l/moe.zig) |
| `moeInlineI8NaxForward`, `moeInlineI8NaxStage1SwigluQuant`, `moeInlineI8NaxStage2Det2` | [`src/hint4l/moe.zig`](../../src/hint4l/moe.zig) |
| `coopGemmHint4lStage2Det5InlineB256`, `coopGemmHint4lStage2Det5InlineQuadB256` | [`src/hint4l/moe.zig`](../../src/hint4l/moe.zig) |
