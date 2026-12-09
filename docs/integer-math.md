# The integer math in TurboNAX

Date: 2026-12-08. Source: TurboNAX `main` at 563004a. "We" are the TurboNAX maintainers. This page explains the
numeric techniques that the kernels use, with the kernels that use each one. It describes only what the code does.

## Summary

TurboNAX does most of its matrix work as int8 × int8 products on the M5 matrix units, which add into exact int32
sums. The rest of the design follows from that choice. A signed Hadamard rotation spreads large values across a
block before the int8 rounding. One f32 scale a row or a 256-value block keeps every block sum small enough to be
exact as an f32. The f32 steps after the integer sum run in a fixed order, so a kernel and its host oracle give the same
bits. The same idea extends to the 4-bit format, whose lookup table decodes to int8, and to the MoE sums, where
fixed-point integers replace float atomics. A few kernels keep the activation in float and multiply it by int8 weights
(W8A16), because at 1 to 16 rows the weights, not the arithmetic, set the speed.

The repository README's "Why int8" section gives the reason for int8: on the M5 Ultra the int8 × int8 compute ceiling
is 260.2 TOP/s, twice the bf16 ceiling of 130.6 TFLOP/s (compute-ceiling test, M5 Ultra, 2026-11-29).

## 1. Exact int8 × int8 products into int32

The matrix units multiply int8 tiles and add the products into int32 accumulators through Metal's `matmul2d` tensor
op. Integer sums have no rounding, so the sum of a row is exact if it stays inside the int32 range. The dense GEMMs
take K up to 65,536, and 65,536 × 128² = 2^30, so no int32 sum can overflow whatever the int8 values
(`src/root.zig:137`). With codes in [−127, 127], as the HINT8 quantizer writes them, the sum is exact up to
K = 133,144 ([formats/hint8.md](formats/hint8.md#accumulation-and-fold)).

Kernels: `gemmI8` and `gemmI8Block` (`src/kernels/gemm.metal`, `src/w8a8/w8a8_fold.metal`), the W8A8 tile
(`src/w8a8/w8a8.zig`), the narrow GEMMs (`src/w8a8/hint8_nax_narrow.metal`), the HINT8 and HINT4L MoE GEMMs, and the
int8 attention kernels.

## 2. The signed block Hadamard rotation

Before quantization, both operands are rotated along K by the same orthogonal transform `H<h>`
([formats/hint8.md](formats/hint8.md#rotation-hh)). Each column is first multiplied by a fixed sign, +1 or −1, taken
from the low bit of `splitmix64(k)`. Then each block of h values goes through a Walsh-Hadamard transform, and every
value is multiplied once by the f32 nearest `1/√h`. A large value in one column spreads over the whole block, so the
largest value of a block is closer to the others and the int8 grid is used better. The transform is orthogonal, so
the rotated product equals the unrotated product in exact arithmetic.

A SIMD group of 32 lanes rotates a 256-value block with 8 values a lane (`TNX_FWHT256`,
`src/w8a8/hint8_moe_fused.metal:23`). The first three butterfly stages run inside each lane's registers, and the next
five exchange values with `simd_shuffle_xor`. Each value goes through the same additions as in the reference, so the
result has the reference's bits. A 512-word table holds the sign bits for k below 16,384, so a kernel needs no 64-bit
multiply there (`src/w8a8/sign_lut.zig`); a test checks the table against `splitmix64` (`sign_lut.zig:99`).

Kernels: `quantizeI8`, `quantizeActSmallM`, `rotateHint8`, the reference row quantizer `rq.metal`, the MoE Stage-1
kernels, and the Qwen4 epilogues. The host reference is `w8a8_block_f64.rotateRow` (`src/w8a8/w8a8_block_f64.zig:211`).

## 3. One quantizer rule, with correctly rounded division

Every conforming quantizer computes `s = max(a / 127, 1e-20)`, `inv = 1 / s` and `q = clamp(rint(v × inv), −127,
127)`, where a is the largest absolute value of the group. The GPU kernels use `precise::divide` for both divisions,
so the result is correctly rounded under any compiler math mode (`src/w8a8/w8a8_quant.metal:128`). This makes the GPU
codes and scales equal to the host oracle's bit for bit. `src/w8a8/rq.metal` holds this rule as shared Metal functions
(`RQ_HEADER`), and a test binds `quantizeI8` and `quantizeActSmallM` to it.

Some opt-in fast paths do not follow this rule. With `TNX_GDN_NGQ_FAST=1` or `TNX_ATTN_EPIQ_FAST=1`, the Qwen4
epilogues compute the scale as a product with `1/127` and the inverse with `fast::divide`
(`src/qwen4/epilogue.metal:261` and `:426`). Two fused prefill modes of the hyper-connection kernel do the same
(`src/qwen4/hc.metal:6338` and `:7528`). Their codes can differ from the rule's codes.

## 4. Row scales, block scales and the exact block sum

A row scale (`RF`) gives one f32 scale to a whole row. The kernel sums all of K in int32 and applies both scales once:
`y = T((float(C) × xs[m]) × ws[n])`. A block scale (`B<b>F`) gives one f32 scale to each block of b values of a row,
with b at most 256. The kernel sums each block in int32 and folds it into an f32 accumulator. A block sum is at most
256 × 127² = 4,129,024 in size, which is below 2^24, so `float(C_g)` is exact. A large value then affects the scale of
its own block only.

Kernels: `gemmI8` (RF); `gemmI8Block`, `gemvHint8`, the narrow GEMMs and the MoE GEMMs (RF or B256F); the HINT4L
kernels (B256F, see [formats/hint4.md](formats/hint4.md)).

## 5. Fixed fold orders

After the integer sums, a kernel does a few f32 operations, and their order sets the output bits. TurboNAX fixes that
order and writes it down. The block fold is `acc = fma(float(C_g), xs[g, m] × ws[g, n], acc)` for g = 0, 1, 2, and so
on, starting from +0.0. Under split-K, each K slice folds its own blocks in order from +0.0, and the reduce pass adds
the slices in slice order (`src/kernels/reduce.metal`). Int32 slice sums add exactly, so a split-K `gemmI8` gives the
bits of the unsplit GEMM. The host oracle `w8a8_block_f64.fold` computes the same order
(`src/w8a8/w8a8_block_f64.zig:408`), and the GPU tests compare against it bit for bit.

Where a kernel needs another order, its documentation states the order. Examples are the GEMV's lane split, the
narrow GEMM's slices ([formats/hint8.md](formats/hint8.md#kernels-with-their-own-layout-or-order)) and the fused
narrow GEMM, which folds `NSG` contiguous block slices and then adds the slices in order
(`src/w8a8/hint8_decode_test.zig:465`). The GEMV's inner block changes from 256 to 128 for row-scaled weights at
M ≥ 4, so those outputs can differ in the last bits between M ≤ 3 and M ≥ 4 (`src/w8a8/hint8_gemv.zig:415`).

## 6. Quantizing inside the producer kernel

A separate quantizer pass reads and writes the activation once more. Several kernels instead quantize their own
output before they store it: they compute the values, rotate each 256-block in registers, find the block maximum with
`simd_max`, and write int8 codes and block scales. The MoE Stage-1 kernels do this after SwiGLU
(`coopGemmStage1SwigluQuantB256`, `src/w8a8/hint8_moe_fused.zig:2587`; `coopGemmHint4lStage1SwigluQuantB256`,
`src/hint4l/moe.zig:1781`). The Qwen4 GDN and attention epilogues (`gdnNormGateQuantPrefill`,
`attnGateMulQuantPrefill`) and the hyper-connection kernels (`hcNormQuantPrefill`, `hcSiluQuantRf`) do the same.
`gemmI8NarrowFused` rotates, quantizes and multiplies in one launch (`src/w8a8/hint8_decode.zig:1914`).

The fused MoE Stage-1 test compares the fused codes with `quantizeI8` of the unfused SwiGLU output. It allows a
difference of one code and a relative scale difference of 1e-3 (`src/w8a8/hint8_moe_fused.zig:6757`), so it does not pin these
codes bit for bit. The repository README still says that TurboNAX does not fuse a quantizer into a producer; that
sentence predates these kernels.

## 7. Deterministic integer sums for MoE

The MoE Stage-2 kernels add each token's expert outputs with atomics. DET_I32 turns each addend into a fixed-point
int32 value before the atomic add, so the sum does not depend on the order of the adds.
[det-i32.md](det-i32.md) describes its modes, bounds, failure rules, switches and tests.

## 8. Lookup-table decode for 4-bit weights

HINT4L decodes each 4-bit code through a table row that a per-group selector picks. Every table entry is an int8 in
the units of the block scale, so the decoded block feeds the int8 MMA and the B256F fold with no extra multiply. The
kernels keep the table in constant memory or copy it to threadgroup memory once a threadgroup. The bf16 copy of the
G16 table is exact, because every integer in [−127, 127] is exact in bf16 (`src/hint4l/lut.metal:50`).
[formats/hint4.md](formats/hint4.md) gives the format.

## 9. W8A16 GEMVs for 1 to 16 rows

At decode widths the kernels read every weight once for few rows, so the weight bytes set the time. The HINT8 GEMV
does not quantize the activation. It rotates the activation into f32, bf16 or f16, converts each int8 weight to f32,
and forms 16-value dot products in f32. For block scales it folds each block with `fma(dot, ws, acc)`. For a row
scale it multiplies once at the end. The lanes of a row then add with `simd_shuffle_xor` (`src/w8a8/hint8_gemv.metal:163`).
Two other GEMVs run the product on the matrix units with a bf16 × int8 `matmul2d`
(`gemvHint8W8a16HwPreRotated`, `src/w8a8/hint8_decode.zig:1686`; `hint8_w8a16_b256`, one 16 × 32 × 256 op a block).

## 10. Other techniques

- The affine int8 GEMM of 2-bit Prism packs, `qmm_int8`, handles the weight's bias term with integer row sums:
  `y = Σ_g as[m, g] × (s[n, g] × C[m, n, g] + b[n, g] × rs[m, g])`, where `rs` is the sum of the activation codes of
  the group (`src/qmm/qmm_int8.zig:12`). It is opt-in and lossy.
- The int8 attention of the media DiTs follows SageAttention: Q per token, K minus its per-channel mean and per
  32-key block, P per block against its row maximum, V per channel, all as int8 (`src/dit/int8_attn.zig:1`). It is
  lossy.
- Some kernels give every row the bits of a one-row call, whatever the number of rows: `lane_qmm`
  (`src/qmm/lane_qmm.zig:1`) and `lane_attn` (`src/attention/lane_attn.zig:1`). `nax_attention` runs long key ranges
  as passes that give the bits of one dispatch (`src/attention/nax_attention.zig:1`).
- The LM-head GEMVs can scan a 2-bit copy of the HINT8 weight for 32 candidates and then rescore those rows with the
  exact HINT8 weight (`gemvQ2G64Top32RerankHint8`, `src/w8a8/hint8_decode.zig:1342`).
- The QSA block selection breaks score ties by the smaller block index, so its output order is fixed
  (`src/attention/qsa.zig:1356`).
- An element of a `matmul2d` destination that a kernel cannot hold becomes NaN in the output, not a silent drop
  (`src/mpp.metal`, rule 2). The DET_I32 paths are the exception, see [det-i32.md](det-i32.md#cautions).

## Where each technique is used

| Technique | Main kernels | Section |
|---|---|---|
| Exact int32 sums | `gemmI8`, `gemmI8Block`, W8A8 tile, narrow GEMMs, MoE GEMMs | 1 |
| Signed block Hadamard | quantizers, `rotateHint8`, MoE Stage 1, Qwen4 epilogues | 2 |
| Correctly rounded quantizer | `quantizeI8`, `quantizeActSmallM`, `rq.metal`, fused producers | 3 |
| Row and block scales | every int8 kernel | 4 |
| Fixed fold orders | dense, narrow and GEMV kernels, split-K reduce | 5 |
| Fused quantize | MoE Stage 1, Qwen4 epilogues and hyper-connections, `gemmI8NarrowFused` | 6 |
| Fixed-point MoE sums | HINT8 and HINT4L Stage-2 scatter | 7 |
| LUT decode | HINT4L kernels | 8 |
| W8A16 | `gemvHint8`, `gemvHint8W8a16HwPreRotated`, `hint8_w8a16_b256`, HINT4L decode GEMV | 9 |
