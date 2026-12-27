# HINT8 mixture-of-experts kernels

[Kernel catalog](README.md) · [HINT8 modes](modes.md#hint8-expert-pipeline) · [Example](#worked-example) · [Checks](#how-we-know-it-is-right) · [Entry points](#entry-points)

These kernels were written
for Qwen4-35B-A3B (`src/qwen4/`), but their shapes are template arguments.

## What problem it solves

In this page, M is the number of tokens, H is the hidden size, and inter is the width of an expert's intermediate layer.
A mixture-of-experts (MoE) layer sends each token to `topk` of E experts. Each expert has a gate-and-up projection
(Stage 1), SwiGLU, and a down projection (Stage 2), and the token's output is the score-weighted sum of its experts'
rows. In stock MLX this is many separate launches: routing, a gathered GEMM, SwiGLU, quantization, another gathered
GEMM, a sort back to token order and a weighted sum. These kernels fuse those steps for experts stored as
`I8-H256-B256F` (HINT8 with 256-value blocks).

## How it works

Routing comes first. `moeRouterTopKGate` and its prefill forms compute the router GEMV, the softmax, the top-k and the
shared-expert gate in one launch. `moeRouteTilesB256` then sorts the (token, expert) pairs by expert with a GPU
counting sort, for E up to 256, and cuts each expert's run into tiles of 32, 64 or 128 rows.

At prefill width, Stage 1 is one cooperative NAX GEMM over the sorted tiles. Its epilogue applies SwiGLU, rotates each
256-block with the signed Hadamard transform and quantizes it with the `F` rule. It writes int8 activations [pairs,
inter] and block scales [inter/256, pairs] (`coopGemmStage1SwigluQuantB256`). Stage 2 multiplies those codes by the down
weights on the matrix units, multiplies each row by its routing score, and adds it into the token's output row in [M,
H]. The library defaults to fixed-point mode 2 (`stage2DetMode` in `src/w8a8/hint8_moe_fused.zig`).
A preset can override it. Explicit mode 0 makes slot scatter or sorted reduction available. With neither forced,
automatic sorting requires M at least `TNX_MOE_S2_SORTED_MIN_M` (default 512), exactly M × topk pairs, positive topk,
H a positive multiple of four, matching tiles and direct mode off. The remaining float-atomic path can vary across runs.
See [det-i32.md](../det-i32.md) for the accumulator arithmetic. A `WithShared` form adds the shared
expert's output times the sigmoid of its gate in the same kernel.

At decode width (M 1 to 8, or 1 to 16 with the shared expert; `hint8_moe_fused.zig`),
`moeGemvStage1SwigluRot` gathers each pair's expert rows, applies SwiGLU and rotates the result into f32.
`moeGemvStage2WeightedSum` then computes each token's `topk` down projections and adds them with the scores, so the
[M × topk, H] rows never reach memory. Expert-grouped and deduplicated forms load each active expert once when several tokens
share it. `groups/nax_bf16/src/bf16_moe_decode.zig` has the same two decode stages for bf16 experts at M 1 to 4, and
`src/w8a8/hint8_moe.zig` has the unfused HINT8 grouped GEMM and gather-GEMV that the tests use as a reference.

The host reads about 90 `TNX_MOE_*` environment variables that pick tiles and kernel variants. The tests set them
explicitly. `prewarmPrefillPsos` compiles the prefill pipelines ahead of the first call.

### Worked example

With M = 8 and H = 2,048, the prefill scale array is square, so a mistaken transpose preserves its shape. Repeat the layout check with M = 9 and distinct scales per block and token. The activation scales should be `[8,9]` while the weight block index remains last.

## Operands and shapes

The table gives the shape and type of each operand of the HINT8 MoE kernels.

| Operand | Shape and type |
|---|---|
| Stage-1 activation (prefill) | int8 `xq` [M, H] with block-major f32 `xs` [H/256, M] |
| Stage-1 expert weights | int8 [E, 2 × inter, H] with row-major f32 `ws` [E, 2 × inter, H/256] |
| Stage-2 expert weights | int8 [E, H, inter] with row-major f32 `ws` [E, H, inter/256] |
| Routing | `inds` u32 [M × topk], `scores` [M, topk] |
| Stage-1 output | int8 `act_q` [pairs, inter], f32 `act_s` [inter/256, pairs] |
| Stage-2 output | [M, H] in bf16, f16 or f32 |
| Limits | E up to 256 for routing; H and inter multiples of 256 |

## Integer math

The Stage-1 epilogue is a fused quantizer ([integer-math.md](../integer-math.md) section 6) that uses the in-register
256-value Hadamard transform (section 2). Both stages use exact int32 block sums with the B256F fold (sections 1 and 4).
Stage 2 can sum in fixed point (section 7 and [det-i32.md](../det-i32.md)).

## How we know it is right

`gpu-nax: hint8_moe_fused: ...` in `src/tests.zig` runs `hint8_moe_fused.suiteParity`. It compares the fused kernels
with the unfused `hint8_moe` kernels plus `quantizeI8` at M from 1 to 1,024, with a cosine check at M 8,192
(`hint8_moe_fused.zig`). For the fused Stage-1 quantizer it allows a difference of one code and a scale difference
of up to `1e-3 × max(|s|, 1)` (`hint8_moe_fused.zig`), so those codes are not pinned bit for bit, even
though the code comment above that check says "bit-exact". Two more tests in the file, `DET_I32=5 parity and
determinism` and `RQ_FAST=1 bit-for-bit parity`, run only when `hint8_moe_fused.zig` is a test root; `src/tests.zig`
does not call them.

## Entry points

| Function | Location |
|---|---|
| `moeRouterTopKGate`, `moeRouterTopKGatePrefill`, `moeRouterTopKGatePrefillI8` | [`src/w8a8/hint8_moe_fused.zig`](../../src/w8a8/hint8_moe_fused.zig) |
| `moeRouteTilesB256`, `moeRouteTilesB256Bm` | [`src/w8a8/hint8_moe_fused.zig`](../../src/w8a8/hint8_moe_fused.zig) |
| `coopGemmStage1SwigluQuantB256` | [`src/w8a8/hint8_moe_fused.zig`](../../src/w8a8/hint8_moe_fused.zig) |
| `swigluQuantHint8` (standalone SwiGLU, rotation and quantizer) | [`src/w8a8/hint8_moe_fused.zig`](../../src/w8a8/hint8_moe_fused.zig) |
| `coopGemmStage2ScatterB256Bm`, `...WithShared` | [`src/w8a8/hint8_moe_fused.zig`](../../src/w8a8/hint8_moe_fused.zig) |
| `moeGemvStage1SwigluRot`, `moeGemvStage2WeightedSum` | [`src/w8a8/hint8_moe_fused.zig`](../../src/w8a8/hint8_moe_fused.zig) |
| `moeGroupedGemvB256`, `moeSumTopK` | [`src/w8a8/hint8_moe_fused.zig`](../../src/w8a8/hint8_moe_fused.zig) |
| `gemmI8BlockSwigluQuant` (dense Stage 1 for a 2-D weight) | [`src/w8a8/hint8_moe_fused.zig`](../../src/w8a8/hint8_moe_fused.zig) |
| `prewarmPrefillPsos` | [`src/w8a8/hint8_moe_fused.zig`](../../src/w8a8/hint8_moe_fused.zig) |
| `coopGemmB256`, `moeGemvB256` (unfused reference) | [`src/w8a8/hint8_moe.zig`](../../src/w8a8/hint8_moe.zig) |
| `encodeBf16MoeS1Swiglu`, `encodeBf16MoeS2Wsum` | [`groups/nax_bf16/src/bf16_moe_decode.zig`](../../groups/nax_bf16/src/bf16_moe_decode.zig) |
| `moeRouteTilesB256Bm`, `buildPairTiles`, `rotQuant256` | [`src/w8a8/hint8_moe_fused.zig`](../../src/w8a8/hint8_moe_fused.zig) |
| `coopGemmStage2Det5DeferredB256Bm`, `dispatchDetI32Finalize` | [`src/w8a8/hint8_moe_fused.zig`](../../src/w8a8/hint8_moe_fused.zig) |
