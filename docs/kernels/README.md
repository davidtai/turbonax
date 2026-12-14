# TurboNAX kernel catalog

[Documentation](../README.md) · [Numbered kernel modes](modes.md) · [HINT8](../formats/hint8.md) · [HINT4](../formats/hint4.md) · [Integer math](../integer-math.md) · [Deterministic scatter](../det-i32.md)

Start with the operation below. Each family guide explains the algorithm, shapes and checks. The source tables pair the Zig dispatch code with its Metal implementation. They cover the 68 files in [digests.txt](../../src/digests.txt), including headers, shared fragments and a layout probe. Several files can form one launch, and one file can supply many kernels.

## Table of contents

| Operation and source map | Overview | Jump to |
|---|---|---|
| [Dense projections and quantization](#dense-projections-and-quantization) | [Family guide](dense-gemm.md) | [Operands](dense-gemm.md#operands-and-shapes) · [Tests](dense-gemm.md#how-we-know-it-is-right) · [Entry points](dense-gemm.md#entry-points) |
| [Token decode and LM heads](#token-decode-and-lm-heads) | [Family guide](hint8-decode.md) | [Operands](hint8-decode.md#operands-and-shapes) · [Tests](hint8-decode.md#how-we-know-it-is-right) · [Entry points](hint8-decode.md#entry-points) |
| [Small batches and verification](#small-batches-and-verification) | [Family guide](narrow.md) | [Operands](narrow.md#operands-and-shapes) · [Tests](narrow.md#how-we-know-it-is-right) · [Entry points](narrow.md#entry-points) |
| [Routed and shared experts](#routed-and-shared-experts) | [Family guide](hint8-moe.md) | [Operands](hint8-moe.md#operands-and-shapes) · [Tests](hint8-moe.md#how-we-know-it-is-right) · [Entry points](hint8-moe.md#entry-points) |
| [Packed lookup-table experts](#packed-lookup-table-experts) | [Family guide](hint4-moe.md) | [Operands](hint4-moe.md#operands-and-shapes) · [Tests](hint4-moe.md#how-we-know-it-is-right) · [Entry points](hint4-moe.md#entry-points) |
| [Qwen4 layer operations](#qwen4-layer-operations) | [Family guide](qwen4.md) | [Operands](qwen4.md#operands-and-shapes) · [Tests](qwen4.md#how-we-know-it-is-right) · [Entry points](qwen4.md#entry-points) |
| [Attention and KV state](#attention-and-kv-state) | [Family guide](attention.md) | [Operands](attention.md#operands-and-shapes) · [Tests](attention.md#how-we-know-it-is-right) · [Entry points](attention.md#entry-points) |
| [Gathered expert matmuls](#gathered-expert-matmuls) | [Family guide](gather.md) | [Operands](gather.md#operands-and-shapes) · [Tests](gather.md#how-we-know-it-is-right) · [Entry points](gather.md#entry-points) |
| [Affine quantized matmuls](#affine-quantized-matmuls) | [Family guide](qmm.md) | [Operands](qmm.md#operands-and-shapes) · [Tests](qmm.md#how-we-know-it-is-right) · [Entry points](qmm.md#entry-points) |
| [Floating-point matmuls](#floating-point-matmuls) | [Family guide](bf16-gemms.md) | [Operands](bf16-gemms.md#operands-and-shapes) · [Tests](bf16-gemms.md#how-we-know-it-is-right) · [Entry points](bf16-gemms.md#entry-points) |
| [Conversion and pack preparation](#conversion-and-pack-preparation) | [Family guide](pack.md) | [Operands](pack.md#operands-and-shapes) · [Tests](pack.md#how-we-know-it-is-right) · [Entry points](pack.md#entry-points) |
| [Shared Metal support](#shared-metal-support) | [Layout tests](../../README.md#tests) | [Digest list](../../src/digests.txt) |

## Reading a dispatch

1. Identify the weight format, activation type, scale axis and logical shape. In a dense projection, M counts input rows, K counts input features and N counts output features. In a routed projection, M input rows with top-k choices can produce M × k pairs. Padding can increase the scheduled work.
2. Find the Zig entry point. Look at its shape checks, input and output lists, grid and specialization arguments. An available kernel need not be selected by a particular server.
3. Follow the embedded source into the [mode reference](modes.md). A label such as mode 18 only has meaning with its source family. A preprocessor definition selects source before compilation. A Metal template argument is available later and must be tested with a language construct such as `if constexpr`.
4. Check the reference and the assertion. Repeating the same bits, matching another kernel byte for byte, and falling within a numerical tolerance are three different results.

## Dense projections and quantization

Choose the scale layout first. A row scale can be applied after a dot product. Block scales must be folded before combining the blocks.

[Dense projections and quantization guide](dense-gemm.md) · [root.zig](../../src/root.zig) · [tune.zig](../../src/tune.zig) · [w8a8.zig](../../src/w8a8/w8a8.zig)

| Metal source | Responsibility |
|---|---|
| [`gemm.metal`](../../src/kernels/gemm.metal), [`reduce.metal`](../../src/kernels/reduce.metal) | Compute output tiles, then combine split-K partials when different groups own slices of the same dot product. |
| [`w8a8_quant.metal`](../../src/w8a8/w8a8_quant.metal), [`rq.metal`](../../src/w8a8/rq.metal) | Create activation codes and scales. Check whether the caller already supplied rotated inputs before scheduling a rotation. |
| [`w8a8_gemm_body.metal`](../../src/w8a8/w8a8_gemm_body.metal), [`w8a8_fold.metal`](../../src/w8a8/w8a8_fold.metal) | Multiply int8 tiles and apply the activation and weight scales to each integer partial. |
| [`w8a8_epi_plain.metal`](../../src/w8a8/w8a8_epi_plain.metal), [`w8a8_epi_swiglu.metal`](../../src/w8a8/w8a8_epi_swiglu.metal) | Store a projection directly or combine paired gate and up outputs with SwiGLU. |

## Token decode and LM heads

For several projections of the same hidden state, check whether a pre-rotated input can be reused. For token selection, decide whether the caller needs full logits, a winner or normalized candidates.

[Token decode and LM heads guide](hint8-decode.md) · [hint8_gemv.zig](../../src/w8a8/hint8_gemv.zig) · [hint8_decode.zig](../../src/w8a8/hint8_decode.zig) · [hint8_w8a16_b256.zig](../../src/w8a8/hint8_w8a16_b256.zig)

| Metal source | Responsibility |
|---|---|
| [`hint8_gemv.metal`](../../src/w8a8/hint8_gemv.metal), [`hint8_decode.metal`](../../src/w8a8/hint8_decode.metal) | Rotate inputs, evaluate small batches and reduce vocabulary scores. See [decode steps](modes.md#decode-and-token-selection). |
| [`hint8_w8a16_b256.metal`](../../src/w8a8/hint8_w8a16_b256.metal), [`hint8_w8a16_hw.metal`](../../src/w8a8/hint8_w8a16_hw.metal) | Use floating activations with int8 weights. The B256 and hardware row-scale paths consume different scale layouts. |

## Small batches and verification

Use the wrapper's shape checks to distinguish a small-M SIMD product from a tensor tile. The activation quantizer and the product must agree on scale orientation.

[Small batches and verification guide](narrow.md) · [hint8_gemv.zig](../../src/w8a8/hint8_gemv.zig) · [hint8_decode.zig](../../src/w8a8/hint8_decode.zig)

| Metal source | Responsibility |
|---|---|
| [`hint8_nax_narrow.metal`](../../src/w8a8/hint8_nax_narrow.metal), [`hint8_decode_narrow.metal`](../../src/w8a8/hint8_decode_narrow.metal) | Quantize narrow activations and evaluate int8 tiles, separately or through a fused specialization. |

## Routed and shared experts

Follow a pair from token order into expert order and back. The reduction must apply the routing score once and include the shared contribution once.

[Routed and shared experts guide](hint8-moe.md) · [hint8_moe.zig](../../src/w8a8/hint8_moe.zig) · [hint8_moe_fused.zig](../../src/w8a8/hint8_moe_fused.zig) · [bf16_moe.zig](../../src/w8a8/bf16_moe.zig)

| Metal source | Responsibility |
|---|---|
| [`hint8_moe.metal`](../../src/w8a8/hint8_moe.metal), [`bf16_moe.metal`](../../src/w8a8/bf16_moe.metal) | Execute grouped expert projections with int8 or bf16 banks. |
| [`hint8_moe_fused.metal`](../../src/w8a8/hint8_moe_fused.metal) | Route tokens, schedule tiles, project gate/up, transform activations, project down and reduce. See [fused MoE modes](modes.md#hint8-expert-pipeline). |

## Packed lookup-table experts

Read the selector width from the format before choosing a decoder. The source directory name covers all three HINT4 formats.

[Packed lookup-table experts guide](hint4-moe.md) · [hint4l.zig](../../src/hint4l/hint4l.zig) · [moe.zig](../../src/hint4l/moe.zig)

| Metal source | Responsibility |
|---|---|
| [`lut.metal`](../../src/hint4l/lut.metal) | Map packed nibbles and group selectors to signed codes. Constant and threadgroup lookup helpers have different address spaces. |
| [`moe.metal`](../../src/hint4l/moe.metal) | Unpack a bank or decode weights during projection. See [HINT4 modes](modes.md#hint4-expert-pipeline) for paired tiles, hot experts and the direct int8 path. |

## Qwen4 layer operations

Identify the state being updated before choosing between prompt processing, one-token updates and speculative verification.

[Qwen4 layer operations guide](qwen4.md) · [hc.zig](../../src/qwen4/hc.zig) · [epilogue.zig](../../src/qwen4/epilogue.zig) · [gdn_chunk.zig](../../src/qwen4/gdn_chunk.zig) · [ple.zig](../../src/qwen4/ple.zig)

| Metal source | Responsibility |
|---|---|
| [`hc.metal`](../../src/qwen4/hc.metal) | Mix residual streams and form inputs for the next projection. A deferred write can be consumed at the next site. |
| [`epilogue.metal`](../../src/qwen4/epilogue.metal) | Combine gates, normalization, rotary or Hadamard transforms and quantization. Verify paths also produce state for subsequent commits. |
| [`gdn_chunk.metal`](../../src/qwen4/gdn_chunk.metal) | Prepare chunk-local WY factors, propagate state between chunks and produce prompt outputs. |
| [`ple.metal`](../../src/qwen4/ple.metal) | Gate per-layer embeddings, apply dilated convolution and maintain history across calls. See [Qwen4 modes](modes.md#qwen4-layer-operations). |

## Attention and KV state

Choose by KV representation, causal or tree semantics and whether all keys or only selected blocks are visible to each query.

[Attention and KV state guide](attention.md) · [qsa.zig](../../src/attention/qsa.zig) · [nax_attention.zig](../../src/attention/nax_attention.zig) · [lane_attn.zig](../../src/attention/lane_attn.zig) · [qkv_mpp.zig](../../src/attention/qkv_mpp.zig) · [int8_attn.zig](../../src/dit/int8_attn.zig)

| Metal source | Responsibility |
|---|---|
| [`qsa.metal`](../../src/attention/qsa.metal), [`qsa_score_header.metal`](../../src/attention/qsa_score_header.metal) | Score pooled keys, select blocks and attend over the selected history. See [QSA modes](modes.md#query-sparse-attention). |
| [`nax_attention.metal`](../../src/attention/nax_attention.metal), [`nax_tiles.metal`](../../src/attention/nax_tiles.metal) | Implement tiled attention and the matrix fragments used by the entry points. |
| [`nax_attention_entry.metal`](../../src/attention/nax_attention_entry.metal), [`nax_attention_256q8_entry.metal`](../../src/attention/nax_attention_256q8_entry.metal) | Bind standard and 256-wide quantized attention entry points to the shared computation. |
| [`lane_attn_partial.metal`](../../src/attention/lane_attn_partial.metal), [`lane_attn_merge.metal`](../../src/attention/lane_attn_merge.metal), [`lane_attn_tail.metal`](../../src/attention/lane_attn_tail.metal) | Compute lane partials, combine their softmax statistics and handle the tail. |
| [`qkv_mpp.metal`](../../src/attention/qkv_mpp.metal) | Read packed KV pages for QK and PV matrix operations without expanding the entire cache. |
| [`int8_attn_quant.metal`](../../src/dit/int8_attn_quant.metal), [`int8_attn_vprep.metal`](../../src/dit/int8_attn_vprep.metal), [`int8_attn.metal`](../../src/dit/int8_attn.metal) | Prepare quantized inputs and values for diffusion-transformer attention, then compute attention. |

## Gathered expert matmuls

Choose between an indexed source bank and already decoded weights. A sorted input needs a mapping back to its original row order.

[Gathered expert matmuls guide](gather.md) · [gather.zig](../../src/gather/gather.zig) · [decoded_gather.zig](../../src/decoded_gather/decoded_gather.zig)

| Metal source | Responsibility |
|---|---|
| [`gather_qmm_nax_scan.metal`](../../src/gather/gather_qmm_nax_scan.metal) | Scan expert assignments to construct tile work. |
| [`gather_qmm_nax_header.metal`](../../src/gather/gather_qmm_nax_header.metal), [`gather_qmm_nax.metal`](../../src/gather/gather_qmm_nax.metal) | Supply the primitives and body for gathered quantized matmul. |
| [`gather_qmm_nax_mapped_header.metal`](../../src/gather/gather_qmm_nax_mapped_header.metal), [`gather_qmm_nax_mapped.metal`](../../src/gather/gather_qmm_nax_mapped.metal) | Use an explicit row mapping for gathered work. |
| [`gather_qmm_nax_staged_header.metal`](../../src/gather/gather_qmm_nax_staged_header.metal), [`gather_qmm_nax_staged.metal`](../../src/gather/gather_qmm_nax_staged.metal) | Stage operands before the gathered matrix operation. |
| [`gather_nax.metal`](../../src/decoded_gather/gather_nax.metal), [`gather_nax_gu.metal`](../../src/decoded_gather/gather_nax_gu.metal) | Multiply decoded expert weights, including a gate/up variant. |

## Affine quantized matmuls

Affine weight groups carry a bias term. Preserve the corresponding activation sums when changing the dot-product implementation.

[Affine quantized matmuls guide](qmm.md) · [lane_qmm.zig](../../src/qmm/lane_qmm.zig) · [qmm_int8.zig](../../src/qmm/qmm_int8.zig) · [qmv_nax2.zig](../../src/qmm/qmv_nax2.zig) · [vqmm_nax.zig](../../src/linear/vqmm_nax.zig)

| Metal source | Responsibility |
|---|---|
| [`qmm_int8_quant.metal`](../../src/qmm/qmm_int8_quant.metal), [`qmm_int8_rotq.metal`](../../src/qmm/qmm_int8_rotq.metal), [`qmm_int8.metal`](../../src/qmm/qmm_int8.metal) | Prepare int8 activations with the required rotation policy, then perform the group-scaled product. |
| [`lane_qmm_row_sum_g.metal`](../../src/qmm/lane_qmm_row_sum_g.metal), [`lane_qmm_row_sums.metal`](../../src/qmm/lane_qmm_row_sums.metal) | Compute sums for affine bias correction. |
| [`lane_qmm_int8_head.metal`](../../src/qmm/lane_qmm_int8_head.metal), [`lane_qmm_int8_quant.metal`](../../src/qmm/lane_qmm_int8_quant.metal), [`lane_qmm_int8.metal`](../../src/qmm/lane_qmm_int8.metal) | Provide lane arithmetic, activation quantization and the integer product. |
| [`lane_qmm_coop_head.metal`](../../src/qmm/lane_qmm_coop_head.metal), [`lane_qmm_coop_body.metal`](../../src/qmm/lane_qmm_coop_body.metal) | Construct the cooperative lane matmul from its declarations and body. |
| [`lane_qmm_narrow_head.metal`](../../src/qmm/lane_qmm_narrow_head.metal), [`lane_qmm_narrow_body.metal`](../../src/qmm/lane_qmm_narrow_body.metal), [`lane_qmm_prefill.metal`](../../src/qmm/lane_qmm_prefill.metal) | Specialize lane matmul for short batches or prompt processing. |
| [`qmv_nax2_narrow.metal`](../../src/qmm/qmv_nax2_narrow.metal), [`vqmm_nax.metal`](../../src/linear/vqmm_nax.metal) | Evaluate narrow quantized matrix-vector work and the verify tile. |

## Floating-point matmuls

Use these paths when operands are floating point. Accumulation order matters when comparing against an MLX result.

[Floating-point matmuls guide](bf16-gemms.md) · [batched.zig](../../src/batched/batched.zig) · [mlx_gemm.zig](../../src/mlx_gemm/mlx_gemm.zig) · [narrow.zig](../../src/narrow/narrow.zig)

| Metal source | Responsibility |
|---|---|
| [`bmm.metal`](../../src/batched/bmm.metal) | Multiply independent batches of matrices. |
| [`mlx_gemm_loop.metal`](../../src/mlx_gemm/mlx_gemm_loop.metal), [`mlx_gemm_nt.metal`](../../src/mlx_gemm/mlx_gemm_nt.metal) | Implement the MLX-order loop and non-transposed by transposed product. |
| [`gemm_n32.metal`](../../src/narrow/gemm_n32.metal) | Compute a narrow bf16 product with 32 output columns. |

## Conversion and pack preparation

Conversion changes the stored representation. Keep its cost and accuracy measurements separate from inference.

[Conversion and pack preparation guide](pack.md) · [hint8_convert.zig](../../src/w8a8/hint8_convert.zig) · [retrofit.zig](../../src/pack/retrofit.zig) · [writer.zig](../../src/pack/writer.zig)

| Metal source | Responsibility |
|---|---|
| [`hint8_convert_bank.metal`](../../src/w8a8/hint8_convert_bank.metal), [`hint8_convert_linear.metal`](../../src/w8a8/hint8_convert_linear.metal) | Convert expert banks and individual linear layers into HINT8 operands. |

## Shared Metal support

These files support several families. The layout probe validates fragment coordinates independently of a model.

[Shared Metal support guide](../../README.md#tests) · [sources.zig](../../src/sources.zig) · [mpp_layout.zig](../../src/mpp_layout.zig) · [digests.zig](../../src/digests.zig)

| Metal source | Responsibility |
|---|---|
| [`mpp.metal`](../../src/mpp.metal), [`mpp_layout.metal`](../../src/mpp_layout.metal) | Provide tensor-operation definitions and inspect cooperative fragment layout. |

## Maintaining this catalog

When adding a source, link it here and update [the digest list](../../src/digests.txt). When adding a specialization, record the family, selector, input layout, output contract and a test that actually reaches the branch. Keep benchmark claims tied to a named workload and configuration. See the [research report](../paper/README.md) for measured results.
