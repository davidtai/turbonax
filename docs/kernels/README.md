# TurboNAX kernel catalog

[Documentation](../README.md) · [Numbered kernel modes](modes.md) · [HINT8](../formats/hint8.md) · [HINT4](../formats/hint4.md) · [Integer math](../integer-math.md) · [Deterministic scatter](../det-i32.md)

Start with the operation below. Each family guide explains the algorithm, shapes and checks. The source tables pair the Zig dispatch code with its Metal implementation. They cover the files in digests.txt (`src/digests.txt` on `v1.0.0`), including headers and shared fragments, and name the kernel group of a family that has left `src/`. Several files can form one launch, and one file can supply many kernels.

A `.metal` file without a link is v1 and on tag `v1.0.0`. The column "On `main`" names the main functions that do its work now. It is not a complete list, and not every mode of a v1 file has a function on `main`.

## Table of contents

| Family guide | Implementation | Checks |
|---|---|---|
| [Dense projections and quantization](dense-gemm.md) | [Source map](#dense-projections-and-quantization) · [Entry points](dense-gemm.md#entry-points) | [Example](dense-gemm.md#worked-example) · [Tests](dense-gemm.md#how-we-know-it-is-right) |
| [Token decode and LM heads](hint8-decode.md) | [Source map](#token-decode-and-lm-heads) · [Entry points](hint8-decode.md#entry-points) | [Example](hint8-decode.md#worked-example) · [Tests](hint8-decode.md#how-we-know-it-is-right) |
| [Small batches and verification](narrow.md) | [Source map](#small-batches-and-verification) · [Entry points](narrow.md#entry-points) | [Example](narrow.md#worked-example) · [Tests](narrow.md#how-we-know-it-is-right) |
| [Routed and shared experts](hint8-moe.md) | [Source map](#routed-and-shared-experts) · [Entry points](hint8-moe.md#entry-points) | [Example](hint8-moe.md#worked-example) · [Tests](hint8-moe.md#how-we-know-it-is-right) |
| [Packed lookup-table experts](hint4-moe.md) | [Source map](#packed-lookup-table-experts) · [Entry points](hint4-moe.md#entry-points) | [Example](hint4-moe.md#worked-example) · [Tests](hint4-moe.md#how-we-know-it-is-right) |
| [Qwen4 layer operations](qwen4.md) | [Source map](#qwen4-layer-operations) · [Entry points](qwen4.md#entry-points) | [Example](qwen4.md#worked-example) · [Tests](qwen4.md#how-we-know-it-is-right) |
| [Attention and KV state](attention.md) | [Source map](#attention-and-kv-state) · [Entry points](attention.md#entry-points) | [Example](attention.md#worked-example) · [Tests](attention.md#how-we-know-it-is-right) |
| [Gathered expert matmuls](gather.md) | [Source map](#gathered-expert-matmuls) · [Entry points](gather.md#entry-points) | [Example](gather.md#worked-example) · [Tests](gather.md#how-we-know-it-is-right) |
| [Floating-point matmuls](bf16-gemms.md) | [Source map](#floating-point-matmuls) · [Entry points](bf16-gemms.md#entry-points) | [Example](bf16-gemms.md#worked-example) · [Tests](bf16-gemms.md#how-we-know-it-is-right) |
| [Conversion and pack preparation](pack.md) | [Source map](#conversion-and-pack-preparation) · [Entry points](pack.md#entry-points) | [Example](pack.md#worked-example) · [Tests](pack.md#how-we-know-it-is-right) |

[What each kernel group is for](#what-each-kernel-group-is-for) · [Reading a dispatch](#reading-a-dispatch) · [Shared Metal support](#shared-metal-support) · [Maintaining this catalog](#maintaining-this-catalog)

## What each kernel group is for

A kernel group is one folder in `groups/`. Your `build.zig` gets it as a module. The module `turbonax_pack` lies inside `groups/quant`.

| Module | What it is for | Guide |
|---|---|---|
| `turbonax_nax_int8` | Runs layers with HINT weights (2 to 8 bits): mixture-of-experts layers, matrix-vector products for token generation, and the last layer that scores the vocabulary. | [HINT8 experts](hint8-moe.md), [HINT4 experts](hint4-moe.md), [decode](hint8-decode.md) |
| `turbonax_nax_bf16` | Runs matrix products and mixture-of-experts layers of models with quantized MLX weights, and computes in 16-bit floating point. | [Source](../../groups/nax_bf16/src/root.zig) |
| `turbonax_dense_int8` | Multiplies large int8 matrices, as in the linear layers during prompt processing. | [Dense projections](dense-gemm.md) |
| `turbonax_quant` | Rotates values and converts them to int8 during a run, and converts weights to HINT8. | [Dense projections](dense-gemm.md), [conversion](pack.md) |
| `turbonax_pack` | Reads and writes model files in the `hint8-rf` format. | [Conversion](pack.md) |
| `turbonax_qsa` | Runs the query-sparse attention of Qwen4: it picks the blocks of the history that matter and attends only to them. | [Attention](attention.md) |
| `turbonax_attn` | Runs other attention: over all earlier tokens, over a quantized key-value cache, and int8 attention for diffusion models. | [Attention](attention.md) |
| `turbonax_gdn` | Runs the gated delta network layers of Qwen4 and updates their state. | [Qwen4 layers](qwen4.md) |
| `turbonax_hc` | Mixes the four residual streams of Qwen4 (hyper-connections) and adds its per-layer embeddings. | [Qwen4 layers](qwen4.md) |
| `turbonax_dflash2` | Runs the DFlash2 draft model, which proposes several tokens at once, and selects among its proposals. | [Kernel page](../../groups/dflash2/kernels/dflash2_selector_core.md) |
| `turbonax_gemm_gather` | Runs expert layers stored in other formats (MLX 2, 3, 4 and 8 bits, MXFP4, NVFP4), and float products in the order of MLX. | [Gathered experts](gather.md), [float products](bf16-gemms.md) |

## Reading a dispatch

1. Identify the weight format, activation type, scale axis and logical shape. In a dense projection, M counts input rows, K counts input features and N counts output features. In a routed projection, M input rows with top-k choices can produce M × k pairs. Padding can increase the scheduled work.
2. Find the Zig entry point. Look at its shape checks, input and output lists, grid and specialization arguments. An available kernel need not be selected by a particular server.
3. Follow the embedded source into the [mode reference](modes.md). A label such as mode 18 only has meaning with its source family. A preprocessor definition selects source before compilation. A Metal template argument is available later and must be tested with a language construct such as `if constexpr`.
4. Check the reference and the assertion. Repeating the same bits, matching another kernel byte for byte, and falling within a numerical tolerance are three different results.

## Dense projections and quantization

Choose the scale layout first. A row scale can be applied after a dot product. Block scales must be folded before combining the blocks.

[Dense projections and quantization guide](dense-gemm.md) · root.zig (`src/root.zig` on `v1.0.0`) · [tune.zig](../../groups/dense_int8/src/tune.zig) · w8a8.zig (`src/w8a8/w8a8.zig` on `v1.0.0`)

| Metal source | Responsibility | On `main` |
|---|---|---|
| `gemm.metal`, `reduce.metal` | Compute output tiles, then combine split-K partials when different groups own slices of the same dot product. | [`groups/dense_int8`](../../groups/dense_int8/src/root.zig): `encodeDenseFold` (block scales), `encodeGemmMode01` (row scales and bf16), `encodeDenseFoldSplitK`, `encodeDenseSplitKReduce` |
| `w8a8_quant.metal`, `rq.metal` | Create activation codes and scales. Check whether the caller already supplied rotated inputs before scheduling a rotation. | [`groups/quant`](../../groups/quant/src/root.zig): `encodeQuantB256`, `encodeQuantI8` |

## Token decode and LM heads

For several projections of the same hidden state, check whether a pre-rotated input can be reused. For token selection, decide whether the caller needs full logits, a winner or normalized candidates.

[Token decode and LM heads guide](hint8-decode.md) · hint8_gemv.zig (`src/w8a8/hint8_gemv.zig` on `v1.0.0`) · hint8_decode.zig (`src/w8a8/hint8_decode.zig` on `v1.0.0`) · hint8_w8a16_b256.zig (`src/w8a8/hint8_w8a16_b256.zig` on `v1.0.0`)

| Metal source | Responsibility | On `main` |
|---|---|---|
| `hint8_gemv.metal`, `hint8_decode.metal` | Rotate inputs, evaluate small batches and reduce vocabulary scores. See [decode steps](modes.md#decode-and-token-selection). | Rotation: [`groups/quant`](../../groups/quant/src/root.zig), `encodeHint8Rot`. GEMVs: [`groups/nax_int8`](../../groups/nax_int8/src/root.zig), `encodeGemv`, and [f5a_dispatch.zig](../../groups/nax_int8/src/f5a_dispatch.zig). LM heads: [q2_lm_head.zig](../../groups/nax_int8/src/q2_lm_head.zig), [f5b_dispatch.zig](../../groups/nax_int8/src/f5b_dispatch.zig) |
| `hint8_w8a16_b256.metal`, `hint8_w8a16_hw.metal` | Use floating activations with int8 weights. The B256 and hardware row-scale paths consume different scale layouts. | [`groups/nax_int8`](../../groups/nax_int8/src/root.zig): `encodeW8A16B256PreRotated`, `encodeW8A16B256RotX`, `encodeW8A16HwPreRotated` |

## Small batches and verification

Use the wrapper's shape checks to distinguish a small-M SIMD product from a tensor tile. The activation quantizer and the product must agree on scale orientation.

[Small batches and verification guide](narrow.md) · hint8_gemv.zig (`src/w8a8/hint8_gemv.zig` on `v1.0.0`) · hint8_decode.zig (`src/w8a8/hint8_decode.zig` on `v1.0.0`)

| Metal source | Responsibility | On `main` |
|---|---|---|
| `hint8_nax_narrow.metal`, `hint8_decode_narrow.metal` | Quantize narrow activations and evaluate int8 tiles, separately or through a fused specialization. | Products: [`groups/dense_int8`](../../groups/dense_int8/src/root.zig), `encodeDenseNarrow` (block scales) and `encodeDenseNarrowRf` (row scales). Quantizers: [`groups/quant`](../../groups/quant/src/root.zig), `encodeQuantSmallMB256Generic`, `encodeQuantSmallMRf`. Tiles of 32 or 128 columns, the three-weight form and the fused form are only on `v1.0.0` |

## Routed and shared experts

Follow a pair from token order into expert order and back. The reduction must apply the routing score once and include the shared contribution once.

[Routed and shared experts guide](hint8-moe.md) · hint8_moe.zig (`src/w8a8/hint8_moe.zig` on `v1.0.0`) · hint8_moe_fused.zig (`src/w8a8/hint8_moe_fused.zig` on `v1.0.0`) · [bf16_moe_decode.zig](../../groups/nax_bf16/src/bf16_moe_decode.zig)

| Kernel source | Responsibility | On `main` |
|---|---|---|
| `hint8_moe.metal`, [`bf16_moe_decode_gemv_core.qkh.hpp`](../../groups/nax_bf16/kernels/bf16_moe_decode_gemv_core.qkh.hpp) | Execute grouped expert projections with int8 or bf16 banks. | [f5a_dispatch.zig](../../groups/nax_int8/src/f5a_dispatch.zig): `encodeMoeCoop`, `encodeMoeGemv` |
| `hint8_moe_fused.metal` | Route tokens, schedule tiles, project gate/up, transform activations, project down and reduce. See [fused MoE modes](modes.md#hint8-expert-pipeline). | [`groups/nax_int8`](../../groups/nax_int8/src/root.zig). Decode and verify: `encodeMoeRotRouterGate` (transposed router matrix) or `encodeMoeRotRouterGateEk` (router matrix as stored), `encodeMoeUnifiedDecodeS1`, `encodeMoeUnifiedDecodeS2`, `encodeMoeUnifiedVerify`, `encodeSwigluRot`, `encodeSumTopkSharedInv`. Prompt: `encodeMoeRouterTopkGatePrefillI8`, `encodeMoeRouteTilesB256`, `encodeMoeCoopStage1DirectB256`, `encodeMoeDenseStage1SwigluQuantB256`, `encodeMoeCoopStage2Det5B256`, `encodeMoeDetI32FinDet5SharedBf16` |

## Packed lookup-table experts

Read the selector width from the format before choosing a decoder. The source directory name covers all three HINT4 formats.

[Packed lookup-table experts guide](hint4-moe.md) · hint4l.zig (`src/hint4l/hint4l.zig` on `v1.0.0`) · moe.zig (`src/hint4l/moe.zig` on `v1.0.0`)

| Metal source | Responsibility | On `main` |
|---|---|---|
| `lut.metal` | Map packed nibbles and group selectors to signed codes. Constant and threadgroup lookup helpers have different address spaces. | [`hint4l_lut_g16.qkh.hpp`](../../groups/nax_int8/kernels/hint4l_lut_g16.qkh.hpp), [`hint4l_lut_g16_pair.qkh.hpp`](../../groups/nax_int8/kernels/hint4l_lut_g16_pair.qkh.hpp) |
| `moe.metal` | Unpack a bank or decode weights during projection. See [HINT4 modes](modes.md#hint4-expert-pipeline) for paired tiles, hot experts and the direct int8 path. | [`groups/nax_int8`](../../groups/nax_int8/src/root.zig). Decode and verify: `encodeMoeUnifiedDecodeS1`, `encodeMoeUnifiedDecodeS2`, `encodeMoeUnifiedVerify`. Small batches with hot experts: `encodeMoeGroupSmallMHybrid`, `encodeHint4lMoeColdS1`, `encodeHint4lMoeColdS2`, `encodeHint4lMoeHotS1`, `encodeHint4lMoeHotS2`. Prompt: `encodeMoeCoopStage1Hint4lB256`, `encodeMoeCoopStage2Det5Hint4lB256` |

## Qwen4 layer operations

Identify the state being updated before choosing between prompt processing, one-token updates and speculative verification.

[Qwen4 layer operations guide](qwen4.md) · hc.zig (`src/qwen4/hc.zig` on `v1.0.0`) · epilogue.zig (`src/qwen4/epilogue.zig` on `v1.0.0`) · gdn_chunk.zig (`src/qwen4/gdn_chunk.zig` on `v1.0.0`) · ple.zig (`src/qwen4/ple.zig` on `v1.0.0`)

| Metal source | Responsibility | On `main` |
|---|---|---|
| `hc.metal` | Mix residual streams and form inputs for the next projection. A deferred write can be consumed at the next site. | [`groups/hc`](../../groups/hc/src/root.zig): `encodeHcL1Unified`, `encodeHcL2Unified`, `encodeHcPrefillDown`, `encodeHcSiluQuantRfPart`, `encodeHcUpMixPrefillFromH` |
| `epilogue.metal` | Combine gates, normalization, rotary or Hadamard transforms and quantization. Verify paths also produce state for subsequent commits. | GDN steps: [`groups/gdn`](../../groups/gdn/src/root.zig), `encodeStepSplit4Decode`, `encodeStepSplit4VerifyLinear`, `encodeStepSplit4VerifyTree`, `encodeOq4eDecodeStep`, `encodeDecodeReplay`. Gates and inputs: `encodeNormGateUnifiedBf16`, `encodeNormGateUnifiedRot`, `encodeNormGateUnifiedQuant`, `encodeRotAndAb`. Attention gates: [`groups/qsa`](../../groups/qsa/src/root.zig), `encodeAttnGateEpilogue`, `encodeAttnGateMulQuantPrefill` |
| `gdn_chunk.metal` | Prepare chunk-local WY factors, propagate state between chunks and produce prompt outputs. | [`groups/gdn`](../../groups/gdn/src/root.zig): `encodeWyPrepV6`, `encodeWyStateOutV6Dv8`, `encodeGdnChunk` |
| `ple.metal` | Gate per-layer embeddings, apply dilated convolution and maintain history across calls. See [Qwen4 modes](modes.md#qwen4-layer-operations). | [`groups/hc`](../../groups/hc/src/root.zig): `encodePleGateNormJoined`, `encodePleDilatedConvAdd`, `encodePleGateNormConvAddV2`, `encodePleCommitBatch` |

## Attention and KV state

Choose by KV representation, causal or tree semantics and whether all keys or only selected blocks are visible to each query.

[Attention and KV state guide](attention.md) · qsa.zig (`src/attention/qsa.zig` on `v1.0.0`) · [nax_attention.zig](../../groups/attn/src/nax_attention.zig) · [lane_attn.zig](../../groups/attn/src/lane_attn.zig) · [qkv_mpp.zig](../../groups/attn/src/qkv_mpp.zig) · int8_attn.zig (`src/dit/int8_attn.zig` on `v1.0.0`)

| Kernel source | Responsibility |
|---|---|
| `qsa.metal`, [`attn_score_hooks.qkh.hpp`](../../groups/attn/kernels/attn_score_hooks.qkh.hpp) | Score pooled keys, select blocks and attend over the selected history. See [QSA modes](modes.md#query-sparse-attention). On `main`: [`groups/qsa`](../../groups/qsa/src/root.zig), `encodeScoreI8`, `encodeScoreDecode`, `encodeSelectAuto`, `encodeKvPrep256`, `encodePrefillNaxI8Paired`, `encodeDecodeParts`, `encodeDecodeMergeGate`. |
| [`attn_dense_nax_core.qkh.hpp`](../../groups/attn/kernels/attn_dense_nax_core.qkh.hpp), [`attn_tiles.qkh.hpp`](../../groups/attn/kernels/attn_tiles.qkh.hpp) | Implement tiled attention and the matrix fragments used by the entry points. |
| [`attn_dense_nax_256q8_core.qkh.hpp`](../../groups/attn/kernels/attn_dense_nax_256q8_core.qkh.hpp) | Bind 256-wide quantized attention entry points to the shared computation. |
| [`attn_lane_bf16_core.qkh.hpp`](../../groups/attn/kernels/attn_lane_bf16_core.qkh.hpp) | Compute lane partials, combine their softmax statistics and handle the tail. |
| [`attn_qkv_mpp_core.qkh.hpp`](../../groups/attn/kernels/attn_qkv_mpp_core.qkh.hpp) | Read packed KV pages for QK and PV matrix operations without expanding the entire cache. |
| `int8_attn_quant.metal`, `int8_attn_vprep.metal`, `int8_attn.metal` | Prepare quantized inputs and values for diffusion-transformer attention, then compute attention. On `main`: [int8_attn.zig](../../groups/attn/src/int8_attn.zig), `encodeInt8Quant`, `encodeInt8Vprep`, `encodeFlashInt8D128`. |

## Gathered expert matmuls

Choose between an indexed source bank and already decoded weights. A sorted input needs a mapping back to its original row order.

[Gathered expert matmuls guide](gather.md) · [gather_qmm.zig](../../groups/gemm_gather/src/gather_qmm.zig) · [decoded_gather.zig](../../groups/gemm_gather/src/decoded_gather.zig)

| Kernel source | Responsibility |
|---|---|
| [`gather_qmm_nax_core.qkh.hpp`](../../groups/gemm_gather/kernels/gather_qmm_nax_core.qkh.hpp) | Scan expert assignments into tiles and multiply quantized expert banks: plain, row-mapped, paired gate/up and staged. |
| [`decoded_gather_core.qkh.hpp`](../../groups/gemm_gather/kernels/decoded_gather_core.qkh.hpp) | Multiply decoded expert weights, including a gate/up variant. |

## Floating-point matmuls

Use these paths when operands are floating point. Accumulation order matters when comparing against an MLX result.

[Floating-point matmuls guide](bf16-gemms.md) · [mlx_gemm.zig](../../groups/gemm_gather/src/mlx_gemm.zig) · [narrow.zig](../../groups/gemm_gather/src/narrow.zig)

| Kernel source | Responsibility |
|---|---|
| [`mlx_gemm_nt_core.qkh.hpp`](../../groups/gemm_gather/kernels/mlx_gemm_nt_core.qkh.hpp) | Implement the MLX-order loop and non-transposed by transposed product. |
| [`narrow_gemm_n32_core.qkh.hpp`](../../groups/gemm_gather/kernels/narrow_gemm_n32_core.qkh.hpp) | Compute a narrow bf16 product with 32 output columns. |

## Conversion and pack preparation

Conversion changes the stored representation. Keep its cost and accuracy measurements separate from inference.

[Conversion and pack preparation guide](pack.md) · [hint8_convert.zig](../../groups/quant/src/hint8_convert.zig) · [retrofit.zig](../../tests/ref/retrofit.zig) · [writer.zig](../../groups/quant/src/pack/writer.zig)

| Kernel source | Responsibility |
|---|---|
| [`hint8_convert_core.qkh.hpp`](../../groups/quant/kernels/hint8_convert_core.qkh.hpp) | Convert expert banks and individual linear layers into HINT8 operands. |

## Shared Metal support

These files support several families.

[Shared Metal support guide](../../README.md#tests) · sources.zig (`src/sources.zig` on `v1.0.0`) · [`tests/mlx_attribution_test.zig`](../../tests/mlx_attribution_test.zig)

| Metal source | Responsibility |
|---|---|
| [`mpp.metal`](../../groups/common/mpp.metal) | Provide tensor-operation definitions. |

## Maintaining this catalog

When adding a source, link it here and add its `.md` page beside it. When adding a specialization, record the family, selector, input layout, output contract and a test that actually reaches the branch. Keep benchmark claims tied to a named workload and configuration. See the [research report](../paper/README.md) for measured results.
