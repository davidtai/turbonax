# Qwen4 model kernels

[Kernel catalog](README.md) · [Layer modes](modes.md#qwen4-layer-operations) · [Example](#worked-example) · [Checks](#how-we-know-it-is-right) · [Entry points](#entry-points)

These kernels serve
Qwen4-35B-A3B with HINT8 weights; their shapes are that model's (for example 4 hyper-connection streams, head dims of
128 and 256).

## What problem it solves

Between its GEMMs, a model runs many small steps: norms, gates, rotations, quantizers and the hyper-connection mixes.
Each step as its own launch reads and writes the activation once more. `src/qwen4/` fuses these steps into the
kernels before and after each GEMM, so that the activation is rotated and quantized where it is made.

## How it works

The module has four parts.

The hyper-connection kernels (`hc.zig`) handle Qwen4's 4-stream residual. At decode and verify width (M 1 to 16),
`hcNormRot` can apply the previous layer's deferred write, takes the RMSNorm of each stream, and writes the rotated
input of the next GEMM. `hcInject2Sig` computes the injection weights as `2 × sigmoid`. `hcSiluRotUpMix` applies SiLU to
the down projection's output, rotates it with H256, runs the HINT8-RF up projection, and mixes the streams. The prefill
forms fuse the H256 rotation and the HINT8 quantizer with the norm (`hcNormQuantPrefill`, block scales) or with SiLU
(`hcSiluQuantRf`, row scales). One form also finishes a deferred `DET_I32=5` MoE Stage 2 inside the next layer's kernel
(`hcNormWriteDownSiluQuantRfPrefillDet5Fused`, see [det-i32.md](../det-i32.md)).

The epilogue kernels (`epilogue.zig`) follow the GDN (gated delta network) and full-attention layers. They apply the
norm and the output gate, then the H256 rotation, so that the output projection's input is ready for a HINT8 GEMV.
Their prefill forms also quantize to HINT8 (`gdnNormGateQuantPrefill`, `attnGateMulQuantPrefill`). Other entry
points cover the GDN decode step and tree verify.

The per-layer embedding kernels (`ple.zig`) fuse the gate-norm and the dilated convolution tail of Qwen4's per-layer
embedding.

The GDN chunk kernels (`gdn_chunk.zig`) compute the GDN prefill in chunks of 64 tokens with the WY representation on
the bf16 matrix units, with a segment-parallel scan when the chunk count is at least 32 and a multiple of 8.

Many of these kernels have opt-in fast variants behind `TNX_*` environment variables. Two of them, `TNX_GDN_NGQ_FAST`
and `TNX_ATTN_EPIQ_FAST`, compute the quantizer scale with a multiply and a fast divide, so their int8 codes can differ
from the HINT8 rule ([integer-math.md](../integer-math.md) section 3).

### Worked example

A four-row verification call falls in the HC decode range. The four HC streams are a separate axis from the four rows. Use a three-row case with distinct stream values to catch swapped axes and check whether the downstream projection requires the prefill quantized outputs.

## Operands and shapes

The table gives the row range and main operands of each kernel group.

| Kernel group | Rows | Main operands |
|---|---|---|
| `hc` decode and verify | 1 to 16 | 4 streams × hidden, bf16 and f32; HINT8-RF up weight |
| `hc` prefill | any | as above, with int8 and f32 scale outputs |
| `epilogue` | 1 to 16 (decode), any (prefill) | GDN or attention output and gate; rotated f32 or bf16, or int8 with block scales |
| `ple` | any | per-layer embedding streams, bf16 |
| `gdn_chunk` | any, chunks of 64 | q, k, v with dk = dv = 128, bf16 |

## Integer math

These kernels quantize inside the producer ([integer-math.md](../integer-math.md) section 6), rotate with the
in-register 256-value transform (section 2), and feed the W8A16 GEMVs (section 9). The deferred `DET_I32=5`
finalization is in [det-i32.md](../det-i32.md).

## How we know it is right

| Test | What it checks |
|---|---|
| `gpu-nax: qwen4/hc: ...` (`src/tests.zig`) | `hcNormRot`, `hcInject2Sig` and `hcSiluRotUpMix` with `gemvHint8PreRotated`, at M 1 and 4, against unfused MLX and `hint8_gemv` (`hc.zig`). |
| `gpu-nax: qwen4/hc: hcUpMixPrefillFromHSmallM 1000 adversarial tie sets ...` (`src/tests.zig`) | 1,000 adversarial bf16-midpoint and near-cancellation sets (32 identical rows × 2,048 cols) on `HC_MODE=6` (`BM=32, BN=32, NSG=4`), asserting bit-exact equality across all 32 rows (`hc.zig`). |
| `gpu-nax: qwen4/ple: ... repeats byte-identically ...` | The fused gate-norm gives the same bf16 bytes over 32 launches at 256 rows and 8 at 8,192 rows (`ple.zig`). |
| `gpu-nax: qwen4/ple: ... matches unfused MLX reference within bound` | Cosine at least 0.9999, largest error at most 5e-2, RMS error at most 5e-3 (`ple.zig`). |
| `epilogue.runParityTests` (not in `src/tests.zig`) | `gdnNormGateQuantPrefill` against a float64 CPU reference (`epilogue.zig`). |
| `gdn_chunk.runParityTests` (not in `src/tests.zig`) | The chunked prefill against the float64 GDN recurrence: cosine at least 0.99999, largest error below 1e-2 (`gdn_chunk.zig`). |

The epilogue and GDN chunk tests are public functions that a consumer can call, but the package's test root does not
call them.

## Entry points

| Function | Location |
|---|---|
| `hcNormRot`, `hcInject2Sig` | [`src/qwen4/hc.zig`](../../src/qwen4/hc.zig) |
| `hcSiluRotUpMix` | [`src/qwen4/hc.zig`](../../src/qwen4/hc.zig) |
| `hcNormQuantDecode`, `hcNormQuantPrefill`, `hcSiluQuantRf` | [`src/qwen4/hc.zig`](../../src/qwen4/hc.zig) |
| `hcNormWriteDownSiluQuantRfPrefillDet5Fused` | [`src/qwen4/hc.zig`](../../src/qwen4/hc.zig) |
| `gdnNormGateRot`, `attnGateMulRot` | [`src/qwen4/epilogue.zig`](../../src/qwen4/epilogue.zig) |
| `gdnNormGateQuantPrefill`, `attnGateMulQuantPrefill` | [`src/qwen4/epilogue.zig`](../../src/qwen4/epilogue.zig) |
| `gdnDecodeSingleDispatch`, `rmsNormRotH256` | [`src/qwen4/epilogue.zig`](../../src/qwen4/epilogue.zig) |
| `pleGateNorm`, `pleDilatedConvAdd` | [`src/qwen4/ple.zig`](../../src/qwen4/ple.zig) |
| `gdnChunkWyPrefill` | [`src/qwen4/gdn_chunk.zig`](../../src/qwen4/gdn_chunk.zig) |
| `gdnDecodeBatchSingleDispatch` | [`src/qwen4/epilogue.zig`](../../src/qwen4/epilogue.zig) |
| `gdnChunkWyPreworkPrefill`, `gdnChunkWyPrefillWithDvSplit` | [`src/qwen4/gdn_chunk.zig`](../../src/qwen4/gdn_chunk.zig) |
| `pleCommitBatch` | [`src/qwen4/ple.zig`](../../src/qwen4/ple.zig) |
