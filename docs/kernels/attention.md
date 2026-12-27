# Attention kernels

[Kernel catalog](README.md) · [QSA modes](modes.md#query-sparse-attention) · [Example](#worked-example) · [Checks](#how-we-know-it-is-right) · [Entry points](#entry-points)

> **v1 paths:** paths that start with `src/`, and the tests in them, are v1. They are on tag `v1.0.0`, not on `main`. The [kernel catalog](README.md) lists the kernel groups on `main`.

## What problem it solves

Attention multiplies queries by keys, takes a softmax, and multiplies by values. Five modules run parts of it on the
matrix units, each for a different model or case. Three of them have lossy int8 forms. They are the QSA scoring and
prefill, `attention256Int8` in the NAX prefill attention, and the DiTs' int8 attention. One gives every decode row the
bits of a one-row step, so that a speculative verify step and the serial step agree.

## How it works

Query-sparse attention (QSA, `src/attention/qsa.zig`) serves Qwen4-35B-A3B. For each query row it scores the pooled
key blocks with the sum over 4 index heads of `max(0, q · k)`, in f32 on 16 × 32 × 16 NAX tiles (`qsaScoreFused`).
It selects the top blocks with a radix select in which the smaller block index wins a tie, so the selection is fixed
for fixed scores (`qsaSelectTopBlocks`). Then it runs flash attention over the selected blocks plus the query's own
incomplete block, with the online softmax in f32 (`qsaGatherSdpaPrefill`), or a split-KV form for 1 to 8 query rows
(`qsaGatherSdpaDecode`). Int8 forms exist for the scoring (`qsaScoreFusedI8`) and for the prefill
(`qsaGatherSdpaPrefillI8`, which quantizes q per row, k per token after subtracting its mean, and v per channel).

The NAX prefill attention (`groups/attn/src/nax_attention.zig`) is MLX's NAX flash-attention kernel, ported from oMLX (an open-source
MLX project; see [NOTICE](../../NOTICE)), for q/k head dim 192 or 128 and v head dim 128, causal, with an optional
window and learned sinks. A long key range runs as consecutive passes, and each pass gives its f32 row state to the next
pass. The passes give the bits of one dispatch. `encodeDenseNax256Q8` adds head dim 256 with an int8 QK product.

The lane decode attention (`groups/attn/src/lane_attn.zig`) walks keys in 512-key chunks of 64-key tiles counted from position 0, one
online-softmax update per tile, and merges the chunks in order. A serial step is the one-node window, so a row of a
verify window and the serial step at the same position see the same tiles in the same order and give the same bits.
Tree verify follows each node's own path.

The packed-KV attention (`groups/attn/src/qkv_mpp.zig`) reads a K/V cache in affine 4 or 8 bits (groups of 32 to 256, head dim 256)
for 1 to 8 query rows per kv head. It dequantizes each 32-key page into threadgroup memory, runs QK and PV through
`matmul2d`, and emits (m, l, O) partials for each split, which the caller merges.

The int8 attention of the media DiTs, the diffusion transformers that mlx-serve serves (`src/dit/int8_attn.zig`),
follows SageAttention. Q is int8 per token, K is smoothed by its per-channel mean and quantized per 32-key block, P is
quantized against each block's row maximum, and V is int8 per channel. Both products run on the int8 matrix units. It is
lossy.

### Worked example

For S = 8, the QSA query has 16 heads of width 256. Its index query has four heads of width 128. Check the index scores separately from the value output. A correct ranking alone cannot verify the KV strides or the causal mask.

## Operands and shapes

The table gives the query, key and value operands and the head dimensions of each module.

| Module | Queries | Keys and values | Head dims |
|---|---|---|---|
| `qsa` | [1, 16, S, 256] bf16; index q [1, 4, S, 128] | strided KV views [1, 2, kv, 256] | 256; index 128 |
| `nax_attention` | prefill rows | bf16 | q/k 192 or 128, v 128; 256 with int8 QK |
| `lane_attn` | decode window rows, chain or tree | bf16 cache | the model's |
| `qkv_mpp` | 1 to 8 rows per kv head | affine 4 or 8 bit, groups 32 to 256 | 256 |
| `int8_attn` | DiT tokens | bf16 or f16 in, int8 inside | the model's |

## Integer math

The int8 forms use exact int32 products of per-row or per-block int8 codes ([integer-math.md](../integer-math.md)
sections 1 and 10). `lane_attn` and `nax_attention` keep a fixed order of tiles and passes, so their bits do not
depend on the number of rows or passes (section 10).

## How we know it is right

| Test | What it checks |
|---|---|
| `gpu-nax: qsa: ...` (`src/tests.zig`) | Score, select, prefill (S 64, kv 2,500) and decode (S 1, 4 and 6) against dense reference math, and the int8 score and prefill by cosine (`src/attention/qsa.zig`). |
| `zig build gpu-pkg-a-attn-parity` (`tests/gpu_pkg_a_attn_gate.zig`) | Bit-exact 0-ULP parity of `nax_attention`, `lane_attn`, and `qkv_mpp` against the frozen v1 reference kernels, plus host contract tests (`zig build test`). |
| `gpu-nax: int8_attn: ...` (6), `int8_attn_f64` (`src/tests.zig`) | Against sdpa within quantization error (GQA, MHA, ragged lengths), and against float64 over its own codes. |

## Entry points

| Function | Location |
|---|---|
| `qsaScoreFused`, `qsaScoreFusedI8`, `qsaScoreSelectFusedI8` | `src/attention/qsa.zig` |
| `qsaSelectTopBlocks` | `src/attention/qsa.zig` |
| `qsaGatherSdpaPrefill`, `qsaGatherSdpaPrefillI8`, `qsaGatherSdpaDecode` | `src/attention/qsa.zig` |
| `nax_attention.encodeDenseNax`, `.encodeDenseNax256Q8` | [`groups/attn/src/nax_attention.zig`](../../groups/attn/src/nax_attention.zig) |
| `lane_attn.encodeLanePartial`, `.encodeLaneTail`, `.encodeLaneMerge` | [`groups/attn/src/lane_attn.zig`](../../groups/attn/src/lane_attn.zig) |
| `qkv_mpp.encodeQkvMpp` | [`groups/attn/src/qkv_mpp.zig`](../../groups/attn/src/qkv_mpp.zig) |
| `int8_attn.attention`, `.attentionHeads` | `src/dit/int8_attn.zig` |
| `qsaPoolNormRopeQuant`, `qsaTailCommitBatch`, `qsaRingAppendSlots` | `src/attention/qsa.zig` |
| `qsaGatherSdpaTreePooled`, `qsaKvPoolAppendBatch`, `qsaPoolCommitTailsAndBlocks` | `src/attention/qsa.zig` |
