# Attention kernels

[Kernel catalog](README.md) · [QSA modes](modes.md#query-sparse-attention) · [Example](#worked-example) · [Checks](#how-we-know-it-is-right) · [Entry points](#entry-points)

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

The NAX prefill attention (`nax_attention.zig`) is MLX's NAX flash-attention kernel, ported from oMLX (an open-source
MLX project; see [NOTICE](../../NOTICE)), for q/k head dim 192 or 128 and v head dim 128, causal, with an optional
window and learned sinks. A long key range runs as consecutive passes, and each pass gives its f32 row state to the next
pass. The passes give the bits of one dispatch. `attention256Int8` adds head dim 256 with an int8 QK product.

The lane decode attention (`lane_attn.zig`) walks keys in 512-key chunks of 64-key tiles counted from position 0, one
online-softmax update per tile, and merges the chunks in order. A serial step is the one-node window, so a row of a
verify window and the serial step at the same position see the same tiles in the same order and give the same bits.
Tree verify follows each node's own path.

The packed-KV attention (`qkv_mpp.zig`) reads a K/V cache in affine 4 or 8 bits (groups of 32 to 256, head dim 256)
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

| Test (`src/tests.zig`) | What it checks |
|---|---|
| `gpu-nax: qsa: ...` | Score, select, prefill (S 64, kv 2,500) and decode (S 1, 4 and 6) against dense reference math, and the int8 score and prefill by cosine (`src/attention/qsa.zig`). |
| `gpu-nax: nax_attention: ...` (6) | Causal, windowed and sunk prefill against fp32 attention; key-range passes equal one dispatch bit for bit; the int8 Q/K quantizers' codes and scales pinned bit for bit. |
| `gpu-nax: nax_attention_f64: ...` | Against float64, with planted controls. |
| `gpu-nax: lane_attn: ...` (2), `lane_attn_f64` | Every window row equals the one-row step; a tree node equals the step over its own path; against MLX's sdpa and float64. |
| `gpu-nax: qkv_mpp: ...` | Against float64 at kv8 and kv4, t_q 1, 4 and 8, 2 to 11 splits; planted errors fail. |
| `gpu-nax: int8_attn: ...` (6), `int8_attn_f64` | Against sdpa within quantization error (GQA, MHA, ragged lengths), and against float64 over its own codes. |

## Entry points

| Function | Location |
|---|---|
| `qsaScoreFused`, `qsaScoreFusedI8`, `qsaScoreSelectFusedI8` | [`src/attention/qsa.zig`](../../src/attention/qsa.zig) |
| `qsaSelectTopBlocks` | [`src/attention/qsa.zig`](../../src/attention/qsa.zig) |
| `qsaGatherSdpaPrefill`, `qsaGatherSdpaPrefillI8`, `qsaGatherSdpaDecode` | [`src/attention/qsa.zig`](../../src/attention/qsa.zig) |
| `nax_attention.attention`, `.attention256Int8` | [`src/attention/nax_attention.zig`](../../src/attention/nax_attention.zig) |
| `lane_attn.sdpa` | [`src/attention/lane_attn.zig`](../../src/attention/lane_attn.zig) |
| `qkv_mpp.launch` | [`src/attention/qkv_mpp.zig`](../../src/attention/qkv_mpp.zig) |
| `int8_attn.attention`, `.attentionHeads` | [`src/dit/int8_attn.zig`](../../src/dit/int8_attn.zig) |
| `qsaPoolNormRopeQuant`, `qsaTailCommitBatch`, `qsaRingAppendSlots` | [`src/attention/qsa.zig`](../../src/attention/qsa.zig) |
| `qsaGatherSdpaTreePooled`, `qsaKvPoolAppendBatch`, `qsaPoolCommitTailsAndBlocks` | [`src/attention/qsa.zig`](../../src/attention/qsa.zig) |
