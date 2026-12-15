# HINT8 and HINT4 on Apple M5 Ultra

**Weight storage, integer arithmetic and serving performance on Inkling 2 Mini and Qwen4-35B-A3B**

David Tai and collaborators at OpensourceWTF · Updated December 13, 2026

[Documentation](../README.md) · [Kernel catalog](../kernels/README.md) · [Summary](#summary) · [Formats](#4-the-formats) · [Inkling 2 Mini](#5-results-on-inkling-2-mini) · [Qwen4](#6-results-on-qwen4-35b-a3b) · [Limitations](#7-what-is-still-open) · [Terms](#terms) · [References](#references)

## Summary

An 8192³ matrix multiplication on M5 Ultra ran at 236.0 TOP/s with int8 operands and 128.9 TFLOP/s with
bf16 operands. That 1.83× ratio measures the multiply itself. Serving a model also requires reading weights,
preparing activations, choosing experts and maintaining attention and recurrent state. The cost of each step
depends on how many rows share the same weights.

We studied two ways to exploit this hardware. **HINT8** rotates inputs and weights into a common basis and
represents them with signed 8-bit codes. **HINT4M, HINT4L and HINT4XL** store 4-bit indices and group selectors.
Their lookup tables recover signed 8-bit values that the same integer matrix units can multiply.

| Question | Observation | Scope |
|---|---|---|
| Did faster matrix multiplication translate into faster inference? | Inkling 2 Mini at 16K went from 7,370 to 13,920 prompt tokens/s. Greedy decode went from 244.2 to 235.8 tokens/s. | Two complete serving stacks with different builds, machines and draft precision. |
| How much storage did the smaller experts save? | Qwen4 trunk and experts occupied 36.115 GB with HINT8 and 21.015 GB with HINT4L experts. The full shard totals were 78.842 and 63.365 GB. | Both packs stored the same 40.961 GB BF16 n-gram table. |
| What happened to output distributions? | Mean Qwen4 KL divergence against the same BF16 reference was 0.02463 for HINT8 and 0.03984 for the HINT4L pack. | A December 8 teacher-forced evaluation. No equivalent HINT4M or HINT4XL result is available here. |
| How did the later Qwen4 server scale? | At 64 concurrent requests, the default FP32 recurrent-state configuration delivered 1,846.0 aggregate output tokens/s. The optional BF16 state configuration delivered 2,038.7. | A later HINT4L serving sweep with DFlash2 and a 512-token workload. It did not compare weight formats. |

The original measurement campaign ran November 28 through December 9. Sections 5 and 6 preserve its
controls and raw tables. Section 6 also reports subsequent serving results from the linked engineering records.
The original experiment timestamps are UTC. The appendices retain historical revision names and pack IDs
so that the measurements can be traced to their builds. This revision reports existing runs.

For implementation details, see the [format specifications](../README.md#the-formats),
[kernel catalog](../kernels/README.md) and [mode reference](../kernels/modes.md).

## 1. Why int8 gained less than its peak rate before 2026

Int8 halves the bytes of a 16-bit weight, and most accelerators list int8 at twice their fp16 rate. Earlier work found
six problems that cost int8 accuracy or speed. They are activation outliers (P1), one coarse scale per tensor (P2),
conversion steps (P3), repeated activation quantization (P4), memory-bound decode (P5), and fp8, which other vendors'
hardware runs at the int8 rate with less accuracy loss (P6). Table 1 lists HINT8's answer to each (Appendix A).

<details>
<summary>Table 1: the earlier problems and what HINT8 does about each</summary>

Table 1. The earlier problems, what HINT8 does about each, and the evidence now.

| ID | Problem | What HINT8 does | Evidence now |
|---|---|---|---|
| P1 | A few activation channels hold values up to 20 times the others [Dettmers2022]. | Rotates both operands (D.1). | Weight statistics; a synthetic test |
| P2 | One scale per tensor lets outliers crush other values [Xiao2023]. | An f32 scale per row or 256-value block (D.2). | Weight statistics |
| P3 | Quantize and dequantize steps often cost more than int8 saves [Dettmers2022; Lin2025]. | Symmetric codes and exact int32 sums (D.3). | Code; oracle tests |
| P4 | Each projection quantizes its input again [Yao2022]. | One quantization per input (D.4). | Code; cost not measured |
| P5 | Decode reads each weight for few rows, so bytes set its speed [Lin2025]. | 4-bit HINT4L codes (section 4). | 4.375 against 8.125 bits per weight |
| P6 | Vendors list fp8 at the int8 rate (Table B2), and fp8 loses less accuracy [Micikevicius2022]. | Nothing; M5 gives fp8 no rate gain. | Table 2 |

</details>

## 2. Earlier attempts, and what the M5 matrix units change

Published fixes for these problems gained less than twice the fp16 rate. W8A8 (8-bit weights and activations) gains were
up to 1.56 times FP16 on an NVIDIA A100 [Xiao2023], and 1.32 to 1.47 times on an H100 [NVIDIA-TRTLLM-Quant].

Apple publishes no per-format rate for the M5 GPU's matrix units (NAX in MLX), so we measured them. At the compute
ceiling, int8 reached 260.2 TOP/s against 130.6 TFLOP/s for bf16 and for fp8, and fp4 reached 108.3. In the 8192³ GEMM,
fp4 reached 113.7, above its own ceiling test (Table 2).

<details>
<summary>Table 2: the M5 matmul rates</summary>

Table 2. `matmul2d` rates on one M5 Ultra, measured by us, 2026-11-28/29, median of 11 runs [TNX-README]. TOP/s for
int8 and TFLOP/s for the others. The int8 GEMM writes raw int32 sums, with no scales and no activation quantization.
The fp4 ceiling is not an upper bound, because the fp4 GEMM exceeds it (Appendix C).

| Operands | Compute ceiling | GEMM 8192³ |
|---|---:|---:|
| bf16 × bf16 | 130.6 | 128.9 |
| int8 × int8 | 260.2 | 236.0 |
| fp8 e4m3 × e4m3 | 130.6 | 128.8 |
| fp4 × fp4 | 108.3 | 113.7 |

</details>

In these two microbenchmarks, neither fp8 nor fp4 outperformed bf16. The int8 result is most relevant
when many rows share a weight tile. During decode, even a large request batch can leave individual experts
with only a few rows. The relevant quantity for a routed projection is the distribution of rows per expert.

## 3. The idea: rotate, then quantize each row or block once

For one activation row x and weight row w, apply the same orthogonal transform R along their shared feature
axis. In real arithmetic, (xR)(wR)ᵀ = xwᵀ. We multiply each column by a fixed sign and apply a normalized
Walsh–Hadamard transform to consecutive blocks, typically 256 elements each. This spreads a large coordinate
across its block before rounding. The rotation preserves the dot product in exact arithmetic. Quantization
and finite-precision transforms introduce error.

The packer transforms weights offline. At inference, projections that share an input can reuse its transformed
activation when their rotation, scale layout and precision agree. A small-batch kernel can keep the activation
in floating point. An int8 kernel instead quantizes it and computes integer partials. For block scales, each
partial uses that block's scale product before it joins the floating accumulator. Exact integer partials alone
do not guarantee identical logits across different fold orders, activation dtypes or draft policies.

This design operates within each projection. QuaRot rotates across layers [Ashkboos2024], SmoothQuant
transfers range between activations and weights [Xiao2023], and LLM.int8() isolates outlier features on a
higher-precision path [Dettmers2022]. Appendix D documents the transform, its implementation costs and
the limits of the exactness tests.

## 4. The formats

Within a block, HINT4 uses a selector to choose one codebook row for a group of adjacent weights. Each
weight's nibble then picks one of 16 signed values from that row. The decoded values share the block's
floating scale. This lets a kernel unpack weights into integer tiles without multiplying by a separate floating
scale for each small group.

| Format | Layout ID | Selector | Bytes per 256 weights | Bits per weight |
|---|---|---|---:|---:|
| HINT8 | `I8-H256-B256F` | None | 256 codes + 4 scale = 260 | 8.125 |
| HINT4M | `L4G32-H256-B256F` | 4 bits per 32 weights | 128 codes + 4 selectors + 4 scale = 136 | 4.250 |
| HINT4L | `L4G16-H256-B256F` | 4 bits per 16 weights | 128 codes + 8 selectors + 4 scale = 140 | 4.375 |
| HINT4XL | `L4G16M8-H256-B256F` | 8 bits per 16 weights | 128 codes + 16 selectors + 4 scale = 148 | 4.625 |

The table counts tensor payloads for complete 256-weight blocks with f32 scales. It excludes alignment,
shared lookup tables, unconverted tensors, runtime copies and KV state. HINT4M and HINT4L select among
16 rows. HINT4XL has 256 rows. These are storage choices. Ranking their quality requires scoring all three
with the same calibration and reference.

**HINT8-RF** is the row-scaled HINT8 layout used in the Inkling study. One f32 scale covers a row of K
weights, so its payload costs 8 + 32/K bits per weight. Its rotation width can differ from the scale width.
The Inkling pack uses H256 and H64, including H64 on expert down projections. The reported 6.5 bits per
weight is an average for a mixed pack.

Throughout the paper, **HINT4** names the family. A Qwen4 result labeled **HINT4L** identifies the
routed expert format. The trunk uses HINT8. Suffixes such as GPTQ-RP identify pack recipes. They are
not additional HINT4 formats. The [HINT4 specification](../formats/hint4.md#names) maps legacy IDs to
these names. The [HINT8 specification](../formats/hint8.md) defines the scales and rounding.

## 5. Results on Inkling 2 Mini

We asked whether a row-scaled HINT8 pack keeps a released mixture-of-experts (MoE) model's quality and speeds it up.

### 5.1 The model and the stacks

Inkling 2 Mini, from Thinking Machines, has 24 layers and 26.39 B weights. Its loop core, layers 6 to 17, runs three
times, so a token makes 48 layer visits. It ships a BF16 trunk and routed experts in NVFP4 and MXFP8, 4-bit and 8-bit
floats with block scales. Our pack converts those experts to int8 (the retrofit).

The HINT8 stack, labelled HINT8 · 6.5bpw, runs on mlx-serve, the MLX inference server we use. It serves a `hint8-rf`
pack, converted once offline and stored on disk, on the int8 preset of our `inkling2_hint8` plugin. The plugin lives in
CommunityServe, a repository of outside mlx-serve plugins, and calls TurboNAX, our int8 kernel library. The pack holds
the trunk, the LM head and 11 of the 24 expert layers in HINT8-RF. The loop core and layer 19 keep NVFP4, and the plugin
adds an int8 loop-core copy at load for long prompts (Appendix E). The preset also runs an unrotated int8 Q·Kᵀ in prompt
attention, among other changes (Appendix F). Its 6.5 bpw counts the stored pack. As served, its weights take 33.71 GB
(about 10.2 bpw), against 19.53 GB for the release. Results for this stack are not results for the HINT8 format alone.

<details>
<summary>Table 3: the Inkling stacks</summary>

Table 3. The Inkling stacks. Bits per weight (bpw) is 8 times the stored bytes, scales included, over 26.39 B weights.
Served weights exclude the drafter. The HINT8 stack's 33.71 GB includes the plugin's 12.28 GB estimate for its int8
loop-core copy (Appendix F).

| Label | Server | bpw | Served weights (GB) | Drafter |
|---|---|---:|---:|---|
| Release, builtin c959f2c9 | Our build c959f2c9 | 5.92 | 19.53 | DFlash2, 8-bit |
| Release, stock 2d08bf86 | Stock 2d08bf86, thinking off by default (its runs still reasoned, Appendix J.1) | 5.92 | 19.53 | Bundled MTP head, BF16 |
| Release, stock 3834a064 (+ logits-dump commit) | Stock 3834a064 with commit 8aab5325 | 5.92 | 19.53 | None (KLD only) |
| HINT8 · 6.5bpw | Stock 3834a064 with our plugin | 6.50 | 33.71 | DFlash2, 4-bit |

</details>

### 5.2 Decode with one stream, 1K to 1M

The closest baseline is the release on our build c959f2c9 of mlx-serve, served by its own Inkling code (the builtin
runner). It starts from the same checkpoint and uses the same DFlash2 drafter model, a published 5-layer drafter. It
differs from the HINT8 stack in the following ways. Its drafter runs at 8 bits, against 4 bits fed by an int8 LM head in
the HINT8 stack. It reads a stored round policy (its round ladder), where stock mlx-serve times rounds at each boot
(Appendix I). It ran on an older server build without the plugin's long-context attention changes, and on the first of
two Apple M5 Ultra 512 GB machines (box 1 and box 2).

A decode step verifies at most 8 rows, 7 drafts and the current token. There the trunk reads int8 weights without int8 ×
int8 products (Table F1), so the int8 rate does not help decode. The int8 trunk and head save 1.11 GB, but seven widened
expert layers add 3.14 GB (Appendix F), and we have not measured the net bytes read per token. On the baseline's server
build, but on box 2, an earlier HINT8 build's rounds were 0.6% to 4.2% shorter up to 256K, and 2.3% and 8.9% longer at
512K and 1M (Appendix J.5). Most long-context gain therefore comes from the newer server build and attention changes.

Decode rate depends on the text, so Table 4 also compares time per round, one draft-and-verify cycle. The HINT8 stack's
rounds were shorter at every size. Its decode rate was 8.0% to 33.5% higher at 8 of the 11 sizes, and 5.4%, 13.4% and
3.4% lower at 2K, 4K and 16K, where it accepted fewer drafts (Appendix J.2). In the final sweep, the 4 greedy runs at
each size gave one text, and an earlier build did not repeat (Appendix K).

Table 4. Greedy decode, mean of 4 runs, measured by us: the HINT8 stack on box 2 on 2026-12-08, and the release on
builtin c959f2c9 on box 1 on 2026-12-05/06 (Appendix J). Round-time change uses ms per round (Appendix J.5).

| Prompt tokens | Builtin (tok/s) | HINT8 (tok/s) | Decode change | Round-time change |
|---|---:|---:|---:|---:|
| 1K | 225.2 | 245.5 | +9.0% | −3.7% |
| 4K | 264.9 | 229.4 | −13.4% | −3.1% |
| 16K | 244.2 | 235.8 | −3.4% | −3.6% |
| 512K | 114.8 | 153.3 | +33.5% | −10.8% |
| 1M | 76.18 | 84.84 | +11.4% | −17.9% |

### 5.3 Throughput with 2 to 8 streams

On box 1 on 2026-12-08, the HINT8 stack served 2, 4 and 8 concurrent streams. Each stream sent a different 21K to
23K-token prompt for 2,048 greedy tokens. While all streams decoded, the stack gave 231.6, 311.2 and 415.4 tok/s (Table
5). These prompts and the cap differ from the sweep's, so the values do not compare with Table 4. Our records hold no
1-stream run and no comparison run of this test (Appendix L).

<details>
<summary>Table 5: aggregate output with 2 to 8 streams</summary>

Table 5. Aggregate output of the HINT8 stack, one run per row, measured by us on box 1 on 2026-12-08. The whole span
runs from the first stream's first token to the last stream's last token.

| Streams | While all streams decode (tok/s) | Whole span (tok/s) | Aggregate prefill (tok/s) | Worst TTFT (s) |
|---:|---:|---:|---:|---:|
| 2 | 231.6 | 184.9 | 6,428 | 7.02 |
| 4 | 311.2 | 209.4 | 5,344 | 16.75 |
| 8 | 415.4 | 244.7 | 5,295 | 33.17 |

</details>

### 5.4 Prefill and memory, 1K to 1M

The HINT8 stack's prefill was 1.23 to 1.90 times the builtin release's, highest from 2K to 16K (Table 6). The two
stacks ran on different server builds and on different machines, and we have not split this gain between int8 and the
other changes (section 7).

<details>
<summary>Table 6: prefill and peak memory</summary>

Table 6. Prefill (server timer) and peak memory, greedy, mean of 4 runs, "Release, builtin c959f2c9 / HINT8 · 6.5bpw",
measured by us as in Table 4.

| Prompt tokens | Prefill (tok/s) | Prefill ratio | Peak memory (GB) |
|---|---:|---:|---:|
| 1K | 4,830 / 7,695 | 1.59 | 24.8 / 37.4 |
| 16K | 7,370 / 13,920 | 1.89 | 33.0 / 42.0 |
| 1M | 1,443 / 1,780 | 1.23 | 65.4 / 76.5 |

</details>

The HINT8 stack's peak memory was 9.0 to 13.3 GB higher, although its served weights are 14.2 GB larger (Table 3).
Either the rest of its memory was 0.9 to 5.2 GB smaller, or the plugin's 12.28 GB estimate for the loop-core copy is
high. We have not traced which.

### 5.5 Quality: KLD and code benchmarks

Table 7 scores each stack against the BF16 reference. That is the release checkpoint, with its BF16 trunk and its
experts as shipped in NVFP4 and MXFP8, run by our build c959f2c9 of the builtin runner. Inkling 2 Mini has no all-16-bit
checkpoint. The nearest 8-bit row is AFF8, the affine 8-bit trunk, embedding and head of that same build. AFF8 computes
in bf16 and leaves the experts as shipped, so it differs from the HINT8 stack in more than the trunk format.

The HINT8 stack's KLD was 0.003198 ± 0.000024, against 0.002636 ± 0.000027 for AFF8, or 1.21 times (Table 7).

<details>
<summary>Table 7: Inkling KLD</summary>

Table 7. KLD against the BF16 reference, measured by us on box 2 with our port of llama.cpp's `--kl-divergence`, over
155,610 positions of wiki.test.raw, AFF8 on 2026-12-05 and the others on 2026-12-08 (Appendix G). Reference perplexity
(PPL) 5.574. PPL change is the PPL ratio less 1.

| Stack | Mean KLD ± SE | Same top token | PPL change |
|---|---:|---:|---:|
| AFF8, build c959f2c9 | 0.002636 ± 0.000027 | 97.96% | +0.0267% |
| HINT8 · 6.5bpw, stock 3834a064 (+ logits-dump commit) | 0.003198 ± 0.000024 | 97.67% | +0.0535% |
| Release, stock 3834a064 (+ logits-dump commit) | 0.002205 ± 0.000027 | 98.13% | +0.0221% |

</details>

The plugin gave the same KLD in every printed digit on build c959f2c9 (plugin 9396e900) and on stock 3834a064 (plugin
ccd23a9f). The release itself scored 0.002205 on the newer stock build. The drift is therefore in the builtin runner,
not in HINT8's score, and a runner change alone moved KLD by about AFF8's amount. We did not score the exact preset, the
plugin with its int8 paths off. In Table D2, the row-scale form's weight error is higher than AFF8's affine-8, 0.00835
against 0.00557, and we have not linked that to the KLD gap.

Each KLD prompt ran as one 8,192-row prompt step on the int8 loop-core copy, so the KLD scores no decode step. In
decode, the routed experts read NVFP4 at 37 of the 48 layer visits, the loop core's 36 and layer 19's one, while the
trunk reads int8 at all 48. EvalPlus, a code benchmark, ran once per stack on an earlier HINT8 build, which passed 152
of 164 HumanEval problems against the builtin release's 156 (Table 8). Most failures in every stack were empty replies,
and AFF8 alone flipped 12 HumanEval problems for a net change of 2.

<details>
<summary>Table 8: EvalPlus results</summary>

Table 8. Problems passed (pass@1), measured by us on box 2, 2026-12-05 to 2026-12-07, EvalPlus 0.3.1, greedy, one run
each.

| Stack | HumanEval | HumanEval+ | MBPP | MBPP+ |
|---|---:|---:|---:|---:|
| Release, builtin c959f2c9 | 156/164 | 152/164 | 352/378 | 288/378 |
| AFF8 | 154/164 | 150/164 | 351/378 | 289/378 |
| HINT8, plugin 9396e900 | 152/164 | 149/164 | 349/378 | 286/378 |

Most HumanEval failures were replies with no answer text, 11 of HINT8's 12 and all 8 of the release's. On HumanEval,
AFF8 lost 7 problems and gained 5. One run therefore cannot show whether a gap of 1 to 4 problems is a quality loss.
The earlier HINT8 build's decode text differs from the final build's.

</details>

## 6. Results on Qwen4-35B-A3B

### 6.1 Storage and quality

The December 8 comparison used two packs derived from the BF16 checkpoint. Both retain the same
40.961 GB BF16 n-gram table. The HINT4L pack uses GPTQ for the routed experts and HINT8 for the trunk.
Appendix M.1 breaks down the remaining tensors.

**Table 9.** Storage in decimal GB and teacher-forced quality against the BF16 plugin reference.
The quality rows are the D2 arms of Table M2. The harness scored 294,876 positions in 36 WikiText-2
windows of 8,192 tokens. Uncertainty is the standard error across windows.

| Pack | Trunk and experts | All shards | Mean KLD ± SE | Same top token | PPL change |
|---|---:|---:|---:|---:|---:|
| HINT8 | 36.115 | 78.842 | 0.024627 ± 0.000593 | 93.703% | −0.0828% |
| HINT4L experts, HINT8 trunk | 21.015 | 63.365 | 0.039835 ± 0.000891 | 92.110% | −0.0127% |

The trunk-and-expert payload shrank by 15.100 GB, or 41.8%. Across all shards the reduction was 15.477 GB,
or 19.6%. The fixed n-gram table accounts for much of that difference in percentages. The MTP heads also
differ in size. These totals describe stored tensors. Peak serving memory additionally depends on cache
capacity, temporary activations, resident copies and the drafter.

The HINT4L pack had 0.015208 higher mean KLD and 1.593 percentage points lower top-token agreement.
Those are differences between complete packs. They do not isolate the effect of selector width, calibration
or rounding. The small negative perplexity changes do not establish a quality improvement. A distribution can
assign slightly more probability to the observed tokens while moving farther from the reference distribution.

The BF16 reference repeated byte for byte on all 36 windows. The harness did not require the same check
for every pack arm. This study does not measure speculative acceptance, generated-code accuracy or the
quality of the later serving builds. Use paired windows with identical reference logits for a new comparison.
Changing reference precision starts a separate series. Do not subtract a BF16-to-FP32 discrepancy from a
pack's KL score.

### 6.2 Single-request performance

The original December 9 sweep used CommunityServe `dbfae7dc`, TurboNAX `02655a3e` and DFlash2.
At 16K, greedy generation averaged 19,400 prompt tokens/s and 281.9 decode tokens/s. Card sampling gave
19,390 and 236.1 respectively. Both peaked at 90.6 GB including the n-gram table. The four greedy trials
produced two texts. Appendix M.3 preserves that sweep and its limitations.

Later serving work used a three-prompt 16K test on an 80-core M5 Ultra. The following comparisons come
from [CommunityServe #117](https://github.com/CommunityServe/plugins/pull/117) and
[TurboNAX #19](https://github.com/davidtai/turbonax/pull/19). The bundle changed hyper-connection
parallelism, command-buffer limits, the small-M Q2 head and packed attention selection.

**Table 9a.** Single-request decode tokens/s. Differences use the displayed rates.

| 16K prompt | Control | Updated | Difference |
|---|---:|---:|---:|
| p01 | 260.3 | 271.3 | +11.0 |
| p14 | 219.3 | 231.5 | +12.2 |
| p21 | 290.2 | 295.2 | +5.0 |
| Unweighted mean | 256.6 | 266.0 | +9.4 |

The mean gain was 3.7%. The spread between prompts was larger than the improvement on any one prompt.
The report records matching greedy output for p01 (hash prefix `735a45b71bf7ddc2`). The bundle does
not identify a separate effect for each switch. Comparing this mean to the earlier 281.9 tokens/s would mix
different prompt sets and builds.

### 6.3 Concurrent requests and wall time

[CommunityServe #116](https://github.com/CommunityServe/plugins/pull/116) reports a separate 512-token
concurrency sweep on an 80-core M5 Ultra with 512 GB of memory, using the HINT4L pack identified as
`HINT4L-GPTQ-RP-T8G`, DFlash2 and [TurboNAX #18](https://github.com/davidtai/turbonax/pull/18).
This serving record is distinct from the December 8 quality arms. B is concurrent requests. The FP32 and
BF16 columns refer to GDN recurrent state precision. Both columns use HINT4L expert weights.

**Table 9b.** Aggregate output tokens per second over wall time. A dash means no result was reported
for that combination. The rates include startup of the requests and are distinct from steady decode.

| B | FP32 state, default | BF16 state, opt-in |
|---:|---:|---:|
| 1 | 273.6 | — |
| 16 | 958.1 | — |
| 32 | 1,424.9 | — |
| 64 | 1,846.0 | 2,038.7 |
| 128 | 2,027.7 | 2,393.8 |
| 256 | — | 2,848.6 |

At B=256 the run generated 131,072 tokens in 46.01 seconds with a verification width of two.
The reported 95th-percentile time to first token was 2.35 seconds. Steady decode reached 3,098 tokens/s.
The 2,848.6 tokens/s figure includes more of the request lifetime and is the appropriate one for batch
completion. The 256-request row has no matched FP32-state result in this record.

At B=64 the same report gives a time-to-first-token change from 7.45 to 0.456 seconds with grouped
prefill. It does not specify the percentile for that comparison. Treat it as a reported latency observation,
separate from the B=256 percentile. The release combined batching, expert scheduling and wider dispatch
limits. Repeatability within each state precision does not prove identical outputs between precisions.

### 6.4 A matched kernel change

A smaller experiment helps separate a kernel change from a format change.
[TurboNAX #13](https://github.com/davidtai/turbonax/pull/13) combined the shared expert's down projection
with the routed DET5 result while retaining the BF16 rounding point. The comparison held HINT4L weights
fixed. Mean greedy prefill across three prompts moved from 19,361 to 19,478 tokens/s and decode from
265.28 to 266.58 tokens/s.

**Table 9c.** Elapsed seconds from first client submission to final completion for 16 lanes.
The two follow-up pairs used the same cooldown and reversed execution order.

| Comparison | Control | Fused | Time saved |
|---|---:|---:|---:|
| Initial | 27.205 | 27.077 | 128 ms |
| Follow-up 1 | 27.20731 | 27.01709 | 190 ms |
| Follow-up 2 | 27.16072 | 27.04467 | 116 ms |

The follow-up runs had matching ordered outputs and 7,552 active decode tokens. Their mean saving was
153 ms, about 0.56% of control wall time. Two pairs give limited evidence about run-to-run variation.
The public PR reports the rounded savings. The extra digits above come from the paired timing records.
This workload differs from Table 9b. Its wall times cannot be reconstructed from the 512-token sweep.

### 6.5 What changed in the implementation

Batched prefill lets a server process multiple prompts together. During decode, sorting by expert can let
several rows reuse a weight tile. A wide batch does not guarantee that any one expert receives enough
rows to fill a tile. In a top-8 layer with 256 experts, 16 tokens generate 128 assignments. Even if every
assignment hits a different expert, half the experts receive no work. Measure the histogram before choosing
the projection kernel.

The newer [direct int8 path](../kernels/modes.md#following-one-direct-int8-call) decodes HINT4L weights
inside the projections. It still materializes activated bf16 rows before rotation and quantization. It was
an opt-in path in the [recorded preset](https://github.com/CommunityServe/plugins/blob/50a49b30d87da055e436ea8ce766fd8acd005ed8/plugins/qwen4_hint8/qwen4_hint4l.env).
The table above cannot be attributed to this path. The subsequent [MODE 18 repair](https://github.com/davidtai/turbonax/pull/20)
fixed a compilation failure. It supplied no new serving measurement.

## 7. What is still open

The strongest evidence here concerns storage, measured kernel rates and specific serving configurations.
A controlled ranking of HINT4M, HINT4L and HINT4XL still needs a shared model, calibration corpus,
reference, sampling policy, memory configuration and serving build. Compare client completion time as well
as steady decode. Report the number of output tokens and accepted drafts per round. A different output
length or acceptance rate can change elapsed time even if each kernel takes the same time.

Table 10 summarizes the remaining gaps in the original model comparisons. The newer Qwen4 serving runs
add concurrency data but do not supply a matched HINT8 versus HINT4L quality-and-speed study.

<details>
<summary>Table 10: the main gaps and what closes each</summary>

Table 10. The main gaps.

| Gap | What closes it |
|---|---|
| The KLD skips decode, and EvalPlus ran once on an earlier build. | A KLD through verify steps; EvalPlus on the final build, several seeds. |
| The gains are not split between int8 and other changes, and the comparisons cross drafters, server builds and machines. | Both stacks on one build, machine and drafter; A/Bs of each int8 path. |
| The exact preset, the control on the same server build, has no KLD and no concurrency run in our records. | Both, with records kept. |
| The release on a newer build differs from our reference by KLD 0.0022. | A KLD of each runner change. |
| The HINT4L serving sweep lacks a matched HINT8 run. | Run both packs under the same serving protocol. |
| Only two models have results. | Runs on more models. |

</details>

<details>
<summary>Smaller gaps</summary>

Table 10a. Smaller gaps and what closes each.

| Gap | What closes it |
|---|---|
| Either the HINT8 stack's other memory is 0.9 to 5.2 GB smaller than the release's, or the loop-core estimate is high; not traced. | A breakdown of both servers' memory by component. |
| The concurrency test ran once per stream count. | Repeated runs, and a test with fixed output lengths. |
| The retrofit's weight error is not measured. | A CPU comparison of the int8 weights with the decoded NVFP4 and MXFP8 weights. |
| The cost of rotation and activation quantization in real prefill runs is not measured. | A profile of a real prefill run. |
| The net bytes read per decode token are not measured. | A per-token byte count of both stacks. |
| The RF expert GEMMs and the H64 down conversion are not checked against the oracle; the gate_up conversion is (Appendix D.3). | An oracle test of those kernels. |
| The Qwen4 KLD arms are not checked for a byte repeat by our harness. | A repeat record for each arm. |
| The Qwen4 HINT4L sweep ran on a build before the final one, and at 16K it gave two greedy texts in four runs (Table M4). | A sweep and a repeat check on the final Qwen4 build. |
| No Qwen4 A/B compares HINT4L speed with HINT8 speed. | An A/B of the two packs on one build. |
| HINT8's Qwen4 PPL is 1.8 per-window SEs below the reference's (Table M2, the DET_I32=2 row that Table 9 uses), unexplained. | A trace of the Qwen4 KLD's source. |

</details>

## Terms

| Term | Meaning |
|---|---|
| AFF8 | mlx-serve's affine 8-bit Inkling trunk, embedding and head, group 64, computed in bf16 (W8A16). |
| Arm | One configuration in a comparison, for example one pack in a Qwen4 KLD pair (Table M2). |
| Atomic add | An add to one memory location that many GPU threads can apply without a lock, in no fixed order. |
| B256F, RF | One f32 scale per 256-value block along K; one f32 scale per row. |
| BF16 reference (Inkling) | The release checkpoint, with its BF16 trunk and its experts as shipped in NVFP4 and MXFP8, run by our build c959f2c9 of mlx-serve's builtin Inkling runner. Inkling 2 Mini has no all-16-bit checkpoint. |
| Builtin runner | mlx-serve's own Inkling code, which serves the release and AFF8 without a plugin. |
| Bits per weight (bpw) | 8 times the stored bytes, scales included, over the logical weights. |
| Box 1, box 2 | The two Apple M5 Ultra 512 GB machines (macOS 27.2.1) that ran our tests. |
| Card, greedy | Sampling with the model card's settings; always picking the top token. |
| CommunityServe | A repository of outside plugins for mlx-serve, which holds our `inkling2_hint8` and `qwen4_hint8` plugins. |
| Decode, prefill | Making one new token per step; the prompt pass, where many rows share each weight. |
| DFlash2 | A drafter design. The Inkling drafter is the 5-layer DFlash2 published by incoai, which proposes up to 7 tokens per round; the Qwen4 packs ship their own DFlash2 drafter. |
| Drafter | A small model that proposes draft tokens, which the main model then checks in one verify step. |
| Exact preset | The `inkling2_hint8` plugin with its int8 paths off. It serves the release pack unchanged, with its BF16 trunk and its experts as shipped. |
| Final build | Plugin `inkling2_hint8` ccd23a9f with TurboNAX 48f8e17b on stock mlx-serve 3834a064. It served the HINT8 sweep and concurrency results, and with logits-dump commit 8aab5325 added, the HINT8 KLD. |
| GEMM | A matrix-matrix multiply. |
| GPTQ, YAQA | Rounding methods that feed each weight's rounding error forward through a Hessian; YAQA adds an output-side factor. |
| h | The rotation block size: the Walsh-Hadamard transform runs on blocks of h values along K. |
| HINT4 | Our 4-bit weight format family: 4-bit codes that a table decodes to int8 values in HINT8's units (section 4). Its members are HINT4M, HINT4L and HINT4XL. |
| HINT4M | Four selector bits per 32 weights, 16 codebook rows and 4.250 bits per weight with B256F scaling. |
| HINT4L | Four selector bits per 16 weights, 16 codebook rows and 4.375 bits per weight. In Qwen4 pack labels this describes the routed experts. |
| HINT8 | Hadamard int8. A B256F block occupies 8.125 bits per weight including its scale. |
| HINT4XL | The HINT4 member with an 8-bit selector per 16 weights into a 256-row table, at 4.625 bits per weight (Appendix D.5). |
| HINT8-RF | HINT8 with one f32 scale per row, `I8-H<h>-RF`. The published Inkling pack calls it HINT8v0. |
| HINT8 · 6.5bpw, the HINT8 stack | Our Inkling configuration: the `hint8-rf` pack, converted offline and stored on disk, on the int8 preset of `inkling2_hint8`. |
| Int8 preset | The `inkling2_hint8` settings that turn on its int8 paths and its other lossy settings (Appendix F). |
| KLD | Mean Kullback-Leibler divergence from the reference's next-token distribution. |
| Loop core | Inkling layers 6 to 17, which run three times per token. |
| mlx-serve | The MLX inference server we use. Its builtin `inkling2` runner serves the release and AFF8. |
| Model card of our published HINT8 Inkling pack | The model card that we publish with the HINT8 pack. It holds the exact-preset concurrency values of Appendix L. |
| ms per round | Decode time over the number of draft-and-verify rounds. |
| MTP head | A multi-token prediction head: a small extra layer, shipped with a model, that proposes draft tokens. |
| N-gram (engram) table | Qwen4-35B-A3B's 41.0 GB BF16 table of embeddings that the model looks up by token n-grams. |
| NAX | MLX's name for the M5 GPU's matrix units. |
| NVFP4, MXFP8 | 4-bit floats with an E4M3 scale per 16 values; 8-bit floats with a power-of-two scale per 32 values. |
| oMLX | A separate MLX inference server; we ran version 0.8.5 on the release. |
| PPL | Perplexity, a measure of prediction error; lower is better. |
| Release | Inkling 2 Mini's released pack (BF16 trunk, embedding, head and vision tower; NVFP4 and MXFP8 experts; 5.919 bits per weight). |
| Release, builtin c959f2c9 | The release on our mlx-serve build c959f2c9, served by its builtin runner with the DFlash2 drafter at 8 bits. |
| Release, stock 2d08bf86 | The release on an older stock build, mlx-serve 2d08bf86, with its bundled MTP head and thinking off by default (its runs still reasoned, Appendix J.1). |
| Release, stock 3834a064 (+ logits-dump commit) | The release on stock mlx-serve 3834a064 plus our 41-line logits-dump commit 8aab5325, used only for the KLD. |
| Retrofit | Our conversion of Inkling's shipped NVFP4 and MXFP8 experts to int8 (Appendix E). |
| Round ladder | The builtin runner's stored round policy, which sets how many tokens each round drafts (Appendix I). |
| Round | One draft-and-verify cycle, in which the drafter proposes tokens and one verify step checks them. |
| SE | Standard error of a mean. |
| Thinking mode | A chat setting under which the model writes reasoning text before its answer. |
| Trunk | The transformer layers without the routed experts. |
| TurboNAX | Our library of int8 matrix-unit kernels for M5. |
| Verify | A step that checks a block of drafted tokens at once (up to 8 rows for Inkling). |

## Appendix A. The earlier problems in their sources

This appendix gives each problem of section 1 with the tables of its source. Table A0 gives one measured result per
problem.

Table A0. Each problem, with a result the cited authors measured on their hardware.

| ID | Problem | Result from the source | Source |
|---|---|---|---|
| P1 | Activation outliers from about 6.7B parameters | Zeroing the outlier features worsened perplexity 600% to 1000%. | [Dettmers2022 §4.2] |
| P2 | Coarse scales | OPT-175B accuracy: 71.6% FP16, 32.3% INT8 with per-tensor activations. | [Xiao2023 Table 1] |
| P3 | Conversion steps | Model dimension 4096: int8 matmul 1.67x FP16; LLM.int8(), with conversions, 0.86x. | [Dettmers2022 Table 5] |
| P4 | Repeated activation quantization | No separate number; ZeroQuant fused it into the preceding operation. | [Yao2022 §4.3] |
| P5 | Memory-bound decode | LLaMA-7B, batch 1: 107.0 tok/s with 16-bit weights, 157.4 with int8 weights. | [PyTorch-gptfast] |
| P6 | Vendor listings give FP8 int8's peak rate on NVIDIA and AMD parts, and FP8 loses less accuracy | GPT-3 6.7B PPL: 8.51 in 16-bit, 10.29 int8, 8.41 FP8. | [Micikevicius2022 Table 5] |

The P1 outliers have a known cause, so new models have them too [Bondarenko2023 §3–4; Sun2024 §2]. In P5, the gain
came from fewer weight bytes, not from int8 arithmetic. Vendors listed int8 at about twice the fp16 rate on 9 listings
of 8 devices, and every listing that gives an fp8 rate gives int8 the same rate. Measured W8A8 gains on NVIDIA GPUs
were 1.32x to 1.56x against FP16 [Xiao2023; NVIDIA-TRTLLM-Quant] (Appendix B).

### A.1 P1: activation outliers and emergent features

Dettmers et al. found a small set of activation features with very large magnitudes, and these break simple int8
schemes from about 6.7B parameters [Dettmers2022 §1, §4]. Outliers reach up to 20 times the other dimensions and
appear in about 25% of layers [Dettmers2022 §1]. At 6.7B parameters they occur about 150,000 times per sequence, in
only 6 feature dimensions [Dettmers2022 §1, §4]. Zeroing these features drops top-1 attention probability by more
than 20% and worsens perplexity by 600% to 1000%; zeroing random features does not [Dettmers2022 §4.2, Table 4].
LLM.int8() keeps the outlier dimensions (magnitude 6.0 or more) in fp16 and multiplies the rest in int8 with one
scale per row of X and per column of W [Dettmers2022 §3].

Table A1. C4 perplexity, measured by Dettmers et al. on NVIDIA A40 GPUs [Dettmers2022 §3.3, Table 1].

| Method | 6.7B | 13B |
|---|---:|---:|
| FP32 | 13.30 | 12.45 |
| Int8 absmax (per tensor) | 14.59 | 19.08 |
| Int8 zeropoint | 13.49 | 13.94 |
| Absmax vector-wise | 14.13 | 16.48 |
| LLM.int8() | 13.24 | 12.45 |

### A.2 P1: where the outliers come from

The outliers have a known cause, so they appear in new models too. Bondarenko et al. found that W8A8 post-training
quantization of BERT-base lost about 12 GLUE points, mostly from activations: W8A8 71.03, W32A8 70.25, W8A32 83.23,
FP32 83.06 [Bondarenko2021 Table 1]. The outliers sat in the residual sum after the FFN, in a few embedding
dimensions, and lined up with the [SEP] token [Bondarenko2021 §3]. Their 2023 paper traced them to attention heads
that learn a "no-op" by attending to delimiter tokens, and removed them with clipped softmax or gated attention
[Bondarenko2023 §3–4]. With gated attention, OPT-1.3B W8A8 perplexity fell from 989.6 to 29.95 [Bondarenko2023 Table
3].

Sun et al. found "massive activations": a few values above 100 and about 1,000 times the median of their hidden state
[Sun2024 §1–2]. In LLaMA2-7B, the top activation is 2622.0 against a median of 0.2 [Sun2024 Table 1]. These values sit
in fixed feature dimensions on the first token and on delimiter tokens [Sun2024 §2.1–2.3]. Setting four of them to zero
in LLaMA2-7B made WikiText perplexity infinite; setting them to their mean left it at 5.47 [Sun2024 Table 3]. They are
not the same dimensions as the LLM.int8() outlier features [Sun2024 §2.3].

### A.3 P2: per-tensor activation scales and the W8A8 collapse

One scale for a whole activation tensor fails on large models, because a few outlier channels set the scale for all
the others. Xiao et al. measured activation outliers about 100 times larger than most values, which leaves the
non-outlier channels about 2 to 3 effective int8 levels [Xiao2023 §3]. Per-channel activation scales keep accuracy,
but an int8 GEMM kernel can apply scales only along the outer dimensions (tokens and output channels), not along K
[Xiao2023 §3, Eq. 2].

Table A2. OPT-175B, measured by Xiao et al. on NVIDIA A100 80GB. The 4-task average is from their Table 1; the 7-task
average and WikiText perplexity are from their Tables 2 to 4 [Xiao2023].

| Method | 4-task avg. accuracy | 7-task avg. accuracy | WikiText PPL |
|---|---:|---:|---:|
| FP16 | 71.6% | 66.9% | 10.99 |
| INT8, per-tensor activations | 32.3% | Not measured | Not measured |
| INT8, per-token activations | 31.7% | Not measured | Not measured |
| INT8, per-channel activations | 71.4% | Not measured | Not measured |
| W8A8 baseline | Not measured | 35.5% | 93,080 |
| ZeroQuant | Not measured | 35.8% | 84,648 |
| Outlier Suppression | Not measured | 36.0% | 96,151 |
| LLM.int8() | Not measured | 66.7% | 11.10 |
| SmoothQuant O3 | Not measured | 66.8% | 11.17 |

ZeroQuant-V2 found that int8 activations get worse as models grow, while int8 weights stay nearly lossless (weight-only
loss below 0.05 perplexity) [Yao2023 §3]. With per-token symmetric int8 activations and 16-bit weights, OPT-6.7B went
from 11.90 to 26.04 perplexity, OPT-13B to 3171.49 and OPT-66B to 2638.09; BLOOM-176B went from 10.90 to 12.10 [Yao2023
Tables 1–2]. All models above 10B fell in its worst loss class for int8 activations [Yao2023 §3]. Li et al. report that
OPT-66B could not be quantized "to even W8A8", with activation kurtosis 4945.32 [Li2024 §3.2, Appendix B.3–B.4].
ZeroQuant's fix was finer granularity, with group-wise weights and dynamic per-token activations [Yao2022 §4.1].

### A.4 P2: weight scale granularity

Integer-only inference began with per-tensor scales, and per-tensor weights fail when rows differ in range. Jacob et al.
define r = S(q − Z) with one scale S and one zero point Z per array [Jacob2018 §2.1–2.4]. They note that per-tensor
quantization struggles when channel weight ranges differ by more than 100 times [Jacob2018 §3]. Wu et al. at NVIDIA
recommend symmetric per-channel weight scales in [−127, 127] and per-tensor activation scales, because the row count of
activations changes at inference time [Wu2020 §3.2, §6]. In their Table 3, per-tensor weights alone kept EfficientNet-b0
at 76.68%; the fall to 12.93% came with BatchNorm folding, and per-channel weights kept 76.72% [Wu2020 Table 3].
ZeroQuant measured a 10 times spread in the largest magnitude across rows of one GPT-3-350M weight [Yao2022 §3, Fig. 1].

### A.5 P3 and P4: conversion overheads that cancelled the speedup

Quantize, dequantize and mixed-precision steps often cost more than the int8 arithmetic saved. Dettmers et al. measured
LLM.int8() slower than an FP16 matmul for model dimensions up to 4096 [Dettmers2022 Table 5]. End to end on 8 A100 80GB
GPUs at batch 1, BLOOM-176B ran at 3.95 tok/s with LLM.int8() and 4.18 tok/s in bf16 (derived from 253 and 239 ms per
token) [Dettmers2022 Table 6]. That result also includes memory and communication time. The gain of LLM.int8() was in
memory, where BLOOM-176B shrank 1.96 times [Dettmers2022 §3].

Table A3. First FFN layer, speed relative to an FP16 matmul (1.00x), measured by Dettmers et al. on a GPU the paper
does not name [Dettmers2022 Appendix D.1, Table 5].

| Model dimension | Int8, no quantize/dequantize | LLM.int8() |
|---:|---:|---:|
| 2048 | 1.61x | 0.51x |
| 4096 (6.7B) | 1.67x | 0.86x |
| 5140 (13B) | 2.13x | 1.22x |
| 12288 (175B) | 2.29x | 1.81x |

Yao et al. state that converting to INT8 alone does not guarantee lower latency, and they fused quantization into the
preceding operation and dequantization into the GEMM epilogue [Yao2022 §4.3, Appendix D]. Lin et al. (QServe) found
that existing W4A4 systems lose 20% to 90% of runtime to dequantizing weights or partial sums on CUDA cores [Lin2025
Abstract, §1]. On A100, CUDA cores have 32 times lower throughput than INT8 tensor cores [Lin2025 §5.2.1].

### A.6 P5: memory-bound decode

At small batch, decode reads every weight for few rows, so int8 arithmetic does not set its speed. QServe's A100
roofline favors 4-bit weights with 16-bit activations (W4A16) below about 78 sequences and W8A8 above it [Lin2025 §3.1,
Fig. 3]. The TensorRT-LLM guide advises weight-only quantization at batch 4 or less, and weight-and-activation
quantization at batch 16 or more [NVIDIA-TRTLLM-Quant]. The gpt-fast A100 in Table A0 was power-limited to 330 W, and
int4 weights reached 202.1 tok/s on it [PyTorch-gptfast].

### A.7 P6: FP8 versus INT8

FP8 handled outliers better than int8 in post-training quantization [Kuzmin2022 Abstract]. Every vendor listing in
Table B2 that gives an fp8 rate gives int8 the same rate.

Table A4. Post-training quantization with per-channel weight scales and per-tensor activation scales, measured by
Micikevicius et al. [Micikevicius2022 Table 5].

| Model | Metric | 16-bit | int8 | FP8 E4M3 |
|---|---|---:|---:|---:|
| BERT Base | SQuAD F1 | 88.19 | 76.89 | 88.09 |
| GPT-3 126M | WikiText-103 PPL | 19.01 | 28.37 | 19.43 |
| GPT-3 6.7B | WikiText-103 PPL | 8.51 | 10.29 | 8.41 |

Kuzmin et al. found the difference gone after quantization-aware training [Kuzmin2022 Abstract]. The TensorRT-LLM
guide reports an MMLU loss of 1.47% to 2.75% for INT8 SmoothQuant against 0.14% to 0.89% for FP8; it does not name
the GPU for these accuracy runs [NVIDIA-TRTLLM-Quant]. On the hardware side, van Baalen et al. estimate that an FP8-E4
multiply-accumulate with a 16-bit float accumulator needs 53% more gates than INT8, and 183% more with a 32-bit float
accumulator [vanBaalen2023 §3.3, Fig. 3]. That estimate is a first-order gate count; the paper reports no synthesis of
its own and cites synthesis only from other work [vanBaalen2023 §3.3].

### A.8 Inconsistencies inside the sources

Some sources disagree with themselves. We report their numbers as each source states them.

| Source | Disagreement | Where |
|---|---|---|
| [Dettmers2022] | §1 claims speedups from 6.7B, but Table 5 gives LLM.int8() 0.86x at 6.7B. | §1 vs Table 5 |
| [Dettmers2022] | §3.4 says "about two times faster" at 175B. That matches vector-wise int8 (2.00x), not LLM.int8() (1.81x). | §3.4 vs Table 5 |
| [Wu2020] | The text groups BERT-Large with networks more than 1% below FP32, but Table 7 gives −0.89%. | §4.2 vs Table 7 |
| [Ashkboos2024] | The text says "3.33x on batch size 64"; Table 16 gives it at batch 32. The conclusion quotes 3.39x memory saving; Table 17 gives 3.89x. | §1 vs Table 16; Conclusion vs Table 17 |
| NVIDIA live pages | HGX B300 implies about 0.375 POPS sparse INT8 per GPU, GB300 NVL72 about 0.33 (both derived). | [NVIDIA-HGX-live; NVIDIA-GB300-live] |

## Appendix B. Int8 performance before 2026

This appendix gives the vendor rates and measured results behind sections 1 and 2.

Table B1. Int8 performance before 2026.

| Finding | Value | Who and source |
|---|---|---|
| INT8 : FP16 peak rate, 9 listings of 8 devices | About 2.0 on each | Vendors (Table B2) |
| INT8 : FP8 peak rate, the 5 listings (4 NVIDIA and AMD devices) that give fp8 | 1.0 on each | Vendors (Table B2) |
| W8A8 against FP16, NVIDIA GPUs | 1.32x to 1.56x | Xiao et al.; NVIDIA [Xiao2023; NVIDIA-TRTLLM-Quant] |

### B.1 Vendor peak rates

On every listing in Table B2, the vendor gives int8 twice (or about twice) the fp16/bf16 rate. The five listings that
give fp8 (H100 twice, L40S, HGX B200 and MI300X) give it the int8 rate. Some rows are dense rates and some are sparse;
the table labels each one.

Table B2. Vendor peak rates, as listed by each vendor. The last column names the source.

| Device | INT8 | FP8 | FP16/BF16 | INT8 : FP16 | Dense or sparse | Source and caveat |
|---|---:|---:|---:|---:|---|---|
| NVIDIA T4 | 130 TOPS | Not listed | 65 TFLOPS | 2.0 (derived) | As listed | [NVIDIA-T4], live undated page |
| NVIDIA A100 | 624 TOPS | Not listed | 312 TFLOPS | 2.0 | Dense (1,248 / 624 sparse) | [NVIDIA-A100]; [Lin2025 §3.1] |
| NVIDIA H100 SXM5 | 2,000 TOPS | 2,000 TFLOPS | 1,000 TFLOPS | 2.0 | Dense | [NVIDIA-Hopper-Blog], "Preliminary specifications", Mar 2022 |
| NVIDIA H100 SXM | 3,958 TOPS | 3,958 TFLOPS | 1,979 TFLOPS | 2.0 | Sparse | [NVIDIA-H100], live page |
| NVIDIA L40S | 733 TOPS | 733 TFLOPS | 362.05 TFLOPS | 2.0 (derived) | Dense | [NVIDIA-L40S], live page |
| NVIDIA HGX B200 (8 GPUs) | 72 (labelled PFLOPS) | 72 PFLOPS | 36 PFLOPS | 2.0 | Sparse | [NVIDIA-HGXB200-PCF], JUL25 |
| AMD MI300X | 2,614.9 | 2,614.9 | 1,307.4 | 2.0 | Not stated | [AMD-ROCm-MI300] |
| Google TPU v5e (per chip) | 393 TOPS | Not listed | 197 TFLOPS | about 2.0 (derived) | As listed | [Google-TPUv5e], live page |
| Intel Xeon 4th Gen AMX (per core per cycle) | 2,048 ops | Not listed | 1,024 BF16 ops | 2.0 | As listed | [Intel-AMX-Brief]; per core per [Intel-ArchDay2021] |

We leave out Blackwell Ultra (B300). The only NVIDIA pages with its INT8 rate are live and undated, and the pre-2026
NVIDIA blog on Blackwell Ultra has no INT8 row [NVIDIA-BlackwellUltra-Blog].

### B.2 Measured end-to-end results

Table B3. Measured int8 results before 2026, each as its source reports it.

| Who, hardware | Workload | Result | Source |
|---|---|---|---|
| Xiao et al., A100 80GB, FasterTransformer | SmoothQuant O3 W8A8 vs FP16, context stage, OPT-13B/30B, 1 GPU | up to 1.56x | [Xiao2023 Fig. 9] |
| Xiao et al., A100 80GB, FasterTransformer | Decode, OPT-30B, batch 16, length 512 | 2,488 to 1,753 ms (1.42x) | [Xiao2023 Table 8] |
| Xiao et al., A100 80GB | MT-NLG 530B, INT8 on 8 GPUs vs FP16 on 16, length 128 | 253 vs 232 ms; 527 vs 1,040 GB | [Xiao2023 Tables 9–10] |
| NVIDIA, H100 80GB, TensorRT-LLM | LLaMA-v2-7B, input 1024, output 128, batch 1 | FP8 1.51x, INT8 SmoothQuant 1.47x vs FP16 | [NVIDIA-TRTLLM-Quant] |
| NVIDIA, H100 80GB, TensorRT-LLM | LLaMA-v2-7B, batch 8 | FP8 1.40x, INT8 SmoothQuant 1.32x | [NVIDIA-TRTLLM-Quant] |
| Lin et al., A100-80G and L40S-48G | QServe W4A8KV4 vs best TensorRT-LLM v0.9.0 setting | averages 1.68x (A100), 2.36x (L40S) | [Lin2025 §6] |
| Lin et al., L40S | Llama-3-8B, QServe vs TRT-LLM W8A8 | 3,656 vs 2,634 tok/s | [Lin2025 §6] |
| PyTorch team, A100-80GB at 330 W | LLaMA-7B, batch 1, int8 weight-only, bf16 compute | 107.0 to 157.4 tok/s | [PyTorch-gptfast] |

## Appendix C. The M5 rates: method, all formats and Apple's data

This appendix gives the method and the full table behind Table 2 (section 2). Table 2 shows four formats; Table C1
has eight of the ten formats in the source README. Int8's 8192³ GEMM reached 1.83 times the bf16 GEMM (derived). Fp8
and fp4 save memory but gain no compute over bf16; Apple has not said why, and Appendix A.7 gives one gate-count
estimate.

The kernels are our format-sweep kernels in our bench harness, not the library's `gemmI8` or `gemmBf16`. The sweep's
int8 GEMM writes int32 sums and applies no scales [TNX-README:133-135]. Each value is the median of 11 timed runs of
the best checked config [TNX-README:137-138].

Table C1. Measured by us on one M5 Ultra, macOS 27.2.1, 2026-11-28/29 [TNX-README:140-152]. The last column divides
each ceiling by the bf16 ceiling (derived).

| Operands | Compute ceiling | GEMM 4096³ | GEMM 8192³ | GEMM 16384³ | Ceiling / bf16 ceiling |
|---|---:|---:|---:|---:|---:|
| bf16 × bf16 | 130.6 | 121.7 | 128.9 | 42.5 | 1.00 |
| int8 × int8 | 260.2 | 190.8 | 236.0 | 138.1 | 1.99 |
| int8 × int4 | 245.2 | 160.5 | 202.6 | 196.8 | 1.88 |
| fp8 e4m3 × e4m3 | 130.6 | 125.9 | 128.8 | 126.3 | 1.00 |
| half × fp4 (e2m1) | 129.1 | 123.9 | 125.4 | 124.3 | 0.99 |
| fp4 × fp4 | 108.3 | 111.1 | 113.7 | 114.9 | 0.83 |
| half × MXFP4 | 112.4 | 92.6 | 92.3 | 86.9 | 0.86 |
| MXFP4 × MXFP4 | 79.9 | 70.6 | 71.9 | 72.2 | 0.61 |
| MLX bf16 matmul (reference) | Not measured | 111.8 | 123.1 | 95.9 | Not measured |

The same README adds three notes about these rates. First, at 16384³ the bf16, half and int8 sweep GEMMs fall to 33% to
59% of their 8192³ rate, and MLX's bf16 matmul does not, so the drop is in the sweep kernels; we have not found the
cause [TNX-README:156-157]. Second, the fp4 × fp4 GEMM beats its own ceiling, so that ceiling is not an upper bound for
fp4 [TNX-README:158-159]. Third, only the M5 Ultra was measured; we have no rates for other M5-class GPUs
[TNX-README:320].

Each format's GEMM ran 22 to 27 configs at M = N = K = 4096 and 8192, and the five best at 16384 [TNX-README:168-170].
The ceiling test loads one tile pair per threadgroup and runs the same tensor op 256 to 2048 times into one
accumulator [TNX-README:171-174]. Every timed config was checked against a float64 product on the CPU; integer outputs
had to match exactly, and no config failed [TNX-README:175-178]. Times are GPU timestamps of each command buffer, with
2 warm-up runs and 11 timed runs [TNX-README:179-181]. The full table, with the half × half and fp8 e5m2 rows, is at
[TNX-README:140-152].

The int8 × int4 row is a uniform signed 4-bit operand. HINT4 does not use it, because HINT4 codes index a table of
non-uniform int8 values (Appendix D.5).

Apple's M5 against M4 runs gave 1.19x to 1.27x in generation, near the 1.28x bandwidth ratio, and 3.33x to 4.06x in time
to first token [Apple-MLX-M5 Table 1]. The M5 press release gives a 10-core GPU with a Neural Accelerator in each core,
"over 4x the peak GPU compute performance for AI compared to M4", and 153 GB/s of memory bandwidth, but no int8, fp16 or
TOPS figure [Apple-M5-PR]. Apple's MLX post measured M5 against M4 MacBook Pro with `mlx_lm.generate` (4,096-token
prompt, 128 generated tokens) and gives no data types for the accelerators [Apple-MLX-M5]. The bandwidth ratio is 153 /
120 GB/s [Apple-MLX-M5]. These runs are bf16, 4-bit and MXFP4, not int8.

Table C2. M5 vs M4 MacBook Pro (24GB), measured by Apple, published 19 Nov 2025 [Apple-MLX-M5 Table 1].

| Model | Time-to-first-token speedup | Generation speedup |
|---|---:|---:|
| Qwen3-1.7B bf16 | 3.57 | 1.27 |
| Qwen3-8B bf16 | 3.62 | 1.24 |
| Qwen3-8B 4-bit | 3.97 | 1.24 |
| Qwen3-14B 4-bit | 4.06 | 1.19 |
| gpt-oss-20b MXFP4 | 3.33 | 1.24 |
| Qwen3-30B-A3B 4-bit | 3.52 | 1.25 |

## Appendix D. HINT8 and HINT4 detail

This appendix gives the detail behind section 3. HINT8 is I8-H256-B256F when 256 divides K, and uses smaller blocks
otherwise. The full numerics are on the [HINT8](../formats/hint8.md) and [HINT4](../formats/hint4.md) pages. HINT8 ·
6.5bpw on Inkling runs only row-scale forms for its weights, so any B256F result below is evidence for HINT8, not for
the Inkling configuration. The Inkling KLD in section 5.5 covers all of that configuration's differences at once, so it
is not evidence for any one mechanism.

### D.1 The transform, earlier rotation work and the Inkling weight statistics

HINT8 multiplies both operands along K by the same fixed orthogonal transform. It multiplies each position along K by a
fixed sign, +1 or −1, chosen by a hash of its index, and then applies a Walsh-Hadamard transform to each 256-value
block. The product does not change in exact arithmetic, and a large value spreads over 256 positions
[TNX-FORMATS:61-77]. On Inkling 2 Mini's BF16 weights, the rotation cut the crest factor (largest value over root mean
square) and the int8 weight error, at block and row scales, in every family we checked (Table D1).

Weights are rotated once, before use; activations are rotated at run time, once per input [QW4-CONVERT:70-96;
QW4-LINEAR:386-470]. The transform has three steps [TNX-ORACLE:211-230]:

1. Multiply position k along K by a fixed sign, +1 or −1, chosen by the low bit of the hash `splitmix64(k)`.
2. Apply a radix-2 Walsh-Hadamard transform within each block of h values. Here h is the rotation block size, 256 by
   default; the Inkling pack uses h = 64 for its expert down projections (Appendix E).
3. Multiply by the f32 value nearest to 1/√h (0.0625 for h = 256).

The Qwen4 converter and the Inkling pack writer rotate the weights offline (section 5.1 and Appendix E). In earlier
rotation work, QuaRot's round-to-nearest W8A8 after a Hadamard rotation gave Llama-2-70B WikiText-2 perplexity 3.33,
against 3.32 in FP16 [Ashkboos2024 Table 3]. Unlike QuaRot, HINT8 rotates inside each GEMM's K axis and folds nothing
into neighbouring layers [TNX-ORACLE:282-301].

QuIP made weights and Hessians incoherent with random orthogonal matrices [Chee2023], and QuIP# replaced them with a
randomized Hadamard transform that needs no multiplies [Tseng2024 §3]. SpinQuant measured kurtosis above 200 in many
layers before rotation and about 3 after [Liu2025 Fig. 3a]. The difference from QuaRot stated above is from the code
[TNX-ORACLE:282-301; QW4-LINEAR:386-470].

The weight statistics below come from a CPU script (`hint8_format_stats.py`) that ran on 2026-12-02 over 267 selected
BF16 matrices of `Inkling-2-Mini-src-dflash2`, the release pack plus its BF16 DFlash2 drafter weights
[SCRATCH-SUMMARY:2-96]. The selection covers the trunk attention, router and controllers of all 24
layers, the LM head, the drafter's layers 0 to 2 of its 5 and its 3 head matrices, and vision layers 0, 11 and 22
[STATS-SCRIPT:578-625]. A comment in the script calls drafter layers 0 to 2 "ALL 3 DFlash2 layers"; the drafter's
`config.json` gives 5 layers. We use only its Inkling rows, which we checked against the script output. The report
built from the same run covers other models, but we did not check those rows.

Table D1. Inkling 2 Mini BF16 matrices, before rotation (R0) and after (H). The number after each family is its
matrix count. Excess kurtosis is 0 for a normal distribution, and large values mean heavy tails. Excess kurtosis and
crest factor are medians per family. Weight error is the mean relative L2 error of int8 with one scale per 256-value
block (B256F) or per row (RF); HINT8 · 6.5bpw uses the RF forms. Measured by a CPU script, 2026-12-02
[SCRATCH-SUMMARY:5,7,9-11,19,21,23-25].

| Family (matrices) | Excess kurtosis R0 to H | Crest factor R0 to H | Error B256F, R0 to H (HINT8) | Error RF, R0 to H (HINT8-RF) |
|---|---:|---:|---:|---:|
| trunk_attn_qkv (72 matrices) | 0.57 to −0.00 | 14.53 to 5.21 | 0.00787 to 0.00695 | 0.01047 to 0.00835 |
| trunk_attn_wr (24 matrices) | 11.84 to 0.02 | 25.78 to 5.05 | 0.01153 to 0.00686 | 0.02094 to 0.00837 |
| trunk_attn_o (24 matrices) | 1.06 to 0.14 | 26.52 to 7.45 | 0.00769 to 0.00695 | 0.01100 to 0.00900 |
| lm_head (1 matrix) | 0.19 to −0.00 | 30.38 to 6.09 | 0.00714 to 0.00696 | 0.00902 to 0.00835 |
| dflash2_head (3 matrices) | 13.20 to 11.34 | 22.35 to 15.28 | 0.00705 to 0.00694 | 0.01219 to 0.01111 |

The rotation cut the kurtosis of the drafter head only a little (13.20 to 11.34). The report attributes this kind of
case to rows whose norms differ, which a rotation along K cannot change [HINT8-REPORT:119]. We have not checked that
explanation for this family.

The same script multiplied each weight by synthetic activations to test activation outliers. The activations were 64
rows of standard normal values, with 1% of the K channels multiplied by 20, rounded to bf16 [STATS-SCRIPT:310,337-345].
For Inkling's `trunk_attn_qkv` family, the mean relative L2 error of the W8A8 output was 0.00883 with HINT8 (B256F) and
0.01189 with HINT8-RF, the form the Inkling pack uses. It was 0.01076 with MLX-style affine-8 (one scale and bias per 64
values), 0.02803 with the same block scales and no rotation, and 0.03760 with MXFP8 [SCRATCH-SUMMARY:66]. In this test,
the row-scale form of the Inkling pack therefore did worse than affine-8. AFF8 computes in bf16, and with bf16
activations the same test gave 0.00557 for affine-8 and 0.00835 for HINT8-RF [SCRATCH-SUMMARY:64]. These activations are
synthetic, not the model's own.

### D.2 Weight error at three scale granularities

Each row of each operand has its own f32 scales, so one hot row cannot set the others' scale [TNX-FORMATS:79-96].
HINT8 costs 8.125 bits per weight (derived). The Inkling pack uses HINT8-RF for the trunk, head and gate_up, and
I8-H64-RF for down. On the trunk attention weights, the HINT8-RF error (0.00835) lies between the block (0.00695) and
per-tensor (0.01189) errors. AFF8's affine-8 format had the lowest error, 0.00557 (Table D2). Our sources record no
measured reason for the row-scale choice.

Table D2. Weight-only relative L2 error of rotated int8 at three scale granularities, and of AFF8's affine 8-bit format
(no rotation), Inkling 2 Mini, same CPU run, 2026-12-02 [SCRATCH-SUMMARY:21,23,24].

| Family (matrices) | Per 256-block (B256F) | Per row (RF, Inkling pack) | Per tensor (TF) | Affine-8, group 64 (AFF8) |
|---|---:|---:|---:|---:|
| trunk_attn_qkv (72 matrices) | 0.00695 | 0.00835 | 0.01189 | 0.00557 |
| trunk_attn_o (24 matrices) | 0.00695 | 0.00900 | 0.01735 | 0.00550 |
| lm_head (1 matrix) | 0.00696 | 0.00835 | 0.01384 | 0.00535 |

Affine-8 stores a scale and a bias per 64 values and is not rotated. We have not measured whether this weight-error gap
explains the KLD gap in section 5.5.

### D.3 Exactness, the fold formula, split-K order and the oracle tests

HINT8 has no dequantize step before the multiply and no fp16 outlier path. The matrix unit multiplies the codes
directly, and the scales apply once per block or row after the int32 sum. HINT8 codes are symmetric integers in
[−127, 127] with no zero point, so no cross terms are needed [TNX-FORMATS:34,79-86]. A 256-value block's int32 sum
converts to f32 exactly. HINT8-RF's whole-row sum can round once at that conversion.

A zero point adds two cross terms and a constant to each dot product; without it, the matrix unit computes the one
product term directly (derived). Within one 256-value block, the matrix unit sums the code products exactly in int32.
The sum is at most 256 × 127² = 4,129,024, below 2²⁴, so its conversion to f32 is exact; the kernel then applies the
two block scales once [TNX-FORMATS:88-98]. HINT8-RF sums all of K in int32, which is exact for K up to 133,144. Its
conversion to f32 can round once the sum passes 2²⁴, which a row of K = 2304 can reach (derived), and then it
multiplies by the two row scales [TNX-FORMATS:90-96].

At K = 2304 the bound is 2304 × 127² = 37,161,216, above 2²⁴ = 16,777,216 (derived). TurboNAX's host oracle computes
every format to the bit. Its GPU tests require each checked output of the block-fold GEMM to match the oracle's bits
[TNX-README:76-77,100-107,281]. These tests cover TurboNAX's block-fold GEMM, not the Inkling plugin's RF expert
kernels. For the plugin, a GPU test in the plugin's gate suite (2026-12-05, plugin a14d234d) checks the gate_up
conversion kernel. At K = 2304 and h = 256, `h8_nvfp4_to_rf` matched `turbonax.quantizeI8` with `max_q_diff=0` and
`max_s_rel=0`. The TurboNAX
README says `quantizeI8` gives the oracle's codes and scales bit for bit [TNX-README:280]. No log we read checks the RF
expert GEMMs or the H64 down conversion.

The fold is acc = fma(float(C_g), xs[g, m] × ws[g, n], acc), where C_g is the int32 sum of block g
[TNX-FORMATS:94-98; TNX-ORACLE:356-381]. The RF output is y = T((float(C) × xs[m]) × ws[n]), where C is the int32 sum
over all of K [TNX-FORMATS]. Under split-K, each K-slice folds its blocks in order from +0, and the slices add in slice
order [TNX-FORMATS:100-101]. The Inkling expert GEMMs are the plugin's own kernels (`h8_rf_gqmm.metal`), not TurboNAX's
`gemmI8Block` [INK-EXPERTS:1-8 at a14d234d]. We have not measured the cost of the fold or of activation quantization
inside real prefill runs.

### D.4 One quantization per input: the Qwen4 plugin, the candidate head and the cost of online rotation

A layer quantizes each input once, and every projection that reads it reuses the result. In the Inkling plugin, the
row kernel that writes the MLP input (the norm or mid kernel) also writes its int8 copy [INK-EXPERTS:1-8 at
a14d234d]. The rest of this section describes the same mechanism in our Qwen4 plugin.

In `qwen4_hint8`, our plugin for Qwen4-35B-A3B, a cache keyed by the input holds its rotated and quantized copies, which
sibling projections share [QW4-LINEAR:386-470]. In the Inkling plugin, at the candidate head, the int8 copy of the MLP
input is a staged tail of the same row kernel, through one quantizer, `rq_header.metal` [INK-CAND experts_i8.zig:1-8,
rq_header.metal:1-9].

The `qwen4_hint8` loader joins sibling weights that share K. The q, k, v and indexer projections become one GEMM, and so
do GDN qkv and z, GDN a and b, and the shared expert's gate and up [QW4-LOAD:553-605]. The MoE prefill path takes its
quantized input from the same cache [QW4-MOE:662]. HINT8 trunk weights and HINT4 expert weights both consume
I8-H256-B256F activations, so a layer that mixes them still quantizes its input once [QW4-FORMATS:80-81;
QW4-MOE:660-662].

QuaRot states that its online Hadamard adds at most 7% on an RTX 3090, but its own Table 14 shows up to about 19% on
one 4-bit linear layer (5120 × 5120, batch 1) [Ashkboos2024 Appendix A.10, Table 14]. SpinQuant measured about 8% on a
MacBook M1 Pro CPU [Liu2025 Table 6].

### D.5 HINT4 layouts, run paths, earlier 4-bit work and the 128-value block form

The [format specification](../formats/hint4.md#names) defines HINT4M, HINT4L and HINT4XL. All use
16 possible codes per weight. A group selector chooses the table row. Each group contains 32 weights in
HINT4M or 16 in HINT4L and HINT4XL. HINT4XL widens the selector from four to eight bits.
Historical source names such as `hint4l-g32` and `hint4l-g16-m8` correspond to HINT4M and HINT4XL.
The public names leave the stored IDs intact.

For group size g and selector width s, a full B256F block costs 4 + s/g + 32/256 bits per weight.
Thus HINT4L uses 4.375/8.125 = 53.85% of the HINT8 block payload. This ratio applies only to the
converted tensors. Section 6.1 gives the measured pack sizes. Inkling 2 Mini uses no HINT4 weights.

Every HINT4XL table value lies in [−127, 127] (we checked all 4,096 entries of `HINT4_LUT_G16_M8` in [HK-LUT]).

The December 9 plugin evaluated HINT4 experts in two ways [QW4-MOE:580-760]. The thresholds below
describe that historical build. For current variants see the [HINT4 kernel guide](../kernels/hint4-moe.md).

- With more than 16 rows (prefill and large verify steps), the kernel decodes codes through the table into int8 tiles
  and runs the int8 matrix-unit GEMM on the same quantized activations as HINT8 [QW4-MOE:655-670]. From 4,096 rows (the
  default of `QWEN4_HINT8_H4L_UNPACK_MIN_M`), the plugin first unpacks the experts to int8 and then calls the HINT8 MoE
  GEMM [QW4-SETTINGS:205; QW4-MOE:742-750].
- With 16 rows or fewer (decode and small verify steps), the GEMV by default decodes the codes and multiplies them by
  the rotated bf16 activations, with no activation quantization. A setting (`QWEN4_HINT8_W8A8_MOE=1`) selects an
  int8-activation GEMV instead [QW4-SETTINGS:202; QW4-MOE:204-206,610-613].

Section 6 and Table M4 give one HINT4L sweep on Qwen4-35B-A3B. We have no A/B of HINT4L against HINT8 speed.

QServe stores 4-bit weights with per-group 8-bit scales and dequantizes them to INT8 so the GEMM runs on INT8 tensor
cores; it narrows the INT8 range to [−119, 119] so that a subtraction after the multiply cannot overflow [Lin2025 §4.1,
§5.2.1]. llama.cpp's Q4_K holds 8 blocks of 32 weights in a super-block with 6-bit block scales and mins, at 4.5 bits
per weight [Kawrakow2023]. NF4 uses a 16-value table from normal quantiles, blocks of 64 and a BF16 matmul after
decoding [Dettmers2023 §3]. LUT-GEMM and FLUTE run table-based weights in GPU kernels [Park2024; Guo2024]. HINT4
differs in where the group scale goes, because its selector picks a whole table row in int8 units.

A 128-value block form, `L4G16M8-H128-B128F`, was decided on 2026-12-05 for the Qwen3.8-Flash-Next expert down
projection, whose K is 640. It is not yet implemented, because the plugin loader requires 256 to divide K
[QW4-MOE:139].

## Appendix E. The retrofit of the shipped expert weights

This appendix gives the layer choice, the conversion steps and the formats behind section 5.1.

Inkling 2 Mini, from Thinking Machines, has hidden size 2304. No BF16 copy of its routed experts exists, so the HINT8
pack must convert quantized weights. This is our one exception to quantizing only from 16-bit sources. The conversion
first ran at load in the plugin (builds a14d234d and 9396e900). The plugin's pack writer now runs it once and stores the
result in the `hint8-rf` pack (plugin b334651f, 2026-12-08). The stored pack's KLD equals the load-time build's KLD in
every printed digit (Appendix G).

The conversion decodes each expert row, rotates it as in Appendix D.1 (in blocks of 256 for gate_up and 64 for down) and
quantizes it with one f32 scale per row [INK-EXPERTS:320-478,820-835; INK-KERNEL:1-4,223-225]. The result cannot be
exact in general, as one gate_up row shows. The row has 2,304 values, which are 144 NVFP4 groups, each with its own E4M3
scale. One int8 step can hold every group exactly only if all 144 group scales lie within about 10.6 times of each other
and on one common step (derived; see below). The rotation also mixes groups, so the result is a new rounding in any
case.

Table E1. Expert layers in HINT8 · 6.5bpw. The serve logs of the final build record `moe_rf=11/24` and an int8 scratch
for the loop core built at load ("materialized scratch layers 6..18").

| Layers | Shipped as | In the stored pack | Steps that read int8 |
|---|---|---|---|
| 0 to 5, and 18 | NVFP4 | HINT8-RF only | All |
| 20 to 23 | MXFP8 | HINT8-RF only | All |
| 6 to 17 (loop core) | NVFP4 | NVFP4; the plugin adds an int8 copy at load | Prompt chunks of 2,048 rows or more |
| 19 | NVFP4 | NVFP4 only | None |

The kernel converts each expert bank in four steps [INK-EXPERTS:320-478,820-835; INK-KERNEL:1-4,223-225]:

1. Decode each row to real values with its block scales.
2. Multiply each position along K by its fixed sign (Appendix D.1).
3. Apply the block Hadamard transform along K, in blocks of 256 for gate_up and 64 for down.
4. Quantize the whole row with one f32 scale, s = max(amax / 127, 1e-20), where amax is the row's largest magnitude.

NVFP4 stores 4-bit E2M1 values with one E4M3 scale per 16 values and one FP32 scale per tensor [NVIDIA-NVFP4-Blog].
MXFP8 stores E4M3 values with one power-of-two (UE8M0) scale per 32 values. The E2M1 magnitudes are 0, 0.5, 1, 1.5, 2,
3, 4 and 6 [INK-EXPERTS:322-323]. Within one 16-value group with scale d, every value is a multiple of d/2, from 0 to 12
such steps, so one group alone maps exactly to int8 codes in [−12, 12]. One f32 scale s for many groups cannot be exact
in general (derived):

1. The smallest nonzero value of a group with scale d is 0.5 d, so an exact code needs s ≤ 0.5 d_min.
2. The largest value is 6 d_max, so a code within ±127 needs s ≥ 6 d_max / 127.
3. Both hold only when d_max / d_min ≤ 127 / 12, about 10.6. A wider spread of E4M3 scales has no exact int8 form.
4. Different E4M3 mantissas also need a common unit. Two groups with scales 1.0 and 1.875 need s = 1/16. Their
   largest value, 6 × 1.875 = 11.25, then needs code 180, outside ±127.

HINT8's scale blocks are 32, 64, 128 or 256 values [TNX-FORMATS], so even the smallest spans two NVFP4 groups, and the
limit above applies to every HINT8 scale choice. MXFP8 is not exact in general either (derived). An E4M3 value is m ×
2^(e − 3) with m from 8 to 15, so one integer step for a block must be at most the step of its smallest exponent. The
largest value then needs a code of up to 15 × 2^(e_max − e_min), which stays within 127 only when the exponents in the
block differ by at most 3. E4M3 spans 18 binades, and the RF scale covers a whole row, so the exponents within one row
can differ by more than 3.

Table E2. Retrofit formats [INK-EXPERTS:41-46,263].

| Projection | K (input size) | Weight format | Activation format |
|---|---:|---|---|
| gate_up | 2304 (hidden size; 9 blocks of 256) | I8-H256-RF (HINT8-RF): rotation blocks of 256, one f32 scale per output row | Rotated in blocks of 256, int8 with one scale per row |
| down | 1152 (expert intermediate size; 18 blocks of 64) | I8-H64-RF: rotation blocks of 64, one f32 scale per output row | Written by the gate_up epilogue with one scale per 64 values, then re-scaled to one scale per row |

The down format uses h = 64, where the HINT8-RF default at K = 1152 would be h = 128. The `hint8-rf` marker records a
per-tensor h for this case ([HINT8](../formats/hint8.md)). A code comment ties the down's group to the gate_up's 64
outputs per threadgroup, and the gate_up epilogue writes them as I8-H64-B64F [INK-EXPERTS:1-8,41-42 at a14d234d]. The
epilogue's output is re-scaled to one scale per row, and then the down GEMM runs [INK-CAND
experts_i8.zig:46-51,1114-1120].

The layer choice follows the int8 preset's settings. `MOE=pf2` turns the int8 experts on. In the load-time builds,
`WIDEN_NONCORE=7` converted the first 7 non-core NVFP4 layers in index order, and the 4 MXFP8 layers converted without
counting against the 7. With the stored pack, the final build's load line says "widened 0 of WIDEN_NONCORE=0,
converted 0", because the pack already holds those layers in int8. Non-core layers get no extra copy, so layer 19 stays
NVFP4 only. With `PRECONV=ready`, the plugin builds the loop-core copies once after load and keeps them across requests.
The plugin prices that copy at 12,276.4 MB, which brings the served weights to 33.71 GB, or 10.2 bpw-equivalent
(derived).

## Appendix F. The stacks in full

This appendix lists the differences between the Inkling stacks of section 5, their bits per weight and their drafters.
AFF8 computes in bf16, so it gets no int8 compute rate. The int8 Q·Kᵀ of the HINT8 stack in prompt attention has no
rotation and so is not HINT8.

Table F1. The stacks. The trunk is the transformer layers without the routed experts. Our run files call the builtin
c959f2c9 release "original" and stock 2d08bf86 "start".

| | Release, stock 2d08bf86 | Release, builtin c959f2c9 | AFF8 | HINT8 · 6.5bpw | Exact preset (section 5.3) |
|---|---|---|---|---|---|
| Server | mlx-serve main 2d08bf86, unmodified | Our mlx-serve build c959f2c9 | The same build | Stock mlx-serve main 3834a064 | Stock mlx-serve main 3834a064 |
| Runner | Builtin `inkling2` | Builtin `inkling2` | Builtin, `TRUNK_Q8=1` | Plugin `inkling2_hint8` ccd23a9f, TurboNAX 48f8e17b, int8 preset | The same plugin, exact preset |
| Pack | The release | The release with the DFlash2 folder | The same | The stored `hint8-rf` pack | The release with the DFlash2 folder |
| Trunk and head | BF16 | BF16 | Affine 8-bit, group 64, W8A16 | HINT8-RF (int8 × int8 from 9 rows) | BF16 |
| Embedding | BF16 | BF16 | Affine 8-bit, group 64 | BF16 | BF16 |
| Routed experts | As shipped | As shipped | As shipped | 11 layers HINT8-RF, 13 as shipped, loop-core int8 copy (Appendix E) | As shipped |
| Prompt attention | BF16 | BF16 | BF16 | Q·Kᵀ in int8 from 256 rows; P·V bf16 | BF16 |
| Drafter | Bundled MTP head, BF16 | DFlash2, affine 8-bit | DFlash2, affine 8-bit | DFlash2, affine 4-bit | DFlash2, 8-bit |

A fourth release stack, "Release, stock 3834a064 (+ logits-dump commit)", served the release with the builtin runner's
defaults on stock mlx-serve 3834a064 plus our logits-dump commit 8aab5325. It ran only the KLD of Table 7 (Appendix G).
The exact preset serves the release pack unchanged, with its BF16 trunk and its experts as shipped.

The int8 preset's settings line in every serve log of the final sweep marks these settings as lossy: `TRUNK=cached`,
`LM_HEAD=cached`, `MOE=pf2`, `DFLASH_BITS=4`, `RELNAX_Q8=31` with `PREP_Q8=2` (prompt Q·Kᵀ in int8), `ROUTER_BF16`,
`GATE_IO_BF16`, `GATE_NAX_BF16`, `BLK_BF16`, `GATE_FP16`, `GATE_NO_BOTH`, `GATE_INLINE` and `MOE_B64_V2=5`. Five of
them (`ROUTER_BF16`, `GATE_IO_BF16`, `GATE_NAX_BF16`, `BLK_BF16` and `GATE_FP16`) run in 16 bits some intermediates
that the builtin runner keeps in f32. We have not traced what the last three change. The same line lists no
nondeterministic setting. The vision tower and the KV cache stay BF16 in every stack.

Table F2. Bits per weight, which is 8 times the stored bytes, scales included, over 26,388,641,280 logical weights,
without drafters. The release bytes come from its safetensors header. The HINT8 bytes come from the stored pack's index.
The AFF8 bytes are computed from the builtin runner's formulas.

| Composition | Weight bytes (GB) | bpw | bpw without the vision tower |
|---|---:|---:|---:|
| The release pack | 19.53 | 5.919 | 5.796 |
| AFF8, converted at load | 18.05 | 5.473 | 5.344 |
| The stored HINT8 pack (HINT8 · 6.5bpw) | 21.44 (21,438,457,504 B) | 6.499 | 6.383 |
| HINT8 as served, with the loop-core int8 copy | 33.71 | 10.22 | Not measured |

Only the release's trunk, embedding, LM head and vision tower are BF16; its experts hold NVFP4 and MXFP8. The HINT8 pack
is larger than the release because it widens 7 NVFP4 expert layers (4.5 bits per weight) to int8 (8 bits). That adds
3.14 GB, more than the int8 trunk and head save (1.11 GB) and the MXFP8 layers save (0.12 GB), derived from the
per-class byte counts. The served figure is the pack plus the plugin's 12,276.4 MB price for the loop-core copy.

Table F3. The drafter of each stack, as served. The bpw column covers the drafter's own tensors.

| Stack | Drafter | Projections as served | Drafter bpw |
|---|---|---|---:|
| Release, stock 2d08bf86 | The release's bundled MTP head (`mtp.safetensors`) | BF16, kept as stored | 16.0 |
| Release, builtin c959f2c9; AFF8 | DFlash2, the `drafter/` folder of `ddalcu/Inkling-2-Mini-MLX-8bit` | Affine 8-bit, group 64 | 10.27 |
| HINT8 · 6.5bpw | DFlash2, the same file | Affine 4-bit, group 64; conv projections, selector and codebooks BF16 | 7.43 |
| oMLX 0.8.5 | The release's bundled MTP head (oMLX calls it DSpark) | `layers.*` linears affine 8-bit, group 64; the rest BF16 | 9.82 |

The drafter changes acceptance and speed, not the prompt-pass KLD. A decode gain of HINT8 against stock mlx-serve or
oMLX therefore mixes int8 with a different drafter. Only the comparison with the builtin c959f2c9 release keeps the
drafter model the same, and even there its bits differ. In HINT8, a verify's result also depends on how its rows are
grouped, so the drafter can change HINT8's greedy text as well.

## Appendix G. KLD method and run facts

This appendix gives the run facts behind Table 7 (section 5.5).

The method is our port of llama.cpp's `perplexity --kl-divergence` in our test harness. It scores the second half of
each of 38 chunks of 8,192 tokens of wiki.test.raw (155,610 positions) over the full vocabulary. Each chunk goes to the
server as one completion request with `max_tokens=1`, and the harness reads the server's dump of the prompt logits. The
prefix cache is off. "Same top token" is the share of positions where both models rank the same token first.

The reference is the file `release-bf16-ctx8192.kld` (sha256 505e470b…), which the builtin runner of build c959f2c9
made from the release on 2026-12-05. Its perplexity on the scored positions is 5.573825 ± 0.032471. Every row below
scores against that one file.

Table G1. Every Inkling KLD against the BF16 reference, measured by us on box 2. Values are as recorded.

| Stack | Build | Date (UTC) | Mean KLD ± SE | Same top token ± SE (%) | PPL ratio ± SE |
|---|---|---|---:|---:|---:|
| Release, stock 3834a064 (+ logits-dump commit), builtin runner defaults | Stock mlx-serve 3834a064 with commit 8aab5325 | 2026-12-08 21:41 to 21:48 | 0.002205 ± 0.000027 | 98.132 ± 0.034 | 1.000221 ± 0.000219 |
| AFF8 | Build c959f2c9 | 2026-12-05 | 0.002636 ± 0.000027 | 97.962 ± 0.036 | 1.000267 ± 0.000240 |
| HINT8 · 6.5bpw (stored pack) | Plugin ccd23a9f, TurboNAX 48f8e17b, on the same dump build of 3834a064 (with commit 8aab5325) | 2026-12-08 21:48 to 21:54 | 0.003198 ± 0.000024 | 97.665 ± 0.038 | 1.000535 ± 0.000257 |
| HINT8, load-time conversion | Plugin 9396e900, TurboNAX afdb3be6, build c959f2c9 | 2026-12-06 23:05 to 23:11 | 0.003198 ± 0.000024 | 97.665 ± 0.038 | 1.000535 ± 0.000257 |
| HINT8, load-time conversion, nondeterministic expert sum | Plugin a14d234d, TurboNAX 9bc450b, build c959f2c9 | 2026-12-05 18:14 to 18:20 | 0.003223 ± 0.000027 | 97.726 ± 0.038 | 1.000707 ± 0.000257 |

The dump build is stock mlx-serve 3834a064 plus one 41-line commit (8aab5325) that adds the prompt-logits dump. That
commit changes only `logprobs.zig` and `env.zig`, and it does nothing unless the dump is turned on. Earlier drafts of
this report and the model card of our published HINT8 Inkling pack called this reference "the 5.9bpw release". It is
the BF16 reference: the release checkpoint, with its BF16 trunk and its experts as shipped in NVFP4 and MXFP8, run by
our build c959f2c9 of mlx-serve's builtin Inkling runner. Inkling 2 Mini has no all-16-bit checkpoint. A newer build of
the same runner differs from it by 0.002205.

All rows score the same positions, so a paired error would likely be smaller than the independent SEs above; we did not
compute it. HINT8's mean KLD is 1.21 times AFF8's and 1.45 times that of the release on stock 3834a064 (derived). Each
KLD prompt ran as one step of 8,192 rows, so the loop-core int8 copies served the scored positions, and no draft or
verify step ran. In decode, the routed experts read NVFP4 at 37 of the 48 layer visits (the loop core's 36 and layer
19's one), while the trunk reads int8 at all 48. The nondeterministic sum of plugin a14d234d runs only on steps of 2 to
64 rows and on one-row verify steps, so it did not run in its KLD either (Appendix K).

oMLX is not in Table G1, because its server cannot dump full-vocabulary prompt logits.

## Appendix H. EvalPlus run facts

This appendix gives the run facts behind Table 8 (section 5.5). All runs used EvalPlus 0.3.1, greedy decoding,
max_tokens 16,384, a 32,768-token context, thinking on and the drafter on as served, on build c959f2c9. The release and
AFF8 were generated on 2026-12-05 and scored on 2026-12-05/06. HINT8 plugin 9396e900 was generated and scored from
2026-12-06 23:51 to 2026-12-07 00:52 UTC. The final build ccd23a9f has not run EvalPlus. Its KLD matches 9396e900's
in every printed digit (Appendix G), but its greedy sweep texts differ from 9396e900's at all 11 sizes.

Table H1. Per-problem flips against the builtin release, written as pass to fail / fail to pass, same runs.

| Stack | HumanEval | HumanEval+ | MBPP | MBPP+ |
|---|---:|---:|---:|---:|
| AFF8 | 7 / 5 | 6 / 4 | 10 / 9 | 14 / 15 |
| HINT8, plugin 9396e900 | 6 / 2 | 5 / 2 | 9 / 6 | 16 / 14 |

As pass rates (derived), the release scored 95.1%, 92.7%, 93.1% and 76.2% on HumanEval, HumanEval+, MBPP and MBPP+.
AFF8 scored 93.9%, 91.5%, 92.9% and 76.5%, and HINT8 plugin 9396e900 scored 92.7%, 90.9%, 92.3% and 75.7%. Every
request was served (164 of 164 and 378 of 378), and each run passed the harness's validity check.

The release repeats its greedy text exactly (Table J4), so the AFF8 flips come from changes in arithmetic, not from
chance in one run. AFF8 flipped 12 HumanEval problems for a net change of 2, so a net change of 1 to 4 problems is not
evidence of a quality loss. Empty replies were 8 of the release's 8 HumanEval failures, 10 of AFF8's 10 and 11 of
HINT8's 12. In MBPP they were 15 of the release's 26 failures, 16 of AFF8's 27 and 18 of HINT8's 29. One HumanEval reply
in each stack, and 5 (release), 4 (AFF8) and 6 (HINT8) MBPP replies, ended with a finish reason other than "stop". We
have not read these replies.

## Appendix I. Drafting

This appendix gives the drafting data behind section 5.2. Three numbers from the server's `[spec-stats]` lines describe
drafting. Drafted per round is proposed tokens over verify rounds. The hit rate is accepted drafts over proposed
tokens. Tokens per round is 1 + accepted drafts over rounds, because each round also gives one token of its own.

With greedy decoding, HINT8 · 6.5bpw proposed 7 tokens every round and accepted 56.8% to 75.5% of them, for 4.97 to 6.29
tokens per round from 1K to 1M (Table J3). With card sampling it proposed 5 per round. The builtin release proposed the
same counts and accepted 57.9% to 72.1% in greedy mode (Table I1). These numbers depend on the drafter, the server
build's round policy and the main model together, so they do not compare quantization. HINT8 runs its drafter at 4 bits
and feeds it an int8 LM head.

Three facts limit what Table I1 shows. The builtin release's drafted per round is a policy setting of its stored round
ladder; the final HINT8 build instead timed its rounds at each boot, because stock mlx-serve stores no ladder. Stock
2d08bf86's hit rate counts only the steps where it drafted. It also ran 79,963 decode steps without a draft, beside its
36,136 rounds, over its 88 runs. Some of the builtin release's rounds copied a draft from earlier text (8,570 of its
105,398 rounds), while stock had none.

<details>
<summary>Tables I1 and I2: drafting of the two release stacks at every size, and acceptance by draft position</summary>

Table I1. Drafting in the release sweeps of Appendix J, every size, mean of 4 runs per cell, measured by us on box 1,
2026-12-05/06. "Builtin" is the stack "Release, builtin c959f2c9" and "Stock" is "Release, stock 2d08bf86". Card is
temperature 1.0, top-p 1.0.

| Prompt tokens | Mode | Builtin: drafted per round | Builtin: hit rate (%) | Builtin: tokens per round | Stock: drafted per round | Stock: hit rate (%) | Stock: tokens per round |
|---|---|---:|---:|---:|---:|---:|---:|
| 1K | greedy | 7.00 | 58.0 | 5.06 | 4.76 | 73.1 | 4.48 |
| 2K | greedy | 7.00 | 63.6 | 5.45 | 5.16 | 76.2 | 4.94 |
| 4K | greedy | 7.00 | 72.1 | 6.05 | 5.21 | 76.8 | 5.00 |
| 8K | greedy | 7.00 | 58.3 | 5.08 | 5.08 | 76.4 | 4.88 |
| 16K | greedy | 7.00 | 66.9 | 5.68 | 4.82 | 74.8 | 4.61 |
| 32K | greedy | 7.00 | 57.9 | 5.06 | 5.45 | 78.3 | 5.27 |
| 64K | greedy | 7.00 | 59.7 | 5.18 | 5.99 | 78.5 | 5.70 |
| 128K | greedy | 7.00 | 60.6 | 5.24 | 5.62 | 80.9 | 5.55 |
| 256K | greedy | 7.00 | 58.3 | 5.08 | 5.91 | 82.8 | 5.89 |
| 512K | greedy | 7.00 | 61.1 | 5.28 | 5.91 | 80.7 | 5.76 |
| 1M | greedy | 7.00 | 63.4 | 5.44 | 6.41 | 89.4 | 6.73 |
| 1K | card | 5.00 | 59.8 | 3.99 | 4.33 | 72.0 | 4.12 |
| 2K | card | 5.00 | 57.2 | 3.86 | 4.35 | 72.9 | 4.17 |
| 4K | card | 5.00 | 57.9 | 3.89 | 5.12 | 71.8 | 4.68 |
| 8K | card | 5.00 | 62.5 | 4.13 | 4.92 | 71.9 | 4.54 |
| 16K | card | 5.00 | 65.3 | 4.26 | 4.92 | 70.2 | 4.46 |
| 32K | card | 5.00 | 59.0 | 3.95 | 5.47 | 69.2 | 4.79 |
| 64K | card | 5.00 | 55.9 | 3.79 | 5.78 | 73.5 | 5.24 |
| 128K | card | 5.00 | 59.1 | 3.96 | 5.71 | 73.8 | 5.21 |
| 256K | card | 5.00 | 55.2 | 3.75 | 5.75 | 80.4 | 5.62 |
| 512K | card | 5.00 | 61.1 | 4.05 | 6.01 | 79.7 | 5.79 |
| 1M | card | 5.00 | 64.6 | 4.23 | 5.57 | 73.1 | 5.07 |

Table I2. Acceptance by draft position, which is the share of the rounds reaching position i in which position i was
accepted. These rates are conditional. Each value is the mean of 4 runs, and the builtin release's card rounds have only
5 positions. HINT8's values per position are in the sweep's records and are not tabulated here.

| Prompt tokens | Mode | Release, builtin c959f2c9 (DFlash2, 8-bit), positions 1 to 7 | Release, stock 2d08bf86 (bundled MTP head), positions 1 to 7 |
|---|---|---|---|
| 1K | greedy | 0.92 / 0.86 / 0.85 / 0.83 / 0.79 / 0.84 / 0.85 | 0.89 / 0.86 / 0.90 / 0.88 / 0.90 / 0.86 / 0.88 |
| 2K | greedy | 0.94 / 0.89 / 0.87 / 0.87 / 0.83 / 0.85 / 0.84 | 0.90 / 0.91 / 0.91 / 0.89 / 0.89 / 0.86 / 0.92 |
| 4K | greedy | 0.97 / 0.93 / 0.89 / 0.89 / 0.88 / 0.88 / 0.90 | 0.91 / 0.92 / 0.90 / 0.91 / 0.91 / 0.85 / 0.88 |
| 8K | greedy | 0.93 / 0.86 / 0.85 / 0.81 / 0.82 / 0.85 / 0.86 | 0.92 / 0.91 / 0.90 / 0.90 / 0.90 / 0.88 / 0.90 |
| 16K | greedy | 0.93 / 0.91 / 0.88 / 0.85 / 0.88 / 0.89 / 0.89 | 0.87 / 0.90 / 0.90 / 0.90 / 0.88 / 0.90 / 0.89 |
| 32K | greedy | 0.91 / 0.86 / 0.85 / 0.83 / 0.82 / 0.82 / 0.86 | 0.92 / 0.91 / 0.91 / 0.91 / 0.91 / 0.90 / 0.89 |
| 64K | greedy | 0.92 / 0.88 / 0.86 / 0.85 / 0.80 / 0.82 / 0.86 | 0.92 / 0.91 / 0.92 / 0.92 / 0.94 / 0.89 / 0.88 |
| 128K | greedy | 0.92 / 0.88 / 0.85 / 0.86 / 0.83 / 0.78 / 0.83 | 0.93 / 0.92 / 0.93 / 0.93 / 0.92 / 0.91 / 0.92 |
| 256K | greedy | 0.92 / 0.88 / 0.87 / 0.78 / 0.79 / 0.84 / 0.85 | 0.96 / 0.95 / 0.94 / 0.92 / 0.94 / 0.91 / 0.90 |
| 512K | greedy | 0.92 / 0.87 / 0.87 / 0.84 / 0.88 / 0.82 / 0.85 | 0.96 / 0.95 / 0.91 / 0.94 / 0.92 / 0.90 / 0.85 |
| 1M | greedy | 0.93 / 0.90 / 0.87 / 0.84 / 0.86 / 0.85 / 0.89 | 0.98 / 0.98 / 0.96 / 0.95 / 0.95 / 0.93 / 0.95 |
| 1K | card | 0.89 / 0.82 / 0.79 / 0.74 / 0.79 | 0.83 / 0.87 / 0.89 / 0.90 / 0.88 / 0.87 / 0.88 |
| 2K | card | 0.89 / 0.81 / 0.77 / 0.74 / 0.73 | 0.84 / 0.88 / 0.90 / 0.89 / 0.90 / 0.89 / 0.89 |
| 4K | card | 0.88 / 0.82 / 0.78 / 0.73 / 0.76 | 0.88 / 0.89 / 0.87 / 0.89 / 0.89 / 0.84 / 0.88 |
| 8K | card | 0.90 / 0.84 / 0.79 / 0.76 / 0.76 | 0.86 / 0.87 / 0.89 / 0.90 / 0.89 / 0.89 / 0.85 |
| 16K | card | 0.91 / 0.88 / 0.81 / 0.79 / 0.79 | 0.84 / 0.87 / 0.87 / 0.90 / 0.89 / 0.87 / 0.89 |
| 32K | card | 0.89 / 0.83 / 0.79 / 0.72 / 0.80 | 0.86 / 0.87 / 0.88 / 0.89 / 0.89 / 0.86 / 0.85 |
| 64K | card | 0.89 / 0.79 / 0.76 / 0.73 / 0.74 | 0.91 / 0.90 / 0.91 / 0.90 / 0.89 / 0.86 / 0.88 |
| 128K | card | 0.89 / 0.82 / 0.79 / 0.76 / 0.78 | 0.91 / 0.90 / 0.91 / 0.89 / 0.90 / 0.86 / 0.91 |
| 256K | card | 0.88 / 0.81 / 0.76 / 0.68 / 0.73 | 0.93 / 0.92 / 0.93 / 0.95 / 0.93 / 0.93 / 0.91 |
| 512K | card | 0.90 / 0.83 / 0.78 / 0.77 / 0.77 | 0.91 / 0.92 / 0.93 / 0.93 / 0.94 / 0.92 / 0.91 |
| 1M | card | 0.91 / 0.85 / 0.80 / 0.80 / 0.79 | 0.87 / 0.90 / 0.88 / 0.89 / 0.92 / 0.94 / 0.91 |

</details>

## Appendix J. The Inkling sweeps: procedure, every size and every run

This appendix gives the procedure and the data behind Tables 4 and 6. Tables J1, J2 and J4 hold the two release stacks,
and Tables J3 and J5 hold HINT8 · 6.5bpw. Table J6 gives the time per round of the builtin release and HINT8.

### J.1 Procedure

Each sweep used one code task built to each size, from 1,024 prompt tokens (1K) to 524,288 (512K), doubling, and then
1,032,192 (1M, which is 1,048,576 less 16,384 for the output). Each size ran greedy and card sampling (temperature 1.0,
top-p 1.0, no top-k), with seeds 1234, 1234, 4321 and 4321. Every run had a fresh server, max_tokens 16,384, drafting on
as served, and a wait until the chip was below 40 °C. Prefill is the server's prompt tokens over its prompt time. Decode
is the client's output tokens over the time after the first token. TTFT and wall time are client times. Peak memory is
the server's peak footprint in GB (10⁹ bytes).

The two release stacks ran on box 1 from 2026-12-05 19:40 to 2026-12-06 12:19 UTC, with our harness at llm-test-infra
af9eb165. All 176 runs were valid. The builtin c959f2c9 stack read a stored round ladder. Stock 2d08bf86 served the
release with thinking off by default, but its runs still reasoned (736 of 1,777 tokens at 1K greedy, for example), so
its decode text differs from the thinking-on stacks. Its prefill and TTFT are not affected.

HINT8 · 6.5bpw ran on box 2 on 2026-12-08 (UTC), with plugin ccd23a9f, TurboNAX 48f8e17b and stock mlx-serve 3834a064
(server sha256 c5118dbc…, plugin dylib sha256 d9060f09…). The harness was llm-test-infra ce932e56. Stock mlx-serve
stores no round ladder, so the server timed its rounds at each boot, after an unmeasured fit step of 4 long requests and
an unmeasured warm-up. We voided run 1 of the 4K greedy cell (seed 1234), a cold first run at a new size that prefilled
at 7,770 tok/s against 13,519 to 13,690 for the other three. It ran again alone with the same seed and settings
(llm-test-infra 6a9b1088), prefilled at 13,686 tok/s and wrote the same text. The tables use the re-run, so they hold 88
valid runs, all of which ended with finish reason "stop".

Box 1 and box 2 are two M5 Ultra 512 GB machines with macOS 27.2.1. Our procedure counts two boxes of one model and
configuration as one machine for sweeps and published comparisons, and it runs both arms of an A/B on one box.

### J.2 What the sweeps show beyond Tables 4 and 6

Stock 2d08bf86 is not a quantization baseline, because it differs from the builtin release in the server build, the
MLX version (0.32.5 against 0.33.0), the drafter and the thinking default. The builtin release was faster than stock at
every size. At 1M greedy it prefilled 1,443 tok/s and decoded 76.18 tok/s, against 412.4 and 19.15. We have not split
that gap.

In the HINT8 sweep, the 4 greedy runs at each of the 11 sizes gave one text per size, and each pair of card runs with
the same seed gave one text. The builtin release also gave one greedy text per size. Stock's greedy text changed between
some of its runs at every size, for a reason we have not traced.

HINT8's greedy decode rate was below the builtin release's at 2K, 4K and 16K, by 5.4%, 13.4% and 3.4%, and 8.0% to
33.5% above it at the other sizes (derived from Tables J1 and J3). At those three sizes HINT8's rounds were shorter
(Table J6), but it accepted fewer of its drafts: 57.1% against 63.6%, 58.2% against 72.1% and 61.3% against 66.9%.
Decode rate is tokens per round over time per round, so the lower acceptance outweighed the shorter rounds there.

The stacks wrote texts of different lengths, so wall time does not compare them. HINT8's peak memory was 9.0 to 13.3 GB
above the builtin release's in greedy runs and 8.9 to 13.1 GB in card runs (derived from Tables J1 to J3).

### J.3 Every size

<details>
<summary>Tables J1 to J3: every size, the two release stacks, then HINT8</summary>

Table J1. The release stacks, greedy, every size, mean of 4 runs, "builtin c959f2c9 / stock 2d08bf86", measured by us
on box 1, 2026-12-05/06.

| Prompt tokens | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Hit rate (%) | Peak memory (GB) |
|---|---:|---:|---:|---:|---:|---:|
| 1K | 4,830 / 3,575 | 225.2 / 163.5 | 0.297 / 0.330 | 18.02 / 12.25 | 58.0 / 73.1 | 24.8 / 22.8 |
| 2K | 6,183 / 4,538 | 241.5 / 179.1 | 0.380 / 0.500 | 13.50 / 15.83 | 63.6 / 76.2 | 24.8 / 23.3 |
| 4K | 7,170 / 5,091 | 264.9 / 186.8 | 0.625 / 0.857 | 13.36 / 12.23 | 72.1 / 76.8 | 26.3 / 25.5 |
| 8K | 7,834 / 5,231 | 223.0 / 178.3 | 1.13 / 1.62 | 25.75 / 14.37 | 58.3 / 76.4 | 29.4 / 29.8 |
| 16K | 7,370 / 4,858 | 244.2 / 150.3 | 2.29 / 3.43 | 17.86 / 21.68 | 66.9 / 74.8 | 33.0 / 32.7 |
| 32K | 7,414 / 4,186 | 209.0 / 145.7 | 4.50 / 7.89 | 36.28 / 31.55 | 57.9 / 78.3 | 31.9 / 32.9 |
| 64K | 6,681 / 3,252 | 200.3 / 128.1 | 9.90 / 20.23 | 38.59 / 38.75 | 59.7 / 78.5 | 33.0 / 34.4 |
| 128K | 5,516 / 2,235 | 183.5 / 74.80 | 23.88 / 58.75 | 49.35 / 126.9 | 60.6 / 80.9 | 35.0 / 37.5 |
| 256K | 4,014 / 1,364 | 149.7 / 56.31 | 65.45 / 192.3 | 92.55 / 239.4 | 58.3 / 82.8 | 39.4 / 43.9 |
| 512K | 2,542 / 763.9 | 114.8 / 30.60 | 206.5 / 686.6 | 268.3 / 747.1 | 61.1 / 80.7 | 48.0 / 56.0 |
| 1M | 1,443 / 412.4 | 76.18 / 19.15 | 715.6 / 2,504 | 772.5 / 2,654 | 63.4 / 89.4 | 65.4 / 78.2 |

Table J2. The release stacks, card sampling, same layout as Table J1.

| Prompt tokens | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Hit rate (%) | Peak memory (GB) |
|---|---:|---:|---:|---:|---:|---:|
| 1K | 4,802 / 3,582 | 188.1 / 135.4 | 0.265 / 0.335 | 32.88 / 26.98 | 59.8 / 72.0 | 24.8 / 23.4 |
| 2K | 6,145 / 4,526 | 182.4 / 143.4 | 0.393 / 0.502 | 31.69 / 27.64 | 57.2 / 72.9 | 24.8 / 23.4 |
| 4K | 7,199 / 5,087 | 183.3 / 153.7 | 0.633 / 0.855 | 30.21 / 15.27 | 57.9 / 71.8 | 26.3 / 25.5 |
| 8K | 7,811 / 5,229 | 192.2 / 147.3 | 1.11 / 1.62 | 31.59 / 20.96 | 62.5 / 71.9 | 29.4 / 29.8 |
| 16K | 7,633 / 4,866 | 195.8 / 131.2 | 2.21 / 3.42 | 28.82 / 29.69 | 65.3 / 70.2 | 33.0 / 32.7 |
| 32K | 7,416 / 4,188 | 173.5 / 117.9 | 4.50 / 7.89 | 45.44 / 29.05 | 59.0 / 69.2 | 31.8 / 32.9 |
| 64K | 6,682 / 3,251 | 155.9 / 106.0 | 9.89 / 20.23 | 56.02 / 44.39 | 55.9 / 73.5 | 32.9 / 34.4 |
| 128K | 5,510 / 2,233 | 145.9 / 72.39 | 23.89 / 58.80 | 68.39 / 115.7 | 59.1 / 73.8 | 35.1 / 37.4 |
| 256K | 4,013 / 1,364 | 115.8 / 49.45 | 65.47 / 192.3 | 111.2 / 268.6 | 55.2 / 80.4 | 39.3 / 43.9 |
| 512K | 2,542 / 764.0 | 91.64 / 29.59 | 206.4 / 686.5 | 261.9 / 798.1 | 61.1 / 79.7 | 48.0 / 56.1 |
| 1M | 1,443 / 412.4 | 60.50 / 18.12 | 715.5 / 2,503 | 811.8 / 2,738 | 64.6 / 73.1 | 65.1 / 78.6 |

Table J3. HINT8 · 6.5bpw, every size, mean of 4 runs, measured by us on box 2, 2026-12-08, rounded to 4 significant
digits. The first table is greedy and the second is card sampling, whose 4 runs use two seeds, so two texts mean one
text per seed.

| Prompt tokens | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Hit rate (%) | Tokens per round | Drafted per round | Peak memory (GB) | Output tokens (mean) | Distinct texts in 4 runs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1K | 7,695 | 245.5 | 0.20 | 17.94 | 61.6 | 5.31 | 7.00 | 37.4 | 4,355 | 1 |
| 2K | 11,610 | 228.5 | 0.22 | 21.50 | 57.1 | 5.00 | 7.00 | 38.1 | 4,862 | 1 |
| 4K | 13,640 | 229.4 | 0.34 | 29.34 | 58.2 | 5.08 | 7.00 | 39.5 | 6,651 | 1 |
| 8K | 14,600 | 240.9 | 0.60 | 16.55 | 62.1 | 5.35 | 7.00 | 41.9 | 3,841 | 1 |
| 16K | 13,920 | 235.8 | 1.22 | 18.30 | 61.3 | 5.29 | 7.00 | 42.0 | 4,026 | 1 |
| 32K | 12,620 | 249.2 | 2.65 | 17.11 | 68.9 | 5.82 | 7.00 | 42.7 | 3,605 | 1 |
| 64K | 10,760 | 240.1 | 6.18 | 37.25 | 70.2 | 5.92 | 7.00 | 43.7 | 7,461 | 1 |
| 128K | 8,226 | 220.6 | 16.01 | 32.51 | 69.3 | 5.85 | 7.00 | 46.0 | 3,641 | 1 |
| 256K | 5,474 | 193.6 | 48.03 | 75.45 | 72.9 | 6.10 | 7.00 | 50.5 | 5,310 | 1 |
| 512K | 3,229 | 153.3 | 162.6 | 192.4 | 75.5 | 6.29 | 7.00 | 59.3 | 4,565 | 1 |
| 1M | 1,780 | 84.84 | 580.2 | 642.2 | 56.8 | 4.97 | 7.00 | 76.5 | 5,257 | 1 |

| Prompt tokens | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Hit rate (%) | Tokens per round | Drafted per round | Peak memory (GB) | Output tokens (mean) | Distinct texts in 4 runs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1K | 7,681 | 196.6 | 0.19 | 33.88 | 61.2 | 4.05 | 5.00 | 37.4 | 6,362 | 2 |
| 2K | 11,610 | 178.0 | 0.22 | 47.62 | 54.0 | 3.70 | 5.00 | 37.9 | 8,338 | 2 |
| 4K | 13,680 | 196.1 | 0.34 | 18.34 | 62.0 | 4.10 | 5.00 | 39.3 | 3,554 | 2 |
| 8K | 14,590 | 190.8 | 0.60 | 27.70 | 60.2 | 4.01 | 5.00 | 41.8 | 5,168 | 2 |
| 16K | 13,890 | 186.1 | 1.22 | 41.34 | 59.4 | 3.97 | 5.00 | 41.9 | 7,342 | 2 |
| 32K | 12,670 | 183.2 | 2.63 | 23.24 | 60.8 | 4.04 | 5.00 | 42.5 | 3,784 | 2 |
| 64K | 10,760 | 164.6 | 6.17 | 36.17 | 55.3 | 3.76 | 5.00 | 43.6 | 4,936 | 2 |
| 128K | 8,213 | 148.7 | 16.04 | 52.26 | 54.8 | 3.74 | 5.00 | 45.8 | 5,394 | 2 |
| 256K | 5,468 | 132.9 | 48.08 | 102.0 | 59.8 | 3.99 | 5.00 | 52.0 | 7,170 | 2 |
| 512K | 3,228 | 96.55 | 162.6 | 213.2 | 56.0 | 3.80 | 5.00 | 59.2 | 4,890 | 2 |
| 1M | 1,779 | 74.81 | 580.4 | 666.0 | 66.2 | 4.31 | 5.00 | 76.4 | 6,382 | 2 |

</details>

### J.4 Every run

<details>
<summary>Tables J4 and J5: every run of the two release stacks and of HINT8</summary>

Table J4. Every measured run of the two release stacks, measured by us on box 1, 2026-12-05/06. Values are as recorded.
"Text" is the first 8 hex digits of the output's sha256.

| Stack | Prompt tokens | Mode | Run | Seed | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Hit rate (%) | Tokens per round | Peak memory (GB) | Output tokens | Text (sha256, first 8) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Release, builtin c959f2c9 | 1K | card | 1 | 1234 | 4,790 | 175.4 | 0.280 | 34.55 | 53.8 | 3.69 | 24.8 | 6,011 | 7648ed06 |
| Release, builtin c959f2c9 | 1K | card | 2 | 1234 | 4,793 | 175.1 | 0.280 | 34.61 | 53.8 | 3.69 | 24.8 | 6,011 | 7648ed06 |
| Release, builtin c959f2c9 | 1K | card | 3 | 4321 | 4,814 | 200.8 | 0.250 | 31.20 | 65.7 | 4.28 | 24.8 | 6,214 | f42a6c02 |
| Release, builtin c959f2c9 | 1K | card | 4 | 4321 | 4,812 | 201.1 | 0.250 | 31.15 | 65.7 | 4.28 | 24.8 | 6,214 | f42a6c02 |
| Release, builtin c959f2c9 | 1K | greedy | 1 | 1234 | 4,831 | 225.6 | 0.350 | 18.04 | 58.0 | 5.06 | 24.8 | 3,992 | 1019b5c2 |
| Release, builtin c959f2c9 | 1K | greedy | 2 | 1234 | 4,834 | 225.4 | 0.280 | 17.99 | 58.0 | 5.06 | 24.8 | 3,992 | 1019b5c2 |
| Release, builtin c959f2c9 | 1K | greedy | 3 | 4321 | 4,827 | 225.0 | 0.280 | 18.02 | 58.0 | 5.06 | 24.8 | 3,992 | 1019b5c2 |
| Release, builtin c959f2c9 | 1K | greedy | 4 | 4321 | 4,829 | 224.8 | 0.280 | 18.03 | 58.0 | 5.06 | 24.8 | 3,992 | 1019b5c2 |
| Release, builtin c959f2c9 | 2K | card | 1 | 1234 | 6,166 | 177.1 | 0.400 | 40.00 | 54.9 | 3.74 | 24.8 | 7,014 | 7be5d5ed |
| Release, builtin c959f2c9 | 2K | card | 2 | 1234 | 6,125 | 176.5 | 0.410 | 40.14 | 54.9 | 3.74 | 24.8 | 7,014 | 7be5d5ed |
| Release, builtin c959f2c9 | 2K | card | 3 | 4321 | 6,148 | 188.2 | 0.380 | 23.30 | 59.6 | 3.98 | 24.8 | 4,313 | 5fa3ac11 |
| Release, builtin c959f2c9 | 2K | card | 4 | 4321 | 6,142 | 188.0 | 0.380 | 23.32 | 59.6 | 3.98 | 24.8 | 4,313 | 5fa3ac11 |
| Release, builtin c959f2c9 | 2K | greedy | 1 | 1234 | 6,166 | 241.4 | 0.380 | 13.50 | 63.6 | 5.45 | 24.8 | 3,163 | ebcd181c |
| Release, builtin c959f2c9 | 2K | greedy | 2 | 1234 | 6,190 | 241.8 | 0.380 | 13.48 | 63.6 | 5.45 | 24.8 | 3,163 | ebcd181c |
| Release, builtin c959f2c9 | 2K | greedy | 3 | 4321 | 6,187 | 241.4 | 0.380 | 13.50 | 63.6 | 5.45 | 24.8 | 3,163 | ebcd181c |
| Release, builtin c959f2c9 | 2K | greedy | 4 | 4321 | 6,188 | 241.3 | 0.380 | 13.50 | 63.6 | 5.45 | 24.8 | 3,163 | ebcd181c |
| Release, builtin c959f2c9 | 4K | card | 1 | 1234 | 7,130 | 175.2 | 0.650 | 31.17 | 54.3 | 3.71 | 26.3 | 5,349 | c90d6e60 |
| Release, builtin c959f2c9 | 4K | card | 2 | 1234 | 7,146 | 175.3 | 0.650 | 31.15 | 54.3 | 3.71 | 26.3 | 5,349 | c90d6e60 |
| Release, builtin c959f2c9 | 4K | card | 3 | 4321 | 7,337 | 191.2 | 0.610 | 29.26 | 61.5 | 4.07 | 26.3 | 5,479 | 9355cc69 |
| Release, builtin c959f2c9 | 4K | card | 4 | 4321 | 7,182 | 191.3 | 0.620 | 29.26 | 61.5 | 4.07 | 26.3 | 5,479 | 9355cc69 |
| Release, builtin c959f2c9 | 4K | greedy | 1 | 1234 | 7,136 | 264.8 | 0.630 | 13.37 | 72.1 | 6.05 | 26.3 | 3,375 | 9d333cdc |
| Release, builtin c959f2c9 | 4K | greedy | 2 | 1234 | 7,152 | 264.8 | 0.630 | 13.37 | 72.1 | 6.05 | 26.3 | 3,375 | 9d333cdc |
| Release, builtin c959f2c9 | 4K | greedy | 3 | 4321 | 7,199 | 264.7 | 0.620 | 13.37 | 72.1 | 6.05 | 26.3 | 3,375 | 9d333cdc |
| Release, builtin c959f2c9 | 4K | greedy | 4 | 4321 | 7,193 | 265.2 | 0.620 | 13.34 | 72.1 | 6.05 | 26.3 | 3,375 | 9d333cdc |
| Release, builtin c959f2c9 | 8K | card | 1 | 1234 | 7,815 | 170.1 | 1.12 | 48.57 | 53.1 | 3.66 | 29.4 | 8,066 | 5ee41c7b |
| Release, builtin c959f2c9 | 8K | card | 2 | 1234 | 7,804 | 170.1 | 1.13 | 48.56 | 53.1 | 3.66 | 29.4 | 8,066 | 5ee41c7b |
| Release, builtin c959f2c9 | 8K | card | 3 | 4321 | 7,799 | 214.3 | 1.10 | 14.62 | 72.0 | 4.60 | 29.4 | 2,894 | 824dd507 |
| Release, builtin c959f2c9 | 8K | card | 4 | 4321 | 7,824 | 214.3 | 1.10 | 14.62 | 72.0 | 4.60 | 29.4 | 2,894 | 824dd507 |
| Release, builtin c959f2c9 | 8K | greedy | 1 | 1234 | 7,826 | 222.9 | 1.13 | 25.76 | 58.3 | 5.08 | 29.4 | 5,492 | 80538a6a |
| Release, builtin c959f2c9 | 8K | greedy | 2 | 1234 | 7,814 | 223.1 | 1.13 | 25.74 | 58.3 | 5.08 | 29.4 | 5,492 | 80538a6a |
| Release, builtin c959f2c9 | 8K | greedy | 3 | 4321 | 7,816 | 223.0 | 1.13 | 25.76 | 58.3 | 5.08 | 29.4 | 5,492 | 80538a6a |
| Release, builtin c959f2c9 | 8K | greedy | 4 | 4321 | 7,879 | 223.1 | 1.12 | 25.74 | 58.3 | 5.08 | 29.4 | 5,492 | 80538a6a |
| Release, builtin c959f2c9 | 16K | card | 1 | 1234 | 7,634 | 184.1 | 2.23 | 35.68 | 60.2 | 4.01 | 33.1 | 6,161 | 18b7eea2 |
| Release, builtin c959f2c9 | 16K | card | 2 | 1234 | 7,622 | 183.9 | 2.23 | 35.72 | 60.2 | 4.01 | 33.1 | 6,161 | 18b7eea2 |
| Release, builtin c959f2c9 | 16K | card | 3 | 4321 | 7,641 | 207.5 | 2.20 | 21.95 | 70.5 | 4.52 | 33.0 | 4,093 | ea534c23 |
| Release, builtin c959f2c9 | 16K | card | 4 | 4321 | 7,636 | 207.4 | 2.20 | 21.95 | 70.5 | 4.52 | 33.0 | 4,093 | ea534c23 |
| Release, builtin c959f2c9 | 16K | greedy | 1 | 1234 | 6,572 | 244.1 | 2.55 | 18.12 | 66.9 | 5.68 | 33.1 | 3,796 | 47ef677f |
| Release, builtin c959f2c9 | 16K | greedy | 2 | 1234 | 7,639 | 244.0 | 2.20 | 17.78 | 66.9 | 5.68 | 33.0 | 3,796 | 47ef677f |
| Release, builtin c959f2c9 | 16K | greedy | 3 | 4321 | 7,623 | 244.2 | 2.21 | 17.77 | 66.9 | 5.68 | 33.1 | 3,796 | 47ef677f |
| Release, builtin c959f2c9 | 16K | greedy | 4 | 4321 | 7,648 | 244.4 | 2.20 | 17.75 | 66.9 | 5.68 | 33.0 | 3,796 | 47ef677f |
| Release, builtin c959f2c9 | 32K | card | 1 | 1234 | 7,416 | 172.1 | 4.50 | 47.54 | 58.4 | 3.92 | 31.8 | 7,410 | 6816d101 |
| Release, builtin c959f2c9 | 32K | card | 2 | 1234 | 7,416 | 172.3 | 4.50 | 47.50 | 58.4 | 3.92 | 31.8 | 7,410 | 6816d101 |
| Release, builtin c959f2c9 | 32K | card | 3 | 4321 | 7,402 | 174.8 | 4.50 | 43.36 | 59.7 | 3.98 | 31.8 | 6,792 | 9f008f17 |
| Release, builtin c959f2c9 | 32K | card | 4 | 4321 | 7,428 | 174.8 | 4.49 | 43.35 | 59.7 | 3.98 | 31.8 | 6,792 | 9f008f17 |
| Release, builtin c959f2c9 | 32K | greedy | 1 | 1234 | 7,425 | 209.1 | 4.49 | 36.26 | 57.9 | 5.06 | 32.0 | 6,638 | caad742b |
| Release, builtin c959f2c9 | 32K | greedy | 2 | 1234 | 7,398 | 208.9 | 4.51 | 36.30 | 57.9 | 5.06 | 31.8 | 6,638 | caad742b |
| Release, builtin c959f2c9 | 32K | greedy | 3 | 4321 | 7,424 | 209.0 | 4.49 | 36.28 | 57.9 | 5.06 | 32.1 | 6,638 | caad742b |
| Release, builtin c959f2c9 | 32K | greedy | 4 | 4321 | 7,409 | 208.9 | 4.50 | 36.30 | 57.9 | 5.06 | 31.8 | 6,638 | caad742b |
| Release, builtin c959f2c9 | 64K | card | 1 | 1234 | 6,680 | 160.9 | 9.90 | 49.49 | 58.3 | 3.91 | 32.9 | 6,368 | 0aa2edcc |
| Release, builtin c959f2c9 | 64K | card | 2 | 1234 | 6,670 | 160.9 | 9.91 | 49.50 | 58.3 | 3.91 | 32.9 | 6,368 | 0aa2edcc |
| Release, builtin c959f2c9 | 64K | card | 3 | 4321 | 6,701 | 150.9 | 9.87 | 62.49 | 53.5 | 3.67 | 32.9 | 7,937 | 198e9c6c |
| Release, builtin c959f2c9 | 64K | card | 4 | 4321 | 6,677 | 150.7 | 9.90 | 62.58 | 53.5 | 3.67 | 32.9 | 7,937 | 198e9c6c |
| Release, builtin c959f2c9 | 64K | greedy | 1 | 1234 | 6,691 | 200.7 | 9.89 | 38.53 | 59.7 | 5.18 | 32.9 | 5,743 | 138bcb58 |
| Release, builtin c959f2c9 | 64K | greedy | 2 | 1234 | 6,672 | 200.2 | 9.91 | 38.62 | 59.7 | 5.18 | 32.9 | 5,743 | 138bcb58 |
| Release, builtin c959f2c9 | 64K | greedy | 3 | 4321 | 6,674 | 200.2 | 9.91 | 38.62 | 59.7 | 5.18 | 32.9 | 5,743 | 138bcb58 |
| Release, builtin c959f2c9 | 64K | greedy | 4 | 4321 | 6,686 | 200.2 | 9.89 | 38.60 | 59.7 | 5.18 | 33.2 | 5,743 | 138bcb58 |
| Release, builtin c959f2c9 | 128K | card | 1 | 1234 | 5,510 | 153.5 | 23.89 | 63.17 | 63.3 | 4.17 | 35.0 | 6,028 | b5cd6717 |
| Release, builtin c959f2c9 | 128K | card | 2 | 1234 | 5,512 | 153.5 | 23.89 | 63.15 | 63.3 | 4.17 | 35.0 | 6,028 | b5cd6717 |
| Release, builtin c959f2c9 | 128K | card | 3 | 4321 | 5,512 | 138.2 | 23.89 | 73.67 | 55.0 | 3.75 | 35.3 | 6,878 | 00b9526f |
| Release, builtin c959f2c9 | 128K | card | 4 | 4321 | 5,507 | 138.4 | 23.91 | 73.58 | 55.0 | 3.75 | 35.0 | 6,878 | 00b9526f |
| Release, builtin c959f2c9 | 128K | greedy | 1 | 1234 | 5,520 | 183.7 | 23.86 | 49.30 | 60.6 | 5.24 | 35.0 | 4,674 | 30b07be2 |
| Release, builtin c959f2c9 | 128K | greedy | 2 | 1234 | 5,514 | 183.4 | 23.88 | 49.37 | 60.6 | 5.24 | 35.0 | 4,674 | 30b07be2 |
| Release, builtin c959f2c9 | 128K | greedy | 3 | 4321 | 5,518 | 183.4 | 23.87 | 49.34 | 60.6 | 5.24 | 35.0 | 4,674 | 30b07be2 |
| Release, builtin c959f2c9 | 128K | greedy | 4 | 4321 | 5,512 | 183.4 | 23.89 | 49.38 | 60.6 | 5.24 | 35.0 | 4,674 | 30b07be2 |
| Release, builtin c959f2c9 | 256K | card | 1 | 1234 | 4,015 | 117.2 | 65.44 | 108.1 | 56.1 | 3.80 | 39.4 | 4,997 | 80b882e6 |
| Release, builtin c959f2c9 | 256K | card | 2 | 1234 | 4,012 | 117.0 | 65.50 | 108.2 | 56.1 | 3.80 | 39.3 | 4,997 | 80b882e6 |
| Release, builtin c959f2c9 | 256K | card | 3 | 4321 | 4,017 | 114.4 | 65.41 | 114.3 | 54.3 | 3.71 | 39.4 | 5,590 | 61195229 |
| Release, builtin c959f2c9 | 256K | card | 4 | 4321 | 4,010 | 114.5 | 65.51 | 114.4 | 54.3 | 3.71 | 39.3 | 5,590 | 61195229 |
| Release, builtin c959f2c9 | 256K | greedy | 1 | 1234 | 4,013 | 149.6 | 65.47 | 92.58 | 58.3 | 5.08 | 39.4 | 4,057 | 906a942e |
| Release, builtin c959f2c9 | 256K | greedy | 2 | 1234 | 4,011 | 149.7 | 65.51 | 92.60 | 58.3 | 5.08 | 39.4 | 4,057 | 906a942e |
| Release, builtin c959f2c9 | 256K | greedy | 3 | 4321 | 4,014 | 149.7 | 65.45 | 92.54 | 58.3 | 5.08 | 39.3 | 4,057 | 906a942e |
| Release, builtin c959f2c9 | 256K | greedy | 4 | 4321 | 4,018 | 149.7 | 65.39 | 92.48 | 58.3 | 5.08 | 39.4 | 4,057 | 906a942e |
| Release, builtin c959f2c9 | 512K | card | 1 | 1234 | 2,541 | 85.06 | 206.5 | 279.3 | 55.2 | 3.76 | 48.0 | 6,186 | d21df83c |
| Release, builtin c959f2c9 | 512K | card | 2 | 1234 | 2,542 | 84.88 | 206.4 | 279.3 | 55.2 | 3.76 | 47.9 | 6,186 | d21df83c |
| Release, builtin c959f2c9 | 512K | card | 3 | 4321 | 2,543 | 98.32 | 206.3 | 244.4 | 67.0 | 4.35 | 48.0 | 3,743 | b257ec3d |
| Release, builtin c959f2c9 | 512K | card | 4 | 4321 | 2,541 | 98.29 | 206.5 | 244.6 | 67.0 | 4.35 | 47.9 | 3,743 | b257ec3d |
| Release, builtin c959f2c9 | 512K | greedy | 1 | 1234 | 2,543 | 114.9 | 206.4 | 268.2 | 61.1 | 5.28 | 48.0 | 7,098 | 6a1b0248 |
| Release, builtin c959f2c9 | 512K | greedy | 2 | 1234 | 2,541 | 114.9 | 206.5 | 268.3 | 61.1 | 5.28 | 48.3 | 7,098 | 6a1b0248 |
| Release, builtin c959f2c9 | 512K | greedy | 3 | 4321 | 2,543 | 114.8 | 206.4 | 268.2 | 61.1 | 5.28 | 47.9 | 7,098 | 6a1b0248 |
| Release, builtin c959f2c9 | 512K | greedy | 4 | 4321 | 2,540 | 114.8 | 206.6 | 268.4 | 61.1 | 5.28 | 48.0 | 7,098 | 6a1b0248 |
| Release, builtin c959f2c9 | 1M | card | 1 | 1234 | 1,443 | 55.59 | 715.6 | 807.8 | 57.6 | 3.88 | 65.0 | 5,128 | 5b7d638a |
| Release, builtin c959f2c9 | 1M | card | 2 | 1234 | 1,443 | 55.52 | 715.7 | 808.0 | 57.6 | 3.88 | 65.0 | 5,128 | 5b7d638a |
| Release, builtin c959f2c9 | 1M | card | 3 | 4321 | 1,444 | 65.45 | 715.3 | 815.6 | 71.6 | 4.58 | 65.0 | 6,557 | 923d730f |
| Release, builtin c959f2c9 | 1M | card | 4 | 4321 | 1,443 | 65.44 | 715.5 | 815.8 | 71.6 | 4.58 | 65.5 | 6,557 | 923d730f |
| Release, builtin c959f2c9 | 1M | greedy | 1 | 1234 | 1,443 | 76.24 | 715.6 | 772.4 | 63.4 | 5.44 | 65.6 | 4,333 | fda54dd9 |
| Release, builtin c959f2c9 | 1M | greedy | 2 | 1234 | 1,444 | 76.08 | 714.9 | 771.9 | 63.4 | 5.44 | 65.2 | 4,333 | fda54dd9 |
| Release, builtin c959f2c9 | 1M | greedy | 3 | 4321 | 1,443 | 76.19 | 715.8 | 772.6 | 63.4 | 5.44 | 65.6 | 4,333 | fda54dd9 |
| Release, builtin c959f2c9 | 1M | greedy | 4 | 4321 | 1,442 | 76.20 | 716.0 | 772.9 | 63.4 | 5.44 | 65.2 | 4,333 | fda54dd9 |
| Release, stock 2d08bf86 | 1K | card | 1 | 1234 | 3,582 | 141.8 | 0.330 | 16.89 | 72.7 | 4.38 | 23.1 | 2,347 | ccdc1999 |
| Release, stock 2d08bf86 | 1K | card | 2 | 1234 | 3,594 | 130.6 | 0.330 | 52.49 | 73.9 | 4.11 | 24.2 | 6,810 | 90cf9b75 |
| Release, stock 2d08bf86 | 1K | card | 3 | 4321 | 3,580 | 135.8 | 0.340 | 17.66 | 70.7 | 4.00 | 23.2 | 2,350 | 9acc181a |
| Release, stock 2d08bf86 | 1K | card | 4 | 4321 | 3,574 | 133.6 | 0.340 | 20.87 | 70.6 | 3.98 | 23.3 | 2,741 | d2915752 |
| Release, stock 2d08bf86 | 1K | greedy | 1 | 1234 | 3,572 | 155.2 | 0.330 | 11.79 | 69.9 | 4.13 | 22.7 | 1,777 | 459bfa9f |
| Release, stock 2d08bf86 | 1K | greedy | 2 | 1234 | 3,569 | 161.5 | 0.330 | 11.50 | 73.9 | 4.24 | 22.6 | 1,802 | 982224e9 |
| Release, stock 2d08bf86 | 1K | greedy | 3 | 4321 | 3,569 | 168.1 | 0.330 | 13.13 | 73.2 | 4.79 | 23.0 | 2,149 | a36f3fbe |
| Release, stock 2d08bf86 | 1K | greedy | 4 | 4321 | 3,590 | 169.3 | 0.330 | 12.57 | 75.2 | 4.75 | 23.0 | 2,072 | 1834b92e |
| Release, stock 2d08bf86 | 2K | card | 1 | 1234 | 4,564 | 136.2 | 0.500 | 36.78 | 72.9 | 4.13 | 23.6 | 4,943 | ae71424d |
| Release, stock 2d08bf86 | 2K | card | 2 | 1234 | 4,516 | 141.8 | 0.500 | 32.72 | 72.7 | 4.11 | 23.5 | 4,566 | 93f5c72f |
| Release, stock 2d08bf86 | 2K | card | 3 | 4321 | 4,514 | 152.1 | 0.500 | 19.34 | 73.3 | 4.23 | 23.3 | 2,865 | 43897e90 |
| Release, stock 2d08bf86 | 2K | card | 4 | 4321 | 4,509 | 143.5 | 0.510 | 21.72 | 72.8 | 4.22 | 23.3 | 3,043 | 3e2006f3 |
| Release, stock 2d08bf86 | 2K | greedy | 1 | 1234 | 4,560 | 177.1 | 0.500 | 16.63 | 75.6 | 4.88 | 23.3 | 2,854 | e25d14ed |
| Release, stock 2d08bf86 | 2K | greedy | 2 | 1234 | 4,517 | 177.3 | 0.500 | 16.61 | 75.6 | 4.88 | 23.3 | 2,854 | e25d14ed |
| Release, stock 2d08bf86 | 2K | greedy | 3 | 4321 | 4,562 | 186.2 | 0.500 | 15.16 | 77.7 | 5.20 | 23.3 | 2,730 | 9770a81d |
| Release, stock 2d08bf86 | 2K | greedy | 4 | 4321 | 4,513 | 175.8 | 0.500 | 14.94 | 76.1 | 4.79 | 23.3 | 2,536 | 1d52cf0a |
| Release, stock 2d08bf86 | 4K | card | 1 | 1234 | 5,087 | 150.0 | 0.860 | 15.94 | 71.1 | 4.56 | 25.5 | 2,261 | da0c0605 |
| Release, stock 2d08bf86 | 4K | card | 2 | 1234 | 5,072 | 163.1 | 0.860 | 15.58 | 73.8 | 4.87 | 25.5 | 2,399 | f947d9ce |
| Release, stock 2d08bf86 | 4K | card | 3 | 4321 | 5,098 | 149.0 | 0.850 | 14.85 | 69.4 | 4.57 | 25.5 | 2,084 | 3e358094 |
| Release, stock 2d08bf86 | 4K | card | 4 | 4321 | 5,092 | 152.7 | 0.850 | 14.70 | 72.9 | 4.71 | 25.5 | 2,115 | dcca5072 |
| Release, stock 2d08bf86 | 4K | greedy | 1 | 1234 | 5,087 | 188.7 | 0.860 | 14.36 | 79.9 | 5.21 | 25.5 | 2,546 | c43d4080 |
| Release, stock 2d08bf86 | 4K | greedy | 2 | 1234 | 5,082 | 188.8 | 0.860 | 13.84 | 77.4 | 5.04 | 25.5 | 2,448 | e61d0615 |
| Release, stock 2d08bf86 | 4K | greedy | 3 | 4321 | 5,089 | 184.4 | 0.860 | 10.39 | 74.5 | 4.86 | 25.5 | 1,756 | 41000472 |
| Release, stock 2d08bf86 | 4K | greedy | 4 | 4321 | 5,106 | 185.5 | 0.850 | 10.33 | 75.3 | 4.88 | 25.5 | 1,756 | 29e24666 |
| Release, stock 2d08bf86 | 8K | card | 1 | 1234 | 5,231 | 159.6 | 1.62 | 14.56 | 70.8 | 4.68 | 29.8 | 2,062 | 106399d5 |
| Release, stock 2d08bf86 | 8K | card | 2 | 1234 | 5,228 | 145.3 | 1.62 | 17.19 | 72.3 | 4.35 | 29.8 | 2,263 | 97f1edb0 |
| Release, stock 2d08bf86 | 8K | card | 3 | 4321 | 5,226 | 126.9 | 1.62 | 31.83 | 69.8 | 4.27 | 29.8 | 3,831 | d0bd5e2a |
| Release, stock 2d08bf86 | 8K | card | 4 | 4321 | 5,230 | 157.4 | 1.62 | 20.25 | 74.8 | 4.87 | 29.8 | 2,930 | 2c5ea586 |
| Release, stock 2d08bf86 | 8K | greedy | 1 | 1234 | 5,237 | 176.6 | 1.62 | 11.79 | 73.5 | 4.77 | 29.8 | 1,795 | d18e77c6 |
| Release, stock 2d08bf86 | 8K | greedy | 2 | 1234 | 5,235 | 175.0 | 1.62 | 11.74 | 73.2 | 4.71 | 29.8 | 1,769 | c6819682 |
| Release, stock 2d08bf86 | 8K | greedy | 3 | 4321 | 5,226 | 181.2 | 1.62 | 22.85 | 80.9 | 5.05 | 29.8 | 3,844 | 56a70aca |
| Release, stock 2d08bf86 | 8K | greedy | 4 | 4321 | 5,226 | 180.6 | 1.62 | 11.08 | 78.1 | 4.98 | 29.8 | 1,705 | 630166fe |
| Release, stock 2d08bf86 | 16K | card | 1 | 1234 | 4,864 | 120.9 | 3.43 | 26.94 | 67.3 | 4.27 | 32.7 | 2,842 | 26043902 |
| Release, stock 2d08bf86 | 16K | card | 2 | 1234 | 4,867 | 131.0 | 3.42 | 26.57 | 68.6 | 4.24 | 32.7 | 3,030 | d2f00443 |
| Release, stock 2d08bf86 | 16K | card | 3 | 4321 | 4,869 | 141.9 | 3.42 | 27.14 | 72.6 | 4.73 | 32.7 | 3,365 | 511537e6 |
| Release, stock 2d08bf86 | 16K | card | 4 | 4321 | 4,864 | 131.1 | 3.43 | 38.10 | 72.5 | 4.59 | 32.6 | 4,544 | 46c883c6 |
| Release, stock 2d08bf86 | 16K | greedy | 1 | 1234 | 4,866 | 155.9 | 3.42 | 24.48 | 77.2 | 4.85 | 32.6 | 3,285 | f396506f |
| Release, stock 2d08bf86 | 16K | greedy | 2 | 1234 | 4,851 | 151.4 | 3.43 | 22.37 | 74.9 | 4.63 | 32.6 | 2,867 | 9f0bc301 |
| Release, stock 2d08bf86 | 16K | greedy | 3 | 4321 | 4,867 | 150.3 | 3.42 | 20.80 | 74.9 | 4.69 | 32.7 | 2,609 | 7de4994c |
| Release, stock 2d08bf86 | 16K | greedy | 4 | 4321 | 4,846 | 143.7 | 3.44 | 19.07 | 72.2 | 4.26 | 32.7 | 2,247 | 86c6382e |
| Release, stock 2d08bf86 | 32K | card | 1 | 1234 | 4,187 | 109.1 | 7.89 | 31.73 | 70.2 | 4.84 | 32.9 | 2,601 | a3478906 |
| Release, stock 2d08bf86 | 32K | card | 2 | 1234 | 4,193 | 113.3 | 7.88 | 27.49 | 66.9 | 4.66 | 32.9 | 2,222 | 16755008 |
| Release, stock 2d08bf86 | 32K | card | 3 | 4321 | 4,181 | 120.1 | 7.90 | 34.54 | 70.0 | 4.80 | 32.9 | 3,198 | 19b1b9c8 |
| Release, stock 2d08bf86 | 32K | card | 4 | 4321 | 4,192 | 129.1 | 7.88 | 22.43 | 69.9 | 4.86 | 32.8 | 1,880 | 52f190d6 |
| Release, stock 2d08bf86 | 32K | greedy | 1 | 1234 | 4,186 | 145.4 | 7.89 | 35.25 | 79.8 | 5.34 | 33.0 | 3,980 | 7695c965 |
| Release, stock 2d08bf86 | 32K | greedy | 2 | 1234 | 4,179 | 152.0 | 7.90 | 30.56 | 78.0 | 5.43 | 32.9 | 3,441 | dd04f62d |
| Release, stock 2d08bf86 | 32K | greedy | 3 | 4321 | 4,192 | 143.3 | 7.88 | 35.21 | 79.4 | 5.33 | 32.9 | 3,915 | 92f0d778 |
| Release, stock 2d08bf86 | 32K | greedy | 4 | 4321 | 4,186 | 142.2 | 7.89 | 25.17 | 75.9 | 4.97 | 32.9 | 2,455 | 6386f7d1 |
| Release, stock 2d08bf86 | 64K | card | 1 | 1234 | 3,244 | 99.37 | 20.28 | 64.10 | 77.4 | 5.23 | 34.4 | 4,356 | 33439b82 |
| Release, stock 2d08bf86 | 64K | card | 2 | 1234 | 3,257 | 104.9 | 20.20 | 37.06 | 69.1 | 5.00 | 34.4 | 1,768 | 62b83db7 |
| Release, stock 2d08bf86 | 64K | card | 3 | 4321 | 3,253 | 109.9 | 20.22 | 38.18 | 73.7 | 5.36 | 34.4 | 1,972 | 00048406 |
| Release, stock 2d08bf86 | 64K | card | 4 | 4321 | 3,250 | 109.7 | 20.24 | 38.23 | 73.7 | 5.36 | 34.5 | 1,972 | 00048406 |
| Release, stock 2d08bf86 | 64K | greedy | 1 | 1234 | 3,244 | 126.3 | 20.28 | 35.45 | 75.0 | 5.41 | 34.4 | 1,913 | 19a179e3 |
| Release, stock 2d08bf86 | 64K | greedy | 2 | 1234 | 3,257 | 132.0 | 20.20 | 40.96 | 82.6 | 5.94 | 34.4 | 2,740 | 2be8e8d8 |
| Release, stock 2d08bf86 | 64K | greedy | 3 | 4321 | 3,255 | 131.8 | 20.21 | 42.09 | 80.2 | 5.83 | 34.4 | 2,881 | 62aebde9 |
| Release, stock 2d08bf86 | 64K | greedy | 4 | 4321 | 3,251 | 122.2 | 20.23 | 36.50 | 76.0 | 5.63 | 34.4 | 1,986 | 718173c2 |
| Release, stock 2d08bf86 | 128K | card | 1 | 1234 | 2,235 | 76.99 | 58.74 | 87.20 | 72.7 | 5.34 | 37.3 | 2,190 | 8b0bebfc |
| Release, stock 2d08bf86 | 128K | card | 2 | 1234 | 2,230 | 76.62 | 58.87 | 87.46 | 72.7 | 5.34 | 37.3 | 2,190 | 8b0bebfc |
| Release, stock 2d08bf86 | 128K | card | 3 | 4321 | 2,233 | 66.18 | 58.79 | 168.1 | 72.6 | 4.86 | 37.5 | 7,235 | 587e461b |
| Release, stock 2d08bf86 | 128K | card | 4 | 4321 | 2,233 | 69.77 | 58.80 | 119.9 | 77.0 | 5.31 | 37.6 | 4,266 | 1fb31959 |
| Release, stock 2d08bf86 | 128K | greedy | 1 | 1234 | 2,234 | 73.52 | 58.76 | 121.9 | 79.8 | 5.47 | 37.5 | 4,641 | 9c136b49 |
| Release, stock 2d08bf86 | 128K | greedy | 2 | 1234 | 2,235 | 75.30 | 58.76 | 121.0 | 80.7 | 5.45 | 37.5 | 4,688 | 219c96f2 |
| Release, stock 2d08bf86 | 128K | greedy | 3 | 4321 | 2,235 | 75.21 | 58.75 | 132.3 | 81.4 | 5.65 | 37.4 | 5,532 | 8b9db48f |
| Release, stock 2d08bf86 | 128K | greedy | 4 | 4321 | 2,236 | 75.15 | 58.73 | 132.3 | 81.6 | 5.62 | 37.5 | 5,532 | 8b9db48f |
| Release, stock 2d08bf86 | 256K | card | 1 | 1234 | 1,364 | 51.51 | 192.3 | 250.2 | 78.5 | 5.73 | 44.0 | 2,983 | c2e59b2c |
| Release, stock 2d08bf86 | 256K | card | 2 | 1234 | 1,364 | 51.02 | 192.3 | 281.3 | 83.2 | 5.70 | 43.6 | 4,536 | 4630ddd4 |
| Release, stock 2d08bf86 | 256K | card | 3 | 4321 | 1,365 | 47.77 | 192.2 | 284.5 | 81.0 | 5.47 | 44.2 | 4,413 | 7dd91b33 |
| Release, stock 2d08bf86 | 256K | card | 4 | 4321 | 1,365 | 47.48 | 192.3 | 258.3 | 78.9 | 5.60 | 43.7 | 3,135 | 06783a8f |
| Release, stock 2d08bf86 | 256K | greedy | 1 | 1234 | 1,365 | 56.42 | 192.2 | 254.9 | 84.5 | 5.79 | 43.7 | 3,541 | 867c498b |
| Release, stock 2d08bf86 | 256K | greedy | 2 | 1234 | 1,363 | 58.57 | 192.5 | 240.0 | 84.8 | 6.12 | 43.8 | 2,784 | 41a30e14 |
| Release, stock 2d08bf86 | 256K | greedy | 3 | 4321 | 1,364 | 55.88 | 192.3 | 239.4 | 82.4 | 5.96 | 43.8 | 2,629 | 1fba1413 |
| Release, stock 2d08bf86 | 256K | greedy | 4 | 4321 | 1,364 | 54.36 | 192.3 | 223.4 | 79.4 | 5.71 | 44.2 | 1,690 | 22f86a39 |
| Release, stock 2d08bf86 | 512K | card | 1 | 1234 | 763.9 | 29.89 | 686.6 | 779.0 | 80.4 | 5.95 | 56.1 | 2,760 | 6e96e3bb |
| Release, stock 2d08bf86 | 512K | card | 2 | 1234 | 763.6 | 29.90 | 686.8 | 769.5 | 81.5 | 5.97 | 56.1 | 2,471 | 1bfabf78 |
| Release, stock 2d08bf86 | 512K | card | 3 | 4321 | 764.5 | 28.71 | 686.0 | 823.1 | 73.7 | 5.38 | 56.0 | 3,933 | 72229db1 |
| Release, stock 2d08bf86 | 512K | card | 4 | 4321 | 764.1 | 29.84 | 686.4 | 820.9 | 83.1 | 5.87 | 56.1 | 4,010 | c0767a32 |
| Release, stock 2d08bf86 | 512K | greedy | 1 | 1234 | 764.4 | 32.86 | 686.1 | 775.9 | 88.0 | 6.41 | 56.5 | 2,948 | 6f34c341 |
| Release, stock 2d08bf86 | 512K | greedy | 2 | 1234 | 763.6 | 30.03 | 686.9 | 730.8 | 83.7 | 5.46 | 56.1 | 1,318 | 2a756157 |
| Release, stock 2d08bf86 | 512K | greedy | 3 | 4321 | 763.8 | 30.21 | 686.7 | 741.9 | 75.6 | 5.64 | 55.6 | 1,667 | 79c316e2 |
| Release, stock 2d08bf86 | 512K | greedy | 4 | 4321 | 763.9 | 29.29 | 686.6 | 740.0 | 75.4 | 5.54 | 55.7 | 1,563 | d822e86d |
| Release, stock 2d08bf86 | 1M | card | 1 | 1234 | 412.5 | 17.89 | 2,503 | 2,840 | 74.6 | 4.90 | 78.4 | 6,039 | 167d9ccb |
| Release, stock 2d08bf86 | 1M | card | 2 | 1234 | 412.3 | 18.02 | 2,504 | 2,870 | 76.7 | 5.06 | 79.2 | 6,605 | f6bc76e5 |
| Release, stock 2d08bf86 | 1M | card | 3 | 4321 | 412.5 | 18.29 | 2,503 | 2,617 | 73.8 | 5.36 | 79.1 | 2,081 | a287a274 |
| Release, stock 2d08bf86 | 1M | card | 4 | 4321 | 412.2 | 18.27 | 2,505 | 2,623 | 67.4 | 4.96 | 77.6 | 2,170 | 21cc9f73 |
| Release, stock 2d08bf86 | 1M | greedy | 1 | 1234 | 412.7 | 19.05 | 2,502 | 2,651 | 92.0 | 6.70 | 78.5 | 2,843 | ad133c41 |
| Release, stock 2d08bf86 | 1M | greedy | 2 | 1234 | 412.0 | 19.16 | 2,506 | 2,654 | 87.4 | 6.79 | 77.6 | 2,836 | b814e7a0 |
| Release, stock 2d08bf86 | 1M | greedy | 3 | 4321 | 412.5 | 19.34 | 2,503 | 2,657 | 88.7 | 6.81 | 79.1 | 2,970 | eaa815ff |
| Release, stock 2d08bf86 | 1M | greedy | 4 | 4321 | 412.3 | 19.05 | 2,504 | 2,653 | 89.4 | 6.62 | 77.6 | 2,848 | c936ece8 |

Table J5. Every measured run of HINT8 · 6.5bpw, 1K to 1M, with the 4K greedy re-run in place of the voided run.

| Prompt tokens | Mode | Run | Seed | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Hit rate (%) | Tokens per round | Peak memory (GB) | Output tokens | Text (sha256, first 8) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1K | card | 1 | 1234 | 7,695 | 173.6 | 0.20 | 45.26 | 51.6 | 3.58 | 37.4 | 7,822 | 4235dd15 |
| 1K | card | 2 | 1234 | 7,663 | 173.5 | 0.20 | 45.28 | 51.6 | 3.58 | 37.4 | 7,822 | 4235dd15 |
| 1K | card | 3 | 4321 | 7,663 | 219.7 | 0.18 | 22.49 | 70.7 | 4.53 | 37.4 | 4,902 | e14f642f |
| 1K | card | 4 | 4321 | 7,702 | 219.7 | 0.17 | 22.48 | 70.7 | 4.53 | 37.4 | 4,902 | e14f642f |
| 1K | greedy | 1 | 1234 | 7,691 | 245.7 | 0.20 | 17.93 | 61.6 | 5.31 | 37.4 | 4,355 | fba2c491 |
| 1K | greedy | 2 | 1234 | 7,682 | 245.4 | 0.20 | 17.94 | 61.6 | 5.31 | 37.4 | 4,355 | fba2c491 |
| 1K | greedy | 3 | 4321 | 7,700 | 245.6 | 0.20 | 17.93 | 61.6 | 5.31 | 37.4 | 4,355 | fba2c491 |
| 1K | greedy | 4 | 4321 | 7,704 | 245.3 | 0.20 | 17.95 | 61.6 | 5.31 | 37.4 | 4,355 | fba2c491 |
| 2K | card | 1 | 1234 | 11,589 | 171.8 | 0.22 | 63.49 | 51.6 | 3.58 | 37.9 | 10,868 | d447b080 |
| 2K | card | 2 | 1234 | 11,619 | 171.7 | 0.22 | 63.50 | 51.6 | 3.58 | 37.9 | 10,868 | d447b080 |
| 2K | card | 3 | 4321 | 11,608 | 184.5 | 0.22 | 31.70 | 56.4 | 3.82 | 37.9 | 5,809 | ad58490b |
| 2K | card | 4 | 4321 | 11,624 | 184.1 | 0.22 | 31.77 | 56.4 | 3.82 | 38.0 | 5,809 | ad58490b |
| 2K | greedy | 1 | 1234 | 11,636 | 228.6 | 0.22 | 21.49 | 57.1 | 5.00 | 38.1 | 4,862 | 54070702 |
| 2K | greedy | 2 | 1234 | 11,599 | 228.3 | 0.22 | 21.52 | 57.1 | 5.00 | 38.1 | 4,862 | 54070702 |
| 2K | greedy | 3 | 4321 | 11,588 | 228.7 | 0.22 | 21.48 | 57.1 | 5.00 | 38.1 | 4,862 | 54070702 |
| 2K | greedy | 4 | 4321 | 11,623 | 228.4 | 0.22 | 21.50 | 57.1 | 5.00 | 38.1 | 4,862 | 54070702 |
| 4K | card | 1 | 1234 | 13,663 | 190.7 | 0.34 | 14.13 | 59.5 | 3.97 | 39.3 | 2,631 | b27138de |
| 4K | card | 2 | 1234 | 13,678 | 190.5 | 0.34 | 14.14 | 59.5 | 3.97 | 39.3 | 2,631 | b27138de |
| 4K | card | 3 | 4321 | 13,695 | 201.6 | 0.34 | 22.54 | 64.6 | 4.23 | 39.3 | 4,476 | 7276f77a |
| 4K | card | 4 | 4321 | 13,679 | 201.6 | 0.34 | 22.54 | 64.6 | 4.23 | 39.3 | 4,476 | 7276f77a |
| 4K | greedy | 1 | 1234 | 13,686 | 229.5 | 0.34 | 29.34 | 58.2 | 5.08 | 39.5 | 6,651 | f5b725b0 |
| 4K | greedy | 2 | 1234 | 13,519 | 229.7 | 0.34 | 29.32 | 58.2 | 5.08 | 39.5 | 6,651 | f5b725b0 |
| 4K | greedy | 3 | 4321 | 13,690 | 229.5 | 0.34 | 29.33 | 58.2 | 5.08 | 39.5 | 6,651 | f5b725b0 |
| 4K | greedy | 4 | 4321 | 13,680 | 229.1 | 0.34 | 29.39 | 58.2 | 5.08 | 39.5 | 6,651 | f5b725b0 |
| 8K | card | 1 | 1234 | 14,598 | 194.1 | 0.60 | 27.83 | 61.8 | 4.09 | 41.7 | 5,286 | b295d730 |
| 8K | card | 2 | 1234 | 14,572 | 194.1 | 0.60 | 27.83 | 61.8 | 4.09 | 41.8 | 5,286 | b295d730 |
| 8K | card | 3 | 4321 | 14,597 | 187.5 | 0.60 | 27.56 | 58.7 | 3.93 | 41.8 | 5,051 | 8ee22f00 |
| 8K | card | 4 | 4321 | 14,579 | 187.5 | 0.60 | 27.56 | 58.7 | 3.93 | 41.7 | 5,051 | 8ee22f00 |
| 8K | greedy | 1 | 1234 | 14,594 | 241.1 | 0.60 | 16.53 | 62.1 | 5.35 | 41.9 | 3,841 | d592f4ee |
| 8K | greedy | 2 | 1234 | 14,609 | 240.5 | 0.60 | 16.57 | 62.1 | 5.35 | 41.9 | 3,841 | d592f4ee |
| 8K | greedy | 3 | 4321 | 14,609 | 240.8 | 0.60 | 16.55 | 62.1 | 5.35 | 41.9 | 3,841 | d592f4ee |
| 8K | greedy | 4 | 4321 | 14,597 | 241.0 | 0.60 | 16.54 | 62.1 | 5.35 | 41.9 | 3,841 | d592f4ee |
| 16K | card | 1 | 1234 | 13,923 | 195.3 | 1.22 | 27.51 | 63.2 | 4.16 | 41.9 | 5,136 | 7b532f4a |
| 16K | card | 2 | 1234 | 13,834 | 195.4 | 1.23 | 27.51 | 63.2 | 4.16 | 41.9 | 5,136 | 7b532f4a |
| 16K | card | 3 | 4321 | 13,924 | 176.9 | 1.22 | 55.18 | 55.5 | 3.78 | 41.9 | 9,547 | f1e64ac3 |
| 16K | card | 4 | 4321 | 13,876 | 176.9 | 1.22 | 55.18 | 55.5 | 3.78 | 41.9 | 9,547 | f1e64ac3 |
| 16K | greedy | 1 | 1234 | 13,889 | 235.7 | 1.23 | 18.31 | 61.3 | 5.29 | 42.0 | 4,026 | bffb2edc |
| 16K | greedy | 2 | 1234 | 13,925 | 235.7 | 1.22 | 18.30 | 61.3 | 5.29 | 42.0 | 4,026 | bffb2edc |
| 16K | greedy | 3 | 4321 | 13,922 | 235.9 | 1.22 | 18.28 | 61.3 | 5.29 | 42.0 | 4,026 | bffb2edc |
| 16K | greedy | 4 | 4321 | 13,946 | 235.8 | 1.22 | 18.29 | 61.3 | 5.29 | 42.0 | 4,026 | bffb2edc |
| 32K | card | 1 | 1234 | 12,480 | 181.6 | 2.67 | 16.36 | 59.7 | 3.99 | 42.5 | 2,483 | e6b428f7 |
| 32K | card | 2 | 1234 | 12,746 | 181.6 | 2.62 | 16.31 | 59.7 | 3.99 | 42.5 | 2,483 | e6b428f7 |
| 32K | card | 3 | 4321 | 12,721 | 184.8 | 2.62 | 30.15 | 61.9 | 4.09 | 42.5 | 5,084 | 0c701713 |
| 32K | card | 4 | 4321 | 12,718 | 184.9 | 2.62 | 30.14 | 61.9 | 4.09 | 42.5 | 5,084 | 0c701713 |
| 32K | greedy | 1 | 1234 | 12,658 | 249.2 | 2.64 | 17.10 | 68.9 | 5.82 | 42.7 | 3,605 | 635fd7dc |
| 32K | greedy | 2 | 1234 | 12,663 | 249.2 | 2.64 | 17.10 | 68.9 | 5.82 | 42.6 | 3,605 | 635fd7dc |
| 32K | greedy | 3 | 4321 | 12,552 | 249.1 | 2.66 | 17.13 | 68.9 | 5.82 | 42.7 | 3,605 | 635fd7dc |
| 32K | greedy | 4 | 4321 | 12,592 | 249.3 | 2.65 | 17.11 | 68.9 | 5.82 | 42.6 | 3,605 | 635fd7dc |
| 64K | card | 1 | 1234 | 10,749 | 165.1 | 6.18 | 30.75 | 55.4 | 3.77 | 43.6 | 4,058 | 30081de1 |
| 64K | card | 2 | 1234 | 10,684 | 165.1 | 6.22 | 30.79 | 55.4 | 3.77 | 43.6 | 4,058 | 30081de1 |
| 64K | card | 3 | 4321 | 10,798 | 164.1 | 6.15 | 41.57 | 55.2 | 3.76 | 43.6 | 5,813 | f141ef19 |
| 64K | card | 4 | 4321 | 10,792 | 164.1 | 6.15 | 41.57 | 55.2 | 3.76 | 43.6 | 5,813 | f141ef19 |
| 64K | greedy | 1 | 1234 | 10,764 | 240.1 | 6.17 | 37.25 | 70.2 | 5.92 | 43.8 | 7,461 | 7f119858 |
| 64K | greedy | 2 | 1234 | 10,742 | 239.9 | 6.19 | 37.28 | 70.2 | 5.92 | 43.7 | 7,461 | 7f119858 |
| 64K | greedy | 3 | 4321 | 10,796 | 240.1 | 6.16 | 37.23 | 70.2 | 5.92 | 43.7 | 7,461 | 7f119858 |
| 64K | greedy | 4 | 4321 | 10,743 | 240.2 | 6.19 | 37.24 | 70.2 | 5.92 | 43.7 | 7,461 | 7f119858 |
| 128K | card | 1 | 1234 | 8,177 | 151.8 | 16.13 | 55.70 | 56.4 | 3.82 | 45.8 | 6,006 | 303a0839 |
| 128K | card | 2 | 1234 | 8,221 | 151.7 | 16.04 | 55.62 | 56.4 | 3.82 | 45.8 | 6,006 | 303a0839 |
| 128K | card | 3 | 4321 | 8,219 | 145.5 | 16.02 | 48.90 | 53.2 | 3.66 | 45.8 | 4,783 | fbb62a46 |
| 128K | card | 4 | 4321 | 8,234 | 145.8 | 15.99 | 48.82 | 53.2 | 3.66 | 45.8 | 4,783 | fbb62a46 |
| 128K | greedy | 1 | 1234 | 8,224 | 220.6 | 16.01 | 32.51 | 69.3 | 5.85 | 46.0 | 3,641 | b85d75a9 |
| 128K | greedy | 2 | 1234 | 8,209 | 220.5 | 16.04 | 32.55 | 69.3 | 5.85 | 46.0 | 3,641 | b85d75a9 |
| 128K | greedy | 3 | 4321 | 8,242 | 220.7 | 15.98 | 32.47 | 69.3 | 5.85 | 46.0 | 3,641 | b85d75a9 |
| 128K | greedy | 4 | 4321 | 8,231 | 220.6 | 16.00 | 32.50 | 69.3 | 5.85 | 46.0 | 3,641 | b85d75a9 |
| 256K | card | 1 | 1234 | 5,466 | 133.0 | 48.10 | 88.68 | 59.6 | 3.98 | 50.3 | 5,398 | 4715fb2f |
| 256K | card | 2 | 1234 | 5,468 | 133.0 | 48.08 | 88.66 | 59.6 | 3.98 | 50.3 | 5,398 | 4715fb2f |
| 256K | card | 3 | 4321 | 5,472 | 132.8 | 48.05 | 115.39 | 59.9 | 3.99 | 53.7 | 8,942 | 66de9db1 |
| 256K | card | 4 | 4321 | 5,466 | 132.7 | 48.09 | 115.47 | 59.9 | 3.99 | 53.7 | 8,942 | 66de9db1 |
| 256K | greedy | 1 | 1234 | 5,469 | 193.8 | 48.07 | 75.48 | 72.9 | 6.10 | 50.5 | 5,310 | aeb1c0e2 |
| 256K | greedy | 2 | 1234 | 5,486 | 193.5 | 47.93 | 75.36 | 72.9 | 6.10 | 50.5 | 5,310 | aeb1c0e2 |
| 256K | greedy | 3 | 4321 | 5,472 | 193.5 | 48.04 | 75.49 | 72.9 | 6.10 | 50.5 | 5,310 | aeb1c0e2 |
| 256K | greedy | 4 | 4321 | 5,468 | 193.7 | 48.08 | 75.49 | 72.9 | 6.10 | 50.5 | 5,310 | aeb1c0e2 |
| 512K | card | 1 | 1234 | 3,228 | 97.52 | 162.66 | 215.91 | 56.9 | 3.84 | 59.2 | 5,194 | 4732b3e1 |
| 512K | card | 2 | 1234 | 3,227 | 97.51 | 162.67 | 215.92 | 56.9 | 3.84 | 59.2 | 5,194 | 4732b3e1 |
| 512K | card | 3 | 4321 | 3,230 | 95.62 | 162.53 | 210.48 | 55.2 | 3.76 | 59.2 | 4,585 | 0200d188 |
| 512K | card | 4 | 4321 | 3,229 | 95.53 | 162.57 | 210.55 | 55.2 | 3.76 | 59.2 | 4,585 | 0200d188 |
| 512K | greedy | 1 | 1234 | 3,231 | 153.4 | 162.48 | 192.24 | 75.5 | 6.29 | 59.3 | 4,565 | 521fe945 |
| 512K | greedy | 2 | 1234 | 3,230 | 153.4 | 162.51 | 192.27 | 75.5 | 6.29 | 59.3 | 4,565 | 521fe945 |
| 512K | greedy | 3 | 4321 | 3,226 | 153.3 | 162.72 | 192.50 | 75.5 | 6.29 | 59.3 | 4,565 | 521fe945 |
| 512K | greedy | 4 | 4321 | 3,228 | 153.3 | 162.63 | 192.39 | 75.5 | 6.29 | 59.3 | 4,565 | 521fe945 |
| 1M | card | 1 | 1234 | 1,780 | 73.55 | 580.18 | 680.52 | 64.9 | 4.25 | 76.4 | 7,381 | af7adbea |
| 1M | card | 2 | 1234 | 1,780 | 73.58 | 580.21 | 680.51 | 64.9 | 4.25 | 76.4 | 7,381 | af7adbea |
| 1M | card | 3 | 4321 | 1,779 | 76.23 | 580.66 | 651.27 | 67.5 | 4.38 | 76.4 | 5,383 | 2ea44cc6 |
| 1M | card | 4 | 4321 | 1,779 | 75.89 | 580.68 | 651.60 | 67.5 | 4.38 | 76.4 | 5,383 | 2ea44cc6 |
| 1M | greedy | 1 | 1234 | 1,779 | 84.99 | 580.51 | 642.36 | 56.8 | 4.97 | 76.5 | 5,257 | e6f13aec |
| 1M | greedy | 2 | 1234 | 1,781 | 84.79 | 579.80 | 641.79 | 56.8 | 4.97 | 76.5 | 5,257 | e6f13aec |
| 1M | greedy | 3 | 4321 | 1,780 | 84.63 | 580.29 | 642.40 | 56.8 | 4.97 | 76.5 | 5,257 | e6f13aec |
| 1M | greedy | 4 | 4321 | 1,780 | 84.95 | 580.29 | 642.16 | 56.8 | 4.97 | 76.5 | 5,257 | e6f13aec |

</details>

### J.5 Time per round at every size

Table J6 gives ms per round, the client's decode time over the server's verify rounds, mean of 4 runs (derived from the
sweep tables). Greedy rounds verify up to 8 rows and card rounds up to 6. An earlier draft computed the builtin
release's values from the server's own decode time; the two methods agree within 0.5%.

Table J6. ms per round, builtin c959f2c9 release (box 1, 2026-12-05/06) and HINT8 · 6.5bpw (box 2, 2026-12-08).

| Prompt tokens | Builtin release, greedy | HINT8, greedy | Change, greedy | Builtin release, card | HINT8, card | Change, card |
|---|---:|---:|---:|---:|---:|---:|
| 1K | 22.46 | 21.63 | −3.7% | 21.18 | 20.64 | −2.6% |
| 2K | 22.58 | 21.87 | −3.2% | 21.18 | 20.79 | −1.8% |
| 4K | 22.83 | 22.13 | −3.1% | 21.25 | 20.92 | −1.5% |
| 8K | 22.78 | 22.21 | −2.5% | 21.48 | 21.02 | −2.1% |
| 16K | 23.27 | 22.44 | −3.6% | 21.79 | 21.31 | −2.2% |
| 32K | 24.19 | 23.37 | −3.4% | 22.78 | 22.05 | −3.2% |
| 64K | 25.85 | 24.65 | −4.7% | 24.34 | 22.87 | −6.1% |
| 128K | 28.56 | 26.54 | −7.1% | 27.14 | 25.15 | −7.3% |
| 256K | 33.92 | 31.53 | −7.1% | 32.46 | 30.00 | −7.6% |
| 512K | 45.96 | 41.00 | −10.8% | 44.27 | 39.39 | −11.0% |
| 1M | 71.37 | 58.62 | −17.9% | 69.92 | 57.63 | −17.6% |

The earlier HINT8 build of 2026-12-06 (plugin 9396e900 on build c959f2c9) took 21.73 to 77.70 ms per round from 1K to 1M
by the same method, 0.6% to 4.2% less than the builtin release up to 256K and 2.3% and 8.9% more at 512K and 1M. The
final build's round is shorter at every size. It adds our long-context attention changes, among them a decode
split-attention kernel with new split sizes, and it runs on a newer server build. The earlier build's sweep ran on box 2
and the builtin release's on box 1, so that comparison also crosses machines. We have not measured either change on its
own.

## Appendix K. Repeatability: the nondeterministic expert sum and its fix

This appendix gives the detail behind section 5.6.

The int8 preset of plugin a14d234d gave four greedy texts in four runs of one 512K prompt (7,422, 6,144, 6,323 and 5,036
tokens). The builtin release gave one text of 7,098 tokens in four runs. By our code reading, the cause was a fused
expert-sum kernel that added each token's 8 expert outputs into one f32 row with relaxed atomic adds, which the GPU
applies in any order. Float addition is not associative, so a changed last bit can flip a near tie between two tokens,
and the new text then moves later round boundaries. No run has confirmed this cause by turning the kernel off on the
same build.

The kernel served only steps of 2 to 64 rows and one-row verify steps, so a prompt-pass metric such as the KLD could not
see it. Greedy repeats did. The fix has three parts, all in plugin 9396e900 and later.

1. The int8 preset turns the fused sum off (`MOE_FEW_FUSED_SUM=0`). The few-row experts then add each token's 8 rows in
   pick order in f32. A deterministic version of the fused sum stays as an opt-in. Its A/B changed the greedy text and
   lowered greedy decode by 12.7%, so our rules keep it out of the preset.
2. A settings registry gives each setting one of four precision classes (exact, order, lossy or nondeterministic). The
   build fails when a kernel with float atomic outputs belongs to an exact or order setting.
3. Every pre-merge test of the plugin now repeats one prompt and requires the same text.

In the final sweep (plugin ccd23a9f), the 44 greedy runs gave one text per size, and each pair of card runs with one
seed gave one text (Table J5). These are repeats on one build; they show that the final build repeats, not which change
fixed the earlier one.

The Qwen4 plugin met the same class of defect in its MoE stage-2 sums, which use atomic adds across threadgroups.
[`DET_I32`](../det-i32.md) rounds each addend to a fixed-point int32 before the atomic add, so the sum is the same for
every order. Mode 2 is the one the Qwen4 packs serve (section 6).

## Appendix L. Concurrency method and data

This appendix gives the method and the data behind Table 5 (section 5.3).

One server served four tests in turn, with 1, 2, 4 and 8 streams. Each stream sent one of the prompts p01 to p08
(20,902 to 23,077 tokens) at the same moment, greedy, with max_tokens 2,048, seed 1234 and no prefix cache. The server
ran with a 32,768-token context and up to 16 concurrent requests. Each test ran once. "While all streams decode" counts
the tokens streamed between the last stream's first token and the first stream's last token, over that window. "Whole
span" divides all output tokens by the time from the first stream's first token to the last stream's last token.
Aggregate prefill is all prompt tokens over the time until the last stream's first token.

The first job ran on box 1 on 2026-12-08 with plugin ccd23a9f, TurboNAX 48f8e17b and stock mlx-serve 3834a064. HINT8
served the stored pack with the int8 preset. The exact preset served the release pack, because the plugin refuses a
`hint8-rf` pack under the exact preset. The first job (17:15 to 17:19 UTC) ran HINT8 at all four stream counts. Its
1-stream request paid Metal pipeline compiles for the long-prompt plan, because box 1 had no stored pipeline record for
that arm. It prefilled at 5,486 tok/s with a TTFT of 5.13 s, where the next request on the same server prefilled at
12,920 tok/s. The model card of our published HINT8 Inkling pack reports a follow-up job with one warm-up boot per
preset, then HINT8 at 1 stream and the exact preset at all four counts. Values marked † come from that model card. Our
records do not hold the follow-up job's runs, so we have not checked those values. Table L1 uses the first job for HINT8
at 2, 4 and 8 streams.

The comparison with the exact preset has two more confounds. The exact preset drafts with DFlash2 at 8 bits, against 4
bits in the HINT8 stack (Table F1). It also ran in the separate follow-up job, after a warm-up boot, while the HINT8
rows at 2, 4 and 8 streams come from the first job. Section 5.3 therefore reports the HINT8 stack alone.

Table L1. Concurrency, "HINT8 / exact preset", one run per row, rounded to 4 significant digits; † marks values from the
model card of our published HINT8 Inkling pack. Peak footprint over the four tests was 52.1 GB for HINT8 in the first
job (box 1, 2026-12-08) and 40.4 GB† for the exact preset.

| Streams | While all streams decode (tok/s) | Whole span (tok/s) | Aggregate prefill (tok/s) | HINT8 mean per-stream decode (tok/s) | HINT8 worst TTFT (s) |
|---:|---:|---:|---:|---:|---:|
| 1 | 185.0† / 182.2† | 185.2† / 182.4† | 12,540† / 7,875† | Not in our records | Not in our records |
| 2 | 231.6 / 240.0† | 184.9 / 183.1† | 6,428 / 5,211† | 109.2 | 7.02 |
| 4 | 311.2 / 305.5† | 209.4 / 200.2† | 5,344 / 4,607† | 71.28 | 16.75 |
| 8 | 415.4 / 409.3† | 244.7 / 225.6† | 5,295 / 4,235† | 44.40 | 33.17 |

TTFT rises from stream to stream because the server runs the prompts one after another. Every HINT8 stream in the first
job reached 2,048 tokens. The harness's looping heuristic flagged one HINT8 stream at 8 streams; we did not read that
text. An earlier exact-preset test of 2026-12-06 (plugin 136b238c) gave 187.7, 235.0, 300.9 and 406.1 tok/s while all
streams decoded, close to Table L1.

A terminal demo, made for a video and not a measurement of the format, ran on one M5 Ultra 512 GB on 2026-12-08. It sent
the same 8 short prompts at once, greedy, at most 512 tokens a stream, to the HINT8 stack (plugin ccd23a9f, TurboNAX
48f8e17b, stock mlx-serve 3834a064) and, in a separate run, to oMLX 0.8.5 serving the release. HINT8 wrote 3,856 tokens
in 9.02 s (427.3 tok/s), with a mean per-stream decode of 63.66 tok/s and a worst TTFT of 0.63 s. oMLX wrote 3,817
tokens in 17.82 s (214.3 tok/s), with 33.72 tok/s and 1.23 s. With one stream, the same demo decoded at 222.9 tok/s on
HINT8 and 150.3 on oMLX. oMLX drafts with the release's bundled MTP head, so the demo does not isolate the format.

## Appendix M. Qwen4-35B-A3B: the packs, the KLD runs, the sweep and the quantizer checks

This appendix gives the detail behind section 6.

### M.1 The packs

Table M1. Pack sizes in GB (10⁹ bytes), read from each shard's safetensors header. "Weights only" leaves out the n-gram
table, the MTP head and the vision tower.

| Group | HINT4L (HINT4L-GPTQ-RP) | HINT8 |
|---|---:|---:|
| N-gram (engram) table, BF16 | 40.961 | 40.961 |
| Trunk and experts (weights only) | 21.015 | 36.115 |
| MTP head | 0.495 | 0.873 |
| Vision tower | 0.893 | 0.893 |
| All shards | 63.365 | 78.842 |
| Download, with config and tokenizer files | 63.394 | 78.870 |

The HINT4L pack holds HINT4L routed experts and a HINT8 trunk. Its experts were quantized by GPTQ with one input-side
Hessian per routed expert (H1, for gate_up and down), from 2,048 RedPajama sequences of 2,048 tokens, through a BF16
forward pass with no int8 paths.

### M.2 The KLD runs

The method follows the YAQA paper. It cuts the OPTQ Wikitext-2 test text into 36 windows of 8,192 tokens and scores
every position (294,876 positions). The BF16 reference and the pack run as two servers in one job, and the harness
compares their logits. All runs were on box 1 on 2026-12-08.

The reference serves the BF16 pack on our `qwen4_hint8` plugin (CommunityServe 36cbf6c8, TurboNAX e99af6f, dylib
1eb0d5ef) with every int8 path off and the MTP head on. Before the pairs, it sent all 36 windows twice and got
byte-identical logits; the harness admits a reference only with such a record. In each pair it re-sent window 1 and got
the same bytes again. Its perplexity was 6.730049. The harness does not repeat the pack arms. The plugin's owner showed
the HINT4L pack repeating byte for byte on an earlier build with a sorted MoE sum.

Table M2. Every pair against that reference. Arm A is the served build with an f32 MoE scatter; D1 and D2 add
`TNX_MOE_S2_DET_I32=1` or `=2` (TurboNAX 13834a2, dylib 09f7a80e). I is a later integrated build (CommunityServe
527065ef, TurboNAX c655094). ± is the per-window SE. Table 9 uses the D2 rows.

| Pair | Mean KLD ± SE | Same top token ± SE (%) | PPL ratio ± SE | p99 KLD | Max KLD |
|---|---:|---:|---:|---:|---:|
| A, HINT8 | 0.024512 ± 0.000577 | 93.711 ± 0.109 | 0.998555 ± 0.000497 | 0.255828 | 9.126638 |
| A, HINT4L | 0.039721 ± 0.000885 | 92.077 ± 0.130 | 0.999684 ± 0.000674 | 0.436660 | 7.802278 |
| D1, HINT8 | 0.024598 ± 0.000578 | 93.653 ± 0.109 | 0.999509 ± 0.000555 | 0.255141 | 8.950615 |
| D1, HINT4L | 0.039847 ± 0.000898 | 92.133 ± 0.128 | 0.999637 ± 0.000664 | 0.433495 | 11.294748 |
| D2, HINT8 | 0.024627 ± 0.000593 | 93.703 ± 0.108 | 0.999172 ± 0.000469 | 0.258019 | 10.301396 |
| D2, HINT4L | 0.039835 ± 0.000891 | 92.110 ± 0.137 | 0.999873 ± 0.000640 | 0.438615 | 10.064482 |
| I, HINT4L | 0.039902 ± 0.000900 | 92.077 ± 0.126 | 1.000231 ± 0.000700 | 0.434170 | 6.514197 |

Every difference between A, D1, D2 and I in mean KLD, same top token and PPL ratio is within about 1.3 unpaired SEs.
HINT8's PPL is below the reference's in arm A (ratio 0.9986, about 2.9 per-window SEs below 1), and we have not
explained why. One position sets each
max KLD, and we have not measured how it varies from run to run.

Table M3 gives an earlier KLD set of 2026-12-07 for five HINT4L packs. Its reference ran a dense int8 Q·Kᵀ in prefill
that had no switch at the time, so it is not comparable with Table M2. We keep it because all five packs share that one
reference. The runs are separate, not paired, and the packs lie within 0.0023 of each other (about 2.5 per-window SEs).

Table M3. Five HINT4L packs against the earlier reference, base perplexity 6.720884 in every run.

| Pack | Calibration and Hessian | Mean KLD ± SE | Same top token | PPL ratio ± SE |
|---|---|---:|---:|---:|
| HINT4L-GPTQ-RP | RedPajama, 2,048 × 2,048 tokens; per-expert H1 | 0.03911 ± 0.00090 | 92.16% | 1.00107 ± 0.00072 |
| HINT4L-GPTQ-V2 | wiki.train, 32 × 2,048; per-expert H for down only | 0.03957 ± 0.00089 | 92.13% | 1.00189 ± 0.00058 |
| HINT4L-GPTQ | wiki.train, 32 × 2,048; one shared H per bank | 0.04030 ± 0.00092 | 92.04% | 1.00235 ± 0.00068 |
| HINT4L-YAQA-B | RedPajama, 2,048 × 2,048; 256-block H_I and exact H_O | 0.04103 ± 0.00088 | 92.06% | 1.00347 ± 0.00057 |
| HINT4L-GPTQ-RP32 | RedPajama, 32 × 2,048; one shared H per bank | 0.04135 ± 0.00094 | 91.96% | 1.00398 ± 0.00085 |

A first KLD set of 2026-12-07 (0.0664 to 0.0697) was withdrawn, because its reference ran a fused kernel with a race and
did not repeat.

### M.3 The HINT4L sweep

The sweep ran on box 2 from 2026-12-09 01:21 to 03:16 UTC, with CommunityServe dbfae7dc and TurboNAX 02655a3e on
stock mlx-serve 3834a064 (llm-test-infra cbfc6269). It used the Inkling procedure (Appendix J.1) from
1K to 128K, with the pack's DFlash2 drafter, thinking on and the model card's sampling for card runs (temperature 1.0,
top-p 0.95, top-k 20). All 64 runs ended with "stop". This build comes before the final one, and the final build may
change decode.

Peak memory includes the 41.0 GB n-gram table. At 16K, the greedy runs gave two texts, one for each seed pair, and at
the other sizes one. Card runs with the same seed gave different texts, so card sampling in this build does not repeat
for a seed. We have not traced either result.

Table M4. HINT4L sweep, mean of 4 runs, measured by us on box 2, 2026-12-09, rounded to 4 significant digits. Prefill is
the server's timer.

| Prompt tokens | Mode | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Hit rate (%) | Tokens per round | Output tokens (mean) | Peak memory (GB, max) | Distinct texts in 4 runs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1K | greedy | 8,631 | 326.2 | 0.12 | 5.7 | 72.9 | 4.83 | 1,816 | 90.6 | 1 |
| 1K | card | 8,570 | 230.0 | 0.13 | 18.4 | 49.4 | 3.43 | 4,068 | 90.6 | 4 |
| 2K | greedy | 11,860 | 272.6 | 0.18 | 12.7 | 66.7 | 3.77 | 3,405 | 90.6 | 1 |
| 2K | card | 12,140 | 239.2 | 0.17 | 13.8 | 51.8 | 3.64 | 3,206 | 90.6 | 4 |
| 4K | greedy | 14,730 | 312.9 | 0.29 | 9.5 | 72.4 | 4.54 | 2,883 | 90.6 | 1 |
| 4K | card | 14,710 | 233.4 | 0.29 | 17.6 | 52.0 | 3.49 | 4,072 | 90.6 | 4 |
| 8K | greedy | 18,040 | 308.1 | 0.46 | 9.5 | 73.2 | 4.40 | 2,790 | 90.6 | 1 |
| 8K | card | 17,930 | 237.6 | 0.47 | 17.0 | 51.0 | 3.63 | 3,870 | 90.6 | 4 |
| 16K | greedy | 19,400 | 281.9 | 0.85 | 11.2 | 68.8 | 3.98 | 2,906 | 90.6 | 2 |
| 16K | card | 19,390 | 236.1 | 0.85 | 18.9 | 51.5 | 3.59 | 4,206 | 90.6 | 4 |
| 32K | greedy | 18,990 | 288.6 | 1.74 | 13.2 | 70.4 | 4.09 | 3,296 | 91.3 | 1 |
| 32K | card | 19,140 | 223.9 | 1.72 | 22.0 | 50.1 | 3.36 | 4,500 | 91.3 | 4 |
| 64K | greedy | 18,730 | 296.0 | 3.52 | 11.7 | 72.8 | 4.42 | 2,427 | 92.0 | 1 |
| 64K | card | 18,900 | 224.8 | 3.48 | 21.3 | 51.5 | 3.46 | 3,961 | 91.6 | 4 |
| 128K | greedy | 18,320 | 281.6 | 7.19 | 11.5 | 68.4 | 4.25 | 1,210 | 94.9 | 1 |
| 128K | card | 18,480 | 226.3 | 7.12 | 24.6 | 51.7 | 3.51 | 3,882 | 94.9 | 4 |

<details>
<summary>Table M5: every run of the HINT4L sweep</summary>

| Size | Mode | Run | Seed | Prompt tokens | Output tokens | Prefill tok/s | Decode tok/s | TTFT (s) | Wall time (s) | Hit rate (%) | Tokens per round | Peak memory (GB) | Finish | Text |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1K | greedy | 1 | 1234 | 1,024 | 1,816 | 8,640 | 325.4 | 0.12 | 5.7 | 72.9 | 4.83 | 90.6 | stop | a8d7342a |
| 1K | greedy | 2 | 1234 | 1,024 | 1,816 | 8,634 | 325.8 | 0.12 | 5.7 | 72.9 | 4.83 | 90.6 | stop | a8d7342a |
| 1K | greedy | 3 | 4321 | 1,024 | 1,816 | 8,624 | 326.5 | 0.12 | 5.7 | 72.9 | 4.83 | 90.6 | stop | a8d7342a |
| 1K | greedy | 4 | 4321 | 1,024 | 1,816 | 8,625 | 326.9 | 0.12 | 5.7 | 72.9 | 4.83 | 90.6 | stop | a8d7342a |
| 1K | card | 1 | 1234 | 1,024 | 1,986 | 8,498 | 237.7 | 0.13 | 8.5 | 50.0 | 3.60 | 90.6 | stop | 7eb3b68d |
| 1K | card | 2 | 1234 | 1,024 | 1,253 | 8,522 | 241.6 | 0.13 | 5.3 | 51.8 | 3.61 | 90.6 | stop | c8c15f12 |
| 1K | card | 3 | 4321 | 1,024 | 4,579 | 8,528 | 227.0 | 0.13 | 20.3 | 48.6 | 3.37 | 90.6 | stop | a9768bcb |
| 1K | card | 4 | 4321 | 1,024 | 8,456 | 8,732 | 213.8 | 0.12 | 39.7 | 47.2 | 3.14 | 90.6 | stop | e8e0f064 |
| 2K | greedy | 1 | 1234 | 2,048 | 3,405 | 12,409 | 272.4 | 0.17 | 12.7 | 66.7 | 3.77 | 90.6 | stop | 8c403737 |
| 2K | greedy | 2 | 1234 | 2,048 | 3,405 | 12,443 | 272.2 | 0.17 | 12.7 | 66.7 | 3.77 | 90.6 | stop | 8c403737 |
| 2K | greedy | 3 | 4321 | 2,048 | 3,405 | 10,417 | 272.4 | 0.20 | 12.7 | 66.7 | 3.77 | 90.6 | stop | 8c403737 |
| 2K | greedy | 4 | 4321 | 2,048 | 3,405 | 12,167 | 273.6 | 0.17 | 12.6 | 66.7 | 3.77 | 90.6 | stop | 8c403737 |
| 2K | card | 1 | 1234 | 2,048 | 2,719 | 12,132 | 241.1 | 0.17 | 11.4 | 52.5 | 3.64 | 90.6 | stop | a7c28e40 |
| 2K | card | 2 | 1234 | 2,048 | 3,652 | 12,078 | 212.8 | 0.18 | 17.3 | 47.2 | 3.12 | 90.6 | stop | f77d9349 |
| 2K | card | 3 | 4321 | 2,048 | 2,137 | 12,152 | 264.0 | 0.17 | 8.3 | 57.6 | 4.09 | 90.6 | stop | b8f9685a |
| 2K | card | 4 | 4321 | 2,048 | 4,317 | 12,197 | 238.7 | 0.17 | 18.2 | 49.9 | 3.70 | 90.6 | stop | 6ec34a9d |
| 4K | greedy | 1 | 1234 | 4,096 | 2,883 | 15,049 | 312.7 | 0.28 | 9.5 | 72.4 | 4.54 | 90.6 | stop | 16b0d0d2 |
| 4K | greedy | 2 | 1234 | 4,096 | 2,883 | 14,017 | 313.1 | 0.30 | 9.5 | 72.4 | 4.54 | 90.6 | stop | 16b0d0d2 |
| 4K | greedy | 3 | 4321 | 4,096 | 2,883 | 14,405 | 313.0 | 0.29 | 9.5 | 72.4 | 4.54 | 90.6 | stop | 16b0d0d2 |
| 4K | greedy | 4 | 4321 | 4,096 | 2,883 | 15,461 | 312.9 | 0.27 | 9.5 | 72.4 | 4.54 | 90.6 | stop | 16b0d0d2 |
| 4K | card | 1 | 1234 | 4,096 | 1,660 | 15,376 | 227.2 | 0.27 | 7.6 | 53.9 | 3.27 | 90.6 | stop | be228ef0 |
| 4K | card | 2 | 1234 | 4,096 | 5,141 | 14,523 | 244.2 | 0.29 | 21.3 | 53.0 | 3.73 | 90.6 | stop | 8b147c14 |
| 4K | card | 3 | 4321 | 4,096 | 5,610 | 15,142 | 232.5 | 0.28 | 24.4 | 50.2 | 3.52 | 90.6 | stop | 9e90fd09 |
| 4K | card | 4 | 4321 | 4,096 | 3,876 | 13,798 | 229.9 | 0.30 | 17.2 | 50.7 | 3.45 | 90.6 | stop | a31a9a61 |
| 8K | greedy | 1 | 1234 | 8,192 | 2,790 | 18,153 | 308.2 | 0.46 | 9.5 | 73.2 | 4.40 | 90.6 | stop | 68d9745e |
| 8K | greedy | 2 | 1234 | 8,192 | 2,790 | 18,141 | 308.4 | 0.46 | 9.5 | 73.2 | 4.40 | 90.6 | stop | 68d9745e |
| 8K | greedy | 3 | 4321 | 8,192 | 2,790 | 17,739 | 308.4 | 0.47 | 9.5 | 73.2 | 4.40 | 90.6 | stop | 68d9745e |
| 8K | greedy | 4 | 4321 | 8,192 | 2,790 | 18,144 | 307.1 | 0.46 | 9.5 | 73.2 | 4.40 | 90.6 | stop | 68d9745e |
| 8K | card | 1 | 1234 | 8,192 | 4,141 | 18,074 | 225.8 | 0.46 | 18.8 | 50.0 | 3.35 | 90.6 | stop | ad0105b1 |
| 8K | card | 2 | 1234 | 8,192 | 5,279 | 18,115 | 233.4 | 0.46 | 23.1 | 49.6 | 3.55 | 90.6 | stop | 7f787bc3 |
| 8K | card | 3 | 4321 | 8,192 | 3,519 | 17,481 | 230.9 | 0.48 | 15.7 | 49.3 | 3.50 | 90.6 | stop | afebb414 |
| 8K | card | 4 | 4321 | 8,192 | 2,541 | 18,036 | 260.4 | 0.46 | 10.2 | 55.1 | 4.11 | 90.6 | stop | 17daab19 |
| 16K | greedy | 1 | 1234 | 16,384 | 2,778 | 19,372 | 280.4 | 0.85 | 10.8 | 68.1 | 3.96 | 90.6 | stop | fe87196e |
| 16K | greedy | 2 | 1234 | 16,384 | 2,778 | 19,426 | 281.1 | 0.85 | 10.7 | 68.1 | 3.96 | 90.6 | stop | fe87196e |
| 16K | greedy | 3 | 4321 | 16,384 | 3,034 | 19,406 | 282.9 | 0.85 | 11.6 | 69.5 | 4.00 | 90.6 | stop | 0e3fec44 |
| 16K | greedy | 4 | 4321 | 16,384 | 3,034 | 19,384 | 283.1 | 0.85 | 11.6 | 69.5 | 4.00 | 90.6 | stop | 0e3fec44 |
| 16K | card | 1 | 1234 | 16,384 | 4,759 | 19,457 | 218.9 | 0.85 | 22.6 | 47.9 | 3.28 | 90.6 | stop | 3b242f77 |
| 16K | card | 2 | 1234 | 16,384 | 5,889 | 19,453 | 236.3 | 0.85 | 25.8 | 52.1 | 3.55 | 90.6 | stop | b037f658 |
| 16K | card | 3 | 4321 | 16,384 | 2,462 | 19,192 | 252.2 | 0.86 | 10.6 | 54.5 | 3.94 | 90.6 | stop | 8d9b5f06 |
| 16K | card | 4 | 4321 | 16,384 | 3,713 | 19,453 | 236.9 | 0.85 | 16.5 | 51.7 | 3.60 | 90.6 | stop | cc626358 |
| 32K | greedy | 1 | 1234 | 32,768 | 3,296 | 18,555 | 286.3 | 1.78 | 13.3 | 70.4 | 4.09 | 91.3 | stop | 92cc0660 |
| 32K | greedy | 2 | 1234 | 32,768 | 3,296 | 19,296 | 289.6 | 1.71 | 13.1 | 70.4 | 4.09 | 91.3 | stop | 92cc0660 |
| 32K | greedy | 3 | 4321 | 32,768 | 3,296 | 19,250 | 288.8 | 1.71 | 13.1 | 70.4 | 4.09 | 91.3 | stop | 92cc0660 |
| 32K | greedy | 4 | 4321 | 32,768 | 3,296 | 18,866 | 289.6 | 1.75 | 13.1 | 70.4 | 4.09 | 91.3 | stop | 92cc0660 |
| 32K | card | 1 | 1234 | 32,768 | 3,669 | 19,260 | 234.8 | 1.71 | 17.3 | 49.8 | 3.64 | 90.8 | stop | ead6acda |
| 32K | card | 2 | 1234 | 32,768 | 5,605 | 19,266 | 216.3 | 1.71 | 27.6 | 50.2 | 3.15 | 91.3 | stop | ba792b2c |
| 32K | card | 3 | 4321 | 32,768 | 3,728 | 18,803 | 228.7 | 1.75 | 18.1 | 49.1 | 3.50 | 91.1 | stop | 5b393d3c |
| 32K | card | 4 | 4321 | 32,768 | 4,997 | 19,247 | 216.0 | 1.71 | 24.9 | 51.2 | 3.14 | 91.3 | stop | e6b06ae6 |
| 64K | greedy | 1 | 1234 | 65,536 | 2,427 | 18,306 | 296.7 | 3.60 | 11.8 | 72.8 | 4.42 | 91.1 | stop | 43719a1a |
| 64K | greedy | 2 | 1234 | 65,536 | 2,427 | 18,987 | 296.1 | 3.47 | 11.7 | 72.8 | 4.42 | 91.1 | stop | 43719a1a |
| 64K | greedy | 3 | 4321 | 65,536 | 2,427 | 18,712 | 295.3 | 3.52 | 11.7 | 72.8 | 4.42 | 92.0 | stop | 43719a1a |
| 64K | greedy | 4 | 4321 | 65,536 | 2,427 | 18,901 | 295.7 | 3.48 | 11.7 | 72.8 | 4.42 | 91.1 | stop | 43719a1a |
| 64K | card | 1 | 1234 | 65,536 | 3,157 | 18,860 | 222.6 | 3.49 | 17.7 | 52.3 | 3.38 | 91.4 | stop | 2a9195dd |
| 64K | card | 2 | 1234 | 65,536 | 2,076 | 18,938 | 238.5 | 3.48 | 12.2 | 54.0 | 3.71 | 91.1 | stop | 5a6aa30e |
| 64K | card | 3 | 4321 | 65,536 | 5,527 | 18,900 | 212.6 | 3.48 | 29.5 | 47.8 | 3.23 | 91.6 | stop | cce7e0fa |
| 64K | card | 4 | 4321 | 65,536 | 5,083 | 18,920 | 225.4 | 3.48 | 26.0 | 51.9 | 3.53 | 91.1 | stop | 3937c656 |
| 128K | greedy | 1 | 1234 | 131,072 | 1,210 | 17,906 | 281.5 | 7.35 | 11.6 | 68.4 | 4.25 | 94.4 | stop | cd050b8b |
| 128K | greedy | 2 | 1234 | 131,072 | 1,210 | 18,500 | 281.5 | 7.11 | 11.4 | 68.4 | 4.25 | 94.4 | stop | cd050b8b |
| 128K | greedy | 3 | 4321 | 131,072 | 1,210 | 18,377 | 281.4 | 7.16 | 11.4 | 68.4 | 4.25 | 94.9 | stop | cd050b8b |
| 128K | greedy | 4 | 4321 | 131,072 | 1,210 | 18,490 | 281.9 | 7.12 | 11.4 | 68.4 | 4.25 | 94.4 | stop | cd050b8b |
| 128K | card | 1 | 1234 | 131,072 | 3,851 | 18,460 | 221.5 | 7.13 | 24.5 | 52.0 | 3.35 | 94.9 | stop | f4ea29f3 |
| 128K | card | 2 | 1234 | 131,072 | 3,953 | 18,501 | 212.0 | 7.11 | 25.8 | 48.4 | 3.24 | 94.4 | stop | dbb8a11c |
| 128K | card | 3 | 4321 | 131,072 | 2,403 | 18,490 | 254.9 | 7.11 | 16.5 | 56.8 | 4.13 | 94.7 | stop | 969f4e4b |
| 128K | card | 4 | 4321 | 131,072 | 5,323 | 18,460 | 216.9 | 7.13 | 31.7 | 49.7 | 3.32 | 94.4 | stop | 2b16a54f |

</details>

### M.4 GPTQ against the authors' code

Our GPTQ, in TurboNAX [`tools/quantize`](../../tools/quantize/README.md), is GPTQ's column-by-column rounding with the
error fed forward through the Cholesky factor of the inverse Hessian [Frantar2023]. It differs from the GPTQ paper in
its grid (the HINT4 tables), its scale search, two passes of coordinate descent, block-diagonal 256 × 256 Hessians,
group act-order and per-expert Hessians. GPTQ itself has no notion of experts.

We checked its core sweep against the authors' code, IST-DASLab/gptq at 2d65066, run only as a test oracle in its own
environment (box 1, 2026-12-07, a CPU job). Set up alike in float64, the integer codes matched 100% in every
configuration on every input except two, and the largest difference in the dequantized weights was 4.4e-14. The two
exceptions are real differences, and neither touches the packs. The reference zeroes the weights of dead input columns,
which have no effect on the output. When the group is smaller than its block of 128 columns, the reference also sets a
group's scale from weights that do not yet carry the earlier columns' updates. With a block size equal to the group
size, the reference matches us bit for bit.

By default the GPTQ scale search tries the RTN pass's three multiples of each 256-block's scale (0.90, 1.0 and 1.10),
as the measured HINT4L pack did. When the RTN pass uses one multiple (`--fast`), GPTQ tries six, 0.82 to 1.12
(`gptq_alphas` in `tools/quantize/quantize_hint4l.py` and `tools/quantize/formats/block_lut.py`). On expert 171's
down projection in layer 20, six multiples lowered the layer error from 0.118499 to 0.116810, by 1.4%.

Each routed expert now gets its own Hessian by default, from its own routed tokens. A shared bank Hessian is an opt-in
that the pack report records. On the same expert, the token-weighted bank Hessian cost +0.002% layer error (0.116813
against 0.116810). This is one expert with about 4,900 routed tokens, and the cost for experts with few tokens is not
measured.

### M.5 YAQA against its paper and its official code

YAQA [Tseng2025] adds an output-side Hessian factor H_O to GPTQ's input-side factor H_I. We wrote it from the paper as a
second path in the same quantizer, without the authors' GPL v3 code. Three checks ran on box 1 on 2026-12-07/08.

1. With H_O = I or a diagonal H_O, our YAQA gave codes, selectors and scales identical to our GPTQ on three layers, on
   the CPU in float64 and on the GPU in float32.
2. The official code, yaqa-quantization f9508723, ran as a black-box oracle in its own environment. On 8 cases of
   128 × 512 slices, planted and real, our rounding core and the official `LDLQ_2hess` gave 100% equal codes and no
   difference in the rounded weights. The match needs the row and column order reversed, because the official code
   rounds from the last block. This oracle covers the rounding core only.
3. A paper mode that follows the paper and the official code (TurboNAX 0e39780) matched the official functions. Its
   codes and table rows were 100% equal on full-size expert and shared-expert linears.

A held-out test then compared YAQA in paper mode with GPTQ on the full H1. It scored each rounding by its
Fisher-weighted output error on 1,024 held-out sequences, over 36 expert linears of layers 0, 20 and 39, at 2,048
calibration sequences. YAQA's held-out score was 19.3% ± 7.2% higher (worse) than GPTQ's, with 6 linears worse and 4
better by more than 2 SE, although its in-sample score was 55% lower. A Hadamard rotation on both sides scored +11.1% ±
11.5%, which we cannot tell apart from GPTQ. At 2,048 sequences, by our analysis, the sketch's Kronecker factors did not
predict the held-out Fisher. The YAQA-B pack of Table M3 used our earlier block-diagonal form, not paper mode. No pack
in paper mode and no 64K-sequence sketch was made. GPTQ with per-expert Hessians is therefore our default, and YAQA
stays an opt-in research option. This conclusion rests on this one test at 2,048 sequences.

## Appendix N. Builds and code references

Table N1 records the original study. The later serving results in sections 6.2–6.4 cite the individual
pull requests beside their tables. They were produced on different revisions. Some historical reference
commits and timing logs are private, so the report distinguishes published summaries from raw measurements.

| Result | Builds |
|---|---|
| Table 2, Appendix C | TurboNAX `main` 822b8c6 (format-sweep kernels and bench harness) |
| Inkling HINT8 sweep (Tables 4, 6, J3, J5, J6), KLD (Table 7) and concurrency (Table 5) | CommunityServe `inkling2_hint8` ccd23a9f, TurboNAX 48f8e17b, stock mlx-serve 3834a064 (MLX 0.33.0); the stored pack from plugin b334651f |
| Inkling release sweeps (Tables 4, 6, J1, J2, J4) | mlx-serve build c959f2c9 (our build of e8470383 plus a logits dump); stock mlx-serve 2d08bf86 (MLX 0.32.5) |
| Release KLD on stock (Table 7, "Release, stock 3834a064 (+ logits-dump commit)") | Stock mlx-serve 3834a064 plus our logits-dump commit 8aab5325; the HINT8 KLD ran on the same build |
| Terminal demo (Appendix L) | HINT8 plugin ccd23a9f, TurboNAX 48f8e17b, stock mlx-serve 3834a064; oMLX 0.8.5 |
| AFF8 KLD and EvalPlus; HINT8 EvalPlus (Table 8) | mlx-serve build c959f2c9; HINT8 plugin 9396e900 with TurboNAX afdb3be6 |
| Earlier HINT8 builds (Appendices G, J.5 and K) | Plugin a14d234d with TurboNAX 9bc450b; plugin 9396e900 with TurboNAX afdb3be6 |
| Qwen4 KLD (Tables 9, M2) | CommunityServe 36cbf6c8 with TurboNAX e99af6f (arm A and the reference); TurboNAX 13834a2 (D1, D2); CommunityServe 527065ef with TurboNAX c655094 (I) |
| Qwen4 HINT4L sweep (Tables M4, M5) | CommunityServe dbfae7dc, TurboNAX 02655a3e, stock mlx-serve 3834a064 |
| Quantizer checks (M.4, M.5) | TurboNAX quantizer branches at 9f5cb63, 4655a34, edde28e, 0e39780 and 47bc879; the published quantizer in [`tools/quantize/`](../../tools/quantize/README.md) is f1b8a0c's |
| Test harness | llm-test-infra af9eb165 (release sweeps), ce932e56 and 6a9b1088 (HINT8 sweep), a68dae8d (Inkling KLD and concurrency), cbfc6269 (Qwen4 sweep) |

Table N2. Code references in Appendices C to E. A key with a line range points into that file at the listed commit.

| Key | File |
|---|---|
| TNX-README | TurboNAX `README.md` at 822b8c6 |
| TNX-FORMATS | TurboNAX `docs/int8-formats.md` at 822b8c6 (now [HINT8](../formats/hint8.md)) |
| TNX-ORACLE | TurboNAX `src/w8a8/w8a8_block_f64.zig` at 822b8c6 |
| HK-LUT | TurboNAX `hint-kernels` cf538d4, `src/hint4l/lut.metal` and `lut.zig` |
| HK-QUANT | TurboNAX [`tools/quantize/quantize_hint4l.py`](../../tools/quantize/quantize_hint4l.py), as published in this repository |
| QW4-LOAD, QW4-MOE, QW4-LINEAR, QW4-SETTINGS | CommunityServe e398acac, `plugins/qwen4_hint8/src/` `load.zig`, `hint8_moe.zig`, `hint8_linear.zig`, `settings.zig` |
| QW4-CONVERT, QW4-FORMATS | CommunityServe e398acac, `plugins/qwen4_hint8/scripts/convert_qwen4_hint8.py` and `docs/FORMATS.md` |
| INK-EXPERTS, INK-KERNEL | CommunityServe `plugins/inkling2_hint8/` `src/inkling2/experts_i8.zig` and `kernels/hint8_moe.metal`, read at 2ddfa2a3 with uncommitted changes; "at a14d234d" marks lines read at that commit |
| INK-CAND | CommunityServe 1cd77606, `plugins/inkling2_hint8/` (`src/inkling2/experts_i8.zig`, `kernels/rq_header.metal`, `kernels/hint8_moe.metal`, `src/settings.zig`) |
| PROTO-BLOCKLUT | Our HINT4 prototype, TurboNAX [`tools/quantize/formats/block_lut.py`](../../tools/quantize/formats/block_lut.py), as published in this repository |
| STATS-SCRIPT, SCRATCH-SUMMARY | Our weight statistics script `hint8_format_stats.py` (sha256 745898f5…) and its report (sha256 d5566dd5…), run 2026-12-02 (not published) |
| HINT8-REPORT | Our report comparing HINT8, affine-8 and MXFP8 weight statistics (not published) |

## References

Each key in square brackets refers to one entry below. Vendor product pages carry no date; we read them on 2026-12-05.

- [AMD-ROCm-MI300] AMD. "AMD Instinct MI300 series microarchitecture". ROCm documentation, docs-6.3.3. https://rocm.docs.amd.com/en/docs-6.3.3/conceptual/gpu-arch/mi300.html
- [Apple-M5-PR] Apple. "Apple unleashes M5, the next big leap in AI performance for Apple silicon". Apple Newsroom, 15 Oct 2025. https://www.apple.com/newsroom/2025/10/apple-unleashes-m5-the-next-big-leap-in-ai-performance-for-apple-silicon/
- [Apple-MLX-M5] Apple Machine Learning Research. "Exploring LLMs with MLX and the Neural Accelerators in the M5 GPU". 19 Nov 2025. https://machinelearning.apple.com/research/exploring-llms-mlx-m5
- [Ashkboos2024] S. Ashkboos, A. Mohtashami, M. L. Croci, B. Li, P. Cameron, M. Jaggi, D. Alistarh, T. Hoefler, J. Hensman. "QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs". NeurIPS 2024 / arXiv:2404.00456, 2024. https://arxiv.org/abs/2404.00456
- [Bondarenko2021] Y. Bondarenko, M. Nagel, T. Blankevoort. "Understanding and Overcoming the Challenges of Efficient Transformer Quantization". EMNLP 2021, pp. 7947–7969 (ACL Anthology 2021.emnlp-main.627) / arXiv:2109.12948, 2021. https://aclanthology.org/2021.emnlp-main.627/
- [Bondarenko2023] Y. Bondarenko, M. Nagel, T. Blankevoort. "Quantizable Transformers: Removing Outliers by Helping Attention Heads Do Nothing". NeurIPS 2023 / arXiv:2306.12929, 2023. https://arxiv.org/abs/2306.12929
- [Chee2023] J. Chee, Y. Cai, V. Kuleshov, C. De Sa. "QuIP: 2-Bit Quantization of Large Language Models With Guarantees". arXiv:2307.13304, 2023. https://arxiv.org/abs/2307.13304
- [Dettmers2022] T. Dettmers, M. Lewis, Y. Belkada, L. Zettlemoyer. "LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale". NeurIPS 2022 / arXiv:2208.07339, 2022. https://arxiv.org/abs/2208.07339
- [Dettmers2023] T. Dettmers, A. Pagnoni, A. Holtzman, L. Zettlemoyer. "QLoRA: Efficient Finetuning of Quantized LLMs". arXiv:2305.14314, 2023. https://arxiv.org/abs/2305.14314
- [Frantar2023] E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh. "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers". ICLR 2023 / arXiv:2210.17323, 2022. https://arxiv.org/abs/2210.17323
- [Google-TPUv5e] Google Cloud. "TPU v5e" documentation (live page). https://docs.cloud.google.com/tpu/docs/v5e
- [Guo2024] H. Guo, W. Brandon, R. Cholakov, J. Ragan-Kelley, E. P. Xing, Y. Kim. "Fast Matrix Multiplications for Lookup Table-Quantized LLMs" (FLUTE). Findings of EMNLP 2024 / arXiv:2407.10960, 2024. https://arxiv.org/abs/2407.10960
- [Intel-AMX-Brief] Intel. "Accelerate Artificial Intelligence (AI) Workloads with Intel Advanced Matrix Extensions (Intel AMX)". Solution brief, 2022-12. https://www.intel.com/content/dam/www/central-libraries/us/en/documents/2022-12/accelerate-ai-with-amx-sb.pdf
- [Intel-ArchDay2021] Intel. "Architecture Day 2021" performance index. Aug 2021. https://edc.intel.com/content/www/us/en/products/performance/benchmarks/architecture-day-2021/
- [Jacob2018] B. Jacob, S. Kligys, B. Chen, M. Zhu, M. Tang, A. Howard, H. Adam, D. Kalenichenko. "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference". CVPR 2018 / arXiv:1712.05877, 2017. https://arxiv.org/abs/1712.05877
- [Kawrakow2023] I. Kawrakow. "k-quants". llama.cpp pull request 1684, merged 5 Jun 2023. https://github.com/ggml-org/llama.cpp/pull/1684
- [Kuzmin2022] A. Kuzmin, M. van Baalen, Y. Ren, M. Nagel, J. Peters, T. Blankevoort. "FP8 Quantization: The Power of the Exponent". NeurIPS 2022 / arXiv:2208.09225, 2022. https://arxiv.org/abs/2208.09225
- [Li2024] S. Li, X. Ning, L. Wang, T. Liu, X. Shi, S. Yan, G. Dai, H. Yang, Y. Wang. "Evaluating Quantized Large Language Models". ICML 2024, PMLR 235:28480–28524 / arXiv:2402.18158, 2024. https://arxiv.org/abs/2402.18158
- [Lin2025] Y. Lin, H. Tang, S. Yang, Z. Zhang, G. Xiao, C. Gan, S. Han. "QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving". Proceedings of the 8th MLSys Conference, 2025 / arXiv:2405.04532, 2024. https://arxiv.org/abs/2405.04532
- [Liu2025] Z. Liu, C. Zhao, I. Fedorov, B. Soran, D. Choudhary, R. Krishnamoorthi, V. Chandra, Y. Tian, T. Blankevoort. "SpinQuant: LLM Quantization with Learned Rotations". ICLR 2025 / arXiv:2405.16406, 2024. https://arxiv.org/abs/2405.16406
- [Micikevicius2022] P. Micikevicius, D. Stosic, N. Burgess, M. Cornea, P. Dubey, R. Grisenthwaite, S. Ha, A. Heinecke, P. Judd, J. Kamalu, N. Mellempudi, S. Oberman, M. Shoeybi, M. Siu, H. Wu. "FP8 Formats for Deep Learning". arXiv:2209.05433, 2022. https://arxiv.org/abs/2209.05433
- [NVIDIA-A100] NVIDIA. "NVIDIA A100 Tensor Core GPU" product page. https://www.nvidia.com/en-us/data-center/a100/
- [NVIDIA-BlackwellUltra-Blog] NVIDIA Technical Blog. "Inside NVIDIA Blackwell Ultra: The Chip Powering the AI Factory Era". 22 Aug 2025. https://developer.nvidia.com/blog/inside-nvidia-blackwell-ultra-the-chip-powering-the-ai-factory-era/
- [NVIDIA-GB300-live] NVIDIA. "GB300 NVL72" product page. https://www.nvidia.com/en-us/data-center/gb300-nvl72/
- [NVIDIA-H100] NVIDIA. "NVIDIA H100 Tensor Core GPU" product page. https://www.nvidia.com/en-us/data-center/h100/
- [NVIDIA-HGX-live] NVIDIA. "NVIDIA HGX Platform" product page. https://www.nvidia.com/en-us/data-center/hgx/
- [NVIDIA-HGXB200-PCF] NVIDIA. "PCF Summary for NVIDIA HGX B200" datasheet. JUL25 (2025). https://images.nvidia.com/aem-dam/Solutions/documents/HGX-B200-PCF-Summary.pdf
- [NVIDIA-Hopper-Blog] NVIDIA Technical Blog. "NVIDIA Hopper Architecture In-Depth". 22 Mar 2022. https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/
- [NVIDIA-L40S] NVIDIA. "NVIDIA L40S" product page. https://www.nvidia.com/en-us/data-center/l40s/
- [NVIDIA-NVFP4-Blog] NVIDIA Technical Blog. "Introducing NVFP4 for Efficient and Accurate Low-Precision Inference". 24 Jun 2025. https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/
- [NVIDIA-T4] NVIDIA. "NVIDIA T4" product page. https://www.nvidia.com/en-us/data-center/tesla-t4/
- [NVIDIA-TRTLLM-Quant] NVIDIA TensorRT-LLM. "Speed up inference with SOTA quantization techniques in TRT-LLM" (docs/source/blogs/quantization-in-TRT-LLM.md). First committed 2024-02-06. https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/blogs/quantization-in-TRT-LLM.md
- [Park2024] G. Park, B. Park, M. Kim, S. Lee, J. Kim, B. Kwon, S. J. Kwon, B. Kim, Y. Lee, D. Lee. "LUT-GEMM: Quantized Matrix Multiplication based on LUTs for Efficient Inference in Large-Scale Generative Language Models". ICLR 2024 / arXiv:2206.09557, 2022. https://arxiv.org/abs/2206.09557
- [PyTorch-gptfast] PyTorch Team. "Accelerating Generative AI with PyTorch II: GPT, Fast". PyTorch blog, 2023. https://pytorch.org/blog/accelerating-generative-ai-2/
- [Sun2024] M. Sun, X. Chen, J. Z. Kolter, Z. Liu. "Massive Activations in Large Language Models". COLM 2024 / arXiv:2402.17762, 2024. https://arxiv.org/abs/2402.17762
- [Tseng2024] A. Tseng, J. Chee, Q. Sun, V. Kuleshov, C. De Sa. "QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks". ICML 2024 / arXiv:2402.04396, 2024. https://arxiv.org/abs/2402.04396
- [Tseng2025] A. Tseng, Z. Sun, C. De Sa. "Model-Preserving Adaptive Rounding" (YAQA). arXiv:2505.22988, 2025. https://arxiv.org/abs/2505.22988
- [Wu2020] H. Wu, P. Judd, X. Zhang, M. Isaev, P. Micikevicius. "Integer Quantization for Deep Learning Inference: Principles and Empirical Evaluation". arXiv:2004.09602, 2020. https://arxiv.org/abs/2004.09602
- [Xiao2023] G. Xiao, J. Lin, M. Seznec, H. Wu, J. Demouth, S. Han. "SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models". ICML 2023, PMLR 202 / arXiv:2211.10438, 2022. https://arxiv.org/abs/2211.10438
- [Yao2022] Z. Yao, R. Yazdani Aminabadi, M. Zhang, X. Wu, C. Li, Y. He. "ZeroQuant: Efficient and Affordable Post-Training Quantization for Large-Scale Transformers". NeurIPS 2022 / arXiv:2206.01861, 2022. https://arxiv.org/abs/2206.01861
- [Yao2023] Z. Yao, X. Wu, C. Li, S. Youn, Y. He. "ZeroQuant-V2: Exploring Post-training Quantization in LLMs from Comprehensive Study to Low Rank Compensation". arXiv:2303.08302, 2023. https://arxiv.org/abs/2303.08302
- [vanBaalen2023] M. van Baalen, A. Kuzmin, S. S. Nair, Y. Ren, E. Mahurin, C. Patel, S. Subramanian, S. Lee, M. Nagel, J. Soriaga, T. Blankevoort. "FP8 versus INT8 for efficient deep learning inference". arXiv:2303.17951, 2023. https://arxiv.org/abs/2303.17951
