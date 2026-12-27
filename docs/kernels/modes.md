# Kernel mode reference

[Kernel catalog](README.md) · [Decode](#decode-and-token-selection) · [HINT8 experts](#hint8-expert-pipeline) · [HINT4 experts](#hint4-expert-pipeline) · [Attention](#query-sparse-attention) · [Qwen4](#qwen4-layer-operations)

A mode number identifies a source branch within a family. For example, HINT4 mode 29 computes gate/up projections while fused HINT8 mode 29 scatters down projections. The numbers are internal implementation details. They are neither pack IDs nor a list of values to set in the environment.

Use the Metal selector to locate the arithmetic and the Zig wrapper to check eligibility and the returned arrays. Some branches are helpers or alternative implementations. A branch in a Metal file alone does not establish that the current wrappers select it.

## Decode and token selection

[Guide](hint8-decode.md) · HINT8_STEP source (`src/w8a8/hint8_decode.metal` on `v1.0.0`) · Dispatch (`src/w8a8/hint8_decode.zig` on `v1.0.0`)

| Step | Operation and output |
|---|---|
| 1, 2 | Sign and rotate the activation, then multiply pre-rotated rows by HINT8 weights. Row scales and block scales select different folds. |
| 3 | Fuse rotation into the product when no other projection needs the rotated rows. |
| 4, 6, 7 | Compute vocabulary winners. Step 4 produces shard results directly. Step 6 emits block values and indices for the reduction in 7. |
| 5 | Read multiple pre-rotated sources for a combined projection. |
| 8 | Multiply quantized inputs and weights, with integer partials per 256 features. |
| 9, 10 | Convert a HINT8 head to affine Q4-G64, then score blocks for argmax. Conversion belongs to weight preparation. |
| 11 | Apply SwiGLU and rotation while projecting a shared expert. |
| 12, 13 | Produce Q4 candidate lists and log-sum-exp partials, then merge them to token IDs and log probabilities. |
| 14, 15 | Prepare a Q2-G64 head and scan it for coarse candidates. The scan can also feed a greedy-only path. |
| 16, 17 | Step 16 merges the coarse winners directly. Step 17 reranks a shortlist using HINT8 weights. A shortlist cannot recover a token dropped by the scan. |
| 18, 19 | Step 18 evaluates an affine Q4 projection. Step 19 rotates and quantizes activation groups and emits sums for affine correction. These are distinct operations. |

For a greedy-only caller, compare both the winning ID and the tie rule. A successful argmax check says nothing about normalized probabilities. For a sampled caller, check the normalization domain and whether reranking was requested.

## HINT8 expert pipeline

[Guide](hint8-moe.md) · FUSED_MOE_MODE source (`src/w8a8/hint8_moe_fused.metal` on `v1.0.0`) · Dispatch (`src/w8a8/hint8_moe_fused.zig` on `v1.0.0`)

For M tokens and k expert choices per token there are P = M × k routed pairs. The router selects experts and scores. Grouping schedules pairs that use the same weights together. Stage 1 produces gate and up features. Stage 2 projects the activated features back to hidden width. The reduction combines contributions for the original token.

| Mode | Work and boundary |
|---|---|
| 17, 27, 40, 47 | Decode routing. The variants combine rotation, router logits, shared gates or top-k selection to different extents. Check the output list before scheduling a separate selection. |
| 34, 35, 50–52 | Prompt and small-batch routing. Mode 35 uses quantized operands. Mode 50 uses one threadgroup, while 51 and 52 split projection and softmax/selection. |
| 7, 8–10 | Mode 7 counts and groups up to 8192 pairs in one threadgroup. For larger work the wrapper uses histogram, scan and scatter. Outputs include tile metadata, source rows and original pair indices. |
| 11–14 | Group small batches, multiply expert rows, combine top-k results and apply the shared gate. |
| 19, 22, 28, 32 | Gather inputs, invert routing order, pair adjacent tiles of the same expert, or group work into resident chunks. These operations have different metadata contracts. |
| 1, 20, 25, 30, 31, 36, 37 | Cooperative Stage 1. Variants change input gathering, tile scheduling and where activation and quantization occur. Check whether the result is gate/up, a floating activation or codes plus scales. |
| 3, 6, 26, 53 | Standalone activation transforms. Mode 3 applies SwiGLU and quantization, 6 returns rotated floating activations, 26 rotates and quantizes already activated rows, and 53 handles split-K input. |
| 4, 5, 15, 16, 24 | Decode Stage 1 and weighted Stage 2, including int8 input forms 15 and 16 and an alternate Stage 1 in 24. |
| 18, 33, 41 | Dense or shared Stage 1 variants. Check whether shared rows are already present in the output. |
| 38, 39, 42, 43 | Reuse repeated expert work, evaluate grouped rows or reduce top-k with a shared contribution. |
| 2, 29 | Cooperative weighted scatter and its fast path. The accumulator format depends on the deterministic mode. |
| 21, 23, 44 | Alternatives to atomic accumulation. Compute sorted outputs and reduce by token, or reduce fixed slots. |
| 45, 46 | Finalize fixed-point sums and build the mode-5 overflow table. The table must be available before a finalizer consumes it. A deferred finalizer may run in HC mode 15. |
| 48, 49 | Allocate the activation workspace or decode HINT4 weights inside Stage 1. The latter shares the fused pipeline with HINT8. |

**Routing example.** With top-2, pair index 5 belongs to input row 2 and choice 1. In the ordinary sorted route, if ORDER[j] is 5 then RMAP[j] is 2. Use the former to find the score and the latter to find the activation. These arrays are not interchangeable. A tile count is the valid prefix length of the tile buffer, not the size of its allocation.

## HINT4 expert pipeline

[Guide](hint4-moe.md) · HINT4_MOE_MODE source (`src/hint4l/moe.metal` on `v1.0.0`) · Dispatch (`src/hint4l/moe.zig` on `v1.0.0`) · Lookup tables (`src/hint4l/lut.metal` on `v1.0.0`)

| Mode | Work and boundary |
|---|---|
| 1 | Expand packed codes and selectors to signed int8 weights. Block scales stay separate. |
| 2, 3, 7 | Gather floating activations for a packed GEMV, perform a weighted Stage 2 or group rows by expert. |
| 4–6 | Cooperative grouped product, weighted scatter and fused gate/up with activation, rotation and quantization. |
| 8–10 | Int8 activation GEMVs for Stages 1 and 2, and a Stage 1 variant with SwiGLU and rotation. |
| 11–14 | Paired Stage 1 and Stage 2, the tile pairing pass and fixed-point finalization. These numbers are not launch order. |
| 15–17 | Small-M specialized Stage 1, weighted Stage 2 and grouped Stage 2 for 16-table G16 banks. |
| 18–20 | Inline G16 Stage 2 with DET5. Mode 18 consumes paired work. Mode 19 handles grouped tiles from the quad route in 20. |
| 21, 22 | Grouped register-lookup Stage 1 with activation and rotation, followed by grouped deterministic Stage 2. |
| 23–25 | Group rows and schedule frequently used experts for weight reuse across bf16 activation tiles. Keep the original pair mapping for the remaining rows. |
| 26–28 | V2 routing, fused Stage 1 and Stage 2. The route accepts at most 2048 pairs, so top-8 permits at most 256 input rows on this route. |
| 29, 30 | Direct packed-weight int8 Stage 1 and DET2 Stage 2. The wrapper calls the HINT8 rotation and quantization pass between them. |

### Following one direct int8 call

Start at [the HINT4 entry points](hint4-moe.md#entry-points). The caller chooses
`moeInlineI8NaxForward` for the direct int8 path. This wrapper rejects
invalid arguments with `error.TurboNaxBadShape`. The caller decides whether to try another path.
Check for 1–256 experts, positive row and top-k counts, and one int32 or uint32 expert index per
token-expert pair. The Stage 2 column tile (`s2_bn`) must be 64 or 128.

The route starts with 64-row tiles. `tile_pair = 1` keeps the original route. With `tile_pair = 2`, HINT8 mode 28 combines adjacent tiles of one expert once for both stages. A 65-row expert yields the descriptor `(first_row, expert, 64, 1)`. The second tile begins at first_row + 64. A raw 128-row descriptor has a different interpretation.

Mode 29 decodes packed G16 weights while computing gate and up. It writes bf16 SwiGLU activations [P, I], where I is the intermediate width. HINT8 mode 26 applies the sign pattern and 256-element Hadamard transform and produces int8 [P, I] plus f32 scales [I/256, P]. Mode 30 reads the original pair order and scores and accumulates weighted contributions. The [DET2 finalizer](../det-i32.md) reconstructs output rows and handles the shared contribution when requested.

Mode 18 decides whether a second tile exists from the descriptor at runtime. Modes 29 and 30 also specialize on TILE_PAIR_T. Referencing that template argument in mode 18 would fail Metal compilation. Keep an independent compile and parity case for each path.

### Checking the direct path

For a dispatch mismatch, check `tile_pair` in both `InlineI8NaxS1CfgKey` and `InlineI8NaxS2CfgKey`.
Both configurations pass it to Metal (`src/hint4l/moe.metal` on `v1.0.0`) as `TILE_PAIR_T`.
Stage 2 also keys on the column tile. A stale configuration can make a correct branch look wrong.

For a numerical mismatch, use this diagnostic comparison. It is a proposed isolation procedure.
The [family coverage notes](hint4-moe.md#how-we-know-it-is-right) describe existing tests.

1. Hold weights, routes, scores and column tile fixed. Use the unpaired call as a control for the paired call. Include an expert with 65 rows so its second tile has one valid row.
2. Compare `moeInlineI8NaxStage1Swiglu` outputs in original pair order, then compare the codes and scales from `moeInlineI8NaxStage1SwigluQuant` separately.
3. Feed the same codes and scales to both variants of `moeInlineI8NaxStage2Det2`. Compare final rows with identical shared inputs. Repeat each arm to distinguish a stable difference from run-to-run variation.

Both arms share arithmetic. Agreement only checks the effect of pairing. For independent checks,
see [integer math](../integer-math.md) and [deterministic scatter](../det-i32.md).

## Query-sparse attention

[Guide](attention.md) · QSA_KERNEL source (`src/attention/qsa.metal` on `v1.0.0`) · Dispatch (`src/attention/qsa.zig` on `v1.0.0`)

| Kernel | Work and boundary |
|---|---|
| 1–4, 12 | Score pooled keys and select causal blocks. Mode 12 uses int8 scoring. Modes 3 and 4 split selection into local and merge steps. |
| 5, 6, 14, 20, 21, 25, 28 | Sparse prompt attention. Variants change the matrix implementation, quantization and how many queries share a KV load. |
| 7–10 | Produce and merge partial attention results for decode and short sequences. Mode 10 is also used by pooled verification. |
| 13, 22–24 | Prepare quantized KV data. Mode 13 is a V preparation branch. Modes 22 and 23 compute and combine statistics for preparation in 24. |
| 15–19 | Tree verification partials, extra-block and decode scoring, and preparation of indexer queries. |
| 26, 31 | Split projections, normalize and apply partial rotary encoding. The fast quantized path has its own rounding sequence. |
| 27, 29 | Dense causal int8 prompt paths. A dense prefix can use different statistics from the sparse suffix. |
| 32, 33, 35, 36 | Fuse scoring and selection, split the scoring work, score batched decode, or prepare pooled key blocks. |
| 34, 37, 40 | Batched verification partials. Mode 37 shares KV across queries. Mode 40 reads a slot-indexed KV pool. |
| 38, 39, 41, 42 | Commit accepted tails, append ring entries, append to a shared KV pool or update the pool's raw tails and completed blocks. |

### Partial attention and state ownership

A split attention pass returns per-partition accumulators and softmax statistics. The merge rescales each nonempty partition to the common maximum before normalizing. Averaging normalized partitions would weight short and long partitions equally. In the small-S merge, zero total mass gives a zero row.

`qsaGatherSdpaTreePooled` launches the mode-40 partial pass and the mode-10 merge. The maximum partition count is taken across lanes. A short lane can therefore share a launch with a much longer one. Verification reads candidate history. Only accepted rows should be committed. Carry the dependency token from the pool update into subsequent pool reads and keep slot IDs aligned with the caller's lane order.

## Qwen4 layer operations

[Guide](qwen4.md) · HC (`src/qwen4/hc.zig` on `v1.0.0`) · Epilogue (`src/qwen4/epilogue.zig` on `v1.0.0`) · GDN (`src/qwen4/gdn_chunk.zig` on `v1.0.0`) · PLE (`src/qwen4/ple.zig` on `v1.0.0`)

| Selector | Modes | Work and boundary |
|---|---|---|
| HC_MODE | 1–3, 7–10 | Normalize residual streams, form injection terms, project down and mix back up. Includes quantized decode and bf16 variants. |
| HC_MODE | 4–6, 11–14 | Prompt norm and quantization, SiLU with row-scale quantization, down projection and up-mixing. Some variants consume a separately prepared activation. |
| HC_MODE | 15, 16 | Combine a deferred write with the next site's work or evaluate a full prompt site. The deferred DET5 path needs its overflow metadata. |
| HC_MODE | 17–20 | Move work across the up-mix boundary, specialize norm/down, rotate mixed rows or reduce router partials. |
| HC_MODE | 21–25 | Small-M norm/quantization, split-K down, SiLU/quantization and up-mix. Mode 24 consumes down partials directly. Mode 25 joins norm and down. |
| EPI_MODE | 1–4 | Gate and rotate GDN or attention results. Modes 3 and 4 also produce quantized activations. |
| EPI_MODE | 5–7, 10, 11 | Project GDN gates, prepare verification inputs and evaluate recurrent tree updates. The combined paths can return projection inputs directly. |
| EPI_MODE | 8, 9 | Prepare attention operands or apply RMS normalization and H256 rotation. |
| EPI_MODE | 12–14 | Prepare quantized GDN inputs and gate projections or commit batched state. |
| WY_KERNEL | 1, 2 | Prepare chunk factors and perform the serial state/output scan. |
| WY_KERNEL | 3–5 | Compute segment-local state effects, propagate boundary state and emit final output. |
| WY_KERNEL | 6–8 | Split the boundary-state propagation of pass 2b into three kernels. Preserve the intermediate state precision. |
| PLE_MODE | 1–5 | Form the embedding gate and normalization, then apply dilated convolution and residual addition. Modes 3 and 4 are the second implementation and 5 combines the two operations. |
| PLE_MODE | 6 | Commit batched embedding history after verification. |

For GDN, compare the recurrent state as well as the output of the current row. For PLE, check the history at a chunk boundary. A correct first-token output cannot reveal a stale state used only on the following call.

## Verification checklist

- Record the family, selector, template values, input types, scale strides and resolved dispatch path. A successful fallback does not exercise the intended specialization.
- Include one full tile and one tail. For paired experts include a one-row second tile. For sparse attention include empty and mixed-length lanes.
- Compare intermediate codes and scales before comparing the final projection. For deterministic scatter, check both normal and overflow cases.
- Distinguish a CPU reference, an unpacked GPU reference, cross-variant bit equality and repeated execution. A tolerance test against one implementation does not prove byte equality with it.
- See the [package tests](../../README.md#tests) for which checks require hardware. The presence of a public parity helper does not mean the test root invokes it.
