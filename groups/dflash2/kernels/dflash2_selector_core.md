# dflash2_selector_core

`dflash2_selector_core.qkh.hpp` holds four DFlash2 drafter/selector cores that run on `MapCore` kind graphs, each with its own loader and store pair in the same file. (The QKV norm+RoPE and SwiGLU graphs in this group use the shared `HeadNormRopeCore` and `MapCore` from `packages/groups/fusion/kernels/`, not this file.)

- `Dflash2EdgesProbsCore`: scores candidate tokens by an edge dot product over `RANK = 256` successor embeddings, adds a unary term, and produces softmax probabilities `probs [R, K, K]` (one row of `K` probabilities per candidate position).
- `Dflash2ScatterProbsCore`: scatters the `K <= 64` candidate ids and probabilities of each row into a dense `out [rows, vocab_size]` F32 buffer that is zero except at the candidate ids.
- `Dflash2SampledSelectCore`: scores candidates, applies softcap, temperature, top-K, top-P and min-P truncation, draws one token by seeded RNG, and writes `picks`, `out_probs` and `chosen_q`.
- `Dflash2OverlapVerdictCore`: walks a draft tree against a wanted token chain and writes the accepted path length, next token and ring-buffer metadata.

## Graph

Built from the KGDAG. Each core is a `MapCore` kind graph in `groups/dflash2/src/graphs.zig`. The example is `dflash2_edges_probs_bf16`.

```mermaid
flowchart LR
  subgraph G["graph dflash2_edges_probs_bf16"]
    act["in slot<br/>Dflash2EdgesProbsLoader"]
    core["MapCore kind<br/>Dflash2EdgesProbsCore"]
    st["store slot<br/>Dflash2EdgesProbsStore"]
    act --> core
    core --> st
  end
  c["cands i32"] --> act
  u["unary f32"] --> act
  hp["hp bf16"] --> act
  pr["pred bf16"] --> act
  su["succ bf16"] --> act
  an["anchor i32"] --> act
  st --> out["probs f32"]
```

| Graph | Core | `in` node | `store` node | SMEM |
|---|---|---|---|---|
| `dflash2_edges_probs_bf16` | `Dflash2EdgesProbsCore` | `Dflash2EdgesProbsLoader` | `Dflash2EdgesProbsStore` | 256 B |
| `dflash2_scatter_probs_f32` | `Dflash2ScatterProbsCore` | `Dflash2ScatterProbsLoader` | `Dflash2ScatterProbsStore` | 528 B |
| `dflash2_sampled_select_bf16` | `Dflash2SampledSelectCore` | `Dflash2SampledSelectLoader` | `Dflash2SampledSelectStore` | 2,064 B |
| `dflash2_overlap_verdict_i32` | `Dflash2OverlapVerdictCore` | `Dflash2OverlapVerdictLoader` | `Dflash2OverlapVerdictStore` | 0 B |

The loader and store `apply` functions read `cands`/`unary`/`want` and write `probs`/`out`/`out_probs`/`path` elementwise; the cores do not call them for their main compute and access the bound buffers (`b.qs__op_*`) directly.

## Inputs and outputs

| Core | Buffer | Type | Shape | Layout |
|---|---|---|---|---|
| EdgesProbs | `cands` | int32 | `[R, K]` | Candidate token ids. |
| EdgesProbs | `unary` | float32 | `[R, K]` | Unary score per candidate. |
| EdgesProbs | `hp` | bfloat16 | `[R, 256]` | Hidden state per row. |
| EdgesProbs | `pred`, `succ` | bfloat16 | `[vocab_size, 256]` | Prediction and successor tables. |
| EdgesProbs | `anchor` | int32 | `[1]` | Anchor token for row `t = 0`. |
| EdgesProbs | `probs` | float32 | `[R, K, K]` | Output; for each `t`, `i` the `K` probabilities at `base = (t*K + i)*K`. |
| ScatterProbs | `ids` | int32 | `[rows, K]` | Candidate token ids. |
| ScatterProbs | `probs` | float32 | `[rows, K]` | Candidate probabilities. |
| ScatterProbs | `out` | float32 | `[rows, vocab_size]` | Dense output, zero elsewhere. |
| SampledSelect | `cands`, `unary` | int32, float32 | `[batch, eff, K]` | Per step candidate ids and unary scores. |
| SampledSelect | `hp` | bfloat16 | `[batch, eff, 256]` | Per step hidden state. |
| SampledSelect | `pred`, `succ` | bfloat16 | `[vocab_size, 256]` | Tables. |
| SampledSelect | `anchor` | int32 | `[batch]` | Start token per batch row. |
| SampledSelect | `inv_temps` | float32 | `[batch]` | Inverse temperature per batch row. |
| SampledSelect | `fmeta` | float32 | `[4]` | `softcap`, `top_p`, `min_p`, `eff_tp`. |
| SampledSelect | `seeds` | uint32 | `[batch, 2]` | Per-row RNG seed (two u32 words). |
| SampledSelect | `picks` | int32 | `[batch, eff]` | Output chosen token. |
| SampledSelect | `out_probs` | float32 | `[batch, eff, K]` | Output per-candidate final probabilities. |
| SampledSelect | `chosen_q` | float32 | `[batch, eff]` | Output probability of the picked candidate. |
| OverlapVerdict | `want` | int32 | `[w_len]` | Wanted next tokens. |
| OverlapVerdict | `tree` | int32 | `[3 * w_len]` | Three arrays of length `w_len`: child token, parent index, leaf flag. |
| OverlapVerdict | `path`, `info`, `pos`, `meta`, `ids`, `aid`, `vidx` | int32 | `[p_len]`, `[4]`, `[1]`, `[5]`, `[q_len]`, `[1]`, `[1]` | Outputs. |

Params: EdgesProbs `k_sel`, `true_mass`; ScatterProbs `k_sel`, `vocab_size`; SampledSelect `eff`, `k_sel`, `top_k`, `true_mass`; OverlapVerdict `w_len`, `p_len`, `q_len`, `max_accept`, `vocab`, `p0`, `head`, `cap`, `kps`, `window`, `mask_token`, `n_chains`, `cur_ctx_len` (u32/i32 mix).

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` | `is_direct_tensor = true`, `uses_tgp_staging = false`, `apply(ctx)` returning F32 (or I32 for OverlapVerdict) | `groups/dflash2/src/graphs.zig` (`makeSimpleMapGraph`, `node` builders per graph); structs in this file |
| `store` | Same flags, `apply(v, ctx)` writing the output buffer | Same files |

Slot contracts are in `makeSimpleMapGraph` in `groups/dflash2/src/graphs.zig`: row-segment granularity, tile `{ m = 1, n = tile_n, k = tile_k }` with `tile_n = K <= 64` and `tile_k = 256` for EdgesProbs/SampledSelect, `256`/`64` for ScatterProbs, `32`/`32` for OverlapVerdict. Type pairs: F32 to F32, and I32 to I32 for OverlapVerdict.

## Dispatch

| Core | Grid | Threadgroup | Threadgroup memory |
|---|---|---|---|
| EdgesProbs | `(k_sel, r, 1)` (dispatcher passes `spec.r` rows) | `(32, 1, 1)` | `sc[64]` floats = 256 B |
| ScatterProbs | `(ceil(vocab_size / 256), rows, 1)` | `(256, 1, 1)` | `ScatterSmem` = 64 int + 64 float + 4 uint words = 528 B |
| SampledSelect | `(1, batch, 1)` | `(256, 1, 1)` | `SampledSelSmem` = 4 arrays of 64 floats/ints plus `tg_chosen_tok` and pad = 1,040 B (`tid == 0` sort/filter arrays are thread-local; `K`, `TOP_K`, `TRUE_MASS` specialized via `[[function_constant(0..2)]]`) |
| OverlapVerdict | `(1, 1, 1)` | `(32, 1, 1)` | 0 B |

- Template arguments: none; constants are fixed in each core (`RANK = 256`, `K <= 64`, `EFF`, `TOP_K`).
- Chips: Metal 4.0 (`metal_simdgroup` for `simd_sum`, `simd_or`); `METAL_ONLY_BACKEND`; dispatcher requires SIMD width 32 and threadgroup limit at least the core's size.
- Zig dispatch: `encodeEdgesProbsWithPso`, `encodeScatterProbsWithPso`, `encodeSampledSelectWithPso`, `encodeOverlapVerdictWithPso` in `groups/dflash2/src/dispatch.zig`.

## Exactness

- Math mode: `mlx_safe` for the served rows (and the default for unserved helper graphs).
- `Dflash2EdgesProbsCore`: each lane loads 8 `pred[r] * hp[r]` products converted to `bfloat` and back to float (`ph0..ph7`, hoisted once). For each candidate `j`, `acc` sums `ph_k * float(succ[cand_tok][lane + 32*k])` in that fixed order then `simd_sum`; `sc[j] = unary[t*K + j] + edge`. Lane 0 finds `m_val` = max finite `sc[j]`; if none or `m_val <= -1e30f` all outputs are `0.0f`, else `e_j = isfinite(sc[j]) ? exp(sc[j] - m_val) : 0.0f`, `sum_e`, `mass = min(1.0f, sum_j exp(u_j))` when `true_mass` else `1.0f`, and `probs = e_j * (mass / sum_e)`. Plain `exp`.
- `Dflash2ScatterProbsCore`: warps 0 and 1 of the first 64 lanes load `ids` and `probs`; `hit_w[sg]` records whether any id of the row falls in the threadgroup's 256-column range; a threadgroup with no hits writes `0.0f` for every column without scanning `K`.
- `Dflash2SampledSelectCore`: for each step `t`, score `sc = u_j + edge`, then `sc = softcap * tanh(sc / softcap)` if `softcap > 0`, times `inv_temps[bi]`. Thread 0 insertion-sorts by score descending with ties by lower index; applies `TOP_K`, `top_p` (`cum < top_p`), and `min_p` (`log(min_p)` threshold) cutoffs; `probs = kept / sum_e`, fallback `1.0f` for `ord[0]` when no mass remains; applies `true_mass` `min(1, sum exp(u) / eff_tp)`; computes SplitMix64-style `u_draw = float(z >> 40) / 2^24` from `base_seed + t * 0x9E3779B97F4A7C15` (**intentional divergence from verbatim v1/plugin `tests/data/v1_dflash2_14487ec6/sampled_select.metal:117`**, which XOR'd `^ (bi * 0xD2B74407B1CE6E93UL)`: solo `bi == 0` stays 0-ULP bit-identical to v1/plugin, while batch slots `bi > 0` intentionally differ because `base_seed = seeds[bi]` is already per-request and dropping the slot XOR preserves per-seed reproducibility independent of batch position); picks the first `j` with `u_draw < cdf`, else the last nonzero. Uses `exp`, `tanh`, `log`.
- `Dflash2OverlapVerdictCore`: runs on lane 0 only. `ok` starts as `want[0] in [0, vocab)`. Walks `tree`: finds the first child `c > cur` with `tree[W + c] == cur && tree[c] == nxt`; stops if leaf `tree[2W + found] != 0`, if not found, or if `len - 1 >= max_accept`. Writes `path[len]`, pads to `p_len` with `cur`, `info = {len, cur, nxt, ok}`, `pos[0] = p0 + len`, ring `meta = {(head + drop + next_skip) % cap, next_eff, cap, kps, window}`, `ids[0] = safe_nxt` and `mask_token` for the rest, `aid[0]`, `vidx[0]`.
- The file headers state exact 0-ULP ports of the v1 `msv_q4dflash2_*` served kernels.

## Tests

- `dflash2: fail-closed domain, alignment, and alias checks` in `groups/dflash2/src/dispatch.zig` (covers `validateEdgesProbs`, `validateScatterProbs`, `validateSampledSelect` and `validateOverlapVerdict`).
- `gpu-pr15-dflash2-verify-parity: 0-ULP + oracles + 21 sentinel GPU mutants across all 4 families` and `gpu-pr15-dflash2-verify-abba: ...` in `tests/gpu_pr15_dflash2_verify_gate.zig`.
- `gpu-dflash2-kgdag-parity: ...` and `gpu-dflash2-kgdag-abba: ...` in the same file.

## Limits

- Selector `k_sel` must be `1..64` (`InvalidSelectorTopK` otherwise); `vocab_size > 0`; `r > 0` for EdgesProbs; `rows > 0` for ScatterProbs; `batch` `1..16` for SampledSelect; `eff > 0`.
- OverlapVerdict requires `w_len`, `p_len`, `q_len` in `1..32`, `n_chains` in `1..p_len`, `cap > 0`, `window > 0`, `cur_ctx_len <= window`; `cur_ctx_len == 0` is passed to the kernel as `window`.
- OverlapVerdict outputs must not alias inputs or each other; all buffers 4-byte aligned (2-byte for bf16 tables).
- EdgesProbs and SampledSelect assume `pred` and `succ` tables have `vocab_size * 256` BF16 elements each; candidate ids are not bounds-checked against `vocab_size` in the kernel.
- Metal only; SIMD width must be 32.
