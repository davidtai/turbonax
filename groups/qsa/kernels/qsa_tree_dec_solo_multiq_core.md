# qsa_tree_dec_solo_multiq_core

`QsaTreeDecSoloMultiqCore` computes split-KV attention partials for the QSA multi-query verify step (tree or linear mask) over a shared KV head. One threadgroup handles one `(split, kv_head)` pair: it unions the selected history blocks across all `qL` queries, streams each KV token once from DRAM into shared memory, and updates one online-softmax accumulator per query for 8 query heads. It writes partial accumulators and `(m, l)` pairs in the layout that `QsaSmallSMergeCore` merges. Six variants `w2`, `w3`, `w4`, `w5`, `w6` and `w8` share the core and differ in the maximum number of queries (`kMaxW`). The file holds the loader template and its six wrappers, and the store hook struct.

## Graph

Example graph: `qsa_tree_dec_solo_multiq_w3_bf16` (`groups/qsa/src/graphs.zig:2178`, served base name `tnx_qsa_tree_dec_solo_multiq`). The six graphs are made by `makeTreeSoloGraph` (`:2120`).

```mermaid
flowchart LR
  subgraph G["graph qsa_tree_dec_solo_multiq_w3_bf16"]
    in_s["in slot<br/>QsaTreeDecSoloW3Loader<br/>kMaxW=3, kGqa=8"]
    core["QsaTreeDecSoloMultiqCore<br/>MapCore, MAX_W=3"]
    st["store slot<br/>QsaTreeDecSoloMultiqStore"]
    in_s --> core
    core --> st
  end
  qb["qb bf16 [16, q_tot, 256]"] --> in_s
  nkb["nkb bf16 [2, nk_len, 256]"] --> in_s
  nvb["nvb bf16 [2, nk_len, 256]"] --> in_s
  blkb["blkb i32 [q_tot, bl_s2]"] --> in_s
  ancb["ancb u32 [anc_len]"] --> in_s
  hk0["hk0 bf16 [2, hk_cap, 256]"] --> in_s
  hv0["hv0 bf16 [2, hv_cap, 256]"] --> in_s
  st --> pacc["pacc f32 [16, m_chunk, NS, 256]"]
  st --> pml["pml f32 [16, m_chunk, NS, 2]"]
```

The exposed core type is `QsaTreeDecSoloMultiqCore`. Each `QsaTreeDecSoloW<n>Loader` wraps `QsaTreeDecSoloMultiqLoader<n>` as `Impl`, and the core reads `Binding::in_t::Impl::kMaxW` and `kGqa` to size its shared-memory struct and loops. The core reads all buffers through `Bindings` directly; the `apply` methods serve the slot contracts.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `qb` | bfloat16 | `[1, 16, q_tot, 256]`, `q_tot >= row_off + q_len` | Strided with `s3 == 1`, `s2 >= 256`, `s1 >= q_tot * s2`. Head `head`, row `row_off + w`: `head * q_st1 + (row_off + w) * q_st2`. |
| `nkb`, `nvb` | bfloat16 | `[1, 2, nk_len, 256]` | Same strided rules. New-token keys and values for the 2 KV heads. |
| `blkb` | int32 | `[1, q_tot, bl_s2]` or `[q_tot, bl_s2]`, `bl_s2 >= kb` | Row-contiguous, 4-byte aligned. Sorted block ids per query row, `0x7fffffff` sentinel padding. |
| `ancb` | uint32 | `[anc_len]`, at least `row_off + q_len` when `tree_mode`, else `>= 1` | Row-contiguous, 4-byte aligned. Tree ancestor bitmask per query row (low bits index `nk_len`). |
| `hk0`, `hv0` | bfloat16 | `[1, 2, hk_cap, 256]`, `hk_cap >= max(1, p0)` | Strided like `qb`. History keys and values for the 2 KV heads. |
| `pacc` | float32 | `[16, m_chunk, n_splits, 256]` | Row-contiguous, 16-byte aligned. Written for every head `0..15` of each query row that belongs to the chunk. |
| `pml` | float32 | `[16, m_chunk, n_splits, 2]` | Row-contiguous, 4-byte aligned. `(-INFINITY, 0)` when the split contributed no tokens. |

`TreeDecSoloMultiqParams` (`groups/qsa/src/graphs.zig:2377`) holds `ratio`, `scale_bits`, `m_chunk`, `bl_s2`, `chunk_row0`, `row_off`, `q_len`, `p0`, `nb_blk_limit`, `nk_len`, `tree_mode`, `kb`, the ten strides (`q_st1`, `q_st2`, `nk_st1`, `nk_st2`, `nv_st1`, `nv_st2`, `hk_st1`, `hk_st2`, `hv_st1`, `hv_st2`) and `n_splits`.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` | A loader with typedef `Impl` exposing `kMaxW` (2..8; 7 requests use 8) and `kGqa = 8`, declaring the seven read-only buffers. | `groups/qsa/src/graphs.zig` (`TREE_SOLO_SUPPORTED_MAX_WS`, `makeTreeSoloLoader`, the six `node_qsa_tree_solo_w*_loader` nodes) |
| `store` | A hook over `pacc` and `pml` (F32 rows). | Same file (`node_qsa_tree_solo_store`) |

`kMaxW` selects the compile-time loop count, the shared-memory size `treeSoloSmemBytes(max_w)` and the generated kernel (`qs_fus__qsa_tree_dec_solo_multiq_w<N>_bf16`). The core ignores the `store` struct: it writes `pacc` and `pml` directly.

## Dispatch

- Grid: `(n_splits, 2, 1)` threadgroups. Threadgroup: `(256, 1, 1)` threads (8 simdgroups; simdgroup `sgid` of threadgroup `hk_id` is query head `hk_id * 8 + sgid`).
- Threadgroup memory: `treeSoloSmemBytes(max_w)` in `groups/qsa/src/graphs.zig:2044`: `max(8192, max_w * 2048) + 2560 + max_w * 108 + 56`, rounded to 16 bytes. The union holds either the history block lists `b_sm[max_w][512]` or the KV tile `k_tg[8][32]` + `v_tg[8][32]` of `uint4` (8 KV tokens x 256 bf16), then `slice_uni[640]` and the per-query bookkeeping. Compile-time checks require the struct to fit in 16384 bytes for `max_w <= 6` and 24576 bytes for `max_w = 8`.
- Compile-time constants: `kMaxW` (2..8), `GQA = 8`, `K37_MAX_KB = 512`, `K37_SLICE_CAP = 640`; the block-id/query-mask packing uses `K37_WMASK_BITS` 5 for `max_w <= 5` and 8 otherwise. No function constants.
- Chips: Metal 4.0. The dispatch checks the device is Metal, the SIMD width is 32 and the threadgroup limit is at least 256.
- Zig dispatch: `encodeTreeDecSoloMultiq` and `encodeTreeDecSoloMultiqWithPso` in `groups/qsa/src/verify_tree_sdpa.zig`; `planTreeDecSoloSplits` gives `n_splits`; `maxWForQLen` maps `q_len` to the variant (`7` and `8` use `w8`).

## Exactness

- Math mode: `mlx_safe` (served rows of `tnx_qsa_tree_dec_solo_multiq`).
- Shared-memory layout: the core reuses one 8 KB+ union for history block lists and, after a barrier, for the KV tile. `b_sm` is written and fully consumed before `k_tg`/`v_tg` are written. For `kMaxW <= 5` (`w2..w5`), Phase 2 runs in a single KV pass over all queries (`0 B` AGX stack). For `kMaxW > 5` (`w6`, `w8`), Phase 2 runs in 2 passes of `(kMaxW + 1) / 2` queries (`3` for `w6`, `4` for `w8`) separated by a threadgroup barrier so every variant stays in registers (`0 B` AGX stack, avoiding stack slots where values parked on the stack come back as zero under concurrent multi-TG execution) while keeping 0-ULP bit-exact per-query accumulation.
- History union: each split takes a contiguous range of the union of history blocks, split across `NS` threadgroups. With `KB == 0` the union is all complete history blocks `0 .. p0/4 - 1`. With `KB > 0` (block lists), identical lists across queries take the fast path (`tot_diff == 0`); otherwise per-query lists are deduplicated into `(block_id, query_mask)` entries. Negative block ids are dropped (a `0` entry in `slice_uni`).
- Softmax: dot products use `scale * log2(e)` folded into the query, two fp32 accumulators per lane, and `simd_shuffle_xor` reductions (`reduce8_scalars`). Running max `st.m` initializes to `-INFINITY`; the online update uses `m_new = max(st.m, bm)`, `factor = (st.m == -INFINITY) ? 0 : exp2(st.m - m_new)`, `p_wt = (y == -INFINITY) ? 0 : exp2(y - m_new)` (so `NaN` on any valid lane, including partial tiles with masked `-INFINITY` lanes, propagates into `st.l` and `st.a0`/`st.a1`), and `fma` into `float4` value accumulators. A lane whose token is not visible to query `w` uses `y = -INFINITY`. On store, empty splits (`st.l <= 0.0f`) run a cold `Q` non-finite check (catching `Q = -Inf` all-scores `-Inf`), and any non-finite `st.l`/`st.m` stores `(qNaN, qNaN)` while finite empty splits store `(-INFINITY, 0)`.
- The file header states exact 0-ULP equivalence with `src/attention/qsa.metal` (`QSA_KERNEL == 37`, `QSA_TREE_BATCH_SOLO == 1`, `K37_ALLOW_W8 == 1`, `GQA == 8`).

## Tests

- `qsa/verify_tree_sdpa: W=2..8 routing, L49 merge domain, and PSO guards` in `groups/qsa/src/verify_tree_sdpa.zig` (covers `maxWForQLen`, `treeSoloBundleForQLen`, `planTreeDecSoloSplits`, `treeSoloSmemBytesForQLen`, contract validation and the wrong-variant PSO check).
- `verifyTreeSdpaAndMerge` in `tests/gpu_pr14_mtp_verify_gate.zig`: cases for W=2, 3, 4, 5, 6 and 8 (linear and tree mode, distinct and shared block lists, `nb_blk_limit` 0 and 1026, a small `p0=123`/`kb=32` case and an f64 oracle case at `p0=514`); rows L83 (W=3) and L86 (W=4) carry recorded `row_line` values. Mutant `tree_dec_solo_pwt_scale`. Run from `gpu-pr14-mtp-verify-parity: 8 MTP verify kernels 0-ULP + oracles + 8 GPU mutants` and `gpu-pr14-mtp-verify-abba: ...` in the same file.
- Zero-overhead proof: none found.

## Limits

- `q_len` must be in 2..8 (7 uses `w8`); `nk_len` in `[q_len, 16]`; `(p0 % ratio) + nk_len <= 16`; `kb` in 1..512; `ratio == 4`; `m_chunk` in 1..32; `row_off >= chunk_row0` and `(row_off - chunk_row0) + q_len <= m_chunk`.
- `scale` must be finite and `> 0`. `blkb` needs `bl_s2 >= kb`; `ancb` needs at least `row_off + q_len` entries when `tree_mode`.
- `kGqa == 8` (16 query heads = 2 KV heads x 8) and head dim 256 are fixed.
- The history union holds at most 640 entries per split (`K37_SLICE_CAP`) and 512 history blocks per query (`K37_MAX_KB`).
- `pacc` needs 16-byte alignment (for `float4` stores); the dispatch refuses other offsets. `pacc` and `pml` must not overlap any input buffer or each other (the contract's alias check refuses it).
- The caller must insert a buffer barrier before reading `pacc`/`pml` in the merge and before reusing inputs.
- Metal only; no fallback on other backends.
