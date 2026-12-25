# qsa_select_split_core

Two-stage 16-way split MSD-radix top-K block selector (`QsaSelectSplitLocalCore` + `QsaSelectSplitMergeCore`) for long-context QSA decode (`M = 1`), tree/linear verify (`M = 2..15`), and small-M prefill/follow-up chunks (`1 <= M <= 15`, `nb >= 16,384`, `K = 512`). Both cores support `float32` and `float16` scores via swappable loader hooks, enforce zero stack allocas (`allocas = 0`), and produce 0-ULP bit-exact output matching `QsaSelectPackedCore` (lowest block index wins ties, ascending output order, `2147483647` sentinel padding).

## Graph

```mermaid
flowchart LR
  subgraph S1["Stage 1: qsa_select_split_local_{f32,f16}_g16_t512_k512_d8"]
    l_in["in slot<br/>QsaSelectSplitLocal{F32,F16}G16T512K512D8Loader"]
    l_core["QsaSelectSplitLocalCore<br/>MapCore, G=16, TGS 512, K 512, DIGITS 8"]
    l_st["store slot<br/>QsaSelectSplitLocalStore"]
    l_in --> l_core --> l_st
  end
  subgraph S2["Stage 2: qsa_select_split_merge_{f32,f16}_g16_t1024_k512_d8"]
    m_in["in slot<br/>QsaSelectSplitMerge{F32,F16}G16T1024K512D8Loader"]
    m_core["QsaSelectSplitMergeCore<br/>MapCore, G=16, TGS 1024, K 512, DIGITS 8"]
    m_st["store slot<br/>QsaSelectSplitMergeStore"]
    m_in --> m_core --> m_st
  end
  sc["scores f32|f16 [1, seq_len, nb]"] --> l_in
  sc --> m_in
  l_st --> loc["local_ids i32 [1, seq_len, 8192]"]
  loc --> m_in
  m_st --> ids["ids i32 [1, seq_len, 512]"]
```

## Inputs and outputs

| Stage | Buffer | Type | Shape | Layout |
|---|---|---|---|---|
| Local | `scores` | float32 or float16 | `[1, seq_len, nb]` | Row-contiguous. Partitioned into 16 contiguous slices `[lo, hi)` of `[0, vb)`. |
| Local | `local_ids` | int32 | `[1, seq_len, 8192]` | Row-contiguous (`16 * 512`). Slice `g` writes ascending top-512 IDs or `2147483647` sentinels. |
| Merge | `scores` | float32 or float16 | `[1, seq_len, nb]` | Row-contiguous. Read once per valid candidate ID into zero-alloca registers. |
| Merge | `local_ids` | int32 | `[1, seq_len, 8192]` | Row-contiguous output of Stage 1. |
| Merge | `ids` | int32 | `[1, seq_len, 512]` | Row-contiguous global top-512 IDs in ascending order (`2147483647` padded when `vb < 512`). |

## Dispatch & Single-Owner Switch Rule

- **Stage 1 (`encodeSelectSplitLocal`):** Grid `(16, seq_len, 1)`, TG `(512, 1, 1)`, SMEM `2,208 B` (`selectSplitLocalSmemBytes(512)`).
- **Stage 2 (`encodeSelectSplitMerge`):** Grid `(1, seq_len, 1)`, TG `(1024, 1, 1)`, SMEM `2,336 B` (`selectSplitMergeSmemBytes(1024)`).
- **Barrier:** `encodeSelectSplit` issues `enc.memoryBarrierBuffers()` between Stage 1 and Stage 2; caller issues barriers before reading `ids` or reusing `scores`/`local_ids`.
- **Switch rule (`shouldUseSplitSelect` in `groups/qsa/src/score_select.zig`):** selects split iff `dtype == .float32 and topk == 512 and 1 <= seq_len <= 15 and 16,384 <= nb <= 262,144` (64K..1M tokens). Backed by M5 Ultra KGDAG `race: qsa select` (`> 1.0x` at 64K and `1.6x–6.0x` across `128K..1M` for all `M = 1..15`; `< 64K` stays on single-TG `encodeSelectPacked`).

## Exactness

- Math mode: `.mlx_safe` on all 4 graphs.
- Identical unsigned order keys (`ord_f32`, `ord_f16_u32`) and ascending index scan (`eb < need_eq`) as `QsaSelectPackedCore`.
- Because each slice `g` emits at most 512 IDs in ascending block-ID order over disjoint ascending ranges `[lo_g, hi_g)`, the 8,192 candidates in `local_ids` preserve global ascending block-ID order, guaranteeing 0-ULP equivalence with `QsaSelectPackedCore` including arbitrary ties, `-inf`, NaN, and partial causal visibility (`vb < 512` and `vb > 512`).

## Tests

- Contract & switch-rule unit tests in `groups/qsa/src/score_select.zig`.
- Live GPU 0-ULP parity + dropped-slice and merge-order shader mutants in `tests/gpu_qsa_split_select_parity.zig` (`zig build gpu-qsa-split-select-parity`).
- Metal 4.0 AIR zero-overhead proof (`allocas = 0`, `dag == direct`, mutant catch) in `tools/turbonax_air_check.zig` (`zig build v2-test`).
