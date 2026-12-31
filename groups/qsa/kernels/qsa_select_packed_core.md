# qsa_select_packed_core

`QsaSelectPackedCore` selects the top-K block ids from one row of QSA indexer scores with a packed multi-pass radix histogram. For each query row it takes the first `vb` entries of the row, finds the K-th largest value threshold, and writes the K indices of the values above the threshold, with ties taken in index order. Four served policies share the one core and differ only in the loader struct (score dtype, threadgroup size, K, radix digits and items per thread). The file also holds the loader structs and the id store hook.

## Graph

Example graph: `qsa_select_packed_f16_t512_k512_d8` (`groups/qsa/src/graphs.zig:843`). The four sibling graphs are listed in `GRAPHS` (`:2184`).

```mermaid
flowchart LR
  subgraph G["graph qsa_select_packed_f16_t512_k512_d8"]
    in_s["in slot<br/>QsaSelectHalf512K512D8Loader"]
    core["QsaSelectPackedCore<br/>MapCore, TGS 512, K 512, DIGITS 8"]
    st["store slot<br/>QsaSelectIdStore"]
    in_s --> core
    core --> st
  end
  sc["scores f16 [1, seq_len, nb]"] --> in_s
  st --> ids["ids i32 [1, seq_len, 512]"]
```

The loader macro `QS_DEFINE_QSA_SELECT_LOADER` (`qsa_select_packed_core.qkh.hpp:79`) generates each policy struct. Its constants `kIsHalf`, `kTgs`, `kTopK`, `kDigits` and `kItemsThr` are read by the core at compile time. The core calls `Loader::row_ptr`, `is_vec16_aligned`, `is_vec4_aligned`, `load_u4`, `load_v4` and `load_scalar`, and `Store::row_ptr` and `write_id`.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `scores` | float16 or float32, matching the policy | `[1, seq_len, nb]` | Row-contiguous. Row `r` starts at `scores + r * nb`; each thread reads its `kItemsThr` items at `base_t = tid * kItemsThr` when `nb <= TGS * itemsThr`, else in a streaming fallback over 4-item chunks. |
| `ids` | int32 | `[1, seq_len, topK]` | Row-contiguous. Row `r` at `ids + r * topK`. Unfilled slots hold the sentinel `2147483647` (when `vb <= topK`). |

`SelectPackedParams` (`groups/qsa/src/graphs.zig:2274`) carries `seq_len`, `nb`, `q_offset` and `ratio`. The policy constants are in `SelectPolicyConfig` (`:770`): `SELECT_F16_T512_K512_D8`, `SELECT_F32_T512_K512_D11`, `SELECT_F16_T128_K512_D8`, `SELECT_F16_T512_K512_D11`.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` | A loader struct with `ElemT`, `kIsHalf`, `kTgs`, `kTopK`, `kDigits`, `kItemsThr`, and the `row_ptr`, alignment, `load_u4`, `load_v4`, `load_scalar` helpers. | `groups/qsa/src/graphs.zig` (`SELECT_*` configs, `makeSelectLoader`, the five `node_qsa_select_*_loader` nodes) |
| `store` | A hook with `row_ptr(b, row, ktop)` and `write_id(outp, pos, val)`. | Same file (`node_qsa_select_id_store`) |

A new policy is a new `SelectPolicyConfig` and loader struct; the core body needs no change.

## Dispatch

- Grid: `(1, seq_len, 1)`. Threadgroup: `(kTgs, 1, 1)` (128 or 512 threads, 4 or 16 simdgroups).
- Threadgroup memory: `selectSmemBytes(tgs, digits)` in `groups/qsa/src/graphs.zig:789`: histogram `hist_db * banks * bins * 4` bytes (bins 256 and 2 banks for 8 digits; 2048 bins and 1 bank for 11 digits; double-buffered when 8 digits and `tgs >= 64`), plus `((2 * nsimd * 4) + 15) & ~15` bytes of simdgroup totals, plus 32 bytes of shared selected-digit slots.
- Template constants: the loader-held `kTgs`, `kTopK`, `kDigits`, `kIsHalf`, `kItemsThr`; radix level widths are 8,8,... for 8 digits, 11,11,10 for float32 or 11,5 for float16 with 11 digits.
- Function constants: all four graphs declare `ratio` as a function constant (`makeSelectGraph`, `groups/qsa/src/graphs.zig:841`). `seq_len`, `nb` and `q_offset` stay in `SelectPackedParams`.
- Chips: Metal 4.0 only (it uses `metal::atomic_uint` in threadgroup memory and `simd_prefix_exclusive_sum`). The dispatch checks the device is Metal, the SIMD width is 32 and the threadgroup limit is at least `tgs`.
- Zig dispatch: `encodeSelectPacked` in `groups/qsa/src/score_select.zig:349` (unspecialized pipeline). `groups/qsa/src/select_packed_fc.zig` holds the specialized forms: `encodeSelectPackedFc` (`:51`; it refuses when `prewarmSelectPackedFc` (`:34`) has not compiled the pipeline), `encodeSelectAutoFc` (`:112`) and `buildSelectPackedFnConstants` (`:14`).

## Many requests

`qsa_select_packed_requests_f32` selects the blocks of every row of many requests in one launch, with the constants of the `f32_t512_k512_d11` policy. The launch form comes from v1's `QSA_SELECT_BATCH 1`.

- Grid: `(1, most rows of a request, requests)`. Threadgroup: `(512, 1, 1)`.
- `scores` is `[requests, w_max, nb_max]` and `ids` is `[m_tot, 512]`: row `r` of a request goes to `ids` row `row0 + r`.
- A request with `pos` tokens and `extra_blocks` new blocks takes part with its first `pos / 4 + extra_blocks` columns, as in a decode step of one request. Hidden blocks have the score `-inf`.
- `ratio` is a function constant; `w_max` and `nb_max` are in `SelectPackedRequestsParams`.
- **Main model only**, as the [score](qsa_score_decode_core.md#many-requests) that it reads.
- Zig dispatch: `encodeSelectRequestsWithPsos` in `groups/qsa/src/many_requests.zig`. When the longest request has 16,384 blocks or more, it launches the [split over several threadgroups](qsa_select_split_core.md#many-requests) instead.

## Exactness

- Math mode: `mlx_safe` (the five served rows `qsa_select_packed_*`).
- Score order: values are mapped to unsigned order keys (`ord_f32`, `ord_f16_u32` in namespace `qs_qsa_select_detail`): NaN maps to the largest key `0xFFFFFFFF`, both signed zeros map to the same key `0x80000000`, negatives are bit-inverted, positives have the sign bit set. Float16 keys are the 16-bit order shifted up 16 bits, so a float16 threshold compares correctly against 32-bit float keys.
- Threshold: the histogram finds the K-th largest order key; `T_thresh` is that key with lower bits zeroed when a level stops early. Values `> T_thresh` are selected first, then values `== T_thresh` in ascending index order until K ids are written. `pos < KTOP` guards every write.
- Fast exit: when `vb <= KTOP`, the row writes `0 .. vb-1` and fills the rest with `2147483647` without reading any score.
- The file header states exact 0-ULP equivalence with `src/attention/qsa.metal` (`QSA_KERNEL == 2`, `QSA_SELECT_PACKED == 1`, `K2_FAST == 1`), including odd `nb` such as 4431.

## Tests

- `qsa/score_select: ABI slots, odd nb=4431 acceptance, and policy dtype/K/window refusals` in `groups/qsa/src/score_select.zig:410`.
- `runQsaRow` (the `.qsa_select_packed` branch) and mutant M6 (`QsaSelectPackedCore`, radix digit shift) in `tests/qsa_served_gate.zig`, reached through `gpu-parity: served-dispatch PR1 ...` and `gpu-abba: served-dispatch PR1 ...` in `tests/gpu_served_dispatch_gate.zig`.
- Many requests: `gpu-qsa-requests-score-parity` in `tests/gpu_qsa_requests_score_parity.zig`, with three broken select kernels.
- Zero-overhead proof `qsa_select_packed_f16_t512_k512_d8` (proof 11, `tools/turbonax_air_check.zig:789`): the AIR of the generated kernel must equal that of a direct kernel calling `QsaSelectPackedCore` with `QsaSelectHalf512K512D8Loader` and `QsaSelectIdStore`, and a `+ 1` mutant on the id store must differ. It runs as part of `zig build v2-test` and `zig build test` (`run_air_check` in `build.zig`).

## Limits

- The dispatch refuses `ratio != 4`, `q_offset < 0`, and a score dtype that does not match the policy.
- Policy windows: all policies require `nb >= topK`. A policy with 8 digits requires `nb <= tgs * items_thr` (8192 for `t512`, 4096 for `t128`); the 11-digit policies continue to the streaming path for larger `nb`.
- `seq_len` must be at least 1. `ids` must not overlap `scores`; the contract's alias check refuses it.
- One threadgroup per row; there is no cross-threadgroup reduction.
- The caller must insert a buffer barrier before reading `ids` or reusing inputs; the dispatch does not.
- Metal only; no fallback on other backends.
