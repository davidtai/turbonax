# qsa_kvprep_core

The file holds three cores for the sparse-attention KV statistics and INT8 cache (head dim 256, 2 KV heads, BF16). `QsaKvStatsPartCore` sums K and takes the largest |V| per split. `QsaKvStatsMergeCore` combines the splits into the K mean `k_mu` and the V scale `vm`. `QsaKvPrep256Core` quantizes `k - k_mu` and V (scaled by `vm / 127`) to INT8 with one K scale `ks` per row. They run in that order when a layer's KV cache is written.

## Graph

Example graphs: `qsa_kvstats_part_bf16` (`graphs.zig:381`, recorded dispatch row L254), `qsa_kvstats_merge_f32` (`graphs.zig:472`, row L253), and `qsa_kvprep_256_blk_bf16` (`graphs.zig:617`, row L257) / `qsa_kvprep_256_flat_bf16` (`graphs.zig:618`, row L761) in `groups/qsa/src/graphs.zig`. Each is a `MapCore` with a loader in `in` and a store in `store`. The kvprep store's `kBlkKv` constant (true or false) picks block-packed or flat output.

```mermaid
flowchart LR
  subgraph S1["graph qsa_kvstats_part_bf16"]
    in1["in slot<br/>QsaKvStridedBf16Loader"]
    c1["QsaKvStatsPartCore<br/>MapCore"]
    st1["store slot<br/>QsaKvStatsPartStore"]
    in1 --> c1
    c1 --> st1
  end
  subgraph S2["graph qsa_kvstats_merge_f32"]
    in2["in slot<br/>QsaKvStatsPartLoader"]
    c2["QsaKvStatsMergeCore<br/>MapCore"]
    st2["store slot<br/>QsaKvStatsMergeStore"]
    in2 --> c2
    c2 --> st2
  end
  subgraph S3["graph qsa_kvprep_256_blk_bf16 / flat"]
    in3["in slot<br/>QsaKvPrepBf16Loader"]
    c3["QsaKvPrep256Core<br/>MapCore"]
    st3["store slot<br/>QsaKvBlockPackedStore (blk) or QsaKvFlatStore (flat)"]
    in3 --> c3
    c3 --> st3
  end
  k["k bf16 [1, 2, len, 256]"] --> in1
  v["v bf16 [1, 2, len, 256]"] --> in1
  st1 --> part["part f32 [2, 2, n_splits, 256]"]
  part --> in2
  st2 --> kmu["k_mu f32 [1, 2, 256]"]
  st2 --> vm["vm f32 [1, 2, 256]"]
  k --> in3
  v --> in3
  kmu --> in3
  vm --> in3
  st3 --> kq["kq int8 [1, 2, l_pad, 256]"]
  st3 --> ks["ks f32 [2 * l_pad]"]
  st3 --> vq["vq int8 [1, 2, l_pad, 256]"]
```

The cores call hook helpers on `Bindings`; the slot `apply()` functions are not used on the Metal path.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `k`, `v` | bf16 | `[1, 2, len, 256]` | Strided view, read-only, 16B aligned; `s3 = 1`, `s2 = 256`, `s1 >= len * 256`. |
| `part` | f32 | `[2, 2, n_splits, 256]` | Row-contiguous, written by part, read-only for merge; `n_splits = planKvStatsSplits(k_len)`; `[0]` K sums, `[1]` V max-abs. |
| `k_mu`, `vm` | f32 | `[1, 2, 256]` | Row-contiguous; written by merge, read-only for prep. |
| `kq`, `vq` | int8 | `[1, 2, l_pad, 256]` | Row-contiguous, written, 8B aligned; `l_pad = ceilDiv(kv_len, 4) * 4` (blk) or `kv_len` (flat). |
| `ks` | f32 | `[2 * l_pad]` | Row-contiguous, written; one scale per padded row; 0 on padding rows. |

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| part `in` / `store` | Loader over `k`, `v` with `accumulate_split`; store over `part`. | `groups/qsa/src/graphs.zig` (`node_qsa_kv_strided_bf16_loader`, `node_qsa_kvstats_part_store`) |
| merge `in` / `store` | Loader over `part` with `load_and_reduce`; store over `k_mu`, `vm`. | Same file (`node_qsa_kvstats_part_loader`, `node_qsa_kvstats_merge_store`) |
| prep `in` | Loader over `k`, `v`, `k_mu`, `vm`. | Same file (`node_qsa_kvprep_bf16_loader`) |
| prep `store` | Hook over `kq`, `ks`, `vq` with constant `kBlkKv` and `byte_offset`, `store_k_pad_zero`, `store_kv`. | Same file (`node_qsa_kv_block_packed_store`, `node_qsa_kv_flat_store`) |

## Dispatch

- Stats part: grid `(n_splits, 4, 1)`, threadgroup `(32, 8, 1)` (8 simdgroups); threadgroup memory 8192 bytes (`sm[8][256]` f32), one `threadgroup_barrier`. Kernel params: `hkv`, `k_len`, `n_splits`, `k_s1..3`, `v_s1..3`.
- Stats merge: grid `(1, 2, 1)`, threadgroup `(256, 1, 1)`; threadgroup memory 0. Kernel params: `hkv`, `k_len`, `n_splits`.
- KV prep: grid `(ceilDiv(2 * l_pad, 8), 1, 1)`, threadgroup `(256, 1, 1)` (8 simdgroups, one row `r` each); threadgroup memory 0. Template macro `TNX_QSA_HEAD_DIM` (256, `static_assert`). Kernel params: `hkv`, `kv_len`, `k_s1..3`, `v_s1..3`, `mu_s1`, `mu_s2`, `vm_s1`, `vm_s2`.
- Chips: Metal 4.0 (`__METAL_VERSION__ >= 400`). The dispatch refuses non-Metal devices and a PSO with SIMD width != 32 or fewer than 256 threads per threadgroup.
- Zig dispatch: `encodeKvStatsPart`, `encodeKvStatsMerge`, `encodeKvPrep256`, `planKvStatsSplits` in `groups/qsa/src/prep.zig`.

## Exactness

- Math mode: `mlx_safe` (served rows `tnx_qsa_kvstats_part`, `tnx_qsa_kvstats_merge`, `tnx_qsa_kvprep_256`).
- Stats part: simdgroup `sg` handles rows `l_beg + sg` stepping by 8; lane owns columns `lane * 8 .. +7`. K accumulates plain sums in f32, V `max(|x|)` starting from 0. Partials meet in `sm[8][256]`; `col = sg * 32 + lane` sums (K) or maxes (V) rows `r = 0..7` in order.
- Stats merge: `k_sum = sum` over splits in order; `v_mx = max` over splits from 0; `k_mu = k_sum / max(k_len, 1)`; `vm = v_mx`.
- KV prep: `ky = k - k_mu`; `ksc = max(simd_max(|ky|), 1e-20) / 127`; `kq = clamp(rint(ky / ksc), -127, 127)`. V scale per column `max(vm[col], 1e-20) / 127`; `vq = clamp(rint(v / sc), -127, 127)`. Lane 0 writes `ks[r] = ksc`. Padding rows (`l >= kv_len`, blk store only) write zero `kq`, `vq` and `ks`.
- NaN and Inf: every maximum and floor above works on the bits, so a NaN or an Inf in V stays in `vm` of its column, and one in K stays in `k_mu` of its column. `k_mu` is the mean over the whole cache, so one NaN in K makes `ks` of every row of that head NaN, also of earlier tokens.
- Layouts: block-packed `byte_offset = (h * n_blk + (l >> 2)) * 1024 + (lane >> 2) * 128 + (l & 3) * 32 + (lane & 3) * 8` with `n_blk = ceilDiv(kv_len, 4)`; flat `r * 256 + lane * 8`.
- The file header states 0-ULP equivalence with `tnx_qsa_kvstats_part`, `tnx_qsa_kvstats_merge` and `tnx_qsa_kvprep_256` (`src/attention/qsa.metal`).

## Tests

- `qsa/prep: comptime ABI slots and fail-closed contracts` in `groups/qsa/src/prep.zig`.
- `tests/qsa_served_gate.zig` families `qsa_kvstats_part`, `qsa_kvstats_merge`, `qsa_kvprep_256` (`runQsaRow`, `runQsaSyntheticAndOracleTests` and mutants M2, M3, M4 in `runQsaKernelMutantTests`): 0-ULP against the verbatim kernels, synthetic `kv_len = 65` f64/f32 oracle. They run from `gpu-parity: served-dispatch PR1 per-row bit-exact (distinct sentinels + guard) + derived f64 oracle` and `gpu-abba: served-dispatch PR1 per-row bit-exact + count-weighted A/B/B/A` in `tests/gpu_served_dispatch_gate.zig`.
- Zero-overhead proof 9 (`qsa_kvprep_256_blk_bf16`) in `tools/turbonax_air_check.zig`; none found for flat, part or merge.
- `gpu-quantizer-nonfinite:` in `tests/gpu_quantizer_nonfinite_test.zig`: part, merge, prep and the sparse attention in one run, with a NaN, +Inf or -Inf in K or V.

## Limits

- `hkv = 2`, head dim 256, `k_len > 0`, `s2 = 256`, `s3 = 1`, `s1 >= len * 256` are required.
- Part and merge must agree on `n_splits = min(64, ceilDiv(k_len, 256))`; merge refuses `k_len == 0`.
- Flat KV prep refuses `kv_len` not a multiple of 4; block-packed pads up to a multiple of 4 and expects outputs sized for the padded length.
- The caller must issue `enc.memoryBarrierBuffers()` between part, merge and prep.
- Metal only; no fallback on other backends.
