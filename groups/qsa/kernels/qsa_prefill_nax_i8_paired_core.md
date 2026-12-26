# qsa_prefill_nax_i8_paired_core

`QsaPrefillNaxI8PairedCore` computes sparse INT8 flash attention for prefill over two query tokens at a time, using the NAX matrix units. It reads quantized Q (`q_q`, `q_s`), block-packed quantized KV (`k_q`, `k_s`, `v_q`), the V scale `vm` and the selected block ids `blocks`, and writes BF16 output `out`. Each query attends to its selected blocks plus the partial tail block. The file also holds the loader (`QsaPairedBlkKvI8Loader`) and the store (`QsaPrefillVmScaleBf16Store`).

## Graph

Example graph: `qsa_prefill_nax_i8_paired_m11_bf16` (`groups/qsa/src/graphs.zig:916`), served for recorded dispatch row L258 (`K21_MODE = 11`). It is a `MapCore` with `QsaPairedBlkKvI8Loader` in `in` and `QsaPrefillVmScaleBf16Store` in `store`.

```mermaid
flowchart LR
  subgraph G["graph qsa_prefill_nax_i8_paired_m11_bf16"]
    in_s["in slot<br/>QsaPairedBlkKvI8Loader"]
    core["QsaPrefillNaxI8PairedCore<br/>MapCore"]
    st["store slot<br/>QsaPrefillVmScaleBf16Store"]
    in_s --> core
    core --> st
  end
  qq["q_q int8 [1, 16, q_len, 256]"] --> in_s
  qs["q_s f32 [16 * q_len]"] --> in_s
  kq["k_q int8 [1, 2, l_pad, 256] (block-packed)"] --> in_s
  ks["k_s f32 [2 * l_pad]"] --> in_s
  vq["v_q int8 [1, 2, l_pad, 256] (block-packed)"] --> in_s
  bl["blocks i32 [1, q_len, 512]"] --> in_s
  vm["vm f32 [1, 2, 256]"] --> st
  st --> out["out bf16 [1, 16, q_len, 256]"]
```

The core reads inputs through loader helpers and writes `out` with `Store::store_pair`; the slot `apply()` functions are not used on the Metal path.

## Inputs and outputs

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `q_q` | int8 | `[1, 16, q_len, 256]` | Row-contiguous, read-only, 16B aligned; head-major `(head * q_len + t) * 256`. |
| `q_s` | f32 | `[16 * q_len]` | Row-contiguous, read-only; one scale per Q row. |
| `k_q`, `v_q` | int8 | `[1, 2, l_pad, 256]` | Row-contiguous, read-only, 4B aligned; block-packed (`BLK_KV = 1`), `l_pad % 4 == 0`. |
| `k_s` | f32 | `[2 * l_pad]` | Row-contiguous, read-only, 16B aligned; one scale per padded row. |
| `vm` | f32 | `[1, 2, 256]` | Row-contiguous, read-only; per-column V scale. |
| `blocks` | int32 | `[1, q_len, 512]` | Row-contiguous, read-only; strictly ascending block ids per token, padded with `0x7fffffff`. |
| `out` | bf16 | `[1, 16, q_len, 256]` | Row-contiguous, written, 8B aligned. |

`l_pad` is the padded KV length (`>= ceilDiv(k_len, 4) * 4`); `n_blk = l_pad / 4`; `TOPK_CAP = 512`.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` | Loader over `q_q`, `q_s`, `k_q`, `k_s`, `v_q`, `blocks` with constants `kGqa`, `kTopkCap`, `kCapR`. | `groups/qsa/src/graphs.zig` (`MAP_SLOTS_QSA`, `node_qsa_paired_blk_kv_i8_loader`) |
| `store` | Hook over `vm` (ro) and `out` (bf16), with `store_pair`. | Same file (`node_qsa_prefill_vm_scale_bf16_store`) |

## Dispatch

- Grid: `(ceilDiv(q_len, 2), 2, 1)` threadgroups. Threadgroup: `(128, 1, 1)` (4 simdgroups, `dh = 0..3`, each owning 64 output dims).
- Threadgroup memory: `12592` bytes (`QsaK21Smem11`, `static_assert` <= 16384).
- Template macros: `TNX_QSA_HEAD_DIM` (256), `TNX_QSA_GQA_SERVED` (8), `TNX_QSA_PREFILL_TOPK_CAP` (512), `TNX_QSA_PREFILL_CAP_R` (514), `static_assert` checked. The generator prepends `groups/common/mpp.metal` (NAX `matmul2d` helpers and mask macros). Kernel params: `q_len`, `offset`, `k_len`, `kb`, `scale`, `h_blk_stride`, `bl_s1`, `bl_s2`, `vm_s1`, `vm_s2`; `h_blk_stride = 0` means `n_blk`.
- Chips: Metal 4.0 with NAX support (`supportsNax()`), else `UnsupportedOperation`. PSO must have SIMD width 32 and at least 128 threads per threadgroup.
- Zig dispatch: `encodePrefillNaxI8Paired` in `groups/qsa/src/prefill.zig`.

## Exactness

- Math mode: `mlx_safe` (served row `tnx_qsa_prefill_nax_i8_paired`).
- Queries `t0 = 2 * tq` and `t1 = t0 + 1` (`t1 = t0` and `has1` false when past `q_len`) attend to KV head `kvh`. A binary search per query gives `nsel`; `LA = nsel0 + (tail > 0)`, `LB = nsel1 + (tail > 0)`.
- Per chunk of up to `CAP_R = 514` blocks, the two sorted block lists merge in shared memory into `uni` entries (block id, 3-bit visible token count for each query; served `kb = 512` is one chunk).
- Per step of 8 union entries: NAX INT8 `16x32x32` QK matmul over 2 channel halves to int32; scores `q_s * scale * log2(e) * k_s`; max over visible tokens; `exp2(s - m) * 127` rounded and clamped to 127 as INT8 P (offset `LOG127 = 6.98868468677`); NAX INT8 PV matmul; f32 accumulate `fma(acc, fac, o * bs)`. Scores and weights use `metal::fast::exp2`. The half-precision exchange buffer is scaled by `1/64` and back.
- Output: `acc * (vm * 1 / (127 * sum))` rounded to bf16; `0.0f` when `sum <= 0`. A non-mergeable MPP tile layout writes NaN poison rather than wrong values.
- Guards: an empty chunk or zero visible blocks writes exact `0.0f` with no KV reads. Block ids outside `[0, n_blk_k)` are masked by unsigned compare to zero valid tokens, so no out-of-bounds read happens.
- The file header states 0-ULP equivalence with `tnx_qsa_prefill_nax_i8_paired` (`src/attention/qsa.metal`, `QSA_KERNEL == 21`, `K21_MODE = 11`) for valid non-negative block ids below the tail block.

## Tests

- `qsa/prefill: comptime ABI slots, GQA=8 / alignment / TOPK_CAP refusals` in `groups/qsa/src/prefill.zig`.
- `tests/qsa_served_gate.zig` family `qsa_prefill_nax_i8_paired` (`runQsaRow`, mutant M7 (`LOG127` shift) in `runQsaKernelMutantTests`): 0-ULP against the verbatim kernel; latent guard tests 1 and 2 in `runQsaSyntheticAndOracleTests` (empty/tail-only chunk gives exact zero; negative block ids match clean blocks). They run from `gpu-parity: served-dispatch PR1 per-row bit-exact (distinct sentinels + guard) + derived f64 oracle` and `gpu-abba: served-dispatch PR1 per-row bit-exact + count-weighted A/B/B/A` in `tests/gpu_served_dispatch_gate.zig`.
- Zero-overhead proof 12 in `tools/turbonax_air_check.zig`.

## Limits

- Needs a Metal 4.0 NAX device. Head dim 256, GQA 8, `TOPK_CAP = 512`, `CAP_R = 514` are fixed.
- The contract refuses `k_len == 0`, `offset + q_len > k_len`, `kb != 512`, `l_pad` smaller than `ceilDiv(k_len, 4) * 4` or not a multiple of 4, `h_blk_stride == 0` when `l_pad` is larger than the minimal padded length, and a non-zero `h_blk_stride != l_pad / 4`.
- `blocks` rows must be strictly ascending; the caller must issue `memoryBarrierBuffers()` between input producers and this kernel.
