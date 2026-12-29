# hc_affine_q8g64_prefill_norm_core

`hc_affine_q8g64_prefill_norm_core.qkh.hpp` holds `HcAffineQ8G64PrefillNormCore` and its hooks. It is launch 1 of
the 4-launch affine Q8-G64 prefill Hyper-Connection path (`HC = 4`, `H = 2048`, `K = 8192`). One threadgroup handles
one token. It can first apply the deferred residual write `h_next = bf16(h_in + bf16(prev_out * prev_inj))`. It then
computes the per-stream BF16 RMSNorm of the 4 streams and writes `xn`. It can also project `xn` onto the affine
Q8-G64 inject weights in the same pass and write the gate `inj = 2 * sigtab[bf16(raw)]`. Any `M >= 1` is accepted.

## Graph

The file is one map core with two slots. Graph `hc_affine_q8g64_prefill_norm_write_inj` from
`groups/hc/src/graphs.zig`:

```mermaid
flowchart LR
  subgraph G["graph hc_affine_q8g64_prefill_norm_write_inj"]
    inp["h_in, norm_w, inject_w, inject_s, inject_b, sigtab, prev_out, prev_inj"]
    act["in slot<br/>HcAffinePrefillNormWriteWithInjLoader"]
    core["MapCore<br/>HcAffineQ8G64PrefillNormCore"]
    st["store slot<br/>HcAffinePrefillNormWriteWithInjStore"]
    out["xn, h_next, inj"]
    inp --> act --> core --> st --> out
  end
```

`makeHcAffineQ8G64PrefillNormGraph(with_write, with_inj)` builds 4 graphs: `hc_affine_q8g64_prefill_norm_noinj`,
`hc_affine_q8g64_prefill_norm_inj`, `hc_affine_q8g64_prefill_norm_write_noinj` and
`hc_affine_q8g64_prefill_norm_write_inj`. Each one uses the matching wrapper pair
`HcAffinePrefillNorm{NoWrite,Write}{NoInj,WithInj}{Loader,Store}` around `HcAffinePrefillNormLoader<WithWrite, WithInj>`
and `HcAffinePrefillNormStore<WithWrite, WithInj>`.

## Inputs and outputs

Shapes from `HcAffineQ8G64PrefillNormSpec` and `validateNormDims` in `groups/hc/src/affine_q8g64_prefill_norm.zig`.
All buffers are row-contiguous with an exact extent.

| Buffer | Type | Shape | Notes |
|---|---|---|---|
| `h_in` | BF16 | `[M, 8192]`, `[1, M, 8192]`, `[M, 4, 2048]` or `[1, M, 4, 2048]` | Residual streams. |
| `norm_w` | BF16 | `[8192]` or `[4, 2048]` | Per-stream RMSNorm weight: as stored (`norm_add` 1) or `1 + w` (`norm_add` 0). |
| `inject_w` | U32 | `[4, 2048]` | Optional. Affine 8-bit inject weights, 4 values per word. |
| `inject_s`, `inject_b` | BF16 | `[4, 128]` | Optional. Scale and bias per group of 64. |
| `sigtab` | BF16 | `[65536]` | Optional. Sigmoid table indexed by the BF16 bit pattern. |
| `prev_out` | BF16 | `[M, 2048]` or `[1, M, 2048]` | Optional. Deferred previous branch output. |
| `prev_inj` | BF16 | `[M, 4]`, `[1, M, 4]`, `[1, M, 4, 1]`, or `[4]` when `M = 1` | Optional. Deferred previous inject gate. |
| `xn` | BF16 | same forms as `h_in` | Output. Normalized streams. |
| `h_next` | BF16 | same forms as `h_in` | Output, required if and only if `prev_out` is set. |
| `inj` | BF16 | same forms as `prev_inj` | Output, required if and only if `inject_w` is set. `2 * sigmoid(raw)`. |

Params: `HcAffineQ8G64PrefillNormParams { eps, norm_add }` (`groups/hc/src/graphs.zig`). The spec default for `eps`
is `SUPPORTED_EPS_BITS` (`1e-6f`). `norm_add` has no default; only 0 and 1 are accepted.

## Parts that can be swapped

| Slot | What the node must provide | Owner of the list |
|---|---|---|
| `in` | A member alias `Impl` with `kWithInj`, `loadStream4` (stream read plus the optional deferred write), `loadNormW4`, `accumInject4` and `lookupSigmoid`. | The 4 graphs built by `makeHcAffineQ8G64PrefillNormGraph` in `groups/hc/src/graphs.zig`. |
| `store` | A member alias `Impl` with `storeStream4` (`h_next`), `storeNormed4` (`xn`) and `storeInj` (`inj`). | The same graphs and the wrappers in `hc_affine_q8g64_prefill_norm_core.qkh.hpp`. |

The variants are write on or off and inject on or off. The core unwraps a `QsChain` store to its epilogue with
`qs_hc_affine_pf_norm_unwrap_store`.

## Dispatch

| Item | Value |
|---|---|
| Grid | `(M, 1, 1)`, one threadgroup per token. |
| Threadgroup | `(512, 1, 1)` (`AFFINE_Q8G64_PREFILL_NORM_TG_THREADS`), 16 simdgroups, 4 columns per thread. |
| Threadgroup memory | 384 B (`AFFINE_Q8G64_PREFILL_NORM_SMEM_BYTES`): `partial[32]` and `ipart[64]` F32. |
| Macros | `TNX_HC_COUNT=4`, `TNX_HC_HIDDEN=2048` (checked by `static_assert`). |
| Chips | Metal 4.0, 32-lane simdgroups. `dispatchVariant` refuses a pipeline whose SIMD width is not 32 or whose thread limit is below 512. |
| Zig function | `encodeHcAffineQ8G64PrefillNorm` in `groups/hc/src/affine_q8g64_prefill_norm.zig`. `encodeHcAffineQ8G64PrefillNormWriteInjBundle` dispatches the write+inject graph with a caller-supplied bundle (used by the shader-mutant tests). |

`encodeHcAffineQ8G64PrefillNorm` validates `HC_AFFINE_Q8G64_PREFILL_NORM_CONTRACT` and picks the graph from the write
and inject flags. Ordering: the caller places `enc.memoryBarrierBuffers()` before the call when `h_in`, `prev_out` or
`prev_inj` were written in the same encoder, and again before later kernels read `h_next`, `xn` or `inj`.

## Callers

Production, in qwen4 e7d3741f:
- `src/routes/forward_dataflow.zig:1175`, in `encodeHcReadFused`. This is the affine Q8-G64 4-launch prefill branch.
  It runs when the HC block is affine Q8 (`isAffineQ8HcGeometry`, `isAffineQ8HcBlock`), `M > AFFINE_Q8G64_MAX_M` (16),
  and the scratch slots `n4`, `down`, `act`, `ones_lr` and `sigtab_bf16` are set. `encodeHcReadFused` is called from
  `encodeForwardStepIntoEncoder` (`src/routes/forward_dataflow.zig:6294`, `:8209`, `:9391`), from
  `executePrefillAllLogits` (`:9666`), and from `src/shared/drafter_mtp.zig:760`, `:1604`, `:2009`, `:2028`.
- `src/shared/served_capture.zig:2401`, in `driveAllServedRegimes`, which compiles all 4 variants. It is reached from
  `warmServedPipelines` (`src/metal_executor.zig:2244`) and `collectServedKernels` (`tools/qwen4_aot_metallib.zig:520`).

Tests, in turbonax 7ce97898: `tests/gpu_hc_affine_prefill_gate.zig:453`, `:639`, `:972`
(`encodeHcAffineQ8G64PrefillNorm`) and `:728`, `:781`, `:834`, `:881` (`encodeHcAffineQ8G64PrefillNormWriteInjBundle`).
There is no production caller in turbonax.

## Exactness

- Math mode `mlx_safe`. The graphs are not in the served dispatch table, so `resolveGraphMathMode` in
  `tools/turbonax_fusion_gen.zig` uses its default.
- Deferred write: `bf16(h_in + bf16(prev_out * prev_inj))`, rounded per element.
- RMSNorm: each thread sums the squares of its 4 values in F32. `simd_sum` reduces each simdgroup, then simdgroup 0
  reduces the 16 partials. `inv = precise::rsqrt(ss / 2048 + eps)`. `xn = bf16(x * inv * (norm_add + norm_w))`,
  one rounding, from `groups/common/kernels/stock_rounding.qkh.hpp`.
- Inject: each weight dequantizes as `bf16(scale * q + bias)` and is multiplied by the BF16 `xn` value into an F32 sum
  per inject row. The sums reduce by `simd_sum` and then across the 16 simdgroups. The result is rounded to BF16, looked
  up in `sigtab`, and multiplied by `bfloat(2.0f)`.
- The GPU gate checks `xn` and `h_next` 0-ULP against an unfused GPU reference: `elemwiseBroadcast(.mul)`,
  `elemwiseBf16(.add)`, then `rmsNorm(.mlx)` with the weight of each stream. It checks `inj`
  with `verifyInjExactMidpoint` against an FP64 CPU sum. The test rounds the sum twice, FP64 to F32 to BF16, to get the
  `sigtab` index (`tests/gpu_hc_affine_prefill_gate.zig:239`). It then compares the output bits with `2 * sigtab[index]`,
  or with the value of a neighbouring index when the sum lies within the stated F32 reduction error bound of the
  midpoint. It compares output bits, not indices, so a different index with the same table value passes. `inj` is
  therefore not a 0-ULP match to a GPU reference.

## Tests

- `hc affine q8g64 prefill norm: comptime ABI slots` and `hc affine q8g64 prefill norm: fail-closed contract
  validation` in `affine_q8g64_prefill_norm.zig`.
- `hc graphs: all 93 composable KGDAG graphs derive valid Metal 4.0 ABI layouts` in `graphs.zig`.
- `gpu-hc-affine-prefill-parity: 0-ULP parity, row-invariance, and mutant kill` and `gpu-hc-affine-prefill-speed:
  prefill M-sweep standard speed gate` in `tests/gpu_hc_affine_prefill_gate.zig` (build steps
  `gpu-hc-affine-prefill-parity` and `gpu-hc-affine-prefill-gate`). The parity test runs all 4 variants at
  `M` in `{1, 17, 63, 64, 65, 129}` and kills 3 input-flip and 4 shader mutants (shared with the up-mix core).
- `turbonax-air-check` proof `hc_affine_q8g64_prefill_norm_write_inj` in `tools/turbonax_air_check.zig`.

## Limits

- `HC = 4` and `H = 2048` only. `M` is any positive value that fits the checked dimension.
- `eps` must be finite and positive. Unlike `hc_prefill_down_core`, other values than `1e-6f` are accepted.
- `inject_w`, `inject_s`, `inject_b`, `sigtab` and `inj` must be all set or all unset. `prev_out`, `prev_inj` and
  `h_next` must be all set or all unset.
- Outputs must not overlap any input or other output.
- The contract does not check byte alignment. The core reads and writes `h_in`, `prev_out`, `norm_w`, `xn` and
  `h_next` as 4-element BF16 vectors, so callers must pass views with 8-byte aligned offsets.
- Metal only.
