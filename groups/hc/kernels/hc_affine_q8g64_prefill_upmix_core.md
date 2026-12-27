# hc_affine_q8g64_prefill_upmix_core

`hc_affine_q8g64_prefill_upmix_core.qkh.hpp` holds `HcAffineQ8G64PrefillUpMixCore` and its two hooks. It is launch 4 of
the 4-launch affine Q8-G64 prefill Hyper-Connection path (`HC = 4`, `H = 2048`, `R = TNX_HC_N_DOWN = 256`). It
multiplies the post-SiLU down activations `act [M, 256]` by the affine Q8-G64 up weights `[4 * 2048, 256]^T` on the
matrix units. Each up value goes through the BF16 sigmoid table, is multiplied by the normalized stream `xn`, and the
4 streams are averaged into `mixed [M, 2048]`. The `[M, 8192]` up, mix and product values stay in registers and
threadgroup memory. Any `M >= 1` is accepted.

## Graph

The file is one map core with two slots. Graph `hc_affine_q8g64_prefill_upmix` from `makeHcAffineQ8G64PrefillUpMixGraph`
in `groups/hc/src/graphs.zig`:

```mermaid
flowchart LR
  subgraph G["graph hc_affine_q8g64_prefill_upmix"]
    inp["act, up_w, up_s, up_b, xn, sigtab"]
    ld["in slot<br/>HcAffineQ8PrefillUpMixLoader"]
    core["MapCore<br/>HcAffineQ8G64PrefillUpMixCore"]
    st["store slot<br/>HcAffineQ8PrefillUpMixStore"]
    out["mixed"]
    inp --> ld --> core --> st --> out
  end
```

This is the only graph built from this header. Launch 1 of the same path is
`hc_affine_q8g64_prefill_norm_*` (see `hc_affine_q8g64_prefill_norm_core.md`); it writes the `xn` this core reads.

## Inputs and outputs

Shapes from `HcAffineQ8G64PrefillUpMixSpec` and `validateUpMixDims` in
`groups/hc/src/affine_q8g64_prefill_upmix.zig`. All buffers are row-contiguous with an exact extent.

| Buffer | Type | Shape | Notes |
|---|---|---|---|
| `act` | BF16 | `[M, 256]` or `[1, M, 256]` | Post-SiLU down activations. |
| `up_w` | U32 | `[8192, 64]` | Affine 8-bit up weights, 4 values per word, low byte first. Row `s * 2048 + h` is stream `s`, column `h`. |
| `up_s`, `up_b` | BF16 | `[8192, 4]` | Scale and bias per group of 64. |
| `xn` | BF16 | `[M, 8192]`, `[1, M, 8192]`, `[M, 4, 2048]` or `[1, M, 4, 2048]` | Normalized streams. Row count must equal that of `act`. |
| `sigtab` | BF16 | `[65536]` | Sigmoid table indexed by the BF16 bit pattern. |
| `mixed` | BF16 | `[M, 2048]` or `[1, M, 2048]` | Output. Mean of the 4 gated streams. |

Params: `HcAffineQ8G64PrefillUpMixParams { m_rows }` (`groups/hc/src/graphs.zig`).

## Parts that can be swapped

| Slot | What the node must provide | Owner of the list |
|---|---|---|
| `in` | A member alias `Impl` with `fragCoord`, `loadWeightTileQ8G64` (Q8-G64 unpack into threadgroup memory), `loadAFrag<Full>`, `loadBFrag`, `mma16x32x16`, `loadXn4` and `lookupSigmoid`. | `makeHcAffineQ8G64PrefillUpMixGraph` in `groups/hc/src/graphs.zig` (one graph). |
| `store` | A member alias `Impl` with `storeMixed4` (4 BF16 values of `mixed`). | The same function. |

The core unwraps a `QsChain` store to its epilogue with `qs_hc_affine_pf_upmix_unwrap_store`. The per-element `apply`
and `store` methods of the hooks are not called by the core.

## Dispatch

| Item | Value |
|---|---|
| Grid | `(128, ceil(M / 64), 1)`: `SUPPORTED_HIDDEN / H_TILE` = `2048 / 16` column tiles, and `BM = 64` rows a tile. |
| Threadgroup | `(128, 1, 1)` (`AFFINE_Q8G64_PREFILL_UPMIX_TG_THREADS`), 4 simdgroups. |
| Work split | A threadgroup covers 16 hidden columns of all 4 streams (`wrow = (bi >> 4) * H + h0 + (bi & 15)`). Simdgroup `sg` covers rows `32 * (sg >> 1)` to `+31` and streams `2 * (sg & 1)` and `2 * (sg & 1) + 1`. |
| Threadgroup memory | 11264 B (`AFFINE_Q8G64_PREFILL_UPMIX_SMEM_BYTES`): `ws` = 64 x 72 BF16 (weight tile, row stride `BKP = 72`) and `half01` = 64 x 16 BF16 (streams 0 + 1 partial sums). |
| K loop | 4 steps of 64 (`k = 0, 64, 128, 192`). Each step unpacks the 64 x 64 weight tile, then runs 2 sub-steps of 32, each with 4 `mma16x32x16` calls. |
| Macros | `TNX_HC_COUNT = 4`, `TNX_HC_HIDDEN = 2048`, `TNX_HC_N_DOWN = 256` (checked by `static_assert`). |
| Chips | Metal 4.0 with NAX. `encodeHcAffineQ8G64PrefillUpMix` refuses a device without `supportsNax()`, a pipeline whose SIMD width is not 32, and one whose thread limit is below 128. |
| Zig function | `encodeHcAffineQ8G64PrefillUpMix` in `groups/hc/src/affine_q8g64_prefill_upmix.zig`, re-exported by `groups/hc/src/root.zig`. |

`encodeHcAffineQ8G64PrefillUpMix` validates `HC_AFFINE_Q8G64_PREFILL_UPMIX_CONTRACT` and binds the buffers to slots 0
to 6 and the params to slot 7. Ordering: the caller places `enc.memoryBarrierBuffers()` after `act` and `xn` are
written and again before later kernels read `mixed`.

## Callers

Production, in qwen4 e7d3741f:
- `src/routes/forward_dataflow.zig:1195`, in `encodeHcReadFused`, step 4 of the affine Q8-G64 4-launch prefill branch.
  Steps 1 to 3 are `encodeHcAffineQ8G64PrefillNorm` (`:1175`), `linear_dispatch.encodeLinear` for `down` (`:1191`)
  and `elemwiseBf16(.silu_mul)` (`:1193`). The branch runs when `affine_q8_ok`, `m_u32 > AFFINE_Q8G64_MAX_M`, and the
  scratch slots `n4`, `down`, `act`, `ones_lr` and `sigtab_bf16` are set. `encodeHcReadFused` is called from
  `src/routes/forward_dataflow.zig:6294`, `:8209`, `:9391`, `:9666` and from `src/shared/drafter_mtp.zig:760`,
  `:1604`, `:2009`, `:2028`.
- `src/shared/served_capture.zig:2416`, in `driveAllServedRegimes`, which compiles the pipeline. It is reached from
  `warmServedPipelines` (`src/metal_executor.zig:2244`) and `collectServedKernels` (`tools/qwen4_aot_metallib.zig:520`).

Tests, in turbonax 7ce97898: `tests/gpu_hc_affine_prefill_gate.zig:539` (parity), `:658` (mutant runs) and `:981`
(speed gate). There is no production caller in turbonax.

## Exactness

- Math mode `mlx_safe`. The graph has no row in the served dispatch table, so `resolveGraphMathMode` in
  `tools/turbonax_fusion_gen.zig` uses its default.
- Weight unpack: each value is `bfloat(sc * float(q) + bi)`, with `sc` and `bi` the BF16 scale and bias read as F32.
- Matmul: `matmul2d_descriptor(16, 32, 16, false, true, true, multiply_accumulate)` with BF16 inputs and F32
  accumulators. K is added in ascending 16-wide steps (`k` by 64, then `kk1` by 32, then 16).
- Gate: `p = float(bfloat(float(sigtab[as_type<ushort>(bfloat(acc))]) * float(xn)))`. The accumulator is rounded to
  BF16 before the table lookup, and the product is rounded to BF16.
- Mean: `half01 = bfloat(p0 + p1)`, then `mixed = bfloat(float(bfloat(float(bfloat(half01 + p2)) + p3)) * 0.25f)`. The
  stream order is `((s0 + s1) + s2) + s3` with a BF16 rounding after each add.
- The GPU gate checks `mixed` 0-ULP for `M` in `{65, 128, 129, 300, 1024}` against GPU
  `nax_bf16.affine_matmul.encodeAffineMatmul` for `up`, followed by the CPU sigmoid-table, multiply and mean
  (`cpuMixFromUpAndXn`). For `M` in `{1, 17, 63, 64}` it checks only that the rows equal the first rows of the
  `M = 65` result (0-ULP row invariance).

## Tests

- `hc affine q8g64 prefill upmix: comptime ABI slots` and `hc affine q8g64 prefill upmix: fail-closed contract
  validation` in `affine_q8g64_prefill_upmix.zig`. The second refuses an `act`/`xn` row mismatch, `act == mixed`
  aliasing, and an INT8 `up_w`.
- `hc graphs: all 93 composable KGDAG graphs derive valid Metal 4.0 ABI layouts` in `graphs.zig`.
- `gpu-hc-affine-prefill-parity: 0-ULP parity, row-invariance, and mutant kill` and `gpu-hc-affine-prefill-speed:
  prefill M-sweep standard speed gate` in `tests/gpu_hc_affine_prefill_gate.zig` (build steps
  `gpu-hc-affine-prefill-parity` and `gpu-hc-affine-prefill-gate`). The mutant section flips one `up_s` value and
  requires `mixed` to change. Its 4 shader mutants all patch the norm core (`WRITE_INJ_BUNDLE`), not this core.
- `turbonax-air-check` proof `hc_affine_q8g64_prefill_upmix` in `tools/turbonax_air_check.zig`. Its mutant replaces
  ` * 0.25f` with ` * 0.50f`.

## Limits

- `HC = 4`, `H = 2048` and `R = 256` only. `M` is any positive value that fits the checked dimension.
- `up_w` must be `[8192, 64]` and `up_s`, `up_b` must be `[8192, 4]`; other group sizes and bit widths are refused.
- The contract refuses an output that aliases an input.
- The contract does not check byte alignment. The core reads `act` and `xn` and writes `mixed` as 4-element BF16
  vectors, so callers must pass views with 8-byte aligned offsets.
- The tail tile (`y_row + 64 > M`) uses the `Full = false` loads, which return 0 for rows past `M`; rows past `M` are
  not stored.
- Metal only.
