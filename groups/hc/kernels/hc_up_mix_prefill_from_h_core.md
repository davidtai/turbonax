# hc_up_mix_prefill_from_h_core

`hc_up_mix_prefill_from_h_core.qkh.hpp` holds `HcUpMixPrefillFromHCore` and its hooks. It is launch 3 of the
prefill Hyper-Connection path, the variant that reads the current streams from `h_cur` instead of `h_next`. The
core multiplies the INT8 activations by the HINT8 up weights with the Metal 4.0 NAX `matmul2d` op, recomputes the
normalized stream value `n4` in registers, applies the sigmoid gate, sums the 4 streams, and writes `mixed`.

## Graph

The file is one map core with two slots. Graph `hc_up_mix_prefill_from_h_bn128_swz1` from `groups/hc/src/graphs.zig`:

```mermaid
flowchart LR
  subgraph G["graph hc_up_mix_prefill_from_h_bn128_swz1"]
    inp["act_q, act_s, up_q, up_s, h_cur, norm_w, inv_rms"]
    act["in slot<br/>HcUpMixPrefillBn128Swz1Loader"]
    core["MapCore<br/>HcUpMixPrefillFromHCore"]
    st["store slot<br/>HcUpMixPrefillBn128Store"]
    out["mixed"]
    inp --> act --> core --> st --> out
  end
```

`HcUpMixPrefillFromHCore` is a `MapCore`. The `in` slot holds `HcUpMixPrefillBn128Swz1Loader`,
`HcUpMixPrefillBn32Swz0Loader`, or `HcUpMixPrefillBm64Bn32Swz1DbLoader` (wrapping `HcUpMixPrefillLoader<Bn, Swz, Bm, Db>`),
and the `store` slot holds `HcUpMixPrefillBn128Store` or `HcUpMixPrefillBn32Store` around `HcUpMixPrefillStore<Bn>`.
The graphs are `hc_up_mix_prefill_from_h_bn128_swz1` (L131), `hc_up_mix_prefill_from_h_bn32_swz0` (L252), and
`hc_up_mix_prefill_from_h_bm64_bn32_swz1_db` (L270, `HC6_DB_MT1=1`).

## Inputs and outputs

Shapes from `HcUpMixPrefillFromHSpec` and the contract in `groups/hc/src/up_mix_prefill.zig`. All buffers are
row-contiguous.

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `act_q` | INT8 | `[M, 256]` | Quantized activations from launch 2. |
| `act_s` | F32 | `[M]` | Row scale for `act_q`. |
| `up_q` | INT8 | `[8192, 256]` or `[4, 2048, 256]` | Standard (non-JHS) up weights. |
| `up_s` | F32 | `[8192]`, `[4, 2048]`, or `[1, 8192]` | Up scales. |
| `h_cur` | BF16 | `[M, 4, 2048]`, `[1, M, 8192]`, or `[M, 8192]` | Current residual streams. |
| `norm_w` | BF16 | `[4, 2048]` or `[8192]` | Per-stream RMSNorm weight. |
| `inv_rms` | F32 | `[M, 4]` | Per-stream reciprocal RMS from launch 1. |
| `mixed` | BF16 | `[M, 2048]` or `[1, M, 2048]` | Output, mixed hidden. |

Params: `HcUpMixPrefillParams { m_rows: u32 }` (`groups/hc/src/graphs.zig`).

## Parts that can be swapped

| Slot | What the node must provide | Owner of the list |
|---|---|---|
| `in` | A loader that returns the pointers and loads `act_s`, `up_s`, `inv_rms` and `norm_w`. | `makeHcUpMixGraph` and the 3 graphs in `groups/hc/src/graphs.zig`. |
| `store` | A store hook that returns the `mixed` pointer. | The same graphs and the wrappers in `hc_up_mix_prefill_from_h_core.qkh.hpp`. |

The variants are `BN=128` (`BM=32`, swizzled), `BN=32` (`BM=32`, plain grid, small-M `M < 192`), and
`BM=64, BN=32` (swizzled with `hT_0`/`hT_1` double-buffering, small-M `M >= 192`).

## Dispatch

| Item | Value |
|---|---|
| Grid, `bn128_swz1` | `((2048 / 128) * ceilDiv(M, 32), 1, 1)` = `(16 * tm, 1, 1)`. |
| Grid, `bn32_swz0` | `(2048 / 32, ceilDiv(M, 32), 1)` = `(64, tm, 1)`. |
| Grid, `bm64_bn32_swz1_db` | `((2048 / 32) * ceilDiv(M, 64), 1, 1)` = `(64 * tm, 1, 1)`. |
| Threadgroup | `(128, 1, 1)`, 4 simdgroups. |
| Threadgroup memory | `bn128_swz1`: 3712 B; `bn32_swz0`: 1408 B; `bm64_bn32_swz1_db`: 2048 B. |
| Matrix op | `mpp::tensor_ops::matmul2d(BM, BN, 256)`, 4 simdgroups. |
| Template arguments | `HcUpMixPrefillLoader<Bn, Swz, Bm, Db>`, `HcUpMixPrefillStore<Bn>`. |
| Macros | `TNX_HC_COUNT=4`, `TNX_HC_HIDDEN=2048`. |
| Chips | Metal 4.0 (`mpp.metal` tensor ops), 32-lane simdgroups. |
| Zig function | `encodeHcUpMixPrefillFromH` in `groups/hc/src/up_mix_prefill.zig`. |

`encodeHcUpMixPrefillFromH` uses `.bn128_swz1` when `variant` is null.

## Exactness

- F32 math, `mlx_safe` mode (mode set by the generator from the served dispatch table).
- Per stream `s` in 0..3: `u = float(int_acc) * act_s * up_s`, `sig = 1 / (1 + fast::exp(-u))`,
  `n = bf16(bf16(h_cur * inv_rms) * norm_w)`, `mix_acc = fma(sig, n, mix_acc)`.
- After the 4 streams: `mixed = bf16(mix_acc * 0.25f)`.
- The header states exact 0-ULP equivalence with `src/qwen4/hc.metal` (`HC_MODE == 6`). The GPU test verifies it.

## Tests

- `hc up_mix_prefill contract: validates bn128_swz1 and refuses bad shapes/alias` in
  `up_mix_prefill.zig`.
- `hc graphs: all 36 composable KGDAG graphs derive valid Metal 4.0 ABI layouts` in `graphs.zig`.
- `turbonax-air-check` proof 27 (`hc_up_mix_prefill_from_h_bn128_swz1`) in `tools/turbonax_air_check.zig`.
- `gpu-hc-parity: ...` and `gpu-hc-abba: ...` in `tests/gpu_served_dispatch_gate.zig` (`runHcPerRowVerification`).
- The guide `docs/kernels/qwen4.md` lists `hcUpMixPrefillFromHSmallM 1000 adversarial tie sets ...` in `src/tests.zig`.

## Limits

- `up_q` must be `[8192, 256]` or `[4, 2048, 256]`. `up_s` and `norm_w` must be 16-byte aligned.
- `mixed` must not alias an input.
- `variant` selects `bn128_swz1`, `bn32_swz0`, or `bm64_bn32_swz1_db`; a null variant picks `bn128_swz1`. `smallMVariant(m_rows)` selects the plugin's `UP_BN=32` / `M192_OPT=2` tile.
