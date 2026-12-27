# hc_silu_quant_rf_part_core

`hc_silu_quant_rf_part_core.qkh.hpp` holds `HcSiluQuantRfPartCore` and its hooks. It is launch 2 of the prefill
Hyper-Connection path. The core sums the 4 FP16 Split-K down partial tiles in F32, applies SiLU and the 256-point
Walsh-Hadamard rotation, quantizes the result to INT8 with one row scale, and reduces the Split-K inject partials
into `inj` when present.

## Graph

The file is one map core with two slots. Graph `hc_silu_quant_rf_part_inj_f16` from `groups/hc/src/graphs.zig`:

```mermaid
flowchart LR
  subgraph G["graph hc_silu_quant_rf_part_inj_f16"]
    inp["down_part, inj_part"]
    act["in slot<br/>HcSiluQuantRfPartWithInjLoader"]
    core["MapCore<br/>HcSiluQuantRfPartCore"]
    st["store slot<br/>HcSiluQuantRfPartWithInjStore"]
    out["act_q, act_s, inj"]
    inp --> act --> core --> st --> out
  end
```

`HcSiluQuantRfPartCore` is a `MapCore`. The `in` slot holds `HcSiluQuantRfPartNoInjLoader` or
`HcSiluQuantRfPartWithInjLoader`, both wrappers around `HcSiluQuantRfPartLoader<WithInj>`. The `store` slot holds
the matching wrappers around `HcSiluQuantRfPartStore<WithInj>`. The 2 graphs are
`hc_silu_quant_rf_part_f16` and `hc_silu_quant_rf_part_inj_f16`.

## Inputs and outputs

Shapes from `HcSiluQuantRfPartSpec` and the contract in `groups/hc/src/silu_quant_rf_part.zig`. All buffers are
row-contiguous.

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `down_part` | F16 | `[4, M, 256]` | Split-K down partial tiles from prefill launch 1. |
| `inj_part` | F32 | `[4, M, 4]` | Optional Split-K inject partials. |
| `act_q` | INT8 | `[M, 256]` | Output, quantized activations. |
| `act_s` | F32 | `[M]` | Output, row scale. |
| `inj` | BF16 | `[M, 4]` or `[1, M, 4, 1]` | Output, required iff `inj_part` is set. |

Params: `HcSiluQuantRfPartParams { m_rows: u32, sk_cnt: u32 }` (`groups/hc/src/graphs.zig`).

## Parts that can be swapped

| Slot | What the node must provide | Owner of the list |
|---|---|---|
| `in` | A loader that sums the Split-K down partials and optional inject partials. | `makeHcSiluQuantGraph` and the 2 graphs in `groups/hc/src/graphs.zig`. |
| `store` | A store hook that writes `act_q`, `act_s`, and optional `inj`. | The same graphs and the wrappers in `hc_silu_quant_rf_part_core.qkh.hpp`. |

The variants are inj on or off.

## Dispatch

| Item | Value |
|---|---|
| Grid | `(ceilDiv(M, 4), 1, 1)`. One threadgroup handles 4 rows. |
| Threadgroup | `(128, 1, 1)`, one simdgroup per row. |
| Threadgroup memory | 0 B. No barriers. |
| Template arguments | `HcSiluQuantRfPartLoader<WithInj>`, `HcSiluQuantRfPartStore<WithInj>`. |
| Macros | `TNX_HC_COUNT=4`. |
| Function constants | `sk_cnt` (`makeHcSiluQuantGraph`, `groups/hc/src/graphs.zig:720`). `m_rows` stays in the params. |
| Chips | Metal 4.0, 32-lane simdgroups. |
| Zig function | In `groups/hc/src/silu_quant_rf_part.zig`: `encodeHcSiluQuantRfPart` (`:233`, unspecialized pipeline) and `encodeHcSiluQuantRfPartFc` (`:243`, specialized pipeline; it refuses when `prewarmHcSiluQuantRfPartFc` (`:146`) has not compiled it). |

`encodeHcSiluQuantRfPart` picks the bundle from `with_inj` and checks the pipeline's SIMD width and thread limit.

## Exactness

- F32 math, `mlx_safe` mode (mode set by the generator from the served dispatch table).
- Reduction order over the 4 Split-K tiles: `(tile0 + tile1) + (tile2 + tile3)` for 4 tiles, and a plain sum
  otherwise.
- SiLU: `a / (1 + fast::exp(-a))`. Rotation: SplitMix64 sign mask `tnx_sign_mask8(lane * 8)`, then
  `tnx_hc_fwht256_scaled` (`hc_fwht256.qkh.hpp`).
- Quantization: `sv = max(precise::divide(simd_max(abs(v)), 127.0f), 1e-20f)`, `inv = precise::divide(1.0f, sv)`,
  each value `rint(v * inv)` clamped to -127..127.
- Inject: `bf16(2 / (1 + fast::exp(-bf16(sum))))`.
- The header states exact 0-ULP equivalence with `src/qwen4/hc.metal` (`HC_MODE == 5`). The GPU gate checks that.

## Tests

- `hc silu_quant_rf_part contract: validates inj/no_inj and rejects sk mismatch` in `silu_quant_rf_part.zig`.
- `hc graphs: all 36 composable KGDAG graphs derive valid Metal 4.0 ABI layouts` in `graphs.zig`.
- `turbonax-air-check` proof 26 (`hc_silu_quant_rf_part_f16`) in `tools/turbonax_air_check.zig`.
- `gpu-hc-parity: ...` and `gpu-hc-abba: ...` in `tests/gpu_served_dispatch_gate.zig` (`runHcPerRowVerification`).

## Limits

- `down_part` must have `sk_cnt == 4` (`SUPPORTED_PREFILL_SPLIT_K`). Any other `sk_cnt` is refused.
- `inj_part` and `inj` must be both set or both unset. Both must have 4 parts when set.
- `down_part` must be 16-byte aligned and `act_q` 8-byte aligned.
