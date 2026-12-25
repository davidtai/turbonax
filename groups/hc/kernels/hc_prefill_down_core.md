# hc_prefill_down_core

`hc_prefill_down_core.qkh.hpp` holds `HcPrefillDownCore` and its hooks. It is launch 1 of the prefill
Hyper-Connection path. In one pass it normalizes the 4 residual streams, rotates them and quantizes them to INT8
in threadgroup memory, then multiplies by the HINT8-B256F down weights with the Metal 4.0 NAX `matmul2d` op. It
writes 4 Split-K partial tiles in FP16, the per-stream `inv_rms`, the optional `h_next`, and the optional inject
partials.

## Graph

The file is one map core with two slots. Graph `hc_prefill_write_down_split_inj_f16` from `groups/hc/src/graphs.zig`:

```mermaid
flowchart LR
  subgraph G["graph hc_prefill_write_down_split_inj_f16"]
    inp["h_in, norm_w, down_q, down_s, inj_w, prev_out, prev_inj"]
    act["in slot<br/>HcPrefillDownWriteWithInjLoader"]
    core["MapCore<br/>HcPrefillDownCore"]
    st["store slot<br/>HcPrefillDownWriteWithInjStore"]
    out["h_next, inv_rms, down_part, inj_part"]
    inp --> act --> core --> st --> out
  end
```

`HcPrefillDownCore` is a `MapCore`. The `in` slot holds one of 3 loader wrappers around
`HcPrefillDownLoader<WithWrite, WithInj>`: no-write with inj, write with inj, and no-write no-inj. The `store` slot
holds the matching wrappers around `HcPrefillDownStore<WithWrite, WithInj>`. The 3 graphs are
`hc_prefill_write_down_split_inj_f16`, `hc_prefill_down_split_inj_f16`, and `hc_prefill_down_split_noinj_f16`.

## Inputs and outputs

Shapes from `HcPrefillDownSpec` and the contract in `groups/hc/src/prefill_down.zig`. All buffers are row-contiguous.

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `h_in` | BF16 | `[M, 4, 2048]`, `[1, M, 8192]`, or `[M, 8192]` | Residual streams. |
| `norm_w` | BF16 | `[4, 2048]` or `[8192]` | Per-stream RMSNorm weight. |
| `down_q` | INT8 | `[256, 8192]` | HINT8-B256F down weights. |
| `down_s` | F32 | `[32, 256]` | Block scale for each 256-element group of K. |
| `inj_w` | BF16 | `[8192, 4]` | Optional branch-inject weight. |
| `prev_out` | BF16 | `[M, 2048]` or `[1, M, 2048]` | Optional deferred previous branch output. |
| `prev_inj` | BF16 | `[M, 4]`, `[1, M, 4]`, or `[1, M, 4, 1]` | Optional previous inject weights. |
| `h_next` | BF16 | same as `h_in` | Output, required iff `prev_out` is set. |
| `inv_rms` | F32 | `[M, 4]` | Output, per-stream reciprocal RMS. |
| `down_part` | F16 | `[4, M, 256]` | Output, Split-K partial tiles. |
| `inj_part` | F32 | `[4, M, 4]` | Output, Split-K inject partials, required iff `inj_w` is set. |

Params: `HcPrefillDownParams { m_rows: u32 }` (`groups/hc/src/graphs.zig`).

## Parts that can be swapped

| Slot | What the node must provide | Owner of the list |
|---|---|---|
| `in` | A loader that reads the streams, `norm_w`, `down_q`/`down_s`, and optional `inj_w`, `prev_out`, `prev_inj`. | The 3 graphs built by `makeHcPrefillDownGraph` in `groups/hc/src/graphs.zig`. |
| `store` | A store hook that writes `h_next`, `inv_rms`, `down_part`, and `inj_part`. | The same graphs and the wrappers in `hc_prefill_down_core.qkh.hpp`. |

The variants are write on or off and inj on or off; write without inj is not a graph.

## Dispatch

| Item | Value |
|---|---|
| Grid | `(ceilDiv(M, 32) * 4, 1, 1)`. The 4 tiles split K across the 4 streams. |
| Threadgroup | `(256, 1, 1)`, 8 simdgroups. |
| Threadgroup memory | 9984 B: `xq[32 * 272]` INT8 plus scale and `inv_rms` arrays. |
| Matrix op | `mpp::tensor_ops::matmul2d(32, 256, 256)`, 8 simdgroups, multiply. |
| Template arguments | `HcPrefillDownLoader<WithWrite, WithInj>`, `HcPrefillDownStore<WithWrite, WithInj>`. |
| Macros | `TNX_HC_COUNT=4`, `TNX_HC_HIDDEN=2048`, `TNX_HC_N_DOWN=256`, `TNX_HC_EPS_BITS=897988541`. |
| Chips | Metal 4.0 (`mpp.metal` tensor ops), 32-lane simdgroups. |
| Zig function | `encodeHcPrefillDown` in `groups/hc/src/prefill_down.zig`. |

`encodeHcPrefillDown` picks the graph from the write and inj flags and checks the pipeline's SIMD width and thread
limit.

## Exactness

- F32 math, `mlx_safe` mode (mode set by the generator from the served dispatch table).
- Scale is factored out of the RMSNorm: the streams are normalized by `inv_rms` after the matrix op, and the dot
  runs on `norm_w`-weighted, rotated, INT8-quantized activation values (`rint`, clamped to -127..127).
- `down_part` is FP16, `inv_rms` and `inj_part` are F32. With `M` not a multiple of 32, rows past `M` write zero
  activations and a scale of 1.
- The header states exact 0-ULP equivalence with `src/qwen4/hc.metal` (`HC_MODE == 15`). The GPU gate checks that.

## Tests

- `hc prefill_down contract: validates split f16 variants and rejects wrong split_k or alias` in `prefill_down.zig`.
- `hc graphs: all 36 composable KGDAG graphs derive valid Metal 4.0 ABI layouts` in `graphs.zig`.
- `turbonax-air-check` proof 25 (`hc_prefill_down_split_noinj_f16`) in `tools/turbonax_air_check.zig`.
- `gpu-hc-parity: ...` and `gpu-hc-abba: ...` in `tests/gpu_served_dispatch_gate.zig` (`runHcPerRowVerification`).

## Limits

- `eps` must equal `1e-6f`; any other value is refused.
- `down_part` must be `[4, M, 256]`. `inj_w` and `inj_part` must be both set or both unset.
- `prev_out`, `prev_inj` and `h_next` must be all set or all unset. A write without `inj_w` is refused.
- `h_in`, `norm_w`, `down_q`, `down_s`, `inj_w`, `prev_out` and `h_next` must be 16-byte aligned.
