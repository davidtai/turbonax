# hc_l2_u2v_core

`hc_l2_u2v_core.qkh.hpp` holds `HcL2U2vCore` and its hooks. It is launch 2 of the decode and small-batch
Hyper-Connection path (M from 1 to 8). The core reduces the down partials, applies SiLU and the 256-point
Walsh-Hadamard rotation, multiplies by the HINT8 up weights, applies the sigmoid gate, and mixes the 4 streams into
`mixed`. It also reduces the inject partials into `inj` when present.

## Graph

The file is one map core with two slots. Graph `hc_l2_u2v_bm4_inj` from `groups/hc/src/graphs.zig`:

```mermaid
flowchart LR
  subgraph G["graph hc_l2_u2v_bm4_inj"]
    inp["down_part, up_q, up_s, n4, inj_part"]
    act["in slot<br/>HcL2U2vBm4WithInjLoader"]
    core["MapCore<br/>HcL2U2vCore"]
    st["store slot<br/>HcL2U2vBm4WithInjStore"]
    out["mixed, inj"]
    inp --> act --> core --> st --> out
  end
```

`HcL2U2vCore` is a `MapCore`. The `in` slot holds one of 16 loader wrappers `HcL2U2vBm<N>{NoInj,WithInj}Loader`
around `HcL2U2vLoader<Bm, WithInj>` for `Bm = 1..8`. The `store` slot holds the matching store wrappers around
`HcL2U2vStore<Bm, WithInj>`. The 16 graphs are `hc_l2_u2v_bm<N>` and `hc_l2_u2v_bm<N>_inj`.

## Inputs and outputs

Shapes from `HcL2U2vSpec` and the contract in `groups/hc/src/l2_u2v.zig`. All buffers are row-contiguous.

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `down_part` | F32 | `[M, 4, 256]` | Per-stream down partials from launch 1. |
| `up_q` | INT8 | `[2048, 4, 256]` | JHS-transposed up weights, hidden index first. |
| `up_s` | F32 | `[2048, 4]` | JHS-transposed up scales. |
| `n4` | BF16 | `[M, 4, 2048]` or `[1, M, 4, 2048]` | Normalized streams from launch 1. |
| `inj_part` | F32 | `[M, 4, 4]` | Optional inject partials. |
| `mixed` | BF16 | `[M, 2048]` or `[1, M, 2048]` | Output, mixed hidden. |
| `inj` | BF16 | `[M, 4]` or `[1, M, 4, 1]` | Output, required iff `inj_part` is set. |

Params: `HcL2U2vParams { n_parts: u32, inj_dim2: u32 }` (`groups/hc/src/graphs.zig`).

## Parts that can be swapped

| Slot | What the node must provide | Owner of the list |
|---|---|---|
| `in` | A loader that pre-loads the up weights and `n4`, and sums the down partials. | The 16 graphs built by `makeHcL2Graph` in `groups/hc/src/graphs.zig`. |
| `store` | A store hook that writes `mixed` and optional `inj`. | The same graphs and the hooks in `hc_l2_u2v_core.qkh.hpp`. |

The variants are `Bm` in `1..8` and inj on or off.

## Dispatch

| Item | Value |
|---|---|
| Grid | `(128, M / BM, 1)`. 128 is 2048 / (8 simdgroups × 2 columns). |
| Threadgroup | `(256, 1, 1)`, 8 simdgroups. |
| Threadgroup memory | `BM * 256 * 2` bytes: `act_tg[BM * 256]` BF16, 512 to 4096 B. |
| Template arguments | `HcL2U2vLoader<Bm, WithInj>`, `HcL2U2vStore<Bm, WithInj>`. |
| Macros | `TNX_HC_COUNT=4`, `TNX_HC_HIDDEN=2048`. |
| Chips | Metal 4.0, 32-lane simdgroups. |
| Zig function | `encodeHcL2U2v` in `groups/hc/src/l2_u2v.zig`. |

`encodeHcL2U2v` picks the bundle with `bundleFor(BM, with_inj)` and checks the pipeline's SIMD width and thread limit.

## Exactness

- F32 math, `mlx_safe` mode (mode set by the generator from the served dispatch table).
- Reduction: `down_part` is summed over the 4 parts in F32, rounded to BF16, then SiLU with `metal::fast::exp`.
- Rotation: SplitMix64 sign mask `tnx_sign_mask8(lane * 8)`, then `tnx_hc_fwht256_scaled` (`hc_fwht256.qkh.hpp`).
- Gate: `sigmoid(a * up_s) * n4`, summed across the 4 streams, then multiplied by 0.25 and rounded to BF16.
- Inject: `bf16(2 / (1 + fast::exp(-bf16(tot))))` when inj is on.
- Note: the served table only records shapes; the GPU gate runs the recorded rows and the contract checks the shapes.
- The header states exact 0-ULP equivalence with `src/qwen4/hc.metal` (`HC_MODE == 17`). The GPU gate checks that.

## Tests

- `hc l2_u2v contract: validates BM=1..8 with/without inj and rejects bad bm or partial inj` in `l2_u2v.zig`.
- `hc graphs: all 36 composable KGDAG graphs derive valid Metal 4.0 ABI layouts` in `graphs.zig`.
- `turbonax-air-check` proof 24 (`hc_l2_u2v_bm1`) in `tools/turbonax_air_check.zig`.
- `gpu-hc-parity: ...` and `gpu-hc-abba: ...` in `tests/gpu_served_dispatch_gate.zig` (`runHcPerRowVerification`).

## Limits

- `M` must be 1 to 8, and `BM` must equal `M`. A `bm_override` other than `M` is refused.
- `down_part` must have `n_parts == 4`. `inj_part` and `inj` must be both set or both unset, and `inj_dim2` must be 4.
- `up_q` and `up_s` must be in the JHS-transposed layout. The flat `[8192, 256]` and pre-transpose `[4, 2048, 256]`
  shapes are refused.
- `down_part` and `up_q` must be 16-byte aligned.
