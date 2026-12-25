# hc_l1_fast_core

`hc_l1_fast_core.qkh.hpp` holds `HcL1FastCore` and its hooks. It is launch 1 of the decode and small-batch
Hyper-Connection path (M from 1 to 16). The core normalizes the 4 residual streams of each row, rotates them with a
256-point Walsh-Hadamard transform, and multiplies them by the HINT8-B256F down projection weights. It writes the
per-stream down partials, the normalized streams `n4`, the inject partials, and optionally the updated streams
`h_next`.

## Graph

The file is one map core with two slots. Graph `hc_l1_fast_write_inj_row1` from `groups/hc/src/graphs.zig`:

```mermaid
flowchart LR
  subgraph G["graph hc_l1_fast_write_inj_row1"]
    hin["h_in, prev_out, prev_inj"]
    act["in slot<br/>HcL1WriteWithInjRow1Loader"]
    core["MapCore<br/>HcL1FastCore"]
    st["store slot<br/>HcL1WriteWithInjStore"]
    out["h_next, n4, down_part, inj_part"]
    hin --> act --> core --> st --> out
  end
```

`HcL1FastCore` is a `MapCore`. The `in` slot holds one of 8 loader wrappers around `HcL1Loader<WithWrite, WithInj,
RowPar>`. The `store` slot holds one of 4 store wrappers around `HcL1Store<WithWrite, WithInj>`. The 8 graphs
`hc_l1_fast_{noinj,inj,write_noinj,write_inj}_row{0,1}` pair them.

## Inputs and outputs

Shapes from `HcL1FastSpec` and the contract in `groups/hc/src/l1_fast.zig`. All buffers are row-contiguous.

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `h_in` | BF16 | `[M, 4, 2048]` or `[1, M, 8192]` or `[M, 8192]` | Row per token, 4 streams of 2048. |
| `norm_w` | BF16 | `[4, 2048]` or `[8192]` | Per-stream RMSNorm weight. |
| `down_q` | INT8 | `[256, 8192]` | HINT8-B256F down weights, N_DOWN by K. |
| `down_s` | F32 | `[32, 256]` | Block scale for each 256-element group of K. |
| `inj_w` | BF16 | `[8192, 4]` | Optional branch-inject weight (final mixer has none). |
| `prev_out` | BF16 | `[M, 2048]` or `[1, M, 2048]` | Optional deferred previous branch output. |
| `prev_inj` | BF16 | `[M, 4]` or `[1, M, 4, 1]` | Optional previous inject weights. |
| `h_next` | BF16 | same as `h_in` | Output, required iff `prev_out` is set. |
| `n4` | BF16 | `[M, 4, 2048]` or `[1, M, 4, 2048]` | Output, normalized streams. |
| `down_part` | F32 | `[M, 4, 256]` | Output, per-stream down partials. |
| `inj_part` | F32 | `[M, 4, 4]` | Output, per-stream inject partials. |

Params: `HcL1Params { m_rows: u32 }` (`groups/hc/src/graphs.zig`).

## Parts that can be swapped

| Slot | What the node must provide | Owner of the list |
|---|---|---|
| `in` | A loader that reads the inputs, returns the F32 stream value, and pre-loads the down weights and scales. | `makeHcL1Graph` and the 8 graphs in `groups/hc/src/graphs.zig`. |
| `store` | A store hook that writes `down_part`, `n4`, `inj_part` and optional `h_next`. | The same graphs and the store wrappers in `hc_l1_fast_core.qkh.hpp`. |

The loader and store variants are fixed: write on or off, inj on or off, row-parallel on or off.

## Dispatch

| Item | Value |
|---|---|
| Grid | `RowPar == 0`: `(132, M, 1)`. `RowPar == 1`: `(M, 132, 1)`. 132 is 4 streams plus 4 × 32 down tiles. |
| Threadgroup | `(256, 1, 1)`, 8 simdgroups of 32 lanes. |
| Threadgroup memory | 4160 B: `red[16]` F32 plus a union of `rot_s[2048]` BF16 and `red_inj[64]` F32. |
| Template arguments | `HcL1Loader<WithWrite, WithInj, RowPar>`, `HcL1Store<WithWrite, WithInj>`. |
| Macros | `TNX_HC_COUNT=4`, `TNX_HC_HIDDEN=2048`, `TNX_HC_N_DOWN=256`, `TNX_HC_EPS_BITS=897988541`. |
| Chips | Metal 4.0 (`__METAL_VERSION__ >= 400`), 32-lane simdgroups. |
| Zig function | `encodeHcL1Fast` in `groups/hc/src/l1_fast.zig`. |

`encodeHcL1Fast` checks the pipeline's thread limit and SIMD width, then binds `hc_l1_fast_*_metal_fn` from
`turbonax_fusion_generated`.

## Exactness

- F32 math, `mlx_safe` mode. The generator sets the mode from the served dispatch table.
- Per-stream RMSNorm: `inv_rms = rsqrt(sum_sq / 2048 + 1e-6f)`, then `n4 = bf16(bf16(x * inv_rms) * norm_w)`.
- Deferred write: `h_next = bf16(h_in + prev_out * prev_inj)` in F32, then rounded to BF16.
- Rotation: SplitMix64 sign mask `tnx_sign_mask8`, then `tnx_hc_fwht256_scaled` (`hc_fwht256.qkh.hpp`).
- Down dot: INT8 weight times BF16 rotation value, `fma(dot, down_s, acc)`, reduced with `simd_sum`.
- The header states exact 0-ULP equivalence with `src/qwen4/hc.metal` (`HC_MODE == 18`). The GPU gate checks that.

## Tests

- `hc l1_fast contract: validates all 8 variants and fails closed on partial write or alias` in `l1_fast.zig`.
- `hc graphs: all 36 composable KGDAG graphs derive valid Metal 4.0 ABI layouts` in `graphs.zig`.
- `turbonax-air-check` proof 23 (`hc_l1_fast_noinj_row0`) in `tools/turbonax_air_check.zig`.
- `gpu-hc-parity: ...` and `gpu-hc-abba: ...` in `tests/gpu_served_dispatch_gate.zig` (`runHcPerRowVerification`
  in `tests/gpu_hc_gate.zig`): 0-ULP parity, f64 oracles, and a GPU mutant of this core.

## Limits

- `M` must be 1 to 16 (`MAX_M_ROWS`). `row_par` must be `false` for `M == 1` and `true` for `M >= 2`.
- `eps` must equal `1e-6f`; any other value is refused.
- `prev_out`, `prev_inj` and `h_next` must be all set or all unset.
- The inputs must be 16-byte aligned. The contract refuses partial write, aliasing, and shapes outside the table.
- The served dispatch table records both grids: `row0` for `M == 1` and `row1` for `M >= 2`.
