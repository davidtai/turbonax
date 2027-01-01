# ple_core

`ple_core.qkh.hpp` holds three Per-Layer Embedding (PLE) Layer-2 cores for Qwen4 and their hooks. Each core is one
KGDAG map core with an `in` slot and a `store` slot. `PleGateNormJoinedCore` gates and normalizes the joined
per-layer embeddings of one token. `PleDilatedConvAddCore` applies a dilated depthwise convolution, SiLU, and
residual adds. `PleGateNormConvAddV2Core` does the same gate, norm, and convolution for a whole sequence in one
launch.

## Graph

Each of the three cores is the only core of its graph. Graph `ple_gate_norm_conv_add_v2_write_bf16` from
`groups/hc/src/graphs.zig`:

```mermaid
flowchart LR
  subgraph G["graph ple_gate_norm_conv_add_v2_write_bf16"]
    inp["j_out, stream_in, norm_key, norm_query, norm_conv, conv_w, prev_state, prev_out, prev_inj"]
    act["in slot<br/>PleV2WriteLoader"]
    core["MapCore<br/>PleGateNormConvAddV2Core"]
    st["store slot<br/>PleV2Store"]
    out["out, new_state"]
    inp --> act --> core --> st --> out
  end
```

| Core | Graph | in hook (C++) | store hook (C++) |
|---|---|---|---|
| `PleGateNormJoinedCore` | `ple_gate_norm_joined_bf16` | `PleGateNormJoinedLoader` | `PleGateNormJoinedStore` |
| `PleDilatedConvAddCore` | `ple_dilated_conv_add_bf16` | `PleDilatedConvAddPrevLoader` | `PleDilatedConvAddStore` |
| `PleDilatedConvAddCore` | `ple_dilated_conv_add_noprev_bf16` | `PleDilatedConvAddNoPrevLoader` | `PleDilatedConvAddStore` |
| `PleGateNormConvAddV2Core` | `ple_gate_norm_conv_add_v2_bf16` | `PleV2NoWriteLoader` | `PleV2Store` |
| `PleGateNormConvAddV2Core` | `ple_gate_norm_conv_add_v2_write_bf16` | `PleV2WriteLoader` | `PleV2Store` |

The loader hooks of these cores are thin: most of the core's reads are direct buffer accesses inside the core.
The loader supplies the previous-state read (`loadPrev`), the deferred write (`loadPrevInj`, `applyWrite`), and the
contract's row-segment `apply`.

## Inputs and outputs

Shapes from the specs and contracts in `groups/hc/src/ple.zig`. All buffers are row-contiguous.

| Buffer | Type | Shape | Layout |
|---|---|---|---|
| `j_out` | BF16 | `[M, 10240]` or `[M, 5, 2048]` | Per-layer output: 4 key streams, then the value stream. |
| `stream_in` | BF16 | `[M, 8192]` or `[M, 4, 2048]` | Incoming residual streams. |
| `norm_key`, `norm_query`, `norm_conv` | BF16 | `[8192]` or `4 × 2048` | Per-stream norm weights. |
| `conv_w` | BF16 | `[8192, 4]` or `[8192, 4, 1]` | Dilated conv weights, 4 taps. |
| `prev_state` | BF16 | `[9, 8192]` or `[1, 9, 8192]` | Optional conv state from the previous call. |
| `prev_out` | BF16 | `[S, 2048]` or `[1, S, 2048]` | Optional deferred branch output (V2 write). |
| `prev_inj` | BF16 | `[S, 4]`, `[1, S, 4]`, or `[1, S, 4, 1]` | Optional deferred inject weight (V2 write). |
| `gv` | BF16 | `[M, 8192]` or `[M, 4, 2048]` | Joined output: gated value. |
| `gvn` | BF16 | `[M, 8192]` or `[M, 4, 2048]` | Joined output: gated value after norm-conv. |
| `out` | BF16 | `[S, 8192]` or `[S, 4, 2048]` | Conv-add output. |
| `new_state` | BF16 | `[9, 8192]` or `[1, 9, 8192]` | Conv state for the next call. |

Params: `PleGateNormParams { m_rows }`, `PleDilatedConvAddParams { seq_len }`,
`PleGateNormConvAddV2Params { seq_len, has_prev }` (`groups/hc/src/graphs.zig`).

## Parts that can be swapped

| Slot | What the node must provide | Owner of the list |
|---|---|---|
| `in` | `loadPrev` (conv state read), `loadPrevInj`/`applyWrite` (V2 write), and a row-segment `apply`. | The 5 graphs built by `makePleGateNormJoinedGraph`, `makePleDilatedConvAddGraph` and `makePleV2Graph` in `groups/hc/src/graphs.zig`. |
| `store` | A store hook (the `store` nodes return the value; the core writes its buffers). | The same graphs and `qs_hooks` in `ple_core.qkh.hpp`. |

The variants are prev state on or off for conv-add, and write on or off for V2.

## Dispatch

| Core | Grid | Threadgroup | Threadgroup memory |
|---|---|---|---|
| `PleGateNormJoinedCore` | `(4, M, 1)` | `(256, 1, 1)` | 128 B |
| `PleDilatedConvAddCore` | `(8, max(S, 9), 1)` | `(256, 1, 1)` | 0 B |
| `PleGateNormConvAddV2Core` | `(4, 3 * ceilDiv(S, 96), 1)` | `(256, 1, 1)` | 128 B |

Macros: `TNX_PLE_K_SIZE=4`, `TNX_PLE_DILATION=3`, `TNX_PLE_STATE_LEN=9`, `TNX_PLE_T_TILE=32`, `TNX_PLE_NSG=8`.
Chips: Metal 4.0, 32-lane simdgroups. The Zig functions are `encodePleGateNormJoined`, `encodePleDilatedConvAdd`,
and `encodePleGateNormConvAddV2` in `groups/hc/src/ple.zig`. Each also has a `...WithPso` form that checks the
pipeline's kernel id.

## Exactness

- F32 math, `mlx_safe` mode (mode set by the generator from the served dispatch table). `eps` is `1e-6f`.
- Gate: `gate_sc = bf16(tot_dot) / sqrt(2048)`, `g_signed = sign(gate_sc) * sqrt(max(|gate_sc|, 1e-6f))`,
  `g_sig = bf16(1 / (1 + exp(-g_signed)))`. `gv = bf16(g_sig * v)`.
- `gvn` and `new_state` are `bf16(bf16(gv * inv_rms) * norm_conv)`.
- Dilated conv: `K_SIZE=4` taps at `t + k * DILATION` (`DILATION=3`) over the concatenated `[prev_state, gvn]`,
  then `SiLU(bf16(acc))`, then `+ gv`, then `+ stream_in`; V2 adds `gv` after the deferred write and before its
  conv window.
- The header states exact 0-ULP equivalence with `src/qwen4/ple.metal` for all 5 served rows. The GPU test checks it.

## Tests

- `hc ple host: gate_norm_joined accepts M in 1..1024 and refuses boundaries, eps, misalignment, aliasing` in `ple.zig`.
- `hc ple host: dilated_conv_add accepts S in 1..64 (prev and noprev) and refuses out-of-domain` in `ple.zig`.
- `hc ple host: gate_norm_conv_add_v2 accepts S in 9..32768 and refuses S=8, S=32769, half-write` in `ple.zig`.
- `hc ple host: WithPso rejects mismatched kernel_id across all 3 PLE dispatchers` in `ple.zig`.
- `hc graphs: all 36 composable KGDAG graphs derive valid Metal 4.0 ABI layouts` in `graphs.zig`.
- `gpu-pr13-attn-ple-parity: ...` and `gpu-pr13-attn-ple-abba: ...` in `tests/gpu_served_dispatch_gate.zig`
  (`runPr13AttnPleVerification` in `tests/gpu_pr13_attn_ple_gate.zig`).

## Limits

- Joined core: `M` must be 1 to 1024. Conv-add: `S` must be 1 to 64. V2: `S` must be 9 to 32768.
- `eps` must equal `1e-6f` for the joined and V2 cores. A write without both `prev_out` and `prev_inj` is refused.
- Inputs must be 8-byte aligned; `prev_inj` must be 2-byte aligned.
- No `turbonax-air-check` zero-overhead proof exists for these graphs: the proof list has proofs 23 to 27 for the
  HC cores and none for the PLE cores.
