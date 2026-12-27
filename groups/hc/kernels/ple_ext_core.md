# ple_ext_core

`ple_ext_core.qkh.hpp` holds the extended PLE (per-layer embedding conv) loaders and one core, `PleCommitBatchCore`.
It covers two v1 modes of `src/qwen4/ple.metal` with run-time shapes:

- Mode 2, out-only. Six loaders `PleC2*Loader` (template `PleC2ExtLoaderImpl<kPrev, kMap, kFork>`) feed
  `PleDilatedConvAddCore` from `ple_core.qkh.hpp`. The core runs a dilated depthwise conv over the conv state and the
  new tokens, applies SiLU, and adds `gv` and `stream_in`. It does not write a new conv state. The loaders add an
  optional previous state, an optional batch row map, and an optional fork-tree tap order for draft trees.
- Mode 6, batched commit. `PleCommitBatchCore` with six loaders `PleC6*Loader` (template
  `PleC6LoaderImpl<kPrev, kMap, kPack>`) writes the next conv state of each batch row. It shifts the old state by the
  accepted path length and fills the tail from `gvn`.

The shapes come from function constants `tnx_fc_ple_c_tot`, `tnx_fc_ple_state_len`, `tnx_fc_ple_k_size` and
`tnx_fc_ple_dilation` (slots 3 to 6). Only this header declares them, so the fixed-shape PLE graphs of
`ple_core.qkh.hpp` see no function constants.

## Graph

All 12 graphs come from `makePleGraph` in `groups/hc/src/ple_ext_graphs.zig`. Example `ple_ext_c2_p_m_fork`:

```mermaid
flowchart LR
  subgraph G1["graph ple_ext_c2_p_m_fork"]
    src1["gvn, gv, stream_in, conv_w, prev_state, row_map, lane_modes"]
    in1["in slot<br/>PleC2PrevMapForkLoader"]
    c1["MapCore<br/>PleDilatedConvAddCore"]
    st1["store slot<br/>PleDilatedConvAddStore"]
    out1["out"]
    src1 --> in1 --> c1 --> st1 --> out1
  end
  subgraph G2["graph ple_ext_c6_p_m_pack"]
    src2["gvn, path_lens, prev_conv, row_map"]
    in2["in slot<br/>PleC6PrevMapPackLoader"]
    c2["MapCore<br/>PleCommitBatchCore"]
    st2["store slot<br/>PleDilatedConvAddStore"]
    out2["next_conv"]
    src2 --> in2 --> c2 --> st2 --> out2
  end
```

The Mode 2 graphs are `ple_ext_c2_{np_nm,p_nm,p_m}_{lin,fork}`. The Mode 6 graphs are
`ple_ext_c6_{np_nm,p_nm,p_m}_{lin,pack}`. `np` means no previous state, `p` previous state, `nm` no row map, `m` row
map. The combination "no previous state with a row map" has no graph. `PleDilatedConvAddStore` is a marker; both
cores write their output buffer directly.

## Inputs and outputs

Mode 2 (`PleDilatedConvOutOnlySpec`, `checkC2` in `groups/hc/src/ple_ext.zig`):

| Buffer | Type | Shape | Notes |
|---|---|---|---|
| `gvn` | BF16 | `[B, S, C_TOT]` | New conv inputs. Sets `B`, `S` and `C_TOT`. |
| `gv`, `stream_in` | BF16 | `[B, S, C_TOT]` | Added after the conv. |
| `conv_w` | BF16 | `[C_TOT, K_SIZE]` or `[C_TOT, K_SIZE, 1]` | Depthwise conv taps. |
| `prev_state` | BF16 | `[B or cap, STATE_LEN, C_TOT]` | Optional. `STATE_LEN = (K_SIZE - 1) * DILATION`. Without `row_map` the first dimension must be `B`. |
| `row_map` | I32 | `[B]` | Optional, only with `prev_state`. Batch row `b` reads state row `row_map[b]`. |
| `lane_modes` | I32 | `[B]` | Optional. Selects the fork graphs. Values 1 and 2 are lane modes; any other value counts as 0. |
| `out` | BF16 | `[B, S, C_TOT]` | Output. |

Params: `PleExtSeqLenParams { seq_len }`. Host meta: `C2Meta { k_size, dilation }`.

Mode 6 (`PleCommitBatchSpec`, `checkC6`):

| Buffer | Type | Shape | Notes |
|---|---|---|---|
| `gvn` | BF16 | `[B, W_LEN, C_TOT]` | Window of new tokens. |
| `path_lens` | I32 | `[B]` | Accepted length per row. With `path_pack`, bits 0 to 2 hold the length and bits `4 + 2 * i` hold 2-bit window indices. |
| `prev_conv` | BF16 | `[state_cap, STATE_LEN, C_TOT]` | Optional. Old conv state. |
| `row_map` | I32 | `[B]` | Optional, only with `prev_conv`. Batch row `b` reads and writes state row `row_map[b]`. |
| `next_conv` | BF16 | `[state_cap, STATE_LEN, C_TOT]` | Output. Without `row_map`, `state_cap` must equal `B`. |

Params: `PleExtWLenParams { w_len }`. Host meta: `C6Meta { path_pack }`.

## Parts that can be swapped

| Slot | What the node must provide | Owner of the list |
|---|---|---|
| `in` (Mode 2) | Member alias `Impl` with `kDynamicShapes = true`, `kFixedK = 0`, `kHasPrev`, `kRowMap`, `kSkipNewState = true`, `kForkTree`, the shape getters `c_tot`, `state_len`, `k_size`, `dilation` (read from the function constants), and `loadPrev`, `mapRow`, `forkBaseT`, `loadTap`. | `C2_TABLE` in `groups/hc/src/ple_ext.zig` and the graphs in `ple_ext_graphs.zig` |
| `in` (Mode 6) | Member alias `Impl` with `kHasPrev`, `kRowMap`, `kPathPack`, `loadPrev`, `mapRow`. | `C6_TABLE` and the same graphs file |
| `store` | `PleDilatedConvAddStore` (marker). | `ple_core.qkh.hpp` |

The core gets the loader through `qs_ple_unwrap`, which takes `Binding::in_t::Impl`. A comptime check in
`ple_ext.zig` requires `C2_TABLE.len + C6_TABLE.len` to equal `ple_ext_graphs.GRAPHS.len` (12). It compares counts
only, not entries.

## Dispatch

| Item | Mode 2 | Mode 6 |
|---|---|---|
| Grid | `c2Grid`: `(ceil((C_TOT / 4) / 256), S, B)` | `c6Grid`: `(ceil((C_TOT / 4) / 256), STATE_LEN, B)` |
| Threadgroup | `(256, 1, 1)` (`PLE_EXT_TG_THREADS`); each thread handles 4 channels | Same |
| Threadgroup memory | 0 B | 0 B |
| Function constants | slots 3 to 6: `C_TOT`, `STATE_LEN`, `K_SIZE`, `DILATION` (`convFnConstants`) | slots 3 and 4: `C_TOT`, `STATE_LEN` (`commitFnConstants`) |
| Zig function | `encodePleDilatedConvOutOnly`, `encodePleDilatedConvOutOnlyWithPso` | `encodePleCommitBatch`, `encodePleCommitBatchWithPso` |

All four are in `groups/hc/src/ple_ext.zig` and re-exported by `groups/hc/src/root.zig`. The plain forms compile the
pipeline with `fc_pipeline.compileStaticFc`. The `WithPso` forms take a pipeline from the caller.
`fc_pipeline.bindChecked` then checks the function constants and the threadgroup size before the bind. Chips: Metal
4.0 only; the plain forms refuse a non-Metal device.

## Callers

No caller outside tests in turbonax main 7ce97898 or qwen4 e7d3741f. The header and `ple_ext_graphs.zig` name
`plugins/qwen4_hint8/src/mtp.zig` as the shipped caller, but turbonax main has no `plugins/` folder, and qwen4 has no
reference to `encodePleDilatedConvOutOnly`, `encodePleCommitBatch` or `ple_ext`.

Test callers in turbonax:
- `tests/gpu_ple_ext_gate.zig:279`, `:383`, `:537` (`encodePleDilatedConvOutOnly`) and `:401`
  (`encodePleDilatedConvOutOnlyWithPso`).
- `tests/gpu_ple_ext_gate.zig:346`, `:429`, `:590` (`encodePleCommitBatch`) and `:445`
  (`encodePleCommitBatchWithPso`).

## Exactness

- Math mode `mlx_safe`. The 12 graphs set no `unserved_math_mode` and have no row in the served dispatch table, so
  `resolveGraphMathMode` in `tools/turbonax_fusion_gen.zig` uses its default.
- Mode 2 conv: for `k = 0 .. K_SIZE - 1`, `acc = fma(float(x_k), float(conv_w[c, k]), acc)` in F32, in ascending `k`.
  With `kFixedK = 0` the weights are read one at a time (`PleConvWeightCache<0>`).
- Tap source, linear graphs: position `t + k * DILATION`. Positions below `STATE_LEN` read `prev_state` (0 when there
  is no previous state). Other positions read `gvn` at `position - STATE_LEN`.
- Tap source, fork graphs: the last tap reads `gvn` at token `t`. The other taps start from `forkBaseT`: tokens 0 and 1
  map to 0 and 1, token 2 maps to 1 when the lane mode is 2 and to 2 otherwise, and token 3 maps to 3 when the lane
  mode is 0 and to 1 otherwise.
- Mode 2 epilogue, per channel: `c = bfloat(acc)`, `silu = bfloat(c * float(bfloat(1 / (1 + exp(-c)))))`,
  `addend = bfloat(gv + silu)`, `out = bfloat(stream_in + addend)` (`PleMath::silu_bf16`).
- Mode 6 is a copy with no arithmetic. The source index is `L + t`, with `L` clamped to `[0, W_LEN]` (or to
  `[0, min(W_LEN, 4)]` with `path_pack`). Indices below `STATE_LEN` copy `prev_conv` (0 without it). Other indices copy
  `gvn` at `L + t - STATE_LEN`, or at the packed 2-bit window index clamped to `W_LEN - 1`.
- `gpu-ple-ext-parity` checks all 12 graphs bit-exact against the v1 `src/qwen4/ple.metal` kernel with the v1 launch
  grid from `src/qwen4/ple.zig`.

## Tests

- `gpu-ple-ext-parity: ALL 12 shipped graphs (modes 2 & 6) + ROW_MAP + kernel mutants` in `tests/gpu_ple_ext_gate.zig`
  (build step `gpu-ple-ext-parity`). It uses `C_TOT = 1028` (a channel tail) and sentinel-filled outputs. The Mode 2
  rows use `K_SIZE` 4 or 6 and `DILATION = 3`; the Mode 6 rows use `STATE_LEN = 9` and `W_LEN = 4`; the mutant runs use
  `C_TOT = 256`. With a row map, only the mapped rows of `next_conv` are compared. It also checks that a
  pipeline with no function constants fails closed. It kills two compiled mutants: `metal::exp(-c_f)` to
  `metal::exp(c_f)` in Mode 2, and `L_safe + int(t)` to `L_safe + int(t) + 1` in Mode 6.
- `gpu-ple-ext-abba: standard -Dmicrobench paired speed gate (5 shipped Qwen4 rows)` (build step `gpu-ple-ext-gate`).
- `refusal-parity: family 2 ple_ext (12 shipped graphs) boundary grid` in `tests/ple_ext_refusal_test.zig`.
- `ple_ext: table-driven contracts, prev_state batch, c6 state_cap != batch, and dilation overflow` in
  `groups/hc/src/ple_ext.zig`.
- `hc graphs: all 93 composable KGDAG graphs derive valid Metal 4.0 ABI layouts` in `groups/hc/src/graphs.zig`, plus
  the comptime check in `ple_ext_graphs.zig` that every graph has a 4-byte params struct.

## Limits

- Mode 2: `K_SIZE` 1 to 8, `DILATION >= 1`, `STATE_LEN` at most `maxInt(i32)`, `C_TOT >= 4` and a multiple of 4,
  `B <= 65535`. `S <= 65535` for the linear graphs and `S <= 4` for the fork graphs.
- Mode 6: `C_TOT >= 4` and a multiple of 4, `STATE_LEN` 1 to 64, `state_cap` 1 to 256, `B <= state_cap`.
- A row map without a previous state is refused (no graph).
- The contracts check the shape of `row_map` but not its values. A value outside `[0, state_cap)` (or outside the
  first dimension of `prev_state` in Mode 2) reads, and in Mode 6 writes, out of bounds. Two equal values in Mode 6
  make two threadgroups write the same state row.
- In Mode 6 with a row map, rows of `next_conv` that no `row_map` entry names are not written.
- `path_lens` values are clamped by the kernel, not checked by the contract.
- Alignment: `gvn`, `gv`, `stream_in`, `out`, `prev_state`, `prev_conv` and `next_conv` need 8-byte aligned offsets,
  `conv_w` 2-byte, `row_map`, `lane_modes` and `path_lens` 4-byte.
- Metal only.
