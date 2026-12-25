# gdn_decode_replay_core

`GdnDecodeReplayCore` replays a path of decode steps onto a GatedDeltaNet (GDN) recurrent state in one launch. It reads precomputed keys, values and per-step (gate, beta) pairs for each path step, updates the BF16 state, and copies three rows of the input conv window to the output conv state. It is the KGDAG replacement for `msv_gdn_decode_replay`. The same file holds the two hooks that fill its slots, `GdnReplayBf16Loader` and `GdnReplayBf16Store`.

## Graph

This is the graph `gdn_decode_replay_bf16` in `GRAPHS` in `groups/gdn/src/graphs.zig` (`graph_gdn_decode_replay_bf16`). It is the only graph of this file.

```mermaid
flowchart LR
  subgraph G["graph gdn_decode_replay_bf16"]
    sin["state_in<br/>BF16 [1, 32, 128, 128]"]
    pre["pk, pv, pg<br/>F32 prework [T, ...]"]
    idx["path, n_path, conv_rows<br/>I32"]
    cin["conv_in<br/>BF16 [1, T + 3, 8192]"]
    in["in slot<br/>GdnReplayBf16Loader"]
    core["GdnDecodeReplayCore<br/>MapCore, tile M=1, N=128, K=128"]
    st["store slot<br/>GdnReplayBf16Store"]
    sout["state_out<br/>BF16 [1, 32, 128, 128]"]
    cout["conv_out<br/>BF16 [1, 3, 8192]"]
    sin --> in
    pre --> in
    idx --> in
    cin --> in
    in --> core --> st
    st --> sout
    st --> cout
  end
```

The core reads no buffer directly. `GdnReplayBf16Loader` (node `gdn_replay_bf16_loader`, `source_loader`) fills the `in` slot: it loads a state row, the path length `n_path[0]`, each path step, key, gate and beta values, a value element, and a conv input element through a row index from `conv_rows`. `GdnReplayBf16Store` (node `gdn_replay_bf16_store`, `hook_epilogue`) fills `store`: it rounds the state value, writes `state_out`, and copies one conv element to `conv_out`. Both hooks work at `row_segment` granularity on the single tile `{m = 1, n = 128, k = 128}`.

## Inputs and outputs

| Buffer | Slot | Role | Type | Shape | Layout |
|---|---|---|---|---|---|
| `state_in` | 0 | read only | BF16 | `[1, 32, 128, 128]` (`[1, HV, DV, DK]`) | Row-contiguous. |
| `pk` | 1 | read only | FP32 | `[T, 16, 128]` | Row-contiguous. `T` is the window size. |
| `pv` | 2 | read only | FP32 | `[T, 32, 128]` | Row-contiguous. |
| `pg` | 3 | read only | FP32 | `[T, 32, 2]` | Row-contiguous. Two values per head: `g`, then `beta`. |
| `path` | 4 | read only, constant address space | I32 | `[N_PATH]` | Row-contiguous. Step index per replay step. |
| `n_path` | 5 | read only, constant address space | I32 | `[1]` | Row-contiguous. Number of replay steps. |
| `conv_in` | 6 | read only | BF16 | `[1, T + 3, 8192]` | Row-contiguous. |
| `conv_rows` | 7 | read only, constant address space | I32 | `[3]` | Row-contiguous. Row of `conv_in` copied to each `conv_out` row. |
| `state_out` | 8 | write only | BF16 | `[1, 32, 128, 128]` | Row-contiguous, non-aliasing. |
| `conv_out` | 9 | write only | BF16 | `[1, 3, 8192]` | Row-contiguous, non-aliasing. |

The graph has no parameter struct: the compile-time check in `groups/gdn/src/graphs.zig` refuses a `Params` binding for `gdn_decode_replay_bf16`.

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | A source loader with `loadState4`, `loadNumPath`, `loadPathStep`, `loadKey4`, `loadGateBeta`, `loadValue`, `loadConvElem` and the `kHk`, `kHv`, `kDk`, `kDv`, `kConvDim` constants | `node_gdn_replay_bf16_loader` in `groups/gdn/src/graphs.zig`; `GdnReplayBf16Loader` in `gdn_decode_replay_core.qkh.hpp` |
| `store` | A store hook with `roundState`, `storeState4` and `storeConvElem` | `node_gdn_replay_bf16_store` in `groups/gdn/src/graphs.zig`; `GdnReplayBf16Store` in `gdn_decode_replay_core.qkh.hpp` |

The slot contracts (`makeMapSlots`) accept only `row_segment` granularity, the tile `{1, 128, 128}`, BF16 to FP32 into the core and FP32 to BF16 out, width ratio 1:1, and no transform. The six graph rules check these at compile time.

## Dispatch

| Item | Value |
|---|---|
| Grid | `(1, DV / 4, HV)` = `(1, 32, 32)` threadgroups. |
| Threadgroup | `(32, 4, 1)` = 128 threads; 4 simdgroups. |
| Threadgroup memory | 0 bytes (`smem_bytes()` returns 0). No barrier. |
| Template arguments | None. The hooks are bound by the generated `Bindings` struct. |
| Chips | Metal 4.0 only; the core body runs under `__METAL_VERSION__ >= 400`. |
| Zig dispatcher | `encodeDecodeReplay` in `groups/gdn/src/decode_replay.zig`, with contract `DECODE_REPLAY_CONTRACT`. |

Block index `z` is `hv`, `y * 4 + warp id` is `dv` (one state row), and `lane` holds 4 DK columns starting at `lane * 4`. The conv copy runs first for `tid < 3 * 8192`, where `tid = (hv * DV + dv) * 32 + lane`; each of the 3 * 8192 elements is copied once. The dispatcher checks the pipeline's SIMD width is 32 and its thread limit is at least 128. The caller must issue `enc.memoryBarrierBuffers()` around the call for ordering within one compute encoder.

## Exactness

- The loader converts BF16 state to FP32. For each step, `st = st * g`, then `kv_mem` adds `st * kk` for the four columns in order and reduces with `metal::simd_sum`; `delta = (pv - kv_mem) * beta`; the update is `st + kk * delta`.
- `Store::roundState` converts each updated state value with `static_cast<bfloat>`, so the state is rounded to BF16 after every step. `storeState4` stores that BF16 value.
- The conv copy copies raw BF16 values with no arithmetic.
- The header states exact 0-ULP equivalence with verbatim `msv_gdn_decode_replay` (`decode_k1r.metal`, `StT=bfloat16, HK=16, HV=32, DK=128, DV=128, C=8192`).
- Math mode: `mlx_safe`. The served dispatch table maps the graph to `mlx_safe`, the host contract test in `tests/gpu_gdn_gate.zig` asserts it for all 14 GDN rows, and the generator defaults any graph it does not find in the table to `mlx_safe`.

## Tests

- `gdn/decode_replay: comptime ABI slots and fail-closed contract` in `groups/gdn/src/decode_replay.zig`: slot indices, no params binding, contract accepts the valid shapes and refuses aliasing, wrong `HV`, `T = 13`, `path.len = 13`, and wrong `conv_in` rows.
- `host: generated served-dispatch table invariants and coverage accounting` in `tests/gpu_served_dispatch_gate.zig`: calls `runGdnHostContractTests` in `tests/gpu_gdn_gate.zig`, which validates every served GDN row's shapes and counts 14 covered rows.
- `gpu-gdn-parity: served-dispatch GDN 14-row + BF16 state + #12/#13 bit-exact (distinct sentinels + guard) + f64 oracles + GPU mutants` and `gpu-gdn-abba: served-dispatch GDN 14-row + BF16 state + #12/#13 bit-exact + paired A/B/B/A` in `tests/gpu_served_dispatch_gate.zig`; the body is `verifyDecodeReplayRow` in `tests/gpu_gdn_gate.zig`, which compares against verbatim v1 and an f64 oracle and runs a GPU mutant.
- Zero-overhead AIR proof 15, `gdn_decode_replay_bf16`, in `tools/turbonax_air_check.zig`; the all-shader AIR lint in the same tool also covers the generated shader.

## Limits

- Fixed geometry: `HK = 16`, `HV = 32`, `DK = 128`, `DV = 128`, conv dimension 8192, 3 conv state rows. The `static_assert`s in the file reject other values.
- The contract refuses `T > 12`, `path.len > 12`, `conv_in.shape[1] != T + 3`, batch other than 1, non-BF16 state or conv buffers, and non-FP32 prework buffers.
- The host cannot inspect device data in `path`, `n_path` and `conv_rows`. Callers must keep `0 <= n_path[0] <= path.len`, `0 <= path[i] < T`, and `0 <= conv_rows[r] < conv_in.shape[1]`.
- Metal only; a non-Metal device returns `error.UnsupportedOperation`. No CUDA, HIP or RDNA 4 implementation.
