# ple_conv_core

`PleConvCore` computes a generic causal dilated depthwise Conv1D + SiLU + residual stream combine and rolling tail state update for Per-Layer Embedding (PLE) blocks with `k_size` in `2..8`, `dilation >= 1`, arbitrary `C >= 1`, `S >= 1`, `B >= 1`, and optional `prev_state` (`has_prev != 0`).

## Graph

Registered as `ple_conv_bf16` in `GRAPHS` in `groups/hc/src/graphs.zig`.

```mermaid
flowchart LR
  subgraph G["graph ple_conv_bf16"]
    gvn["gvn_in BF16 [B, S, C]"]
    ps["prev_state BF16 [B, state_len, C]"]
    cw["conv_w BF16 [C, K]"]
    gv["gv_in BF16 [B, S, C]"]
    stm["stream_in BF16 [B, S, C]"]
    in["in slot<br/>PleConvLoader"]
    core["PleConvCore<br/>MapCore"]
    st["store slot<br/>PleConvStore"]
    out["out BF16 [B, S, C]"]
    ns["next_state BF16 [B, state_len, C]"]
    gvn --> in
    ps --> in
    cw --> in
    gv --> in
    stm --> in
    in --> core --> st
    st --> out
    st --> ns
  end
```

## Inputs and outputs

| Buffer | Slot | Role | Type | Shape | Layout |
|---|---|---|---|---|---|
| `gvn_in` | 0 | read only | BF16 | `[B, S, C]` | Row-contiguous. |
| `prev_state` | 1 | read only | BF16 | `[B, (K - 1) * dilation, C]` | Row-contiguous. |
| `conv_w` | 2 | read only | BF16 | `[C, K]` | Row-contiguous (`2 <= K <= 8`). |
| `gv_in` | 3 | read only | BF16 | `[B, S, C]` | Row-contiguous. |
| `stream_in` | 4 | read only | BF16 | `[B, S, C]` | Row-contiguous. |
| `out` | 5 | write only | BF16 | `[B, S, C]` | Row-contiguous, non-aliasing. |
| `next_state` | 6 | write only | BF16 | `[B, (K - 1) * dilation, C]` | Row-contiguous, non-aliasing. |
| Params | 7 | inline | `PleConvParams` | `b_cnt`, `seq_len`, `c_tot`, `k_size`, `dilation`, `has_prev` (`u32`) | Inline parameter buffer (24 bytes). |

## Dispatch

| Item | Value |
|---|---|
| Grid | `(ceilDiv(C, 128), max(S, state_len), B)` threadgroups. |
| Threadgroup | `(128, 1, 1)` = 4 simdgroups. |
| Threadgroup memory | 0 bytes (`smem_bytes() == 0`). No barrier, 0 stack allocas. |
| Math mode | `fast` (`MTLMathModeFast` + `QS_FAST_MATH=1`, via `unserved_math_mode = "fast"`). |
| Zig dispatcher | `encodePleConv` in `groups/hc/src/ple_conv.zig` (`PLE_CONV_CONTRACT`). |

## Tests

- Host contract & comptime ABI test in `groups/hc/src/ple_conv.zig`.
- GPU `f64` oracle parity (`has_prev = false/true`, 2-chunk state continuity, non-multiple-of-128 `C`) and compiled core-math mutant in `tests/gpu_qwen4_staging_ports_gate.zig`.
