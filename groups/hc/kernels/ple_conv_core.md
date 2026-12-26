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
| Grid | `(ceilDiv(C, ((C & 3) == 0 && K == 4) ? 512 : 128), max(S, state_len), B)` threadgroups. |
| Threadgroup | `(128, 1, 1)` = 4 simdgroups. |
| Threadgroup memory | 0 bytes (`smem_bytes() == 0`). No barrier, 0 stack allocas. |
| Math mode | `mlx_safe` (`MTLMathModeSafe` + `QS_REQUIRE_PRECISE=1` + `QS_FP_CONTRACT_ON=1`). |
| Arithmetic | Exact 4-round BF16 tail (`conv_bf = bf16(acc)` -> MLX `Sigmoid<bfloat>` -> `conv_act = bf16(conv_bf * sig_bf)` -> `addend = bf16(gv + conv_act)` -> `out = bf16(stream + addend)`), 0-ULP vs stock MLX and `PleTreeConvAddCore`. |
| Vectorization | Coalesced `vec<bfloat, 4>` across all 7 buffers on `(C & 3) == 0 && K == 4` (8-byte alignment enforced fail-closed by `PLE_CONV_CONTRACT`); scalar fallback for arbitrary `C`/`K`. |
| Zig dispatcher | `encodePleConv` in `groups/hc/src/ple_conv.zig` (`PLE_CONV_CONTRACT`). |

## Tests

- Host contract, alignment, `.mlx_safe` math-mode, & comptime ABI test in `groups/hc/src/ple_conv.zig`.
- GPU 0-ULP stock-MLX oracle parity (`has_prev = false/true`, 2-chunk state continuity, `C=128/193`, F1 rounding traps, all 65,536 BF16 F8 sigmoid inputs, `|x|>90` & NaN O3/O5 edge cases, and compiled core-math + F1/F8 mutants) in `tests/gpu_qwen4_staging_ports_gate.zig`.
