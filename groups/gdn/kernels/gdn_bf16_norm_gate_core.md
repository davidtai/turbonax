# gdn_bf16_norm_gate_core

`GdnBf16NormGateCore` computes per-head BF16 RMSNorm multiplied by `norm_w` and `sigmoid(z_in)` without FWHT rotation or quantization:

`inv_rms[m, h] = precise::rsqrt(mean_d(float(y_in[m, h, d])^2) + eps)`
`y_out[m, h, d] = bf16((float(y_in[m, h, d]) * inv_rms * float(norm_w[d])) * sigmoid(float(z_in[m, h, d])))`

## Graph

Registered as `gdn_bf16_norm_gate_bf16` in `GRAPHS` in `groups/gdn/src/graphs.zig`.

```mermaid
flowchart LR
  subgraph G["graph gdn_bf16_norm_gate_bf16"]
    y["y_in BF16 [M, HV, D]"]
    z["z_in BF16 [M, HV, D]"]
    nw["norm_w BF16 [D]"]
    in["in slot<br/>GdnBf16NormGateLoader"]
    core["GdnBf16NormGateCore<br/>MapCore, tile M=1, N=128, K=128"]
    st["store slot<br/>GdnBf16NormGateStore"]
    yo["y_out BF16 [M, HV, D]"]
    y --> in
    z --> in
    nw --> in
    in --> core --> st --> yo
  end
```

## Inputs and outputs

| Buffer | Slot | Role | Type | Shape | Layout |
|---|---|---|---|---|---|
| `y_in` | 0 | read only | BF16 | `[M, HV, D]` | Row-contiguous. |
| `z_in` | 1 | read only | BF16 | `[M, HV, D]` | Row-contiguous. |
| `norm_w` | 2 | read only | BF16 | `[D]` | Row-contiguous. |
| `y_out` | 3 | write only | BF16 | `[M, HV, D]` | Row-contiguous, non-aliasing. |
| Params | 4 | inline | `Bf16GdnNormGateParams` | `m_rows`, `hv`, `head_dim` (`u32`), `eps` (`f32`) | Inline parameter buffer (16 bytes). |

## Dispatch

| Item | Value |
|---|---|
| Grid | `(HV, M, 1)` threadgroups. |
| Threadgroup | `(32, 1, 1)` = 1 simdgroup per `(token, head)`. |
| Threadgroup memory | 0 bytes (`smem_bytes() == 0`). No barrier, 0 stack allocas. |
| Math mode | `fast` (`MTLMathModeFast` + `QS_FAST_MATH=1`, via `unserved_math_mode = "fast"`). |
| Zig dispatcher | `encodeBf16GdnNormGate` in `groups/gdn/src/bf16_norm_gate.zig` (`BF16_GDN_NORM_GATE_CONTRACT`). |

## Tests

- Host contract & comptime ABI test in `groups/gdn/src/bf16_norm_gate.zig`.
- GPU `f64` oracle parity (`D in {64, 128, 256}`) and compiled core-math mutant in `tests/gpu_qwen4_staging_ports_gate.zig`.
