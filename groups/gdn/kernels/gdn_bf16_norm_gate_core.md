# gdn_bf16_norm_gate_core

`GdnBf16NormGateCore` computes per-head BF16 RMSNorm multiplied by `norm_w` and `Sigmoid<bfloat>(z_in)` without FWHT rotation or quantization, 0-ULP bit-identical to stock MLX `rms_norm(y, norm_w) * sigmoid(z)`:

`inv_rms[m, h] = precise::rsqrt(mean_d(float(y_in[m, h, d])^2) + eps)`
`y_scaled_bf = bf16(float(y_in[m, h, d]) * inv_rms)`
`y_norm_bf = bf16(float(norm_w[d]) * float(y_scaled_bf))`
`sig_bf = Sigmoid<bfloat>(z_in[m, h, d])` (exact step-by-step MLX BF16 sigmoid, 0-ULP vs `sigtab[65536]`)
`y_out[m, h, d] = bf16(float(y_norm_bf) * float(sig_bf))`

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
| Math mode | `mlx_safe` (`MTLMathModeSafe` + `QS_REQUIRE_PRECISE=1` + `QS_FP_CONTRACT_ON=1`). |
| Fast path (`D == 128`) | Single-pass `float4` register cache of `y_in` (reads `[M, HV, 128]` once from DRAM), hoisted `vec<bfloat, 4>` loads before `simd_sum` (`S9`), `vec<bfloat, 4>` store (`S4`), exact MLX `rms_single_row` reduction order (`lane * 4 + 0..3`). 8-byte alignment enforced fail-closed by `BF16_GDN_NORM_GATE_CONTRACT`. |
| Zig dispatcher | `encodeBf16GdnNormGate` in `groups/gdn/src/bf16_norm_gate.zig` (`BF16_GDN_NORM_GATE_CONTRACT`). |

## Tests

- Host contract, alignment, `.mlx_safe` math-mode, & comptime ABI test in `groups/gdn/src/bf16_norm_gate.zig`.
- GPU 0-ULP stock-MLX oracle parity (`D in {64, 128, 256}`, F1 intermediate BF16 round traps, all 65,536 BF16 F8 sigmoid inputs, `|z| > 90` & NaN O3/O5 edge cases, and compiled core-math + F1/F8 mutants) in `tests/gpu_qwen4_staging_ports_gate.zig`.
