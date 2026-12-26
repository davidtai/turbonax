# gdn_bf16_norm_gate_core

`GdnBf16NormGateCore` computes per-head BF16 RMSNorm multiplied by `norm_w` and `Sigmoid<bfloat>(z_in)` without FWHT rotation or quantization, 0-ULP bit-exact against Stock MLX 0.33.0 on Metal GPU (`rms_norm(y, norm_w) * sigmoid(z)` across all 65,536 BF16 bit patterns):

`inv_rms[m, h] = precise::rsqrt(mean_d(float(y_in[m, h, d])^2) + eps)`
`y_scaled_bf = bf16(float(y_in[m, h, d]) * inv_rms)`
`y_norm_bf = bf16(float(norm_w[d]) * float(y_scaled_bf))`
`sig_bf = Sigmoid<bfloat>(z_in[m, h, d])` (0-ULP bit-exact against Stock MLX 0.33.0 on Metal GPU on all 65,536 BF16 patterns; Apple GPU hardware DAZ/FTZ flushes the 3 subnormal-output patterns `0xC2AF..0xC2B1` to `0.0`, matching Stock MLX 0.33.0 on Metal GPU rather than non-FTZ CPU `sigtab[65536]`)
`y_out[m, h, d] = bf16(float(y_norm_bf) * float(sig_bf))`

### v1 Lineage & Decode-Path Pairing Note

`GdnBf16NormGateCore` mirrors `mlx-serve`'s eager Stock MLX op chain (`trunk/gdn.zig:821-830`: `rmsNorm -> mlx_sigmoid -> mlx_multiply`) used by non-HINT8 / KDA plain-sigmoid prefill paths. It is intentionally distinct from `GdnNormGateRot`, `GdnNormGateQuant`, `GdnDecode1Disp`, and `GdnOq4eDecodeStep`, which use single-round f32 sigmoid — any future check-step or speculative verify pairing must match its decode counterpart's rounding contract.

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
- GPU 0-ULP live A/B against vendored Stock MLX 0.33.0 Metal kernels (`rmsbfloat16 -> Sigmoid -> Multiply` at `D in {64, 128, 193, 256}` + Qwen4 `HV=32, D=128`, all 65,536 BF16 `Sigmoid` inputs, F1 intermediate BF16 round traps, `|z| > 90` & NaN O3/O5 edge cases, and compiled core-math + F1/F8/R4 mutants) in `tests/gpu_qwen4_staging_ports_gate.zig`.
