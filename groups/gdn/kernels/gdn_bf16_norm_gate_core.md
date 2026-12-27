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
| Grid | `(ceilDiv(HV, 4), M, 1)` threadgroups. |
| Threadgroup | `(32, 4, 1)` = 4 simdgroups (128 threads), 4 heads per threadgroup (`h = (tgid.x << 2) + sgi`, guarded by `m >= m_rows \|\| h >= hv \|\| head_dim == 0` so all `HV >= 1` including non-multiples of 4 work cleanly). |
| Threadgroup memory | 0 bytes (`smem_bytes() == 0`). No barrier, 0 stack allocas. |
| Math mode | `mlx_safe` (`MTLMathModeSafe` + `QS_REQUIRE_PRECISE=1` + `QS_FP_CONTRACT_ON=1`). |
| Fast path (`D == 128`) | Single-pass `float4` register cache of `y_in` (reads `[M, HV, 128]` once from DRAM via `vec<bfloat, 4>`), exact power-of-two `sum_sq * (1.0f / 128.0f) + eps` (`2^-7`, with `eps > 0` enforced by contract so no denormal enters `precise::rsqrt`), `z_in` and `norm_w` loaded via `vec<bfloat, 4>` after `inv_rms` to minimize live registers across `simd_sum`, `vec<bfloat, 4>` store (`S4`), exact MLX `rms_single_row` reduction order (`lane * 4 + 0..3`). 8-byte alignment enforced fail-closed by `BF16_GDN_NORM_GATE_CONTRACT`. |
| Fallback (`D != 128`) | 2-level `simd_sum` over 128-element blocks matching Stock MLX `rms_single_row` (`N_READS = 4`). Uses `vec<bfloat, 4>` Pass-1 loads when `(head_dim & 3) == 0` and `y_in` is 8-byte aligned (runtime `uintptr_t` guard keeps 2-byte-aligned fallback views safe). Uses exact IEEE `sum_sq / float(head_dim)` (never `fast::divide` on `inv_rms`). |
| Sigmoid fast-div proof & edge cases | `metal::fast::divide(1.0f, float(den))` is used **only** inside `sigmoid_bf16_exact(bfloat z_bf)`, where `den = bfloat(1.0f + float(ex))` depends solely on `z_bf` and lies in `[1, +inf]` (never `0` or denormal). Because `den` has 7 mantissa bits `(1 + m/128) * 2^e` (`m in 0..127`), `m = 0` gives exact `2^-e`, and for `m in 1..127` the minimum distance from `1/(1 + m/128)` to any BF16 rounding midpoint is `1/(512*255) = 1/130560 ≈ 7.66e-6` (`m = 127`, relative `1/65536 ≈ 1.526e-5`), which is `128.5` FP32 ULPs — `>51x` wider than Metal's `<= 2.5` FP32 ULP (`1.490e-7`) `fast::divide` bound. Edge cases: `±0` and denormal `z -> den = 2 -> sy = 0.5`; `±Inf -> den = +inf -> sy = 0.0 -> 1.0/0.0`; NaN -> `0x7FC0`; `den > 2^126` (`0xC2AF..0xC2B1`, `z` near `-87.5..-88.5`) -> hardware DAZ/FTZ flushes to `0.0`, matching Stock MLX 0.33.0 0-ULP across all 65,536 BF16 bit patterns. |
| Zig dispatcher | `encodeBf16GdnNormGate` / `encodeBf16GdnNormGateFc` in `groups/gdn/src/bf16_norm_gate.zig` (`BF16_GDN_NORM_GATE_CONTRACT`). |

## Tests

- Host contract, alignment, 4-heads/TG grid geometry, `.mlx_safe` math-mode, & comptime ABI test in `groups/gdn/src/bf16_norm_gate.zig`.
- GPU 0-ULP live A/B against vendored Stock MLX 0.33.0 Metal kernels (`rmsbfloat16 -> Sigmoid -> Multiply` at `D in {64, 128, 193, 256}` + `HV=1` + misaligned 2B fallback + Qwen4 `HV=32, D=128`, 2x repeatability on all 65,536 BF16 `Sigmoid` inputs, F1 intermediate BF16 round traps, `|z| > 90` & NaN O3/O5 edge cases, and compiled core-math + F1/F8/R4 mutants) in `tests/gpu_qwen4_staging_ports_gate.zig`.
