# gdn_bf16_norm_gate_core

`GdnBf16NormGateCore` computes per-head BF16 RMSNorm multiplied by `norm_w` and `sigmoid(z)` without FWHT rotation or quantization:

`inv_rms[m, h] = precise::rsqrt(mean_d(float(y_in[m, h, d])^2) + eps)`
`y_out[m, h, d] = bf16((float(y_in[m, h, d]) * inv_rms * float(norm_w[d])) * sigmoid(float(z[m, h, d])))`

## Graphs

Registered in `GRAPHS` in `groups/gdn/src/graphs.zig`:

1. `gdn_bf16_norm_gate_bf16` (`GdnBf16NormGateLoader`): contiguous `z_in [M, HV, D]`, `TG = (32, 1, 1)` (1 head/TG).
2. `gdn_bf16_norm_gate_strided_z_bf16` (`GdnBf16NormGateStridedZLoader`): strided `z_buf` (`z_stride`, `z_off`, e.g. joined `qkvz` with `z_stride = 12288, z_off = 8192`), `TG = (32, 1, 1)` (1 head/TG). When `head_dim == 128` and `z_stride`/`z_off` are 4-element aligned, register-caches `y_in` in `float4` (avoiding the double-read) with coalesced `vec<bfloat, 4>` loads/stores and shuffles `yv4` into the exact strided `{lane, lane+32, lane+64, lane+96}` FMA reduction partition (0-ULP parity with scalar/contiguous); falls back to the scalar loop for arbitrary `head_dim` or unaligned `z_stride`/`z_off`.

```mermaid
flowchart LR
  subgraph G1["graph gdn_bf16_norm_gate_bf16"]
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
  subgraph G2["graph gdn_bf16_norm_gate_strided_z_bf16"]
    y2["y_in BF16 [M, HV, D]"]
    z2["z_buf BF16 [M, z_stride]"]
    nw2["norm_w BF16 [D]"]
    in2["in slot<br/>GdnBf16NormGateStridedZLoader"]
    core2["GdnBf16NormGateCore<br/>MapCore, tile M=1, N=128, K=128"]
    st2["store slot<br/>GdnBf16NormGateStore"]
    yo2["y_out BF16 [M, HV, D]"]
    y2 --> in2
    z2 --> in2
    nw2 --> in2
    in2 --> core2 --> st2 --> yo2
  end
```

## Inputs and outputs

| Buffer | Slot | Role | Type | Shape | Layout |
|---|---|---|---|---|---|
| `y_in` | 0 | read only | BF16 | `[M, HV, D]` (or `[1, M, HV, D]` on strided-Z) | Row-contiguous. |
| `z_in` / `z_buf` | 1 | read only | BF16 | `[M, HV, D]` (`z_in`); `[M, z_stride]`, `[1, M, z_stride]`, or `[M, HV, D]` (`z_buf`) | Row-contiguous. |
| `norm_w` | 2 | read only | BF16 | `[D]` | Row-contiguous. |
| `y_out` | 3 | write only | BF16 | `[M, HV, D]` (or `[1, M, HV, D]` on strided-Z) | Row-contiguous, non-aliasing. |
| Params | 4 | inline | `Bf16GdnNormGateParams` / `Bf16GdnNormGateStridedZParams` | `m_rows`, `hv`, `head_dim` (`u32`), `eps` (`f32`) [+ `z_stride`, `z_off` (`u32`)] | Inline parameter buffer (16B / 24B). |

## Dispatch

| Item | `gdn_bf16_norm_gate_bf16` | `gdn_bf16_norm_gate_strided_z_bf16` |
|---|---|---|
| Grid | `(HV, M, 1)` threadgroups. | `(HV, M, 1)` threadgroups. |
| Threadgroup | `(32, 1, 1)` = 1 simdgroup per `(token, head)`. | `(32, 1, 1)` = 1 simdgroup per `(token, head)`. |
| Threadgroup memory | 0 bytes (`smem_bytes() == 0`). No barrier, 0 stack allocas. | 0 bytes (`smem_bytes() == 0`). No barrier, 0 stack allocas. |
| Math mode | `fast` (`MTLMathModeFast` + `QS_FAST_MATH=1`, via `unserved_math_mode = "fast"`). | `mlx_safe` (`MTLMathModeSafe` + `QS_REQUIRE_PRECISE=1`, via `unserved_math_mode = "mlx_safe"`). |
| Zig dispatcher | `encodeBf16GdnNormGate` (`BF16_GDN_NORM_GATE_CONTRACT`). | `encodeBf16GdnNormGateStridedZ` (`BF16_GDN_NORM_GATE_STRIDED_Z_CONTRACT`). |

## Tests

- Host contract & comptime ABI tests for both graphs in `groups/gdn/src/bf16_norm_gate.zig`.
- Metal 4.0 DAG == direct AIR zero-overhead proof + mutant catch in `tools/turbonax_air_check.zig`.
- GPU `f64` oracle parity (`D in {64, 128, 256}`) and compiled core-math mutant for `encodeBf16GdnNormGate` in `tests/gpu_qwen4_staging_ports_gate.zig`.
- GPU strided-Z (`z_stride=12288, z_off=8192`), standalone, arbitrary `head_dim`/`HV` parity, and 3 compiled core-math mutants in `tests/gpu_gdn_normgate_stridedz_parity.zig` (`zig build gpu-gdn-normgate-stridedz-parity`).
