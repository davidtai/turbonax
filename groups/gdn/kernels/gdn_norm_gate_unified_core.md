# gdn_norm_gate_unified_core

`GdnNormGateUnifiedCore` is the unified Metal 4.0 KGDAG core for GatedDeltaNet (GDN) gated RMSNorm (`RMSNorm(y) * norm_w * sigmoid(z)`) across decode, verify, and prefill. It handles both standalone `z` (`z_off = 0`) and strided joined `qkvz` (`z_off = 8192, z_stride = 12288`) in one core, with three swappable output stores: plain BF16 (`GdnOutBf16Store`), FWHT256-rotated BF16 (`GdnOutFwht256RotStore`), and FWHT256 + per-256 INT8 quantized (`GdnOutFwht256QuantI8Rps1Store` / `Rps4Store`).

## Graphs

Four graphs in `groups/gdn/src/unified_graphs.zig` (re-exported in `groups/gdn/src/graphs.zig` `GRAPHS`):

- `gdn_norm_gate_unified_bf16` (`.in = GdnNormGateUnifiedLoader`, `.store = GdnOutBf16Store`)
- `gdn_norm_gate_unified_fwht256_rot_bf16` (`.in = GdnNormGateUnifiedLoader`, `.store = GdnOutFwht256RotStore`)
- `gdn_norm_gate_unified_fwht256_quant_rps1_bf16` (`.in = GdnNormGateUnifiedLoader`, `.store = GdnOutFwht256QuantI8Rps1Store`)
- `gdn_norm_gate_unified_fwht256_quant_rps4_bf16` (`.in = GdnNormGateUnifiedLoader`, `.store = GdnOutFwht256QuantI8Rps4Store`)

```mermaid
flowchart LR
  subgraph G["GdnNormGateUnifiedCore (4 graphs)"]
    yin["y_in<br/>BF16 [M, HV, D]"]
    zbuf["z_buf<br/>BF16 [M, z_stride]"]
    nw["norm_w<br/>BF16 [D]"]
    in["in slot<br/>GdnNormGateUnifiedLoader"]
    core["GdnNormGateUnifiedCore<br/>0 B SMEM, 0 barriers"]
    st0["GdnOutBf16Store<br/>y_out BF16 [M, HV, D]"]
    st1["GdnOutFwht256RotStore<br/>x_rot BF16 [M, HV*128]"]
    st2["GdnOutFwht256QuantI8Rps{1,4}Store<br/>xq I8 + xs F32 [HV/2, M]"]
    yin --> in
    zbuf --> in
    nw --> in
    in --> core
    core --> st0
    core --> st1
    core --> st2
  end
```

## Inputs and outputs

| Buffer | Slot | Role | Type | Shape | Notes |
|---|---|---|---|---|---|
| `y_in` | 0 | read only | BF16 | `[M, HV, D]` or `[1, M, HV, D]` | GDN recurrence output. |
| `z_buf` | 1 | read only | BF16 | `[M, z_stride]` or `[M, HV, D]` | Standalone (`z_off = 0`) or strided `qkvz` (`z_off = 8192, z_stride = 12288`). |
| `norm_w` | 2 | read only | BF16 | `[D]` | RMSNorm scale weight. |
| `y_out` | 3 (BF16) | write only | BF16 | `[M, HV, D]` | Plain BF16 output (`NormGateUnifiedBf16Params` at slot 4). |
| `x_rot` | 3 (Rot) | write only | BF16 | `[M, HV * 128]` | FWHT256-rotated output, 16B aligned (`NormGateUnifiedRotParams` at slot 4). |
| `xq`, `xs` | 3, 4 (Quant) | write only | INT8, FP32 | `[M, HV * 128]`, `[HV / 2, M]` | FWHT256 + per-256 INT8 output (`NormGateUnifiedQuantParams` at slot 5). |

Params structs (`withFnConstParams`; `m_rows` is runtime, all model-fixed fields specialized as Metal function constants):
- `NormGateUnifiedBf16Params`: `{ m_rows, hv, head_dim, z_off, z_stride, eps_bits }`
- `NormGateUnifiedRotParams`: `{ m_rows, hv, z_off, z_stride, eps_bits }`
- `NormGateUnifiedQuantParams`: `{ m_rows, hv, z_off, z_stride, eps_bits, floor_s_bits }`

## Dispatch

| Variant | Dispatcher (`groups/gdn/src/gdn_unified.zig`) | Contract | Grid | TG | SMEM |
|---|---|---|---|---|---|
| BF16 | `encodeNormGateUnifiedBf16{,Fc,WithPso}` | `NORM_GATE_UNIFIED_BF16_CONTRACT` | `(ceilDiv(hv, 4), M, 1)` | `(32, 4, 1)` (4 SGs) | 0 B |
| Rot | `encodeNormGateUnifiedRot{,Fc,WithPso}` | `NORM_GATE_UNIFIED_ROT_CONTRACT` | `(hv / 2, M, 1)` | `(32, 1, 1)` (1 SG) | 0 B |
| Quant | `encodeNormGateUnifiedQuant{,Fc}` | `NORM_GATE_UNIFIED_QUANT_CONTRACT` | `(hv / 2, ceilDiv(M, 8 * rps), 1)` | `(256, 1, 1)` (8 SGs) | 0 B |

Quant auto-selects `rps = 1` for `M < 64` and `rps = 4` for `M >= 64`. Load-time FC prewarm helpers: `prewarmNormGateUnified{Bf16,Rot,Quant}Fc`.

## Exactness and limits

- Math mode: `mlx_safe`. Zero LLVM AIR stack allocas (`allocas = 0`), zero barriers.
- BF16 store matches Stock MLX 0.33.0 `Sigmoid<bfloat>` (`NaN -> 0x7FC0`) with BF16 boundary rounds on `y * inv_rms` and `norm_w * y_scaled`; uses 1-pass `vec<bfloat, 4>` for `head_dim == 128` (8B aligned) and a general fallback for other `head_dim > 0`.
- Rot/Quant modes require `TNX_GDN_DV == 128`, `TNX_GDN_FWHT_BLOCK == 256`, even `hv` in `2..128` (guarantees `col_off + 8 <= 16384` for `tnx_sign_mask8_lut`), `z_off % 4 == 0`, and `z_stride % 4 == 0`. Quant preserves NaN/Inf via `absmax8_bits<true>` + `qs_simd_absmax_f32` + `qs_floor_scale_f32` (`floor_s` must be positive normal FP32).
- Metal 4.0 only.

## Tests

- Host: `groups/gdn/src/gdn_unified.zig` (`gdn/unified_norm_gate: ...`) and `tools/turbonax_air_check.zig`.
- GPU: `tests/gpu_gdn_unified_parity_gate.zig` (`zig build gpu-gdn-unified-parity`) and live mutants in `tests/gpu_qwen4_staging_ports_gate.zig`.
