# gdn_norm_gate_quant_generic_core

`GdnNormGateQuantGenericCore` is the runtime-shape fused GDN norm-gate-quant epilogue. For each row `m` and head pair `blk` (`h = blk * 2 + (lane >> 4)`), it computes per-head RMSNorm(128), multiplies by `norm_w`, gates with `sigmoid(z)`, flips signs with `tnx_sign_mask8`, runs a 256-point radix-2 FWHT scaled by `0.0625f`, and writes symmetric INT8 block-256 codes `q_out [M, HV * 128]` and block-major scales `s_out [HV / 2, M]`. It covers arbitrary even `HV >= 2`, `M >= 1`, `z_off`, `z_stride >= z_off + HV * 128`, `eps`, and `floor_s`.

## Graph

Registered as `gdn_norm_gate_quant_generic_bf16` in `GRAPHS` in `groups/gdn/src/graphs.zig`.

```mermaid
flowchart LR
  subgraph G["graph gdn_norm_gate_quant_generic_bf16"]
    y["y_in BF16 [M, HV, 128]"]
    z["z_buf BF16 [M, z_stride]"]
    nw["norm_w BF16 [128]"]
    in["in slot<br/>GdnNormGateQuantGenericBf16Loader"]
    core["GdnNormGateQuantGenericCore<br/>MapCore, tile M=1, N=256, K=256"]
    st["store slot<br/>GdnNormGateQuantGenericI8Store"]
    q["q_out INT8 [M, HV * 128]"]
    s["s_out F32 [HV / 2, M]"]
    y --> in
    z --> in
    nw --> in
    in --> core --> st
    st --> q
    st --> s
  end
```

## Inputs and outputs

| Buffer | Slot | Role | Type | Shape | Layout |
|---|---|---|---|---|---|
| `y_in` | 0 | read only | BF16 | `[M, HV, 128]` or `[1, M, HV, 128]` | Row-contiguous, 8-byte aligned. |
| `z_buf` | 1 | read only | BF16 | `[M, z_stride]`, `[1, M, z_stride]`, or `[M, HV, 128]` | Row-contiguous, 8-byte aligned. |
| `norm_w` | 2 | read only | BF16 | `[128]` | Row-contiguous, 8-byte aligned. |
| `q_out` | 3 | write only | INT8 | `[M, HV * 128]` | Row-contiguous, 8-byte aligned, non-aliasing. |
| `s_out` | 4 | write only | F32 | `[HV / 2, M]` | Row-contiguous, block-major, non-aliasing. |
| Params | 5 | inline | `NormGateQuantGenericParams` | `hv`, `m_rows`, `z_stride`, `z_off`, `eps_bits` (`u32`), `floor_s` (`f32`) | Inline parameter buffer (24 bytes). |

## Dispatch

| Item | Value |
|---|---|
| Grid | `(HV / 2, ceilDiv(M, 4), 1)` threadgroups. |
| Threadgroup | `(128, 1, 1)` = 4 simdgroups, 1 `(blk, row)` per simdgroup. |
| Threadgroup memory | 0 bytes (`smem_bytes() == 0`). No barrier, 0 stack allocas. |
| Math mode | `mlx_safe`. |
| Zig dispatcher | `encodeNormGateQuant` in `groups/gdn/src/norm_gate_quant.zig` (`NORM_GATE_QUANT_GENERIC_CONTRACT`). |

## Exactness

Uses the same per-head RMSNorm, sigmoid gate, SplitMix64 sign flip, radix-2 FWHT-256, and B256F symmetric quantization math as `GdnNormGateQuantCore`, producing 0-ULP identical `(q_out, s_out)` at `HV = 32, z_off = 8192, z_stride = 12288, eps = 1e-6, floor_s = 1e-20`.

## Tests

- Host contract & comptime ABI test in `groups/gdn/src/norm_gate_quant.zig`.
- GPU 0-ULP parity vs `encodeNormGateQuantPrefill`, standalone `z` + custom `floor_s`, and compiled core-math mutant in `tests/gpu_qwen4_staging_ports_gate.zig`.
