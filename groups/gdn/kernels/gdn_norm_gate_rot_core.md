# gdn_norm_gate_rot_core

`GdnNormGateRotCore` is the fused GDN decode epilogue. For each row `m` and each head `h` it applies per-head RMSNorm(128), multiplies by `norm_w`, gates with `sigmoid(z)`, flips signs with a SplitMix64 mask, and rotates with a 256-point Walsh-Hadamard transform to `x_rot` `[M, 4096]` in BF16. It is the KGDAG replacement for `tnx_gdn_norm_gate_rot` (`EPI_MODE == 1`). The same file holds `GdnNormGateRotBf16Loader` and `GdnNormGateRotBf16Store`, the two hooks that fill its slots.

## Graph

This is the graph `gdn_norm_gate_rot_bf16` in `GRAPHS` in `groups/gdn/src/graphs.zig`. It is the only graph of this file.

```mermaid
flowchart LR
  subgraph G["graph gdn_norm_gate_rot_bf16"]
    y["y<br/>BF16 [M, 32, 128]"]
    z["z_buf<br/>BF16 [M, z_stride], z at z_off"]
    nw["norm_w<br/>BF16 [128]"]
    in["in slot<br/>GdnNormGateRotBf16Loader"]
    core["GdnNormGateRotCore<br/>MapCore, tile M=1, N=256, K=256"]
    st["store slot<br/>GdnNormGateRotBf16Store"]
    xr["x_rot<br/>BF16 [M, 4096]"]
    y --> in
    z --> in
    nw --> in
    in --> core --> st --> xr
  end
```

The core reads no buffer directly. `GdnNormGateRotBf16Loader` (node `gdn_ngr_bf16_loader`, `source_loader`) fills `in` with `loadInputs`. `GdnNormGateRotBf16Store` (node `gdn_ngr_bf16_store`, `hook_epilogue`) fills `store` with `storeRow8`. The map core declares four scalar operands (`NormGateRotParams`): `hv`, `z_off`, `z_stride`, `eps_bits`, all read by the core.

## Inputs and outputs

| Buffer | Slot | Role | Type | Shape | Layout |
|---|---|---|---|---|---|
| `y` | 0 | read only | BF16 | `[M, 32, 128]` or `[1, M, 32, 128]` | Row-contiguous, 8-byte aligned. |
| `z_buf` | 1 | read only | BF16 | `[M, z_stride]` or `[1, M, z_stride]` or `[M, 32, 128]` | Row-contiguous, 8-byte aligned. Served layouts: standalone `z` `(z_stride 4096, z_off 0)` or joined `qkvz` `(z_stride 12288, z_off 8192)`. |
| `norm_w` | 2 | read only | BF16 | `[128]` | Row-contiguous, 8-byte aligned. |
| `x_rot` | 3 | write only | BF16 | `[M, 4096]` | Row-contiguous, 8-byte aligned, non-aliasing. |
| Params | 4 | inline | `NormGateRotParams` | four `u32`: `hv`, `z_off`, `z_stride`, `eps_bits` | Inline parameter buffer. |

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | A source loader with `loadInputs` | `node_gdn_ngr_bf16_loader` in `groups/gdn/src/graphs.zig`; `GdnNormGateRotBf16Loader` in `gdn_norm_gate_rot_core.qkh.hpp` |
| `store` | A store hook with `storeRow8` | `node_gdn_ngr_bf16_store` in `groups/gdn/src/graphs.zig`; `GdnNormGateRotBf16Store` in `gdn_norm_gate_rot_core.qkh.hpp` |

`makeMapSlots` accepts only `row_segment` granularity, tile `{1, 256, 256}`, BF16 to FP32 and back to BF16, width ratio 1:1, and no transform.

## Dispatch

| Item | Value |
|---|---|
| Grid | `(HV / 2, M, 1)` = `(16, M, 1)` threadgroups. |
| Threadgroup | `(32, 1, 1)` = 32 threads; one simdgroup. |
| Threadgroup memory | 0 bytes (`smem_bytes()` returns 0). No barrier. |
| Template arguments | None. Build-time defines `TNX_GDN_DV`, `TNX_GDN_FWHT_BLOCK`; needs `qs_kernel.h` and `SIGN_LUT_HEADER` (`tnx_sign_mask8`). |
| Chips | Metal 4.0 only. |
| Zig dispatcher | `encodeNormGateRot` in `groups/gdn/src/norm_gate_rot.zig` with `NORM_GATE_ROT_CONTRACT`. |

Block index `x` is the head pair (`h = blk * 2 + lane >> 4`), block `y` is row `m`. Lane `sub = lane & 15` holds 8 elements at `d_base = sub * 8`; `k_blk = blk * 256 + lane * 8` is the output index in the row of 4096. The dispatcher checks SIMD width 32 and at least 32 threads per threadgroup.

## Exactness

- RMSNorm: `sum_sq` accumulates `metal::fma(yf * yf, sum_sq)` in the order `yf0, yf4, yf1, yf5, yf2, yf6, yf3, yf7`, then adds `simd_shuffle_xor` with offsets 1, 2, 4, 8. `inv_rms = metal::rsqrt(sum_sq / 128.0f + eps)`, where `eps = as_type<float>(p.qs__op_eps_bits)` (default `1e-6f`).
- Gate: `n = float(bfloat(yv * inv_rms)) * float(nwv)`; `g = 1.0f / (1.0f + metal::exp(-float(zv)))`; `prod = float(bfloat(n * g))`, then negated where `tnx_sign_mask8(k_blk)` bit `bit` is set.
- Rotation: three local butterfly stages, five `simd_shuffle_xor` stages (`lb = 1, 2, 4, 8, 16`), then every value multiplied by `as_type<float>(0x3D800000)` (`0.0625f`), then stored as `bfloat(v)` in `vec<bfloat, 4>` chunks.
- The header states exact 0-ULP equivalence with verbatim `src/qwen4/epilogue.metal` (`EPI_MODE == 1`, `YT=ZT=NT=ROT_T=bfloat16`).
- Math mode: `mlx_safe`. The graph has no served table entry of its own; `resolveGraphMathMode` defaults it to `mlx_safe`.

## Tests

- `gdn/norm_gate_rot: comptime ABI slots and fail-closed contract` in `groups/gdn/src/norm_gate_rot.zig`: slot indices, both served `z_layout`s at `M = 1` and `M = 12`, refusal of `M = 13`, wrong `HV`, non-served `(z_stride, z_off)`, misaligned `y`, and aliasing.
- `gpu-gdn-parity: ...` and `gpu-gdn-abba: ...` in `tests/gpu_served_dispatch_gate.zig`; body `runGdnPerRowVerification` in `tests/gpu_gdn_gate.zig` calls `verifyNormGateRot` for the decode norm-gate-rot row, compared against verbatim v1 with an f64 FWHT oracle (`fwht256F64`) and a GPU mutant (`dispatchNgrMutant`).
- The all-shader Metal 4.0 AIR lint in `tools/turbonax_air_check.zig` covers the generated shader. No named zero-overhead proof entry exists for `gdn_norm_gate_rot_bf16`.

## Limits

- `M` in 1 to 12 (`MIN_M`, `MAX_M`). `HV` must be 32 and `DV` 128.
- Only the two `SERVED_Z_LAYOUTS` `(4096, 0)` and `12288, 8192` are accepted; other `z_stride`/`z_off` pairs fail closed.
- Contract refuses non-finite or negative `eps`, buffers whose byte offsets are not 8-byte aligned, and any output aliasing an input.
- The `static_assert`s require `DV == 128`, `FWHT_BLOCK == 256`.
- Metal only; a non-Metal device returns `error.UnsupportedOperation`.
