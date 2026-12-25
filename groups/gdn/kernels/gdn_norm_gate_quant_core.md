# gdn_norm_gate_quant_core

`GdnNormGateQuantCore` is the fused GDN prefill epilogue. For each row `m` and each head `h`, it applies per-head RMSNorm(128), multiplies by `norm_w`, gates with `sigmoid(z)`, flips signs with a SplitMix64 mask, rotates with a 256-point Walsh-Hadamard transform, and quantizes blocks of 256 outputs to INT8 with one FP32 scale per block. It is the KGDAG replacement for `tnx_gdn_norm_gate_quant_prefill` (`EPI_MODE == 3`). The same file holds two loaders and one store hook.

## Graph

This is the graph `gdn_norm_gate_quant_prefill_rps4_bf16` in `GRAPHS` in `groups/gdn/src/graphs.zig`. `gdn_norm_gate_quant_prefill_rps1_bf16` has the same core and store and differs only in the loader (`RowsPerSg = 1` instead of 4).

```mermaid
flowchart LR
  subgraph G["graph gdn_norm_gate_quant_prefill_rps4_bf16"]
    y["y<br/>BF16 [1, M, 32, 128]"]
    z["z_buf<br/>BF16 [1, M, 12288], z at 8192"]
    nw["norm_w<br/>BF16 [128]"]
    in["in slot<br/>GdnNormGateQuantRps4Loader"]
    core["GdnNormGateQuantCore<br/>MapCore, ROWS_PER_SG=4, tile M=1, N=256, K=256"]
    st["store slot<br/>GdnB256fI8Store"]
    xq["xq<br/>INT8 [M, 4096]"]
    xs["xs<br/>F32 [16, M]"]
    y --> in
    z --> in
    nw --> in
    in --> core --> st
    st --> xq
    st --> xs
  end
```

The core reads no buffer directly. The `in` slot holds `GdnNormGateQuantRps4Loader` (node `gdn_ngq_rps4_loader`) or `GdnNormGateQuantRps1Loader` (node `gdn_ngq_rps1_loader`). Both wrap `GdnNormGateQuantLoader<RowsPerSg>` and provide `loadNormW` and `loadYZ`. The store slot holds `GdnB256fI8Store` (node `gdn_b256f_i8_store`), with `storeRow8` and `apply`. The map core declares the scalar operand `m_rows` (`NormGateQuantParams`), read by the core as `p.qs__op_m_rows`.

## Inputs and outputs

| Buffer | Slot | Role | Type | Shape | Layout |
|---|---|---|---|---|---|
| `y` | 0 | read only | BF16 | `[1, M, 32, 128]` | Row-contiguous. |
| `z_buf` | 1 | read only | BF16 | `[1, M, 12288]` or `[M, 12288]` | Row-contiguous. Under contract ranks 2 or 3. The gate `z` sits at column offset `Z_OFF = 8192`, head `h` at columns `8192 + h * 128 .. +128`. |
| `norm_w` | 2 | read only | BF16 | `[128]` | Row-contiguous. |
| `xq` | 3 | write only | INT8 | `[M, 4096]` | Row-contiguous. Row `m` holds head `h` at columns `h * 128 .. +128`. |
| `xs` | 4 | write only | FP32 | `[16, M]` | Row-contiguous. Block `blk` is row `blk`; `xs[blk * M + m]` is the scale for row `m`. |
| Params | 5 | inline | `NormGateQuantParams` | one `u32`, `m_rows` | Inline parameter buffer. |

Each head is 128 elements; a 256-block covers half a row of two adjacent heads (`h = blk * 2 + half_sg`).

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | A source loader with an `Impl` typedef, `kHv`, `kZOff`, `kZStride`, `kEpsBits`, `kRowsPerSg`, `loadNormW` and `loadYZ` | `node_gdn_ngq_rps1_loader` and `node_gdn_ngq_rps4_loader` in `groups/gdn/src/graphs.zig`; the hooks are in `gdn_norm_gate_quant_core.qkh.hpp` |
| `store` | A store hook with `storeRow8` and `apply` | `node_gdn_b256f_i8_store` in `groups/gdn/src/graphs.zig`; `GdnB256fI8Store` in `gdn_norm_gate_quant_core.qkh.hpp` |

`makeMapSlots` accepts only `row_segment` granularity, tile `{1, 256, 256}`, BF16 to FP32 and FP32 to INT8, width ratio 1:1, and no transform.

## Dispatch

| Item | Value |
|---|---|
| Grid | `(HV / 2, ceilDiv(M, 8 * ROWS_PER_SG), 1)` = `(16, ceilDiv(M, 32), 1)` for `rps4`, `(16, ceilDiv(M, 8), 1)` for `rps1`. |
| Threadgroup | `(256, 1, 1)` = 256 threads; 8 simdgroups. |
| Threadgroup memory | 0 bytes (`smem_bytes()` returns 0). No barrier. |
| Template arguments | None; `ROWS_PER_SG` is a compile-time constant in the loader's `Impl`. Build-time defines `TNX_GDN_HV`, `TNX_GDN_DV`, `TNX_GDN_Z_OFF`, `TNX_GDN_Z_STRIDE`, `TNX_GDN_EPS_BITS`, `TNX_GDN_FWHT_BLOCK`; needs `qs_kernel.h` and `SIGN_LUT_HEADER` (`tnx_sign_mask8`). |
| Chips | Metal 4.0 only. |
| Zig dispatcher | `encodeNormGateQuantPrefill` in `groups/gdn/src/norm_gate_quant.zig` with `NORM_GATE_QUANT_CONTRACT`; `rows_per_sg: ?RowsPerSg` picks `rps1`, `rps4`, or automatic (`rps4` for `M >= 64`, else `rps1`). |

Each simdgroup works on 8 rows spaced by 8 (`m_base = block_y * (8 * ROWS_PER_SG) + warp_id`, then `m += 8` per iteration), half a simdgroup per head. Lane `sub = lane & 15` holds 8 values at `d_base = sub * 8`. For `rps4`, the next row's `y` and `z` are loaded before the FWHT shuffles so the load overlaps the shuffles. The dispatcher checks SIMD width 32 and at least 256 threads per threadgroup.

## Exactness

- RMSNorm: `sum_sq` accumulates `metal::fma(yf, yf, sum_sq)` over the eight lane values in the order `yf0, yf4, yf1, yf5, yf2, yf6, yf3, yf7`, then adds `simd_shuffle_xor` with offsets 1, 2, 4, 8. `inv_rms = metal::fast::rsqrt(metal::fma(sum_sq, 0.0078125f, eps))`, where `eps` is `as_type<float>(TNX_GDN_EPS_BITS)` (`1e-6f`, bits `897988541`).
- Gate: `n = float(bfloat(yv * inv_rms)) * float(nwv)`; `g = metal::fast::divide(1, 1 + metal::fast::exp(-float(zv)))`; `prod = float(bfloat(n * g))`, then negated where `tnx_sign_mask8(k_blk)` bit `bit` is set.
- Rotation: three local butterfly stages, five `simd_shuffle_xor` stages (`lb = 1, 2, 4, 8, 16`), then each value multiplied by `0.0625f`.
- Quantize: `amax` is the `metal::fast::max` of `metal::fast::abs(v)` over the 8 lane values, then `metal::simd_max`. `sv = metal::fast::max(metal::precise::divide(amax, 127.0f), 1e-20f)`. `inv = metal::precise::divide(1.0f, sv)`. Each output is `char(metal::fast::clamp(metal::fast::rint(v * inv), -127.0f, 127.0f))`. `xq` is written as one `uint2` (8 bytes); `xs[blk * M + m] = sv` by lane 0.
- The header states exact 0-ULP equivalence with verbatim `src/qwen4/epilogue.metal` (`EPI_MODE == 3`, `HV=32, Z_OFF=8192, Z_STRIDE=12288, EPS_BITS=897988541, NGQ_FAST=0`).
- `GdnB256fI8Store::apply` is the context-based hook; it rounds halfway away from zero and clamps to [-127, 127], not the `rint` path used by `storeRow8`.
- Math mode: `mlx_safe` (served table rows for `tnx_gdn_norm_gate_quant_prefill`).

## Tests

- `gdn/norm_gate_quant: comptime ABI slots and fail-closed contract` in `groups/gdn/src/norm_gate_quant.zig`: slot indices for both graphs, auto-RPS pick at `M = 1279` and `M = 64`, refusal of explicit `rps1` at `M = 64`, acceptance of `rps1` at `M = 63`, refusal of wrong `z_buf` width.
- `host: generated served-dispatch table invariants and coverage accounting` in `tests/gpu_served_dispatch_gate.zig` via `runGdnHostContractTests` (`tests/gpu_gdn_gate.zig`).
- `gpu-gdn-parity: ...` and `gpu-gdn-abba: ...` in `tests/gpu_served_dispatch_gate.zig`; body `verifyNormGateQuantRow` in `tests/gpu_gdn_gate.zig`, covering both RPS rows, synthetic `M` in {1, 31, 33}, rank-2 `z_buf` and auto-RPS, against verbatim v1 and an f64 oracle with GPU mutants.
- Zero-overhead AIR proof 17, `gdn_norm_gate_quant_prefill_rps4_bf16`, in `tools/turbonax_air_check.zig` (the `rps1` graph is not a separate proof; the all-shader AIR lint covers its generated shader).

## Limits

- Fixed `HV = 32`, `DV = 128`, `Z_OFF = 8192`, `Z_STRIDE = 12288`, `FWHT_BLOCK = 256`; the `static_assert`s reject other values.
- `M >= 1`; explicit `rps1` is refused for `M > 63` (`RPS1_MAX_M`). The `z_buf` columns must be `12288` and `norm_w` must be `[128]`.
- No alignment check in the contract; the core uses `uint4` (16-byte) loads on `y`, `z_buf` and `norm_w` and `uint2` stores on `xq`, so callers need 16-byte-aligned buffers. `Z_OFF` and `Z_STRIDE` are multiples of 8 BF16 elements (16 bytes).
- `TNX_GDN_Z_OFF + HV * DV <= TNX_GDN_Z_STRIDE` is asserted, so the gate must fit in the joined row.
- Metal only; a non-Metal device returns `error.UnsupportedOperation`.
