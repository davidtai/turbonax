# gdn_rot_and_ab_core

`GdnRotAndAbCore` is the fused GDN decode/verify prologue. In one launch it rotates each row of `x` `[M, 2048]` by a SplitMix64 sign flip and a 256-point Walsh-Hadamard transform, and computes the joined `a`/`b` projections `x @ w_ab` `[M, 2048] x [2048, 64]` to `[1, M, 32]` each. It is the KGDAG replacement for `tnx_gdn_rot_and_ab` (`EPI_MODE == 5`). The same file holds `GdnRotAbBf16Loader` and `GdnRotAbBf16Store`, the two hooks that fill its slots.

## Graph

This is the graph `gdn_rot_and_ab_2048_32_bf16` in `GRAPHS` in `groups/gdn/src/graphs.zig` (`graph_gdn_rot_and_ab_2048_32_bf16`).

```mermaid
flowchart LR
  subgraph G["graph gdn_rot_and_ab_2048_32_bf16"]
    x["x<br/>BF16 [M, 2048]"]
    w["w_ab<br/>BF16 [2048, 64]"]
    in["in slot<br/>GdnRotAbBf16Loader"]
    core["GdnRotAndAbCore<br/>MapCore, tile M=1, N=2048, K=2048"]
    st["store slot<br/>GdnRotAbBf16Store"]
    xr["x_rot<br/>BF16 [M, 2048]"]
    ao["a_out<br/>BF16 [1, M, 32]"]
    bo["b_out<br/>BF16 [1, M, 32]"]
    x --> in
    w --> in
    in --> core --> st
    st --> xr
    st --> ao
    st --> bo
  end
```

The core reads no buffer directly. `GdnRotAbBf16Loader` (node `gdn_rot_ab_bf16_loader`, `source_loader`) fills `in` and provides `loadX8` and `wAbColPtr`. `GdnRotAbBf16Store` (node `gdn_rot_ab_bf16_store`, `hook_epilogue`) fills `store` and writes `x_rot`, `a_out` and `b_out`. The map core declares one extra scalar operand, `m_rows` (`RotAndAbParams`), which the core does not read: `(void)p;`.

The launch splits work by block index `x`: `tg_x == 0` runs the rotation branch, and `tg_x >= 1` runs the `a`/`b` GEMV branch, 16 columns per threadgroup.

## Inputs and outputs

| Buffer | Slot | Role | Type | Shape | Layout |
|---|---|---|---|---|---|
| `x` | 0 | read only | BF16 | `[M, 2048]` | Row-contiguous. |
| `w_ab` | 1 | read only | BF16 | `[2048, 64]` | Row-contiguous, column-major view: column `c` is `w_ab[k * 64 + c]`. It is the joined `a`/`b` weights, `a` in columns 0..31 and `b` in columns 32..63. |
| `x_rot` | 2 | write only | BF16 | `[M, 2048]` | Row-contiguous, non-aliasing. |
| `a_out` | 3 | write only | BF16 | `[1, M, 32]` | Row-contiguous, non-aliasing. |
| `b_out` | 4 | write only | BF16 | `[1, M, 32]` | Row-contiguous, non-aliasing. |
| Params | 5 | inline | `RotAndAbParams` | one `u32`, `m_rows` | Not read by the core. |

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | A source loader of BF16 with `kK`, `kHv`, `loadX8` and `wAbColPtr` | `node_gdn_rot_ab_bf16_loader` in `groups/gdn/src/graphs.zig`; `GdnRotAbBf16Loader` in `gdn_rot_and_ab_core.qkh.hpp` |
| `store` | A store hook with `storeRot8` and `storeAb` | `node_gdn_rot_ab_bf16_store` in `groups/gdn/src/graphs.zig`; `GdnRotAbBf16Store` in `gdn_rot_and_ab_core.qkh.hpp` |

`makeMapSlots` accepts only `row_segment` granularity, tile `{1, 2048, 2048}`, BF16 to FP32 and back to BF16, width ratio 1:1, and no transform.

## Dispatch

| Item | Value |
|---|---|
| Grid | `(1 + (2 * HV) / 16, M, 1)` = `(5, M, 1)` threadgroups. |
| Threadgroup | `(256, 1, 1)` = 256 threads; 8 simdgroups. |
| Threadgroup memory | `ROT_AND_AB_SMEM_BYTES` = 5120 bytes: `K * sizeof(bfloat)` for `x_tg`, then `8 * 2 * 16 * 4` bytes for `red_ab`. |
| Template arguments | None. Build-time defines `TNX_GDN_ROT_K`, `TNX_GDN_HV`, `TNX_GDN_FWHT_BLOCK`, `TNX_GDN_ROT_SMEM_BYTES`; the source also needs `qs_kernel.h` and `SIGN_LUT_HEADER` (`tnx_sign_mask8`). |
| Chips | Metal 4.0 only. |
| Zig dispatcher | `encodeRotAndAb` in `groups/gdn/src/rot_and_ab.zig`, with contract `ROT_AND_AB_CONTRACT`. |

In the rotation branch (`tg_x == 0`), each simdgroup takes one 256-element block (32 lanes x 8 floats) per pass `c`. In the GEMV branch, each threadgroup loads `x` into `x_tg`, then the 8 simdgroups x 2 half-warps split `K` into 16 slots of `K_CHUNK = K / 16 = 128` rows; each lane computes one column (`col = lane & 15`) over its slot, writing `red_ab[slot_k * 16 + col]`; simdgroup 0's first 16 lanes then add the 16 partial sums per column in order `g = 0..15`. The dispatcher checks SIMD width 32 and at least 256 threads per threadgroup. Caller issues `enc.memoryBarrierBuffers()` around the call.

## Exactness

- Rotation: `tnx_sign_mask8(k_local)` gives eight sign bits per 8-element block. Three local radix-2 butterfly stages run in registers, then five `simd_shuffle_xor` stages (`lb = 1, 2, 4, 8, 16`), then every output is multiplied by `0.0625f`, then each is converted to BF16 with `bfloat(v)` in `storeRot8`. The comment names this `TNX_FWHT256`.
- GEMV: weights are BF16, accumulators are FP32, and the inner loop uses `metal::fma` in steps of 4 over `K_CHUNK = 128` elements per half-simdgroup; the 16 partial sums are added as `sum += red_ab[g * 16 + col]` with no fusion; `storeAb` stores `bfloat(sum)` to `a_out` if `gcol < 32`, else `b_out`.
- The header states exact 0-ULP equivalence with verbatim `src/qwen4/epilogue.metal` (`EPI_MODE == 5`, `K=2048, HV=32, ROT_T=bfloat16`).
- Math mode: `mlx_safe` (served table entry for `tnx_gdn_rot_and_ab`; `resolveGraphMathMode` defaults to `mlx_safe` for unlisted graphs).

## Tests

- `gdn/rot_and_ab: comptime ABI slots and fail-closed contract` in `groups/gdn/src/rot_and_ab.zig`: slot indices, `m_rows`, refusal of `K = 1024`.
- `host: generated served-dispatch table invariants and coverage accounting` in `tests/gpu_served_dispatch_gate.zig` through `runGdnHostContractTests` in `tests/gpu_gdn_gate.zig`.
- `gpu-gdn-parity: ...` and `gpu-gdn-abba: ...` in `tests/gpu_served_dispatch_gate.zig`; body `verifyRotAndAbRow` in `tests/gpu_gdn_gate.zig` (0-ULP against verbatim v1, f64 oracle, GPU mutant).
- Zero-overhead AIR proof 16, `gdn_rot_and_ab_2048_32_bf16`, in `tools/turbonax_air_check.zig`; covered by the all-shader AIR lint.

## Limits

- Fixed `K = 2048`, `HV = 32` in the served domain. The `static_assert`s in the file allow `K` in 256..4096 (multiple of 256) and `HV >= 8` (multiple of 8), but the graph, contract and server only accept `K = 2048, HV = 32`.
- Contract refuses `M = 0` and `M > 512`, `w_ab` other than `[2048, 64]`, `x_rot` other than `[M, 2048]`, `a_out`/`b_out` other than `[1, M, 32]`, and aliasing.
- Each threadgroup row handles one row of `x`; the contract caps `M` at 512 (`MAX_M_ROWS`, `groups/gdn/src/rot_and_ab.zig:54`).
- Metal only; a non-Metal device returns `error.UnsupportedOperation`.
