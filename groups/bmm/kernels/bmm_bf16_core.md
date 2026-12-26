# bmm_bf16_core

`BmmBf16Core` is the composable Metal 4.0 NAX batched BF16 GEMM core. It computes `y[b] = x[b] @ w[b]^T` (`.nk`) or `y[b] = x[b] @ w[b]` (`.kn`) across `B in [1, 1024]` independent batches in one launch (`grid.z = B`) over arbitrary strided views (64-bit batch stride, 32-bit inner strides), writing contiguous `[B, M, N]` (`.bmn`) or `[M, B * N]` (`.mbn`) in `bfloat16`, `float16`, or `float32`. It ports TurboNAX v1 `src/batched/bmm.metal` with identical `mpp::tensor_ops::matmul2d` schedules and reduction order.

## Graph

Built from the KGDAG in `groups/bmm/src/graphs.zig`. All 30 graphs share the single `BmmBf16Core` (`MapCore` kind with `in` and `store` slots) and swap the compile-time schedule/layout loader hook (`in` slot) and output dtype hook (`store` slot).

```mermaid
flowchart LR
  subgraph G["graph bmm_bf16_m0_128x128_sg16_kn_bf16"]
    ld["in slot<br/>BmmM0_128x128_Sg16_Kn<br/>(MODE, BM, BN, NSG, BK, WKN)"]
    core["MapCore kind<br/>BmmBf16Core<br/>(mpp::tensor_ops::matmul2d)"]
    st["store slot<br/>BmmStoreBf16 / F16 / F32"]
    ld --> core
    core --> st
  end
  xin["x_in bf16 (strided [B,M,K])"] --> ld
  win["w_in bf16 (strided [B,N,K] or [B,K,N])"] --> ld
  st --> yout["y_out bf16/f16/f32 ([B,M,N] or [M,B*N])"]
```

## Inputs and outputs

| Buffer | Type | Shape / Strides | Layout |
|---|---|---|---|
| `x_in` | `bfloat16` | Logical `[B, M, K]` | Arbitrary 64-bit batch stride `x_sb`, 32-bit row/col strides `x_sm`, `x_sk` (`0..2^31-1`). |
| `w_in` | `bfloat16` | Logical `[B, N, K]` (`.nk`) or `[B, K, N]` (`.kn`) | Arbitrary 64-bit batch stride `w_sb`, 32-bit inner strides `w_s1`, `w_s2` (`0..2^31-1`). |
| `y_out` | `bfloat16` / `float16` / `float32` | `[B, M, N]` (`.bmn`) or `[M, B * N]` (`.mbn`) | Contiguous via `y_sb` (64-bit) and `y_sr` (32-bit); must not alias `x_in` or `w_in`. |

`Params` is `BmmBf16Params` (12 bytes, 3 `u32` scalars): `m_dim`, `x_sb_{lo,hi}`. Model-fixed `n_dim`, `k_dim`, `x_sm`, `x_sk`, `w_sb_{lo,hi}`, `w_s1`, `w_s2`, `y_sr`, `swz`, `order_2d`, and `out_mbn` are bound via fail-closed Metal `[[function_constant(0..11)]]`s.

## Parts that can be swapped

| Slot | What a part must provide | Owner |
|---|---|---|
| `in` | Zero-size trait struct (`kMode`, `kBM`, `kBN`, `kNSG`, `kBK`, `kWkn`) | `groups/bmm/src/graphs.zig` (`BmmM0_{128x128_Sg16,256x128_Sg16,64x128_Sg4,128x128_Sg8}_{Nk,Kn}`, `BmmM1_64x128_Sg4_{Nk,Kn}`) |
| `store` | Zero-size trait struct with `using out_t = bfloat / half / float;` | `groups/bmm/src/graphs.zig` (`BmmStoreBf16`, `BmmStoreF16`, `BmmStoreF32`) |

## Dispatch

- Grid: `(ceil_tiles, 1, B)` threadgroups (`ceil_tiles` padded to whole swizzle groups, identical to v1 `lib.threadgroups(cfg, M, N)`), TG: `(NSG * 32, 1, 1)`.
- Threadgroup memory: 0 bytes. Private stack allocas: 0.
- Zig dispatch: `turbonax_bmm.encodeBmmBf16` (table-selected schedule matching v1 `tune.bmm_rows`) and `turbonax_bmm.encodeBmmWith` (explicit schedule) in `groups/bmm/src/dispatch.zig`.
- `allServedBundles()` exports all 30 AOT-precompiled bundles.

## Exactness

- Math mode: `mlx_safe`.
- FP32 accumulation inside `mpp::tensor_ops::matmul2d` (`mode::multiply` for Mode 0, `mode::multiply_accumulate` over `K / 64` steps for Mode 1), single cast to `T` via `TNX_FOR_HELD_V`, full-tile `dT.store` or edge-tile `TNX_FOR_HELD` guard.
- Bit-exact (`0 ULP`) against v1 `src/batched/bmm.metal` on all GLM-5.3 strided views (`attend_wk`, `w_v`, edge `N=200`, `M in {1, 300, 512, 4098}`, `.bmn`/`.mbn`, `bf16`/`f16`/`f32`).

## Tests

- Host OpContract boundary & refusal tests in `groups/bmm/src/dispatch.zig`.
- GPU v1-vs-v2 0-ULP parity, swapped-slot/dropped-row mutants, and A/B/B/A speed gate in `tests/gpu_pkg_b_qmm_bmm_gate.zig`.

## Limits

- `1 <= B <= 1024`, `M >= 1`, `N >= 1`, `64 <= K <= 65536` with `K % 64 == 0`.
- Inner strides `x_sm, x_sk, w_s1, w_s2` must fit in `0..2^31 - 1`; `B * M * N <= 2^31 - 1`; `y_out` must not alias `x_in` or `w_in`.
