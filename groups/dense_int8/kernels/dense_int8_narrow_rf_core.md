# `DenseInt8NarrowRfCore` (`groups/dense_int8/kernels/dense_int8_narrow_rf_core.qkh.hpp`)

## Purpose

Composable Apple Metal 4.0 INT8xINT8 row-factor (RF) narrow NAX GEMM core porting
`src/w8a8/hint8_nax_narrow.metal` (`NARROW_OP == 1`, `IS_BLOCK == 0`) for the 2 forms
Inkling 2 Mini launches in its served config (`16x64_sg4_bf16` and `32x64_sg4_bf16`,
`M = 1..32`, `N % 64 == 0`, `K % 256 == 0`, `bf16` output).

## Dataflow

```mermaid
flowchart LR
    in["xq I8 [M, K], wq I8 [N, K]<br/>xs F32 [M], ws F32 [N]"] --> L["DenseNarrowRf{16x64,32x64}Sg4Loader"]
    L --> C["DenseInt8NarrowRfCore<br/>NAX matmul2d (i8 x i8 -> i32)<br/>BM=16: 4-SG K-split + SMEM reduce<br/>BM=32: coop 4-SG, 0 B SMEM<br/>scales (float(c) * xs) * ws -> BF16"]
    C --> S["DenseNarrowRfBf16Store (y_ptr binding)"]
    S --> out["y BF16 [M, N]"]
```

## Architecture & Hooks

- **Core:** `qs_cores::DenseInt8NarrowRfCore`
  - `BM == 16`: splits `K / 32` across 4 simdgroups via `execution_simdgroup` `matmul2d(16, 64, 32, multiply_accumulate)`, reduces `int32_t` partials in `3 * 16 * 64 * 4` bytes of threadgroup SRAM, then applies `(float(acc) * xs[m]) * ws[n]`.
  - `BM == 32`: runs `execution_simdgroups<4>` `matmul2d(32, 64, dynamic_extent, multiply)` with `0` threadgroup SRAM and full-tile cooperative-tensor `dT.store(dS)` (scalar fallback on partial tiles).
- **Loaders (`.in`):** `DenseNarrowRf16x64Sg4Loader` (`BM=16, BN=64, NSG=4`) and `DenseNarrowRf32x64Sg4Loader` (`BM=32, BN=64, NSG=4`).
- **Store (`.store`):** `DenseNarrowRfBf16Store`.

## Numerics

| Step | Operands | Computed in | Rounded to | Stored as |
|---|---|---|---|---|
| INT8xINT8 MMA | `xq` (i8), `wq` (i8) | exact `int32_t` | none | `ct_c` (`int32_t`) |
| `BM=16` SG reduction | `ct_c` (`int32_t`) | exact `int32_t` | none | `ct_c` (`int32_t`) |
| Scale apply | `float(ct_c)`, `xs` (f32), `ws` (f32) | `f32` `(float(c) * xs) * ws` | `bf16` | `y` (`bf16`) |

## Verification

- Host tests: `zig build test` (`turbonax-dense-int8-test`, `turbonax-air-check`).
- GPU 0-ULP parity, mutants, and paired speed gate: `zig build gpu-narrow-rf-parity` and `zig build gpu-narrow-rf-gate`.
