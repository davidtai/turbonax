# `DenseInt8NarrowRfCore` (`groups/dense_int8/kernels/dense_int8_narrow_rf_core.qkh.hpp`)

## Purpose

Composable Apple Metal 4.0 INT8xINT8 row-factor (RF) narrow NAX GEMM core porting
`src/w8a8/hint8_nax_narrow.metal` (`NARROW_OP == 1`, `IS_BLOCK == 0`) for the 2 forms
Inkling 2 Mini launches in its served config (`16x64_sg4_bf16` and `32x64_sg4_bf16`,
`M = 1..32`, `N % 64 == 0`, `K % 256 == 0`, `bf16` output).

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
