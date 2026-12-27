# `DenseInt8NarrowRfCore` (`groups/dense_int8/kernels/dense_int8_narrow_rf_core.qkh.hpp`)

## Purpose

Composable Apple Metal 4.0 INT8xINT8 row-factor (RF) narrow NAX GEMM core porting
`src/w8a8/hint8_nax_narrow.metal` (`NARROW_OP in {1, 3}`, `IS_BLOCK == 0`) for Inkling 2 Mini's
served small-M trunk, LM-head, and DFlash2 routes (`M = 1..64`, `K % 256 == 0`).

## Architecture & Hooks

- **Core:** `qs_cores::DenseInt8NarrowRfCore`
  - `BM == 16`: splits `K / 32` across `NSG` simdgroups via `execution_simdgroup` `matmul2d(16, BN, 32, multiply_accumulate)`, reduces `int32_t` partials in `(NSG - 1) * 16 * BN * 4` bytes of threadgroup SRAM, then applies `(float(acc) * xs[m]) * ws[n]`.
  - `BM == 32 | 64`: runs `execution_simdgroups<NSG>` `matmul2d(BM, BN, dynamic_extent, multiply)` with `0` threadgroup SRAM and full-tile cooperative-tensor `dT.store(dS)` (scalar fallback on partial tiles).
- **Loaders (`.in`):** `DenseNarrowRfLoaderImpl<BM, BN, NSG, MULTI3>`
  - Single-input: `BN=64, NSG=4` (`BM=16, 32, 64`), `BN=32, NSG=2` (`BM=16, 32, 64`), `BN=128` (`BM=16/32 NSG=2`, `BM=64 NSG=4`).
  - Multi-3 (`MULTI3=true`): `BN=64, NSG=4` (`BM=16, 32, 64`) reading `(xq0, xs0)` for `n0 < n0_end`, `(xq1, xs1)` for `n0_end <= n0 < n1_end`, and `(xq2, xs2)` for `n0 >= n1_end`.
- **Stores (`.store`):** `DenseNarrowRfBf16Store`, `DenseNarrowRfF16Store`, `DenseNarrowRfF32Store`.

## Numerics

| Step | Operands | Computed in | Rounded to | Stored as |
|---|---|---|---|---|
| INT8xINT8 MMA | `xq` (i8), `wq` (i8) | exact `int32_t` | none | `ct_c` (`int32_t`) |
| `BM=16` SG reduction | `ct_c` (`int32_t`) | exact `int32_t` | none | `ct_c` (`int32_t`) |
| Scale apply | `float(ct_c)`, `xs` (f32), `ws` (f32) | `f32` `(float(c) * xs) * ws` | `OutT` (`bf16`/`f16`/`f32`) | `y` (`OutT`) |

## Verification

- Host tests: `zig build test` (`turbonax-dense-int8-test`, `turbonax-air-check`).
- GPU 0-ULP parity, mutants, and paired speed gate: `zig build gpu-narrow-rf-parity` and `zig build gpu-narrow-rf-gate`.
