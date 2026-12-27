# `DenseInt8FoldExtCore` (`groups/dense_int8/kernels/dense_int8_fold_ext_core.qkh.hpp`)

Extended Apple Metal 4.0 B256F (`WROW=0, FB=256`) NAX block-fold core covering all 18 live-caller `src/kernels/gemm.metal` MODE 2 graphs (`32x32/32x64/64x32/64x64_sg4`, `64x128/128x64_sg8`, `256x64_sg8`, `bf16` / `f32` / split-K `f32` / `FinalDn`).

## Composition

- Delegates the MMA and scale-fold loop directly to `DenseInt8FoldCore::run_fold_tile` (`groups/dense_int8/kernels/dense_int8_fold_core.qkh.hpp`) with `TgStagedFoldScaleSrc` and chunked `SG_B` scale staging (`<= 16` blocks per chunk).
- Uses inline signed 1D tile decode matching `src/kernels/gemm.metal` (`per_slice`/`ks`/`t` hoisted into the AGX constant program), integer-only `DenseInt8RfGemmCore::rf_imin` (`@air.min.s.i32`), and Metal function constants `100..104` (`k`, `n`, `swz`, `order2d`, `split`) from `dense_int8_rf_core.qkh.hpp`; zero-caller flags (`no_dead_tg`, `pipe`) are compile-time `false`.
- Standalone header: none of the 33 served `dense_int8` or 30 F4-A shaders include it.
