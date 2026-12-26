# `DenseInt8RfGemmCore` (`groups/dense_int8/kernels/dense_int8_rf_core.qkh.hpp`)

Unified Apple Metal 4.0 row-factor (RF) INT8 and BF16 NAX GEMM core covering `src/kernels/gemm.metal` MODE 0 (whole-K `matmul2d`) and MODE 1 (`BK=64` slice loop), with compile-time Metal function constants (`k`, `n`, `swz`, `order2d`, `split`, `no_dead_tg`, `mode` at indices `100..105, 111`).

## Composition

- `DenseInt8RfGemmCore::emit_out<BM, BN, NSG, IS_INT8, kStoreKind, OutT, XsLoader, kCheckOver>`: single epilogue for split-K partials (`kStoreKind == 2`) and plain scaled INT8 / BF16 stores (`kStoreKind == 0`), parameterized on `XsLoader::read_xs(b, xs_seg, m)`.
- `DenseInt8RfGemmCore::run_whole_k<...>`: shared whole-K `matmul2d(BM, BN, dynamic_extent, multiply)` + `emit_out`, invoked by `DenseInt8RfGemmCore::run` (MODE 0) and reused by `DenseInt8NarrowCore` BM=32/64 RF.
- Kept in its own header so served `dense_int8` graphs on `main` do not include it and retain byte-identical LLVM AIR.

## Registered Caller-Backed Graphs (16)

- **INT8 RF (`bf16` + split-K `i32`, 13 graphs):** `32x128_sg4` (bf16, sp), `64x128_sg4` (bf16, sp), `64x128_sg8` (bf16), `128x64_sg8` (bf16, sp), `128x128_sg8` (bf16, sp), `256x64_sg8` (bf16), `256x128_sg16` (bf16, sp), `128x256_sg16` (bf16).
- **BF16 router (`f32` + split-K `f32`, 3 graphs):** `32x32_sg4` (sp), `64x128_sg4` (f32, sp).
