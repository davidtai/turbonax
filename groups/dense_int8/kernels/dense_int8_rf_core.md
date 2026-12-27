# `DenseInt8RfGemmCore` (`groups/dense_int8/kernels/dense_int8_rf_core.qkh.hpp`)

Unified Apple Metal 4.0 row-factor (RF) INT8 and BF16 NAX GEMM core covering `src/kernels/gemm.metal` MODE 0 (whole-K `matmul2d`) and MODE 1 (`BK=64` slice loop), with compile-time Metal function constants (`k`, `n`, `swz`, `order2d`, `split`, `no_dead_tg`, `mode` at indices `100..105, 111`).

## Composition

- Shares `qs_di8_decode_tile_common` from `dense_int8_hooks.qkh.hpp` with `DenseInt8FoldCore`.
- `DenseInt8RfGemmCore::store_tile` and `DenseInt8RfGemmCore::emit_out`: single full-tile / edge-tile store and epilogue for split-K raw partials (`kStoreKind == 2`) and plain scaled INT8 (`bf16`, `f16`, `f32`) or BF16 (`f32`) outputs (`kStoreKind == 0`).
- Runtime dispatch (`groups/dense_int8/src/rf_dispatch.zig`) binds every specialized pipeline through `groups/common/fc_pipeline.zig` (`compileStaticFc`, `compileAndBind`, `bindChecked`), with `prewarmGemmMode01` and strict `encodeGemmMode01Fc`.

## Registered Caller-Backed Graphs (32)

- **INT8 RF unsplit (`bf16`, `f16`, `f32`, 24 graphs):** `32x128_sg4`, `64x128_sg4`, `64x128_sg8`, `128x64_sg8`, `128x128_sg8`, `256x64_sg8`, `256x128_sg16`, `128x256_sg16`.
- **INT8 RF split-K (`i32` partials, 5 graphs):** `32x128_sg4_sp`, `64x128_sg4_sp`, `128x64_sg8_sp`, `128x128_sg8_sp`, `256x128_sg16_sp`.
- **BF16 router (`f32` + split-K `f32`, 3 graphs):** `32x32_sg4_sp`, `64x128_sg4_f32`, `64x128_sg4_sp`.
