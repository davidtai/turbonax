# `DenseInt8RfGemmCore` (`groups/dense_int8/kernels/dense_int8_rf_core.qkh.hpp`)

Unified Apple Metal 4.0 row-factor (RF) INT8 and BF16 NAX GEMM core covering `src/kernels/gemm.metal` MODE 0 (whole-K `matmul2d`) and MODE 1 (`BK=64` slice loop), with compile-time Metal function constants (`k`, `n`, `swz`, `order2d`, `split`, `mode` at indices `100..104, 111`; `no_dead_tg` is dropped since no served engine or plugin sets it).

## Dataflow

```mermaid
flowchart LR
    in["A (I8 or BF16), B (I8 or BF16)<br/>+ optional xs/ws F32 scales<br/>FCs: k, n, swz, order2d, split, mode"] --> C["DenseInt8RfGemmCore<br/>MODE 0 whole-K or MODE 1 BK=64 loop<br/>NAX matmul2d (24 INT8 unsplit / 3 INT8 split-K / 3 BF16 router)"]
    C --> S1["Plain Store (kStoreKind=0)<br/>INT8 scaled (bf16/f16/f32) or unscaled BF16 router (f32)"]
    C --> S2["Split-K Store (kStoreKind=2)<br/>raw i32 or f32 partials"]
    S1 --> y1["y [M, N]"]
    S2 --> y2["partials [split, M, N]"]
```

## Composition

- `DenseInt8RfGemmCore::run`: inline signed 1D threadgroup-index decoder matching `src/kernels/gemm.metal` (`per_slice`/`ks`/`t` hoisted into the AGX constant program, no out-param helper overhead) with integer-only `rf_imin` (`metal::min` -> `@air.min.s.i32`), keeping `DenseInt8FoldCore` AIR unchanged.
- `DenseInt8RfGemmCore::store_tile` and `DenseInt8RfGemmCore::emit_out`: single full-tile / edge-tile store and epilogue for split-K raw partials (`kStoreKind == 2`, with compile-time power-of-2 `N` stride folding for `N = 128, 64, 32`) and plain scaled INT8 (`bf16`, `f16`, `f32`) or BF16 (`f32`) outputs (`kStoreKind == 0`).
- Runtime dispatch (`groups/dense_int8/src/rf_dispatch.zig`) derives device architecture from `dev.info.archName()` via `tune.machineKey` and binds every specialized pipeline through `groups/common/fc_pipeline.zig` (`compileStaticFc`, `compileAndBind`, `bindChecked`), with `prewarmGemmMode01` and strict `encodeGemmMode01Fc`.

## Registered Caller-Backed Graphs (30)

- **INT8 RF unsplit (`bf16`, `f16`, `f32`, 24 graphs):** `32x128_sg4`, `64x128_sg4`, `64x128_sg8`, `128x64_sg8`, `128x128_sg8`, `256x64_sg8`, `256x128_sg16`, `128x256_sg16`.
- **INT8 RF split-K (`i32` partials, 3 graphs):** `32x128_sg4_sp`, `64x128_sg4_sp`, `128x64_sg8_sp`.
- **BF16 router (`f32` + split-K `f32`, 3 graphs):** `32x32_sg4_sp` (`N = 128` fixed at compile time for its sole caller, omitting FC 101), `64x128_sg4_f32`, `64x128_sg4_sp`.
