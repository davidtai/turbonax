# HINT8 Retrofit Weight Converters (`Hint8ConvertBlockCore` and `Hint8ConvertRowCore`)

## Purpose

Single-pass GPU converters from packed 4-bit or 8-bit model weights into HINT8 (`I8-H<H>-B<H>F` block-scaled or `I8-H<H>-RF` full-row-scaled, `H in {64, 128, 256}`) without materializing a dequantized copy in device memory. Replaces v1 `src/w8a8/hint8_convert_bank.metal` (3D MoE expert banks `[E, N, K]`) and `src/w8a8/hint8_convert_linear.metal` (2D linears `[N, K]`) with composable KGDAG map cores and swappable dequant loaders.

## Dataflow

```mermaid
flowchart LR
    in["Packed weights + scales (+ optional bias)<br/>NVFP4 / MXFP8 / Affine8-BF16 / Affine8-F16"] --> L["Convert{Nvfp4,Mxfp8,Affine8Bf16,Affine8F16}H{64,128,256}Loader<br/>dequant_and_sign"]
    L --> B["Hint8ConvertBlockCore<br/>FWHT-H + amax + I8 quant<br/>0 B SMEM, 0 barriers"]
    L --> R["Hint8ConvertRowCore<br/>FWHT-H + amax + I8 quant<br/>32 B SMEM, K up to 65536"]
    B --> SB["ConvertBlockStore"]
    R --> SR["ConvertRowStore"]
    SB --> ob["q I8 [rows, K], s F32 [K/H, rows]"]
    SR --> orow["q I8 [rows, K], s F32 [rows]"]
```

## Composition

- **Cores** (`groups/quant/kernels/hint8_convert_core.qkh.hpp`):
  - `Hint8ConvertBlockCore`: 2D grid `(nseg, ceil(n_rows / 8))`, 8 simdgroups per threadgroup (256 threads), 1 simdgroup per `(row, segment)`, 0 divisions, 0 barriers, 0 B threadgroup memory, coalesced `s[seg * n_rows + row]` stores. Handles `I8-H<H>-B<H>F` block-major scales `[K/H, N]` and single-segment `K == H` `I8-H<H>-RF` (`[N]` or `[E, N]`).
  - `Hint8ConvertRowCore`: 8 simdgroups per threadgroup (256 threads), `32 B` threadgroup memory (`sg_max[8]` only). Handles full-row `I8-H<H>-RF` for all `K > H` up to `65,536` with adaptive row packing (`K <= 512`: 8 rows/TG, 0 barriers; `512 < K <= 1024`: 4 rows/TG, 1 barrier; `1024 < K <= 2048`: 2 rows/TG, 1 barrier; `2048 < K <= 4096`: 1 row/TG, 1 barrier — all holding `<= 16` rotated floats per lane in scalar registers with zero `rot[]` SMEM; `K > 4096`: 1 row/TG, 2-pass streaming without SMEM bloat).
- **Swappable `.in` Dequant Loaders** (all scalar-SSA, 0 stack allocas, constant-LUT `tnx_sign_mask8` signs with SplitMix64 fallback for `k >= 16384`):
  - `ConvertNvfp4H{64,128,256}Loader`: `w [..., K/8] uint32` (8 e2m1 nibbles via `TNX_CONVERT_E2M1_LUT[16]`), `sc [..., K/16] uint8` (e4m3 scale per 16 weights).
  - `ConvertMxfp8H{64,128,256}Loader`: `w [..., K/4] uint32` (4 e4m3 bytes), `sc [..., K/32] uint8` (ue8m0 exponent per 32 weights).
  - `ConvertAffine8Bf16H{64,128,256}Loader`: `w [..., K/4] uint32` (4 uint8 codes), `sc [..., K/G] bfloat16`, optional `bi [..., K/G] bfloat16`, branchless `metal::mulhi(k0, g_mul)` group indexing.
  - `ConvertAffine8F16H{64,128,256}Loader`: `w [..., K/4] uint32` (4 uint8 codes), `sc [..., K/G] float16`, optional `bi [..., K/G] float16`, branchless `metal::mulhi(k0, g_mul)` group indexing.
- **Swappable `.store` Hooks**:
  - `ConvertBlockStore`: coalesced `uint2`/`uint`/`ushort` writes to `q [rows, K] int8` and block-major `s [K/H, rows] float32`.
  - `ConvertRowStore`: coalesced `uint2`/`uint`/`ushort` writes to `q [rows, K] int8` and per-row `s [rows] float32`.

## ABI & Parameters

- `ConvertParams` (derived via `HostParamsType`): `{ n_rows: u32, k_dim: u32, g_mul: u32, n_groups: u32, has_bias: u32 }`.
- Metal attribute profile: `.minimal` (`QS_METAL_MIN_ATTRS`).
- Math mode: `.mlx_safe` (exact IEEE-754 rounding without fast-math reassociation).

## Numerical Contract

- **0-ULP bit-exact** against `tests/ref/retrofit.zig` + `w8a8_block_f64.quantize` and verbatim v1 `hint8_convert_bank.metal` & `hint8_convert_linear.metal`:
  - `e2m1` LUT preserves `-0.0f` for code `8`.
  - `e4m3` and `ue8m0` (with `e = 0 -> 2^-127 = 0x00400000`) match `retrofit.zig`.
  - Affine-8 scales are restricted to 16-bit (`bfloat16` / `float16`); `float32` scales are refused fail-closed by `op_contract`.
  - Scale quantization uses `sv = max(precise::divide(amax, 127.0f), 1e-20f)`, `inv = precise::divide(1.0f, sv)`, `char(int(clamp(rint(v * inv), -127.0f, 127.0f)))`.
- **NaN and Inf stay in the scale.** The rotation spreads a NaN over its whole block, so inside a block a float max of `|v|` keeps it. Between the blocks of a row, and for the floor, the max runs on the bits of `|v|` (`qs_nonfinite.h`), where a NaN is larger than every number. For finite weights the result has the same bits as the float max.
- **AIR Budget:** 0 stack allocas, 0 unintended outlines, 0 warnings across all 24 graphs.

## Verification

- Host contract, ABI slot, `computeGroupDivMul` exhaustive division proof, and refusal tests in `groups/quant/src/hint8_convert.zig`.
- GPU 0-ULP parity (vs `retrofit.zig` + `w8a8_block_f64` AND verbatim v1 `.metal`), guarded sentinels, core-math GPU mutants, and paired A/B/B/A speed gate in `tests/gpu_hint8_convert_gate.zig`.
