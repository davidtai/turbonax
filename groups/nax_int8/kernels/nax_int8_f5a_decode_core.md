# nax_int8_f5a_decode_core

This file holds three decode GEMV cores, ported from v1 `src/w8a8/hint8_decode.metal`. `Hint8FusedRotGemvCore` (STEP 3) rotates BF16 activations with a sign flip and an FWHT of size `B_BLK` in threadgroup memory, then runs the HINT8 GEMV on the rotated values. `Hint8SwigluRotGemvCore` (STEP 11) computes SwiGLU of a joined gate/up row, rotates it with `Fwht256TransformHook`, and runs a `K = 512` HINT8 GEMV. `Hint8Q4G64AffineGemvCore` (STEP 18) multiplies BF16 activations by 4-bit affine weights with per-64 BF16 scales and biases. The file also holds the four loader markers of these graphs. STEP 3 and STEP 11 share `accum_w4_block`, `reduce_lpr` and `store_rows` with `Hint8F5aGemvCore` in `nax_int8_f5a_gemv_core.qkh.hpp`; STEP 18 has its own loop.

## Graph

All graphs come from `makeMapGraph` in `groups/nax_int8/src/f5a_graphs.zig`: one map core, a loader marker in `in` that carries all input buffers, and a store marker in `store`. Example, `nax_int8_f5a_s3_frot_bf16_bf16_bm16`:

```mermaid
flowchart LR
  subgraph G["graph nax_int8_f5a_s3_frot_bf16_bf16_bm16"]
    src["x BF16 [M, K]<br/>wq INT8 [N, K]<br/>ws FP32 [N] or [K/h, N]"]
    in1["in slot<br/>H8FusedRotBf16Bm16Loader"]
    c1["Hint8FusedRotGemvCore<br/>(sign + FWHT into xs_rot, then GEMV)"]
    st1["store slot<br/>H8GemvExtStoreBf16"]
    out1["y BF16 [M, N]"]
    src --> in1 --> c1 --> st1 --> out1
  end
```

The four graphs:

| Graph | Core | `in` loader | `store` |
|---|---|---|---|
| `nax_int8_f5a_s3_frot_bf16_bf16_bm1`, `_bm16` | `Hint8FusedRotGemvCore` | `H8FusedRotBf16Bm1Loader`, `H8FusedRotBf16Bm16Loader` | `H8GemvExtStoreBf16` |
| `nax_int8_f5a_s11_swiglu_bf16_bf16` | `Hint8SwigluRotGemvCore` | `H8SwigluRotBf16Loader` | `H8GemvExtStoreBf16` |
| `nax_int8_f5a_s18_q4aff_stg_bf16_bf16_bf16` | `Hint8Q4G64AffineGemvCore` | `H8Q4AffStgBfBfLoader` | `H8GemvExtStoreBf16` |

The loaders are markers. The STEP 3 loaders carry `kMaxM` (1 or 16); the cores read the buffers through `Binding`.

## Inputs and outputs

| Core | Buffer | Type | Shape | Notes |
|---|---|---|---|---|
| STEP 3 | `x` | BF16 | `[M, K]` | Not rotated. Read as scalars; 2-byte aligned. |
| STEP 3 | `wq`, `ws` | INT8, FP32 | `[N, K]`, `[N]` or `[K / h, N]` | `wq` 16-byte aligned. |
| STEP 11 | `x_gu` | BF16 | `[M, 1024]` | Gate in columns 0 to 511, up in 512 to 1023. 8-byte aligned. |
| STEP 11 | `wq`, `ws` | INT8, FP32 | `[N, 512]`, `[2, N]` | Two 256-blocks. |
| STEP 18 | `x_rot` | BF16 | `[M, K]` | Pre-rotated. 8-byte aligned. |
| STEP 18 | `w` | U32 | `[N, K / 8]` | Eight 4-bit values per word. 16-byte aligned. |
| STEP 18 | `scales`, `biases` | BF16 | `[N, K / 64]` | Per-64 affine scale and bias. |
| all | `y` | BF16 | `[M, N]` | Aligned to 2 bytes. |

No params struct: every graph uses `PARAM_NONE`. The specs are `FusedRotS3Spec {}` and `Q4AffineS18Spec {}`; STEP 11 takes no spec.

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | A marker with `is_direct_tensor`, `uses_tgp_staging`, a host `apply`, and `kMaxM` for STEP 3 | `makeS3Entry`, `SWIGLU_ROT_S11_TABLE`, `Q4_AFFINE_S18_TABLE` in `groups/nax_int8/src/f5a_graphs.zig` |
| `store` | A marker with `typedef OutT` (`bfloat`) | Same file |

Slot contracts come from `makeSlots`: row-segment granularity, tile `{ m = 1, n = 256, k = 256 }`.

## Dispatch

| Core | Grid | Threadgroup | Threadgroup memory | Function constants |
|---|---|---|---|---|
| STEP 3 | `(ceil(N / (4 * (32 / (h / 16)))), 1, 1)` | `(128, 1, 1)` | 1024 (`bm1`) or 16384 (`bm16`) bytes | 205 `N`, 206 `K`, 207 `M` (`bm16`), 208 `h`, 209 row-scale flag, 214 `1/sqrt(h)` as FP32 bits |
| STEP 11 | `(ceil(N / 8), 1, 1)` | `(128, 1, 1)` | 4096 bytes | 205 `N`, 207 `M` |
| STEP 18 | `(ceil(N / 16), 1, 1)` | `(128, 1, 1)` | 16384 bytes | 205 `N`, 206 `K`, 207 `M`, 215 `STAGE_X = 1`, 216 `SUM64_TG` |

- `h` is the HINT8 rotation size from `rules.resolveHint8FormatDims(K)`. `invSqrtF32Bits` gives 0.125, `f32(1 / sqrt(128))` or 0.0625.
- STEP 18 mode: `rules.resolveQ4G64Mode(m, k, xf.dtype == .float32)` in `groups/nax_int8/src/f5a_rules.zig` (the contract takes BF16 `x_rot` only, so the flag is false). Mode 0 (`M * K * 2 > 16384`) is refused. Mode 2 (`SUM64_TG = 1`) when `M * K * 2 + M * (K / 64) * 4 <= 16384`, else mode 1.
- Zig dispatchers in `groups/nax_int8/src/f5a_dispatch.zig`: `encodeFusedRotS3`, `encodeFusedRotS3WithPso`, `encodeSwigluRotS11`, `encodeSwigluRotS11WithPso`, `encodeQ4AffineS18`, `encodeQ4AffineS18WithPso`. The contracts are `FUSED_ROT_S3_CONTRACT`, `SWIGLU_ROT_S11_CONTRACT`, `Q4_AFFINE_S18_CONTRACT`. `fc_pipeline.bindChecked` checks the kernel id, the function constants, SIMD width 32 and `max_tg_threads >= 128`, then binds through `bindSpecializedPipeline`.
- Chips: Metal 4.0. SIMD shuffles and dot products, no matrix units.

## Callers

No caller outside tests in turbonax main 9bf0231f or qwen4 e7d3741f.

Tests in turbonax, `tests/gpu_f5a_gemv_moe_gate.zig`:
- Parity: `:666` (`encodeFusedRotS3`), `:704` (`encodeSwigluRotS11`), `:752` (`encodeQ4AffineS18`).
- Mutants: `:949`, `:965` (STEP 3), `:984`, `:997` (STEP 11), `:1019`, `:1035` (STEP 18).
- Speed gate: `:1290` (STEP 3), `:1327` (STEP 11), `:1368` (STEP 18).

## Exactness

- Math mode: `mlx_safe` (unlisted graph; `resolveGraphMathMode` default).
- STEP 3: row `m` is rotated by simdgroup `m % 4`. Lane `l` takes `RR = B_BLK / 32` consecutive values at `k0 = blk * B_BLK + l * RR`. It multiplies each by `tnx_splitmix_sign(k)` of its absolute column, runs `qs_fwht::butterfly_unscaled<RR, B_BLK>`, multiplies by `c` (FC 214) and stores FP32 to `xs_rot`. The GEMV then reads FP32 from threadgroup memory through `H8SmemF32ActSrc` and folds as `Hint8F5aGemvCore` does: `fma(d, ws, acc)` per block, or `acc + d` and one multiply by `ws[n]` for a row scale.
- STEP 11: `v = (g / (1 + exp(-g))) * u` in FP32, then `apply_sign_mask8<512>` and `fwht256_scaled` from `Fwht256TransformHook`. The rotated values are rounded to BF16 in threadgroup memory before the GEMV.
- STEP 18: weights are decoded to `half4` by `qs_q4_decode_word8` (mask `0x6400`, bias `1024.0h`). Activations are converted from BF16 to FP16 when staged. Each lane forms eight `half4` products in FP16, a plain `w0 * x0` followed by seven `fma`, and `d` adds the four components of the `half4` sum in FP32. With `SUM64_TG = 1` it folds `fma(d, ws, acc)` and, on even `lk`, adds `fma(x_sum64, wb, acc)` once per 64-group; `x_sum64` is an FP32 sum of the FP16 activations. With `SUM64_TG = 0` each lane adds its own 32-element FP16 sum: `fma(d, ws, fma(sx, wb, acc))`. The two modes do not give the same bits; the mode depends only on `M` and `K`, as in v1. The 8 lanes of a row reduce with `simd_shuffle_xor`.
- Output: `OutT(acc)`, BF16 round to nearest even.
- The header states that each core is a port of the named v1 STEP. The parity test compares bit for bit against v1 `src/w8a8/hint8_decode.metal`.

## Tests

- `gpu-f5a-parity: 3. hint8_decode STEP 3, 11, 18 (all 4 shipped graphs)` in `tests/gpu_f5a_gemv_moe_gate.zig`: 0-ULP against v1.
- `gpu-f5a-parity: 4. FnConstants.none fail-closed & 7 real compiled kernel-code mutants`: mutant 5 negates rotated lane 0 for STEP 3, mutant 6 negates the first SwiGLU value `v0` for STEP 11, and mutant 8 negates the dot FMA for STEP 18. There is no mutant 7.
- `gpu-f5a-abba: standard -Dmicrobench paired speed gate (13 served/model rows)`: rows `10_s3_frot_m1_k2048_n4096_bf16_bf16`, `11_s3_frot_m4_k2048_n4096_bf16_bf16`, `13_s11_swiglu_m1_k512_n2048_bf16`, `14_s18_q4aff_m1_k2048_n4096_stg_sum64_bf16`.
- `refusal-parity: family 5a nax_int8 GEMV & MoE (17 shipped graphs) boundary grid` in `tests/f5a_gemv_moe_refusal_test.zig`.
- AIR lint in `tools/turbonax_air_check.zig`: `nax_int8_f5a_s3_frot_bf16_bf16_bm16` and `nax_int8_f5a_s18_q4aff_stg_bf16_bf16_bf16` each have a budget of one `[16 x float]` stack array; the `bm1` graph and STEP 11 have a budget of none. The lint fails only above the budget.

## Limits

- STEP 3: `M` 1 to 16, `K` 64 to 65536 and a multiple of 64 with a valid HINT8 format, `M * h * 4` at most the graph's threadgroup memory.
- STEP 11: `M` 1 to 4, `x_gu` exactly 1024 columns and `wq` exactly 512. Only the first two simdgroups compute the rotation.
- STEP 18: `M` 1 to 16, `K` 256 to 65536 and a multiple of 256, `M * K <= 8192`, `scales` and `biases` of the same dtype (BF16). The core always reads activations from threadgroup memory; the dispatcher always sets `STAGE_X = 1`.
- BF16 input and BF16 output only for all three cores.
- Metal only.
