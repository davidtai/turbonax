# nax_int8_f5a_gemv_core

`Hint8F5aGemvCore` multiplies 1 to 16 rows of pre-rotated BF16 or FP32 activations by INT8 HINT8 weights with a row scale or block scales, and writes BF16 or FP32 output. It is the KGDAG port of three v1 `src/w8a8/hint8_gemv.metal` paths: STEP 2 (plain, `RPT=2` and `PAIR` lookahead), STEP 5 Multi3 (three activation inputs split by output row), and `GEMV_SMEM_X` (activations staged in threadgroup memory). The file also holds the eight loader markers of these graphs, three activation sources (`H8DeviceActSrc`, `H8SmemF32ActSrc`, `H8SmemBf16ActSrc`), and the block primitives (`accum_w4_block`, `reduce_lpr`, `store_rows`, `compute_rpt1_accum`, `compute_rpt2_accum`) that the decode cores in `nax_int8_f5a_decode_core.qkh.hpp` also call. The file is separate from `nax_int8_gemv_core.qkh.hpp` so that the served GEMV shaders do not change.

## Graph

All graphs come from `makeMapGraph` in `groups/nax_int8/src/f5a_graphs.zig`: one map core, a loader marker in `in` that carries all input buffers, and a store marker in `store`. Example, `nax_int8_f5a_gemv_s2_bf16_bf16_bm16`:

```mermaid
flowchart LR
  subgraph G["graph nax_int8_f5a_gemv_s2_bf16_bf16_bm16"]
    src["x_rot BF16 [M, K]<br/>wq INT8 [N, K]<br/>ws FP32 [N] or [K/h, N]"]
    in1["in slot<br/>H8GemvExtBf16Bm16Loader"]
    c1["Hint8F5aGemvCore<br/>run(b, p)"]
    st1["store slot<br/>H8GemvExtStoreBf16"]
    out1["y BF16 [M, N]"]
    src --> in1 --> c1 --> st1 --> out1
  end
```

The 12 graphs are `GEMV_STEP2_TABLE` (8: `nax_int8_f5a_gemv_s2_{bf16,f32}_{bf16,f32}_{bm1,bm16}`), `GEMV_SMEMX_TABLE` (2: `nax_int8_f5a_gemv_smemx_bf16_f32_{bm1,bm8}`) and `GEMV_MULTI3_TABLE` (2: `nax_int8_f5a_gemv_m3_bf16_bf16_{bm1,bm16}`). The core has two `run` entry points: `run(b, p)` for STEP 2 and Multi3, and `run(b, p, smem)` for `GEMV_SMEM_X`.

The loaders are made by `QS_DEF_H8_F5A_GEMV_LOADER` from `H8F5aGemvLoaderImpl<kXDt, kMaxM, kMulti3, kSmemX>`: `H8GemvExtBf16Bm1Loader`, `H8GemvExtBf16Bm16Loader`, `H8GemvExtF32Bm1Loader`, `H8GemvExtF32Bm16Loader`, `H8GemvM3Bf16Bm1Loader`, `H8GemvM3Bf16Bm16Loader`, `H8GemvSmemXBf16Bm1Loader`, `H8GemvSmemXBf16Bm8Loader`. They are markers: the core reads `kXDtCode`, `kMaxM`, `kMulti3` and `kSmemX` from them and reads the buffers through `Binding`. The stores are `H8GemvExtStoreBf16` and `H8GemvExtStoreF32` from `nax_int8_f5a_common.qkh.hpp`.

## Inputs and outputs

| Graph family | Buffer | Type | Shape | Notes |
|---|---|---|---|---|
| STEP 2, SMEM_X | `x_rot` | BF16 or FP32 (SMEM_X: BF16) | `[M, K]` | Pre-rotated by the caller. 16-byte aligned. |
| Multi3 | `x0`, `x1`, `x2` | BF16 | `[M, K]` each | Output row `n < n0` reads `x0`, `n < n01` reads `x1`, the rest read `x2`. 16-byte aligned. |
| all | `wq` | INT8 | `[N, K]` | Row-contiguous, 16-byte aligned. |
| all | `ws` | FP32 | `[N]` (row scale) or `[K / h, N]` (block scale) | 4-byte aligned. `h` is the HINT8 rotation size from `resolveHint8FormatDims`. |
| all | `y` | BF16 or FP32 (Multi3: BF16; SMEM_X: FP32) | `[M, N]` | Aligned to its element size. |

No params struct: every graph uses `PARAM_NONE`, and the shapes come in function constants. The specs are `GemvStep2Spec { nsg = 4, fast_mode = 0 }` and `GemvMulti3Spec { nsg = 4, n0, n01 }`.

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | A marker with `kXDtCode` (0 BF16, 1 FP32), `kMaxM` (1, 8 or 16), `kMulti3`, `kSmemX`, `is_direct_tensor`, `uses_tgp_staging`, and a host `apply` | `makeGemvStep2Entry`, `makeGemvSmemXEntry`, `makeGemvMulti3Entry` in `groups/nax_int8/src/f5a_graphs.zig` |
| `store` | A marker with `typedef OutT` (`bfloat` or `float`) | `gemvStoreSym` in the same file |

Slot contracts come from `makeSlots`: row-segment granularity, tile `{ m = 1, n = 256, k = 256 }`. `build.zig` passes every `.qkh.hpp` file under `groups/` to the generator.

## Dispatch

- STEP 2: grid `(ceil(N / BN), 1, 1)` with `BN = nsg * (32 / LPR) * RPT`, `LPR = B_BLK / 16`, `RPT = 2` for `fast_mode == 1` and 1 otherwise. Threadgroup `(nsg * 32, 1, 1)`, `nsg` in {2, 4, 8}. 0 bytes threadgroup memory.
- SMEM_X (`fast_mode == 3`, `M <= 8`): same grid with `RPT = 1`; threadgroup `(128, 1, 1)` (`nsg` must be 4). Threadgroup memory is `2 * kMaxM * 256 * 2` bytes: 1024 (`bm1`) or 8192 (`bm8`). For `M` 9 to 16 the dispatcher runs the plain STEP 2 graph instead (`eff_fast_mode = 0`), as v1 does.
- Multi3: grid `(ceil(N / (nsg * 32 / LPR)), 1, 1)`, threadgroup `(nsg * 32, 1, 1)`, `nsg` in {2, 4}. 0 bytes threadgroup memory.
- Function constants (`gemvS2FnConstants`, `gemvM3FnConstants`): 205 `N`, 206 `K`, 207 `M` (only for the multi-row graphs), 208 `B_BLK`, 209 row-scale flag, and for STEP 2 also 210 `nsg` and 211 fast mode, for Multi3 also 210 `nsg`, 212 `n0`, 213 `n01`. SMEM_X sets only 205 to 209 and uses a fixed `NSG = 4`.
- `B_BLK` comes from `rules.resolveRowBBlk(m, k, is_row)` in `groups/nax_int8/src/f5a_rules.zig`: the HINT8 rotation size `h` (64, 128 or 256), except 128 when the scale is per row, `M >= 4`, `h == 256` and `K % 128 == 0`.
- Zig dispatchers: `encodeGemvStep2` and `encodeGemvStep2WithPso` (STEP 2 and SMEM_X), `encodeGemvMulti3` and `encodeGemvMulti3WithPso`, in `groups/nax_int8/src/f5a_dispatch.zig`. `GEMV_S2_CONTRACT` and `GEMV_M3_CONTRACT` check shapes, dtypes and alignment. `fc_pipeline.bindChecked` checks the kernel id, the function constants, SIMD width 32 and `max_tg_threads >= nsg * 32`, then binds through `bindSpecializedPipeline`.
- Chips: Metal 4.0. SIMD dot products and `simd_shuffle_xor`, no matrix units.

## Callers

No caller outside tests in turbonax main 7ce97898 or qwen4 e7d3741f.

Tests in turbonax:
- `tests/gpu_f5a_gemv_moe_gate.zig:416`, `:453`, `:504`, `:538` (`encodeGemvStep2`) and `:595` (`encodeGemvMulti3`) in the parity test.
- `tests/gpu_f5a_gemv_moe_gate.zig:915`, `:932`, `:952`, `:967` (mutants, `encodeGemvStep2` and `encodeGemvStep2WithPso`).
- `tests/gpu_f5a_gemv_moe_gate.zig:1280` (`encodeGemvStep2`) and `:1323` (`encodeGemvMulti3`) in the speed gate.
- `tests/f5a_gemv_moe_refusal_test.zig` reads `nax_int8.f5a_dispatch` at line 57 for the refusal grid.

## Exactness

- Math mode: `mlx_safe` (unlisted graph; `resolveGraphMathMode` default).
- Each lane holds 16 K elements per block. `accum_w4_block` computes `d = dot(x0,w0) + dot(x1,w1) + dot(x2,w2) + dot(x3,w3)` in FP32. With block scales it folds `acc = fma(d, ws, acc)` in ascending block order. With a row scale it adds `acc + d` and `store_rows` multiplies by `ws[n]` once at the end.
- `reduce_lpr<LPR>` adds the `LPR` lanes of a row with `simd_shuffle_xor` at offsets 1, 2, ..., `LPR / 2`, after the whole K loop.
- `compute_rpt2_accum` runs two rows per lane group (`n_row0` and `n_row0 + 32 / LPR`) over the same activations. `compute_rpt1_accum` with `use_pair` loads two blocks ahead and accumulates them in the same order as the plain loop.
- `run_smemx_bblk` stages one block of `x_rot` per slot in a ping-pong `threadgroup bfloat` buffer. The values stay BF16, so the products equal the device-memory path.
- Output: `OutT(value)`; BF16 rounds to nearest even.
- The file header states that these paths are 0-ULP equal to v1 STEP 2 (`GEMV_RPT=2`, `GEMV_PAIR=1`, plain), STEP 5 Multi3 and `GEMV_SMEM_X`. The parity test compares bit for bit against v1 `src/w8a8/hint8_gemv.metal`.

## Tests

- `gpu-f5a-parity: 2. hint8_gemv STEP 2, SMEM_X, STEP 5 Multi3 (all 12 graphs)` in `tests/gpu_f5a_gemv_moe_gate.zig`: 0-ULP against v1 with sentinel outputs.
- `gpu-f5a-parity: 4. FnConstants.none fail-closed & 8 real compiled kernel-code mutants`: mutants 3 (`GEMV_S2`) and 4 (`GEMV_SMEMX`) negate the dot fold.
- `gpu-f5a-abba: standard -Dmicrobench paired speed gate (14 served/model rows)`: rows `05` to `08` (STEP 2 and SMEM_X) and `09_gemv_m3_m1_k2048_n6144_bf16_bf16` (Multi3) run this core.
- `refusal-parity: family 5a nax_int8 GEMV & MoE (20 caller-backed graphs) boundary grid` in `tests/f5a_gemv_moe_refusal_test.zig`.
- AIR lint in `tools/turbonax_air_check.zig`: the budgets allow at most two `[16 x float]` stack arrays for the four `nax_int8_f5a_gemv_s2_*_bm16` graphs, one `[8 x float]` for `nax_int8_f5a_gemv_smemx_bf16_f32_bm8` and one `[16 x float]` for `nax_int8_f5a_gemv_m3_bf16_bf16_bm16`; the `bm1` graphs may have none. The lint fails only above the budget.

## Limits

- `M` 1 to 16 (SMEM_X: 1 to 8). `N >= 1`. `K` 64 to 65536, a multiple of 64, with a valid HINT8 format (`h` in {64, 128, 256}).
- A row scale `ws [N]` is accepted for every `K`. A block scale `[K / h, N]` is refused when the format is row-only (`K == h`).
- STEP 2 `nsg` in {2, 4, 8}; `fast_mode` 0 to 3; SMEM_X needs `nsg == 4`. Multi3 `nsg` in {2, 4} and `n0 <= n01 <= N`.
- Multi3 is BF16 in and BF16 out only. SMEM_X is BF16 in and FP32 out only.
- Metal only.
