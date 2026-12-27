# nax_int8_f5a_moe_core

This file holds two HINT8 MoE cores that keep the v1 `src/w8a8/hint8_moe.metal` layouts. `Hint8MoeV1CoopCore` (mode 3) is a tiled INT8 by INT8 grouped GEMM on matrix units (`matmul2d`, `BM = 64`, `BN = 128`, `NSG = 8`) over a tile list, with per-256-block activation and weight scales, and BF16 output. `Hint8MoeV1GemvCore` (mode 4) is a gather GEMV: one simdgroup per output column and one threadgroup row per (token, expert) pair, over pre-rotated FP32 activations. The file also holds the four loader markers. It is separate from `nax_int8_moe_core.qkh.hpp` so that the served MoE shaders do not change.

## Graph

Both graphs come from `makeMapGraph` in `groups/nax_int8/src/f5a_graphs.zig`. Example, `nax_int8_f5a_moe_coop_map_bf16`:

```mermaid
flowchart LR
  subgraph G["graph nax_int8_f5a_moe_coop_map_bf16"]
    src["xq INT8, xs FP32, w INT8, ws FP32,<br/>tiles U32, tcount U32, rmap U32"]
    in1["in slot<br/>Hint8MoeV1CoopMappedLoader"]
    c1["Hint8MoeV1CoopCore<br/>MAP = true, param xs_rows"]
    st1["store slot<br/>H8GemvExtStoreBf16"]
    out1["y BF16 [rows, N]"]
    src --> in1 --> c1 --> st1 --> out1
  end
```

The other graph is `nax_int8_f5a_moe_gemv_bf16`: `Hint8MoeV1GemvCore` with `Hint8MoeV1GemvLoader` and `H8GemvExtStoreBf16`, inputs `x_rot`, `w`, `ws`, `inds`, output `y`. `MOE_COOP_TABLE` has only the mapped entry. `Hint8MoeV1CoopDirectLoader` (`MAP = false`) is in the header, but no graph uses it, and `validateMoeCoopDims` refuses `mapped == false`.

## Inputs and outputs

| Core | Buffer | Type | Shape | Notes |
|---|---|---|---|---|
| Coop | `xq` | INT8 | `[rows, K]` | Row `rmap[r]` is the activation of grouped row `r`. 16-byte aligned. |
| Coop | `xs` | FP32 | `[K / 256, xs_rows]` | Activation scale of block `g`, row `x`, at `xs[g * xs_rows + x]`. 4-byte aligned. |
| Coop | `w` | INT8 | `[E, N, K]` | 16-byte aligned. |
| Coop | `ws` | FP32 | `[E, N, K / 256]` | 4-byte aligned. |
| Coop | `tiles` | U32 | `[>= max_tiles, 4]` | Per tile: `row_start`, expert, `tile_rows` (1 to 64), unused. 16-byte aligned. |
| Coop | `tcount` | U32 | `[>= 1]` | Number of live tiles; tiles at or past `tcount[0]` return. |
| Coop | `rmap` | U32 | `[>= rows of y]` | Grouped row to `xq` / `xs` row. |
| Coop | `y` | BF16 | `[rows, N]` | Grouped rows `row_start + r`. 8-byte aligned. |
| GEMV | `x_rot` | FP32 | `[x_rows, K]` | `x_rows >= ceil(total_pairs / topk)` in stage 1, else `>= total_pairs`. 16-byte aligned. |
| GEMV | `w`, `ws` | INT8, FP32 | `[E, N, K]`, `[E, N, K / 256]` | `w` 16-byte, `ws` 4-byte aligned. |
| GEMV | `inds` | U32 | `[>= total_pairs]` | Expert of each pair. |
| GEMV | `y` | BF16 | `[total_pairs, N]` | |

Params: the coop graph has `F5aXsRowsParams { xs_rows }` (`PARAM_XSROWS`); the GEMV graph has none. Specs: `MoeCoopSpec { fg, mapped, n, k, max_tiles, xs_rows }` and `MoeGemvSpec { total_pairs, n, k, topk, is_stage1 }`.

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | A marker with `is_direct_tensor`, `uses_tgp_staging`, a host `apply`; for the coop core also `kMap` | `makeMoeCoopEntry` and `MOE_GEMV_TABLE` in `groups/nax_int8/src/f5a_graphs.zig` |
| `store` | A marker with `typedef OutT` (`bfloat`) | Same file |

Slot contracts come from `makeSlots`: row-segment granularity, tile `{ m = 1, n = 256, k = 256 }`.

## Dispatch

- Coop: grid `(N / 128, max_tiles, 1)`, threadgroup `(256, 1, 1)`, 32768 bytes threadgroup memory (`smem_bytes()` with `kMap`). Function constants 200 `N`, 201 `K` (`moeCoopFnConstants`). The memory holds two A buffers of `64 * 128` bytes, the scale staging `(64 + 128) * (K / 256) * 4` bytes, and later reuses the start for the padded `ot[32][132]` FP32 output buffer; `moeCoopSmemNeeded` checks the larger of the two against 32768.
- GEMV: grid `(ceil(N / 8), total_pairs, 1)`, threadgroup `(256, 1, 1)`, 0 bytes threadgroup memory. Function constants 200 `N`, 201 `K`, 203 `K_TOP` (`topk` in stage 1, else 1), 204 stage-1 flag (`moeGemvFnConstants`). FC 202 is not used.
- Zig dispatchers in `groups/nax_int8/src/f5a_dispatch.zig`: `encodeMoeCoop`, `encodeMoeCoopWithPso` (`MOE_COOP_CONTRACT`), `encodeMoeGemv`, `encodeMoeGemvWithPso` (`MOE_GEMV_CONTRACT`). `fc_pipeline.bindChecked` checks the function constants, SIMD width 32 and `max_tg_threads >= 256`.
- Chips: Metal 4.0. The coop core uses `mpp::tensor_ops::matmul2d` with `execution_simdgroups<8>` on INT8 operands; the weight operand is a device `metal::tensor`, the activation operand is staged in threadgroup memory.

## Callers

No caller outside tests in turbonax main 9bf0231f or qwen4 e7d3741f.

Tests in turbonax, `tests/gpu_f5a_gemv_moe_gate.zig`:
- Parity: `:298` (`encodeMoeCoop`), `:345` (`encodeMoeGemv`).
- Mutants: `:806`, `:819` (`encodeMoeCoop`, `encodeMoeCoopWithPso`), `:841`, `:856` (`encodeMoeGemv`, `encodeMoeGemvWithPso`).
- Speed gate: `:1112` (`encodeMoeCoop`), `:1157` (`encodeMoeGemv`).

## Exactness

- Math mode: `mlx_safe` (unlisted graph; `resolveGraphMathMode` default).
- Coop: for each 256-block `g` the matrix units give the exact INT32 dot into a cooperative tensor. With `MAP` the block is two slices of `AK = 128`: the first uses `mode::multiply`, the second `mode::multiply_accumulate`. Then `fold_coop_tile` folds `acc[i] = fma(float(cT[i]), xs_t[row][g] * ws_t[col][g], acc[i])`, the scale product first in FP32, in ascending block order.
- Coop: if the cooperative tensor holds more than `CAP = 32` elements per thread (`hover`), the held elements with index below `CAP` are stored as qNaN (`0x7fc00000`).
- Coop store: two passes of 32 rows through `ot[32][132]`; each thread converts 16 values with `OutT(...)` (BF16 round to nearest even) and writes four `vec<OutT, 4>`.
- GEMV: half simdgroup `h` (lanes 0 to 15 or 16 to 31) takes 256-block `2 * step + h`. Each lane adds 16 products `float(w) * x` in FP32 and folds `acc = fma(dot_val, ws[g], acc)`. `simd_sum` adds the 32 lanes; lane 0 writes `OutT(total)`.
- The header states that both cores match v1 modes 3 and 4. The parity test compares bit for bit against v1 `src/w8a8/hint8_moe.metal`.

## Tests

- `gpu-f5a-parity: 1. hint8_moe modes 3 & 4 (all 3 graphs)` in `tests/gpu_f5a_gemv_moe_gate.zig`: it runs the 2 MoE graphs. Coop at `E = 3, N = 128, K = 512` with one full and one partial tile (64 + 45 rows); GEMV at `N = 20` (column tail) for stage 1 and stage 2.
- `gpu-f5a-parity: 4. FnConstants.none fail-closed & 7 real compiled kernel-code mutants`: mutant 1 negates the coop scale product, mutant 2 negates the GEMV `dot_val`.
- `gpu-f5a-abba: standard -Dmicrobench paired speed gate (13 served/model rows)`: rows `02_moe_coop_map_s2_k512_n2048_bf16`, `03_moe_gemv_s1_k2048_n1024_bf16`, `04_moe_gemv_s2_k512_n2048_bf16`.
- `refusal-parity: family 5a nax_int8 GEMV & MoE (17 shipped graphs) boundary grid` in `tests/f5a_gemv_moe_refusal_test.zig`. `f5a-served-plan: public encode matches every #182 served speed row (shape + env)` in the same file checks that the contract refuses `mapped = false`.
- AIR lint in `tools/turbonax_air_check.zig`: `nax_int8_f5a_moe_coop_map_bf16` has a budget of one `[32 x float]` stack array (`acc[CAP]`); `nax_int8_f5a_moe_gemv_bf16` has a budget of none. The lint fails only above the budget.

## Limits

- Coop: `fg == 256`, `mapped == true`, `K >= 256` and `K % 256 == 0`, `K / 256 <= 21` (the scale staging must fit), `N >= 128` and `N % 128 == 0`, `max_tiles` 1 to 65535, `xs_rows >= 1`.
- Coop: the kernel does not check the device data: the expert id in `tiles`, `tile_rows` in 1 to 64, and `rmap` values below `xs_rows` and the row count of `xq`.
- GEMV: `K >= 512` and `K % 512 == 0`, `N >= 1` with `ceil(N / 8) <= 65535`, `total_pairs` 1 to 65535, `topk >= 1` in stage 1. Expert ids in `inds` are not checked.
- BF16 output only.
- Metal only.
