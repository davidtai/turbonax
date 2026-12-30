# nax_bf16_row_exact_qmv_core

`RowExactAffineQmvCore` is an MLX affine Q8-G64 and Q6-G64 mat-vec for `M = 1..16` rows: `y [M, N] = x_in [M, K] @ dequant(W)^T`. For every row it produces the same bits as single-row MLX `qmv_fast`, but it shares weight reads across `ROWS` rows per threadgroup. It has narrow column tiles (`RPS` 1, 2 or 4 columns per simdgroup) and a grouped form that runs 4 projections with the same input in one launch (`Group4`). The loader hook carries the format and tile through `RowExactQmvTraits<BITS, ROWS, RPS, IS_GROUP4, VEC_BODY>`; the store hook carries the output type. The math is adapted from MLX `quantized.h` (`load_vector`, `qdot`, `qmv_fast_impl`).

## Graph

The 33 graphs come from `makeSingleGraph` and `makeGroup4Graph` in `groups/nax_bf16/src/row_exact_qmv_graphs.zig`. Each is a `MapCore` graph with slots `in` and `store`. Example, `nax_bf16_row_exact_q8_g64_r1_rps1_bf16`:

```mermaid
flowchart LR
  subgraph G["graph nax_bf16_row_exact_q8_g64_r1_rps1_bf16"]
    in["in slot<br/>RowExactQ8G64R1Rps1Loader<br/>(node re_q8_g64_r1_rps1)"]
    core["MapCore kind<br/>RowExactAffineQmvCore"]
    st["store slot<br/>RowExactStoreBf16"]
    in --> core --> st
  end
  x["x_in bf16 [M, K]"] --> in
  sb["scales, biases bf16 [N, K/64]"] --> in
  wq["w_q u32 [N, K/4]"] --> core
  st --> y["y_out bf16 [M, N]"]
```

The other graphs:

- Single Q8-G64, BF16 out: `nax_bf16_row_exact_q8_g64_r1_rps1_bf16`, `nax_bf16_row_exact_q8_g64_r1_rps4_bf16` (verbatim `mlx-serve` 4-row-per-simdgroup exact path), `nax_bf16_row_exact_q8_g64_r2_rps2_bf16`, `nax_bf16_row_exact_q8_g64_r{4,5,6,7,8}_rps2_bf16` (`RowExactQ8G64R1Rps4Loader`, etc.).
- Group4 Q8-G64, `RowExactGroup4StoreBf16`: `nax_bf16_row_exact_group4_q8_g64_r1_rps2_bf16`, `nax_bf16_row_exact_group4_q8_g64_r1_rps4_bf16`, `_r2_rps4_bf16`, `_r4_rps4_m4_bf16`, `_r4_rps4_bf16`, `_r{5,6,7,8}_rps2_bf16`. The `in` node binds `x_in`, `s0..s3`, `b0..b3`; the core binds `w0..w3`; the store binds `y0..y3`.
- Single Q6-G64: `nax_bf16_row_exact_q6_g64_r{1,2,3,4}_rps4_bf16` and `_r{5,6,7,8}_rps2_bf16` with `RowExactStoreBf16`, and the same rows and tiles ending in `_f32` with `RowExactStoreBf16AsF32` (`RowExactQ6G64R1Rps4Loader` to `RowExactQ6G64R4Rps4Loader`, `RowExactQ6G64R5Rps2Loader` to `RowExactQ6G64R8Rps2Loader`).

## Inputs and outputs

| Form | Buffer | Type | Shape | Notes |
|---|---|---|---|---|
| single | `x_in` | bfloat16 | `[M, K]` | Byte offset multiple of 16. |
| single | `w_q` | uint32 | `[N, K * bits / 32]` | Q8: `K / 4`, offset multiple of 8. Q6: `3K / 16`, offset multiple of 4. |
| single | `scales`, `biases` | bfloat16 | `[N, K / 64]` | Offset multiple of 2. |
| single | `y_out` | bfloat16, or float32 for Q6 | `[M, N]` | Offset multiple of 8 (bf16) or 16 (f32). The f32 store writes `float(bfloat(v))`. |
| group4 | `x_in` | bfloat16 | `[M, K]` | Shared by the 4 projections. Offset multiple of 16. |
| group4 | `w0..w3` | uint32 | `[n_p, K / 4]` | Offset multiple of 8. |
| group4 | `s0..s3`, `b0..b3` | bfloat16 | `[n_p, K / 64]` | Offset multiple of 2. |
| group4 | `y0..y3` | bfloat16 | `[M, n_p]` | Offset multiple of 8. |

Params: `RowExactSingleParams { m_dim, n_dim, k_dim }` and `RowExactGroup4Params { m_dim, k_dim, n0_dim, n1_dim, n2_dim, n3_dim }`. The single Q8 graphs mark `n_dim` and `k_dim` as Metal function constants (`SINGLE_Q8_FN_CONSTS`). The group4 `r1_rps2` and `r1_rps4` graphs mark `k_dim` and `n0_dim` to `n3_dim` (`GROUP4_M1_FN_CONSTS`). All other graphs keep runtime params. `m_dim` is never a function constant; `buildQ8G64FnConstants` and `buildGroup4M1FnConstants` check this at compile time.

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `in` | A member `typedef RowExactQmvTraits<BITS, ROWS, RPS, IS_GROUP4, VEC_BODY> Traits` (`BITS` 6 or 8, `ROWS` 1 to 8, `RPS` 1, 2 or 4, `ROWS * RPS <= 16`) | `makeSingleLoader`, `makeGroup4Loader` and the `node_*` loaders in `groups/nax_bf16/src/row_exact_qmv_graphs.zig` |
| `store` | `is_f32_out`, `is_group4`, `out_t`, `store(b, proj_idx, idx, v)`, `store1`, `store2`, `store4` | `node_store_bf16`, `node_store_bf16_as_f32`, `node_group4_store_bf16` in the same file |

The slot contracts come from `makeSlots(out_vt)` (one tile, `{1, 8, 256}`). `VEC_BODY` picks the body. `false` uses `run_tile_direct`: byte loads, and one `StoreT::store` per element with the projection index. `true` uses `run_tile`: `uint4` activation loads, `uint2` (Q8) or `uint16_t` (Q6) weight loads, and `store2` or `store4` when the whole row segment fits. The direct body is used by `RowExactQ6G64R1Rps4Loader`, `RowExactQ6G64R2Rps4Loader`, `RowExactGroup4Q8G64R1Rps2Loader`, `RowExactGroup4Q8G64R2Rps4Loader` and `RowExactGroup4Q8G64R4Rps4M4Loader`. Two groups of loaders have their own body: `RowExactQ8G64R1Rps4Loader` and `RowExactGroup4Q8G64R1Rps4Loader` use `run_tile_msv_rps4_q8`, and every loader with 5 to 8 rows uses `run_tile_wide_rows`. The others use the vector body.

## Dispatch

- Grid: `(1, ceil(M / ROWS), ceil(N / (2 * RPS)))` for standard single graphs and `(1, ceil(N / 8), 1)` for `r1_rps4`; `(1, ceil(M / ROWS), sum over p of ceil(n_p / (2 * RPS)))` for standard group4 and `(1, sum over p of ceil(n_p / 8), 1)` for group4 `r1_rps4`. Threadgroup: `(32, 2, 1)`, 2 simdgroups. Threadgroup memory: 0 bytes. The header comment, the graphs and the dispatcher agree.
- Each simdgroup owns `RPS` output columns starting at `out_row = tile * 2 * RPS + simd_gid * RPS`. Each lane reads 8 values per 256-value block; lanes `8g` to `8g + 7` share scale group `g` (`kScaleStep = 8`). In group4, grid z (or grid y for `r1_rps4`) indexes the tiles of projection 0, then 1, 2 and 3.
- Zig dispatchers in `groups/nax_bf16/src/row_exact_qmv_dispatch.zig`:
  - `encodeQ8G64` (runtime params) and `encodeQ8G64Fc` (needs a pipeline from `prewarmQ8G64Fc`): `M = 1` routes through the single-owner `q8SingleM1Rps(n_dim, k_dim)` selector (`r1_rps4` for M5 Ultra-gated joined GDN input `12352x2048` `-5.1%` and joined QSA `q/k/v/idx` `9856x2048` `-7.0%`; output projections `2048x4096` tested `+6.6%..+8.5%` slower so they and unmeasured shapes stay on `r1_rps1`); `M = 2` gives `r2_rps2`, `M >= 3` follows `kernelRowsForM(.{ .q8_single = N }, M)`: at 9 to 15 rows a matrix with 2048 columns or more runs a kernel of 5 to 8 rows, a smaller one keeps the kernel of 4 rows.
  - `encodeQ6G64`: BF16 or F32 output; `M = 1..16` follows `kernelRowsForM(.q6_single, M)`.
  - `encodeGroup4Q8G64` and `encodeGroup4Q8G64Fc` (the FC form needs `prewarmGroup4Q8G64M1Fc` only at `M = 1`): `M = 1` routes through the single-owner `q8Group4M1Rps(k_dim, n0..n3)` selector (`r1_rps4` for M5 Ultra-gated GDN input `[8192,4096,32,32]x2048` `-3.9%` and QSA `q/k/v/idx` `[8192,512,512,640]x2048` `-4.6%`; unmeasured shapes stay on `r1_rps2`); `M = 2` gives `r2_rps4`, `M` 3 or 4 gives `r4_rps4_m4`, `M >= 5` follows `kernelRowsForM(.q8_group4, M)`.
  - `allServedBundles`, `buildQ8G64FnConstants`, `buildGroup4M1FnConstants`. `groups/nax_bf16/src/root.zig` exports `prewarmQ8G64Fc`, `encodeQ8G64Fc`, `prewarmGroup4Q8G64M1Fc`, `encodeGroup4Q8G64Fc`.
  - Every path refuses a pipeline with `max_tg_threads < 64` (`OccupancyFloorViolated`).

## Callers

- turbonax production: none. `groups/nax_bf16/src/root.zig:108` adds the bundles to `allServedBundles`.
- qwen4 production:
  - `src/shared/fc_dispatch.zig:66` (`encodeQ8G64`) calls `encodeQ8G64` at `:73` or `encodeQ8G64Fc` at `:74`, and on `PipelineNotPrepared` calls `prewarmQ8G64Fc` at `:81` and retries at `:82`. `src/shared/fc_dispatch.zig:88` (`encodeGroup4Q8G64`) does the same at `:98`, `:100`, `:109`, `:110`.
  - Callers of those wrappers: `src/routes/forward_dataflow.zig:929`, `:958` (`encodeOq4eGdnDecodeBlock`), `:1017` (`encodeOq4eFullAttnPrep`), `:1073` (`encodeOq4eFullAttnDenseSdpaAndOProj`), `:6499`, `:7278`, `:8115` (`encodeForwardStepIntoEncoder`); `src/shared/drafter_mtp.zig:1615`, `:1762`, `:1817`, `:1993`.
  - Direct calls: `src/routes/forward_dataflow.zig:1085` (`encodeQ6G64`, `encodeOq4eLmHeadDecode`), `:6170`, `:6177` (`encodeQ8G64`), `:6458` (`encodeGroup4Q8G64`).
  - Prewarm at model load: `src/metal_executor.zig:568` (`prewarmQ8G64Fc`) and `:569` (`prewarmGroup4Q8G64M1Fc`).
- turbonax tests: `tests/gpu_oq4e_gdn_attn_lm_gate.zig`, `tests/gpu_oq4e_verify_parity_gate.zig` and `tests/gpu_fn_const_parity.zig` (see Tests).
- qwen4 tests: `tests/gpu_fc_prewarm_test.zig:1026` to `:1059`.

## Exactness

- Math mode: `mlx_safe`. These graphs set no `unserved_math_mode` and no served TSV row names them, so the generator default applies.
- Activations (`load_x8`): Q8 converts 8 values to F32 and adds them into `sum` one by one. Q6 divides values 1, 2, 3 of each group of 4 by 64, 16 and 4, and adds `a0 + a1 + a2 + a3` into `sum`, as MLX `load_vector` does for 6 bits.
- Weights: Q8 bytes are used as `float` (`decode_w8`). Q6 uses masked, unshifted bit fields (`decode_w6`, for example `w[0] & 0xc0`), and `wdot6` multiplies the matching activations by 256 where needed.
- Per 256-value block: `a += scale * wdot + sum * bias`, with the products of `wdot8` or `wdot6` added in a fixed order. After the K loop, `simd_sum` reduces the 32 lanes.
- Store: `static_cast<bfloat>(v)`, or `float(static_cast<bfloat>(v))` for the F32 form.
- The header claims bit-identical output to single-row affine `qmv_fast` for every row in `1..16`. Both bodies keep the same per-lane order, so the choice of graph does not change the bits.

## Tests

- `row_exact_qmv: fail-closed byte_offset alignment validation` in `groups/nax_bf16/src/row_exact_qmv_dispatch.zig`.
- In `tests/gpu_oq4e_gdn_attn_lm_gate.zig`: `gpu-oq4e-gdn-attn-lm-parity: GDN recurrent block 0-ULP vs oMLX's step with mlx-serve's decay gate on MLX 0.33.0 (1..16 rows)`, `gpu-oq4e-gdn-attn-lm-parity: full attention dense block 0-ULP vs stock MLX 0.33.0 (Plan 1 & Plan 2, 1..16 rows)`, `gpu-oq4e-gdn-attn-lm-parity: LM head Q6-G64 0-ULP vs stock MLX 0.33.0 (BF16 & direct F32, 1..16 rows)`, `gpu-oq4e-gdn-attn-lm-parity: RowExact scalar-tail (n_out % RPS != 0) 0-ULP vs exact CPU & stock MLX M=1`, `gpu-oq4e-gdn-attn-lm-parity: negative OpContract guards fail closed`, and the speed gate `gpu-oq4e-gdn-attn-lm-gate: standard micro-speed gate across 1..16 rows`.
- `gpu-oq4e-verify-parity: Q8-G64 & Q6-G64 RowExact 0-ULP M=1..16 (RED on affine_matmul M=8)` in `tests/gpu_oq4e_verify_parity_gate.zig`: every row count from 2 to 16 against `M = 1`, for `encodeQ8G64` at `N = 2048` and `N = 512`, `encodeQ6G64` with BF16 and F32 output, and `encodeGroup4Q8G64`.
- `gpu-fn-const-parity: comptime contract for specialized vs runtime-kept graphs (Tier 1 + Tier 2)` and `gpu-fn-const-parity: live Metal 0-ULP parity, fail-closed refusal, and zero request compile (Tier 1 + Tier 2)` in `tests/gpu_fn_const_parity.zig` (Rank 3a: single Q8 at `M = 1` and 8, and, after a prewarm of `Q8G64_KERNEL_ROWS`, `M = 1..16` at `N = 2048` and `N = 512` without a new pipeline; Rank 3b: group4 at `M = 1`).
- The all-shader AIR lint in `tools/turbonax_air_check.zig` compiles all 33 shaders with the default budget of 0 stack allocas.

## Limits

- `1 <= M <= 16`, `K >= 256`, `K % 256 == 0`, group size 64 only.
- Q8 for the single and group4 forms; Q6 for the single form only. F32 output only for Q6.
- The alignment rules in the table above are enforced by the contract (`InvalidShape`).
- `prewarmQ8G64Fc` and `prewarmGroup4Q8G64M1Fc` refuse a non-Metal device with `UnsupportedOperation` (`groups/nax_bf16/src/row_exact_qmv_dispatch.zig:334`, `:802`). They refuse a zero dimension, or a `k_dim` that is not a multiple of 256, with `UnsupportedShape`. `prewarmQ8G64Fc` also refuses `m_rows` of 0 or above 16. `encodeQ8G64Fc` and `encodeGroup4Q8G64Fc` (at `M = 1`) return `PipelineNotPrepared` without a prewarm; they do not fall back.
- Metal only.
