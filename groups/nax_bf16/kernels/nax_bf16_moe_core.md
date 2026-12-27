# nax_bf16_moe_core

`NaxBf16MoeCore` is a Metal 4.0 matrix-unit (`matmul2d`) grouped GEMM for MoE. The assignments are grouped by expert in CSR form: `expert_offsets [E + 1]` and `token_indices [TA]`. Each threadgroup takes one expert, one 32-row tile of that expert's sorted rows, and 64 output columns. It gathers the rows `x_in[token_indices[row]]` into threadgroup memory and multiplies them by the expert's weight rows. The weights are BF16 read directly from device memory, or MLX affine Q4 G64 dequantized into threadgroup memory. The store slot either writes grouped BF16 rows (`NaxBf16StoreBf16`) or adds the route-weighted result into token rows with deterministic integer atomics in Q31.22 fixed point (`DET_I32=2`, `NaxBf16MoeDetI32ScatterStore`). The file also holds the two hooks of the scatter store: `NaxBf16MoeDetI32OvfFlags` and `NaxBf16MoeDetI32ScatterStore`.

## Graph

All four graphs come from `makeNaxBf16MoeGraph` in `groups/nax_bf16/src/oq4e_graphs.zig`: a `MatmulCore` with `act`, `weight` and `store` slots and no `k_fold`. Example, `nax_bf16_moe_q4_g64_scatter_det_i32`:

```mermaid
flowchart LR
  subgraph G["graph nax_bf16_moe_q4_g64_scatter_det_i32"]
    src_a["x_in, expert_offsets, token_indices"]
    src_w["w_q, w_scales, w_biases"]
    act["act slot<br/>NaxBf16ActLoader"]
    wt["weight slot<br/>MlxAffineQ4G64WeightLoader"]
    c1["NaxBf16MoeCore"]
    st["store slot<br/>NaxBf16MoeDetI32OvfFlags<br/>(epilogue NaxBf16MoeDetI32ScatterStore)"]
    out1["y_acc, y_hi, y_ovf, y_row_ovf"]
    sc["scatter_indices, route_weights"]
    src_a --> act --> c1
    src_w --> wt --> c1
    c1 --> st --> out1
    sc --> st
  end
```

`nax_bf16_moe_nt_bf16` uses `Bf16DenseWeightLoader` (`w_in`) and `NaxBf16StoreBf16` (`y_out`). `nax_bf16_moe_nt_scatter_det_i32` uses `Bf16DenseWeightLoader` and the scatter chain. `nax_bf16_moe_q4_g64_bf16` uses `MlxAffineQ4G64WeightLoader` and `NaxBf16StoreBf16`. `NaxBf16ActLoader`, `Bf16DenseWeightLoader` and `NaxBf16StoreBf16` live in `nax_bf16_matmul_core.qkh.hpp`; `MlxAffineQ4G64WeightLoader` lives in `nax_bf16_mlx_affine_loaders.qkh.hpp`.

The `act` hook declares `x_in`; the core reads `b.qs__op_x_in` directly. The scatter store is a chain; `qs_moe_bf16_unwrap_store` takes its last hook (`NaxBf16MoeDetI32ScatterStore`) and the core calls its `store_coop_tile`. `NaxBf16MoeDetI32OvfFlags` exists so that `y_ovf` and `y_row_ovf` (U32) pass the writable-buffer type check next to `y_acc` and `y_hi` (I32).

## Inputs and outputs

| Graph | Buffer | Type | Shape | Notes |
|---|---|---|---|---|
| all | `expert_offsets` | U32 | `[E + 1]` | CSR start of each expert's sorted rows |
| all | `token_indices` | U32 | `[TA]` | Row of `x_in` for each sorted row |
| all | `x_in` | BF16 | `[rows, K]` | Gathered per sorted row |
| `nt_*` | `w_in` | BF16 | `[E, N, K]`, `[E*N, K]` or `[E*N*K]` | NT layout |
| `q4_g64_*` | `w_q` | U32 | `[E, N, K/8]` (or 2D or 1D) | MLX affine Q4 |
| `q4_g64_*` | `w_scales`, `w_biases` | BF16 | `[E, N, K/64]` (or 2D or 1D) | Per-64 scale and bias |
| `*_bf16` | `y_out` | BF16 | `[TA, N]` | Sorted row order |
| `*_scatter_det_i32` | `scatter_indices` | U32 | `[TA]` | Destination token row |
| `*_scatter_det_i32` | `route_weights` | F32 | `[TA]` | Router weight per sorted row |
| `*_scatter_det_i32` | `y_acc` | I32 | `[M, N]` | Low part, units of 2^-22; the dispatcher binds its `y_out` argument here |
| `*_scatter_det_i32` | `y_hi` | I32 | `[M, N]` | High part, units of 32.0 |
| `*_scatter_det_i32` | `y_ovf` | U32 | at least `[1]` | Set to 1 when any value takes the overflow path |
| `*_scatter_det_i32` | `y_row_ovf` | U32 | at least `[ceil(M / 32)]` | One bit per token row on the overflow path |

Params: `NaxBf16MoeParams { num_experts, total_assignments, n_dim, k_dim }`. The tile config is `bm = 32, bn = 64, fg = 32, nsg = 4` (`NAX_BF16_MOE_TILE_CONFIG`) with layout `LAYOUT_MOE_NT` (`wm = 2, wn = 2`, `transpose_b`). The scatter outputs are not BF16: a finalize kernel converts them (callers use `encodeDetI32FinalizePlain` in `groups/nax_int8/src/moe_det_i32.zig`).

## Parts that can be swapped

| Slot | What a part must provide | Owner of the list |
|---|---|---|
| `act` | Marker that declares `x_in` | `NAX_BF16_MOE_SLOT_CONTRACTS` and `makeNaxBf16MoeGraph` in `groups/nax_bf16/src/oq4e_graphs.zig` |
| `weight` | Either `is_direct_tensor` with `make_tensor<TRANSPOSE_B>(b, n0, k0, n_len, k_len, N, K)`, or `uses_tgp_staging` with `k_quantum`, `tgp_stride(bk)`, `init`, `fetch`, `store_tgp` | Same file |
| `k_fold` | Must be the identity (`QsIdentityHook`); a static assert refuses others | Same file |
| `store` | `store_coop_tile<SM, SN, ALIGN_M, ALIGN_N>(op, ct_a, tB, cT, b, M, N, m0, n0, m_len, n_len)`; a `QsChain` uses its last hook | Same file |

Static asserts in the core: `TRANSPOSE_B`, `WM * WN == NSG`, `BM == 32`, `BK == 32`, 128 threads, SMEM at most 16384 bytes. The dispatch table is `SUPPORTED_MOE_COMPOSITIONS` in `groups/nax_bf16/src/moe_dispatch.zig` (4 entries). `selectMoeGraph` refuses `fp8_block128`, `mxfp4` and `weighted_scatter_f32` with `error.UnsupportedComposition`.

## Dispatch

- Grid `(ceil(N / 64), max_m_tiles_per_expert, E)`, threadgroup `(32, 4, 1)` (128 threads). A threadgroup whose row tile starts past its expert's row count returns.
- SMEM: direct BF16 weights 5120 bytes (double-buffered `smA`, `2 * 32 * 40 * 2`; row stride `BK + 8 = 40`). Q4 G64 weights 15360 bytes (`smA` plus double-buffered `smB`, `2 * 64 * 40 * 2`).
- K loop in steps of 32 with double buffering and one barrier per step. Each simdgroup computes a 16 x 32 part of the 32 x 64 tile.
- Zig dispatcher: `encodeMoe` in `groups/nax_bf16/src/moe_dispatch.zig`. It calls `selectMoeGraph`, validates with `moeGraphContract`, builds the grid with `planMoeDispatch`, checks the PSO with `compileAndValidateMoePipeline` (NAX device, 128 threads, 4 simdgroups, static SMEM at most 16384 bytes), and binds with `encodeMoeGraph`. `moeKernelBundle` returns the bundle per graph.
- The scatter graphs add into `y_acc` and `y_hi`; the caller zeroes them and the flag buffers first and runs the finalize after.
- Chips: Metal 4.0 (`__METAL_VERSION__ >= 400`).

## Callers

Zig dispatcher: `encodeMoe` (`groups/nax_bf16/src/moe_dispatch.zig:707`), with `selectMoeGraph` (`:172`), `planMoeDispatch` (`:193`), `moeKernelBundle` (`:231`) and `compileAndValidateMoePipeline` (`:258`).

- turbonax production: none. `groups/nax_bf16/src/root.zig:87` to `:90` list the four bundles in `OQ4E_BUNDLES` for `allServedBundles`.
- qwen4 production, all in `src/routes/forward_dataflow.zig`:
  - `:4555` (grouped BF16 gate+up) and `:4570` (`det_i32_scatter` down) in `encodeMoeM1Impl`. The caller zeroes the outputs with `fillU32` at `:4565` to `:4568` and finalizes with `encodeDetI32FinalizePlain` at `:4578`.
  - `:9247` (grouped BF16 gate+up) and `:9270` (`det_i32_scatter` down) in `encodeForwardStepIntoEncoder`, on the MoE branch that does not take the compact prefill path. Zeroing at `:9264` to `:9267`, finalize at `:9280`.
  - Expert format `.bf16` maps to `dense_bf16_nt` and `.q4_g64` to `mlx_q4_g64`.
- turbonax tests: `tests/gpu_bf16_moe_det_gate.zig:405`, `:628` (`encodeMoe`), `:501`, `:502`, `:657`, `:661` (`moeKernelBundle`, `planMoeDispatch`); `tests/gpu_oq4e_moe_decode_gate.zig:562`, `:566`, `:1273`, `:1281`; `tests/gpu_nax_bf16_moe_prefill_gate.zig:1072`, `:1084` (served baseline in the A/B sweep).

## Exactness

- Math mode: `fast` (the `GraphEntry` default in `oq4e_graphs.zig`, passed as `unserved_math_mode`; no served row). The generated source defines `QS_FAST_MATH 1`.
- `matmul2d` takes BF16 inputs and accumulates in FP32, K in steps of 32.
- Grouped store: `bfloat(acc)` in `NaxBf16StoreBf16`.
- Scatter store, per element: `val = acc * route_weights[row]` in FP32. If the magnitude bits are below `0x42000000` (finite and `|val| < 32`), it adds `int(rint(val * 4194304.0f))` to `y_acc` with `atomic_fetch_add_explicit`. Otherwise it clamps to `+/-2^31` when the magnitude bits are at least `0x4F000000` (this includes inf and NaN, by sign bit), adds `hi = int(trunc(fc * 0.03125f))` to `y_hi` and `lo = int(rint((fc - hi * 32) * 4194304.0f))` to `y_acc`, stores 1 to `y_ovf[0]`, and sets the token's bit in `y_row_ovf`. The test on bits does not depend on fast-math rules for NaN and inf.
- Integer atomic adds are associative modulo 2^32, so the result does not depend on thread order.
- The path built from this core (Q4 grouped gate+up, `encodeSwigluJoined`, scatter down, finalize) is not bit-identical to stock MLX 0.33.0: `tests/gpu_oq4e_moe_decode_gate.zig:590` to `:591` uses it as a red-first control and expects mismatches at `M = 1`.

## Tests

- `gpu-bf16-moe-det-parity: overflow f64 oracle + 20x repeatability at M=2600 and M=17725`, `gpu-bf16-moe-det-gate: 20x repeatability + retired float-atomic positive control at M=2600 and M=17725` and `host: RETIRED_FLOAT_ATOMIC_CONTRACT matches 12-slot ABI and rejects wrong dtype or kernel` in `tests/gpu_bf16_moe_det_gate.zig`. Only the 20x repeatability runs cover both scatter graphs (`:597` to `:598`); they use `E = 256`, `topk = 8`, `K = 512`, `N = 2048`. The f64 oracle in `verifyTightOracleAndMutants` binds only the Q4 weight (`:382`), and its two mutants patch only `moe_q4_g64_scatter_det_i32` (`:501` to `:502`); it uses `E = 16`, `M = 64`, `K = 128`, `N = 128`.
- `nax_bf16 moe dispatch: zero defaults on all public MoE descriptor and contract structs`, `nax_bf16 moe dispatch: selectMoeGraph covers all 4 deterministic compositions and refuses float atomics` and `nax_bf16 moe dispatch: planMoeDispatch grid math and op_contract headless validation` in `groups/nax_bf16/src/moe_dispatch.zig`.
- `oq4e moe decode parity: 0-ULP vs stock MLX 0.33.0, red-first, row invariance M=1..16, all modes, 6 mutants, rt_jit==0` in `tests/gpu_oq4e_moe_decode_gate.zig` uses this core as the old path.
- `STACK_ALLOCA_BUDGETS` in `tools/turbonax_air_check.zig` allows 7 stack allocas for `nax_bf16_moe_q4_g64_bf16` and 4 for `nax_bf16_moe_q4_g64_scatter_det_i32`; the `nax_bf16_moe_nt_*` graphs have budget 0.

## Limits

- Weight formats: dense BF16 NT and MLX affine Q4 G64 only. Q4 needs `K % 64 == 0`; `planMoeDispatch` refuses other `K`, and the core returns without output if it sees one.
- Grouped: `y_out` is BF16 with `TA` rows; the scatter buffers must be absent.
- Scatter: `y_acc` is I32; `scatter_indices` and `route_weights` have `TA` entries; `y_hi` has the shape of `y_acc`. The dispatcher refuses `TA > 15 * M`. This bounds the average number of terms per token row, not the count for each row.
- `max_m_tiles_per_expert` comes from the caller and must cover the largest expert (`ceil(rows / 32)`). Rows past `grid.y * 32` of an expert are not computed, and nothing reports it.
- `expert_offsets` must be non-decreasing with the last entry at most `TA`, and `token_indices` and `scatter_indices` must be in range. The kernel does not check buffer contents.
- The scalar `apply` of `NaxBf16MoeDetI32ScatterStore` computes `off = dst + col_idx` without a row stride. `NaxBf16MoeCore` calls only `store_coop_tile`, so this core does not use that path.
- NAX device only; Metal only.
