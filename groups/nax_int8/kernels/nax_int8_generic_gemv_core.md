# nax_int8_generic_gemv_core

`NaxInt8GenericGemvCore` multiplies 1 to 8 rows of pre-rotated BF16 activations by quantized weights and writes one output value per row and column. The weight decode is a slot: the loader returns 16 INT8 codes and one FP32 block scale per lane and block. The core stages the activations into a ping-pong threadgroup buffer (`x_smem`, two slots of `BM * FG` BF16 values), loads weights two blocks ahead, and adds the lanes of a row with `simd_shuffle_xor`. It uses SIMD dot products, not the matrix units. One graph in turbonax uses it, for HINT4L-G16 weights at `M = 1`.

## Graph

The graph is `nax_int8_gemv_hint4l_g16_m1_bf16`, built by `makeGemvGraph` in `groups/nax_int8/src/generic_graphs.zig` with `gemv_tile = { bm = 1, bn = 8, fg = 256, nsg = 4 }`. It is the only graph whose core is `NaxInt8GenericGemvCore`.

```mermaid
flowchart LR
  subgraph G["graph nax_int8_gemv_hint4l_g16_m1_bf16"]
    xin["x_in<br/>BF16 [1, K]"]
    act["act slot<br/>Bf16DenseActLoader<br/>(not called by the core)"]
    wp["w_packed U8 [N, K/2]<br/>mscales U64 [N, K/256]"]
    w["weight slot<br/>Hint4lG16TgpWeightLoader"]
    ws["w_s<br/>FP32 [K/256, N]"]
    kf["k_fold slot<br/>W8a16B256fScaleFold"]
    core["NaxInt8GenericGemvCore<br/>BM=1, BN=8, FG=256, NSG=4"]
    st["store slot<br/>NaxStoreBf16"]
    yout["y_out<br/>BF16 [1, N]"]
    xin --> core
    act -.-> core
    wp --> w --> core
    ws --> w
    kf --> core
    core --> st --> yout
  end
```

The core reads `x_in` directly (`b.qs__op_x_in`) into `x_smem`; it never calls the `act` hook. `w_s` is declared by the `k_fold` node (`w8a16_b256f_scale_fold`) but read by `Hint4lG16TgpWeightLoader::load_gemv_scale`. `W8a16B256fScaleFold::fold_gemv(acc, d, ws)` returns `metal::fma(d, ws, acc)`. `NaxStoreBf16::store_gemv_elem` writes `bfloat(val)`.

The INT8 B256F GEMV graphs `nax_int8_gemv_i8_b256f_m1..m4_bf16`, which the same dispatcher also selects, use `NaxInt8GemvCore` from `nax_int8_gemv_core.qkh.hpp`, not this core.

## Inputs and outputs

| Buffer | Type | Shape | Notes |
|---|---|---|---|
| `x_in` | BF16 | `[M, K]` | Row-contiguous, pre-rotated by the caller. Loaded as `uint4` per lane. |
| `w_packed` | U8 | `[N, K/2]` | Read as one `uint2` (16 codes) per lane per block: `w_packed[n * K/16 + blk * 16 + lk]`. |
| `mscales` | U64 | `[N, K/256]` | One 64-bit word per row and block. Lane `lk` uses bits `4*lk .. 4*lk+3` as the table selector. |
| `w_s` | FP32 | `[K/256, N]` | Block-major: `w_s[blk * N + n]`. |
| `y_out` | BF16 | `[M, N]` | Row-contiguous. |

Params: `NaxInt8GemmParams { m_dim, n_dim, k_dim }` (the dispatcher uses the same host type for its GEMV and dense graphs). The generated `Binding::Tile` holds `BM`, `BN`, `FG`, `NSG`, `COMPTIME_N = 0` and `COMPTIME_K = 0`; `injectGemvTile` in `tools/turbonax_fusion_gen.zig` writes it from the graph's `gemv_tile`.

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `act_prepass` | Empty | `makeGemvGraph` in `groups/nax_int8/src/generic_graphs.zig` |
| `act` | Must pass the slot contract; the core does not call it | Same file (`node_bf16_gemv_act_loader`) |
| `weight` | `k_quantum == FG`; `load_gemv_16(b, n_safe, blk_idx, lk, N, K)` returning `uint4` (16 INT8 codes); `load_gemv_scale(b, n_safe, blk_idx, N, nb)` returning `float` | Same file |
| `k_fold` | `fold_gemv(acc, d, ws)` | Same file |
| `store` | `store_gemv_elem(b, m, n_row, N, val)` | Same file |

The core unwraps a `QsChain` store to its epilogue (`qs_i8_generic_gemv_unwrap_store`). `NAX_INT8_SLOT_CONTRACTS` checks each slot. The header lists `Int8B256`, `Hint4lG16`, `Hint4mG32`, `Hint8Packed` and `Mxfp4Int8` as loaders this core is designed for; only `Hint4lG16TgpWeightLoader` has a graph.

## Dispatch

- Grid: `(ceil(N / BN), 1, 1)` with `BN = NSG * (32 / (FG / 16))` = 8 for `FG = 256`. Threadgroup: `(32, NSG, 1)` = `(32, 4, 1)`.
- Threadgroup memory: `smem_bytes<Binding>()` = `2 * BM * FG * 2` bytes, rounded up to 16: 1024 bytes for `BM = 1`. The generator adds the `QS_SHARED` declaration for this core only (`turbonax_fusion_gen.zig`, the `NaxInt8GenericGemvCore` branch of `emitOneGraph`), because the generated GEMV kernel body calls `run` without a threadgroup buffer. The generator fails with `error.GenericGemvSmemInjectFailed` if it cannot find that call.
- Layout: `LPR = FG / 16` = 16 lanes per output row, `ROWS_SG = 32 / LPR` = 2 rows per simdgroup. Each lane owns 16 K values of each block.
- Pipeline: blocks `0` and `1` are loaded before the loop. Each iteration loads weights for blocks `b + 2` and `b + 3`, stages the next activation block into the other `x_smem` slot, and computes blocks `b` and `b + 1`. Barriers separate the slot writes and reads.
- Zig dispatcher: `encodeGemv` in `groups/nax_int8/src/generic_dispatch.zig` (via `encodeMatmulCommon` with `is_gemv = true`). `compileAndValidate` refuses a device that is not Metal with NAX, although this core does not use the matrix units.
- Chips: Metal 4.0 (`__METAL_VERSION__ >= 400`).

## Callers

Dispatcher: `encodeGemv` (`groups/nax_int8/src/generic_dispatch.zig:649`). It reaches this core only for `.hint4l_g16` weights.

- turbonax tests: `tests/gpu_generic_gemv_parity.zig:159` calls `encodeGemv` with `.i8_b256f`, which selects `NaxInt8GemvCore` graphs.
- qwen4 production: `src/shared/linear_dispatch.zig:365` (`encodeLinear`, `.i8_b256f`) and `src/routes/gpu_step.zig:514` (`executeHint8SingleCmdBufStep`, `.i8_b256f`; this function is called only from `tests/gpu_qwen4_model_parity_test.zig:864` and `:924`). Both select `NaxInt8GemvCore` graphs.

No caller outside tests in turbonax main 7ce97898 or qwen4 e7d3741f. No test passes `.hint4l_g16` to `encodeGemv` either, so nothing dispatches `nax_int8_gemv_hint4l_g16_m1_bf16`.

## Exactness

- Math mode: `fast`. The graph has no served row; `GraphEntry.math_mode` defaults to `"fast"` in `generic_graphs.zig`, and `resolveGraphMathMode` returns `.fast` (`#define QS_FAST_MATH 1`).
- Per block and row: `d = dot(x0, w0) + dot(x1, w1) + dot(x2, w2) + dot(x3, w3)` in FP32 over the lane's 16 values, then `acc = KFold::fold_gemv(acc, d, ws)`, in ascending block order. The 16 lanes of a row then add with `simd_shuffle_xor` at offsets 1, 2, 4 and 8. Lane `lk == 0` stores `bfloat(acc)`.
- The weight codes come from the 256-entry table `qs_hint4_lut_g16` (`(m4 << 4) | nibble`), integer only.
- The header title says "0-ULP" ("Wave-31B 0-ULP ping-pong x_smem") but names no reference; its only v1 statement is that it matches v1's register footprint. No test in turbonax or qwen4 checks this graph's output.

## Tests

- No GPU test runs this core. `gpu-generic-gemv-parity: M=1..4 0-ULP vs nax_int8.encodeGemv with canary guard rows` and `gpu-generic-gemv-parity: swapped-slot mutant caught at M=1 and M=4` in `tests/gpu_generic_gemv_parity.zig` use `.i8_b256f` only.
- `turbonax-nax-int8 generic_dispatch: every fusion_gen symbol comes from its single-owner graphs.GRAPHS entry` in `groups/nax_int8/src/generic_dispatch.zig` binds `nax_int8_gemv_hint4l_g16_m1_bf16` at compile time.
- The all-shader AIR lint in `tools/turbonax_air_check.zig` compiles the shader; a comment inside `STACK_ALLOCA_BUDGETS` lists it among the migrated kernels that must have 0 stack allocas.

## Limits

- `encodeGemv` accepts `M` 1 to 4 and, for `.hint4l_g16`, only `M = 1`. The core itself asserts `BM` in 1 to 8, `NSG == 4`, `FG` in {32, 64, 128, 256}, `Tile::BN == NSG * (32 / (FG / 16))` and at most 16384 bytes of threadgroup memory.
- `K % 256 == 0` (`validateDenseDims`). The kernel also returns without writing when `K % FG != 0`.
- `x_in` must be BF16 and `y_out` BF16. Epilogues other than `.none` are refused.
- Rows past `N` load row `N - 1` and do not store. Rows past `M` in `x_smem` repeat row `M - 1` and do not store.
- No byte-offset alignment check exists in the op contract; the core reads `uint4` from `x_in` and `uint2` from `w_packed`.
- Metal only.
