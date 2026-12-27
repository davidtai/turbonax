# nax_int8_f5a_common

`nax_int8_f5a_common.qkh.hpp` is a shared header for the F5a cores, not a kernel with its own launch. It declares the twelve F5a GEMV function constants `tnx_fc_n8g_*` (indices 205 to 216). It holds the HINT8 16-element activation load helper `tnx_h8_load_x16` and the dot helper `tnx_h8_dot_x16_w4`. It holds two accumulator banks, `qs_gemv_ssa_bank<kMaxM>` and `qs_gemv_arr_view<kMaxM>`, and the two store hooks `H8GemvExtStoreBf16` and `H8GemvExtStoreF32`. `nax_int8_f5a_gemv_core.qkh.hpp`, `nax_int8_f5a_moe_core.qkh.hpp` and `nax_int8_f5b_common.qkh.hpp` include it, and `nax_int8_f5a_decode_core.qkh.hpp` gets it through the GEMV header.

## Graphs and cores that include it

All 17 graphs in `GRAPHS` in `groups/nax_int8/src/f5a_graphs.zig` use one of the two store hooks in their `store` slot (`gemvStoreSym` and the `makeMapGraph` calls). 12 graphs use `H8GemvExtStoreBf16` and 5 use `H8GemvExtStoreF32`. Example, `nax_int8_f5a_gemv_s2_bf16_f32_bm1`:

```mermaid
flowchart LR
  subgraph G["graph nax_int8_f5a_gemv_s2_bf16_f32_bm1"]
    src["x_rot BF16 [M, K]<br/>wq INT8 [N, K]<br/>ws FP32"]
    in1["in slot<br/>H8GemvExtBf16Bm1Loader"]
    c1["Hint8F5aGemvCore<br/>(H8DeviceActSrc calls tnx_h8_load_x16;<br/>acc in qs_gemv_ssa_bank&lt;1&gt;)"]
    st1["store slot<br/>H8GemvExtStoreF32<br/>(supplies OutT = float)"]
    out1["y FP32 [M, N]"]
    src --> in1 --> c1 --> st1 --> out1
  end
```

| Part | Used by |
|---|---|
| `tnx_fc_n8g_n`, `_k`, `_m`, `_bblk`, `_row`, `_nsg`, `_fast`, `_n0`, `_n01`, `_invb`, `_stage_x`, `_sum64` (FC 205 to 216) | `Hint8F5aGemvCore`, `Hint8FusedRotGemvCore`, `Hint8SwigluRotGemvCore`, `Hint8Q4G64AffineGemvCore`. The F5b loaders in `nax_int8_f5b_q2_ext.qkh.hpp` also read 205, 206, 209 and 216. The MoE cores in `nax_int8_f5a_moe_core.qkh.hpp` declare their own FCs 200, 201, 203 and 204. |
| `tnx_h8_load_x16<XT>` | `H8DeviceActSrc<XT>::load16` in `nax_int8_f5a_gemv_core.qkh.hpp` (STEP 2 and Multi3 paths of `Hint8F5aGemvCore`). |
| `tnx_h8_dot_x16_w4<XT>` | No user in turbonax main 9bf0231f. |
| `qs_gemv_ssa_bank<1>` | `M = 1` graphs of `Hint8F5aGemvCore` and `Hint8FusedRotGemvCore`. |
| `qs_gemv_ssa_bank<4>` | `Hint8SwigluRotGemvCore`. |
| `qs_gemv_arr_view<kMaxM>` | The multi-row (`bm8`, `bm16`) graphs of the same cores, over a caller `float buf[kMaxM]`. |
| `H8GemvExtStoreBf16`, `H8GemvExtStoreF32` | `store` slot of all 17 F5a graphs. The cores read only `Binding::store_t::OutT`. |

## Inputs and outputs

| Part | Buffers touched | Type | Shape | Notes |
|---|---|---|---|---|
| `tnx_h8_load_x16<XT>` | the activation pointer it is given | BF16 (`sizeof(XT) == 2`) or FP32 | 16 contiguous elements | BF16: two `uint4` loads; FP32: four `float4` loads. The pointer must be 16-byte aligned. |
| `tnx_h8_dot_x16_w4<XT>` | as above, plus one `uint4` of 16 INT8 weights in a register | | | Returns `dot(x0,w0) + dot(x1,w1) + dot(x2,w2) + dot(x3,w3)`. |
| `qs_gemv_ssa_bank`, `qs_gemv_arr_view` | none (thread registers or a thread array) | FP32 | `kMaxM` accumulators | `zero(M)` and `for_each(M, fn)`. `qs_gemv_ssa_bank::zero` clears all `kMaxM` fields; `for_each` visits the first `M`. |
| `H8GemvExtStoreBf16` | `y` | BF16 | `[M, N]` | `typedef bfloat OutT`; `apply` (`QS_DEVICE`) writes `qs_f32_to_bf16_rne(v)` to `y[col_idx]`. |
| `H8GemvExtStoreF32` | `y` | FP32 | `[M, N]` | `typedef float OutT`; `apply` (`QS_DEVICE`) writes `v`. |

No params struct. The function constants carry the shapes (see Dispatch).

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `store` (all F5a graphs) | A type with `typedef OutT` (`bfloat` or `float`) and `apply(float, ctx)` | `gemvStoreSym` and the `makeMapGraph` calls in `groups/nax_int8/src/f5a_graphs.zig` |

The banks and helpers are not slots. Most cores pick the bank at compile time from `Binding::in_t::kMaxM`. `Hint8SwigluRotGemvCore` always uses `qs_gemv_ssa_bank<4>`, and `Hint8Q4G64AffineGemvCore` uses a plain `float acc[16]`.

## Used by

None of these parts has its own launch. Grid, threadgroup size and threadgroup memory come from the calling core's dispatcher in `groups/nax_int8/src/f5a_dispatch.zig`.

| Item | Value |
|---|---|
| Function constants | 205 `n`, 206 `k`, 207 `m`, 208 `bblk`, 209 `row`, 210 `nsg`, 211 `fast`, 212 `n0`, 213 `n01`, 214 `invb` (FP32 bits), 215 `stage_x`, 216 `sum64`. Each `*FnConstants` function in `f5a_dispatch.zig` sets the subset its core reads, and `fc_pipeline.bindChecked` compares them with the bound pipeline. |
| Threadgroup memory | None in this header. |
| Chips | Metal 4.0 (`__METAL_VERSION__ >= 400`) for the FCs, helpers, banks and `OutT`; the store hooks' `apply` compiles for any target. |
| Zig dispatchers | The 16 `encode*` functions in `groups/nax_int8/src/f5a_dispatch.zig`. `encodeGemvStep2WithMode` and `encodeGemvStep2WithPsoMode` are for tests only. |

## Callers

No caller outside tests in turbonax main 9bf0231f or qwen4 e7d3741f. All callers of the F5a dispatchers are in `tests/gpu_f5a_gemv_moe_gate.zig` (see the pages of the three F5a core headers).

## Exactness

- Math mode: `mlx_safe` for all 17 F5a graphs. They are not in the served dispatch table, and `resolveGraphMathMode` in `tools/turbonax_fusion_gen.zig` defaults unlisted graphs to `mlx_safe`.
- `tnx_h8_load_x16` converts BF16 to FP32 exactly. The dot is four `metal::dot` of `float4` added left to right in FP32.
- `qs_gemv_ssa_bank` keeps up to six scalar fields `v0` to `v5`, so it adds no stack array. `qs_gemv_arr_view` is a pointer to one caller array, so one array serves all three `B_BLK` branches of a core.
- The store hooks do not round on the GPU path. The cores convert with `OutT(value)`; for BF16 this is round to nearest even.

## Tests

No direct test. The header is covered through its cores:

- `gpu-f5a-parity: 1. hint8_moe modes 3 & 4 (all 3 graphs)`, `gpu-f5a-parity: 2. hint8_gemv STEP 2, SMEM_X, STEP 5 Multi3 (all 11 shipped graphs)`, `gpu-f5a-parity: 3. hint8_decode STEP 3, 11, 18 (all 4 shipped graphs)`, `gpu-f5a-parity: 4. FnConstants.none fail-closed & 7 real compiled kernel-code mutants`, and `gpu-f5a-abba: standard -Dmicrobench paired speed gate (13 served/model rows)` in `tests/gpu_f5a_gemv_moe_gate.zig`. The MoE test name says 3 graphs; the code has 2 MoE graphs.
- `refusal-parity: family 5a nax_int8 GEMV & MoE (17 shipped graphs) boundary grid` and `f5a-served-plan: public encode matches every #182 served speed row (shape + env)` in `tests/f5a_gemv_moe_refusal_test.zig`.
- The all-shader AIR lint in `tools/turbonax_air_check.zig` pins the stack arrays of 9 F5a graphs in `STACK_ALLOCA_BUDGETS` and `STACK_ALLOCA_PINNED_TYPES`; the other 8 must have none.

## Limits

- The FC indices 205 to 216 must stay disjoint from the other FC users that the header comment lists: `quant` (0 to 5), `dense_int8` (100 to 111) and 200 to 204. The header comment says 200 to 204 belong to `nax_int8_moe_core`; in the code they are declared in `nax_int8_f5a_moe_core.qkh.hpp` (200, 201, 203, 204).
- `qs_gemv_ssa_bank` supports `kMaxM` up to 6.
- `tnx_h8_load_x16` needs a 16-byte aligned pointer; the dispatchers check `x_rot` (or `x0`, `x1`, `x2`) for 16-byte alignment.
- Metal only.
