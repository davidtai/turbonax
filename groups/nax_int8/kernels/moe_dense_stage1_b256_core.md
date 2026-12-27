# moe_dense_stage1_b256_core

`MoeDenseStage1SwigluQuantB256Core` computes the prefill stage-1 projection of a single dense expert (the shared expert) with HINT8 B256F weights. Each threadgroup takes 32 tokens and one 256-column block of the 512-wide intermediate layer, multiplies the INT8 activations by the gate and up weight tiles on the matrix units, folds the activation and weight block scales, applies SwiGLU, applies the signed 256-point Hadamard transform, and quantizes to INT8 with one FP32 scale per 256-block. It writes `act_q [M, 512]` INT8 and `act_s [2, M]` FP32, ready for the shared-expert down projection. It is the v2 form of v1 `hint8_moe_dense_stage1_swiglu_quant_b256` (`FUSED_MOE_MODE == 18`, `L142`: `K=2048, INTER=512, BM=32, BN=256, NSG=8, SGB=4`). It is a KGDAG map core. The same file holds the `in` loader, the quantizing store and MPP helpers; the `in` epilogue is `Fwht256TransformHook` from `fwht256_row_core.qkh.hpp`.

## Graph

This is the graph `nax_int8_moe_dense_stage1_swiglu_quant_b256_k2048_i512` from `groups/nax_int8/src/graphs.zig`.

```mermaid
flowchart LR
  subgraph G["graph nax_int8_moe_dense_stage1_swiglu_quant_b256_k2048_i512"]
    inb["xq [M, 2048] INT8, w_gu [1024, 2048] INT8,<br/>xs [8, M] FP32, ws_gu [8, 1024] FP32"]
    in["in slot<br/>MoeDenseStage1Loader"]
    epi["in epilogue<br/>Fwht256TransformHook<br/>(fwht256_row_core.qkh.hpp)"]
    core["MoeDenseStage1SwigluQuantB256Core<br/>map core, 8 simdgroups, 8704 B SMEM"]
    st["store slot<br/>MoeDenseStage1QuantStore<br/>(store_q8_and_scale)"]
    aq["act_q<br/>INT8 [M, 512]"]
    as["act_s<br/>FP32 [2, M]"]
    inb --> in --> core
    in -.-> epi -.-> core
    core --> st --> aq
    st --> as
  end
```

The core reads the buffers through static helpers on the loader and store structs:

- `MoeDenseStage1Loader` (node `nax_int8_dense_s1_loader`) fills `in` as a `source_loader` with epilogue pointer `&node_fwht256_transform_hook`. Its constants are `kK = 2048`, `kInter = 512`, `kBM = 32`, `kBN = 256`, `kNSG = 8`, `kSGB = 4`, `kFG = 256`. `xq_ptr(b)` returns `xq`, `wgu_ptr(b)` returns `w_gu`, `load_xs(b, g, row, m_rows)` reads `xs[g * m_rows + clamped_row]`, and `load_ws_gu(b, g, col)` reads `ws_gu[g * 1024 + col]`. Its `apply(ctx)` reads `xq[col_idx]` and is not called by the core.
- `Fwht256TransformHook` (node `nax_int8_fwht256_transform_hook`, a `hook_epilogue` node defined in `fwht256_row_core.qkh.hpp`) is the `in` epilogue. The core unwraps `Binding::in_t` with `qs_dense_s1_unwrap_in` into `loader_t` (`Mid`) and `fwht_t` (`Epi`), and calls `FwhtHook::template apply_sign_mask8<INTER>(k0_, v0..v7)` and `FwhtHook::fwht256_scaled(v0..v7, lane)`.
- `MoeDenseStage1QuantStore` (node `nax_int8_dense_s1_quant_store`) fills `store`. `store_q8_and_scale(b, out_row, g_inter, k0, m_rows, lane, q8, sv)` writes 8 INT8 codes as a `uint2` to `act_q[out_row * 512 + k0]` and, on lane 0, `act_s[g_inter * m_rows + out_row] = sv`. Its `apply(ctx)` writes `act_q[col_idx]` and is not called by the core.

## Inputs and outputs

From `DenseStage1Spec` and `DENSE_STAGE1_CONTRACT` in `groups/nax_int8/src/moe_dense_stage1.zig`. M is the token count (1 to 65536).

| Buffer | Role | Type | Shape | Layout |
|---|---|---|---|---|
| `xq` | read only | INT8 | `[M, 2048]` | Row-contiguous, 16-byte aligned offset |
| `w_gu` | read only | INT8 | `[1024, 2048]` | Row-contiguous, 16-byte aligned. Rows `0..511` are the shared gate weight, rows `512..1023` the shared up weight |
| `xs` | read only | FP32 | `[8, M]` | Block-major activation scales: `xs[g, token]`, `g = 0..7` for the 8 blocks of 256 values of K; 4-byte aligned |
| `ws_gu` | read only | FP32 | `[8, 1024]` | Block-major weight scales: `ws_gu[g, col]`; columns `0..511` gate, `512..1023` up; 4-byte aligned |
| `act_q` | write only | INT8 | `[M, 512]` | Row-contiguous, 16-byte aligned |
| `act_s` | write only | FP32 | `[2, M]` | Block-major: `act_s[g_inter, row]` for the two 256-blocks of the 512-wide intermediate; 4-byte aligned |
| Params | `SwigluRotParams` (`m_rows: u32`) | one `u32` | | Inline parameter buffer at slot 6; the core reads `p.qs__op_m_rows` |

Buffer slots are 0 `xq`, 1 `w_gu`, 2 `xs`, 3 `ws_gu`, 4 `act_q`, 5 `act_s`, 6 params, taken from the graph ABI with `bufSlot("...")` in `src/moe_dense_stage1.zig`.

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | A loader with constants `kK`, `kInter`, `kBM`, `kBN`, `kNSG`, `kSGB`, `kFG`, and static helpers `xq_ptr`, `wgu_ptr`, `load_xs`, `load_ws_gu` | Node `node_dense_s1_loader` and `MAP_SLOTS_DENSE_S1` in `groups/nax_int8/src/graphs.zig` |
| `in` epilogue | A hook with `apply_sign_mask8<kMaxK>(k0, v0..v7)`, `fwht256_scaled(v0..v7, lane)` and `apply(v, ctx)`; the graph uses `Fwht256TransformHook` | `nax_int8_fwht256_transform_hook` in the same file; the hook is owned by `nax_int8/kernels/fwht256_row_core.qkh.hpp` |
| `store` | A store with `store_q8_and_scale(b, out_row, g_inter, k0, m_rows, lane, q2, sv)` | `node_dense_s1_quant_store` and `MAP_SLOTS_DENSE_S1` in `groups/nax_int8/src/graphs.zig` |

The slot contracts accept `in` types INT8 to FP32 or FP32 to FP32 and `store` FP32 to INT8, at row-segment granularity with the tile `m = 1, n = 2048, k = 2048` (`TILES_ROT_ROUTER_GATE`, reused by `graphs.zig`). `build.zig` passes every `.qkh.hpp` file under `groups/` to the generator.

## Dispatch

- Grid: `(ceil(M / 32) * 2, 1, 1)` threadgroups. `tgid.x` decodes as `tm = tgid.x / 2` (row tile, `m0 = tm * 32`) and `g_inter = tgid.x % 2` (256-column block, `n_base = g_inter * 256`). Threadgroup: `(256, 1, 1)` (`NT = 32 * NSG = 256`, eight simdgroups).
- Threadgroup memory: 8704 bytes (`DENSE_S1_SMEM_BYTES`, `smem_bytes()` returns 8704): `sx` (`SG_B * BM = 4 * 32` FP32 = 512 bytes), `swg` (`4 * 256` FP32 = 4096 bytes), `swu` (`4 * 256` FP32 = 4096 bytes), total 8704 bytes. In the epilogue the same memory is reused as `ot_[8][256]` FP32 (8192 bytes).
- Early exit: if `m0 >= M` or `tile_rows <= 0` returns (`tile_rows = min(M - m0, 32)`).
- Matrix loop: `matmul2d` with descriptor `(BM = 32, BN = 256, FG = 256, multiply)`, `execution_simdgroups<8>`, `int` cooperative tensor `c0` with `CAP = 32` elements per thread. The activations `tX` (`[K, tile_rows]`) and weights `tWg` (`w_gu` rows `n_base..`), `tWu` (`w_gu` rows `512 + n_base..`) are device tensors.
  - Scale staging: groups `g0 = 0, 4` (`SG_B = 4`); each pass loads `cnt` groups of `sx`, `swg`, `swu` into threadgroup memory (by all 256 threads), then a barrier, then `op_m.run(sA, sWg, c0)` and `op_m.run(sA, sWu, c0)` for each group `g` of the pass. After each run the element is folded: `acc_g[i] = fma(float(c0[i]), sx[r] * swg[n], acc_g[i])` (and the same for `acc_u`), 16 folds per accumulator across the 8 groups. A barrier precedes each later pass (only for `g0 > 0`).
- SwiGLU: `acc_g[i] = hover ? NaN : (g_val / (1 + metal::exp(-g_val))) * acc_u[i]`, where `g_val = acc_g[i]`.
- Rotate and quantize, in row strips of `OT_ROWS = 8` (`h_ = 0..3`): the held accumulators are written to `ot_` (swizzled column `((c & 7) << 5) | (c >> 3)`); after a barrier, simdgroup `lr = sgid` takes row `row_ = 8 * h_ + lr` when `row_ < tile_rows`. Lane `lane` takes `k0_ = n_base + lane * 8` and reads 8 consecutive values from `ot_`. Then `apply_sign_mask8<512>(k0_, v0..v7)` multiplies by the SplitMix64 sign; `fwht256_scaled` runs the 3 local + 5 `simd_shuffle_xor` butterfly stages and scales by `0.0625f`. The lane takes `a_ = simd_max(max |v_i|)` over its 8 values, `sv_ = max(metal::precise::divide(a_, 127.0f), 1e-20f)`, `inv_ = metal::precise::divide(1.0f, sv_)`, and each code `char(clamp(metal::rint(v * inv_), -127.0f, 127.0f))`. `store_q8_and_scale` writes the 8 codes and the scale.
- Rounding: `metal::rint` (round to nearest, ties to even) then clamp to [-127, 127].
- Defines from the build: `TNX_SUPPORTED_K_OUT` (2048) and `TNX_SUPPORTED_INTER` (512) from `graphs.zig`; `SIGN_LUT_HEADER` from `groups/common/sign_lut.zig` when the unit names the SplitMix64 helpers; MPP blocks when the unit names `mpp::tensor_ops`.
- Chips: Metal 4.0 with matrix units (NAX) only (`__METAL_VERSION__ >= 400`).
- Zig dispatcher: `encodeMoeDenseStage1SwigluQuantB256` in `groups/nax_int8/src/moe_dense_stage1.zig` (re-exported as `nax_int8.encodeMoeDenseStage1SwigluQuantB256`). It validates `DENSE_STAGE1_CONTRACT`, refuses a non-Metal device or one without NAX (`UnsupportedOperation`), compiles `DENSE_STAGE1_BUNDLE`, refuses SIMD width other than 32 or fewer than 256 threads per threadgroup (`OccupancyFloorFailed`), binds buffers 0 to 5 and `SwigluRotParams`, and launches.

## Exactness

- Math mode: the graph `nax_int8_moe_dense_stage1_swiglu_quant_b256_k2048_i512` is not a served v2 row in the dispatch table (`v2_graph = null` on row 129); `resolveGraphMathMode` defaults it to `.mlx_safe`. The v1 served row `hint8_moe_dense_stage1_swiglu_quant_b256` is `.mlx_safe`.
- The header states 0-ULP equivalence with verbatim `src/w8a8/hint8_moe_fused.metal` (`FUSED_MOE_MODE == 18`, `hint8_moe_dense_stage1_swiglu_quant_b256`, `L142`).
- Accumulation: exact integer sums per `FG = 256` group in the `int` cooperative tensor; float fold `float(c0) * (xs * ws)` with `metal::fma` in ascending group order (`g = 0..7`). Gate and up have separate accumulators. Scaling for padding rows clamps the row index to `M - 1`.
- SwiGLU in FP32, then the FWHT on FP32, then quantization with `metal::precise::divide` for both the scale and its reciprocal. `sv_` is floored at `1e-20f`.
- Output: `act_q` INT8 per code, `act_s` FP32 per 256-block row. `hover` elements give NaN (`0x7fc00000`).
- The header lists 2 float[32] stack arrays (`acc_g`, `acc_u`); the all-shader AIR lint in `tools/turbonax_air_check.zig` allows 2 allocas, pinned as `[32 x float]`.

## Tests

- `gpu-prefill-shared-attn-parity: L129 dense_stage1 + L215/L729 attn_gate_mul_quant + L267 attn_prefill_qkv_prep_quant 0-ULP + mutant` and `gpu-prefill-shared-attn-abba: L129 + L215/L729 + L267 0-ULP + paired A/B/B/A` in `tests/gpu_prefill_shared_attn_gate.zig`. `verifyDenseStage1` compares `encodeMoeDenseStage1SwigluQuantB256` with the verbatim v1 Metal source bit for bit (`act_q` and `act_s`, guarded outputs) at M = 32, 49 and 512, and kills mutant `L129_swiglu_sign` (wrong sign in the sigmoid exponent on both outputs).
- `nax_int8/moe_dense_stage1: contract accepts served shapes and refuses bad shapes/alignment` in `groups/nax_int8/src/moe_dense_stage1.zig`.
- Zero-overhead AIR proof 35, `nax_int8_moe_dense_stage1_swiglu_quant_b256_k2048_i512`, in `tools/turbonax_air_check.zig`: generated versus direct core with a `+1.0f` mutant, and the all-shader AIR lint.

## Limits

- `M` must be 1 to 65536 (`MAX_M`). M = 0 is refused.
- Fixed shapes: `K = 2048`, `INTER = 512`, `w_gu` `[1024, 2048]`, `xs` `[8, M]`, `ws_gu` `[8, 1024]`, `act_q` `[M, 512]`, `act_s` `[2, M]`. The header asserts `TNX_SUPPORTED_K_OUT == 2048` and `TNX_SUPPORTED_INTER == 512`.
- Alignment: `xq`, `w_gu`, `act_q` byte offsets 16-byte aligned; `xs`, `ws_gu`, `act_s` 4-byte aligned.
- The graph tile is declared with `TILES_ROT_ROUTER_GATE` (`m = 1, n = 2048, k = 2048`) while the kernel works in 32 x 256 tiles; the contract checks shapes only.
- Metal with matrix units (NAX) only; the dispatcher checks `dev.info.supportsNax()`.
