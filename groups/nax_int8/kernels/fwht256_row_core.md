# fwht256_row_core

`Fwht256RowCore` is a KGDAG map core. It runs SwiGLU over a gate/up pair of BF16 rows, flips each value's sign from the SplitMix64 sign LUT, applies a scaled 256-point Fast Walsh-Hadamard Transform (FWHT), and writes the rotated BF16 row. It is the v2 form of the HINT8 MoE decode and verify activation step (`hint8_moe_swiglu_rot`). The same file also holds the `Fwht256TransformHook` that other cores chain into their `in` slot.

## Graph

This is the graph `nax_int8_moe_swiglu_rot_512_bf16` from `groups/nax_int8/src/graphs.zig`.

```mermaid
flowchart LR
  subgraph G["graph nax_int8_moe_swiglu_rot_512_bf16"]
    y1["y1<br/>BF16 [M, 2*INTER]"]
    in["in slot<br/>SwigluBf16PairLoader"]
    core["Fwht256RowCore<br/>map core, sign flip + FWHT-256 inline"]
    st["store slot<br/>Bf16Vec4PairStore"]
    out["act_rot<br/>BF16 [M, INTER]"]
    y1 --> in --> core --> st --> out
  end
```

The map kind has only the `in` and `store` slots. The sign flip and the FWHT are not a slot: the core calls `qs_hooks::Fwht256TransformHook::apply_sign_mask8<inter>` and `fwht256_scaled` itself (`run` in `fwht256_row_core.qkh.hpp`).

`Fwht256TransformHook` is also an `in` epilogue (`hook_epilogue` role) node in three other graphs. Its `apply(v, ctx)` multiplies `v` by `tnx_splitmix_sign(ctx.col_idx)`. `apply_sign_mask8` flips signs; `fwht256_scaled` does the butterfly and the 1/16 scale.

- `nax_int8_moe_rot_router_gate_k2048_e256_bf16` (`MoeRotRouterGateCore`, node `nax_int8_fwht256_transform_hook`).
- `nax_int8_moe_dense_stage1_swiglu_quant_b256_k2048_i512` (`MoeDenseStage1SwigluQuantB256Core`, same node).
- `qsa_attn_gate_mul_quant_prefill_bf16` in `groups/qsa/src/graphs.zig` (`QsaAttnGateMulQuantPrefillCore`, node `qsa_fwht256_transform_hook`, which points at this file).

## Inputs and outputs

| Buffer | Role | Type | Shape | Layout |
|---|---|---|---|---|
| `y1` | `qs__op_y1`, read only | BF16 | `[M, 2 * INTER]` | Row-contiguous. Gate is `y1[row, 0..INTER)` and up is `y1[row, INTER..2*INTER)`. |
| `act_rot` | `qs__op_act_rot`, write only | BF16 | `[M, INTER]` | Row-contiguous. |
| Params | `SwigluRotParams` (`m_rows: u32`) | one `u32` | | Inline parameter buffer at slot 2. The core does not read it (`(void)p`). |

Buffer slots are 0 `y1`, 1 `act_rot`, 2 params (`swiglu_rot.zig` test). The compile-time width is `TNX_SUPPORTED_INTER`, emitted by `turbonax-fusion-gen` from `graphs.SUPPORTED_INTER = 512`; the graph tile is `m = 1, n = 256, k = 256` (`TILES_FWHT256`).

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` | A source loader with `kInter`, `load8(b, m, k0, inter, v0..v7)` returning FP32 from BF16 | `MAP_SLOTS_SWIGLU_ROT` and the `node_*` declarations in `groups/nax_int8/src/graphs.zig` |
| `store` | A store hook with `store8(b, m, k0, inter, v0..v7)` and `apply(v, ctx)` | Same file |

`SwigluBf16PairLoader` (node `nax_int8_swiglu_bf16_pair_loader`) fills `in`. Its `load8` reads two 16-byte `uint4` vectors and computes `(g / (1 + exp(-g))) * u` in FP32. `Bf16Vec4PairStore` (node `nax_int8_bf16_vec4_pair_store`) fills `store`; its `store8` writes one `uint4` of eight BF16 values. `build.zig` passes every `.qkh.hpp` file under `groups/` to the generator.

## Dispatch

- Grid: `(INTER / 256, M, 1)`, which is `(2, M, 1)` at `INTER = 512`. Threadgroup: `(32, 1, 1)`, one simdgroup per row and 256-column block.
- Threadgroup memory: 0 bytes (`smem_bytes()` returns 0); no barrier.
- Each lane loads eight BF16 gate/up pairs at `k0 = block_x * 256 + lane * 8`. Three local butterfly stages on the eight registers are followed by five `metal::simd_shuffle_xor` stages (`lb = 1, 2, 4, 8, 16`) and a multiply by `0.0625f` (`1 / sqrt(256)`).
- Defines from the build: `TNX_SUPPORTED_INTER`, and `SIGN_LUT_HEADER` from `groups/common/sign_lut.zig` (`TNX_SIGN_BITS`, `tnx_sign_mask8_lut`, `tnx_splitmix_sign`), which `turbonax-fusion-gen` adds when the unit names `tnx_splitmix_sign`.
- Chips: Metal 4.0 only. The body is inside `__METAL_VERSION__ >= 400`.
- Zig dispatcher: `encodeSwigluRot` in `groups/nax_int8/src/swiglu_rot.zig` (re-exported as `nax_int8.encodeSwigluRot`). It refuses a non-Metal device first (`UnsupportedOperation`), then validates `SWIGLU_ROT_CONTRACT`, compiles `fusion_gen.nax_int8_moe_swiglu_rot_512_bf16_metal_msl`, and checks SIMD width 32 and at least 32 threads per threadgroup.

## Exactness

- Math mode: `mlx_safe`. The graph is a served row (`hint8_moe_swiglu_rot`), so `resolveGraphMathMode` in `tools/turbonax_fusion_gen.zig` reads `.mlx_safe` from the served table. The AIR lint compiles it with `-fmetal-math-mode=safe -DQS_REQUIRE_PRECISE=1 -DQS_FP_CONTRACT_ON=1`.
- The header states 0-ULP equivalence with `src/w8a8/hint8_moe_fused.metal` (`FUSED_MOE_MODE == 6`, `hint8_moe_swiglu_rot`), and the header says it has no stack allocas.
- Sign flip: for `INTER <= 16384`, one 32-bit word `tnx_sign_mask8_lut(k0)` selects which of the eight values are negated; the word comes from the SplitMix64 bits of `k0..k0+7`. Otherwise each value multiplies by `tnx_splitmix_sign(k0 + i)`.
- FWHT: exact `+` and `-` only, then a multiply by the exact constant `0x3D800000` (`0.0625f`).
- Output conversion: `store8` converts with Metal's `bfloat(v)` (nearest even); `Bf16Vec4PairStore::apply` uses `qs_f32_to_bf16_rne`.

## Tests

- `host: GEMV_CONTRACT and SWIGLU_ROT_CONTRACT accept every covered row and refuse every uncovered row in table.ROWS` and `host: generated served-dispatch table invariants and coverage accounting` in `tests/gpu_served_dispatch_gate.zig`.
- `gpu-parity: served-dispatch PR1 per-row bit-exact (distinct sentinels + guard) + derived f64 oracle` and `gpu-abba: served-dispatch PR1 per-row bit-exact + count-weighted A/B/B/A` in `tests/gpu_served_dispatch_gate.zig`. The `moe_swiglu_rot` rows compare `encodeSwigluRot` bit for bit against verbatim v1 `FUSED_MOE_MODE 6`. An f64 oracle at M = 7 checks SwiGLU, SplitMix64 sign and FWHT, and kills a zeroed-`up` mutant.
- `nax_int8/swiglu_rot: comptime ABI slots and fail-closed shape/dtype contract` in `groups/nax_int8/src/swiglu_rot.zig`.
- `gpu-hint4l-moe-hybrid-parity: 0-ULP + f64 oracle + 4 GPU mutants across M=17..511` in `tests/gpu_hint4l_moe_hybrid_gate.zig` calls `encodeSwigluRot` between the HINT4L stages.
- Zero-overhead AIR proof 4, `nax_int8_moe_swiglu_rot_512_bf16`, in `tools/turbonax_air_check.zig`: generated versus direct `Fwht256RowCore`, plus a `+1.0f` mutant. Proofs 7, 35 and 36 cover the three cores that chain `Fwht256TransformHook`. The all-shader AIR lint in the same tool checks all four shaders; this one has an alloca budget of 0.

## Limits

- `INTER` must be 512 (`SUPPORTED_INTER` in `graphs.zig`). The dispatcher refuses every other width, including other multiples of 256. The compile-time check alone allows a positive multiple of 256 up to 16384.
- `M` must be at least 1. `y1` must be `[M, 2*INTER]`, `act_rot` `[M, INTER]`, both BF16 and row-contiguous.
- `y1` and `act_rot` byte offsets must be 16-byte aligned.
- `act_rot` must not alias `y1`; the contract has no in-place pair, so the validator refuses a shared buffer.
- The caller must call `enc.memoryBarrierBuffers()` before `encodeSwigluRot` when `y1` was written earlier in the same compute encoder. The v1 `DEP` buffer is not used.
- Metal only.
