# moe_det5_finalize_core

This file holds two KGDAG map cores and their policy hooks for the DET5 (deterministic int32) MoE stage-2 path. `MoeDet5BuildTableCore` builds a 524,288-slot open-addressed overflow hash table and bloom filter from the overflow log. `MoeDetI32FinDet5Core` scales the Q31.22 fixed-point accumulator `y_acc` to FP32, adds hash-table overflow corrections, optionally adds `shared * sigmoid(gate)`, and writes BF16 or FP32 output.

## Graph

The two graphs are `nax_int8_moe_det5_build_table` and `nax_int8_moe_det_i32_fin_det5_shared_k2048_v8_bf16` (plus `nax_int8_moe_det_i32_fin_det5_k2048_v8_f32`) in `groups/nax_int8/src/graphs.zig`. The first is a map core with `in` = `Det5OvfLogLoader` and `store` = `Det5TableStore`.

```mermaid
flowchart LR
  subgraph G1["graph nax_int8_moe_det5_build_table"]
    oi["ovf_idx U32"]
    ov["ovf_val I32"]
    oc["ovf_cnt U32"]
    in1["in slot<br/>Det5OvfLogLoader"]
    c1["MoeDet5BuildTableCore"]
    st1["store slot<br/>Det5TableStore"]
    hk["ht_key U32 [524288]"]
    hv["ht_val I32 [524288]"]
    bl["ovf_bloom U32 [4096]"]
    hs["ht_stat U32 [1]"]
    oi --> in1
    ov --> in1
    oc --> in1
    in1 --> c1 --> st1
    st1 --> hk
    st1 --> hv
    st1 --> bl
    st1 --> hs
  end
```

The finalize graph's `in` slot is `Det5AccLoader` whose epilogue is `Det5SharedBf16PolicyHook` (or `Det5NoSharedPolicyHook` for the F32 graph). Its `store` slot is `Det5OutBf16Store` (or `Det5OutF32Store`).

```mermaid
flowchart LR
  subgraph G2["graph nax_int8_moe_det_i32_fin_det5_shared_k2048_v8_bf16"]
    ya["y_acc I32 [M, 2048]"]
    hk2["ht_key, ht_val, ovf_bloom, ht_stat"]
    sh["shared BF16 [M, 2048]"]
    gt["gate BF16 [M]"]
    in2["in slot<br/>Det5AccLoader"]
    pol["in epilogue<br/>Det5SharedBf16PolicyHook"]
    c2["MoeDetI32FinDet5Core"]
    st2["store slot<br/>Det5OutBf16Store"]
    y["y BF16 [M, 2048]"]
    ya --> in2
    hk2 --> in2
    sh --> in2
    gt --> in2
    in2 --> pol --> c2 --> st2 --> y
  end
```

The hooks in this file (namespace `qs_hooks`) are markers that carry compile-time flags; the two cores read the bound buffers directly through `Binding`:

- `Det5OvfLogLoader` and `Det5TableStore` are empty; the build core reads `ovf_*` and writes `ht_key`, `ht_val`, `ovf_bloom`, `ht_stat`.
- `Det5AccLoader` has `kKOut = 2048`, `kVecW = 8`; the finalize core reads `y_acc`, `ht_key`, `ht_val`, `ovf_bloom`, `ht_stat` and, with the shared policy, `shared` and `gate`.
- `Det5SharedBf16PolicyHook` sets `kWithShared = true`; `Det5NoSharedPolicyHook` sets `kWithShared = false`.
- `Det5OutBf16Store` sets `kOutIsBf16 = true`; `Det5OutF32Store` sets `kOutIsBf16 = false`.

## Inputs and outputs

Build table (`nax_int8_moe_det5_build_table`, no scalar params, 7 buffers):

| Buffer | Role | Type | Shape |
|---|---|---|---|
| `ovf_idx` | read only | U32 | `[262144]` |
| `ovf_val` | read only | I32 | `[262144]` |
| `ovf_cnt` | read only, `constant` space | U32 | `[1]` |
| `ht_key` | write only, zero-init before launch | U32 | `[524288]` |
| `ht_val` | write only, zero-init before launch | I32 | `[524288]` |
| `ovf_bloom` | write only, zero-init before launch | U32 | `[4096]` |
| `ht_stat` | write only, zero-init before launch | U32 | `[1]` |

Finalize shared BF16 graph (8 buffers, params `MoeRotRouterGateParams { m_rows }` at slot 8): `y_acc` I32 `[M, 2048]`, `ht_key` U32 `[524288]`, `ht_val` I32 `[524288]`, `ovf_bloom` U32 `[4096]`, `ht_stat` U32 `[1]` (`constant` space), `shared` BF16 `[M, 2048]`, `gate` BF16 `[M]`, `y` BF16 `[M, 2048]`. The finalize F32 graph has the same inputs without `shared` and `gate`, an F32 `y`, and params at slot 6. `y_acc`, `shared` and `y` need 16-byte aligned base byte offsets. Core tile: `m = 1, n = 8, k = 2048` (`TILES_DET5`).

## Parts that can be swapped

| Slot | What it must provide | Owner of the list |
|---|---|---|
| `in` (build) | Empty marker; buffers are declared by the node operands | `groups/nax_int8/src/graphs.zig` |
| `store` (build) | Empty marker | Same file |
| `in` (finalize) | `kKOut`, `kVecW` | Same file |
| `in` epilogue | `kWithShared` | Same file |
| `store` (finalize) | `kOutIsBf16` | Same file |

`MAP_SLOTS_DET5_BUILD`, `MAP_SLOTS_DET5_FIN_BF16` and `MAP_SLOTS_DET5_FIN_F32` in `src/graphs.zig` give the slot contracts; operand constraint sets `DET5_OPERAND_CONSTRAINTS` allow up to 12 buffers. The constants `TNX_DET5_*` default in the header and match `graphs.zig` (`DET5_HT_SIZE = 524288`, `DET5_MAX_OVF = 262144`, `DET5_BLOOM_WORDS = 4096`, `DET5_MAX_PROBE = 128`, `DET5_HASH_MUL = 2654435761`, `DET5_K_OUT = 2048`, `DET5_VEC_W = 8`). `build.zig` passes every `.qkh.hpp` file under `groups/` to the generator.

## Dispatch

- Build table: grid `(DET5_MAX_OVF / 256, 1, 1)` = `(1024, 1, 1)`, threadgroup `(256, 1, 1)`. No scalar params (`!abi.hasParamsBinding()` asserted at comptime). Threadgroup memory 0 bytes.
- Finalize: grid `(1, m_rows, 1)`, threadgroup `(DET5_K_OUT / DET5_VEC_W, 1, 1)` = `(256, 1, 1)`. Threadgroup memory 0 bytes.
- Chips: Metal 4.0 (uses `metal::atomic_*` and `simd_broadcast`). `encodeMoeDet5BuildTable`, `encodeMoeDetI32FinDet5SharedBf16` and `encodeMoeDetI32FinDet5F32` in `groups/nax_int8/src/moe_det5_finalize.zig` refuse a non-Metal device and check SIMD width 32 and at least 256 threads per threadgroup.
- Ordering: callers zero-initialise the four table outputs and place `enc.memoryBarrierBuffers()` before `encodeMoeDet5BuildTable`, and another after it before finalize. `DET5_BUILD_TABLE_CONTRACT`, `DET5_FIN_SHARED_BF16_CONTRACT` and `DET5_FIN_F32_CONTRACT` validate shapes, dtypes, alignment and aliasing first.

## Exactness

- Math mode: `mlx_safe` (`resolveGraphMathMode` in `tools/turbonax_fusion_gen.zig`).
- Build table: hash key is `idx + 1`; slot is `(key * 2654435761) & (524288 - 1)`, linear probe up to 128 slots. `ovf_val` is added to `ht_val[slot]` with `atomic_fetch_add`. The bloom bit is `(idx >> 2) & 131071`. `ht_stat[0]` bit 0 marks "built", bit 1 marks overflow (`cnt > 262144` or probe failed).
- Finalize: `f = float(y_acc) * 2^-22` (INV_Q22 = `2.384185791015625e-7f`). If `ht_stat[0] & 2`, every element becomes the canonical qNaN `0x7fc00000`. Otherwise each element with a set bloom bit probes the table and, on a key hit, adds `fma(float(ht_val[slot]), 32.0f, f)`. Shared path adds `shared * sigmoid(gate)` with `metal::fma`; `gate` sigmoid is computed once per row on lane 0 and broadcast.
- Header states op-for-op match with `FUSED_MOE_MODE == 46` (`L154`), `FUSED_MOE_MODE == 45` with `DET_I32_MODE == 5` (`L158`, `L316`) in `src/w8a8/hint8_moe_fused.metal`.

## Tests

- `gpu-moe-det5-parity: served-dispatch PR9 DET5 build_table & finalize 3-row bit-exact + oracles + GPU mutants` and `gpu-moe-det5-abba: served-dispatch PR9 DET5 build_table & finalize 3-row bit-exact + paired A/B/B/A` in `tests/gpu_served_dispatch_gate.zig`; they call `runMoeDet5FinalizePerRowVerification` in `tests/gpu_moe_det5_finalize_gate.zig`.
- `runMoeDet5FinalizeHostContractTests` in `tests/gpu_moe_det5_finalize_gate.zig`, called from `host: generated served-dispatch table invariants and coverage accounting` in `tests/gpu_served_dispatch_gate.zig`.
- `moe_det5_finalize: ABI slots, zero-param build_table, and fail-closed contracts` in `groups/nax_int8/src/moe_det5_finalize.zig`.
- Zero-overhead AIR proofs `nax_int8_moe_det5_build_table` and `nax_int8_moe_det_i32_fin_det5_shared_k2048_v8_bf16`, and the all-shader AIR lint, in `tools/turbonax_air_check.zig`. The build table shader has a budget of one `i32` alloca for the compare-exchange expected value.

## Limits

- Fixed sizes only: `K_OUT = 2048`, `VEC_W = 8`, `HT_SIZE = 524288`, `MAX_OVF = 262144`, `BLOOM_WORDS = 4096`, `MAX_PROBE = 128` (`static_assert` in the header).
- `M` must be 1 to `DET5_MAX_M` (65536).
- `cnt == 0` in build table leaves all outputs untouched. Outputs must be zero-initialised by the caller; the kernel never clears them.
- Only the three listed graphs exist; there is no F32-with-shared or BF16-without-shared graph.
- Metal only.
