# hint4l_lut_g16

This header is a shared lookup table and one unpack helper, not a core or a slot node. It defines the 256-entry HINT4L-G16 INT8 code table `TNX_HINT4_LUT_G16_I8` and `qs_hooks::tnx_hint4l_g16_unpack_chunk16`. The table matches `src/hint4l/lut.metal::HINT4_LUT_G16` and `src/hint4l/moe.zig` byte for byte. Three KGDAG cores include it: two call the helper from their weight paths, and one copies the table into threadgroup memory.

## Graph

Not built from the KGDAG yet.

It is a shared constant table, not a core or node, so it has no slot. It is pulled in with `#include "nax_int8/hint4l_lut_g16.qkh.hpp"` (`turbonax-fusion-gen` inlines local includes with `resolveLocalIncludes`), and it fills no slot directly.

```mermaid
flowchart LR
  subgraph A["graphs nax_int8_moe_coop_stage1_hint4l_ko32_f2 / _ko64_f1_b256_bf16"]
    s1in["in slot<br/>MoeCoopStage1Hint4lKo32F2Loader / Ko64F1Loader"]
    s1epi["in epilogue<br/>Stage1Hint4lKOuterWeightHook"]
    s1core["MoeCoopStage1DirectB256Core"]
    s1in --> s1core
    s1epi -.-> s1core
  end
  subgraph B["graphs nax_int8_moe_coop_stage2_det5_rc_b256_hint4l_bm32 / _bm64"]
    s2epi["in epilogue<br/>Stage2Bm32Hint4lPolicyHook / Stage2Bm64Hint4lPolicyHook"]
    s2core["MoeCoopStage2Det5B256Core"]
    s2epi -.-> s2core
  end
  subgraph C["graphs nax_int8_hint4l_moe_gemv_s2_wsum_inline_shared_m1..3_bf16"]
    s2d["Hint4lMoeDecodeS2WsumInlineSharedCore<br/>(reads table directly into threadgroup memory)"]
  end
  lut["hint4l_lut_g16.qkh.hpp<br/>TNX_HINT4_LUT_G16_I8[256]<br/>tnx_hint4l_g16_unpack_chunk16"]
  lut --> s1epi
  lut --> s2epi
  lut --> s2d
```

How each core uses the table:

- `Stage1Hint4lKOuterWeightHook::unpack_dual_bn32` (`moe_coop_stage1_b256_core.qkh.hpp`) calls `tnx_hint4l_g16_unpack_chunk16` for two gate rows and two up rows per K-step and stores the `uint4` results into the threadgroup tiles `wb_g` and `wb_u`.
- `Stage2Hint4lWeightHook::unpack_tile` (`moe_coop_stage2_det5_b256_core.qkh.hpp`) calls the helper four times, for rows `r_local`, `r_local + 32`, `r_local + 64` and `r_local + 96`.
- `Hint4lMoeDecodeS2WsumInlineSharedCore::run` (`hint4l_moe_decode_s2_core.qkh.hpp`) copies the table into threadgroup memory at launch: `lut_tg[tid] = float(TNX_HINT4_LUT_G16_I8[tid])`. It does not call the helper.

## Inputs and outputs

The helper is a device function; the table is a `constant` (Metal address space) array.

| Name | Kind | Type | Shape | Layout |
|---|---|---|---|---|
| `TNX_HINT4_LUT_G16_I8` | `constant` table | `int8_t` | `[256]` | 16 rows of 16 entries. Row `m4` (0 to 15) holds the 16 signed codes for selector value `m4`; index within the row is the 4-bit packed nibble. |
| `pw` (argument) | packed nibbles | `uint2` (64 bits) | 16 nibbles | Low nibble of `pw.x` is output byte 0; the high nibble of `pw.y` is output byte 15. |
| `m4` (argument) | selector | `uint` | 0 to 15 | Same selector stored in the 4-bit metadata field for the 16-value chunk. |
| return | unpacked codes | `uint4` | 16 bytes | `p0` = nibbles 0 to 3 of `pw.x`, `p1` = nibbles 4 to 7 of `pw.x`, `p2` = nibbles 0 to 3 of `pw.y`, `p3` = nibbles 4 to 7 of `pw.y`. |

The table rows are not monotonic in `m4`; row 10 starts at `-100` and row 11 at `-94`. The entries are fixed constants copied from the v1 table, not a formula evaluated here.

## Parts that can be swapped

There is no slot. The file is shared support code. Other kernels that want the same codes may include it instead of declaring a private copy. Several other kernel files declare private copies of the same table in another type instead of using `tnx_hint4l_g16_unpack_chunk16`: `TNX_HINT4_LUT_G16_F32` in `hint4l_moe_decode_s1_core.qkh.hpp`, `TNX_H4_GRP_S1_LUT_G16_F32` in `hint4l_moe_grouped_s1_core.qkh.hpp`, `TNX_H4_GRP_S2_LUT_G16_F32` in `hint4l_moe_grouped_s2_core.qkh.hpp`, `TNX_H4_HOT_S1_LUT_G16_BF16` in `hint4l_moe_hot_s1_ws_bf16_core.qkh.hpp` and `TNX_H4_HOT_S2_LUT_G16_BF16` in `hint4l_moe_hot_s2_ws_bf16_core.qkh.hpp`. `hint4l_moe_decode_s2_core.qkh.hpp` includes this header and copies `TNX_HINT4_LUT_G16_I8` into threadgroup memory. These copies are `constant float` or `constant bfloat` and are not produced by the helper. The generated kernels live in the group's `GRAPHS` list in `groups/nax_int8/src/graphs.zig`; the source unit list is `v2_kernel_units` in `build.zig`, where this file appears as entry `groups/nax_int8/kernels/hint4l_lut_g16.qkh.hpp`.

## Dispatch

- No launch of its own: grid, threadgroup size and threadgroup memory come from the calling core.
- Compile guards: the whole file is inside `#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400`. On other compilers or older Metal the include is empty, so host C++ checks compile the including files without the table.
- This header needs no TNX_* define.
- Chips: Metal 4.0 (the table uses `constant` and the helper is `QS_DEVICE`).

## Exactness

- The unpack is integer only: each nibble indexes the row `m4` and its signed byte is placed in the output byte in ascending order.
- The header states the table matches `src/hint4l/lut.metal::HINT4_LUT_G16` and the `src/hint4l/moe.zig` table byte for byte.
- The two callers that stage the result into threadgroup memory state 0-ULP equivalence with the v1 kernels: Coop Stage-1 `L315` inline path and Coop Stage-2 DET5 `L187`/`L213` inline path, both against their direct int8 forms. `Hint4lMoeDecodeS2WsumInlineSharedCore` states 0-ULP equivalence with v1 `HINT4_MOE_MODE == 3`.
- Math mode of the callers: the inline Coop Stage-1 and Stage-2 graphs are unserved helper graphs, so `resolveGraphMathMode` defaults them to `.mlx_safe`. The decode Stage-2 graphs are served `hint4l_moe_gemv_stage2_wsum_inline_shared` rows in `.mlx_safe`.

## Tests

- No test of the helper alone was found. It is covered by the callers' gates:
  - `gpu-moe-inline-s1-parity: 0-ULP inline 4-bit Coop Stage-1 (f1) M in 512..4096 + boundaries + 2 GPU mutants` in `tests/gpu_moe_inline_s1_gate.zig`.
  - `gpu-moe-inline-s2-parity: 0-ULP inline 4-bit Coop Stage-2 DET5 (bm32 & bm64) + edge rows + boundaries + 3 GPU mutants` in `tests/gpu_moe_inline_s2_gate.zig`.
  - `gpu-moe-inline-crossover-parity: 0-ULP S1 (ko32_f2 + ko64_f1) & S2 (bm64) parity + boundaries + 4 S1 mutants` in `tests/gpu_moe_inline_crossover_gate.zig`.
  - `gpu-hint4l-decode-parity: served-dispatch PR11 HINT4L decode MoE S1(M=1..3)+S2(M=1..3) 6-row bit-exact + GPU mutants` in `tests/gpu_served_dispatch_gate.zig`.
- The all-shader AIR lint in `tools/turbonax_air_check.zig` compiles the seven generated shaders that include this header.

## Limits

- The table is 256 signed bytes, one value per 4-bit nibble, so codes are in -127 to 127. A nibble pattern cannot produce a value outside the table.
- The helper unpacks exactly 16 codes from 64 bits (`uint2`); there is no 32-value form here.
- The helper exists only under Metal 4.0. Other backends do not get the table from this header.
