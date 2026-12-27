# nax_int8_luts

This header is a set of constant lookup tables and two small helper groups (the FWHT sign helpers and the FP32-to-FP16 converters). It has no core, no hook and no slot. It defines the HINT4L G16 table `qs_hint4_lut_g16[256]`, the HINT4M G32 table `qs_hint4_lut_g32[256]`, the MXFP4 tables `qs_mxfp4_e2m1_x2_i8[16]` and `qs_mxfp4_byte_to_i8x2[256]`, the FWHT sign-bit table `qs_tnx_sign_bits[512]` with `qs_tnx_sign_mask8` and `qs_tnx_sign`, the HINT4XL G16-M8 table `qs_hint4_lut_g16_m8[4096]`, and the FP32-to-FP16 converters `qs_f32_to_f16_rne` and `qs_f16_from_f32_hw`. Each group sits behind its own `#ifndef QS_*_DEFINED` guard. No turbonax graph includes this file; qwen4 adds it to every qwen4 shader.

## Graphs and cores that include it

No `cpp_header` in turbonax names this file and no turbonax kernel `#include`s it. `turbonax-fusion-gen` loads it as a unit (every `.qkh.hpp` under `groups/`), but no graph pulls it in.

qwen4 uses it from the turbonax dependency:

- `build.zig:153` passes `groups/nax_int8/kernels/nax_int8_luts.qkh.hpp` to `qwen4-fusion-gen`.
- `tools/qwen4_fusion_gen.zig:170-173` appends the file to every qwen4 shader after `qs_kernel.h`. When `qs_kernel.h` already contains `qs_hint4_lut_g16`, it first defines `QS_HINT4_LUT_G16_DEFINED`, `QS_HINT4_LUT_G32_DEFINED`, `QS_MXFP4_E2M1_X2_I8_DEFINED` and `QS_MXFP4_BYTE_TO_I8X2_DEFINED`, so only the sign-bit table, `qs_hint4_lut_g16_m8` and the FP16 converters come from this file.
- `tools/qwen4_fusion_gen.zig:250-251` (`emitHint4LutConst`) parses `qs_hint4_lut_g16[256]` and `qs_hint4_lut_g16_m8[4096]` out of the file text and writes them as Zig constants into `qwen4_fusion_generated.zig`, so the CPU decoder uses the same values.

```mermaid
flowchart LR
  luts["nax_int8_luts.qkh.hpp"]
  gen["qwen4-fusion-gen<br/>(appends to every shader;<br/>emitHint4LutConst)"]
  subgraph G["graph qwen4_ple_gather_dev_hint4xl"]
    in["in slot<br/>node_ple_device_ids_loader"]
    core["PleGatherCore"]
    st["store slot<br/>PleDecodeHint4xlG16M8Store<br/>reads qs_hint4_lut_g16_m8"]
    in --> core --> st
  end
  zig["qwen4_fusion_generated.zig<br/>qs_hint4_lut_g16, qs_hint4_lut_g16_m8"]
  cpu["src/shared/ple_storage.zig<br/>decodePleRowBf16"]
  luts --> gen
  gen --> st
  gen --> zig --> cpu
```

`PleDecodeHint4xlG16M8Store` (`groups/qwen4_model/kernels/ple_gather.qkh.hpp:218`) is the store of `qwen4_ple_gather_host_hint4xl` and `qwen4_ple_gather_dev_hint4xl`. `PleDecodeHint4lG16Store` (`:165`) reads `qs_hint4_lut_g16`, which in a qwen4 shader comes from `qs_kernel.h` because of the guards above.

## Inputs and outputs

| Name | Kind | Type | Shape | Layout |
|---|---|---|---|---|
| `qs_hint4_lut_g16` | table | `int8_t` | `[256]` | Index `(m4 << 4) \| nibble`; 16 rows of 16 signed codes. |
| `qs_hint4_lut_g32` | table | `int8_t` | `[256]` | Same layout for HINT4M G32. |
| `qs_mxfp4_e2m1_x2_i8` | table | `int8_t` | `[16]` | E2M1 code to `2 * value`: 0, 1, 2, 3, 4, 6, 8, 12 and their negatives. |
| `qs_mxfp4_byte_to_i8x2` | table | `ushort` | `[256]` | Byte `(hi << 4) \| lo` to low byte `e2m1_x2[lo]`, high byte `e2m1_x2[hi]`. |
| `qs_tnx_sign_bits` | table | `uint32_t` | `[512]` | One sign bit per `k` in 0 to 16383 (bit set means -1.0). |
| `qs_tnx_sign_mask8(k0)` | function | `qs_u32` | 8 bits | Table read when `k0 + 8 <= 16384` and `k0 % 8 == 0`, else `qs_fwht::splitmix_sign_mask8(k0)`. |
| `qs_tnx_sign(k)` | function | `float` | scalar | Table read when `k < 16384`, else `qs_fwht::splitmix64_sign(k)`. |
| `qs_hint4_lut_g16_m8` | table | `int8_t` | `[4096]`, 16-byte aligned | 256 rows of 16 codes, index `(row << 4) + code`. The comment pins `g16-m8-v1` with SHA-256 `5cce5a5b...fdccafc`. |
| `qs_f32_to_f16_rne(v)` | function | `qs_f16` | scalar | Bit-level FP32 to FP16, round to nearest even. |
| `qs_f16_from_f32_hw(v)` | function | `qs_f16` | scalar | `half(v)` on Metal, `qs_f32_to_f16_rne` on the host. |

On Metal the tables are `constant` arrays; on the host they are `static constexpr`.

## Parts that can be swapped

There is no slot. A shader that needs one of these symbols includes or appends this file. A shader that already has a symbol from `qs_kernel.h` must define the matching `QS_*_DEFINED` macro first, as `qwen4_fusion_gen.zig` does.

## Used by

- turbonax: no graph and no kernel.
- qwen4: every qwen4 shader (appended by `qwen4-fusion-gen`); in kernel code, `PleDecodeHint4xlG16M8Store` (`groups/qwen4_model/kernels/ple_gather.qkh.hpp:255`); on the CPU, `decodePleRowBf16` in `src/shared/ple_storage.zig` (`:237` and `:250`, through the constants at `:30-31`).
- No qwen4 file uses `qs_tnx_sign_bits`, `qs_tnx_sign_mask8`, `qs_tnx_sign`, `qs_f32_to_f16_rne` or `qs_f16_from_f32_hw`.

## Callers

No Zig dispatcher encodes this file. Its consumers are build-time:

- turbonax: none. `tests/gpu_qwen4_staging_ports_gate.zig:155` embeds a SHA-256-pinned copy from turbonax `b07cbc0f` (`tests/data/v1_b07cbc0f/nax_int8_luts.qkh.hpp`), not this file.
- qwen4 production: `build.zig:153`, `tools/qwen4_fusion_gen.zig:173` (every shader), `tools/qwen4_fusion_gen.zig:250-251` (Zig constants), used by `src/shared/ple_storage.zig:30-31` and `groups/qwen4_model/kernels/ple_gather.qkh.hpp:255`.

## Exactness

- The tables are fixed constants, not formulas. `qs_hint4_lut_g16` has the same 256 values as `qs_hint4_lut_g16` in Quicksilver's `qs_kernel.h`.
- `qs_f32_to_f16_rne` keeps NaN quiet with its top payload bits, returns infinity at `|v| >= 0x477ff000` (65520), returns signed zero at `|v| <= 2^-25`, rounds subnormals and normals to nearest even, and lets a mantissa carry into the exponent.
- `qs_tnx_sign_mask8` and `qs_tnx_sign` fall back to the SplitMix64 functions outside the table range, so the result does not depend on the table size. The comment states 0-ULP identity with the SplitMix64 path.
- `qwen4_fusion_gen.zig` reads the CPU copy of the two HINT4 tables from this file, so CPU and GPU decoders share one source.

## Tests

- No turbonax test covers this file.
- qwen4: `qwen4 #53 GPU 0-ULP parity: PleDiskTable (.cached) matches encodePleGatherHost (.resident) across all 4 formats` in `tests/gpu_qwen4_model_parity_test.zig` compares the cached path, which decodes rows on the CPU with `decodePleRowBf16` (`src/shared/ple_storage.zig:953`), with the resident GPU gather for the PLE formats. `tests/spec_ple_test.zig:277` also calls `decodePleRowBf16` as a reference.
- `emitHint4LutConst` fails the qwen4 build with `error.MissingHint4Lut` or `error.MalformedHint4Lut` if a table is missing or does not parse to exactly 256 or 4096 values.

## Limits

- The file comment says "lookup tables for HINT4M (group-32) and lossless OCP MXFP4". The file also holds the G16, G16-M8 and sign-bit tables and the FP16 converters.
- The comment says the guards let the tables "coexist cleanly once upstream qs_kernel.h defines the same symbols". `qs_kernel.h` defines `qs_hint4_lut_g16`, `qs_hint4_lut_g32`, `qs_mxfp4_e2m1_x2_i8` and `qs_mxfp4_byte_to_i8x2` without these guard macros. Appending this file after it works only if the includer defines the macros, as `qwen4_fusion_gen.zig:170-172` does.
- `emitHint4LutConst` finds a table by the text `name[N]` and parses up to the next `};`. A change to the declaration text of `qs_hint4_lut_g16` or `qs_hint4_lut_g16_m8` breaks the qwen4 build.
- The sign-bit table covers `k` below 16384 only; larger `k` uses SplitMix64.
