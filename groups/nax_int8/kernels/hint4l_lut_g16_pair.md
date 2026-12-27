# hint4l_lut_g16_pair

This header is a shared lookup table and one decode helper, not a core or a slot node. It defines the 4096-entry HINT4L-G16 pair table `TNX_HINT4_LUT_G16_PAIR` and `qs_hooks::tnx_hint4l_g16_decode4_pair`. Each table entry decodes one packed byte, two 4-bit codes, to two INT8 values for one selector row, so the helper decodes four codes with two lookups. The two register-direct HINT4L MoE cores include it. It is the pair form of the 256-entry table in `hint4l_lut_g16.qkh.hpp` (see `hint4l_lut_g16.md`).

## Graphs and cores that include it

Two kernel headers include it with `#include "nax_int8/hint4l_lut_g16_pair.qkh.hpp"`, right after `hint4l_lut_g16.qkh.hpp`: `hint4l_moe_regdirect_s1_core.qkh.hpp` and `hint4l_moe_regdirect_s2_core.qkh.hpp`. `turbonax-fusion-gen` inlines the include once per shader (`resolveLocalIncludes`). The graphs are in `groups/nax_int8/src/legacy_moe_graphs.zig`:

- `nax_int8_hint4l_moe_regdirect_s1_swiglu_bf16` (`L277`), core `Hint4lMoeRegdirectS1Core`. Its `decode_row` lambda calls the helper twice per row.
- `nax_int8_hint4l_moe_regdirect_s2_sorted_bf16` (`L278`), core `Hint4lMoeRegdirectS2Core`. Its macro `TNX_L278_REGDIR_DECODE_ROW_U32_S` calls the helper twice per row.

```mermaid
flowchart LR
  pair["hint4l_lut_g16_pair.qkh.hpp<br/>TNX_HINT4_LUT_G16_PAIR[4096]<br/>tnx_hint4l_g16_decode4_pair"]
  subgraph A["graph nax_int8_hint4l_moe_regdirect_s1_swiglu_bf16"]
    in1["in slot<br/>Hint4lMoeRegdirectS1Loader"]
    c1["Hint4lMoeRegdirectS1Core<br/>decode_row"]
    st1["store slot<br/>Hint4lMoeRegdirectS1Bf16Store"]
    in1 --> c1 --> st1
  end
  subgraph B["graph nax_int8_hint4l_moe_regdirect_s2_sorted_bf16"]
    in2["in slot<br/>Hint4lMoeRegdirectS2Loader"]
    c2["Hint4lMoeRegdirectS2Core<br/>TNX_L278_REGDIR_DECODE_ROW_U32_S"]
    st2["store slot<br/>Hint4lMoeRegdirectS2Bf16Store"]
    in2 --> c2 --> st2
  end
  pair --> c1
  pair --> c2
```

Both cores take a 32-bit word `lh` of eight packed codes and a selector byte `mb`. They decode the low 16 bits with row `mb & 0xF` (`m4_off = (mb & 0xF) << 8`) and the high 16 bits with row `mb >> 4` (`m4_off = (mb & 0xF0) << 4`). The two results go into the right-hand cooperative tensor of a `matmul2d` INT8 multiply.

## Inputs and outputs

The helper is a device function; the table is a `constant` array.

| Name | Kind | Type | Shape | Layout |
|---|---|---|---|---|
| `TNX_HINT4_LUT_G16_PAIR` | `constant` table | `ushort`, 16-byte aligned | `[4096]` (8 KiB) | Index `(m4 << 8) \| b`, where `b = (hi << 4) \| lo` is one packed byte. Value: low byte is the code for nibble `lo` of row `m4`, high byte is the code for nibble `hi`. |
| `m4_off` (argument) | row offset | `uint` | `m4 << 8`, `m4` in 0 to 15 | The caller passes the shifted selector. |
| `w16` (argument) | packed codes | `uint` | bits 0 to 15 used | Four 4-bit codes, nibble 0 in bits 0 to 3. |
| return | decoded codes | `uint` | 4 bytes | Byte `i` is the signed INT8 code of nibble `i`. |

Example: entry 1 (`m4 = 0`, `b = 0x01`) is `0xdce5`: low byte `0xe5` (-27) for nibble 1 and high byte `0xdc` (-36) for nibble 0. These are entries 1 and 0 of row 0 of `qs_hint4_lut_g16`.

## Parts that can be swapped

There is no slot. The file is shared support code for the two register-direct cores. The comment states that only these cores include it "so unrelated shaders stay byte-identical". The 256-entry forms of the same codes are `TNX_HINT4_LUT_G16_I8` (`hint4l_lut_g16.qkh.hpp`) and `qs_hint4_lut_g16` (`qs_kernel.h`, `nax_int8_luts.qkh.hpp`).

## Used by

- No launch of its own: grid, threadgroup and threadgroup memory come from the calling core. Both regdirect cores use 0 bytes of threadgroup memory (`smem_bytes` returns 0 in `Hint4lMoeRegdirectS2Core`; see `hint4l_moe_regdirect_s1_core.md`).
- Zig dispatchers of the calling graphs: `encodeHint4lMoeRegdirectS1` and `encodeHint4lMoeRegdirectS2` in `groups/nax_int8/src/legacy_moe.zig`.
- Compile guards: include guard `TNX_HINT4_LUT_G16_PAIR_QKH_HPP`; the table and helper exist only under `__METAL_VERSION__ >= 400`. On other compilers the include is empty. No `TNX_*` define is needed.

## Callers

Dispatchers: `encodeHint4lMoeRegdirectS1` (`groups/nax_int8/src/legacy_moe.zig:560`) and `encodeHint4lMoeRegdirectS2` (`groups/nax_int8/src/legacy_moe.zig:698`), exported at `groups/nax_int8/src/root.zig:151` and `:153`.

- turbonax tests: `tests/gpu_pkg_d_pack_plugin_rows_gate.zig:2552`, `:2587`, `:4734` (S1) and `:2662`, `:2698`, `:4847` (S2).
- turbonax production and qwen4: none.

No caller outside tests in turbonax main 7ce97898 or qwen4 e7d3741f.

## Exactness

- The decode is integer only: two table reads, each giving two signed bytes, combined as `lo16 | (hi16 << 16)`.
- The header states that `tnx_hint4l_g16_decode4_pair` matches `src/hint4l/moe.zig::h4_decode4_pair` bit for bit.
- Spot checks of rows 0, 1, 10, 11 and 12 match `qs_hint4_lut_g16`: for example row 10 starts with `0x9c9c` (-100, -100) and row 11 with `0xa2a2` (-94, -94).
- Math mode of the callers: both graphs are served rows (`served_base_name` `hint4l_moe_regdirect_s1_swiglu` and `hint4l_moe_regdirect_s2_sorted`) and the gate reads their mode with `servedMathModeChecked`.

## Tests

- No test of the table alone. It is covered by the callers' gates in `tests/gpu_pkg_d_pack_plugin_rows_gate.zig`:
  - `gpu-pkg-d-parity: MoE 6 legacy plugin rows 0-ULP vs verbatim v1 moe metal` runs L277 and L278 at the five served `(M, P, max_tiles)` tuples plus offset views, against v1 kernels compiled with v1's own pair table (`buildH4lPairLutHeader` reads `H4L_PAIR_LUT_HEADER` from v1 `moe.zig`).
  - `gpu-pkg-d-parity: per-core swapped-slot and dropped-last-row/col mutants across all 18 cores` (cores 17 and 18 are the regdirect cores).
  - `gpu-pkg-d-abba: standard microbench speed gate across all 29 legacy plugin rows vs verbatim v1` and `gpu-pkg-d-abba-3rows: focused standard microbench speed gate for L283, L277, L278 (15 rounds)`.
- The all-shader AIR lint in `tools/turbonax_air_check.zig` compiles both shaders.

## Limits

- 16 selector rows only (`m4` 0 to 15); codes are in -127 to 127.
- The helper decodes exactly four codes from 16 bits; callers split a 32-bit word into two calls.
- The table adds 8 KiB of constant data to every shader that includes it.
- Metal 4.0 only. Other backends do not get the table from this header.
