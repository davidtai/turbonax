# hint4v2_halfbits_decode

Single-owner HINT4v2 half-bits 4-bit weight decoder and scale/shift parameter header (`groups/nax_int8/kernels/hint4v2_halfbits_decode.qkh.hpp`).

It is a shared helper header, not a core or graph node, so it has no slot. Kernels pull it in with `#include "nax_int8/hint4v2_halfbits_decode.qkh.hpp"`, which `turbonax-fusion-gen` inlines once per shader via `resolveLocalIncludes`.

## Structs (`namespace qs_hooks`)

- `HalfBitsDecode`:
  - `decode8_scale(w, s, wa, wb)` — decodes 8 packed 4-bit codes (`u32`) with scale `s` to two `float4` vectors of rounded integer levels in `[-127, 127]`.
  - `decode8_scale_shift(w, s, d, wa, wb)` — same with additive shift `d` via `metal::rint(metal::fma(float4(half4), s, d))`.
  - `decode16_scale_shift(pw, s, d, w0, w1, w2, w3)` — decodes a 16-weight chunk (`uint2`) to four `float4` vectors.
  - `decode8_scale_shift_bf16_u4(w, s, d)` — decodes 8 packed codes to 8 `bfloat` values packed in `uint4` for BF16 NAX threadgroup tiles.
  - `unpack_chunk16_scale_shift_i8(pw, s, d)` — decodes 16 packed codes to 16 `int8_t` bytes packed in `uint4` for NAX INT8 threadgroup tiles.
- `Hint4v2S16D1Params` (`kMs8Bit = false`): `halfbits-s384-o192-b11` (16 scales x 1 shift, 4.375 bpw).
- `Hint4v2S4D4Params` (`kMs8Bit = false`): `halfbits-s384-o192-ns4-nd4-b3-d08-rel` (4 scales x 4 shifts, 4.375 bpw, `u64` `[E, N, K/256]`).
- `Hint4v2S16D16Params` (`kMs8Bit = true`): `halfbits-s384-o192-ns16-nd16-b13-d18-abs` (16 scales x 16 shifts, 4.625 bpw, `u8` `[E, N, K/16]`).
