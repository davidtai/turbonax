# hint4v2_lut_s16d16

Single-owner 4 KiB exact INT8 lookup table (`TNX_HINT4V2_S16D16_LUT_U8[4096]`) and decode helper (`qs_hooks::tnx_hint4v2_s16d16_decode4`) for HINT4v2 (16s x 16d, `hint4v2-g16-m8`) register-direct MoE kernels.

## Where it is used

Included with `#include "nax_int8/hint4v2_lut_s16d16.qkh.hpp"` by:
- `groups/nax_int8/kernels/hint4l_moe_regdirect_s1_core.qkh.hpp` (`Hint4v2S16D16MoeRegdirectS1Loader`)
- `groups/nax_int8/kernels/hint4l_moe_regdirect_s2_core.qkh.hpp` (`Hint4v2S16D16MoeRegdirectS2Loader`)

Declared `static constant` so untouched HINT4L shaders dead-code-eliminate the table completely with zero LLVM AIR difference.

## Layout & Numerics

- `TNX_HINT4V2_S16D16_LUT_U8[4096]` (`uchar`, 16-byte aligned, 4 KiB): indexed by `(sel << 4) | code`, where `sel` is the 8-bit G16M8 selector (`0..255`) and `code` is the 4-bit weight nibble (`0..15`).
- Each byte stores the bit pattern of `int8_t(rint(fma(float(half(code)), s, d)))` from `Hint4v2S16D16Params::decode_sd` and `HalfBitsDecode::decode8_scale_shift_raw` (0-ULP bit-exact across all 4,096 `(sel, code)` pairs).
- `tnx_hint4v2_s16d16_decode4(sel8_off, w16)` unpacks 4 packed 4-bit codes into 4 signed INT8 bytes packed in a `uint`.
