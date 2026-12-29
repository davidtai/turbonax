# hint4v2_unpack_core

Composable Metal 4.0 HINT4v2 scale+shift 4-bit to INT8 unpack core (`groups/nax_int8/kernels/hint4v2_unpack_core.qkh.hpp`) for large prefill steps (`M = 5121..18432`) paired with `encodeMoeCoopStage1DirectB256` and `encodeMoeCoopStage2Det5B256`.

Ported directly from `Hint4lUnpackG16U64Core` (`UNPACK_V4=3`), replacing only the 8 KiB LUT unpack with `qs_hooks::HalfBitsDecode::unpack_chunk16_scale_shift_i8` from `nax_int8/hint4v2_halfbits_decode.qkh.hpp`:

- Zero threadgroup memory (`0 B`), zero barriers, zero private stack allocas.
- `Hint4v2S4D4UnpackLoader` (`u64` `[total_rows, K / 256]`, 8B-aligned, `simd_shuffle` `uint2` broadcast).
- `Hint4v2S16D16UnpackLoader` (`u8` `[total_rows, K / 16]`, 16B-aligned, coalesced `uchar` loads).
- Supports optional `grid_blocks > 0` persistent grid-stride cap for co-scheduled prefill overlap.
- Zig dispatcher: `encodeHint4v2Unpack` / `encodeHint4v2UnpackWithPso` in `groups/nax_int8/src/hint4v2_unpack.zig`.
