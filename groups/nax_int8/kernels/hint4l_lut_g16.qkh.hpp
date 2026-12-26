// SPDX-License-Identifier: Apache-2.0
// Single-owner HINT4L G16 INT8 quantization lookup table (`TNX_HINT4_LUT_G16_I8[256]`)
// shared across `groups/nax_int8/kernels/` (matches `src/hint4l/lut.metal::HINT4_LUT_G16`
// and `src/hint4l/moe.zig` byte-for-byte).

#ifndef TNX_HINT4_LUT_G16_QKH_HPP
#define TNX_HINT4_LUT_G16_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
constant int8_t TNX_HINT4_LUT_G16_I8[256] = {
     -36,  -27,  -21,  -16,  -12,   -9,   -5,   -2,    2,    5,    9,   12,   16,   21,   27,   36,
     -42,  -32,  -25,  -19,  -14,  -10,   -6,   -2,    2,    6,   10,   14,   19,   25,   32,   42,
     -48,  -36,  -28,  -22,  -16,  -11,   -7,   -2,    2,    7,   11,   16,   22,   28,   36,   48,
     -54,  -41,  -32,  -25,  -19,  -13,   -8,   -3,    3,    8,   13,   19,   25,   32,   41,   54,
     -60,  -45,  -35,  -28,  -21,  -14,   -9,   -3,    3,    9,   14,   21,   28,   35,   45,   60,
     -66,  -50,  -39,  -30,  -23,  -16,   -9,   -3,    3,    9,   16,   23,   30,   39,   50,   66,
     -72,  -55,  -43,  -33,  -25,  -17,  -10,   -3,    3,   10,   17,   25,   33,   43,   55,   72,
     -78,  -59,  -46,  -36,  -27,  -19,  -11,   -4,    4,   11,   19,   27,   36,   46,   59,   78,
     -83,  -64,  -50,  -39,  -29,  -20,  -12,   -4,    4,   12,   20,   29,   39,   50,   64,   83,
     -90,  -68,  -54,  -42,  -31,  -22,  -13,   -4,    4,   13,   22,   31,   42,   54,   68,   90,
    -100,  -71,  -57,  -44,  -33,  -23,  -14,   -5,    5,   14,   23,   33,   44,   57,   71,  100,
     -94,  -78,  -61,  -47,  -35,  -25,  -15,   -5,    5,   15,   25,   35,   47,   61,   78,   94,
    -110,  -76,  -64,  -50,  -37,  -26,  -15,   -5,    5,   15,   26,   37,   50,   64,   76,  110,
    -104,  -84,  -68,  -53,  -40,  -28,  -16,   -5,    5,   16,   28,   40,   53,   68,   84,  104,
    -117,  -88,  -73,  -56,  -42,  -29,  -17,   -6,    6,   17,   29,   42,   56,   73,   88,  117,
    -127,  -91,  -75,  -58,  -44,  -31,  -18,   -6,    6,   18,   31,   44,   58,   75,   91,  127
};

namespace qs_hooks {

/// Single-owner HINT4L-G16 chunk16 unpack helper shared across Coop Stage-1 and Stage-2
/// inline 4-bit weight hooks (unpacks 16 packed 4-bit nibbles from `pw` using LUT row `m4`
/// into 16 `int8_t` bytes packed as `uint4`).
static QS_DEVICE QS_FORCEINLINE uint4 tnx_hint4l_g16_unpack_chunk16(uint2 pw, uint m4) {
    const constant int8_t* lut = ::TNX_HINT4_LUT_G16_I8 + (m4 << 4);
    const uint a = pw.x;
    const uint b = pw.y;
    const uint p0 =
        uint(uchar(lut[a & 0xFu])) |
        (uint(uchar(lut[(a >> 4) & 0xFu])) << 8) |
        (uint(uchar(lut[(a >> 8) & 0xFu])) << 16) |
        (uint(uchar(lut[(a >> 12) & 0xFu])) << 24);
    const uint p1 =
        uint(uchar(lut[(a >> 16) & 0xFu])) |
        (uint(uchar(lut[(a >> 20) & 0xFu])) << 8) |
        (uint(uchar(lut[(a >> 24) & 0xFu])) << 16) |
        (uint(uchar(lut[(a >> 28) & 0xFu])) << 24);
    const uint p2 =
        uint(uchar(lut[b & 0xFu])) |
        (uint(uchar(lut[(b >> 4) & 0xFu])) << 8) |
        (uint(uchar(lut[(b >> 8) & 0xFu])) << 16) |
        (uint(uchar(lut[(b >> 12) & 0xFu])) << 24);
    const uint p3 =
        uint(uchar(lut[(b >> 16) & 0xFu])) |
        (uint(uchar(lut[(b >> 20) & 0xFu])) << 8) |
        (uint(uchar(lut[(b >> 24) & 0xFu])) << 16) |
        (uint(uchar(lut[(b >> 28) & 0xFu])) << 24);
    return uint4(p0, p1, p2, p3);
}

/// Decodes 4 packed 4-bit weights (`w16`, bits `0..15`) from HINT4L-G16 LUT row `m4` (`0..15`)
/// into 4 packed `int8_t` bytes in a `uint32_t`.
static QS_DEVICE QS_FORCEINLINE uint tnx_hint4l_g16_decode4(uint m4, uint w16) {
    const constant int8_t* lut = ::TNX_HINT4_LUT_G16_I8 + (m4 << 4);
    return uint(uchar(lut[w16 & 0xFu])) |
           (uint(uchar(lut[(w16 >> 4) & 0xFu])) << 8) |
           (uint(uchar(lut[(w16 >> 8) & 0xFu])) << 16) |
           (uint(uchar(lut[(w16 >> 12) & 0xFu])) << 24);
}

/// 4-shuffle (`XOR 8` + `XOR 1`) register-direct transpose of 4 coalesced `uint4` loads
/// (`64 B = 128` 4-bit weights = 4 `BK=32` slices) across the 4 lanes sharing `fm`.
static QS_DEVICE QS_FORCEINLINE uint4 tnx_hint4l_regdir_transpose4(uint4 pw, bool b3, bool b0) {
    const uint ex_lo = metal::simd_shuffle_xor(b3 ? pw.x : pw.y, ushort(8));
    const uint ex_hi = metal::simd_shuffle_xor(b3 ? pw.z : pw.w, ushort(8));
    const uint p01_lo = b3 ? ex_lo : pw.x;
    const uint p01_hi = b3 ? ex_hi : pw.z;
    const uint p23_lo = b3 ? pw.y : ex_lo;
    const uint p23_hi = b3 ? pw.w : ex_hi;
    const uint own01 = b0 ? ((p01_lo >> 16) | (p01_hi & 0xFFFF0000u))
                          : ((p01_lo & 0xFFFFu) | (p01_hi << 16));
    const uint snd01 = b0 ? ((p01_lo & 0xFFFFu) | (p01_hi << 16))
                          : ((p01_lo >> 16) | (p01_hi & 0xFFFF0000u));
    const uint rcv01 = metal::simd_shuffle_xor(snd01, ushort(1));
    const uint own23 = b0 ? ((p23_lo >> 16) | (p23_hi & 0xFFFF0000u))
                          : ((p23_lo & 0xFFFFu) | (p23_hi << 16));
    const uint snd23 = b0 ? ((p23_lo & 0xFFFFu) | (p23_hi << 16))
                          : ((p23_lo >> 16) | (p23_hi & 0xFFFF0000u));
    const uint rcv23 = metal::simd_shuffle_xor(snd23, ushort(1));
    return uint4(b0 ? rcv01 : own01, b0 ? own01 : rcv01,
                 b0 ? rcv23 : own23, b0 ? own23 : rcv23);
}

} // namespace qs_hooks
#endif

#endif // TNX_HINT4_LUT_G16_QKH_HPP
