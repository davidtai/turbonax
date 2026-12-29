// SPDX-License-Identifier: Apache-2.0
// Single-owner HINT4v2 half-bits 4-bit weight decoders and scale/shift parameter formulas.
//
// Shared across:
//   - Unified MoE decode/verify (`moe_unified_decode_core.qkh.hpp`, M = 1..16)
//   - Hybrid W4A16 BF16 prompt Cold/Hot S1 & S2 (`hint4l_moe_{grouped,hot}_s{1,2}_*.qkh.hpp`, M = 17..511)
//   - Inline 4-bit Coop B256 NAX INT8 prompt S1 & S2 (`moe_coop_stage{1,2}_*.qkh.hpp`, M = 512..7168)
//
// All helpers live as `static QS_DEVICE QS_FORCEINLINE` methods inside zero-size tag structs
// in `namespace qs_hooks` so untouched sibling graphs emit zero `-Wunneeded-internal-declaration`
// warnings and preserve byte-identical LLVM AIR.

#ifndef TNX_HINT4V2_HALFBITS_DECODE_QKH_HPP
#define TNX_HINT4V2_HALFBITS_DECODE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

/// Shared half-bits 4-bit code unpackers (2 codes per 32-bit integer op).
/// A 4-bit code has sign in bit 3 and 3-bit magnitude `t` in bits `0..2`; `t * 384 + 192`
/// forms the bits of an IEEE half whose exponent spaces the 8 magnitudes non-uniformly.
/// Every rounded level lies in `[-127, +127]`, which is exact in `int8_t`, `bfloat`, and `float`.
struct HalfBitsDecode {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE void decode8_scale(
        uint w, float s, thread metal::float4& wa, thread metal::float4& wb
    ) {
        const uint4 t = uint4(w) >> uint4(0u, 4u, 8u, 12u);
        const uint4 h = ((t & 0x00070007u) * 384u + 0x00C000C0u) | ((t & 0x00080008u) << 12u);
        wa = metal::rint(metal::float4(as_type<metal::half4>(metal::ushort4(h))) * s);
        wb = metal::rint(metal::float4(as_type<metal::half4>(metal::ushort4(h >> 16u))) * s);
    }

    static QS_DEVICE QS_FORCEINLINE void decode8_scale_shift_i4(
        uint w, float s, float d, thread metal::int4& ia, thread metal::int4& ib
    ) {
        const uint4 t = uint4(w) >> uint4(0u, 4u, 8u, 12u);
        const uint4 h = ((t & 0x00070007u) * 384u + 0x00C000C0u) | ((t & 0x00080008u) << 12u);
        ia = metal::int4(metal::rint(metal::fma(metal::float4(as_type<metal::half4>(metal::ushort4(h))), s, d)));
        ib = metal::int4(metal::rint(metal::fma(metal::float4(as_type<metal::half4>(metal::ushort4(h >> 16u))), s, d)));
    }

    static QS_DEVICE QS_FORCEINLINE void decode8_scale_shift(
        uint w, float s, float d, thread metal::float4& wa, thread metal::float4& wb
    ) {
        metal::int4 ia, ib;
        decode8_scale_shift_i4(w, s, d, ia, ib);
        wa = metal::float4(ia);
        wb = metal::float4(ib);
    }

    static QS_DEVICE QS_FORCEINLINE void decode16_scale_shift(
        uint2 pw, float s, float d,
        thread metal::float4& w0, thread metal::float4& w1,
        thread metal::float4& w2, thread metal::float4& w3
    ) {
        decode8_scale_shift(pw.x, s, d, w0, w1);
        decode8_scale_shift(pw.y, s, d, w2, w3);
    }

    /// Decodes 8 packed 4-bit weights (`w`) to 8 `bfloat` values packed in `uint4`
    /// for BF16 NAX threadgroup staging (exact since `[-127, +127]` integers are exact in BF16,
    /// and the `int4` step guarantees `+0.0` sign matching INT8 unpack/quantizer tables).
    static QS_DEVICE QS_FORCEINLINE uint4 decode8_scale_shift_bf16_u4(uint w, float s, float d) {
        metal::float4 wa, wb;
        decode8_scale_shift(w, s, d, wa, wb);
        const metal::vec<bfloat, 4> ba = metal::vec<bfloat, 4>(wa);
        const metal::vec<bfloat, 4> bb = metal::vec<bfloat, 4>(wb);
        return uint4(as_type<uint2>(ba), as_type<uint2>(bb));
    }

    /// Decodes 16 packed 4-bit weights (`pw`) to 16 signed `int8_t` bytes packed in `uint4`
    /// for NAX INT8 threadgroup staging (exact since `[-127, +127]` integers fit in `int8_t`).
    static QS_DEVICE QS_FORCEINLINE uint4 unpack_chunk16_scale_shift_i8(uint2 pw, float s, float d) {
        metal::int4 i0, i1, i2, i3;
        decode8_scale_shift_i4(pw.x, s, d, i0, i1);
        decode8_scale_shift_i4(pw.y, s, d, i2, i3);
        return uint4(
            as_type<uint>(metal::char4(i0)),
            as_type<uint>(metal::char4(i1)),
            as_type<uint>(metal::char4(i2)),
            as_type<uint>(metal::char4(i3))
        );
    }
#endif
};

/// HINT4v2 (16s x 1d, 4.375 bpw, `halfbits-s384-o192-b11`): 4-bit packed `u64` selector `m` in `0..15`.
struct Hint4v2S16D1Params {
    QS_STATIC_CONSTEXPR bool kMs8Bit = false;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE float decode_s(uint sel) {
        constexpr float kScale = 126.8f / 26.0f / (3712.0f / 16777216.0f);  // half(7 * 384 + 192) = 3712 / 2^24
        return float(sel + 11u) * kScale;
    }
#endif
};

/// HINT4v2 (4s x 4d, 4.375 bpw, `halfbits-s384-o192-ns4-nd4-b3-d08-rel`):
/// 4-bit packed `u64` selector (`[E, N, K/256]`): low 2 bits = scale `m` in `0..3`, high 2 bits = shift `k` in `0..3`.
/// Exact FMA order verified against all 256 `(sel, code)` f64 levels (0 mismatches, min tie margin 4.38e-3).
struct Hint4v2S4D4Params {
    QS_STATIC_CONSTEXPR bool kMs8Bit = false;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE void decode_sd(uint sel, thread float& s, thread float& d) {
        constexpr float kScale = 0x1.597984p+16f;
        constexpr float kShift = 0x1.0b2ac6p-1f;
        const float s_int = float((sel & 3u) + 3u);
        const float k_int = metal::fma(float(sel >> 2u), 2.0f, -3.0f);
        s = s_int * kScale;
        d = (s_int * k_int) * kShift;
    }
#endif
};

/// HINT4v2 (16s x 16d, 4.625 bpw, `halfbits-s384-o192-ns16-nd16-b13-d18-abs`):
/// 8-bit `u8` selector (`[E, N, K/16]`): low 4 bits = scale `m` in `0..15`, high 4 bits = shift `k` in `0..15`.
/// Exact FMA order verified against all 4096 `(sel, code)` f64 levels (0 mismatches, min tie margin 2.59e-4).
struct Hint4v2S16D16Params {
    QS_STATIC_CONSTEXPR bool kMs8Bit = true;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE void decode_sd(uint sel, thread float& s, thread float& d) {
        constexpr float kScale = 0x1.0f06b0p+14f;
        constexpr float kShift = 0x1.4a1c1ep+0f;
        s = float((sel & 0xFu) + 13u) * kScale;
        d = metal::fma(float(sel >> 4u), 2.0f * kShift, -15.0f * kShift);
    }
#endif
};

} // namespace qs_hooks

#endif // TNX_HINT4V2_HALFBITS_DECODE_QKH_HPP
