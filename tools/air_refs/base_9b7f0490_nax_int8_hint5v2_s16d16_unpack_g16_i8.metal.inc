
// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 HINT4v2 (16s x 16d) G16 -> INT8 Unpack Core (`Hint4v2UnpackG16Core`).
//
// Exact port of `Hint4lUnpackG16U64Core` (`UNPACK_V4=3`), swapping only the weight decoder to
// `qs_hooks::HalfBitsDecode::unpack_chunk16_scale_shift_i8`:
//   - `s16d16` (`16s x 16d`, 4.625 bpw): `[total_rows, K / 2]` u8 + `[total_rows, K / 16]` u8 (16B-aligned)
//     -> `[total_rows, K]` int8 via coalesced `uchar` selector loads (zero 64-bit shifts).
//
// Zero threadgroup memory (`0 B`), zero barriers, zero private stack allocas, 32 chunks16/thread
// (8192 chunks/TG), software-pipelined `pw_nxt`/`ms_nxt` prefetch, and optional persistent
// `grid_blocks` cap for co-scheduled prefill overlap (`S1: 5121..63488`, `S2: 7169..63488`).
// Grid: `(min(ceil((total_rows * (K / 16)) / 8192), grid_blocks), 1, 1)`, TG: `(256, 1, 1)`.

#ifndef QS_NAX_INT8_HINT4V2_UNPACK_CORE_QKH_HPP
#define QS_NAX_INT8_HINT4V2_UNPACK_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

// SPDX-License-Identifier: Apache-2.0
// Single-owner HINT v2 (HINT2 G8M5, HINT3/HINT4/HINT5/HINT6 G16M8, `b256-plane`) half-bits weight
// decoders and scale/shift parameter formulas.
//
// Reference spec & packed decoder (`davidtai/turbonax#301`):
//   - Formula & hex constants : `tools/quantize/formats/formula_lut.py:141-178` (`verify_f32_fma` `:111-141`)
//       G16M8 (B in {3,4,5,6}):
//         s = float((sel & 15) + b) * kScale
//         d = fma(float(sel >> 4), 2.0f * kShift, -15.0f * kShift)
//         q = rint(fma(h, s, d))
//       G8M5  (B == 2, 4s x 8d, `halfbits-w2-s1792-o1536-ns4-nd8-b3-d44-abs`, `0` `-0.0` pairs):
//         s = float((sel & 3) + 3) * kScale
//         d = fma(float(sel >> 2), 2.0f * kShift, -7.0f * kShift)
//         q = rint(fma(h, s, d))
//   - `b256-plane` code layout: `tools/quantize/formats/block_lut.py:250-275, 345-415`
//       32 * Bits bytes per 256-weight block:
//         B=2 (64 B) : [0..63]  2-bit pair-interleaved lo (`uint`/16w = 2 G8 groups), no hi plane;
//                      mscales split-plane 20 B/256w (4 B aligned): [0..15] 32x4b lo nibbles, [16..19] u32 LE hi bits
//         B=3 (96 B) : [0..63]  2-bit pair-interleaved lo (`uint`/G16), [64..95]  1-bit sign hi (`ushort`/G16)
//         B=4 (128 B): [0..127] 4-bit nibble lo (`uint2`/G16),          no hi plane (locked HINT4 v2)
//         B=5 (160 B): [0..127] 4-bit nibble lo (`uint2`/G16),          [128..159] 1-bit sign hi (`ushort`/G16)
//         B=6 (192 B): [0..127] 4-bit nibble lo (`uint2`/G16),          [128..191] 2-bit pair-interleaved hi (`uint`/G16)
//   - Packed int8 output      : `tools/quantize/hint_v2.py:442-490` (`decode_packed` -> exact `int8`, so zero is `+0.0f`)
//
// Shared across all 10 reused MoE expert cores:
//   - Unified MoE decode/verify (`moe_unified_decode_core.qkh.hpp`, M = 1..16)
//   - Hybrid W4A16 BF16 prompt Cold/Hot S1 & S2 (`hint4l_moe_{grouped,hot}_s{1,2}_*.qkh.hpp`, M = 17..511)
//   - Inline Coop B256 NAX INT8 prompt S1 & S2 (`moe_coop_stage{1,2}_*.qkh.hpp`, M = 512..7168)
//   - Large-prefill UnpackG16 -> INT8 (`hint4v2_unpack_core.qkh.hpp`, M = 5121..63488)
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
    /// Direct f32 decode (zero int4 round-trip) for M=1..16 unified f32 dot products
    /// and direct `char4` INT8 unpack.
    static QS_DEVICE QS_FORCEINLINE void decode8_scale_shift_raw(
        uint w, float s, float d, thread metal::float4& wa, thread metal::float4& wb
    ) {
        const uint4 t = uint4(w) >> uint4(0u, 4u, 8u, 12u);
        const uint4 h = ((t & 0x00070007u) * 384u + 0x00C000C0u) | ((t & 0x00080008u) << 12u);
        wa = metal::rint(metal::fma(metal::float4(as_type<metal::half4>(metal::ushort4(h))), s, d));
        wb = metal::rint(metal::fma(metal::float4(as_type<metal::half4>(metal::ushort4(h >> 16u))), s, d));
    }

    /// Strict `+0.0`-canonical 8-weight f32 decode for strict-IEEE (`-fno-fast-math`) BF16 prompt kernels
    /// (IEEE-754 `(-0.0f) + (+0.0f) == +0.0f`: 1 fadd vs `fptosi+sitofp`).
    static QS_DEVICE QS_FORCEINLINE void decode8_scale_shift(
        uint w, float s, float d, thread metal::float4& wa, thread metal::float4& wb
    ) {
        decode8_scale_shift_raw(w, s, d, wa, wb);
        wa += 0.0f;
        wb += 0.0f;
    }

    /// Strict `+0.0`-canonical 16-weight decode for Cold S1/S2 prompt kernels.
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
    /// and `+ 0.0f` under `-fno-fast-math` guarantees `+0.0` sign matching INT8 unpack/quantizer tables).
    static QS_DEVICE QS_FORCEINLINE uint4 decode8_scale_shift_bf16_u4(uint w, float s, float d) {
        metal::float4 wa, wb;
        decode8_scale_shift(w, s, d, wa, wb);
        const metal::vec<bfloat, 4> ba = metal::vec<bfloat, 4>(wa);
        const metal::vec<bfloat, 4> bb = metal::vec<bfloat, 4>(wb);
        return uint4(as_type<uint2>(ba), as_type<uint2>(bb));
    }

    /// Zero-`rint` exact INT8 pack (`0 / 30,720` diffs vs `char4(rint(fma(h, s, d)))` across
    /// HINT3/4/5/6v2; every pre-round value stays >= 2.2e-5 from `.5` and `fma(..., d + 128.5f)`
    /// lies strictly in `[1.70, 255.30]`). Truncation to `uchar4` + `^ 0x80808080u` recovers the
    /// exact two's-complement `int8_t` with zero `rint` instructions.
    static QS_DEVICE QS_FORCEINLINE uint4 pack_h2_i8_norint(
        uint4 h01, uint4 h23, float s, float d
    ) {
        const float d128 = d + 128.5f;
        return uint4(
            as_type<uint>(metal::uchar4(metal::fma(metal::float4(as_type<metal::half4>(metal::ushort4(h01))), s, d128))),
            as_type<uint>(metal::uchar4(metal::fma(metal::float4(as_type<metal::half4>(metal::ushort4(h01 >> 16u))), s, d128))),
            as_type<uint>(metal::uchar4(metal::fma(metal::float4(as_type<metal::half4>(metal::ushort4(h23))), s, d128))),
            as_type<uint>(metal::uchar4(metal::fma(metal::float4(as_type<metal::half4>(metal::ushort4(h23 >> 16u))), s, d128)))
        ) ^ 0x80808080u;
    }

    /// Decodes 16 packed 4-bit weights (`pw`) to 16 signed `int8_t` bytes packed in `uint4`
    /// for NAX INT8 threadgroup staging without `rint` (`0 / 4,096` diffs vs `char4(rint(...))`).
    static QS_DEVICE QS_FORCEINLINE uint4 unpack_chunk16_scale_shift_i8(uint2 pw, float s, float d) {
        const uint4 t01 = uint4(pw.x) >> uint4(0u, 4u, 8u, 12u);
        const uint4 h01 = ((t01 & 0x00070007u) * 384u + 0x00C000C0u) | ((t01 & 0x00080008u) << 12u);
        const uint4 t23 = uint4(pw.y) >> uint4(0u, 4u, 8u, 12u);
        const uint4 h23 = ((t23 & 0x00070007u) * 384u + 0x00C000C0u) | ((t23 & 0x00080008u) << 12u);
        return pack_h2_i8_norint(h01, h23, s, d);
    }
#endif
};

/// HINT4v2 (16s x 16d, 4.625 bpw, `halfbits-s384-o192-ns16-nd16-b13-d18-abs`):
/// 8-bit `u8` selector (`[E, N, K/16]`): low 4 bits = scale `m` in `0..15`, high 4 bits = shift `k` in `0..15`.
/// Exact FMA order verified against all 4096 `(sel, code)` f64 levels (`tools/quantize/formats/formula_lut.py:106-138`, constants `:141-171`).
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

/// Width-parameterized HINT v2 (`b256-plane`, 16s x 16d) constants & bit-plane layout descriptors.
/// Exact per-width specs & constants from `tools/quantize/formats/formula_lut.py:141-171`
/// (`HINT{3,4,5,6}V2_TABLE`, `HINT_V2_CONSTANTS_HEX`) and `block_lut.py:345-370`.
template <qs_u32 Bits>
struct HintV2Params;

template <>
struct HintV2Params<2u> {
    QS_STATIC_CONSTEXPR qs_u32 kBits = 2u;
    QS_STATIC_CONSTEXPR qs_u32 kBlockBytes = 64u;
    QS_STATIC_CONSTEXPR qs_u32 kMsBlockBytes = 20u;
    QS_STATIC_CONSTEXPR qs_u32 kStep = 1792u;
    QS_STATIC_CONSTEXPR qs_u32 kOffPair = 0x06000600u; // 1536 packed into 2 x u16 (subnormal-free exp in {1,3})
    QS_STATIC_CONSTEXPR qs_u32 kBOff = 3u;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    /// Exact FMA order matching `tools/quantize/formats/formula_lut.py:111-149` (`verify_f32_fma`: 0/128 diffs, 0 `-0.0` pairs).
    static QS_DEVICE QS_FORCEINLINE void decode_sd(uint sel, thread float& s, thread float& d) {
        constexpr float kScale = 0x1.77b426p+15f;
        constexpr float kShift = 0x1.623c24p+2f;
        s = float((sel & 3u) + kBOff) * kScale;
        d = metal::fma(float(sel >> 2u), 2.0f * kShift, -7.0f * kShift);
    }
#endif
};

template <>
struct HintV2Params<3u> {
    QS_STATIC_CONSTEXPR qs_u32 kBits = 3u;
    QS_STATIC_CONSTEXPR qs_u32 kBlockBytes = 96u;
    QS_STATIC_CONSTEXPR qs_u32 kHiPlaneOff = 64u;
    QS_STATIC_CONSTEXPR qs_u32 kStep = 672u;
    QS_STATIC_CONSTEXPR qs_u32 kOffPair = 0x01400140u; // 320 packed into 2 x u16
    QS_STATIC_CONSTEXPR qs_u32 kBOff = 10u;
    QS_STATIC_CONSTEXPR bool kMs8Bit = true;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE void decode_sd(uint sel, thread float& s, thread float& d) {
        constexpr float kScale = 0x1.9225a0p+14f;
        constexpr float kShift = 0x1.be8cfap+0f;
        s = float((sel & 0xFu) + kBOff) * kScale;
        d = metal::fma(float(sel >> 4u), 2.0f * kShift, -15.0f * kShift);
    }
#endif
};

template <>
struct HintV2Params<4u> {
    QS_STATIC_CONSTEXPR qs_u32 kBits = 4u;
    QS_STATIC_CONSTEXPR qs_u32 kBlockBytes = 128u;
    QS_STATIC_CONSTEXPR qs_u32 kHiPlaneOff = 128u;
    QS_STATIC_CONSTEXPR qs_u32 kStep = 384u;
    QS_STATIC_CONSTEXPR qs_u32 kOffPair = 0x00C000C0u; // 192 packed into 2 x u16
    QS_STATIC_CONSTEXPR qs_u32 kBOff = 13u;
    QS_STATIC_CONSTEXPR bool kMs8Bit = true;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE void decode_sd(uint sel, thread float& s, thread float& d) {
        Hint4v2S16D16Params::decode_sd(sel, s, d);
    }
#endif
};

template <>
struct HintV2Params<5u> {
    QS_STATIC_CONSTEXPR qs_u32 kBits = 5u;
    QS_STATIC_CONSTEXPR qs_u32 kBlockBytes = 160u;
    QS_STATIC_CONSTEXPR qs_u32 kHiPlaneOff = 128u;
    QS_STATIC_CONSTEXPR qs_u32 kStep = 212u;
    QS_STATIC_CONSTEXPR qs_u32 kOffPair = 0x00500050u; // 80 packed into 2 x u16
    QS_STATIC_CONSTEXPR qs_u32 kBOff = 17u;
    QS_STATIC_CONSTEXPR bool kMs8Bit = true;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE void decode_sd(uint sel, thread float& s, thread float& d) {
        constexpr float kScale = 0x1.7e9caap+13f;
        constexpr float kShift = 0x1.cfb9c8p-1f;
        s = float((sel & 0xFu) + kBOff) * kScale;
        d = metal::fma(float(sel >> 4u), 2.0f * kShift, -15.0f * kShift);
    }
#endif
};

template <>
struct HintV2Params<6u> {
    QS_STATIC_CONSTEXPR qs_u32 kBits = 6u;
    QS_STATIC_CONSTEXPR qs_u32 kBlockBytes = 192u;
    QS_STATIC_CONSTEXPR qs_u32 kHiPlaneOff = 128u;
    QS_STATIC_CONSTEXPR qs_u32 kStep = 104u;
    QS_STATIC_CONSTEXPR qs_u32 kOffPair = 0x00280028u; // 40 packed into 2 x u16
    QS_STATIC_CONSTEXPR qs_u32 kBOff = 18u;
    QS_STATIC_CONSTEXPR bool kMs8Bit = true;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE void decode_sd(uint sel, thread float& s, thread float& d) {
        constexpr float kScale = 0x1.7f7e50p+13f;
        constexpr float kShift = 0x1.4099bap-1f;
        s = float((sel & 0xFu) + kBOff) * kScale;
        d = metal::fma(float(sel >> 4u), 2.0f * kShift, -15.0f * kShift);
    }
#endif
};

/// Width-parameterized `b256-plane` loader & formula decoder (`Bits` in `{3, 4, 5, 6}`).
/// Uses the exact winning bit-ops from `hint36-12arm` (`docs/formats/hint-v2.md`, `block_lut.py:345-370`)
/// with naturally aligned `uint2`/`uint4` lo-plane and `ushort`/`uint`/`uint2` hi-plane loads.
template <qs_u32 Bits>
struct HalfBitsPlaneDecode;

template <>
struct HalfBitsPlaneDecode<4u> {
    typedef HintV2Params<4u> Params;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 4u;
    QS_STATIC_CONSTEXPR qs_u32 kBlockBytes = Params::kBlockBytes; // 128
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    struct Pack16 {
        uint2 lo;
    };
    struct Pack32 {
        uint4 lo;
    };

    static QS_DEVICE QS_FORCEINLINE Pack16 zero16() { return { uint2(0u) }; }

    static QS_DEVICE QS_FORCEINLINE Pack16 load16_at_blk(const device uchar* blk_ptr, uint sub) {
        Pack16 p;
        p.lo = reinterpret_cast<const device uint2*>(blk_ptr)[sub];
        return p;
    }

    static QS_DEVICE QS_FORCEINLINE Pack16 load16(const device uchar* w_row, uint blk, uint sub) {
        return load16_at_blk(w_row + size_t(blk) * size_t(kBlockBytes), sub);
    }

    static QS_DEVICE QS_FORCEINLINE Pack32 load32(const device uchar* w_row, uint blk, uint chunk32) {
        const device uchar* blk_ptr = w_row + size_t(blk) * size_t(kBlockBytes);
        Pack32 p;
        p.lo = reinterpret_cast<const device uint4*>(blk_ptr)[chunk32];
        return p;
    }

    static QS_DEVICE QS_FORCEINLINE Pack16 sub0_of(Pack32 p) { return { p.lo.xy }; }
    static QS_DEVICE QS_FORCEINLINE Pack16 sub1_of(Pack32 p) { return { p.lo.zw }; }

    static QS_DEVICE QS_FORCEINLINE void decode16_raw(
        Pack16 p, float s, float d,
        thread metal::float4& w0, thread metal::float4& w1,
        thread metal::float4& w2, thread metal::float4& w3
    ) {
        HalfBitsDecode::decode8_scale_shift_raw(p.lo.x, s, d, w0, w1);
        HalfBitsDecode::decode8_scale_shift_raw(p.lo.y, s, d, w2, w3);
    }

    /// Direct F32 decode without `+0.0f` canonicalization (0-ULP exact inside F32 `fma(..., acc)`
    /// accumulators initialized to `+0.0f`, since IEEE-754 `(-0.0f) + (+0.0f) == +0.0f`).
    static QS_DEVICE QS_FORCEINLINE void decode16_raw_sel(
        Pack16 p, uint sel,
        thread metal::float4& w0, thread metal::float4& w1,
        thread metal::float4& w2, thread metal::float4& w3
    ) {
        float s, d;
        Params::decode_sd(sel, s, d);
        decode16_raw(p, s, d, w0, w1, w2, w3);
    }

    static QS_DEVICE QS_FORCEINLINE void decode16_canonical(
        Pack16 p, uint sel,
        thread metal::float4& w0, thread metal::float4& w1,
        thread metal::float4& w2, thread metal::float4& w3
    ) {
        float s, d;
        Params::decode_sd(sel, s, d);
        HalfBitsDecode::decode16_scale_shift(p.lo, s, d, w0, w1, w2, w3);
    }

    static QS_DEVICE QS_FORCEINLINE void decode32_bf16_u4(
        Pack32 p, uint sel0, uint sel1, threadgroup uint4* wdst
    ) {
        metal::float4 w0, w1, w2, w3;
        decode16_canonical(sub0_of(p), sel0, w0, w1, w2, w3);
        wdst[0] = uint4(as_type<uint2>(metal::vec<bfloat, 4>(w0)), as_type<uint2>(metal::vec<bfloat, 4>(w1)));
        wdst[1] = uint4(as_type<uint2>(metal::vec<bfloat, 4>(w2)), as_type<uint2>(metal::vec<bfloat, 4>(w3)));
        decode16_canonical(sub1_of(p), sel1, w0, w1, w2, w3);
        wdst[2] = uint4(as_type<uint2>(metal::vec<bfloat, 4>(w0)), as_type<uint2>(metal::vec<bfloat, 4>(w1)));
        wdst[3] = uint4(as_type<uint2>(metal::vec<bfloat, 4>(w2)), as_type<uint2>(metal::vec<bfloat, 4>(w3)));
    }

    static QS_DEVICE QS_FORCEINLINE uint4 unpack16_i8(Pack16 p, uint sel) {
        float s, d;
        Params::decode_sd(sel, s, d);
        return HalfBitsDecode::unpack_chunk16_scale_shift_i8(p.lo, s, d);
    }
#endif
};

template <>
struct HalfBitsPlaneDecode<5u> {
    typedef HintV2Params<5u> Params;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 5u;
    QS_STATIC_CONSTEXPR qs_u32 kBlockBytes = Params::kBlockBytes; // 160
    QS_STATIC_CONSTEXPR qs_u32 kMsBlockBytes = 16u;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE uint load_tail_sel(const device uchar* ms_ptr, size_t idx16) {
        return uint(ms_ptr[idx16]);
    }
    struct Pack16 {
        uint2 lo;
        ushort hi;
    };
    struct Pack32 {
        uint4 lo;
        uint hi;
    };
    typedef uint Sel16;
    struct Sel32 {
        uint s0;
        uint s1;
    };
    typedef ushort Sel32Row;
    typedef uint Sel32Idx;
    typedef const device ushort* SelRow32;
    typedef const device uchar* SelRow16;
    struct SelCoopCtx {
        const device uchar* ms_base;
        size_t k_chunks16;
        size_t chunk_off;
    };

    static QS_DEVICE QS_FORCEINLINE Pack16 zero16() { return { uint2(0u), ushort(0u) }; }
    static QS_DEVICE QS_FORCEINLINE Sel32 zero_sel32() { return { 0u, 0u }; }

    static QS_DEVICE QS_FORCEINLINE Pack16 load16_at_blk(const device uchar* blk_ptr, uint sub) {
        Pack16 p;
        p.lo = reinterpret_cast<const device uint2*>(blk_ptr)[sub];
        p.hi = reinterpret_cast<const device ushort*>(blk_ptr + 128u)[sub];
        return p;
    }

    static QS_DEVICE QS_FORCEINLINE Pack16 load16(const device uchar* w_row, uint blk, uint sub) {
        return load16_at_blk(w_row + size_t(blk) * size_t(kBlockBytes), sub);
    }

    static QS_DEVICE QS_FORCEINLINE Pack32 load32(const device uchar* w_row, uint blk, uint chunk32) {
        const device uchar* blk_ptr = w_row + size_t(blk) * size_t(kBlockBytes);
        Pack32 p;
        p.lo = reinterpret_cast<const device uint4*>(blk_ptr)[chunk32];
        p.hi = reinterpret_cast<const device uint*>(blk_ptr + 128u)[chunk32];
        return p;
    }

    static QS_DEVICE QS_FORCEINLINE Pack16 sub0_of(Pack32 p) { return { p.lo.xy, ushort(p.hi & 0xFFFFu) }; }
    static QS_DEVICE QS_FORCEINLINE Pack16 sub1_of(Pack32 p) { return { p.lo.zw, ushort(p.hi >> 16u) }; }

    static QS_DEVICE QS_FORCEINLINE size_t make_sel_row32_stride(uint nb) { return size_t(nb << 3u); }
    static QS_DEVICE QS_FORCEINLINE SelRow32 make_sel_row32(const device uchar* ms_base, size_t row, size_t stride) {
        return reinterpret_cast<const device ushort*>(ms_base) + row * stride;
    }
    static QS_DEVICE QS_FORCEINLINE Sel32Idx make_sel32_idx(uint blk, uint chunk32) {
        return (blk << 3u) + chunk32;
    }
    static QS_DEVICE QS_FORCEINLINE Sel32Row load_sel32_row(SelRow32 ms_row, Sel32Idx idx) {
        return ms_row[idx];
    }
    static QS_DEVICE QS_FORCEINLINE size_t make_sel_row16_stride(uint nb) { return size_t(nb << 4u); }
    static QS_DEVICE QS_FORCEINLINE SelRow16 make_sel_row16(const device uchar* ms_base, size_t row, size_t stride) {
        return ms_base + row * stride;
    }
    static QS_DEVICE QS_FORCEINLINE Sel16 load_sel16_row(SelRow16 ms_row, uint blk, uint sub) {
        return uint(ms_row[(blk << 4u) + sub]);
    }
    static QS_DEVICE QS_FORCEINLINE Sel32 load_sel32_blk(const device uchar* ms_base, size_t blk_idx, uint chunk32) {
        const ushort ms16 = reinterpret_cast<const device ushort*>(ms_base)[blk_idx * 8u + size_t(chunk32)];
        return { uint(ms16 & 0xFFu), uint(ms16 >> 8u) };
    }
    static QS_DEVICE QS_FORCEINLINE Sel32 load_sel32_cold_s2(const device uchar* ms_base, size_t row_my, uint sub16) {
        const ushort ms16 = reinterpret_cast<const device ushort*>(ms_base)[row_my * 16u + size_t(sub16)];
        return { uint(ms16 & 0xFFu), uint(ms16 >> 8u) };
    }
    static QS_DEVICE QS_FORCEINLINE SelCoopCtx make_sel_coop_ctx(const device uchar* ms_base, int k_dim, int blk, uint sub) {
        return { ms_base, size_t(k_dim >> 4), size_t(blk * 16) + size_t(sub) };
    }
    static QS_DEVICE QS_FORCEINLINE Sel16 load_sel16_coop(SelCoopCtx ctx, size_t row) {
        return uint(ctx.ms_base[row * ctx.k_chunks16 + ctx.chunk_off]);
    }
    static QS_DEVICE QS_FORCEINLINE uint widen_sel32_row(Sel32Row s) { return uint(s); }
    static QS_DEVICE QS_FORCEINLINE Sel16 sel0_of(Sel32 s) { return s.s0; }
    static QS_DEVICE QS_FORCEINLINE Sel16 sel1_of(Sel32 s) { return s.s1; }
    static QS_DEVICE QS_FORCEINLINE Sel16 sel0_wide(uint s) { return s & 0xFFu; }
    static QS_DEVICE QS_FORCEINLINE Sel16 sel1_wide(uint s) { return s >> 8u; }

    /// Exact formula matching `formula_lut.py:106-138` (`verify_f32_fma`: 0/8192 diffs vs f64 `table()`).
    static QS_DEVICE QS_FORCEINLINE void decode16_raw(
        Pack16 p, float s, float d,
        thread metal::float4& w0, thread metal::float4& w1,
        thread metal::float4& w2, thread metal::float4& w3
    ) {
        const uint4 t01 = (uint4(p.lo.x) >> uint4(0u, 4u, 8u, 12u)) & 0x000F000Fu;
        const uint4 t23 = (uint4(p.lo.y) >> uint4(0u, 4u, 8u, 12u)) & 0x000F000Fu;
        const uint su = uint(p.hi);
        const uint s01 = su | (su << 12u);
        const uint s23 = (su >> 8u) | (su << 4u);
        const uint4 sg01 = (uint4(s01) << uint4(15u, 14u, 13u, 12u)) & 0x80008000u;
        const uint4 sg23 = (uint4(s23) << uint4(15u, 14u, 13u, 12u)) & 0x80008000u;
        const uint4 h01 = (t01 * Params::kStep + Params::kOffPair) | sg01;
        const uint4 h23 = (t23 * Params::kStep + Params::kOffPair) | sg23;
        w0 = metal::rint(metal::fma(metal::float4(as_type<metal::half4>(metal::ushort4(h01))), s, d));
        w1 = metal::rint(metal::fma(metal::float4(as_type<metal::half4>(metal::ushort4(h01 >> 16u))), s, d));
        w2 = metal::rint(metal::fma(metal::float4(as_type<metal::half4>(metal::ushort4(h23))), s, d));
        w3 = metal::rint(metal::fma(metal::float4(as_type<metal::half4>(metal::ushort4(h23 >> 16u))), s, d));
    }

    static QS_DEVICE QS_FORCEINLINE void decode16_raw_sel(
        Pack16 p, uint sel,
        thread metal::float4& w0, thread metal::float4& w1,
        thread metal::float4& w2, thread metal::float4& w3
    ) {
        float s, d;
        Params::decode_sd(sel, s, d);
        decode16_raw(p, s, d, w0, w1, w2, w3);
    }

    /// Strict `+0.0`-canonical 16-weight decode matching `#301` `decode_packed` integer `0` across all 36 `-0.0` pairs.
    static QS_DEVICE QS_FORCEINLINE void decode16_canonical(
        Pack16 p, uint sel,
        thread metal::float4& w0, thread metal::float4& w1,
        thread metal::float4& w2, thread metal::float4& w3
    ) {
        float s, d;
        Params::decode_sd(sel, s, d);
        decode16_raw(p, s, d, w0, w1, w2, w3);
        w0 += 0.0f;
        w1 += 0.0f;
        w2 += 0.0f;
        w3 += 0.0f;
    }

    static QS_DEVICE QS_FORCEINLINE void decode32_bf16_u4(
        Pack32 p, uint sel0, uint sel1, threadgroup uint4* wdst
    ) {
        metal::float4 w0, w1, w2, w3;
        decode16_canonical(sub0_of(p), sel0, w0, w1, w2, w3);
        wdst[0] = uint4(as_type<uint2>(metal::vec<bfloat, 4>(w0)), as_type<uint2>(metal::vec<bfloat, 4>(w1)));
        wdst[1] = uint4(as_type<uint2>(metal::vec<bfloat, 4>(w2)), as_type<uint2>(metal::vec<bfloat, 4>(w3)));
        decode16_canonical(sub1_of(p), sel1, w0, w1, w2, w3);
        wdst[2] = uint4(as_type<uint2>(metal::vec<bfloat, 4>(w0)), as_type<uint2>(metal::vec<bfloat, 4>(w1)));
        wdst[3] = uint4(as_type<uint2>(metal::vec<bfloat, 4>(w2)), as_type<uint2>(metal::vec<bfloat, 4>(w3)));
    }

    static QS_DEVICE QS_FORCEINLINE void decode32_bf16_u4(
        Pack32 p, Sel32 sel, threadgroup uint4* wdst
    ) {
        decode32_bf16_u4(p, sel0_of(sel), sel1_of(sel), wdst);
    }

    static QS_DEVICE QS_FORCEINLINE uint4 unpack16_i8(Pack16 p, uint sel) {
        float s, d;
        Params::decode_sd(sel, s, d);
        const uint4 t01 = (uint4(p.lo.x) >> uint4(0u, 4u, 8u, 12u)) & 0x000F000Fu;
        const uint4 t23 = (uint4(p.lo.y) >> uint4(0u, 4u, 8u, 12u)) & 0x000F000Fu;
        const uint su = uint(p.hi);
        const uint s01 = su | (su << 12u);
        const uint s23 = (su >> 8u) | (su << 4u);
        const uint4 sg01 = (uint4(s01) << uint4(15u, 14u, 13u, 12u)) & 0x80008000u;
        const uint4 sg23 = (uint4(s23) << uint4(15u, 14u, 13u, 12u)) & 0x80008000u;
        const uint4 h01 = (t01 * Params::kStep + Params::kOffPair) | sg01;
        const uint4 h23 = (t23 * Params::kStep + Params::kOffPair) | sg23;
        return HalfBitsDecode::pack_h2_i8_norint(h01, h23, s, d);
    }
#endif
};

template <>
struct HalfBitsPlaneDecode<6u> {
    typedef HintV2Params<6u> Params;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 6u;
    QS_STATIC_CONSTEXPR qs_u32 kBlockBytes = Params::kBlockBytes; // 192
    QS_STATIC_CONSTEXPR qs_u32 kMsBlockBytes = 16u;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE uint load_tail_sel(const device uchar* ms_ptr, size_t idx16) {
        return uint(ms_ptr[idx16]);
    }
    struct Pack16 {
        uint2 lo;
        uint hi;
    };
    struct Pack32 {
        uint4 lo;
        uint2 hi;
    };
    typedef uint Sel16;
    struct Sel32 {
        uint s0;
        uint s1;
    };
    typedef ushort Sel32Row;
    typedef uint Sel32Idx;
    typedef const device ushort* SelRow32;
    typedef const device uchar* SelRow16;
    struct SelCoopCtx {
        const device uchar* ms_base;
        size_t k_chunks16;
        size_t chunk_off;
    };

    static QS_DEVICE QS_FORCEINLINE Pack16 zero16() { return { uint2(0u), 0u }; }
    static QS_DEVICE QS_FORCEINLINE Sel32 zero_sel32() { return { 0u, 0u }; }

    static QS_DEVICE QS_FORCEINLINE Pack16 load16_at_blk(const device uchar* blk_ptr, uint sub) {
        Pack16 p;
        p.lo = reinterpret_cast<const device uint2*>(blk_ptr)[sub];
        p.hi = reinterpret_cast<const device uint*>(blk_ptr + 128u)[sub];
        return p;
    }

    static QS_DEVICE QS_FORCEINLINE Pack16 load16(const device uchar* w_row, uint blk, uint sub) {
        return load16_at_blk(w_row + size_t(blk) * size_t(kBlockBytes), sub);
    }

    static QS_DEVICE QS_FORCEINLINE Pack32 load32(const device uchar* w_row, uint blk, uint chunk32) {
        const device uchar* blk_ptr = w_row + size_t(blk) * size_t(kBlockBytes);
        Pack32 p;
        p.lo = reinterpret_cast<const device uint4*>(blk_ptr)[chunk32];
        p.hi = reinterpret_cast<const device uint2*>(blk_ptr + 128u)[chunk32];
        return p;
    }

    static QS_DEVICE QS_FORCEINLINE Pack16 sub0_of(Pack32 p) { return { p.lo.xy, p.hi.x }; }
    static QS_DEVICE QS_FORCEINLINE Pack16 sub1_of(Pack32 p) { return { p.lo.zw, p.hi.y }; }

    static QS_DEVICE QS_FORCEINLINE size_t make_sel_row32_stride(uint nb) { return size_t(nb << 3u); }
    static QS_DEVICE QS_FORCEINLINE SelRow32 make_sel_row32(const device uchar* ms_base, size_t row, size_t stride) {
        return reinterpret_cast<const device ushort*>(ms_base) + row * stride;
    }
    static QS_DEVICE QS_FORCEINLINE Sel32Idx make_sel32_idx(uint blk, uint chunk32) {
        return (blk << 3u) + chunk32;
    }
    static QS_DEVICE QS_FORCEINLINE Sel32Row load_sel32_row(SelRow32 ms_row, Sel32Idx idx) {
        return ms_row[idx];
    }
    static QS_DEVICE QS_FORCEINLINE size_t make_sel_row16_stride(uint nb) { return size_t(nb << 4u); }
    static QS_DEVICE QS_FORCEINLINE SelRow16 make_sel_row16(const device uchar* ms_base, size_t row, size_t stride) {
        return ms_base + row * stride;
    }
    static QS_DEVICE QS_FORCEINLINE Sel16 load_sel16_row(SelRow16 ms_row, uint blk, uint sub) {
        return uint(ms_row[(blk << 4u) + sub]);
    }
    static QS_DEVICE QS_FORCEINLINE Sel32 load_sel32_blk(const device uchar* ms_base, size_t blk_idx, uint chunk32) {
        const ushort ms16 = reinterpret_cast<const device ushort*>(ms_base)[blk_idx * 8u + size_t(chunk32)];
        return { uint(ms16 & 0xFFu), uint(ms16 >> 8u) };
    }
    static QS_DEVICE QS_FORCEINLINE Sel32 load_sel32_cold_s2(const device uchar* ms_base, size_t row_my, uint sub16) {
        const ushort ms16 = reinterpret_cast<const device ushort*>(ms_base)[row_my * 16u + size_t(sub16)];
        return { uint(ms16 & 0xFFu), uint(ms16 >> 8u) };
    }
    static QS_DEVICE QS_FORCEINLINE SelCoopCtx make_sel_coop_ctx(const device uchar* ms_base, int k_dim, int blk, uint sub) {
        return { ms_base, size_t(k_dim >> 4), size_t(blk * 16) + size_t(sub) };
    }
    static QS_DEVICE QS_FORCEINLINE Sel16 load_sel16_coop(SelCoopCtx ctx, size_t row) {
        return uint(ctx.ms_base[row * ctx.k_chunks16 + ctx.chunk_off]);
    }
    static QS_DEVICE QS_FORCEINLINE uint widen_sel32_row(Sel32Row s) { return uint(s); }
    static QS_DEVICE QS_FORCEINLINE Sel16 sel0_of(Sel32 s) { return s.s0; }
    static QS_DEVICE QS_FORCEINLINE Sel16 sel1_of(Sel32 s) { return s.s1; }
    static QS_DEVICE QS_FORCEINLINE Sel16 sel0_wide(uint s) { return s & 0xFFu; }
    static QS_DEVICE QS_FORCEINLINE Sel16 sel1_wide(uint s) { return s >> 8u; }

    /// Exact formula matching `formula_lut.py:106-138` (`verify_f32_fma`: 0/16384 diffs vs f64 `table()`).
    static QS_DEVICE QS_FORCEINLINE void decode16_raw(
        Pack16 p, float s, float d,
        thread metal::float4& w0, thread metal::float4& w1,
        thread metal::float4& w2, thread metal::float4& w3
    ) {
        const uint4 lo01 = (uint4(p.lo.x) >> uint4(0u, 4u, 8u, 12u)) & 0x000F000Fu;
        const uint4 lo23 = (uint4(p.lo.y) >> uint4(0u, 4u, 8u, 12u)) & 0x000F000Fu;
        const uint4 hi01 = uint4(p.hi) >> uint4(0u, 2u, 4u, 6u);
        const uint4 hi23 = uint4(p.hi) >> uint4(8u, 10u, 12u, 14u);
        const uint4 t01 = lo01 | ((hi01 & 0x00010001u) << 4u);
        const uint4 t23 = lo23 | ((hi23 & 0x00010001u) << 4u);
        const uint4 sg01 = (hi01 & 0x00020002u) << 14u;
        const uint4 sg23 = (hi23 & 0x00020002u) << 14u;
        const uint4 h01 = (t01 * Params::kStep + Params::kOffPair) | sg01;
        const uint4 h23 = (t23 * Params::kStep + Params::kOffPair) | sg23;
        w0 = metal::rint(metal::fma(metal::float4(as_type<metal::half4>(metal::ushort4(h01))), s, d));
        w1 = metal::rint(metal::fma(metal::float4(as_type<metal::half4>(metal::ushort4(h01 >> 16u))), s, d));
        w2 = metal::rint(metal::fma(metal::float4(as_type<metal::half4>(metal::ushort4(h23))), s, d));
        w3 = metal::rint(metal::fma(metal::float4(as_type<metal::half4>(metal::ushort4(h23 >> 16u))), s, d));
    }

    static QS_DEVICE QS_FORCEINLINE void decode16_raw_sel(
        Pack16 p, uint sel,
        thread metal::float4& w0, thread metal::float4& w1,
        thread metal::float4& w2, thread metal::float4& w3
    ) {
        float s, d;
        Params::decode_sd(sel, s, d);
        decode16_raw(p, s, d, w0, w1, w2, w3);
    }

    /// Strict `+0.0`-canonical 16-weight decode matching `#301` `decode_packed` integer `0` across all 75 `-0.0` pairs.
    static QS_DEVICE QS_FORCEINLINE void decode16_canonical(
        Pack16 p, uint sel,
        thread metal::float4& w0, thread metal::float4& w1,
        thread metal::float4& w2, thread metal::float4& w3
    ) {
        float s, d;
        Params::decode_sd(sel, s, d);
        decode16_raw(p, s, d, w0, w1, w2, w3);
        w0 += 0.0f;
        w1 += 0.0f;
        w2 += 0.0f;
        w3 += 0.0f;
    }

    static QS_DEVICE QS_FORCEINLINE void decode32_bf16_u4(
        Pack32 p, uint sel0, uint sel1, threadgroup uint4* wdst
    ) {
        metal::float4 w0, w1, w2, w3;
        decode16_canonical(sub0_of(p), sel0, w0, w1, w2, w3);
        wdst[0] = uint4(as_type<uint2>(metal::vec<bfloat, 4>(w0)), as_type<uint2>(metal::vec<bfloat, 4>(w1)));
        wdst[1] = uint4(as_type<uint2>(metal::vec<bfloat, 4>(w2)), as_type<uint2>(metal::vec<bfloat, 4>(w3)));
        decode16_canonical(sub1_of(p), sel1, w0, w1, w2, w3);
        wdst[2] = uint4(as_type<uint2>(metal::vec<bfloat, 4>(w0)), as_type<uint2>(metal::vec<bfloat, 4>(w1)));
        wdst[3] = uint4(as_type<uint2>(metal::vec<bfloat, 4>(w2)), as_type<uint2>(metal::vec<bfloat, 4>(w3)));
    }

    static QS_DEVICE QS_FORCEINLINE void decode32_bf16_u4(
        Pack32 p, Sel32 sel, threadgroup uint4* wdst
    ) {
        decode32_bf16_u4(p, sel0_of(sel), sel1_of(sel), wdst);
    }

    static QS_DEVICE QS_FORCEINLINE uint4 unpack16_i8(Pack16 p, uint sel) {
        float s, d;
        Params::decode_sd(sel, s, d);
        const uint4 lo01 = (uint4(p.lo.x) >> uint4(0u, 4u, 8u, 12u)) & 0x000F000Fu;
        const uint4 lo23 = (uint4(p.lo.y) >> uint4(0u, 4u, 8u, 12u)) & 0x000F000Fu;
        const uint4 hi01 = uint4(p.hi) >> uint4(0u, 2u, 4u, 6u);
        const uint4 hi23 = uint4(p.hi) >> uint4(8u, 10u, 12u, 14u);
        const uint4 t01 = lo01 | ((hi01 & 0x00010001u) << 4u);
        const uint4 t23 = lo23 | ((hi23 & 0x00010001u) << 4u);
        const uint4 sg01 = (hi01 & 0x00020002u) << 14u;
        const uint4 sg23 = (hi23 & 0x00020002u) << 14u;
        const uint4 h01 = (t01 * Params::kStep + Params::kOffPair) | sg01;
        const uint4 h23 = (t23 * Params::kStep + Params::kOffPair) | sg23;
        return HalfBitsDecode::pack_h2_i8_norint(h01, h23, s, d);
    }
#endif
};

template <>
struct HalfBitsPlaneDecode<3u> {
    typedef HintV2Params<3u> Params;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 3u;
    QS_STATIC_CONSTEXPR qs_u32 kBlockBytes = Params::kBlockBytes; // 96
    QS_STATIC_CONSTEXPR qs_u32 kMsBlockBytes = 16u;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE uint load_tail_sel(const device uchar* ms_ptr, size_t idx16) {
        return uint(ms_ptr[idx16]);
    }
    struct Pack16 {
        uint lo;
        ushort hi;
    };
    struct Pack32 {
        uint2 lo;
        uint hi;
    };
    typedef uint Sel16;
    struct Sel32 {
        uint s0;
        uint s1;
    };
    typedef ushort Sel32Row;
    typedef uint Sel32Idx;
    typedef const device ushort* SelRow32;
    typedef const device uchar* SelRow16;
    struct SelCoopCtx {
        const device uchar* ms_base;
        size_t k_chunks16;
        size_t chunk_off;
    };

    static QS_DEVICE QS_FORCEINLINE Pack16 zero16() { return { 0u, ushort(0u) }; }
    static QS_DEVICE QS_FORCEINLINE Sel32 zero_sel32() { return { 0u, 0u }; }

    static QS_DEVICE QS_FORCEINLINE Pack16 load16_at_blk(const device uchar* blk_ptr, uint sub) {
        Pack16 p;
        p.lo = reinterpret_cast<const device uint*>(blk_ptr)[sub];
        p.hi = reinterpret_cast<const device ushort*>(blk_ptr + 64u)[sub];
        return p;
    }

    static QS_DEVICE QS_FORCEINLINE Pack16 load16(const device uchar* w_row, uint blk, uint sub) {
        return load16_at_blk(w_row + size_t(blk) * size_t(kBlockBytes), sub);
    }

    static QS_DEVICE QS_FORCEINLINE Pack32 load32(const device uchar* w_row, uint blk, uint chunk32) {
        const device uchar* blk_ptr = w_row + size_t(blk) * size_t(kBlockBytes);
        Pack32 p;
        p.lo = reinterpret_cast<const device uint2*>(blk_ptr)[chunk32];
        p.hi = reinterpret_cast<const device uint*>(blk_ptr + 64u)[chunk32];
        return p;
    }

    static QS_DEVICE QS_FORCEINLINE Pack16 sub0_of(Pack32 p) { return { p.lo.x, ushort(p.hi & 0xFFFFu) }; }
    static QS_DEVICE QS_FORCEINLINE Pack16 sub1_of(Pack32 p) { return { p.lo.y, ushort(p.hi >> 16u) }; }

    static QS_DEVICE QS_FORCEINLINE size_t make_sel_row32_stride(uint nb) { return size_t(nb << 3u); }
    static QS_DEVICE QS_FORCEINLINE SelRow32 make_sel_row32(const device uchar* ms_base, size_t row, size_t stride) {
        return reinterpret_cast<const device ushort*>(ms_base) + row * stride;
    }
    static QS_DEVICE QS_FORCEINLINE Sel32Idx make_sel32_idx(uint blk, uint chunk32) {
        return (blk << 3u) + chunk32;
    }
    static QS_DEVICE QS_FORCEINLINE Sel32Row load_sel32_row(SelRow32 ms_row, Sel32Idx idx) {
        return ms_row[idx];
    }
    static QS_DEVICE QS_FORCEINLINE size_t make_sel_row16_stride(uint nb) { return size_t(nb << 4u); }
    static QS_DEVICE QS_FORCEINLINE SelRow16 make_sel_row16(const device uchar* ms_base, size_t row, size_t stride) {
        return ms_base + row * stride;
    }
    static QS_DEVICE QS_FORCEINLINE Sel16 load_sel16_row(SelRow16 ms_row, uint blk, uint sub) {
        return uint(ms_row[(blk << 4u) + sub]);
    }
    static QS_DEVICE QS_FORCEINLINE Sel32 load_sel32_blk(const device uchar* ms_base, size_t blk_idx, uint chunk32) {
        const ushort ms16 = reinterpret_cast<const device ushort*>(ms_base)[blk_idx * 8u + size_t(chunk32)];
        return { uint(ms16 & 0xFFu), uint(ms16 >> 8u) };
    }
    static QS_DEVICE QS_FORCEINLINE Sel32 load_sel32_cold_s2(const device uchar* ms_base, size_t row_my, uint sub16) {
        const ushort ms16 = reinterpret_cast<const device ushort*>(ms_base)[row_my * 16u + size_t(sub16)];
        return { uint(ms16 & 0xFFu), uint(ms16 >> 8u) };
    }
    static QS_DEVICE QS_FORCEINLINE SelCoopCtx make_sel_coop_ctx(const device uchar* ms_base, int k_dim, int blk, uint sub) {
        return { ms_base, size_t(k_dim >> 4), size_t(blk * 16) + size_t(sub) };
    }
    static QS_DEVICE QS_FORCEINLINE Sel16 load_sel16_coop(SelCoopCtx ctx, size_t row) {
        return uint(ctx.ms_base[row * ctx.k_chunks16 + ctx.chunk_off]);
    }
    static QS_DEVICE QS_FORCEINLINE uint widen_sel32_row(Sel32Row s) { return uint(s); }
    static QS_DEVICE QS_FORCEINLINE Sel16 sel0_of(Sel32 s) { return s.s0; }
    static QS_DEVICE QS_FORCEINLINE Sel16 sel1_of(Sel32 s) { return s.s1; }
    static QS_DEVICE QS_FORCEINLINE Sel16 sel0_wide(uint s) { return s & 0xFFu; }
    static QS_DEVICE QS_FORCEINLINE Sel16 sel1_wide(uint s) { return s >> 8u; }

    /// Exact formula matching `formula_lut.py:106-138` (`verify_f32_fma`: 0/2048 diffs vs f64 `table()`).
    static QS_DEVICE QS_FORCEINLINE void decode16_raw(
        Pack16 p, float s, float d,
        thread metal::float4& w0, thread metal::float4& w1,
        thread metal::float4& w2, thread metal::float4& w3
    ) {
        const uint4 t01 = (uint4(p.lo) >> uint4(0u, 2u, 4u, 6u)) & 0x00030003u;
        const uint4 t23 = (uint4(p.lo) >> uint4(8u, 10u, 12u, 14u)) & 0x00030003u;
        const uint su = uint(p.hi);
        const uint s01 = su | (su << 12u);
        const uint s23 = (su >> 8u) | (su << 4u);
        const uint4 sg01 = (uint4(s01) << uint4(15u, 14u, 13u, 12u)) & 0x80008000u;
        const uint4 sg23 = (uint4(s23) << uint4(15u, 14u, 13u, 12u)) & 0x80008000u;
        const uint4 h01 = (t01 * Params::kStep + Params::kOffPair) | sg01;
        const uint4 h23 = (t23 * Params::kStep + Params::kOffPair) | sg23;
        w0 = metal::rint(metal::fma(metal::float4(as_type<metal::half4>(metal::ushort4(h01))), s, d));
        w1 = metal::rint(metal::fma(metal::float4(as_type<metal::half4>(metal::ushort4(h01 >> 16u))), s, d));
        w2 = metal::rint(metal::fma(metal::float4(as_type<metal::half4>(metal::ushort4(h23))), s, d));
        w3 = metal::rint(metal::fma(metal::float4(as_type<metal::half4>(metal::ushort4(h23 >> 16u))), s, d));
    }

    static QS_DEVICE QS_FORCEINLINE void decode16_raw_sel(
        Pack16 p, uint sel,
        thread metal::float4& w0, thread metal::float4& w1,
        thread metal::float4& w2, thread metal::float4& w3
    ) {
        float s, d;
        Params::decode_sd(sel, s, d);
        decode16_raw(p, s, d, w0, w1, w2, w3);
    }

    /// Strict `+0.0`-canonical 16-weight decode matching `#301` `decode_packed` integer `0` across all 9 `-0.0` pairs.
    static QS_DEVICE QS_FORCEINLINE void decode16_canonical(
        Pack16 p, uint sel,
        thread metal::float4& w0, thread metal::float4& w1,
        thread metal::float4& w2, thread metal::float4& w3
    ) {
        float s, d;
        Params::decode_sd(sel, s, d);
        decode16_raw(p, s, d, w0, w1, w2, w3);
        w0 += 0.0f;
        w1 += 0.0f;
        w2 += 0.0f;
        w3 += 0.0f;
    }

    static QS_DEVICE QS_FORCEINLINE void decode32_bf16_u4(
        Pack32 p, uint sel0, uint sel1, threadgroup uint4* wdst
    ) {
        metal::float4 w0, w1, w2, w3;
        decode16_canonical(sub0_of(p), sel0, w0, w1, w2, w3);
        wdst[0] = uint4(as_type<uint2>(metal::vec<bfloat, 4>(w0)), as_type<uint2>(metal::vec<bfloat, 4>(w1)));
        wdst[1] = uint4(as_type<uint2>(metal::vec<bfloat, 4>(w2)), as_type<uint2>(metal::vec<bfloat, 4>(w3)));
        decode16_canonical(sub1_of(p), sel1, w0, w1, w2, w3);
        wdst[2] = uint4(as_type<uint2>(metal::vec<bfloat, 4>(w0)), as_type<uint2>(metal::vec<bfloat, 4>(w1)));
        wdst[3] = uint4(as_type<uint2>(metal::vec<bfloat, 4>(w2)), as_type<uint2>(metal::vec<bfloat, 4>(w3)));
    }

    static QS_DEVICE QS_FORCEINLINE void decode32_bf16_u4(
        Pack32 p, Sel32 sel, threadgroup uint4* wdst
    ) {
        decode32_bf16_u4(p, sel0_of(sel), sel1_of(sel), wdst);
    }

    static QS_DEVICE QS_FORCEINLINE uint4 unpack16_i8(Pack16 p, uint sel) {
        float s, d;
        Params::decode_sd(sel, s, d);
        const uint4 t01 = (uint4(p.lo) >> uint4(0u, 2u, 4u, 6u)) & 0x00030003u;
        const uint4 t23 = (uint4(p.lo) >> uint4(8u, 10u, 12u, 14u)) & 0x00030003u;
        const uint su = uint(p.hi);
        const uint s01 = su | (su << 12u);
        const uint s23 = (su >> 8u) | (su << 4u);
        const uint4 sg01 = (uint4(s01) << uint4(15u, 14u, 13u, 12u)) & 0x80008000u;
        const uint4 sg23 = (uint4(s23) << uint4(15u, 14u, 13u, 12u)) & 0x80008000u;
        const uint4 h01 = (t01 * Params::kStep + Params::kOffPair) | sg01;
        const uint4 h23 = (t23 * Params::kStep + Params::kOffPair) | sg23;
        return HalfBitsDecode::pack_h2_i8_norint(h01, h23, s, d);
    }
#endif
};

template <>
struct HalfBitsPlaneDecode<2u> {
    typedef HintV2Params<2u> Params;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 2u;
    QS_STATIC_CONSTEXPR qs_u32 kBlockBytes = Params::kBlockBytes;     // 64
    QS_STATIC_CONSTEXPR qs_u32 kMsBlockBytes = Params::kMsBlockBytes; // 20 (4 B aligned)
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    struct Pack16 {
        uint lo;
    };
    struct Pack32 {
        uint2 lo;
    };
    struct Sel16 {
        uint sel0;
        uint sel1;
    };
    struct Sel32 {
        uint packed; // bits [0..15]: 4x4-bit low nibbles; bits [16..19]: 4x1-bit high bits
    };
    typedef Sel32 Sel32Row;
    struct Sel32Idx {
        uint blk;
        uint chunk32;
    };
    typedef const device uchar* SelRow32;
    typedef const device uchar* SelRow16;
    struct SelCoopCtx {
        const device uchar* ms_base;
        size_t ms_row_bytes;
        uint blk;
        uint sub;
    };

    static QS_DEVICE QS_FORCEINLINE Pack16 zero16() { return { 0u }; }
    static QS_DEVICE QS_FORCEINLINE Sel32 zero_sel32() { return { 0u }; }
    static QS_DEVICE QS_FORCEINLINE Sel16 load_tail_sel(const device uchar* ms_ptr, size_t idx16) {
        return load_sel16_at_blk(ms_ptr + (idx16 >> 4) * size_t(kMsBlockBytes), uint(idx16 & 15u));
    }

    static QS_DEVICE QS_FORCEINLINE Pack16 load16_at_blk(const device uchar* blk_ptr, uint sub) {
        return { reinterpret_cast<const device uint*>(blk_ptr)[sub] };
    }

    static QS_DEVICE QS_FORCEINLINE Pack16 load16(const device uchar* w_row, uint blk, uint sub) {
        return load16_at_blk(w_row + size_t(blk) * size_t(kBlockBytes), sub);
    }

    static QS_DEVICE QS_FORCEINLINE Pack32 load32(const device uchar* w_row, uint blk, uint chunk32) {
        return { reinterpret_cast<const device uint2*>(w_row + size_t(blk) * size_t(kBlockBytes))[chunk32] };
    }

    static QS_DEVICE QS_FORCEINLINE Pack16 sub0_of(Pack32 p) { return { p.lo.x }; }
    static QS_DEVICE QS_FORCEINLINE Pack16 sub1_of(Pack32 p) { return { p.lo.y }; }

    /// Strictly 4-byte-aligned split-plane `20 B / 256w` selector read (`block_lut.py:372-415`):
    /// bytes `[0..15]` = 32x4-bit low nibbles, bytes `[16..19]` = little-endian `uint32` top shift bits.
    /// Zero `uint2`/`uint4` casts on `mscales` (odd 256-weight blocks lie at `+20 B` offsets).
    static QS_DEVICE QS_FORCEINLINE Sel16 load_sel16_at_blk(const device uchar* ms_blk_ptr, uint sub) {
        const uint lo_b = uint(ms_blk_ptr[sub]);
        const uint hi32 = *reinterpret_cast<const device uint*>(ms_blk_ptr + 16u);
        const uint hi2 = hi32 >> (sub << 1u);
        return {
            (lo_b & 0xFu) | ((hi2 & 1u) << 4u),
            (lo_b >> 4u) | (((hi2 >> 1u) & 1u) << 4u)
        };
    }

    static QS_DEVICE QS_FORCEINLINE Sel16 load_sel16(const device uchar* ms_row, uint blk, uint sub) {
        return load_sel16_at_blk(ms_row + size_t(blk) * size_t(kMsBlockBytes), sub);
    }

    static QS_DEVICE QS_FORCEINLINE Sel32 load_sel32_at_blk(const device uchar* ms_blk_ptr, uint chunk32) {
        const uint lo16 = uint(reinterpret_cast<const device ushort*>(ms_blk_ptr)[chunk32]);
        const uint hi32 = *reinterpret_cast<const device uint*>(ms_blk_ptr + 16u);
        const uint hi4 = (hi32 >> (chunk32 << 2u)) & 0xFu;
        return { lo16 | (hi4 << 16u) };
    }

    static QS_DEVICE QS_FORCEINLINE Sel32 load_sel32(const device uchar* ms_row, uint blk, uint chunk32) {
        return load_sel32_at_blk(ms_row + size_t(blk) * size_t(kMsBlockBytes), chunk32);
    }

    static QS_DEVICE QS_FORCEINLINE size_t make_sel_row32_stride(uint nb) {
        return size_t(nb) * size_t(kMsBlockBytes);
    }
    static QS_DEVICE QS_FORCEINLINE SelRow32 make_sel_row32(const device uchar* ms_base, size_t row, size_t stride) {
        return ms_base + row * stride;
    }
    static QS_DEVICE QS_FORCEINLINE Sel32Idx make_sel32_idx(uint blk, uint chunk32) {
        return { blk, chunk32 };
    }
    static QS_DEVICE QS_FORCEINLINE Sel32Row load_sel32_row(SelRow32 ms_row, Sel32Idx idx) {
        return load_sel32(ms_row, idx.blk, idx.chunk32);
    }
    static QS_DEVICE QS_FORCEINLINE size_t make_sel_row16_stride(uint nb) {
        return size_t(nb) * size_t(kMsBlockBytes);
    }
    static QS_DEVICE QS_FORCEINLINE SelRow16 make_sel_row16(const device uchar* ms_base, size_t row, size_t stride) {
        return ms_base + row * stride;
    }
    static QS_DEVICE QS_FORCEINLINE Sel16 load_sel16_row(SelRow16 ms_row, uint blk, uint sub) {
        return load_sel16(ms_row, blk, sub);
    }
    static QS_DEVICE QS_FORCEINLINE Sel32 load_sel32_blk(const device uchar* ms_base, size_t blk_idx, uint chunk32) {
        return load_sel32_at_blk(ms_base + blk_idx * size_t(kMsBlockBytes), chunk32);
    }
    static QS_DEVICE QS_FORCEINLINE Sel32 load_sel32_cold_s2(const device uchar* ms_base, size_t row_my, uint sub16) {
        return load_sel32(ms_base + row_my * (2u * size_t(kMsBlockBytes)), sub16 >> 3u, sub16 & 7u);
    }
    static QS_DEVICE QS_FORCEINLINE SelCoopCtx make_sel_coop_ctx(const device uchar* ms_base, int k_dim, int blk, uint sub) {
        return { ms_base, size_t(k_dim >> 8) * size_t(kMsBlockBytes), uint(blk), sub };
    }
    static QS_DEVICE QS_FORCEINLINE Sel16 load_sel16_coop(SelCoopCtx ctx, size_t row) {
        return load_sel16(ctx.ms_base + row * ctx.ms_row_bytes, ctx.blk, ctx.sub);
    }

    static QS_DEVICE QS_FORCEINLINE Sel32 widen_sel32_row(Sel32Row s) { return s; }
    static QS_DEVICE QS_FORCEINLINE Sel16 sel0_of(Sel32 s) {
        return {
            (s.packed & 0xFu) | ((s.packed >> 12u) & 0x10u),
            ((s.packed >> 4u) & 0xFu) | ((s.packed >> 13u) & 0x10u)
        };
    }
    static QS_DEVICE QS_FORCEINLINE Sel16 sel1_of(Sel32 s) {
        return {
            ((s.packed >> 8u) & 0xFu) | ((s.packed >> 14u) & 0x10u),
            ((s.packed >> 12u) & 0xFu) | ((s.packed >> 15u) & 0x10u)
        };
    }
    static QS_DEVICE QS_FORCEINLINE Sel16 sel0_wide(Sel32 s) { return sel0_of(s); }
    static QS_DEVICE QS_FORCEINLINE Sel16 sel1_wide(Sel32 s) { return sel1_of(s); }

    static QS_DEVICE QS_FORCEINLINE float pick4(metal::float4 t, uint c) {
        const float lo = ((c & 1u) != 0u) ? t.y : t.x;
        const float hi = ((c & 1u) != 0u) ? t.w : t.z;
        return ((c & 2u) != 0u) ? hi : lo;
    }

    /// Zero-LUT factored formula matching `formula_lut.py:111-149` (`HINT2V2_TABLE`, 0/128 diffs,
    /// 0 `-0.0` pairs): evaluates the 4 levels once per 8-weight group via `rint(fma(kH4, s, d))`,
    /// halving FMAs/rints and eliminating all half-bit packing/unpacking with zero LUT memory.
    static QS_DEVICE QS_FORCEINLINE void decode16_raw(
        Pack16 p, Sel16 sel,
        thread metal::float4& w0, thread metal::float4& w1,
        thread metal::float4& w2, thread metal::float4& w3
    ) {
        constexpr metal::float4 kH4 = metal::float4(
            0x1.800000p-14f, 0x1.400000p-12f, -0x1.800000p-14f, -0x1.400000p-12f
        );
        float s0, d0, s1, d1;
        Params::decode_sd(sel.sel0, s0, d0);
        Params::decode_sd(sel.sel1, s1, d1);
        const metal::float4 t0 = metal::rint(metal::fma(kH4, s0, d0));
        const metal::float4 t1 = metal::rint(metal::fma(kH4, s1, d1));
        const uint v = p.lo;
        w0 = metal::float4(pick4(t0, v), pick4(t0, v >> 2u), pick4(t0, v >> 4u), pick4(t0, v >> 6u));
        w1 = metal::float4(pick4(t0, v >> 16u), pick4(t0, v >> 18u), pick4(t0, v >> 20u), pick4(t0, v >> 22u));
        w2 = metal::float4(pick4(t1, v >> 8u), pick4(t1, v >> 10u), pick4(t1, v >> 12u), pick4(t1, v >> 14u));
        w3 = metal::float4(pick4(t1, v >> 24u), pick4(t1, v >> 26u), pick4(t1, v >> 28u), pick4(t1, v >> 30u));
    }

    static QS_DEVICE QS_FORCEINLINE void decode16_raw_sel(
        Pack16 p, Sel16 sel,
        thread metal::float4& w0, thread metal::float4& w1,
        thread metal::float4& w2, thread metal::float4& w3
    ) {
        decode16_raw(p, sel, w0, w1, w2, w3);
    }

    static QS_DEVICE QS_FORCEINLINE void decode16_canonical(
        Pack16 p, Sel16 sel,
        thread metal::float4& w0, thread metal::float4& w1,
        thread metal::float4& w2, thread metal::float4& w3
    ) {
        decode16_raw(p, sel, w0, w1, w2, w3);
    }

    static QS_DEVICE QS_FORCEINLINE void decode32_bf16_u4(
        Pack32 p, Sel32 sel, threadgroup uint4* wdst
    ) {
        metal::float4 w0, w1, w2, w3;
        decode16_raw(sub0_of(p), sel0_of(sel), w0, w1, w2, w3);
        wdst[0] = uint4(as_type<uint2>(metal::vec<bfloat, 4>(w0)), as_type<uint2>(metal::vec<bfloat, 4>(w1)));
        wdst[1] = uint4(as_type<uint2>(metal::vec<bfloat, 4>(w2)), as_type<uint2>(metal::vec<bfloat, 4>(w3)));
        decode16_raw(sub1_of(p), sel1_of(sel), w0, w1, w2, w3);
        wdst[2] = uint4(as_type<uint2>(metal::vec<bfloat, 4>(w0)), as_type<uint2>(metal::vec<bfloat, 4>(w1)));
        wdst[3] = uint4(as_type<uint2>(metal::vec<bfloat, 4>(w2)), as_type<uint2>(metal::vec<bfloat, 4>(w3)));
    }

    static QS_DEVICE QS_FORCEINLINE uint4 unpack16_i8(Pack16 p, Sel16 sel) {
        metal::float4 w0, w1, w2, w3;
        decode16_raw(p, sel, w0, w1, w2, w3);
        return uint4(
            as_type<uint>(metal::char4(w0)),
            as_type<uint>(metal::char4(w1)),
            as_type<uint>(metal::char4(w2)),
            as_type<uint>(metal::char4(w3))
        );
    }
#endif
};

} // namespace qs_hooks

#endif // TNX_HINT4V2_HALFBITS_DECODE_QKH_HPP



namespace qs_hooks {

struct Hint4v2S16D16UnpackLoader {
    QS_STATIC_CONSTEXPR bool kMs8Bit = Hint4v2S16D16Params::kMs8Bit;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 4u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_w_pack[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint2 loadPack16(QS_CONST_REF(Bindings) b, size_t idx16) {
        return reinterpret_cast<const device uint2*>(b.qs__op_w_pack)[idx16];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uchar loadMScaleU8(QS_CONST_REF(Bindings) b, size_t idx16) {
        return reinterpret_cast<const device uchar*>(b.qs__op_m_scales)[idx16];
    }

    static QS_DEVICE QS_FORCEINLINE uint4 unpack16(uint2 pw, uint sel) {
        float s, d;
        Hint4v2S16D16Params::decode_sd(sel, s, d);
        return HalfBitsDecode::unpack_chunk16_scale_shift_i8(pw, s, d);
    }
#endif
};

/// Width-parameterized `b256-plane` G16 -> INT8 unpack loader (`Bits` in `{3, 5, 6}`).
template <qs_u32 Bits>
struct HintV2PlaneUnpackLoader {
    typedef HalfBitsPlaneDecode<Bits> Plane;
    QS_STATIC_CONSTEXPR bool kMs8Bit = true;
    QS_STATIC_CONSTEXPR qs_u32 kBits = Bits;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_w_pack[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uchar loadMScaleU8(QS_CONST_REF(Bindings) b, size_t idx16) {
        return reinterpret_cast<const device uchar*>(b.qs__op_m_scales)[idx16];
    }
#endif
};

struct Hint2v2G8M5UnpackLoader {
    typedef HalfBitsPlaneDecode<2u> Plane;
    QS_STATIC_CONSTEXPR bool kMs8Bit = true;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 2u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_w_pack[ctx.col_idx];
    }
};

struct Hint5v2S16D16UnpackLoader {
    typedef HintV2PlaneUnpackLoader<5u> Impl;
    typedef Impl::Plane Plane;
    QS_STATIC_CONSTEXPR bool kMs8Bit = Impl::kMs8Bit;
    QS_STATIC_CONSTEXPR qs_u32 kBits = Impl::kBits;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u8 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uchar loadMScaleU8(QS_CONST_REF(Bindings) b, size_t idx16) {
        return Impl::loadMScaleU8(b, idx16);
    }
#endif
};

struct Hint6v2S16D16UnpackLoader {
    typedef HintV2PlaneUnpackLoader<6u> Impl;
    typedef Impl::Plane Plane;
    QS_STATIC_CONSTEXPR bool kMs8Bit = Impl::kMs8Bit;
    QS_STATIC_CONSTEXPR qs_u32 kBits = Impl::kBits;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u8 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uchar loadMScaleU8(QS_CONST_REF(Bindings) b, size_t idx16) {
        return Impl::loadMScaleU8(b, idx16);
    }
#endif
};

struct Hint3v2S16D16UnpackLoader {
    typedef HintV2PlaneUnpackLoader<3u> Impl;
    typedef Impl::Plane Plane;
    QS_STATIC_CONSTEXPR bool kMs8Bit = Impl::kMs8Bit;
    QS_STATIC_CONSTEXPR qs_u32 kBits = Impl::kBits;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u8 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uchar loadMScaleU8(QS_CONST_REF(Bindings) b, size_t idx16) {
        return Impl::loadMScaleU8(b, idx16);
    }
#endif
};

struct Hint4v2UnpackStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(qs_i8 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_q_out[ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeI8x16(QS_CONST_REF(Bindings) b, size_t idx16, uint4 val) {
        reinterpret_cast<device uint4*>(b.qs__op_q_out)[idx16] = val;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct Hint4v2UnpackG16Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() { return 0u; }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        const uint lane = QS_HW_LANE_ID();
        const uint tid = QS_HW_WARP_ID() * 32u + lane;
        const size_t total_chunks16 = size_t(p.qs__op_total_rows) * (size_t(p.qs__op_k_dim) >> 4);
        constexpr uint CHUNKS16_PER_THREAD = 32u;
        constexpr size_t CHUNKS16_PER_TG = 256u * CHUNKS16_PER_THREAD;
        const size_t total_blocks = (total_chunks16 + CHUNKS16_PER_TG - 1u) / CHUNKS16_PER_TG;
        const size_t grid_stride = (p.qs__op_grid_blocks > 0u) ? size_t(p.qs__op_grid_blocks) : total_blocks;

        for (size_t blk = size_t(QS_BLOCK_IDX_X()); blk < total_blocks; blk += grid_stride) {
            const size_t base16 = blk * CHUNKS16_PER_TG + size_t(tid);
            const size_t sg_base16 = base16 - size_t(lane);
            const bool fast_full = (sg_base16 + size_t(CHUNKS16_PER_THREAD - 1u) * 256u + 31u) < total_chunks16;

            if (fast_full) {
                if constexpr (Loader::kBits == 4u) {
                    const device uint2* w_base = reinterpret_cast<const device uint2*>(b.qs__op_w_pack) + base16;
                    const device uint4* ms_base = reinterpret_cast<const device uint4*>(b.qs__op_m_scales) + (sg_base16 >> 4);
                    device uint4* out_base = reinterpret_cast<device uint4*>(b.qs__op_q_out) + base16;
                    const ushort sg_half = ushort(lane >> 4);
                    const bool ms_hi_pair = (lane & 8u) != 0u;
                    const bool ms_hi_word = (lane & 4u) != 0u;
                    const uint ms_bsh = (lane & 3u) << 3u;
                    uint2 pw_cur = w_base[0];
                    uint4 ms_cur = (lane < 2u) ? ms_base[lane] : uint4(0u);
#pragma clang loop unroll_count(4)
                    for (uint u = 0u; u < CHUNKS16_PER_THREAD; ++u) {
                        const uint off = u * 256u;
                        uint2 pw_nxt = uint2(0u);
                        uint4 ms_nxt = uint4(0u);
                        if (u + 1u < CHUNKS16_PER_THREAD) {
                            pw_nxt = w_base[off + 256u];
                            ms_nxt = (lane < 2u) ? ms_base[(u + 1u) * 16u + lane] : uint4(0u);
                        }
                        const uint4 ms_bcast = metal::simd_shuffle(ms_cur, sg_half);
                        const uint ms_w = ms_hi_pair
                            ? (ms_hi_word ? ms_bcast.w : ms_bcast.z)
                            : (ms_hi_word ? ms_bcast.y : ms_bcast.x);
                        const uint sel = (ms_w >> ms_bsh) & 0xFFu;
                        out_base[off] = Loader::unpack16(pw_cur, sel);
                        pw_cur = pw_nxt;
                        ms_cur = ms_nxt;
                    }
                } else {
                    typedef typename Loader::Plane Plane;
                    typedef typename Plane::Pack16 Pack16;
                    const uint sub = lane & 15u;
                    const device uchar* w_blk_base = b.qs__op_w_pack + (base16 >> 4) * size_t(Plane::kBlockBytes);
                    constexpr uint BLK_STEP_BYTES = 16u * Plane::kBlockBytes;
                    constexpr uint MS_STEP_BYTES = 16u * Plane::kMsBlockBytes;
                    const device uchar* ms_blk_base = (Loader::kBits == 2u)
                        ? (b.qs__op_m_scales + (base16 >> 4) * size_t(Plane::kMsBlockBytes))
                        : nullptr;
                    const device uint4* ms_base = (Loader::kBits == 2u)
                        ? nullptr
                        : (reinterpret_cast<const device uint4*>(b.qs__op_m_scales) + (sg_base16 >> 4));
                    device uint4* out_base = reinterpret_cast<device uint4*>(b.qs__op_q_out) + base16;
                    const ushort sg_half = ushort(lane >> 4);
                    const bool ms_hi_pair = (lane & 8u) != 0u;
                    const bool ms_hi_word = (lane & 4u) != 0u;
                    const uint ms_bsh = (lane & 3u) << 3u;
                    Pack16 pw_cur = Plane::load16_at_blk(w_blk_base, sub);
                    typename Plane::Sel16 sel2_cur = {};
                    uint4 ms_cur = uint4(0u);
                    if constexpr (Loader::kBits == 2u) {
                        sel2_cur = Plane::load_sel16_at_blk(ms_blk_base, sub);
                    } else {
                        ms_cur = (lane < 2u) ? ms_base[lane] : uint4(0u);
                    }
#pragma clang loop unroll_count(4)
                    for (uint u = 0u; u < CHUNKS16_PER_THREAD; ++u) {
                        const uint off = u * 256u;
                        Pack16 pw_nxt = Plane::zero16();
                        typename Plane::Sel16 sel2_nxt = {};
                        uint4 ms_nxt = uint4(0u);
                        if (u + 1u < CHUNKS16_PER_THREAD) {
                            pw_nxt = Plane::load16_at_blk(w_blk_base + size_t(u + 1u) * size_t(BLK_STEP_BYTES), sub);
                            if constexpr (Loader::kBits == 2u) {
                                sel2_nxt = Plane::load_sel16_at_blk(ms_blk_base + size_t(u + 1u) * size_t(MS_STEP_BYTES), sub);
                            } else {
                                ms_nxt = (lane < 2u) ? ms_base[(u + 1u) * 16u + lane] : uint4(0u);
                            }
                        }
                        if constexpr (Loader::kBits == 2u) {
                            out_base[off] = Plane::unpack16_i8(pw_cur, sel2_cur);
                            sel2_cur = sel2_nxt;
                        } else {
                            const uint4 ms_bcast = metal::simd_shuffle(ms_cur, sg_half);
                            const uint ms_w = ms_hi_pair
                                ? (ms_hi_word ? ms_bcast.w : ms_bcast.z)
                                : (ms_hi_word ? ms_bcast.y : ms_bcast.x);
                            const uint sel = (ms_w >> ms_bsh) & 0xFFu;
                            out_base[off] = Plane::unpack16_i8(pw_cur, sel);
                            ms_cur = ms_nxt;
                        }
                        pw_cur = pw_nxt;
                    }
                }
            } else {
                for (uint u = 0u; u < CHUNKS16_PER_THREAD; ++u) {
                    const size_t idx16 = base16 + size_t(u) * 256u;
                    if (idx16 < total_chunks16) {
                        if constexpr (Loader::kBits == 4u) {
                            const uint2 pw = Loader::loadPack16(b, idx16);
                            const uint sel = uint(Loader::loadMScaleU8(b, idx16));
                            Store::storeI8x16(b, idx16, Loader::unpack16(pw, sel));
                        } else {
                            typedef typename Loader::Plane Plane;
                            const typename Plane::Pack16 pw = Plane::load16_at_blk(
                                b.qs__op_w_pack + (idx16 >> 4) * size_t(Plane::kBlockBytes),
                                uint(idx16 & 15u)
                            );
                            Store::storeI8x16(b, idx16, Plane::unpack16_i8(pw, Plane::load_tail_sel(b.qs__op_m_scales, idx16)));
                        }
                    }
                }
            }
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_NAX_INT8_HINT4V2_UNPACK_CORE_QKH_HPP


// SPDX-License-Identifier: Apache-2.0
// AUTO-GENERATED by quickgroup-fusion from Zig comptime KernelNode graph `nax_int8_hint5v2_s16d16_unpack_g16_i8` (backend=metal).
// MathOrder selector: .fast_lossless (no precision or bit-exact claim).

namespace qs_hooks {
struct Hint5v2S16D16UnpackLoader;
#ifndef QS_NODE_CTX__Hint5v2S16D16UnpackLoader__DEFINED
#define QS_NODE_CTX__Hint5v2S16D16UnpackLoader__DEFINED
struct Hint5v2S16D16UnpackLoader__Ctx {
    qs_u32 col_idx;
    QS_GLOBAL_CONST_PTR(qs_u8) qs__op_w_pack;
    QS_GLOBAL_CONST_PTR(qs_u8) qs__op_m_scales;
};
#endif
} // namespace qs_hooks
namespace qs_hooks {
struct Hint4v2UnpackStore;
#ifndef QS_NODE_CTX__Hint4v2UnpackStore__DEFINED
#define QS_NODE_CTX__Hint4v2UnpackStore__DEFINED
struct Hint4v2UnpackStore__Ctx {
    qs_u32 col_idx;
    QS_GLOBAL_PTR(qs_i8) qs__op_q_out;
};
#endif
} // namespace qs_hooks

namespace qs_gen__nax_int8_hint5v2_s16d16_unpack_g16_i8__metal {

struct Params {
    qs_u32 qs__op_total_rows;
    qs_u32 qs__op_k_dim;
    qs_u32 qs__op_grid_blocks;
};
QS_STATIC_ASSERT(sizeof(Params) == 12u, "Params size mismatch vs Zig HostParams");
QS_STATIC_ASSERT(alignof(Params) == 4u, "Params align mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_total_rows) == 0u, "Params.total_rows offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_k_dim) == 4u, "Params.k_dim offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_grid_blocks) == 8u, "Params.grid_blocks offset mismatch vs Zig HostParams");

struct BindingSlots {
    QS_STATIC_CONSTEXPR qs_u32 slot__w_pack = 0u;
    QS_STATIC_CONSTEXPR qs_u32 slot__m_scales = 1u;
    QS_STATIC_CONSTEXPR qs_u32 slot__q_out = 2u;
    QS_STATIC_CONSTEXPR qs_u32 slot_params = 3u;
    QS_STATIC_CONSTEXPR qs_u32 buffer_count = 3u;
};

struct Bindings {
    QS_GLOBAL_CONST_PTR(qs_u8) qs__op_w_pack;
    QS_GLOBAL_CONST_PTR(qs_u8) qs__op_m_scales;
    QS_GLOBAL_PTR(qs_i8) qs__op_q_out;
};

struct Coord {
    qs_u32 row_idx;
    qs_u32 col_idx;
    qs_u32 k_idx;
    qs_u32 batch_idx;
    qs_u32 group_idx;
    qs_u32 lane_idx;
    qs_u32 warp_idx;
    qs_u32 row_len;
    qs_u32 head_idx;
};

#ifdef QS_HOST_ABI_CHECK
// Node: nax_int8_hint5v2_s16d16_unpack_g16_i8_loader (granularity=.row_segment)
template <typename Qs__HookT>
struct Hint5v2S16D16UnpackLoader__CheckSig {
    typedef qs_u8 (*qs__expected_fn_t)(const ::qs_hooks::Hint5v2S16D16UnpackLoader__Ctx&);
    template <typename Qs__H>
    static char qs__match_apply(decltype(static_cast<qs__expected_fn_t>(&Qs__H::apply))*);
    template <typename Qs__H>
    static int qs__match_apply(...);
    QS_STATIC_CONSTEXPR bool qs__sig_ok = (sizeof(qs__match_apply<Qs__HookT>(0)) == sizeof(char));
    struct Qs__ApplyFallback { int apply; };
    template <typename Qs__H> struct Qs__ApplyProbe : Qs__H, Qs__ApplyFallback {};
    template <typename Qs__H>
    static char qs__no_apply_member(decltype(&Qs__ApplyProbe<Qs__H>::apply)*);
    template <typename Qs__H>
    static int qs__no_apply_member(...);
    QS_STATIC_CONSTEXPR bool qs__has_apply = (sizeof(qs__no_apply_member<Qs__HookT>(0)) != sizeof(char));
    QS_STATIC_CONSTEXPR bool qs__complete = (sizeof(Qs__HookT) > 0u);
    QS_STATIC_ASSERT(qs__complete, "nax_int8_hint5v2_s16d16_unpack_g16_i8_loader: non-element HookT must be a complete type");
    QS_STATIC_ASSERT(!qs__has_apply || qs__sig_ok, "nax_int8_hint5v2_s16d16_unpack_g16_i8_loader: non-element HookT::apply signature mismatch vs matched TypePair");
    QS_STATIC_CONSTEXPR bool ok = qs__complete && (!qs__has_apply || qs__sig_ok);
};

// Node: nax_int8_hint5v2_s16d16_unpack_g16_i8_store (granularity=.row_segment)
template <typename Qs__HookT>
struct Hint4v2UnpackStore__CheckSig {
    typedef qs_i8 (*qs__expected_fn_t)(qs_i8, const ::qs_hooks::Hint4v2UnpackStore__Ctx&);
    template <typename Qs__H>
    static char qs__match_apply(decltype(static_cast<qs__expected_fn_t>(&Qs__H::apply))*);
    template <typename Qs__H>
    static int qs__match_apply(...);
    QS_STATIC_CONSTEXPR bool qs__sig_ok = (sizeof(qs__match_apply<Qs__HookT>(0)) == sizeof(char));
    struct Qs__ApplyFallback { int apply; };
    template <typename Qs__H> struct Qs__ApplyProbe : Qs__H, Qs__ApplyFallback {};
    template <typename Qs__H>
    static char qs__no_apply_member(decltype(&Qs__ApplyProbe<Qs__H>::apply)*);
    template <typename Qs__H>
    static int qs__no_apply_member(...);
    QS_STATIC_CONSTEXPR bool qs__has_apply = (sizeof(qs__no_apply_member<Qs__HookT>(0)) != sizeof(char));
    QS_STATIC_CONSTEXPR bool qs__complete = (sizeof(Qs__HookT) > 0u);
    QS_STATIC_ASSERT(qs__complete, "nax_int8_hint5v2_s16d16_unpack_g16_i8_store: non-element HookT must be a complete type");
    QS_STATIC_ASSERT(!qs__has_apply || qs__sig_ok, "nax_int8_hint5v2_s16d16_unpack_g16_i8_store: non-element HookT::apply signature mismatch vs matched TypePair");
    QS_STATIC_CONSTEXPR bool ok = qs__complete && (!qs__has_apply || qs__sig_ok);
};

#endif // QS_HOST_ABI_CHECK

template <typename Slot__src_index, typename Slot__dst_index, typename Slot__in, typename Slot__store>
struct Inst {
    typedef Slot__src_index src_index_t;
    typedef Slot__dst_index dst_index_t;
    typedef Slot__in in_t;
    typedef Slot__store store_t;
};

typedef Inst<
    ::QsIdentityHook,
    ::QsIdentityHook,
    ::qs_hooks::Hint5v2S16D16UnpackLoader,
    ::qs_hooks::Hint4v2UnpackStore
> InstBinding;

struct Binding {
    typedef ::qs_gen__nax_int8_hint5v2_s16d16_unpack_g16_i8__metal::Coord Coord;
    typedef ::qs_gen__nax_int8_hint5v2_s16d16_unpack_g16_i8__metal::Bindings Bindings;
    typedef ::qs_gen__nax_int8_hint5v2_s16d16_unpack_g16_i8__metal::Params Params;
    typedef InstBinding::src_index_t src_index_t;
    typedef InstBinding::dst_index_t dst_index_t;
    typedef InstBinding::in_t in_t;
    typedef InstBinding::store_t store_t;
    template <typename Qs__T, typename> struct qs__defer { typedef Qs__T type; };
#ifdef QS_HOST_ABI_CHECK
    template <typename Qs__Dummy = void>
    struct VerifyHooks {
        QS_STATIC_CONSTEXPR bool ok =
            Hint5v2S16D16UnpackLoader__CheckSig<typename qs__defer<::qs_hooks::Hint5v2S16D16UnpackLoader, Qs__Dummy>::type>::ok &&
            Hint4v2UnpackStore__CheckSig<typename qs__defer<::qs_hooks::Hint4v2UnpackStore, Qs__Dummy>::type>::ok;
    };
#endif // QS_HOST_ABI_CHECK
    template <typename Qs__V, typename Qs__Params = Params>
    static QS_DEVICE QS_FORCEINLINE Qs__V eval_src_index(Qs__V qs__v, QS_CONST_REF(Bindings), QS_PARAM_REF(Qs__Params), QS_CONST_REF(Coord)) {
        return qs__v;
    }
    template <typename Qs__V, typename Qs__Params = Params>
    static QS_DEVICE QS_FORCEINLINE Qs__V eval_dst_index(Qs__V qs__v, QS_CONST_REF(Bindings), QS_PARAM_REF(Qs__Params), QS_CONST_REF(Coord)) {
        return qs__v;
    }
    template <typename Qs__Params = Params>
    static QS_DEVICE QS_FORCEINLINE qs_u8 eval_in(QS_CONST_REF(Bindings) qs__b, QS_PARAM_REF(Qs__Params) qs__p, QS_CONST_REF(Coord) qs__c) {
        (void)qs__b;
        (void)qs__p;
        (void)qs__c;
        ::qs_hooks::Hint5v2S16D16UnpackLoader__Ctx qs__ctx_0;
        qs__ctx_0.col_idx = qs__c.col_idx;
        qs__ctx_0.qs__op_w_pack = qs__b.qs__op_w_pack;
        qs__ctx_0.qs__op_m_scales = qs__b.qs__op_m_scales;
        const qs_u8 qs__v_0 = qs__defer<::qs_hooks::Hint5v2S16D16UnpackLoader, Qs__Params>::type::apply(qs__ctx_0);
        return qs__v_0;
    }
    template <typename Qs__Params = Params>
    static QS_DEVICE QS_FORCEINLINE qs_i8 eval_store(qs_i8 qs__in, QS_CONST_REF(Bindings) qs__b, QS_PARAM_REF(Qs__Params) qs__p, QS_CONST_REF(Coord) qs__c) {
        (void)qs__b;
        (void)qs__p;
        (void)qs__c;
        ::qs_hooks::Hint4v2UnpackStore__Ctx qs__ctx_0;
        qs__ctx_0.col_idx = qs__c.col_idx;
        qs__ctx_0.qs__op_q_out = qs__b.qs__op_q_out;
        const qs_i8 qs__v_0 = qs__defer<::qs_hooks::Hint4v2UnpackStore, Qs__Params>::type::apply(qs__in, qs__ctx_0);
        return qs__v_0;
    }
    template <typename Qs__Params = Params, typename... Qs__Args>
    static QS_DEVICE QS_FORCEINLINE void call_store(QS_CONST_REF(Bindings) qs__b, QS_PARAM_REF(Qs__Params) qs__p, QS_CONST_REF(Coord) qs__c, Qs__Args... qs__args) {
        (void)qs__b;
        (void)qs__p;
        (void)qs__c;
        ::qs_hooks::Hint4v2UnpackStore__Ctx qs__ctx;
        qs__ctx.col_idx = qs__c.col_idx;
        qs__ctx.qs__op_q_out = qs__b.qs__op_q_out;
        qs__defer<::qs_hooks::Hint4v2UnpackStore, Qs__Params>::type::apply(qs__args..., qs__ctx);
    }
};

} // namespace qs_gen__nax_int8_hint5v2_s16d16_unpack_g16_i8__metal

#define QS_ARGS__nax_int8_hint5v2_s16d16_unpack_g16_i8__metal \
    QS_BUF_IN(qs_u8, qs__op_w_pack, 0), \
    QS_BUF_IN(qs_u8, qs__op_m_scales, 1), \
    QS_BUF_OUT(qs_i8, qs__op_q_out, 2), \
    QS_PARAM(::qs_gen__nax_int8_hint5v2_s16d16_unpack_g16_i8__metal::Params, qs__params, 3)

#ifdef QS_HOST_ABI_CHECK
namespace qs_gen__nax_int8_hint5v2_s16d16_unpack_g16_i8__metal {
static inline void verify_row_abi(QS_ARGS__nax_int8_hint5v2_s16d16_unpack_g16_i8__metal) {
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__nax_int8_hint5v2_s16d16_unpack_g16_i8__metal::Params::qs__op_total_rows), qs_u32>::value), "total_rows: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__nax_int8_hint5v2_s16d16_unpack_g16_i8__metal::Params::qs__op_k_dim), qs_u32>::value), "k_dim: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__nax_int8_hint5v2_s16d16_unpack_g16_i8__metal::Params::qs__op_grid_blocks), qs_u32>::value), "grid_blocks: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_w_pack), const qs_u8*>::value), "w_pack: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_hint5v2_s16d16_unpack_g16_i8__metal::BindingSlots::slot__w_pack == 0u, "w_pack: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_w_pack;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_m_scales), const qs_u8*>::value), "m_scales: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_hint5v2_s16d16_unpack_g16_i8__metal::BindingSlots::slot__m_scales == 1u, "m_scales: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_m_scales;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_q_out), qs_i8*>::value), "q_out: buffer_wo must be writable");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_hint5v2_s16d16_unpack_g16_i8__metal::BindingSlots::slot__q_out == 2u, "q_out: buffer_wo slot must be dense 0..N-1");
    (void)qs__op_q_out;
    QS_STATIC_ASSERT(::qs_gen__nax_int8_hint5v2_s16d16_unpack_g16_i8__metal::BindingSlots::slot_params == 3u, "Params slot must equal buffer_count");
    (void)qs__params;
}
} // namespace qs_gen__nax_int8_hint5v2_s16d16_unpack_g16_i8__metal
#endif // QS_HOST_ABI_CHECK

// SPDX-License-Identifier: Apache-2.0
// AUTO-GENERATED portable device kernel for `nax_int8_hint5v2_s16d16_unpack_g16_i8` (backend=metal, order=.fast_lossless).

QS_KERNEL qs_fus__nax_int8_hint5v2_s16d16_unpack_g16_i8(
    QS_ARGS__nax_int8_hint5v2_s16d16_unpack_g16_i8__metal
    QS_METAL_MIN_ATTRS
) {
    ::qs_gen__nax_int8_hint5v2_s16d16_unpack_g16_i8__metal::Bindings qs__b = { qs__op_w_pack, qs__op_m_scales, qs__op_q_out };
    ::qs_cores::Hint4v2UnpackG16Core::template run<::qs_gen__nax_int8_hint5v2_s16d16_unpack_g16_i8__metal::Binding>(qs__b, qs__params QS_METAL_MIN_PASS_ATTRS);
}

