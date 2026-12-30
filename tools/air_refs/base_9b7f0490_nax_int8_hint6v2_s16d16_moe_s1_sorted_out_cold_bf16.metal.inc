
// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Grouped HINT4L-G16 MoE Stage-1 Fast GEMV Core (`L9`, `M >= 4`).
//
// Exact 0-ULP port of `hint4l_moe_grouped_gemv_fast` (`HINT4_MOE_MODE == 17`, `HINT4_N_LUT == 16`,
// `GROUP_SIZE == 16`, `K == 2048`, `N == 1024`, `K_TOP == 8`, `IS_STAGE1 == 1`, `APPLY_SCORE == 0`,
// `S2_ITERS == 1`, `H4_S1_REUSE == 0`, `H4_S1_SWIGLU == 0`, `H4_CNT1_FAST == 0`):
//   Covers `L9` (19,000 served calls across `M=4..12`, `max_u=32..96`).
//   Zero static SMEM, 3 stack allocas (reference-matched kept/ids_o arrays), zero scalar params.
//   Grid: `(1, 64, max_u)` threadgroups, Threadgroup: `(32, 8, 1)` (8 SGs/TG).

#ifndef QS_HINT4L_MOE_GROUPED_S1_CORE_QKH_HPP
#define QS_HINT4L_MOE_GROUPED_S1_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif
// SPDX-License-Identifier: Apache-2.0
// Single-owner HINT v2 (HINT3/HINT4/HINT5/HINT6, 16s x 16d, `b256-plane`) half-bits weight
// decoders and scale/shift parameter formulas.
//
// Reference spec & packed decoder (`davidtai/turbonax#301`):
//   - Formula & hex constants : `tools/quantize/formats/formula_lut.py:141-171` (`verify_f32_fma` `:106-138`)
//       s = float((sel & 15) + b) * kScale
//       d = fma(float(sel >> 4), 2.0f * kShift, -15.0f * kShift)
//       q = rint(fma(h, s, d))
//   - `b256-plane` code layout: `tools/quantize/formats/block_lut.py:345-370` (`unpack_codes_b256_plane`)
//       32 * Bits bytes per 256-weight block:
//         B=3 (96 B) : [0..63]  2-bit pair-interleaved lo (`uint`/G16), [64..95]  1-bit sign hi (`ushort`/G16)
//         B=4 (128 B): [0..127] 4-bit nibble lo (`uint2`/G16),          no hi plane (locked HINT4 v2)
//         B=5 (160 B): [0..127] 4-bit nibble lo (`uint2`/G16),          [128..159] 1-bit sign hi (`ushort`/G16)
//         B=6 (192 B): [0..127] 4-bit nibble lo (`uint2`/G16),          [128..191] 2-bit pair-interleaved hi (`uint`/G16)
//   - Packed int8 output      : `tools/quantize/hint_v2.py:278-323` (`decode_packed` -> exact `int8`, so zero is `+0.0f`)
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

    /// Decodes 16 packed 4-bit weights (`pw`) to 16 signed `int8_t` bytes packed in `uint4`
    /// for NAX INT8 threadgroup staging (exact since `[-127, +127]` integers fit in `int8_t`
    /// directly via single-step `char4(rint(...))` without an intermediate `int4` or `+0.0f`).
    static QS_DEVICE QS_FORCEINLINE uint4 unpack_chunk16_scale_shift_i8(uint2 pw, float s, float d) {
        metal::float4 w0, w1, w2, w3;
        decode8_scale_shift_raw(pw.x, s, d, w0, w1);
        decode8_scale_shift_raw(pw.y, s, d, w2, w3);
        return uint4(
            as_type<uint>(metal::char4(w0)),
            as_type<uint>(metal::char4(w1)),
            as_type<uint>(metal::char4(w2)),
            as_type<uint>(metal::char4(w3))
        );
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
struct HalfBitsPlaneDecode<5u> {
    typedef HintV2Params<5u> Params;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 5u;
    QS_STATIC_CONSTEXPR qs_u32 kBlockBytes = Params::kBlockBytes; // 160
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    struct Pack16 {
        uint2 lo;
        ushort hi;
    };
    struct Pack32 {
        uint4 lo;
        uint hi;
    };

    static QS_DEVICE QS_FORCEINLINE Pack16 zero16() { return { uint2(0u), ushort(0u) }; }
    static QS_DEVICE QS_FORCEINLINE Pack32 zero32() { return { uint4(0u), 0u }; }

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

    static QS_DEVICE QS_FORCEINLINE uint4 unpack16_i8(Pack16 p, uint sel) {
        float s, d;
        Params::decode_sd(sel, s, d);
        metal::float4 w0, w1, w2, w3;
        decode16_raw(p, s, d, w0, w1, w2, w3);
        return uint4(
            as_type<uint>(metal::char4(w0)),
            as_type<uint>(metal::char4(w1)),
            as_type<uint>(metal::char4(w2)),
            as_type<uint>(metal::char4(w3))
        );
    }
#endif
};

template <>
struct HalfBitsPlaneDecode<6u> {
    typedef HintV2Params<6u> Params;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 6u;
    QS_STATIC_CONSTEXPR qs_u32 kBlockBytes = Params::kBlockBytes; // 192
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    struct Pack16 {
        uint2 lo;
        uint hi;
    };
    struct Pack32 {
        uint4 lo;
        uint2 hi;
    };

    static QS_DEVICE QS_FORCEINLINE Pack16 zero16() { return { uint2(0u), 0u }; }
    static QS_DEVICE QS_FORCEINLINE Pack32 zero32() { return { uint4(0u), uint2(0u) }; }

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

    static QS_DEVICE QS_FORCEINLINE uint4 unpack16_i8(Pack16 p, uint sel) {
        float s, d;
        Params::decode_sd(sel, s, d);
        metal::float4 w0, w1, w2, w3;
        decode16_raw(p, s, d, w0, w1, w2, w3);
        return uint4(
            as_type<uint>(metal::char4(w0)),
            as_type<uint>(metal::char4(w1)),
            as_type<uint>(metal::char4(w2)),
            as_type<uint>(metal::char4(w3))
        );
    }
#endif
};

template <>
struct HalfBitsPlaneDecode<3u> {
    typedef HintV2Params<3u> Params;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 3u;
    QS_STATIC_CONSTEXPR qs_u32 kBlockBytes = Params::kBlockBytes; // 96
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    struct Pack16 {
        uint lo;
        ushort hi;
    };
    struct Pack32 {
        uint2 lo;
        uint hi;
    };

    static QS_DEVICE QS_FORCEINLINE Pack16 zero16() { return { 0u, ushort(0u) }; }
    static QS_DEVICE QS_FORCEINLINE Pack32 zero32() { return { uint2(0u), 0u }; }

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

    static QS_DEVICE QS_FORCEINLINE uint4 unpack16_i8(Pack16 p, uint sel) {
        float s, d;
        Params::decode_sd(sel, s, d);
        metal::float4 w0, w1, w2, w3;
        decode16_raw(p, s, d, w0, w1, w2, w3);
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



#ifndef TNX_H4_DECODE_S1_K
#error "TNX_H4_DECODE_S1_K must be defined by turbonax-fusion-gen from graphs.H4_DECODE_S1_K"
#endif
#ifndef TNX_H4_DECODE_S1_N
#error "TNX_H4_DECODE_S1_N must be defined by turbonax-fusion-gen from graphs.H4_DECODE_S1_N"
#endif
#ifndef TNX_H4_DECODE_S1_TOPK
#error "TNX_H4_DECODE_S1_TOPK must be defined by turbonax-fusion-gen from graphs.H4_DECODE_S1_TOPK"
#endif

static_assert(TNX_H4_DECODE_S1_K == 2048 && TNX_H4_DECODE_S1_N == 1024 && TNX_H4_DECODE_S1_TOPK == 8,
              "Hint4lMoeGroupedS1Core expects K=2048, N=1024, K_TOP=8");

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
constant float TNX_H4_GRP_S1_LUT_G16_F32[256] = {
  -36.0f, -27.0f, -21.0f, -16.0f, -12.0f,  -9.0f,  -5.0f,  -2.0f,   2.0f,   5.0f,   9.0f,  12.0f,  16.0f,  21.0f,  27.0f,  36.0f,
  -42.0f, -32.0f, -25.0f, -19.0f, -14.0f, -10.0f,  -6.0f,  -2.0f,   2.0f,   6.0f,  10.0f,  14.0f,  19.0f,  25.0f,  32.0f,  42.0f,
  -48.0f, -36.0f, -28.0f, -22.0f, -16.0f, -11.0f,  -7.0f,  -2.0f,   2.0f,   7.0f,  11.0f,  16.0f,  22.0f,  28.0f,  36.0f,  48.0f,
  -54.0f, -41.0f, -32.0f, -25.0f, -19.0f, -13.0f,  -8.0f,  -3.0f,   3.0f,   8.0f,  13.0f,  19.0f,  25.0f,  32.0f,  41.0f,  54.0f,
  -60.0f, -45.0f, -35.0f, -28.0f, -21.0f, -14.0f,  -9.0f,  -3.0f,   3.0f,   9.0f,  14.0f,  21.0f,  28.0f,  35.0f,  45.0f,  60.0f,
  -66.0f, -50.0f, -39.0f, -30.0f, -23.0f, -16.0f,  -9.0f,  -3.0f,   3.0f,   9.0f,  16.0f,  23.0f,  30.0f,  39.0f,  50.0f,  66.0f,
  -72.0f, -55.0f, -43.0f, -33.0f, -25.0f, -17.0f, -10.0f,  -3.0f,   3.0f,  10.0f,  17.0f,  25.0f,  33.0f,  43.0f,  55.0f,  72.0f,
  -78.0f, -59.0f, -46.0f, -36.0f, -27.0f, -19.0f, -11.0f,  -4.0f,   4.0f,  11.0f,  19.0f,  27.0f,  36.0f,  46.0f,  59.0f,  78.0f,
  -83.0f, -64.0f, -50.0f, -39.0f, -29.0f, -20.0f, -12.0f,  -4.0f,   4.0f,  12.0f,  20.0f,  29.0f,  39.0f,  50.0f,  64.0f,  83.0f,
  -90.0f, -68.0f, -54.0f, -42.0f, -31.0f, -22.0f, -13.0f,  -4.0f,   4.0f,  13.0f,  22.0f,  31.0f,  42.0f,  54.0f,  68.0f,  90.0f,
 -100.0f, -71.0f, -57.0f, -44.0f, -33.0f, -23.0f, -14.0f,  -5.0f,   5.0f,  14.0f,  23.0f,  33.0f,  44.0f,  57.0f,  71.0f, 100.0f,
  -94.0f, -78.0f, -61.0f, -47.0f, -35.0f, -25.0f, -15.0f,  -5.0f,   5.0f,  15.0f,  25.0f,  35.0f,  47.0f,  61.0f,  78.0f,  94.0f,
 -110.0f, -76.0f, -64.0f, -50.0f, -37.0f, -26.0f, -15.0f,  -5.0f,   5.0f,  15.0f,  26.0f,  37.0f,  50.0f,  64.0f,  76.0f, 110.0f,
 -104.0f, -84.0f, -68.0f, -53.0f, -40.0f, -28.0f, -16.0f,  -5.0f,   5.0f,  16.0f,  28.0f,  40.0f,  53.0f,  68.0f,  84.0f, 104.0f,
 -117.0f, -88.0f, -73.0f, -56.0f, -42.0f, -29.0f, -17.0f,  -6.0f,   6.0f,  17.0f,  29.0f,  42.0f,  56.0f,  73.0f,  88.0f, 117.0f,
 -127.0f, -91.0f, -75.0f, -58.0f, -44.0f, -31.0f, -18.0f,  -6.0f,   6.0f,  18.0f,  31.0f,  44.0f,  58.0f,  75.0f,  91.0f, 127.0f
};
#endif

namespace qs_hooks {

struct Hint4lGroupedS1Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_cold_offset = false;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 0u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 4u;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_u32 expert_u(QS_CONST_REF(Bindings) b, qs_u32 z) {
        (void)b;
        return z;
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S1_K + (size_t)ctx.col_idx];
    }
};

struct Hint4lColdS1Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_cold_offset = true;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 0u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 4u;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_u32 expert_u(QS_CONST_REF(Bindings) b, qs_u32 z) {
        return z + b.qs__op_hot_meta[0];
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S1_K + (size_t)ctx.col_idx];
    }
};

struct Hint4v2S16D16ColdS1Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_cold_offset = true;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 2u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 4u;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_u32 expert_u(QS_CONST_REF(Bindings) b, qs_u32 z) {
        return z + b.qs__op_hot_meta[0];
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S1_K + (size_t)ctx.col_idx];
    }
};

struct Hint5v2S16D16ColdS1Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_cold_offset = true;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 2u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 5u;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_u32 expert_u(QS_CONST_REF(Bindings) b, qs_u32 z) {
        return z + b.qs__op_hot_meta[0];
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S1_K + (size_t)ctx.col_idx];
    }
};

struct Hint6v2S16D16ColdS1Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_cold_offset = true;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 2u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 6u;

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_u32 expert_u(QS_CONST_REF(Bindings) b, qs_u32 z) {
        return z + b.qs__op_hot_meta[0];
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S1_K + (size_t)ctx.col_idx];
    }
};

struct Hint4lGroupedS1Bf16Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_out_sorted = false;

    static QS_DEVICE QS_FORCEINLINE size_t out_row(qs_u32 p_cur, qs_u32 pair_id) {
        (void)p_cur;
        return (size_t)pair_id;
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S1_N + (size_t)ctx.col_idx] = v;
        return v;
    }
};

struct Hint4lColdS1Bf16Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool is_out_sorted = true;

    static QS_DEVICE QS_FORCEINLINE size_t out_row(qs_u32 p_cur, qs_u32 pair_id) {
        (void)pair_id;
        return (size_t)p_cur;
    }

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S1_N + (size_t)ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct Hint4lMoeGroupedS1Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() { return 0u; }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE void load_x16_bf16(
        const device bfloat* xp,
        thread float4& x0,
        thread float4& x1,
        thread float4& x2,
        thread float4& x3
    ) {
        const device uint4* xu = reinterpret_cast<const device uint4*>(xp);
        const uint4 u0 = xu[0];
        const uint4 u1 = xu[1];
        x0 = float4(as_type<metal::vec<bfloat, 4>>(u0.xy));
        x1 = float4(as_type<metal::vec<bfloat, 4>>(u0.zw));
        x2 = float4(as_type<metal::vec<bfloat, 4>>(u1.xy));
        x3 = float4(as_type<metal::vec<bfloat, 4>>(u1.zw));
    }

    static QS_DEVICE QS_FORCEINLINE void decode16_const_f32(
        uint2 pw,
        uint m4,
        thread float4& w0,
        thread float4& w1,
        thread float4& w2,
        thread float4& w3
    ) {
        constant float* row = TNX_H4_GRP_S1_LUT_G16_F32 + (m4 << 4);
        const uint u0 = pw.x;
        const uint u1 = pw.y;
        w0 = float4(row[u0 & 0xFu], row[(u0 >> 4) & 0xFu], row[(u0 >> 8) & 0xFu], row[(u0 >> 12) & 0xFu]);
        w1 = float4(row[(u0 >> 16) & 0xFu], row[(u0 >> 20) & 0xFu], row[(u0 >> 24) & 0xFu], row[u0 >> 28]);
        w2 = float4(row[u1 & 0xFu], row[(u1 >> 4) & 0xFu], row[(u1 >> 8) & 0xFu], row[(u1 >> 12) & 0xFu]);
        w3 = float4(row[(u1 >> 16) & 0xFu], row[(u1 >> 20) & 0xFu], row[(u1 >> 24) & 0xFu], row[u1 >> 28]);
    }

    static QS_DEVICE QS_FORCEINLINE float dot16_wregs_f32(
        float4 w0, float4 w1, float4 w2, float4 w3,
        float4 x0, float4 x1, float4 x2, float4 x3
    ) {
        const float d0 = metal::dot(w0, x0) + metal::dot(w1, x1);
        const float d1 = metal::dot(w2, x2) + metal::dot(w3, x3);
        return d0 + d1;
    }

    static QS_DEVICE QS_FORCEINLINE float dot16_const_f32_regs(
        uint2 pw, uint m4, float4 x0, float4 x1, float4 x2, float4 x3
    ) {
        constant float* row = TNX_H4_GRP_S1_LUT_G16_F32 + (m4 << 4);
        const uint w0 = pw.x;
        const uint w1 = pw.y;
        const float d0 = metal::dot(float4(row[w0 & 0xFu], row[(w0 >> 4) & 0xFu], row[(w0 >> 8) & 0xFu], row[(w0 >> 12) & 0xFu]), x0)
                       + metal::dot(float4(row[(w0 >> 16) & 0xFu], row[(w0 >> 20) & 0xFu], row[(w0 >> 24) & 0xFu], row[w0 >> 28]), x1);
        const float d1 = metal::dot(float4(row[w1 & 0xFu], row[(w1 >> 4) & 0xFu], row[(w1 >> 8) & 0xFu], row[(w1 >> 12) & 0xFu]), x2)
                       + metal::dot(float4(row[(w1 >> 16) & 0xFu], row[(w1 >> 20) & 0xFu], row[(w1 >> 24) & 0xFu], row[w1 >> 28]), x3);
        return d0 + d1;
    }

    template <qs_u32 Fmt>
    static QS_DEVICE QS_FORCEINLINE void decode16_fmt(
        uint2 pw,
        uint sel,
        thread float4& w0,
        thread float4& w1,
        thread float4& w2,
        thread float4& w3
    ) {
        if constexpr (Fmt == 0u) {
            decode16_const_f32(pw, sel, w0, w1, w2, w3);
        } else {
            float s, d;
            ::qs_hooks::Hint4v2S16D16Params::decode_sd(sel, s, d);
            ::qs_hooks::HalfBitsDecode::decode16_scale_shift(pw, s, d, w0, w1, w2, w3);
        }
    }

    template <qs_u32 Fmt>
    static QS_DEVICE QS_FORCEINLINE float dot16_fmt_regs(
        uint2 pw, uint sel, float4 x0, float4 x1, float4 x2, float4 x3
    ) {
        if constexpr (Fmt == 0u) {
            return dot16_const_f32_regs(pw, sel, x0, x1, x2, x3);
        } else {
            float4 w0, w1, w2, w3;
            decode16_fmt<Fmt>(pw, sel, w0, w1, w2, w3);
            return dot16_wregs_f32(w0, w1, w2, w3, x0, x1, x2, x3);
        }
    }

    template <qs_u32 Fmt, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_sel_pair(
        QS_CONST_REF(Bindings) b,
        size_t g_idx,
        uint chunk32,
        uint m_sh0,
        uint m_sh1,
        thread uint& sel0,
        thread uint& sel1
    ) {
        if constexpr (Fmt == 2u) {
            const ushort ms16 = reinterpret_cast<const device ushort*>(b.qs__op_ms)[g_idx * 8u + size_t(chunk32)];
            sel0 = uint(ms16 & 0xFFu);
            sel1 = uint(ms16 >> 8u);
        } else {
            const ulong m64 = b.qs__op_ms[g_idx];
            sel0 = uint((m64 >> m_sh0) & 0xFul);
            sel1 = uint((m64 >> m_sh1) & 0xFul);
        }
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
        (void)p;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;
        constexpr int K = TNX_H4_DECODE_S1_K; // 2048
        constexpr int N = TNX_H4_DECODE_S1_N; // 1024
        constexpr int K_TOP = TNX_H4_DECODE_S1_TOPK; // 8
        constexpr int NB = K / 256; // 8

        const uint lane = uint(QS_HW_LANE_ID());
        const uint u = Loader::expert_u(b, uint(QS_BLOCK_IDX_Z()));
        if (u >= b.qs__op_num_active[0]) return;

        const int n0 = int(QS_BLOCK_IDX_Y() * 8u + QS_HW_WARP_ID()) * 2;
        if (n0 >= N) return;

        const uint ex = b.qs__op_active_exp[u];
        const uint p_lo = b.qs__op_exp_off[u];
        const uint p_hi = b.qs__op_exp_off[u + 1u];

        const size_t row_idx0 = size_t(ex) * size_t(N) + size_t(n0);
        constexpr size_t W_ROW_BYTES = (Loader::kBits == 4u) ? size_t(K / 2) : (size_t(NB) * size_t(32u * Loader::kBits));
        const device uchar* w_row0 = b.qs__op_w + row_idx0 * W_ROW_BYTES;
        const device uchar* w_row1 = w_row0 + W_ROW_BYTES;
        const size_t ms_base0 = row_idx0 * size_t(NB);
        const size_t ms_base1 = ms_base0 + size_t(NB);

        const device bfloat* X_ROT = reinterpret_cast<const device bfloat*>(b.qs__op_x_rot);
        device bfloat* Y = reinterpret_cast<device bfloat*>(b.qs__op_y);
        const device float* WS = b.qs__op_ws;
        const device uint* SORTED_PAIR = b.qs__op_sorted_pair;

        const uint blk4 = lane >> 3;
        const uint chunk32 = lane & 7u;
        const uint w_lane_off = blk4 * 128u + chunk32 * 16u;
        const uint x_lane_off = blk4 * 256u + chunk32 * 32u;
        const uint m_sh0 = chunk32 * 8u;
        const uint m_sh1 = m_sh0 + 4u;

        // 1-pair fast path (exact v1 moe.metal `if (p_lo + 1u == p_hi)`):
        // Avoids 8-accumulator / p_cnt-branch overhead for single-pair active experts (~80% at M=4).
        if (p_lo + 1u == p_hi) {
            const uint id0 = SORTED_PAIR[p_lo];
            const device bfloat* x_ptr0 = X_ROT + size_t(id0 / uint(K_TOP)) * size_t(K);
            float a00 = 0.0f;
            float a01 = 0.0f;
            for (int g0 = 0; g0 < NB; g0 += 4) {
                const size_t g_idx0 = ms_base0 + size_t(g0) + size_t(blk4);
                const size_t g_idx1 = ms_base1 + size_t(g0) + size_t(blk4);
                uint4 pw0 = uint4(0u), pw1 = uint4(0u);
                if constexpr (Loader::kBits == 4u) {
                    pw0 = *reinterpret_cast<const device uint4*>(w_row0 + size_t(g0) * 128u + w_lane_off);
                    pw1 = *reinterpret_cast<const device uint4*>(w_row1 + size_t(g0) * 128u + w_lane_off);
                }
                uint m00, m10, m01, m11;
                load_sel_pair<Loader::kHint4Format>(b, g_idx0, chunk32, m_sh0, m_sh1, m00, m10);
                load_sel_pair<Loader::kHint4Format>(b, g_idx1, chunk32, m_sh0, m_sh1, m01, m11);
                const float ws0 = WS[g_idx0];
                const float ws1 = WS[g_idx1];
                const device bfloat* xp = x_ptr0 + size_t(g0) * 256u + x_lane_off;
                float4 x0, x1, x2, x3;
                if constexpr (Loader::kBits == 4u) {
                    load_x16_bf16(xp, x0, x1, x2, x3);
                    const float d0_0 = dot16_fmt_regs<Loader::kHint4Format>(pw0.xy, m00, x0, x1, x2, x3);
                    const float d0_1 = dot16_fmt_regs<Loader::kHint4Format>(pw1.xy, m01, x0, x1, x2, x3);
                    load_x16_bf16(xp + 16u, x0, x1, x2, x3);
                    const float d1_0 = dot16_fmt_regs<Loader::kHint4Format>(pw0.zw, m10, x0, x1, x2, x3);
                    const float d1_1 = dot16_fmt_regs<Loader::kHint4Format>(pw1.zw, m11, x0, x1, x2, x3);
                    a00 = fma(d0_0 + d1_0, ws0, a00);
                    a01 = fma(d0_1 + d1_1, ws1, a01);
                } else {
                    typedef ::qs_hooks::HalfBitsPlaneDecode<Loader::kBits> Plane;
                    const typename Plane::Pack32 pw0 = Plane::load32(w_row0, uint(g0) + blk4, chunk32);
                    const typename Plane::Pack32 pw1 = Plane::load32(w_row1, uint(g0) + blk4, chunk32);
                    float4 w0_0, w0_1, w0_2, w0_3, w1_0, w1_1, w1_2, w1_3;
                    Plane::decode16_canonical(Plane::sub0_of(pw0), m00, w0_0, w0_1, w0_2, w0_3);
                    Plane::decode16_canonical(Plane::sub0_of(pw1), m01, w1_0, w1_1, w1_2, w1_3);
                    load_x16_bf16(xp, x0, x1, x2, x3);
                    const float d0_0 = dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                    const float d0_1 = dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);
                    Plane::decode16_canonical(Plane::sub1_of(pw0), m10, w0_0, w0_1, w0_2, w0_3);
                    Plane::decode16_canonical(Plane::sub1_of(pw1), m11, w1_0, w1_1, w1_2, w1_3);
                    load_x16_bf16(xp + 16u, x0, x1, x2, x3);
                    const float d1_0 = dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                    const float d1_1 = dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);
                    a00 = fma(d0_0 + d1_0, ws0, a00);
                    a01 = fma(d0_1 + d1_1, ws1, a01);
                }
            }
            const float t00 = simd_sum(a00);
            const float t01 = simd_sum(a01);
            if (lane == 0u) {
                const size_t y0 = Store::out_row(p_lo, id0) * size_t(N) + size_t(n0);
                Y[y0] = bfloat(t00);
                Y[y0 + 1u] = bfloat(t01);
            }
        } else {
            uint p0 = p_lo;

            // 8-pair main loop (exact verbatim v1 `src/hint4l/moe.metal:6585-6725`)
            for (; p0 + 8u <= p_hi; p0 += 8u) {
            const uint id0 = SORTED_PAIR[p0];
            const uint id1 = SORTED_PAIR[p0 + 1u];
            const uint id2 = SORTED_PAIR[p0 + 2u];
            const uint id3 = SORTED_PAIR[p0 + 3u];
            const uint id4 = SORTED_PAIR[p0 + 4u];
            const uint id5 = SORTED_PAIR[p0 + 5u];
            const uint id6 = SORTED_PAIR[p0 + 6u];
            const uint id7 = SORTED_PAIR[p0 + 7u];
            const device bfloat* x_ptr0 = X_ROT + size_t(id0 / uint(K_TOP)) * size_t(K);
            const device bfloat* x_ptr1 = X_ROT + size_t(id1 / uint(K_TOP)) * size_t(K);
            const device bfloat* x_ptr2 = X_ROT + size_t(id2 / uint(K_TOP)) * size_t(K);
            const device bfloat* x_ptr3 = X_ROT + size_t(id3 / uint(K_TOP)) * size_t(K);
            const device bfloat* x_ptr4 = X_ROT + size_t(id4 / uint(K_TOP)) * size_t(K);
            const device bfloat* x_ptr5 = X_ROT + size_t(id5 / uint(K_TOP)) * size_t(K);
            const device bfloat* x_ptr6 = X_ROT + size_t(id6 / uint(K_TOP)) * size_t(K);
            const device bfloat* x_ptr7 = X_ROT + size_t(id7 / uint(K_TOP)) * size_t(K);

            float a00 = 0.0f, a01 = 0.0f;
            float a10 = 0.0f, a11 = 0.0f;
            float a20 = 0.0f, a21 = 0.0f;
            float a30 = 0.0f, a31 = 0.0f;
            float a40 = 0.0f, a41 = 0.0f;
            float a50 = 0.0f, a51 = 0.0f;
            float a60 = 0.0f, a61 = 0.0f;
            float a70 = 0.0f, a71 = 0.0f;

            for (int g0 = 0; g0 < NB; g0 += 4) {
                const size_t ms_off = size_t(g0) + size_t(blk4);
                uint4 pw0 = uint4(0u), pw1 = uint4(0u);
                if constexpr (Loader::kBits == 4u) {
                    pw0 = *reinterpret_cast<const device uint4*>(w_row0 + size_t(g0) * 128u + w_lane_off);
                    pw1 = *reinterpret_cast<const device uint4*>(w_row1 + size_t(g0) * 128u + w_lane_off);
                }
                uint m00, m10, m01, m11;
                load_sel_pair<Loader::kHint4Format>(b, ms_base0 + ms_off, chunk32, m_sh0, m_sh1, m00, m10);
                load_sel_pair<Loader::kHint4Format>(b, ms_base1 + ms_off, chunk32, m_sh0, m_sh1, m01, m11);
                const float ws0 = WS[ms_base0 + ms_off];
                const float ws1 = WS[ms_base1 + ms_off];
                const size_t xk = size_t(g0) * 256u + size_t(x_lane_off);

                float4 w0_0, w0_1, w0_2, w0_3;
                float4 w1_0, w1_1, w1_2, w1_3;
                if constexpr (Loader::kBits == 4u) {
                    decode16_fmt<Loader::kHint4Format>(pw0.xy, m00, w0_0, w0_1, w0_2, w0_3);
                    decode16_fmt<Loader::kHint4Format>(pw1.xy, m01, w1_0, w1_1, w1_2, w1_3);
                } else {
                    typedef ::qs_hooks::HalfBitsPlaneDecode<Loader::kBits> Plane;
                    const typename Plane::Pack32 p0_32 = Plane::load32(w_row0, uint(g0) + blk4, chunk32);
                    const typename Plane::Pack32 p1_32 = Plane::load32(w_row1, uint(g0) + blk4, chunk32);
                    Plane::decode16_canonical(Plane::sub0_of(p0_32), m00, w0_0, w0_1, w0_2, w0_3);
                    Plane::decode16_canonical(Plane::sub0_of(p1_32), m01, w1_0, w1_1, w1_2, w1_3);
                }
                float4 x0, x1, x2, x3;

                load_x16_bf16(x_ptr0 + xk, x0, x1, x2, x3);
                const float d00_0 = dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                const float d01_0 = dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);
                load_x16_bf16(x_ptr1 + xk, x0, x1, x2, x3);
                const float d10_0 = dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                const float d11_0 = dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);
                load_x16_bf16(x_ptr2 + xk, x0, x1, x2, x3);
                const float d20_0 = dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                const float d21_0 = dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);
                load_x16_bf16(x_ptr3 + xk, x0, x1, x2, x3);
                const float d30_0 = dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                const float d31_0 = dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);
                load_x16_bf16(x_ptr4 + xk, x0, x1, x2, x3);
                const float d40_0 = dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                const float d41_0 = dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);
                load_x16_bf16(x_ptr5 + xk, x0, x1, x2, x3);
                const float d50_0 = dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                const float d51_0 = dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);
                load_x16_bf16(x_ptr6 + xk, x0, x1, x2, x3);
                const float d60_0 = dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                const float d61_0 = dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);
                load_x16_bf16(x_ptr7 + xk, x0, x1, x2, x3);
                const float d70_0 = dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                const float d71_0 = dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);

                if constexpr (Loader::kBits == 4u) {
                    decode16_fmt<Loader::kHint4Format>(pw0.zw, m10, w0_0, w0_1, w0_2, w0_3);
                    decode16_fmt<Loader::kHint4Format>(pw1.zw, m11, w1_0, w1_1, w1_2, w1_3);
                } else {
                    typedef ::qs_hooks::HalfBitsPlaneDecode<Loader::kBits> Plane;
                    const typename Plane::Pack16 p0_hi = Plane::load16(w_row0, uint(g0) + blk4, (chunk32 << 1u) + 1u);
                    const typename Plane::Pack16 p1_hi = Plane::load16(w_row1, uint(g0) + blk4, (chunk32 << 1u) + 1u);
                    Plane::decode16_canonical(p0_hi, m10, w0_0, w0_1, w0_2, w0_3);
                    Plane::decode16_canonical(p1_hi, m11, w1_0, w1_1, w1_2, w1_3);
                }

                load_x16_bf16(x_ptr0 + xk + 16u, x0, x1, x2, x3);
                a00 = fma(d00_0 + dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a00);
                a01 = fma(d01_0 + dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a01);
                load_x16_bf16(x_ptr1 + xk + 16u, x0, x1, x2, x3);
                a10 = fma(d10_0 + dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a10);
                a11 = fma(d11_0 + dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a11);
                load_x16_bf16(x_ptr2 + xk + 16u, x0, x1, x2, x3);
                a20 = fma(d20_0 + dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a20);
                a21 = fma(d21_0 + dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a21);
                load_x16_bf16(x_ptr3 + xk + 16u, x0, x1, x2, x3);
                a30 = fma(d30_0 + dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a30);
                a31 = fma(d31_0 + dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a31);
                load_x16_bf16(x_ptr4 + xk + 16u, x0, x1, x2, x3);
                a40 = fma(d40_0 + dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a40);
                a41 = fma(d41_0 + dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a41);
                load_x16_bf16(x_ptr5 + xk + 16u, x0, x1, x2, x3);
                a50 = fma(d50_0 + dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a50);
                a51 = fma(d51_0 + dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a51);
                load_x16_bf16(x_ptr6 + xk + 16u, x0, x1, x2, x3);
                a60 = fma(d60_0 + dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a60);
                a61 = fma(d61_0 + dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a61);
                load_x16_bf16(x_ptr7 + xk + 16u, x0, x1, x2, x3);
                a70 = fma(d70_0 + dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a70);
                a71 = fma(d71_0 + dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a71);
            }

            const float t00 = simd_sum(a00);
            const float t01 = simd_sum(a01);
            const float t10 = simd_sum(a10);
            const float t11 = simd_sum(a11);
            const float t20 = simd_sum(a20);
            const float t21 = simd_sum(a21);
            const float t30 = simd_sum(a30);
            const float t31 = simd_sum(a31);
            const float t40 = simd_sum(a40);
            const float t41 = simd_sum(a41);
            const float t50 = simd_sum(a50);
            const float t51 = simd_sum(a51);
            const float t60 = simd_sum(a60);
            const float t61 = simd_sum(a61);
            const float t70 = simd_sum(a70);
            const float t71 = simd_sum(a71);
            if (lane == 0u) {
                const uint ids_o[8] = { id0, id1, id2, id3, id4, id5, id6, id7 };
                const float v0_o[8] = { t00, t10, t20, t30, t40, t50, t60, t70 };
                const float v1_o[8] = { t01, t11, t21, t31, t41, t51, t61, t71 };
#pragma clang loop unroll(full)
                for (int oi = 0; oi < 8; ++oi) {
                    const size_t y_out = Store::out_row(p0 + uint(oi), ids_o[oi]) * size_t(N) + size_t(n0);
                    Y[y_out] = bfloat(v0_o[oi]);
                    Y[y_out + 1u] = bfloat(v1_o[oi]);
                }
            }
        }

        // 4-pair tail loop (exact v1 tail)
        for (; p0 < p_hi; p0 += 4u) {
            const uint p_cnt = min(4u, p_hi - p0);
            const uint id0 = SORTED_PAIR[p0];
            const uint id1 = (p_cnt > 1u) ? SORTED_PAIR[p0 + 1u] : id0;
            const uint id2 = (p_cnt > 2u) ? SORTED_PAIR[p0 + 2u] : id0;
            const uint id3 = (p_cnt > 3u) ? SORTED_PAIR[p0 + 3u] : id0;
            const device bfloat* x_ptr0 = X_ROT + size_t(id0 / uint(K_TOP)) * size_t(K);
            const device bfloat* x_ptr1 = X_ROT + size_t(id1 / uint(K_TOP)) * size_t(K);
            const device bfloat* x_ptr2 = X_ROT + size_t(id2 / uint(K_TOP)) * size_t(K);
            const device bfloat* x_ptr3 = X_ROT + size_t(id3 / uint(K_TOP)) * size_t(K);

            float a00 = 0.0f, a01 = 0.0f;
            float a10 = 0.0f, a11 = 0.0f;
            float a20 = 0.0f, a21 = 0.0f;
            float a30 = 0.0f, a31 = 0.0f;

            for (int g0 = 0; g0 < NB; g0 += 4) {
                const size_t g_idx0 = ms_base0 + size_t(g0) + size_t(blk4);
                const size_t g_idx1 = ms_base1 + size_t(g0) + size_t(blk4);
                uint4 pw0 = uint4(0u), pw1 = uint4(0u);
                if constexpr (Loader::kBits == 4u) {
                    pw0 = *reinterpret_cast<const device uint4*>(w_row0 + size_t(g0) * 128u + w_lane_off);
                    pw1 = *reinterpret_cast<const device uint4*>(w_row1 + size_t(g0) * 128u + w_lane_off);
                }
                uint m00, m10, m01, m11;
                load_sel_pair<Loader::kHint4Format>(b, g_idx0, chunk32, m_sh0, m_sh1, m00, m10);
                load_sel_pair<Loader::kHint4Format>(b, g_idx1, chunk32, m_sh0, m_sh1, m01, m11);
                const float ws0 = WS[g_idx0];
                const float ws1 = WS[g_idx1];
                const size_t xk = size_t(g0) * 256u + size_t(x_lane_off);
                float4 x0, x1, x2, x3;

                if constexpr (Loader::kHint4Format == 0u) {
                    load_x16_bf16(x_ptr0 + xk, x0, x1, x2, x3);
                    const float d00_0 = dot16_const_f32_regs(pw0.xy, m00, x0, x1, x2, x3);
                    const float d01_0 = dot16_const_f32_regs(pw1.xy, m01, x0, x1, x2, x3);
                    float d10_0 = 0.0f, d11_0 = 0.0f;
                    if (p_cnt > 1u) {
                        load_x16_bf16(x_ptr1 + xk, x0, x1, x2, x3);
                        d10_0 = dot16_const_f32_regs(pw0.xy, m00, x0, x1, x2, x3);
                        d11_0 = dot16_const_f32_regs(pw1.xy, m01, x0, x1, x2, x3);
                    }
                    float d20_0 = 0.0f, d21_0 = 0.0f;
                    if (p_cnt > 2u) {
                        load_x16_bf16(x_ptr2 + xk, x0, x1, x2, x3);
                        d20_0 = dot16_const_f32_regs(pw0.xy, m00, x0, x1, x2, x3);
                        d21_0 = dot16_const_f32_regs(pw1.xy, m01, x0, x1, x2, x3);
                    }
                    float d30_0 = 0.0f, d31_0 = 0.0f;
                    if (p_cnt > 3u) {
                        load_x16_bf16(x_ptr3 + xk, x0, x1, x2, x3);
                        d30_0 = dot16_const_f32_regs(pw0.xy, m00, x0, x1, x2, x3);
                        d31_0 = dot16_const_f32_regs(pw1.xy, m01, x0, x1, x2, x3);
                    }

                    load_x16_bf16(x_ptr0 + xk + 16u, x0, x1, x2, x3);
                    const float d00_1 = dot16_const_f32_regs(pw0.zw, m10, x0, x1, x2, x3);
                    const float d01_1 = dot16_const_f32_regs(pw1.zw, m11, x0, x1, x2, x3);
                    a00 = fma(d00_0 + d00_1, ws0, a00);
                    a01 = fma(d01_0 + d01_1, ws1, a01);
                    if (p_cnt > 1u) {
                        load_x16_bf16(x_ptr1 + xk + 16u, x0, x1, x2, x3);
                        const float d10_1 = dot16_const_f32_regs(pw0.zw, m10, x0, x1, x2, x3);
                        const float d11_1 = dot16_const_f32_regs(pw1.zw, m11, x0, x1, x2, x3);
                        a10 = fma(d10_0 + d10_1, ws0, a10);
                        a11 = fma(d11_0 + d11_1, ws1, a11);
                    }
                    if (p_cnt > 2u) {
                        load_x16_bf16(x_ptr2 + xk + 16u, x0, x1, x2, x3);
                        const float d20_1 = dot16_const_f32_regs(pw0.zw, m10, x0, x1, x2, x3);
                        const float d21_1 = dot16_const_f32_regs(pw1.zw, m11, x0, x1, x2, x3);
                        a20 = fma(d20_0 + d20_1, ws0, a20);
                        a21 = fma(d21_0 + d21_1, ws1, a21);
                    }
                    if (p_cnt > 3u) {
                        load_x16_bf16(x_ptr3 + xk + 16u, x0, x1, x2, x3);
                        const float d30_1 = dot16_const_f32_regs(pw0.zw, m10, x0, x1, x2, x3);
                        const float d31_1 = dot16_const_f32_regs(pw1.zw, m11, x0, x1, x2, x3);
                        a30 = fma(d30_0 + d30_1, ws0, a30);
                        a31 = fma(d31_0 + d31_1, ws1, a31);
                    }
                } else {
                    float4 w0_0, w0_1, w0_2, w0_3;
                    float4 w1_0, w1_1, w1_2, w1_3;
                    if constexpr (Loader::kBits == 4u) {
                        decode16_fmt<Loader::kHint4Format>(pw0.xy, m00, w0_0, w0_1, w0_2, w0_3);
                        decode16_fmt<Loader::kHint4Format>(pw1.xy, m01, w1_0, w1_1, w1_2, w1_3);
                    } else {
                        typedef ::qs_hooks::HalfBitsPlaneDecode<Loader::kBits> Plane;
                        const typename Plane::Pack32 p0_32 = Plane::load32(w_row0, uint(g0) + blk4, chunk32);
                        const typename Plane::Pack32 p1_32 = Plane::load32(w_row1, uint(g0) + blk4, chunk32);
                        Plane::decode16_canonical(Plane::sub0_of(p0_32), m00, w0_0, w0_1, w0_2, w0_3);
                        Plane::decode16_canonical(Plane::sub0_of(p1_32), m01, w1_0, w1_1, w1_2, w1_3);
                    }

                    load_x16_bf16(x_ptr0 + xk, x0, x1, x2, x3);
                    const float d00_0 = dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                    const float d01_0 = dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);
                    float d10_0 = 0.0f, d11_0 = 0.0f;
                    if (p_cnt > 1u) {
                        load_x16_bf16(x_ptr1 + xk, x0, x1, x2, x3);
                        d10_0 = dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                        d11_0 = dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);
                    }
                    float d20_0 = 0.0f, d21_0 = 0.0f;
                    if (p_cnt > 2u) {
                        load_x16_bf16(x_ptr2 + xk, x0, x1, x2, x3);
                        d20_0 = dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                        d21_0 = dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);
                    }
                    float d30_0 = 0.0f, d31_0 = 0.0f;
                    if (p_cnt > 3u) {
                        load_x16_bf16(x_ptr3 + xk, x0, x1, x2, x3);
                        d30_0 = dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3);
                        d31_0 = dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3);
                    }

                    if constexpr (Loader::kBits == 4u) {
                        decode16_fmt<Loader::kHint4Format>(pw0.zw, m10, w0_0, w0_1, w0_2, w0_3);
                        decode16_fmt<Loader::kHint4Format>(pw1.zw, m11, w1_0, w1_1, w1_2, w1_3);
                    } else {
                        typedef ::qs_hooks::HalfBitsPlaneDecode<Loader::kBits> Plane;
                        const typename Plane::Pack16 p0_hi = Plane::load16(w_row0, uint(g0) + blk4, (chunk32 << 1u) + 1u);
                        const typename Plane::Pack16 p1_hi = Plane::load16(w_row1, uint(g0) + blk4, (chunk32 << 1u) + 1u);
                        Plane::decode16_canonical(p0_hi, m10, w0_0, w0_1, w0_2, w0_3);
                        Plane::decode16_canonical(p1_hi, m11, w1_0, w1_1, w1_2, w1_3);
                    }

                    load_x16_bf16(x_ptr0 + xk + 16u, x0, x1, x2, x3);
                    a00 = fma(d00_0 + dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a00);
                    a01 = fma(d01_0 + dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a01);
                    if (p_cnt > 1u) {
                        load_x16_bf16(x_ptr1 + xk + 16u, x0, x1, x2, x3);
                        a10 = fma(d10_0 + dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a10);
                        a11 = fma(d11_0 + dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a11);
                    }
                    if (p_cnt > 2u) {
                        load_x16_bf16(x_ptr2 + xk + 16u, x0, x1, x2, x3);
                        a20 = fma(d20_0 + dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a20);
                        a21 = fma(d21_0 + dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a21);
                    }
                    if (p_cnt > 3u) {
                        load_x16_bf16(x_ptr3 + xk + 16u, x0, x1, x2, x3);
                        a30 = fma(d30_0 + dot16_wregs_f32(w0_0, w0_1, w0_2, w0_3, x0, x1, x2, x3), ws0, a30);
                        a31 = fma(d31_0 + dot16_wregs_f32(w1_0, w1_1, w1_2, w1_3, x0, x1, x2, x3), ws1, a31);
                    }
                }
            }

            const float t00 = simd_sum(a00);
            const float t01 = simd_sum(a01);
            const float t10 = (p_cnt > 1u) ? simd_sum(a10) : 0.0f;
            const float t11 = (p_cnt > 1u) ? simd_sum(a11) : 0.0f;
            const float t20 = (p_cnt > 2u) ? simd_sum(a20) : 0.0f;
            const float t21 = (p_cnt > 2u) ? simd_sum(a21) : 0.0f;
            const float t30 = (p_cnt > 3u) ? simd_sum(a30) : 0.0f;
            const float t31 = (p_cnt > 3u) ? simd_sum(a31) : 0.0f;
            if (lane == 0u) {
                const size_t y0 = Store::out_row(p0, id0) * size_t(N) + size_t(n0);
                Y[y0] = bfloat(t00);
                Y[y0 + 1u] = bfloat(t01);
                if (p_cnt > 1u) {
                    const size_t y1 = Store::out_row(p0 + 1u, id1) * size_t(N) + size_t(n0);
                    Y[y1] = bfloat(t10);
                    Y[y1 + 1u] = bfloat(t11);
                }
                if (p_cnt > 2u) {
                    const size_t y2 = Store::out_row(p0 + 2u, id2) * size_t(N) + size_t(n0);
                    Y[y2] = bfloat(t20);
                    Y[y2 + 1u] = bfloat(t21);
                }
                if (p_cnt > 3u) {
                    const size_t y3 = Store::out_row(p0 + 3u, id3) * size_t(N) + size_t(n0);
                    Y[y3] = bfloat(t30);
                    Y[y3 + 1u] = bfloat(t31);
                }
            }
        }
        }
#endif
    }
};

} // namespace qs_cores

#endif // QS_HINT4L_MOE_GROUPED_S1_CORE_QKH_HPP


// SPDX-License-Identifier: Apache-2.0
// AUTO-GENERATED by quickgroup-fusion from Zig comptime KernelNode graph `nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16` (backend=metal).
// MathOrder selector: .fast_lossless (no precision or bit-exact claim).

namespace qs_hooks {
struct Hint6v2S16D16ColdS1Bf16Loader;
#ifndef QS_NODE_CTX__Hint6v2S16D16ColdS1Bf16Loader__DEFINED
#define QS_NODE_CTX__Hint6v2S16D16ColdS1Bf16Loader__DEFINED
struct Hint6v2S16D16ColdS1Bf16Loader__Ctx {
    qs_u32 row_idx;
    qs_u32 col_idx;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_x_rot;
    QS_GLOBAL_CONST_PTR(qs_u8) qs__op_w;
    QS_GLOBAL_CONST_PTR(qs_u8) qs__op_ms;
    QS_GLOBAL_CONST_PTR(float) qs__op_ws;
    QS_GLOBAL_CONST_PTR(qs_u32) qs__op_active_exp;
    QS_GLOBAL_CONST_PTR(qs_u32) qs__op_exp_off;
    QS_CONST_PTR(qs_u32) qs__op_num_active;
    QS_GLOBAL_CONST_PTR(qs_u32) qs__op_sorted_pair;
    QS_CONST_PTR(qs_u32) qs__op_hot_meta;
};
#endif
} // namespace qs_hooks
namespace qs_hooks {
struct Hint4lColdS1Bf16Store;
#ifndef QS_NODE_CTX__Hint4lColdS1Bf16Store__DEFINED
#define QS_NODE_CTX__Hint4lColdS1Bf16Store__DEFINED
struct Hint4lColdS1Bf16Store__Ctx {
    qs_u32 row_idx;
    qs_u32 col_idx;
    QS_GLOBAL_PTR(qs_bf16) qs__op_y;
};
#endif
} // namespace qs_hooks

namespace qs_gen__nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16__metal {

struct Params {
    qs_u32 qs__empty;
};
QS_STATIC_ASSERT(sizeof(Params) == 4u, "Params size mismatch vs Zig HostParams");
QS_STATIC_ASSERT(alignof(Params) == 4u, "Params align mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__empty) == 0u, "Params.qs__empty offset mismatch vs Zig HostParams");

struct BindingSlots {
    QS_STATIC_CONSTEXPR qs_u32 slot__x_rot = 0u;
    QS_STATIC_CONSTEXPR qs_u32 slot__w = 1u;
    QS_STATIC_CONSTEXPR qs_u32 slot__ms = 2u;
    QS_STATIC_CONSTEXPR qs_u32 slot__ws = 3u;
    QS_STATIC_CONSTEXPR qs_u32 slot__active_exp = 4u;
    QS_STATIC_CONSTEXPR qs_u32 slot__exp_off = 5u;
    QS_STATIC_CONSTEXPR qs_u32 slot__num_active = 6u;
    QS_STATIC_CONSTEXPR qs_u32 slot__sorted_pair = 7u;
    QS_STATIC_CONSTEXPR qs_u32 slot__hot_meta = 8u;
    QS_STATIC_CONSTEXPR qs_u32 slot__y = 9u;
    QS_STATIC_CONSTEXPR qs_u32 slot_params = 10u;
    QS_STATIC_CONSTEXPR qs_u32 buffer_count = 10u;
};

struct Bindings {
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_x_rot;
    QS_GLOBAL_CONST_PTR(qs_u8) qs__op_w;
    QS_GLOBAL_CONST_PTR(qs_u8) qs__op_ms;
    QS_GLOBAL_CONST_PTR(float) qs__op_ws;
    QS_GLOBAL_CONST_PTR(qs_u32) qs__op_active_exp;
    QS_GLOBAL_CONST_PTR(qs_u32) qs__op_exp_off;
    QS_CONST_PTR(qs_u32) qs__op_num_active;
    QS_GLOBAL_CONST_PTR(qs_u32) qs__op_sorted_pair;
    QS_CONST_PTR(qs_u32) qs__op_hot_meta;
    QS_GLOBAL_PTR(qs_bf16) qs__op_y;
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
// Node: nax_int8_h6v2_s16d16_cold_s1_loader (granularity=.row_segment)
template <typename Qs__HookT>
struct Hint6v2S16D16ColdS1Bf16Loader__CheckSig {
    typedef qs_bf16 (*qs__expected_fn_t)(const ::qs_hooks::Hint6v2S16D16ColdS1Bf16Loader__Ctx&);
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
    QS_STATIC_ASSERT(qs__complete, "nax_int8_h6v2_s16d16_cold_s1_loader: non-element HookT must be a complete type");
    QS_STATIC_ASSERT(!qs__has_apply || qs__sig_ok, "nax_int8_h6v2_s16d16_cold_s1_loader: non-element HookT::apply signature mismatch vs matched TypePair");
    QS_STATIC_CONSTEXPR bool ok = qs__complete && (!qs__has_apply || qs__sig_ok);
};

// Node: nax_int8_h4_cold_s1_store (granularity=.row_segment)
template <typename Qs__HookT>
struct Hint4lColdS1Bf16Store__CheckSig {
    typedef qs_bf16 (*qs__expected_fn_t)(qs_bf16, const ::qs_hooks::Hint4lColdS1Bf16Store__Ctx&);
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
    QS_STATIC_ASSERT(qs__complete, "nax_int8_h4_cold_s1_store: non-element HookT must be a complete type");
    QS_STATIC_ASSERT(!qs__has_apply || qs__sig_ok, "nax_int8_h4_cold_s1_store: non-element HookT::apply signature mismatch vs matched TypePair");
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
    ::qs_hooks::Hint6v2S16D16ColdS1Bf16Loader,
    ::qs_hooks::Hint4lColdS1Bf16Store
> InstBinding;

struct Binding {
    typedef ::qs_gen__nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16__metal::Coord Coord;
    typedef ::qs_gen__nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16__metal::Bindings Bindings;
    typedef ::qs_gen__nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16__metal::Params Params;
    typedef InstBinding::src_index_t src_index_t;
    typedef InstBinding::dst_index_t dst_index_t;
    typedef InstBinding::in_t in_t;
    typedef InstBinding::store_t store_t;
    template <typename Qs__T, typename> struct qs__defer { typedef Qs__T type; };
#ifdef QS_HOST_ABI_CHECK
    template <typename Qs__Dummy = void>
    struct VerifyHooks {
        QS_STATIC_CONSTEXPR bool ok =
            Hint6v2S16D16ColdS1Bf16Loader__CheckSig<typename qs__defer<::qs_hooks::Hint6v2S16D16ColdS1Bf16Loader, Qs__Dummy>::type>::ok &&
            Hint4lColdS1Bf16Store__CheckSig<typename qs__defer<::qs_hooks::Hint4lColdS1Bf16Store, Qs__Dummy>::type>::ok;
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
    static QS_DEVICE QS_FORCEINLINE qs_bf16 eval_in(QS_CONST_REF(Bindings) qs__b, QS_PARAM_REF(Qs__Params) qs__p, QS_CONST_REF(Coord) qs__c) {
        (void)qs__b;
        (void)qs__p;
        (void)qs__c;
        ::qs_hooks::Hint6v2S16D16ColdS1Bf16Loader__Ctx qs__ctx_0;
        qs__ctx_0.row_idx = qs__c.row_idx;
        qs__ctx_0.col_idx = qs__c.col_idx;
        qs__ctx_0.qs__op_x_rot = qs__b.qs__op_x_rot;
        qs__ctx_0.qs__op_w = qs__b.qs__op_w;
        qs__ctx_0.qs__op_ms = qs__b.qs__op_ms;
        qs__ctx_0.qs__op_ws = qs__b.qs__op_ws;
        qs__ctx_0.qs__op_active_exp = qs__b.qs__op_active_exp;
        qs__ctx_0.qs__op_exp_off = qs__b.qs__op_exp_off;
        qs__ctx_0.qs__op_num_active = qs__b.qs__op_num_active;
        qs__ctx_0.qs__op_sorted_pair = qs__b.qs__op_sorted_pair;
        qs__ctx_0.qs__op_hot_meta = qs__b.qs__op_hot_meta;
        const qs_bf16 qs__v_0 = qs__defer<::qs_hooks::Hint6v2S16D16ColdS1Bf16Loader, Qs__Params>::type::apply(qs__ctx_0);
        return qs__v_0;
    }
    template <typename Qs__Params = Params>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 eval_store(qs_bf16 qs__in, QS_CONST_REF(Bindings) qs__b, QS_PARAM_REF(Qs__Params) qs__p, QS_CONST_REF(Coord) qs__c) {
        (void)qs__b;
        (void)qs__p;
        (void)qs__c;
        ::qs_hooks::Hint4lColdS1Bf16Store__Ctx qs__ctx_0;
        qs__ctx_0.row_idx = qs__c.row_idx;
        qs__ctx_0.col_idx = qs__c.col_idx;
        qs__ctx_0.qs__op_y = qs__b.qs__op_y;
        const qs_bf16 qs__v_0 = qs__defer<::qs_hooks::Hint4lColdS1Bf16Store, Qs__Params>::type::apply(qs__in, qs__ctx_0);
        return qs__v_0;
    }
    template <typename Qs__Params = Params, typename... Qs__Args>
    static QS_DEVICE QS_FORCEINLINE void call_store(QS_CONST_REF(Bindings) qs__b, QS_PARAM_REF(Qs__Params) qs__p, QS_CONST_REF(Coord) qs__c, Qs__Args... qs__args) {
        (void)qs__b;
        (void)qs__p;
        (void)qs__c;
        ::qs_hooks::Hint4lColdS1Bf16Store__Ctx qs__ctx;
        qs__ctx.row_idx = qs__c.row_idx;
        qs__ctx.col_idx = qs__c.col_idx;
        qs__ctx.qs__op_y = qs__b.qs__op_y;
        qs__defer<::qs_hooks::Hint4lColdS1Bf16Store, Qs__Params>::type::apply(qs__args..., qs__ctx);
    }
};

} // namespace qs_gen__nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16__metal

#define QS_ARGS__nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16__metal \
    QS_BUF_IN(qs_bf16, qs__op_x_rot, 0), \
    QS_BUF_IN(qs_u8, qs__op_w, 1), \
    QS_BUF_IN(qs_u8, qs__op_ms, 2), \
    QS_BUF_IN(float, qs__op_ws, 3), \
    QS_BUF_IN(qs_u32, qs__op_active_exp, 4), \
    QS_BUF_IN(qs_u32, qs__op_exp_off, 5), \
    QS_BUF_CONST(qs_u32, qs__op_num_active, 6), \
    QS_BUF_IN(qs_u32, qs__op_sorted_pair, 7), \
    QS_BUF_CONST(qs_u32, qs__op_hot_meta, 8), \
    QS_BUF_OUT(qs_bf16, qs__op_y, 9)

#ifdef QS_HOST_ABI_CHECK
namespace qs_gen__nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16__metal {
static inline void verify_row_abi(QS_ARGS__nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16__metal) {
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_x_rot), const qs_bf16*>::value), "x_rot: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16__metal::BindingSlots::slot__x_rot == 0u, "x_rot: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_x_rot;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_w), const qs_u8*>::value), "w: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16__metal::BindingSlots::slot__w == 1u, "w: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_w;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_ms), const qs_u8*>::value), "ms: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16__metal::BindingSlots::slot__ms == 2u, "ms: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_ms;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_ws), const float*>::value), "ws: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16__metal::BindingSlots::slot__ws == 3u, "ws: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_ws;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_active_exp), const qs_u32*>::value), "active_exp: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16__metal::BindingSlots::slot__active_exp == 4u, "active_exp: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_active_exp;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_exp_off), const qs_u32*>::value), "exp_off: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16__metal::BindingSlots::slot__exp_off == 5u, "exp_off: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_exp_off;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_num_active), const qs_u32*>::value), "num_active: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16__metal::BindingSlots::slot__num_active == 6u, "num_active: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_num_active;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_sorted_pair), const qs_u32*>::value), "sorted_pair: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16__metal::BindingSlots::slot__sorted_pair == 7u, "sorted_pair: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_sorted_pair;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_hot_meta), const qs_u32*>::value), "hot_meta: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16__metal::BindingSlots::slot__hot_meta == 8u, "hot_meta: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_hot_meta;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_y), qs_bf16*>::value), "y: buffer_wo must be writable");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16__metal::BindingSlots::slot__y == 9u, "y: buffer_wo slot must be dense 0..N-1");
    (void)qs__op_y;
    QS_STATIC_ASSERT(::qs_gen__nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16__metal::BindingSlots::slot_params == 10u, "Params slot must equal buffer_count");
}
} // namespace qs_gen__nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16__metal
#endif // QS_HOST_ABI_CHECK

// SPDX-License-Identifier: Apache-2.0
// AUTO-GENERATED portable device kernel for `nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16` (backend=metal, order=.fast_lossless).

#if defined(__METAL_VERSION__)
constant constexpr ::qs_gen__nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16__metal::Params qs__empty_params__nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16 = { 0u };
#else
static constexpr ::qs_gen__nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16__metal::Params qs__empty_params__nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16 = { 0u };
#endif

QS_KERNEL qs_fus__nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16(
    QS_ARGS__nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16__metal
    QS_METAL_MIN_ATTRS
) {
    ::qs_gen__nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16__metal::Bindings qs__b = { qs__op_x_rot, qs__op_w, qs__op_ms, qs__op_ws, qs__op_active_exp, qs__op_exp_off, qs__op_num_active, qs__op_sorted_pair, qs__op_hot_meta, qs__op_y };
    ::qs_cores::Hint4lMoeGroupedS1Core::template run<::qs_gen__nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16__metal::Binding>(qs__b, qs__empty_params__nax_int8_hint6v2_s16d16_moe_s1_sorted_out_cold_bf16 QS_METAL_MIN_PASS_ATTRS);
}

