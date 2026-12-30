
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
// TurboNAX's one header for Apple's tensor ops (MetalPerformancePrimitives' matmul2d), and the one rule for reading the
// elements of a matmul2d op's cooperative destination. Every TurboNAX kernel on the tensor ops takes this header.
//
// MPP spreads a destination over the threads of the op's execution scope. Which elements a thread holds, and which of
// them are outputs, is MPP's choice: the OS's MPP library makes it from the descriptor, the operand and destination
// types and the thread count (MPPTensorOpsMatMul2dImpl.h: get_capacity, is_valid_element and
// get_multidimensional_index are external functions of those inputs). MPPTensorOpsMatMul2d.h: "not all threads and even
// all elements within a thread need be valid. Use the valid element check". An unused element's index is not an
// output's coordinate. For example, 32-simdgroup int8 ops of MR x 128 leave elements unused at MR 64, 128, 192, 320 and
// 448, and none at 256, 384 or 512. So a test that passes proves a layout only at its own shape,
// on its own OS.
//
// The rule, for every kernel that reads an element of a destination as an output or turns it into a coordinate:
//   1. An element becomes a (row, column) only through TNX_FOR_HELD or TNX_FOR_HELD_IN. Nothing else calls
//      get_multidimensional_index.
//   2. A loop over a thread's elements stops at get_capacity() (TNX_FOR_HELD, TNX_FOR_HELD_V) or, where the kernel keeps
//      per-element arrays of a fixed size CAP, at CAP with the bits of tnx_held_mask<CAP> (TNX_FOR_HELD_IN,
//      TNX_FOR_HELD_IN_V). CAP is only an upper bound. When get_capacity() is past CAP, tnx_held_mask sets `over`, and
//      the kernel writes NaN (TNX_NAN) to its outputs. It never drops elements without a sign.
//   3. An unused element is skipped. It never gets a sentinel index.
//   4. cooperative_tensor::store() writes only the used elements, so a full tile stored with it needs no check.
// At runtime, tnx_held_mask<CAP> catches get_capacity() > CAP and poisons outputs with TNX_NAN (rule 2).
// tests/gpu_mpp_map_test.zig checks the installed macOS's map (`zig build gpu-mpp-map-parity`, once per macOS version).
// qsa_prefill_nax_i8_paired also checks its own destination layout in the kernel (`mpp_layout_ok`).
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// tnx_held: whether element i of this thread's cooperative destination `c` is one of the op's outputs.
template <typename C>
inline bool tnx_held(thread C& c, short i) {
  return i < short(c.get_capacity()) && c.is_valid_element(i);
}

// tnx_held_mask: tnx_held of elements 0 .. CAP - 1 as bits, asked once a run (bit i set: element i is an output), for a
// kernel whose per-element arrays hold CAP elements. Elements at or past get_capacity() have no bit, so a loop over the
// bits stops at the capacity. `over`: the capacity is past CAP, a layout the CAP-sized arrays cannot hold. The kernel
// then writes NaN to its outputs.
template <int CAP, typename C>
inline ulong tnx_held_mask(thread C& c, thread bool& over) {
  static_assert(CAP <= 64, "one bit an element");
  over = over || short(c.get_capacity()) > CAP;
  ulong m = 0;
#pragma clang loop unroll(full)
  for (short i = 0; i < CAP; i++) m |= tnx_held(c, i) ? (1ul << i) : 0ul;
  return m;
}

// Whether bit i of a tnx_held_mask is set.
#define TNX_HELD_BIT(hm, i) ((((hm) >> (i)) & 1ul) != 0ul)

// The poison of rule 2 (a quiet NaN).
#define TNX_NAN as_type<float>(0x7fc00000u)

// TNX_FOR_HELD(c, i, row, col) body: the body runs once for each used element i (ushort) of destination `c`, up to
// get_capacity(), with `row` and `col` (int) its coordinates in the op's tile (get_multidimensional_index: [0] the
// column, [1] the row). In the body, `continue` and `break` both go on to the next element.
#define TNX_FOR_HELD(c, i, row, col)                                                       \
  for (ushort i = 0, i##_cap = ushort((c).get_capacity()); i < i##_cap; ++i)              \
    if ((c).is_valid_element(i))                                                           \
      for (bool i##_go = true; i##_go; i##_go = false)                                     \
        for (const auto i##_ids = (c).get_multidimensional_index(i); i##_go; i##_go = false) \
          for (const int col = int(i##_ids[0]), row = int(i##_ids[1]); i##_go; i##_go = false)

// TNX_FOR_HELD_V(c, i) body: each used element i of `c` up to get_capacity(), for a body that reads or writes only its
// value.
#define TNX_FOR_HELD_V(c, i)                                                  \
  for (ushort i = 0, i##_cap = ushort((c).get_capacity()); i < i##_cap; ++i) \
    if ((c).is_valid_element(i))

// TNX_FOR_HELD_IN(hm, CAP, c, i, row, col) body: TNX_FOR_HELD over elements 0 .. CAP - 1 (short i, a constant bound
// the compiler can unroll: put `#pragma clang loop unroll(full)` before it), each with its bit of hm =
// tnx_held_mask<CAP>(c', over), where c' is a destination of the same op and types as `c` (or one with an identical
// cooperative destination layout).
#define TNX_FOR_HELD_IN(hm, CAP, c, i, row, col)                                            \
  for (short i = 0; i < short(CAP); ++i)                                                    \
    if (TNX_HELD_BIT(hm, i))                                                                \
      for (bool i##_go = true; i##_go; i##_go = false)                                      \
        for (const auto i##_ids = (c).get_multidimensional_index(i); i##_go; i##_go = false) \
          for (const int col = int(i##_ids[0]), row = int(i##_ids[1]); i##_go; i##_go = false)

// TNX_FULL_MASK(CAP) and TNX_FOR_ALL_IN(CAP, c, i, row, col): fast path of TNX_FOR_HELD_IN ONLY under
// `if (hm == TNX_FULL_MASK(CAP))`, where every element 0 .. CAP - 1 is known valid so no per-element mask check runs.
#define TNX_FULL_MASK(CAP) ((CAP) == 64 ? ~0ul : ((1ul << (CAP)) - 1ul))
#define TNX_FOR_ALL_IN(CAP, c, i, row, col)                                                 \
  for (short i = 0; i < short(CAP); ++i)                                                    \
    for (bool i##_go = true; i##_go; i##_go = false)                                        \
      for (const auto i##_ids = (c).get_multidimensional_index(i); i##_go; i##_go = false)  \
        for (const int col = int(i##_ids[0]), row = int(i##_ids[1]); i##_go; i##_go = false)

// TNX_FOR_HELD_IN_V(hm, CAP, i) body: elements 0 .. CAP - 1 with their bit of hm set, for a value-only body.
#define TNX_FOR_HELD_IN_V(hm, CAP, i) \
  for (short i = 0; i < short(CAP); ++i) \
    if (TNX_HELD_BIT(hm, i))

#endif
// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Wave 11 Hot HINT4L-G16 MoE Stage-2 BF16 NAX Core (`HINT4_MOE_MODE == 25`).
//
// Exact 0-ULP port of `hint4l_moe_hot_s2_ws_bf16` (`src/hint4l/moe.metal:8577-8835`):
//   - Weight-Stationary K-Outer / M-Inner BF16 NAX (W4A16, DIRECT_X zero-SMEM input + double-buffered `w_tg[2]`).
//   - SMEM = 16,384 B exact (2 TGs/core = 8 SGs/core): zero `ws_t` SMEM.
//   - Reads contiguous `act_rot[p0..p0+cnt-1, 512]`, multiplies `scores[sorted_pair[p0+row]]` in epilogue,
//     and writes disjoint hot rows `[0, EXP_OFF[num_hot])` directly into `y` (`[total_pairs, 2048]`, sorted layout).
//     Under Quicksilver's single-CB concurrent encoder + `memoryBarrierBuffers()`, no dummy `SYNC` buffer is needed.
//   - Grid: `(N / 64 = 32, max_hot_tiles, 1)` threadgroups, Threadgroup: `(128, 1, 1)` (4 SGs/TG).

#ifndef QS_HINT4L_MOE_HOT_S2_WS_BF16_CORE_QKH_HPP
#define QS_HINT4L_MOE_HOT_S2_WS_BF16_CORE_QKH_HPP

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



#ifndef TNX_H4_DECODE_S2_INTER
#error "TNX_H4_DECODE_S2_INTER must be defined by turbonax-fusion-gen from graphs.H4_DECODE_S2_INTER"
#endif
#ifndef TNX_H4_DECODE_S2_K_OUT
#error "TNX_H4_DECODE_S2_K_OUT must be defined by turbonax-fusion-gen from graphs.H4_DECODE_S2_K_OUT"
#endif

static_assert(TNX_H4_DECODE_S2_INTER == 512 && TNX_H4_DECODE_S2_K_OUT == 2048,
              "Hint4lMoeHotS2WsBf16Core expects K=512, N=2048");

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
QS_UNUSED constant bfloat TNX_H4_HOT_S2_LUT_G16_BF16[256] = {
     bfloat(-36),  bfloat(-27),  bfloat(-21),  bfloat(-16),  bfloat(-12),   bfloat(-9),   bfloat(-5),   bfloat(-2),    bfloat(2),    bfloat(5),    bfloat(9),   bfloat(12),   bfloat(16),   bfloat(21),   bfloat(27),   bfloat(36),
     bfloat(-42),  bfloat(-32),  bfloat(-25),  bfloat(-19),  bfloat(-14),  bfloat(-10),   bfloat(-6),   bfloat(-2),    bfloat(2),    bfloat(6),   bfloat(10),   bfloat(14),   bfloat(19),   bfloat(25),   bfloat(32),   bfloat(42),
     bfloat(-48),  bfloat(-36),  bfloat(-28),  bfloat(-22),  bfloat(-16),  bfloat(-11),   bfloat(-7),   bfloat(-2),    bfloat(2),    bfloat(7),   bfloat(11),   bfloat(16),   bfloat(22),   bfloat(28),   bfloat(36),   bfloat(48),
     bfloat(-54),  bfloat(-41),  bfloat(-32),  bfloat(-25),  bfloat(-19),  bfloat(-13),   bfloat(-8),   bfloat(-3),    bfloat(3),    bfloat(8),   bfloat(13),   bfloat(19),   bfloat(25),   bfloat(32),   bfloat(41),   bfloat(54),
     bfloat(-60),  bfloat(-45),  bfloat(-35),  bfloat(-28),  bfloat(-21),  bfloat(-14),   bfloat(-9),   bfloat(-3),    bfloat(3),    bfloat(9),   bfloat(14),   bfloat(21),   bfloat(28),   bfloat(35),   bfloat(45),   bfloat(60),
     bfloat(-66),  bfloat(-50),  bfloat(-39),  bfloat(-30),  bfloat(-23),  bfloat(-16),   bfloat(-9),   bfloat(-3),    bfloat(3),    bfloat(9),   bfloat(16),   bfloat(23),   bfloat(30),   bfloat(39),   bfloat(50),   bfloat(66),
     bfloat(-72),  bfloat(-55),  bfloat(-43),  bfloat(-33),  bfloat(-25),  bfloat(-17),  bfloat(-10),   bfloat(-3),    bfloat(3),   bfloat(10),   bfloat(17),   bfloat(25),   bfloat(33),   bfloat(43),   bfloat(55),   bfloat(72),
     bfloat(-78),  bfloat(-59),  bfloat(-46),  bfloat(-36),  bfloat(-27),  bfloat(-19),  bfloat(-11),   bfloat(-4),    bfloat(4),   bfloat(11),   bfloat(19),   bfloat(27),   bfloat(36),   bfloat(46),   bfloat(59),   bfloat(78),
     bfloat(-83),  bfloat(-64),  bfloat(-50),  bfloat(-39),  bfloat(-29),  bfloat(-20),  bfloat(-12),   bfloat(-4),    bfloat(4),   bfloat(12),   bfloat(20),   bfloat(29),   bfloat(39),   bfloat(50),   bfloat(64),   bfloat(83),
     bfloat(-90),  bfloat(-68),  bfloat(-54),  bfloat(-42),  bfloat(-31),  bfloat(-22),  bfloat(-13),   bfloat(-4),    bfloat(4),   bfloat(13),   bfloat(22),   bfloat(31),   bfloat(42),   bfloat(54),   bfloat(68),   bfloat(90),
    bfloat(-100),  bfloat(-71),  bfloat(-57),  bfloat(-44),  bfloat(-33),  bfloat(-23),  bfloat(-14),   bfloat(-5),    bfloat(5),   bfloat(14),   bfloat(23),   bfloat(33),   bfloat(44),   bfloat(57),   bfloat(71),  bfloat(100),
     bfloat(-94),  bfloat(-78),  bfloat(-61),  bfloat(-47),  bfloat(-35),  bfloat(-25),  bfloat(-15),   bfloat(-5),    bfloat(5),   bfloat(15),   bfloat(25),   bfloat(35),   bfloat(47),   bfloat(61),   bfloat(78),   bfloat(94),
    bfloat(-110),  bfloat(-76),  bfloat(-64),  bfloat(-50),  bfloat(-37),  bfloat(-26),  bfloat(-15),   bfloat(-5),    bfloat(5),   bfloat(15),   bfloat(26),   bfloat(37),   bfloat(50),   bfloat(64),   bfloat(76),  bfloat(110),
    bfloat(-104),  bfloat(-84),  bfloat(-68),  bfloat(-53),  bfloat(-40),  bfloat(-28),  bfloat(-16),   bfloat(-5),    bfloat(5),   bfloat(16),   bfloat(28),   bfloat(40),   bfloat(53),   bfloat(68),   bfloat(84),  bfloat(104),
    bfloat(-117),  bfloat(-88),  bfloat(-73),  bfloat(-56),  bfloat(-42),  bfloat(-29),  bfloat(-17),   bfloat(-6),    bfloat(6),   bfloat(17),   bfloat(29),   bfloat(42),   bfloat(56),   bfloat(73),   bfloat(88),  bfloat(117),
    bfloat(-127),  bfloat(-91),  bfloat(-75),  bfloat(-58),  bfloat(-44),  bfloat(-31),  bfloat(-18),   bfloat(-6),    bfloat(6),   bfloat(18),   bfloat(31),   bfloat(44),   bfloat(58),   bfloat(75),   bfloat(91),  bfloat(127)
};
#endif

namespace qs_hooks {

struct Hint4lHotS2Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 0u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 4u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_act_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S2_INTER + (size_t)ctx.col_idx];
    }
};

struct Hint4v2S16D16HotS2Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 2u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 4u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_act_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S2_INTER + (size_t)ctx.col_idx];
    }
};

struct Hint5v2S16D16HotS2Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 2u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 5u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_act_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S2_INTER + (size_t)ctx.col_idx];
    }
};

struct Hint6v2S16D16HotS2Bf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR qs_u32 kHint4Format = 2u;
    QS_STATIC_CONSTEXPR qs_u32 kBits = 6u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_act_rot[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S2_INTER + (size_t)ctx.col_idx];
    }
};

struct Hint4lHotS2Bf16Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y[(size_t)ctx.row_idx * (size_t)TNX_H4_DECODE_S2_K_OUT + (size_t)ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct Hint4lMoeHotS2WsBf16Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() { return 16384u; }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <int CAP, typename C>
    static QS_DEVICE QS_FORCEINLINE ulong held_mask(thread C& c, thread bool& over) {
        static_assert(CAP <= 64, "one bit an element");
        over = over || short(c.get_capacity()) > CAP;
        ulong m = 0;
#pragma clang loop unroll(full)
        for (short i = 0; i < CAP; i++) m |= tnx_held(c, i) ? (1ul << i) : 0ul;
        return m;
    }

    static QS_DEVICE QS_FORCEINLINE uint4 decode8_bf16_u4(constant bfloat* row, uint w32) {
        const metal::vec<bfloat, 4> lo(
            row[(w32 >>  0) & 0xFu], row[(w32 >>  4) & 0xFu],
            row[(w32 >>  8) & 0xFu], row[(w32 >> 12) & 0xFu]);
        const metal::vec<bfloat, 4> hi(
            row[(w32 >> 16) & 0xFu], row[(w32 >> 20) & 0xFu],
            row[(w32 >> 24) & 0xFu], row[(w32 >> 28) & 0xFu]);
        return uint4(as_type<uint2>(lo), as_type<uint2>(hi));
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
        (void)p;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        using namespace mpp::tensor_ops;
        typedef typename Binding::in_t Loader;
        constexpr int K = TNX_H4_DECODE_S2_INTER;   // 512
        constexpr int N = TNX_H4_DECODE_S2_K_OUT;   // 2048
        constexpr int BM_STEP = 16;
        constexpr int BN = 64;
        constexpr int BK = 64;
        constexpr int NSG = 4;
        constexpr int NT = 128;
        constexpr int CAP = (BM_STEP * BN) / NT;    // 8
        constexpr int FG = 256;
        constexpr int KG = K / FG;                  // 2
        constexpr int NSL = K / BK;                 // 8
        constexpr int OTP = BN + 4;                 // 68
        static_assert(CAP == 8, "MODE 25 CAP must be 8");

        const uint n_tile = uint(QS_BLOCK_IDX_X());
        const uint ht_idx = uint(QS_BLOCK_IDX_Y());
        const uint tid = uint(QS_HW_WARP_ID()) * 32u + uint(QS_HW_LANE_ID());
        const uint num_ht = b.qs__op_hot_meta[1];
        if (ht_idx >= num_ht) return;

        const uint tb = ht_idx * 4u;
        const uint ex = b.qs__op_hot_tiles[tb];
        const uint p0 = b.qs__op_hot_tiles[tb + 1u];
        const int cnt = int(b.qs__op_hot_tiles[tb + 2u]);
        const int n0 = int(n_tile) * BN;
        if (cnt <= 0 || n0 >= N) return;
        const int n_msteps = (cnt + BM_STEP - 1) / BM_STEP;

        union HotS2Smem {
            bfloat w_tg[2][BN * BK];   // 16,384 B double-buffered W
            struct {
                float ot[BM_STEP][OTP]; //  4,352 B
                float s_sc[64];         //    256 B
            } epi;
        };
        static_assert(sizeof(HotS2Smem) == 16384u, "HINT4_MOE_MODE 25 SMEM must be 16384 B");
        threadgroup HotS2Smem& smem = *reinterpret_cast<threadgroup HotS2Smem*>(smem_raw);

        const device bfloat* ACT_ROT_SORTED = reinterpret_cast<const device bfloat*>(b.qs__op_act_rot);
        const device uchar* W = b.qs__op_w;
        const device float* WS = b.qs__op_ws;
        const device uint* SORTED_PAIR = b.qs__op_sorted_pair;
        const device bfloat* SCORES = reinterpret_cast<const device bfloat*>(b.qs__op_scores);
        device bfloat* y_out = reinterpret_cast<device bfloat*>(b.qs__op_y);

        const uint r_w = tid >> 1;
        const uint h_w = tid & 1u;
        constexpr size_t W_ROW_BYTES = (Loader::kBits == 4u) ? size_t(K / 2) : (size_t(KG) * size_t(32u * Loader::kBits));
        const device uchar* w_row_ptr = W + (size_t(ex) * size_t(N) + size_t(n0 + int(r_w))) * W_ROW_BYTES;
        const size_t ms_row_base = (size_t(ex) * size_t(N) + size_t(n0 + int(r_w))) * size_t(KG);
        const size_t ws_tile_base = (size_t(ex) * size_t(N) + size_t(n0)) * size_t(KG);
        ulong m64_0 = 0ul;
        ulong m64_1 = 0ul;
        if constexpr (Loader::kHint4Format != 2u) {
            m64_0 = ulong(b.qs__op_ms[ms_row_base]);
            m64_1 = ulong(b.qs__op_ms[ms_row_base + 1u]);
        }

        // Prologue unpack sl = 0 into smem.w_tg[0]
        {
            uint4 pw0 = uint4(0u);
            if constexpr (Loader::kBits == 4u) {
                pw0 = *reinterpret_cast<const device uint4*>(w_row_ptr + size_t(h_w) * 16u);
            }
            threadgroup uint4* wdst0 = reinterpret_cast<threadgroup uint4*>(smem.w_tg[0] + r_w * uint(BK) + h_w * 32u);
            if constexpr (Loader::kBits == 4u) {
                if constexpr (Loader::kHint4Format == 0u) {
                    const uint m_byte0 = uint((m64_0 >> (h_w * 8u)) & 0xFFul);
                    constant bfloat* r0 = TNX_H4_HOT_S2_LUT_G16_BF16 + ((m_byte0 & 0xFu) << 4);
                    constant bfloat* r1 = TNX_H4_HOT_S2_LUT_G16_BF16 + ((m_byte0 >> 4) << 4);
                    wdst0[0] = decode8_bf16_u4(r0, pw0.x);
                    wdst0[1] = decode8_bf16_u4(r0, pw0.y);
                    wdst0[2] = decode8_bf16_u4(r1, pw0.z);
                    wdst0[3] = decode8_bf16_u4(r1, pw0.w);
                } else {
                    const ushort ms16 = reinterpret_cast<const device ushort*>(b.qs__op_ms)[ms_row_base * 8u + size_t(h_w)];
                    float s0, d0, s1, d1;
                    ::qs_hooks::Hint4v2S16D16Params::decode_sd(uint(ms16 & 0xFFu), s0, d0);
                    ::qs_hooks::Hint4v2S16D16Params::decode_sd(uint(ms16 >> 8u), s1, d1);
                    wdst0[0] = ::qs_hooks::HalfBitsDecode::decode8_scale_shift_bf16_u4(pw0.x, s0, d0);
                    wdst0[1] = ::qs_hooks::HalfBitsDecode::decode8_scale_shift_bf16_u4(pw0.y, s0, d0);
                    wdst0[2] = ::qs_hooks::HalfBitsDecode::decode8_scale_shift_bf16_u4(pw0.z, s1, d1);
                    wdst0[3] = ::qs_hooks::HalfBitsDecode::decode8_scale_shift_bf16_u4(pw0.w, s1, d1);
                }
            } else {
                typedef ::qs_hooks::HalfBitsPlaneDecode<Loader::kBits> Plane;
                const typename Plane::Pack32 pw0 = Plane::load32(w_row_ptr, 0u, h_w);
                const ushort ms16 = reinterpret_cast<const device ushort*>(b.qs__op_ms)[ms_row_base * 8u + size_t(h_w)];
                Plane::decode32_bf16_u4(pw0, uint(ms16 & 0xFFu), uint(ms16 >> 8u), wdst0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        constexpr auto desc_m = matmul2d_descriptor(BM_STEP, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
        constexpr auto desc_a = matmul2d_descriptor(BM_STEP, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
        matmul2d<desc_a, execution_simdgroups<NSG>> op_a;
        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tX(
            const_cast<device bfloat*>(ACT_ROT_SORTED) + size_t(p0) * size_t(K),
            dextents<int32_t, 2>(K, cnt),
            array<int32_t, 2>({1, K}));
        using w_tg_tensor = tensor<threadgroup bfloat, extents<int, BK, BN>, tensor_inline>;
        auto cT0 = op_m.template get_destination_cooperative_tensor<decltype(tX.slice(0, 0)), w_tg_tensor, float>();
        auto cT1 = op_m.template get_destination_cooperative_tensor<decltype(tX.slice(0, 0)), w_tg_tensor, float>();
        auto cT2 = op_m.template get_destination_cooperative_tensor<decltype(tX.slice(0, 0)), w_tg_tensor, float>();
        auto cT3 = op_m.template get_destination_cooperative_tensor<decltype(tX.slice(0, 0)), w_tg_tensor, float>();
        bool hover = false;
        const ulong hm = held_mask<CAP>(cT0, hover);
        const bool hfull = (hm == TNX_FULL_MASK(CAP));

        float acc0[CAP];
        float acc1[CAP];
        float acc2[CAP];
        float acc3[CAP];

        for (int sl = 0; sl < NSL; ++sl) {
            const int cur = sl & 1;
            const int nxt = cur ^ 1;
            const int g = sl >> 2;
            const int hk = sl & 3;

            uint4 pw_nxt = uint4(0u);
            if constexpr (Loader::kBits == 4u) {
                if (sl + 1 < NSL) {
                    pw_nxt = *reinterpret_cast<const device uint4*>(w_row_ptr + size_t(sl + 1) * 32u + size_t(h_w) * 16u);
                }
            }
            struct EmptyPack32 {};
            using PlanePack32 = typename metal::conditional<
                Loader::kBits != 4u,
                typename ::qs_hooks::HalfBitsPlaneDecode<Loader::kBits != 4u ? Loader::kBits : 5u>::Pack32,
                EmptyPack32>::type;
            PlanePack32 p_nxt;
            if constexpr (Loader::kBits != 4u) {
                if (sl + 1 < NSL) {
                    const int sl_n = sl + 1;
                    const uint chunk32_n = (uint(sl_n & 3) << 1) | h_w;
                    p_nxt = ::qs_hooks::HalfBitsPlaneDecode<Loader::kBits>::load32(w_row_ptr, uint(sl_n >> 2), chunk32_n);
                }
            }

            w_tg_tensor sW_cur(smem.w_tg[cur], extents<int, BK, BN>(), array<int, 2>({1, BK}));
            auto sX0 = tX.slice(sl * BK, 0);
            if (hk == 0) {
                op_m.run(sX0, sW_cur, cT0);
                if (n_msteps > 1) {
                    auto sX1 = tX.slice(sl * BK, 1 * BM_STEP);
                    op_m.run(sX1, sW_cur, cT1);
                }
                if (n_msteps > 2) {
                    auto sX2 = tX.slice(sl * BK, 2 * BM_STEP);
                    op_m.run(sX2, sW_cur, cT2);
                }
                if (n_msteps > 3) {
                    auto sX3 = tX.slice(sl * BK, 3 * BM_STEP);
                    op_m.run(sX3, sW_cur, cT3);
                }
            } else {
                op_a.run(sX0, sW_cur, cT0);
                if (n_msteps > 1) {
                    auto sX1 = tX.slice(sl * BK, 1 * BM_STEP);
                    op_a.run(sX1, sW_cur, cT1);
                }
                if (n_msteps > 2) {
                    auto sX2 = tX.slice(sl * BK, 2 * BM_STEP);
                    op_a.run(sX2, sW_cur, cT2);
                }
                if (n_msteps > 3) {
                    auto sX3 = tX.slice(sl * BK, 3 * BM_STEP);
                    op_a.run(sX3, sW_cur, cT3);
                }
            }

            if (sl + 1 < NSL) {
                const int sl_n = sl + 1;
                const uint chunk32_n = (uint(sl_n & 3) << 1) | h_w;
                threadgroup uint4* wdst_n = reinterpret_cast<threadgroup uint4*>(smem.w_tg[nxt] + r_w * uint(BK) + h_w * 32u);
                if constexpr (Loader::kBits == 4u) {
                    if constexpr (Loader::kHint4Format == 0u) {
                        const ulong m64_n = (sl_n < 4) ? m64_0 : m64_1;
                        const uint m_byte_n = uint((m64_n >> (chunk32_n * 8u)) & 0xFFul);
                        constant bfloat* r0 = TNX_H4_HOT_S2_LUT_G16_BF16 + ((m_byte_n & 0xFu) << 4);
                        constant bfloat* r1 = TNX_H4_HOT_S2_LUT_G16_BF16 + ((m_byte_n >> 4) << 4);
                        wdst_n[0] = decode8_bf16_u4(r0, pw_nxt.x);
                        wdst_n[1] = decode8_bf16_u4(r0, pw_nxt.y);
                        wdst_n[2] = decode8_bf16_u4(r1, pw_nxt.z);
                        wdst_n[3] = decode8_bf16_u4(r1, pw_nxt.w);
                    } else {
                        const ushort ms16 = reinterpret_cast<const device ushort*>(b.qs__op_ms)[(ms_row_base + size_t(sl_n >> 2)) * 8u + size_t(chunk32_n)];
                        float s0, d0, s1, d1;
                        ::qs_hooks::Hint4v2S16D16Params::decode_sd(uint(ms16 & 0xFFu), s0, d0);
                        ::qs_hooks::Hint4v2S16D16Params::decode_sd(uint(ms16 >> 8u), s1, d1);
                        wdst_n[0] = ::qs_hooks::HalfBitsDecode::decode8_scale_shift_bf16_u4(pw_nxt.x, s0, d0);
                        wdst_n[1] = ::qs_hooks::HalfBitsDecode::decode8_scale_shift_bf16_u4(pw_nxt.y, s0, d0);
                        wdst_n[2] = ::qs_hooks::HalfBitsDecode::decode8_scale_shift_bf16_u4(pw_nxt.z, s1, d1);
                        wdst_n[3] = ::qs_hooks::HalfBitsDecode::decode8_scale_shift_bf16_u4(pw_nxt.w, s1, d1);
                    }
                } else {
                    typedef ::qs_hooks::HalfBitsPlaneDecode<Loader::kBits> Plane;
                    const ushort ms16 = reinterpret_cast<const device ushort*>(b.qs__op_ms)[(ms_row_base + size_t(sl_n >> 2)) * 8u + size_t(chunk32_n)];
                    Plane::decode32_bf16_u4(p_nxt, uint(ms16 & 0xFFu), uint(ms16 >> 8u), wdst_n);
                }
            }

            if (hk == 3) {
                const size_t ws_g_off = ws_tile_base + size_t(g);
                if (g == 0) {
                    if (hfull) {
#pragma clang loop unroll(full)
                        TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
                            (void)r_c;
                            const float ws_v = WS[ws_g_off + size_t(n_c) * size_t(KG)];
                            acc0[i] = cT0[i] * ws_v;
                            if (n_msteps > 1) acc1[i] = cT1[i] * ws_v;
                            if (n_msteps > 2) acc2[i] = cT2[i] * ws_v;
                            if (n_msteps > 3) acc3[i] = cT3[i] * ws_v;
                        }
                    } else {
#pragma clang loop unroll(full)
                        TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
                            (void)r_c;
                            const float ws_v = WS[ws_g_off + size_t(n_c) * size_t(KG)];
                            acc0[i] = cT0[i] * ws_v;
                            if (n_msteps > 1) acc1[i] = cT1[i] * ws_v;
                            if (n_msteps > 2) acc2[i] = cT2[i] * ws_v;
                            if (n_msteps > 3) acc3[i] = cT3[i] * ws_v;
                        }
                    }
                } else {
                    if (hfull) {
#pragma clang loop unroll(full)
                        TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
                            (void)r_c;
                            const float ws_v = WS[ws_g_off + size_t(n_c) * size_t(KG)];
                            acc0[i] = metal::fma(cT0[i], ws_v, acc0[i]);
                            if (n_msteps > 1) acc1[i] = metal::fma(cT1[i], ws_v, acc1[i]);
                            if (n_msteps > 2) acc2[i] = metal::fma(cT2[i], ws_v, acc2[i]);
                            if (n_msteps > 3) acc3[i] = metal::fma(cT3[i], ws_v, acc3[i]);
                        }
                    } else {
#pragma clang loop unroll(full)
                        TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
                            (void)r_c;
                            const float ws_v = WS[ws_g_off + size_t(n_c) * size_t(KG)];
                            acc0[i] = metal::fma(cT0[i], ws_v, acc0[i]);
                            if (n_msteps > 1) acc1[i] = metal::fma(cT1[i], ws_v, acc1[i]);
                            if (n_msteps > 2) acc2[i] = metal::fma(cT2[i], ws_v, acc2[i]);
                            if (n_msteps > 3) acc3[i] = metal::fma(cT3[i], ws_v, acc3[i]);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (int(tid) < cnt) {
            smem.epi.s_sc[tid] = float(SCORES[SORTED_PAIR[p0 + tid]]);
        }

        const int lr = int(tid >> 3);
        const int c0 = int((tid & 7u) * 8u);
        auto flush_ms = [&](int ms, const thread float (&a_ms)[CAP]) __attribute__((always_inline)) {
            if (ms > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            if (hover) {
                TNX_FOR_HELD(cT0, i, r_c, n_c) {
                    smem.epi.ot[r_c][n_c] = TNX_NAN;
                }
            } else if (hfull) {
#pragma clang loop unroll(full)
                TNX_FOR_ALL_IN(CAP, cT0, i, r_c, n_c) {
                    smem.epi.ot[r_c][n_c] = a_ms[i];
                }
            } else {
#pragma clang loop unroll(full)
                TNX_FOR_HELD_IN(hm, CAP, cT0, i, r_c, n_c) {
                    smem.epi.ot[r_c][n_c] = a_ms[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int row = ms * BM_STEP + lr;
            if (row < cnt) {
                const float sc = smem.epi.s_sc[row];
                const threadgroup float* src = &smem.epi.ot[lr][c0];
                device bfloat* dst = y_out + size_t(p0 + uint(row)) * size_t(N) + size_t(n0 + c0);
                const vec<bfloat, 4> v0 = vec<bfloat, 4>(bfloat(src[0] * sc), bfloat(src[1] * sc), bfloat(src[2] * sc), bfloat(src[3] * sc));
                const vec<bfloat, 4> v1 = vec<bfloat, 4>(bfloat(src[4] * sc), bfloat(src[5] * sc), bfloat(src[6] * sc), bfloat(src[7] * sc));
                *reinterpret_cast<device uint4*>(dst) = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
            }
        };
        flush_ms(0, acc0);
        if (n_msteps > 1) flush_ms(1, acc1);
        if (n_msteps > 2) flush_ms(2, acc2);
        if (n_msteps > 3) flush_ms(3, acc3);
#endif
    }
};

} // namespace qs_cores

#endif // QS_HINT4L_MOE_HOT_S2_WS_BF16_CORE_QKH_HPP


// SPDX-License-Identifier: Apache-2.0
// AUTO-GENERATED by quickgroup-fusion from Zig comptime KernelNode graph `nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16` (backend=metal).
// MathOrder selector: .fast_lossless (no precision or bit-exact claim).

namespace qs_hooks {
struct Hint6v2S16D16HotS2Bf16Loader;
#ifndef QS_NODE_CTX__Hint6v2S16D16HotS2Bf16Loader__DEFINED
#define QS_NODE_CTX__Hint6v2S16D16HotS2Bf16Loader__DEFINED
struct Hint6v2S16D16HotS2Bf16Loader__Ctx {
    qs_u32 row_idx;
    qs_u32 col_idx;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_act_rot;
    QS_GLOBAL_CONST_PTR(qs_u8) qs__op_w;
    QS_GLOBAL_CONST_PTR(qs_u8) qs__op_ms;
    QS_GLOBAL_CONST_PTR(float) qs__op_ws;
    QS_GLOBAL_CONST_PTR(qs_u32) qs__op_hot_tiles;
    QS_CONST_PTR(qs_u32) qs__op_hot_meta;
    QS_GLOBAL_CONST_PTR(qs_u32) qs__op_sorted_pair;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_scores;
};
#endif
} // namespace qs_hooks
namespace qs_hooks {
struct Hint4lHotS2Bf16Store;
#ifndef QS_NODE_CTX__Hint4lHotS2Bf16Store__DEFINED
#define QS_NODE_CTX__Hint4lHotS2Bf16Store__DEFINED
struct Hint4lHotS2Bf16Store__Ctx {
    qs_u32 row_idx;
    qs_u32 col_idx;
    QS_GLOBAL_PTR(qs_bf16) qs__op_y;
};
#endif
} // namespace qs_hooks

namespace qs_gen__nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16__metal {

struct Params {
    qs_u32 qs__empty;
};
QS_STATIC_ASSERT(sizeof(Params) == 4u, "Params size mismatch vs Zig HostParams");
QS_STATIC_ASSERT(alignof(Params) == 4u, "Params align mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__empty) == 0u, "Params.qs__empty offset mismatch vs Zig HostParams");

struct BindingSlots {
    QS_STATIC_CONSTEXPR qs_u32 slot__act_rot = 0u;
    QS_STATIC_CONSTEXPR qs_u32 slot__w = 1u;
    QS_STATIC_CONSTEXPR qs_u32 slot__ms = 2u;
    QS_STATIC_CONSTEXPR qs_u32 slot__ws = 3u;
    QS_STATIC_CONSTEXPR qs_u32 slot__hot_tiles = 4u;
    QS_STATIC_CONSTEXPR qs_u32 slot__hot_meta = 5u;
    QS_STATIC_CONSTEXPR qs_u32 slot__sorted_pair = 6u;
    QS_STATIC_CONSTEXPR qs_u32 slot__scores = 7u;
    QS_STATIC_CONSTEXPR qs_u32 slot__y = 8u;
    QS_STATIC_CONSTEXPR qs_u32 slot_params = 9u;
    QS_STATIC_CONSTEXPR qs_u32 buffer_count = 9u;
};

struct Bindings {
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_act_rot;
    QS_GLOBAL_CONST_PTR(qs_u8) qs__op_w;
    QS_GLOBAL_CONST_PTR(qs_u8) qs__op_ms;
    QS_GLOBAL_CONST_PTR(float) qs__op_ws;
    QS_GLOBAL_CONST_PTR(qs_u32) qs__op_hot_tiles;
    QS_CONST_PTR(qs_u32) qs__op_hot_meta;
    QS_GLOBAL_CONST_PTR(qs_u32) qs__op_sorted_pair;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_scores;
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
// Node: nax_int8_h6v2_s16d16_hot_s2_loader (granularity=.row_segment)
template <typename Qs__HookT>
struct Hint6v2S16D16HotS2Bf16Loader__CheckSig {
    typedef qs_bf16 (*qs__expected_fn_t)(const ::qs_hooks::Hint6v2S16D16HotS2Bf16Loader__Ctx&);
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
    QS_STATIC_ASSERT(qs__complete, "nax_int8_h6v2_s16d16_hot_s2_loader: non-element HookT must be a complete type");
    QS_STATIC_ASSERT(!qs__has_apply || qs__sig_ok, "nax_int8_h6v2_s16d16_hot_s2_loader: non-element HookT::apply signature mismatch vs matched TypePair");
    QS_STATIC_CONSTEXPR bool ok = qs__complete && (!qs__has_apply || qs__sig_ok);
};

// Node: nax_int8_h4_hot_s2_store (granularity=.row_segment)
template <typename Qs__HookT>
struct Hint4lHotS2Bf16Store__CheckSig {
    typedef qs_bf16 (*qs__expected_fn_t)(qs_bf16, const ::qs_hooks::Hint4lHotS2Bf16Store__Ctx&);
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
    QS_STATIC_ASSERT(qs__complete, "nax_int8_h4_hot_s2_store: non-element HookT must be a complete type");
    QS_STATIC_ASSERT(!qs__has_apply || qs__sig_ok, "nax_int8_h4_hot_s2_store: non-element HookT::apply signature mismatch vs matched TypePair");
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
    ::qs_hooks::Hint6v2S16D16HotS2Bf16Loader,
    ::qs_hooks::Hint4lHotS2Bf16Store
> InstBinding;

struct Binding {
    typedef ::qs_gen__nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16__metal::Coord Coord;
    typedef ::qs_gen__nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16__metal::Bindings Bindings;
    typedef ::qs_gen__nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16__metal::Params Params;
    typedef InstBinding::src_index_t src_index_t;
    typedef InstBinding::dst_index_t dst_index_t;
    typedef InstBinding::in_t in_t;
    typedef InstBinding::store_t store_t;
    template <typename Qs__T, typename> struct qs__defer { typedef Qs__T type; };
#ifdef QS_HOST_ABI_CHECK
    template <typename Qs__Dummy = void>
    struct VerifyHooks {
        QS_STATIC_CONSTEXPR bool ok =
            Hint6v2S16D16HotS2Bf16Loader__CheckSig<typename qs__defer<::qs_hooks::Hint6v2S16D16HotS2Bf16Loader, Qs__Dummy>::type>::ok &&
            Hint4lHotS2Bf16Store__CheckSig<typename qs__defer<::qs_hooks::Hint4lHotS2Bf16Store, Qs__Dummy>::type>::ok;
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
        ::qs_hooks::Hint6v2S16D16HotS2Bf16Loader__Ctx qs__ctx_0;
        qs__ctx_0.row_idx = qs__c.row_idx;
        qs__ctx_0.col_idx = qs__c.col_idx;
        qs__ctx_0.qs__op_act_rot = qs__b.qs__op_act_rot;
        qs__ctx_0.qs__op_w = qs__b.qs__op_w;
        qs__ctx_0.qs__op_ms = qs__b.qs__op_ms;
        qs__ctx_0.qs__op_ws = qs__b.qs__op_ws;
        qs__ctx_0.qs__op_hot_tiles = qs__b.qs__op_hot_tiles;
        qs__ctx_0.qs__op_hot_meta = qs__b.qs__op_hot_meta;
        qs__ctx_0.qs__op_sorted_pair = qs__b.qs__op_sorted_pair;
        qs__ctx_0.qs__op_scores = qs__b.qs__op_scores;
        const qs_bf16 qs__v_0 = qs__defer<::qs_hooks::Hint6v2S16D16HotS2Bf16Loader, Qs__Params>::type::apply(qs__ctx_0);
        return qs__v_0;
    }
    template <typename Qs__Params = Params>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 eval_store(qs_bf16 qs__in, QS_CONST_REF(Bindings) qs__b, QS_PARAM_REF(Qs__Params) qs__p, QS_CONST_REF(Coord) qs__c) {
        (void)qs__b;
        (void)qs__p;
        (void)qs__c;
        ::qs_hooks::Hint4lHotS2Bf16Store__Ctx qs__ctx_0;
        qs__ctx_0.row_idx = qs__c.row_idx;
        qs__ctx_0.col_idx = qs__c.col_idx;
        qs__ctx_0.qs__op_y = qs__b.qs__op_y;
        const qs_bf16 qs__v_0 = qs__defer<::qs_hooks::Hint4lHotS2Bf16Store, Qs__Params>::type::apply(qs__in, qs__ctx_0);
        return qs__v_0;
    }
    template <typename Qs__Params = Params, typename... Qs__Args>
    static QS_DEVICE QS_FORCEINLINE void call_store(QS_CONST_REF(Bindings) qs__b, QS_PARAM_REF(Qs__Params) qs__p, QS_CONST_REF(Coord) qs__c, Qs__Args... qs__args) {
        (void)qs__b;
        (void)qs__p;
        (void)qs__c;
        ::qs_hooks::Hint4lHotS2Bf16Store__Ctx qs__ctx;
        qs__ctx.row_idx = qs__c.row_idx;
        qs__ctx.col_idx = qs__c.col_idx;
        qs__ctx.qs__op_y = qs__b.qs__op_y;
        qs__defer<::qs_hooks::Hint4lHotS2Bf16Store, Qs__Params>::type::apply(qs__args..., qs__ctx);
    }
};

} // namespace qs_gen__nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16__metal

#define QS_ARGS__nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16__metal \
    QS_BUF_IN(qs_bf16, qs__op_act_rot, 0), \
    QS_BUF_IN(qs_u8, qs__op_w, 1), \
    QS_BUF_IN(qs_u8, qs__op_ms, 2), \
    QS_BUF_IN(float, qs__op_ws, 3), \
    QS_BUF_IN(qs_u32, qs__op_hot_tiles, 4), \
    QS_BUF_CONST(qs_u32, qs__op_hot_meta, 5), \
    QS_BUF_IN(qs_u32, qs__op_sorted_pair, 6), \
    QS_BUF_IN(qs_bf16, qs__op_scores, 7), \
    QS_BUF_OUT(qs_bf16, qs__op_y, 8)

#ifdef QS_HOST_ABI_CHECK
namespace qs_gen__nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16__metal {
static inline void verify_row_abi(QS_ARGS__nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16__metal) {
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_act_rot), const qs_bf16*>::value), "act_rot: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16__metal::BindingSlots::slot__act_rot == 0u, "act_rot: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_act_rot;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_w), const qs_u8*>::value), "w: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16__metal::BindingSlots::slot__w == 1u, "w: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_w;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_ms), const qs_u8*>::value), "ms: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16__metal::BindingSlots::slot__ms == 2u, "ms: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_ms;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_ws), const float*>::value), "ws: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16__metal::BindingSlots::slot__ws == 3u, "ws: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_ws;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_hot_tiles), const qs_u32*>::value), "hot_tiles: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16__metal::BindingSlots::slot__hot_tiles == 4u, "hot_tiles: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_hot_tiles;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_hot_meta), const qs_u32*>::value), "hot_meta: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16__metal::BindingSlots::slot__hot_meta == 5u, "hot_meta: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_hot_meta;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_sorted_pair), const qs_u32*>::value), "sorted_pair: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16__metal::BindingSlots::slot__sorted_pair == 6u, "sorted_pair: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_sorted_pair;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_scores), const qs_bf16*>::value), "scores: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16__metal::BindingSlots::slot__scores == 7u, "scores: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_scores;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_y), qs_bf16*>::value), "y: buffer_wo must be writable");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16__metal::BindingSlots::slot__y == 8u, "y: buffer_wo slot must be dense 0..N-1");
    (void)qs__op_y;
    QS_STATIC_ASSERT(::qs_gen__nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16__metal::BindingSlots::slot_params == 9u, "Params slot must equal buffer_count");
}
} // namespace qs_gen__nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16__metal
#endif // QS_HOST_ABI_CHECK

// SPDX-License-Identifier: Apache-2.0
// AUTO-GENERATED portable device kernel for `nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16` (backend=metal, order=.fast_lossless).

#if defined(__METAL_VERSION__)
constant constexpr ::qs_gen__nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16__metal::Params qs__empty_params__nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16 = { 0u };
#else
static constexpr ::qs_gen__nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16__metal::Params qs__empty_params__nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16 = { 0u };
#endif

QS_KERNEL qs_fus__nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16(
    QS_ARGS__nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16__metal
    QS_METAL_MIN_ATTRS
) {
    ::qs_gen__nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16__metal::Bindings qs__b = { qs__op_act_rot, qs__op_w, qs__op_ms, qs__op_ws, qs__op_hot_tiles, qs__op_hot_meta, qs__op_sorted_pair, qs__op_scores, qs__op_y };
    QS_SHARED(qs_u8, qs__tg_smem, 16384u) __attribute__((aligned(16)));
    ::qs_cores::Hint4lMoeHotS2WsBf16Core::template run<::qs_gen__nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16__metal::Binding>(qs__b, qs__empty_params__nax_int8_hint6v2_s16d16_moe_hot_s2_ws_bf16, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
}

