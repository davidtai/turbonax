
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
// Composable Apple Metal 4.0 Prefill Coop B256 HINT8 MoE Stage-2 DET5 Row-Checked Core
// (`FUSED_MOE_MODE == 2, DET_I32_MODE == 5, DET5_ROWCHECK == 1`).
//
// Exact 0-ULP equivalence with v1 `src/w8a8/hint8_moe_fused.metal`:
//   - `L187`: `hint8_moe_coop_stage2_det_i32_det5_rc_b256` (`BM_T=32, BM_IN=64, SUB_N=2`, `Stage2Bm32PolicyHook`)
//   - `L213`: `hint8_moe_coop_stage2_det_i32_det5_rc_b256` (`BM_T=64, BM_IN=64, SUB_N=1`, `Stage2Bm64PolicyHook`)
//   Shared served config: `K_IN=512, N_OUT=2048, TOPK=8, SC_T=bf16, ORD_T=u32, BN_T=128, NSG_T=8,
//   OT_ROWS_T=32, OT_F16_T=0, TILE_X=1, EXPERT_PERSIST=0, COALESCE_TILES=0, TILE_PAIR_T=1,
//   DIRECT_SCATTER_T=0, N_REP_T=1, COMPACT_SMEM_T=0, KG2_OVERLAP_T=1`.
//
// SMEM layout (`OT_BYTES = 32 * 129 * 4 = 16,512 B`, non-overlapping `EP_META = BM * 8 B`):
//   Phase 1 (GEMM): `[0, BM*KG*4)` `xs_t`, `[BM*KG*4, (BM+BN)*KG*4)` `ws_t`, `[16512, 16512+BM*8)` `tok_t`/`wt_t`
//   Phase 2 (Scatter): `[0, 16512)` `ot` (`32 x 129` f32), `[16512, 16512+BM*8)` `tok_t`/`wt_t`
//   Total SMEM: `16,768 B` (`BM=32`) / `17,024 B` (`BM=64`), both `<= 32,768 B`.

#ifndef QS_MOE_COOP_STAGE2_DET5_B256_CORE_QKH_HPP
#define QS_MOE_COOP_STAGE2_DET5_B256_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_atomic>
#endif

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



#ifndef TNX_SUPPORTED_INTER
#error "TNX_SUPPORTED_INTER must be defined by turbonax-fusion-gen from graphs.SUPPORTED_INTER"
#endif
#ifndef TNX_SUPPORTED_K_OUT
#error "TNX_SUPPORTED_K_OUT must be defined by turbonax-fusion-gen from graphs.SUPPORTED_K_OUT"
#endif
#ifndef TNX_SUPPORTED_TOPK
#error "TNX_SUPPORTED_TOPK must be defined by turbonax-fusion-gen from graphs.SUPPORTED_TOPK"
#endif
#ifndef TNX_COOP_S2_BM_IN
#error "TNX_COOP_S2_BM_IN must be defined by turbonax-fusion-gen from graphs.COOP_S2_BM_IN"
#endif
#ifndef TNX_COOP_S2_BN
#error "TNX_COOP_S2_BN must be defined by turbonax-fusion-gen from graphs.COOP_S2_BN"
#endif
#ifndef TNX_COOP_S2_NSG
#error "TNX_COOP_S2_NSG must be defined by turbonax-fusion-gen from graphs.COOP_S2_NSG"
#endif
#ifndef TNX_COOP_S2_OT_ROWS
#error "TNX_COOP_S2_OT_ROWS must be defined by turbonax-fusion-gen from graphs.COOP_S2_OT_ROWS"
#endif
#ifndef TNX_COOP_S2_FG
#error "TNX_COOP_S2_FG must be defined by turbonax-fusion-gen from graphs.COOP_S2_FG"
#endif
#ifndef TNX_COOP_S2_MAX_OVF
#error "TNX_COOP_S2_MAX_OVF must be defined by turbonax-fusion-gen from graphs.COOP_S2_MAX_OVF"
#endif

static_assert(TNX_COOP_S2_FG == 256, "Coop Stage-2 B256 requires FG == 256");
static_assert(TNX_SUPPORTED_INTER == 512, "Served Coop Stage-2 B256 KG2_OVERLAP requires K_IN == 512 (KG == 2)");
static_assert((TNX_SUPPORTED_K_OUT % TNX_COOP_S2_BN) == 0, "Served Coop Stage-2 B256 requires N_OUT % BN == 0");
static_assert(TNX_COOP_S2_BN == 128 && TNX_COOP_S2_NSG == 8 && TNX_COOP_S2_OT_ROWS == 32, "Served Coop Stage-2 B256 requires BN=128, NSG=8, OT_ROWS=32");
static_assert(TNX_COOP_S2_BM_IN == 64, "Served Coop Stage-2 B256 requires BM_IN=64");
static_assert(TNX_COOP_S2_MAX_OVF == 262144, "DET5 overflow log cap must be 262144");

namespace qs_hooks {

/// Swappable Stage-2 weight-source hooks: direct int8 (`L187`/`L213`) vs inline 4-bit HINT4L-G16.
struct Stage2Int8WeightHook {
    QS_STATIC_CONSTEXPR bool uses_tgp_b = false;
    QS_STATIC_CONSTEXPR int kBK = TNX_COOP_S2_FG;
};

struct Stage2Hint4lWeightHook {
    QS_STATIC_CONSTEXPR bool uses_tgp_b = true;
    QS_STATIC_CONSTEXPR int kBK = 128;
    QS_STATIC_CONSTEXPR bool kMs8Bit = false;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void unpack_tile(
        QS_CONST_REF(Bindings) b,
        threadgroup int8_t* wb,
        size_t row0,
        size_t row1,
        size_t row2,
        size_t row3,
        ulong m64_0,
        ulong m64_1,
        ulong m64_2,
        ulong m64_3,
        uint r_local,
        uint c_in_row,
        int g,
        int hk,
        int k_in
    ) {
        const size_t k_chunks16 = size_t(k_in >> 4);
        const size_t chunk_off = size_t(g * 16 + hk * 8) + size_t(c_in_row);
        const uint sh = (uint(hk * 8) + c_in_row) << 2;
        const device uint2* w_pack2 = reinterpret_cast<const device uint2*>(b.qs__op_w_dn_pack);

        const uint2 pw0 = w_pack2[row0 * k_chunks16 + chunk_off];
        const uint m4_0 = uint((m64_0 >> sh) & 0xFul);
        const uint2 pw1 = w_pack2[row1 * k_chunks16 + chunk_off];
        const uint m4_1 = uint((m64_1 >> sh) & 0xFul);
        const uint2 pw2 = w_pack2[row2 * k_chunks16 + chunk_off];
        const uint m4_2 = uint((m64_2 >> sh) & 0xFul);
        const uint2 pw3 = w_pack2[row3 * k_chunks16 + chunk_off];
        const uint m4_3 = uint((m64_3 >> sh) & 0xFul);

        *reinterpret_cast<threadgroup uint4*>(wb + size_t(r_local) * size_t(kBK) + size_t(c_in_row) * 16u) =
            tnx_hint4l_g16_unpack_chunk16(pw0, m4_0);
        *reinterpret_cast<threadgroup uint4*>(wb + size_t(r_local + 32u) * size_t(kBK) + size_t(c_in_row) * 16u) =
            tnx_hint4l_g16_unpack_chunk16(pw1, m4_1);
        *reinterpret_cast<threadgroup uint4*>(wb + size_t(r_local + 64u) * size_t(kBK) + size_t(c_in_row) * 16u) =
            tnx_hint4l_g16_unpack_chunk16(pw2, m4_2);
        *reinterpret_cast<threadgroup uint4*>(wb + size_t(r_local + 96u) * size_t(kBK) + size_t(c_in_row) * 16u) =
            tnx_hint4l_g16_unpack_chunk16(pw3, m4_3);
    }
#endif
};

struct Stage2Hint4v2S16D16WeightHook {
    QS_STATIC_CONSTEXPR bool uses_tgp_b = true;
    QS_STATIC_CONSTEXPR int kBK = 128;
    QS_STATIC_CONSTEXPR bool kMs8Bit = true;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE uint4 unpack_chunk16(uint2 pw, uint sel) {
        float s, d;
        Hint4v2S16D16Params::decode_sd(sel, s, d);
        return HalfBitsDecode::unpack_chunk16_scale_shift_i8(pw, s, d);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void unpack_tile(
        QS_CONST_REF(Bindings) b,
        threadgroup int8_t* wb,
        size_t row0,
        size_t row1,
        size_t row2,
        size_t row3,
        ulong,
        ulong,
        ulong,
        ulong,
        uint r_local,
        uint c_in_row,
        int g,
        int hk,
        int k_in
    ) {
        const size_t k_chunks16 = size_t(k_in >> 4);
        const size_t half_base = size_t(g * 16 + hk * 8);
        const size_t chunk_off = half_base + size_t(c_in_row);
        const device uint2* w_pack2 = reinterpret_cast<const device uint2*>(b.qs__op_w_dn_pack);
        const device uchar* ms_u8 = reinterpret_cast<const device uchar*>(b.qs__op_ms_dn);

        const size_t idx0 = row0 * k_chunks16 + chunk_off;
        const size_t idx1 = row1 * k_chunks16 + chunk_off;
        const size_t idx2 = row2 * k_chunks16 + chunk_off;
        const size_t idx3 = row3 * k_chunks16 + chunk_off;

        const uint2 pw0 = w_pack2[idx0];
        const uint2 pw1 = w_pack2[idx1];
        const uint2 pw2 = w_pack2[idx2];
        const uint2 pw3 = w_pack2[idx3];

        // 8 consecutive lanes (`c_in_row = 0..7`) issue one coalesced 8-byte load per row with
        // full MLP=4 (no branch or simd_shuffle serialization).
        const uint sel0 = uint(ms_u8[idx0]);
        const uint sel1 = uint(ms_u8[idx1]);
        const uint sel2 = uint(ms_u8[idx2]);
        const uint sel3 = uint(ms_u8[idx3]);

        *reinterpret_cast<threadgroup uint4*>(wb + size_t(r_local) * size_t(kBK) + size_t(c_in_row) * 16u) =
            unpack_chunk16(pw0, sel0);
        *reinterpret_cast<threadgroup uint4*>(wb + size_t(r_local + 32u) * size_t(kBK) + size_t(c_in_row) * 16u) =
            unpack_chunk16(pw1, sel1);
        *reinterpret_cast<threadgroup uint4*>(wb + size_t(r_local + 64u) * size_t(kBK) + size_t(c_in_row) * 16u) =
            unpack_chunk16(pw2, sel2);
        *reinterpret_cast<threadgroup uint4*>(wb + size_t(r_local + 96u) * size_t(kBK) + size_t(c_in_row) * 16u) =
            unpack_chunk16(pw3, sel3);
    }
#endif
};

/// Width-parameterized Stage-2 inline `b256-plane` HINT v2 (`16s x 16d`, `Bits` in `{3, 5, 6}`) weight hook.
/// Inherits `C_loop` (`kMs8Bit = true`) in `MoeCoopStage2Det5B256Core` with zero core duplication.
template <qs_u32 Bits>
struct Stage2HintV2PlaneWeightHook {
    typedef HalfBitsPlaneDecode<Bits> Plane;
    QS_STATIC_CONSTEXPR bool uses_tgp_b = true;
    QS_STATIC_CONSTEXPR int kBK = 128;
    QS_STATIC_CONSTEXPR bool kMs8Bit = true;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void unpack_tile(
        QS_CONST_REF(Bindings) b,
        threadgroup int8_t* wb,
        size_t row0,
        size_t row1,
        size_t row2,
        size_t row3,
        ulong,
        ulong,
        ulong,
        ulong,
        uint r_local,
        uint c_in_row,
        int g,
        int hk,
        int k_in
    ) {
        const size_t nb = size_t(k_in >> 8);
        const size_t k_row_bytes = nb * size_t(Plane::kBlockBytes);
        const uint sub = uint(hk * 8) + c_in_row;
        const device uchar* w_base = b.qs__op_w_dn_pack;
        const typename Plane::SelCoopCtx sel_ctx = Plane::make_sel_coop_ctx(
            reinterpret_cast<const device uchar*>(b.qs__op_ms_dn), k_in, g, sub
        );

        const typename Plane::Pack16 pw0 = Plane::load16(w_base + row0 * k_row_bytes, uint(g), sub);
        const typename Plane::Pack16 pw1 = Plane::load16(w_base + row1 * k_row_bytes, uint(g), sub);
        const typename Plane::Pack16 pw2 = Plane::load16(w_base + row2 * k_row_bytes, uint(g), sub);
        const typename Plane::Pack16 pw3 = Plane::load16(w_base + row3 * k_row_bytes, uint(g), sub);

        const typename Plane::Sel16 sel0 = Plane::load_sel16_coop(sel_ctx, row0);
        const typename Plane::Sel16 sel1 = Plane::load_sel16_coop(sel_ctx, row1);
        const typename Plane::Sel16 sel2 = Plane::load_sel16_coop(sel_ctx, row2);
        const typename Plane::Sel16 sel3 = Plane::load_sel16_coop(sel_ctx, row3);

        *reinterpret_cast<threadgroup uint4*>(wb + size_t(r_local) * size_t(kBK) + size_t(c_in_row) * 16u) =
            Plane::unpack16_i8(pw0, sel0);
        *reinterpret_cast<threadgroup uint4*>(wb + size_t(r_local + 32u) * size_t(kBK) + size_t(c_in_row) * 16u) =
            Plane::unpack16_i8(pw1, sel1);
        *reinterpret_cast<threadgroup uint4*>(wb + size_t(r_local + 64u) * size_t(kBK) + size_t(c_in_row) * 16u) =
            Plane::unpack16_i8(pw2, sel2);
        *reinterpret_cast<threadgroup uint4*>(wb + size_t(r_local + 96u) * size_t(kBK) + size_t(c_in_row) * 16u) =
            Plane::unpack16_i8(pw3, sel3);
    }
#endif
};

struct Stage2Hint2v2G8M5WeightHook {
    typedef Stage2HintV2PlaneWeightHook<2u> Impl;
    QS_STATIC_CONSTEXPR bool uses_tgp_b = Impl::uses_tgp_b;
    QS_STATIC_CONSTEXPR int kBK = Impl::kBK;
    QS_STATIC_CONSTEXPR bool kMs8Bit = Impl::kMs8Bit;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void unpack_tile(
        QS_CONST_REF(Bindings) b, threadgroup int8_t* wb,
        size_t r0, size_t r1, size_t r2, size_t r3, ulong m0, ulong m1, ulong m2, ulong m3,
        uint r_local, uint c_in_row, int g, int hk, int k_in
    ) {
        Impl::unpack_tile(b, wb, r0, r1, r2, r3, m0, m1, m2, m3, r_local, c_in_row, g, hk, k_in);
    }
#endif
};

struct Stage2Hint5v2S16D16WeightHook {
    typedef Stage2HintV2PlaneWeightHook<5u> Impl;
    QS_STATIC_CONSTEXPR bool uses_tgp_b = Impl::uses_tgp_b;
    QS_STATIC_CONSTEXPR int kBK = Impl::kBK;
    QS_STATIC_CONSTEXPR bool kMs8Bit = Impl::kMs8Bit;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void unpack_tile(
        QS_CONST_REF(Bindings) b, threadgroup int8_t* wb,
        size_t r0, size_t r1, size_t r2, size_t r3, ulong m0, ulong m1, ulong m2, ulong m3,
        uint r_local, uint c_in_row, int g, int hk, int k_in
    ) {
        Impl::unpack_tile(b, wb, r0, r1, r2, r3, m0, m1, m2, m3, r_local, c_in_row, g, hk, k_in);
    }
#endif
};

struct Stage2Hint6v2S16D16WeightHook {
    typedef Stage2HintV2PlaneWeightHook<6u> Impl;
    QS_STATIC_CONSTEXPR bool uses_tgp_b = Impl::uses_tgp_b;
    QS_STATIC_CONSTEXPR int kBK = Impl::kBK;
    QS_STATIC_CONSTEXPR bool kMs8Bit = Impl::kMs8Bit;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void unpack_tile(
        QS_CONST_REF(Bindings) b, threadgroup int8_t* wb,
        size_t r0, size_t r1, size_t r2, size_t r3, ulong m0, ulong m1, ulong m2, ulong m3,
        uint r_local, uint c_in_row, int g, int hk, int k_in
    ) {
        Impl::unpack_tile(b, wb, r0, r1, r2, r3, m0, m1, m2, m3, r_local, c_in_row, g, hk, k_in);
    }
#endif
};

struct Stage2Hint3v2S16D16WeightHook {
    typedef Stage2HintV2PlaneWeightHook<3u> Impl;
    QS_STATIC_CONSTEXPR bool uses_tgp_b = Impl::uses_tgp_b;
    QS_STATIC_CONSTEXPR int kBK = Impl::kBK;
    QS_STATIC_CONSTEXPR bool kMs8Bit = Impl::kMs8Bit;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void unpack_tile(
        QS_CONST_REF(Bindings) b, threadgroup int8_t* wb,
        size_t r0, size_t r1, size_t r2, size_t r3, ulong m0, ulong m1, ulong m2, ulong m3,
        uint r_local, uint c_in_row, int g, int hk, int k_in
    ) {
        Impl::unpack_tile(b, wb, r0, r1, r2, r3, m0, m1, m2, m3, r_local, c_in_row, g, hk, k_in);
    }
#endif
};

/// Swappable Stage-2 tile-height & weight-source policy hooks (`L187` BM=32 / SUB_N=2, `L213` BM=64 / SUB_N=1).
struct Stage2Bm32PolicyHook {
    QS_STATIC_CONSTEXPR int kBM = 32;
    QS_STATIC_CONSTEXPR int kBMIn = TNX_COOP_S2_BM_IN;
    QS_STATIC_CONSTEXPR int kSubN = kBMIn / kBM;
    typedef Stage2Int8WeightHook weight_t;
};

struct Stage2Bm64PolicyHook {
    QS_STATIC_CONSTEXPR int kBM = 64;
    QS_STATIC_CONSTEXPR int kBMIn = TNX_COOP_S2_BM_IN;
    QS_STATIC_CONSTEXPR int kSubN = kBMIn / kBM;
    typedef Stage2Int8WeightHook weight_t;
};

struct Stage2Bm32Hint4lPolicyHook {
    QS_STATIC_CONSTEXPR int kBM = 32;
    QS_STATIC_CONSTEXPR int kBMIn = TNX_COOP_S2_BM_IN;
    QS_STATIC_CONSTEXPR int kSubN = kBMIn / kBM;
    typedef Stage2Hint4lWeightHook weight_t;
};

struct Stage2Bm64Hint4lPolicyHook {
    QS_STATIC_CONSTEXPR int kBM = 64;
    QS_STATIC_CONSTEXPR int kBMIn = TNX_COOP_S2_BM_IN;
    QS_STATIC_CONSTEXPR int kSubN = kBMIn / kBM;
    typedef Stage2Hint4lWeightHook weight_t;
};

struct Stage2Bm32Hint4v2S16D16PolicyHook {
    QS_STATIC_CONSTEXPR int kBM = 32;
    QS_STATIC_CONSTEXPR int kBMIn = TNX_COOP_S2_BM_IN;
    QS_STATIC_CONSTEXPR int kSubN = kBMIn / kBM;
    typedef Stage2Hint4v2S16D16WeightHook weight_t;
};

struct Stage2Bm64Hint4v2S16D16PolicyHook {
    QS_STATIC_CONSTEXPR int kBM = 64;
    QS_STATIC_CONSTEXPR int kBMIn = TNX_COOP_S2_BM_IN;
    QS_STATIC_CONSTEXPR int kSubN = kBMIn / kBM;
    typedef Stage2Hint4v2S16D16WeightHook weight_t;
};

struct Stage2Bm32Hint2v2G8M5PolicyHook {
    QS_STATIC_CONSTEXPR int kBM = 32;
    QS_STATIC_CONSTEXPR int kBMIn = TNX_COOP_S2_BM_IN;
    QS_STATIC_CONSTEXPR int kSubN = kBMIn / kBM;
    typedef Stage2Hint2v2G8M5WeightHook weight_t;
};

struct Stage2Bm64Hint2v2G8M5PolicyHook {
    QS_STATIC_CONSTEXPR int kBM = 64;
    QS_STATIC_CONSTEXPR int kBMIn = TNX_COOP_S2_BM_IN;
    QS_STATIC_CONSTEXPR int kSubN = kBMIn / kBM;
    typedef Stage2Hint2v2G8M5WeightHook weight_t;
};

struct Stage2Bm32Hint5v2S16D16PolicyHook {
    QS_STATIC_CONSTEXPR int kBM = 32;
    QS_STATIC_CONSTEXPR int kBMIn = TNX_COOP_S2_BM_IN;
    QS_STATIC_CONSTEXPR int kSubN = kBMIn / kBM;
    typedef Stage2Hint5v2S16D16WeightHook weight_t;
};

struct Stage2Bm64Hint5v2S16D16PolicyHook {
    QS_STATIC_CONSTEXPR int kBM = 64;
    QS_STATIC_CONSTEXPR int kBMIn = TNX_COOP_S2_BM_IN;
    QS_STATIC_CONSTEXPR int kSubN = kBMIn / kBM;
    typedef Stage2Hint5v2S16D16WeightHook weight_t;
};

struct Stage2Bm32Hint6v2S16D16PolicyHook {
    QS_STATIC_CONSTEXPR int kBM = 32;
    QS_STATIC_CONSTEXPR int kBMIn = TNX_COOP_S2_BM_IN;
    QS_STATIC_CONSTEXPR int kSubN = kBMIn / kBM;
    typedef Stage2Hint6v2S16D16WeightHook weight_t;
};

struct Stage2Bm64Hint6v2S16D16PolicyHook {
    QS_STATIC_CONSTEXPR int kBM = 64;
    QS_STATIC_CONSTEXPR int kBMIn = TNX_COOP_S2_BM_IN;
    QS_STATIC_CONSTEXPR int kSubN = kBMIn / kBM;
    typedef Stage2Hint6v2S16D16WeightHook weight_t;
};

struct Stage2Bm32Hint3v2S16D16PolicyHook {
    QS_STATIC_CONSTEXPR int kBM = 32;
    QS_STATIC_CONSTEXPR int kBMIn = TNX_COOP_S2_BM_IN;
    QS_STATIC_CONSTEXPR int kSubN = kBMIn / kBM;
    typedef Stage2Hint3v2S16D16WeightHook weight_t;
};

struct Stage2Bm64Hint3v2S16D16PolicyHook {
    QS_STATIC_CONSTEXPR int kBM = 64;
    QS_STATIC_CONSTEXPR int kBMIn = TNX_COOP_S2_BM_IN;
    QS_STATIC_CONSTEXPR int kSubN = kBMIn / kBM;
    typedef Stage2Hint3v2S16D16WeightHook weight_t;
};

/// Input loader for Coop Stage-2 DET5 B256 (`act_q, w_dn, act_s, ws_dn, tiles, tcount, order, scores`).
struct MoeCoopStage2Det5Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kKIn = TNX_SUPPORTED_INTER;
    QS_STATIC_CONSTEXPR int kNOut = TNX_SUPPORTED_K_OUT;
    QS_STATIC_CONSTEXPR int kTopK = TNX_SUPPORTED_TOPK;
    QS_STATIC_CONSTEXPR int kBN = TNX_COOP_S2_BN;
    QS_STATIC_CONSTEXPR int kNSG = TNX_COOP_S2_NSG;
    QS_STATIC_CONSTEXPR int kOtRows = TNX_COOP_S2_OT_ROWS;
    QS_STATIC_CONSTEXPR int kFG = TNX_COOP_S2_FG;
};

/// Input loader for inline 4-bit HINT4L-G16 Coop Stage-2 DET5 B256 (`w_dn_pack` + `ms_dn`).
struct MoeCoopStage2Det5Hint4lLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = false;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR int kKIn = TNX_SUPPORTED_INTER;
    QS_STATIC_CONSTEXPR int kNOut = TNX_SUPPORTED_K_OUT;
    QS_STATIC_CONSTEXPR int kTopK = TNX_SUPPORTED_TOPK;
    QS_STATIC_CONSTEXPR int kBN = TNX_COOP_S2_BN;
    QS_STATIC_CONSTEXPR int kNSG = TNX_COOP_S2_NSG;
    QS_STATIC_CONSTEXPR int kOtRows = TNX_COOP_S2_OT_ROWS;
    QS_STATIC_CONSTEXPR int kFG = TNX_COOP_S2_FG;
};

/// Output store for Coop Stage-2 DET5 (`y [M, N_OUT] i32`, `ovf_idx [262144] u32`, `ovf_val [262144] i32`, `ovf_cnt [1] u32`).
struct MoeCoopStage2Det5Store {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device metal::atomic_int* y_atomic_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device metal::atomic_int*>(b.qs__op_y);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void det5_atomic_scatter(
        QS_CONST_REF(Bindings) b,
        device metal::atomic_int* y_ptr,
        float fv,
        bool hover
    ) {
        const bool is_ovf = hover || !(metal::abs(fv) < 32.0f);
        if (!metal::simd_any(is_ovf)) {
            metal::atomic_fetch_add_explicit(
                y_ptr,
                int(metal::rint(fv * 4194304.0f)),
                metal::memory_order_relaxed);
        } else if (!is_ovf) {
            metal::atomic_fetch_add_explicit(
                y_ptr,
                int(metal::rint(fv * 4194304.0f)),
                metal::memory_order_relaxed);
        } else if (hover || metal::isnan(fv)) {
            device metal::atomic_uint* ovf_cnt = reinterpret_cast<device metal::atomic_uint*>(b.qs__op_ovf_cnt);
            metal::atomic_fetch_or_explicit(&ovf_cnt[0], 0x80000000u, metal::memory_order_relaxed);
        } else {
            const size_t idx = size_t(reinterpret_cast<const device int*>(y_ptr) - reinterpret_cast<const device int*>(b.qs__op_y));
            const float fc = metal::clamp(fv, -2147483648.0f, 2147483648.0f);
            const int hi = int(metal::trunc(fc * 0.03125f));
            const int lo = int(metal::rint((fc - float(hi) * 32.0f) * 4194304.0f));
            metal::atomic_fetch_add_explicit(y_ptr, lo, metal::memory_order_relaxed);
            device metal::atomic_uint* ovf_cnt = reinterpret_cast<device metal::atomic_uint*>(b.qs__op_ovf_cnt);
            const uint pos = metal::atomic_fetch_add_explicit(&ovf_cnt[0], 1u, metal::memory_order_relaxed);
            if (pos < uint(TNX_COOP_S2_MAX_OVF)) {
                device metal::atomic_uint* ovf_idx = reinterpret_cast<device metal::atomic_uint*>(b.qs__op_ovf_idx);
                device metal::atomic_int* ovf_val = reinterpret_cast<device metal::atomic_int*>(b.qs__op_ovf_val);
                metal::atomic_store_explicit(&ovf_idx[pos], uint(idx), metal::memory_order_relaxed);
                metal::atomic_store_explicit(&ovf_val[pos], hi, metal::memory_order_relaxed);
            }
        }
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename T>
struct qs_coop_s2_unwrap_in {
    typedef T loader_t;
    typedef ::qs_hooks::Stage2Bm64PolicyHook bm_t;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_coop_s2_unwrap_in<::QsChain<Pro, Mid, Epi>> {
    typedef Mid loader_t;
    typedef Epi bm_t;
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400

// Always-inline held-mask helper (mirrors src/mpp.metal::tnx_held_mask without unintended outlining).
template <int CAP, typename C>
static QS_DEVICE QS_FORCEINLINE ulong qs_coop_s2_held_mask(thread C& c, thread bool& over) {
    static_assert(CAP <= 64, "one bit an element");
    over = over || short(c.get_capacity()) > CAP;
    ulong m = 0;
#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; i++) m |= tnx_held(c, i) ? (1ul << i) : 0ul;
    return m;
}

#endif // __METAL_VERSION__ >= 400

/// Composable Prefill Coop B256 Stage-2 DET5 Row-Checked Core (`L187` BM=32, `L213` BM=64).
struct MoeCoopStage2Det5B256Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        typedef typename qs_coop_s2_unwrap_in<typename Binding::in_t>::bm_t BmHook;
        typedef typename BmHook::weight_t WeightHook;
        constexpr int BM = BmHook::kBM;
        constexpr int BN = TNX_COOP_S2_BN;
        constexpr int KG = TNX_SUPPORTED_INTER / TNX_COOP_S2_FG;
        constexpr int OTP = BN + 1;
        constexpr int OT_BYTES = TNX_COOP_S2_OT_ROWS * OTP * 4;
        constexpr int C_SC = (BM + BN) * KG * 4;
        constexpr int PHASE1_BYTES = WeightHook::uses_tgp_b ? (C_SC + BN * WeightHook::kBK) : OT_BYTES;
        constexpr int META_OFF = (PHASE1_BYTES > OT_BYTES) ? PHASE1_BYTES : OT_BYTES;
        return qs_u32(META_OFF + BM * 8);
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace mpp::tensor_ops;
        typedef typename qs_coop_s2_unwrap_in<typename Binding::in_t>::loader_t Loader;
        typedef typename qs_coop_s2_unwrap_in<typename Binding::in_t>::bm_t BmHook;
        typedef typename BmHook::weight_t WeightHook;
        typedef typename Binding::store_t Store;

        constexpr int K_IN = Loader::kKIn;
        constexpr int N_OUT = Loader::kNOut;
        constexpr int TOPK = Loader::kTopK;
        constexpr int BM = BmHook::kBM;
        constexpr int SUB_N = BmHook::kSubN;
        constexpr int BN = Loader::kBN;
        constexpr int NSG = Loader::kNSG;
        constexpr int NT = 32 * NSG;
        constexpr int FG = Loader::kFG;
        constexpr int BK = WeightHook::kBK;
        constexpr int KG = K_IN / FG;
        constexpr int CAP = (BM * BN) / NT;
        constexpr int OT_ROWS = Loader::kOtRows;
        constexpr int OTP = BN + 1;
        constexpr int OT_BYTES = OT_ROWS * OTP * 4;
        constexpr int C_SC = (BM + BN) * KG * 4;
        constexpr int PHASE1_BYTES = WeightHook::uses_tgp_b ? (C_SC + BN * BK) : OT_BYTES;
        constexpr int META_OFF = (PHASE1_BYTES > OT_BYTES) ? PHASE1_BYTES : OT_BYTES;
        constexpr int SMEM = META_OFF + BM * 8;
        constexpr int ROWS_PER_SG = OT_ROWS / NSG;

        static_assert(KG == 2 && BM <= NT && BN <= NT, "Served Coop Stage-2 B256 requires KG=2, BM<=NT, BN<=NT");
        static_assert(OT_BYTES >= C_SC && SMEM <= 32768, "Invalid Coop Stage-2 B256 SMEM layout");
        static_assert((C_SC % 16) == 0 && (META_OFF % 16) == 0, "Coop Stage-2 SMEM regions must be 16-byte aligned");
        static_assert(NSG < OT_ROWS && (OT_ROWS % NSG) == 0 && (BN % 32) == 0, "Invalid Coop Stage-2 scatter geometry");
        static_assert(BM == 32 || BM == 64, "Served Coop Stage-2 B256 supports BM in {32, 64}");

        const uint sgid = qs_sgi;
        const uint lane = qs_lane;
        const uint tid = sgid * 32u + lane;
        const uint tc = b.qs__op_tcount[0];
        const uint tile_raw = qs_tgid3.x;
        const int n_blk = int(qs_tgid3.y);
        if (n_blk * BN >= N_OUT) return;
        const uint r_hi = tc * uint(SUB_N);
        if (tile_raw >= r_hi) return;

        const int m_rows = int(p.qs__op_total_pairs / uint(TOPK));
        const size_t xs_rows = size_t(p.qs__op_total_pairs);

        threadgroup float* xs_t = reinterpret_cast<threadgroup float*>(smem);
        threadgroup float* ws_t = xs_t + BM * KG;
        threadgroup int* tok_t = reinterpret_cast<threadgroup int*>(smem + META_OFF);
        threadgroup float* wt_t = reinterpret_cast<threadgroup float*>(smem + META_OFF + BM * 4);

        using mat_i8_t = metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline>;

        if constexpr (!WeightHook::uses_tgp_b) {
            constexpr auto desc_m = matmul2d_descriptor(BM, BN, FG, false, true, false, matmul2d_descriptor::mode::multiply);
            matmul2d<desc_m, execution_simdgroups<NSG>> op_m;

            bool hover = false;
            auto cT = op_m.template get_destination_cooperative_tensor<
                decltype(mat_i8_t(const_cast<device int8_t*>(b.qs__op_act_q), metal::dextents<int32_t, 2>(K_IN, BM), metal::array<int32_t, 2>({1, K_IN})).template slice<FG, BM>(0, 0)),
                decltype(mat_i8_t(const_cast<device int8_t*>(b.qs__op_w_dn), metal::dextents<int32_t, 2>(K_IN, BN), metal::array<int32_t, 2>({1, K_IN})).template slice<FG, BN>(0, 0)),
                int>();
            const ulong hm = qs_coop_s2_held_mask<CAP>(cT, hover);
            const bool hfull = (hm == TNX_FULL_MASK(CAP));

            const uint tile = (SUB_N > 1) ? (tile_raw / uint(SUB_N)) : tile_raw;
            const uint4 td = reinterpret_cast<const device uint4*>(b.qs__op_tiles)[tile];
            const int sub_off = (SUB_N > 1) ? int((tile_raw % uint(SUB_N)) * uint(BM)) : 0;
            const int row_start = int(td.x) + sub_off;
            const uint ex = td.y;
            const int tile_rows = metal::min(BM, int(td.z + td.w) - sub_off);
            if (tile_rows <= 0) return;

            if (int(tid) < BM * 2) {
                const int g = int(tid) / BM;
                const int xr_raw = int(tid) % BM;
                const int xr = metal::min(xr_raw, tile_rows - 1);
                xs_t[g * BM + xr_raw] = b.qs__op_act_s[size_t(g) * xs_rows + size_t(row_start + xr)];
            }
            if (int(tid) < tile_rows) {
                const int orig_pair = int(b.qs__op_order[row_start + int(tid)]);
                tok_t[tid] = orig_pair / TOPK;
                const device bfloat* scores = reinterpret_cast<const device bfloat*>(b.qs__op_scores);
                wt_t[tid] = float(scores[orig_pair]);
            }

            const int n0 = n_blk * BN;
            if (int(tid) < BN) {
                const float2 wv = *reinterpret_cast<const device float2*>(
                    b.qs__op_ws_dn + (size_t(ex) * size_t(N_OUT) + size_t(n0 + int(tid))) * 2u);
                ws_t[tid] = wv.x;
                ws_t[BN + tid] = wv.y;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            mat_i8_t tX(
                const_cast<device int8_t*>(b.qs__op_act_q) + size_t(row_start) * size_t(K_IN),
                metal::dextents<int32_t, 2>(K_IN, tile_rows),
                metal::array<int32_t, 2>({1, K_IN}));
            mat_i8_t tW(
                const_cast<device int8_t*>(b.qs__op_w_dn) + (size_t(ex) * size_t(N_OUT) + size_t(n0)) * size_t(K_IN),
                metal::dextents<int32_t, 2>(K_IN, BN),
                metal::array<int32_t, 2>({1, K_IN}));

            float acc[CAP];
            {
                auto sa0 = tX.template slice<FG, BM>(0, 0);
                auto sb0 = tW.template slice<FG, BN>(0, 0);
                auto sa1 = tX.template slice<FG, BM>(FG, 0);
                auto sb1 = tW.template slice<FG, BN>(FG, 0);
                auto cT1 = cT;
                op_m.run(sa0, sb0, cT);
                op_m.run(sa1, sb1, cT1);
                const threadgroup float* xsg0 = xs_t;
                const threadgroup float* wsg0 = ws_t;
                const threadgroup float* xsg1 = xs_t + BM;
                const threadgroup float* wsg1 = ws_t + BN;
                if (hfull) {
#pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
                        acc[i] = float(cT[i]) * (xsg0[r_c] * wsg0[n_c]);
                        acc[i] = metal::fma(float(cT1[i]), xsg1[r_c] * wsg1[n_c], acc[i]);
                    }
                } else {
#pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
                        acc[i] = float(cT[i]) * (xsg0[r_c] * wsg0[n_c]);
                        acc[i] = metal::fma(float(cT1[i]), xsg1[r_c] * wsg1[n_c], acc[i]);
                    }
                }
            }

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            threadgroup float* ot = reinterpret_cast<threadgroup float*>(smem);
            device metal::atomic_int* y_base_all = Store::y_atomic_ptr(b);

#pragma clang loop unroll(full)
            for (int h = 0; h < (BM + OT_ROWS - 1) / OT_ROWS; ++h) {
                if (OT_ROWS * h < tile_rows) {
                    if (h > 0) metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                    if (hfull) {
#pragma clang loop unroll(full)
                        TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
                            const int r = r_c - OT_ROWS * h;
                            if (r >= 0 && r < OT_ROWS) ot[r * OTP + n_c] = acc[i];
                        }
                    } else {
#pragma clang loop unroll(full)
                        TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
                            const int r = r_c - OT_ROWS * h;
                            if (r >= 0 && r < OT_ROWS) ot[r * OTP + n_c] = acc[i];
                        }
                    }
                    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                    const int row_base = int(sgid) * ROWS_PER_SG;
#pragma clang loop unroll(full)
                    for (int r_sub = 0; r_sub < ROWS_PER_SG; ++r_sub) {
                        const int lr = row_base + r_sub;
                        const int row = OT_ROWS * h + lr;
                        if (row < tile_rows) {
                            const int tok = tok_t[row];
                            if (tok >= 0 && tok < m_rows) {
                                const float w_row = wt_t[row];
                                const threadgroup float* ot_row = ot + lr * OTP + int(lane);
                                device metal::atomic_int* y_ptr = y_base_all + size_t(tok) * size_t(N_OUT) + size_t(n0) + size_t(lane);
                                const float v0 = ot_row[0] * w_row;
                                const float v1 = ot_row[32] * w_row;
                                const float v2 = ot_row[64] * w_row;
                                const float v3 = ot_row[96] * w_row;
                                const uint vmax_bits = metal::max(
                                    metal::max(as_type<uint>(v0) & 0x7FFFFFFFu, as_type<uint>(v1) & 0x7FFFFFFFu),
                                    metal::max(as_type<uint>(v2) & 0x7FFFFFFFu, as_type<uint>(v3) & 0x7FFFFFFFu));
                                const bool any_ovf = hover | (vmax_bits >= 0x42000000u);
                                if (!metal::simd_any(any_ovf)) {
                                    metal::atomic_fetch_add_explicit(&y_ptr[0], int(metal::rint(v0 * 4194304.0f)), metal::memory_order_relaxed);
                                    metal::atomic_fetch_add_explicit(&y_ptr[32], int(metal::rint(v1 * 4194304.0f)), metal::memory_order_relaxed);
                                    metal::atomic_fetch_add_explicit(&y_ptr[64], int(metal::rint(v2 * 4194304.0f)), metal::memory_order_relaxed);
                                    metal::atomic_fetch_add_explicit(&y_ptr[96], int(metal::rint(v3 * 4194304.0f)), metal::memory_order_relaxed);
                                } else {
                                    Store::det5_atomic_scatter(b, &y_ptr[0], v0, hover);
                                    Store::det5_atomic_scatter(b, &y_ptr[32], v1, hover);
                                    Store::det5_atomic_scatter(b, &y_ptr[64], v2, hover);
                                    Store::det5_atomic_scatter(b, &y_ptr[96], v3, hover);
                                }
                            }
                        }
                    }
                }
            }
        } else {
            // Inline 4-bit HINT4L-G16 -> threadgroup int8_t weight tile path (`Stage2Hint4lWeightHook`).
            // Splits each FG=256 group into 2 x BK=128 exact int32 NAX runs (multiply + multiply_accumulate),
            // preserving 0-ULP bit-exactness with `unpack(w2) + CoopStage2Det5B256` while eliminating `cT1`.
            static_assert(BK == 128 && FG == 256, "Inline HINT4L Stage-2 requires BK=128, FG=256");
            threadgroup int8_t* wb = reinterpret_cast<threadgroup int8_t*>(smem + C_SC);
            using b_tg_tensor = metal::tensor<threadgroup int8_t, metal::extents<int, BK, BN>, metal::tensor_inline>;
            b_tg_tensor sWb(wb, metal::extents<int, BK, BN>(), metal::array<int, 2>({1, BK}));

            constexpr auto desc_m = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
            constexpr auto desc_ma = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
            matmul2d<desc_ma, execution_simdgroups<NSG>> op_ma;

            bool hover = false;
            auto cT = op_m.template get_destination_cooperative_tensor<
                decltype(mat_i8_t(const_cast<device int8_t*>(b.qs__op_act_q), metal::dextents<int32_t, 2>(K_IN, BM), metal::array<int32_t, 2>({1, K_IN})).template slice<BK, BM>(0, 0)),
                b_tg_tensor,
                int>();
            const ulong hm = qs_coop_s2_held_mask<CAP>(cT, hover);
            const bool hfull = (hm == TNX_FULL_MASK(CAP));

            const uint tile = (SUB_N > 1) ? (tile_raw / uint(SUB_N)) : tile_raw;
            const uint4 td = reinterpret_cast<const device uint4*>(b.qs__op_tiles)[tile];
            const int sub_off = (SUB_N > 1) ? int((tile_raw % uint(SUB_N)) * uint(BM)) : 0;
            const int row_start = int(td.x) + sub_off;
            const uint ex = td.y;
            const int tile_rows = metal::min(BM, int(td.z + td.w) - sub_off);
            if (tile_rows <= 0) return;

            if (int(tid) < BM * 2) {
                const int g = int(tid) / BM;
                const int xr_raw = int(tid) % BM;
                const int xr = metal::min(xr_raw, tile_rows - 1);
                xs_t[g * BM + xr_raw] = b.qs__op_act_s[size_t(g) * xs_rows + size_t(row_start + xr)];
            }
            if (int(tid) < tile_rows) {
                const int orig_pair = int(b.qs__op_order[row_start + int(tid)]);
                tok_t[tid] = orig_pair / TOPK;
                const device bfloat* scores = reinterpret_cast<const device bfloat*>(b.qs__op_scores);
                wt_t[tid] = float(scores[orig_pair]);
            }

            const int n0 = n_blk * BN;
            if (int(tid) < BN) {
                const float2 wv = *reinterpret_cast<const device float2*>(
                    b.qs__op_ws_dn + (size_t(ex) * size_t(N_OUT) + size_t(n0 + int(tid))) * 2u);
                ws_t[tid] = wv.x;
                ws_t[BN + tid] = wv.y;
            }

            const uint c_in_row = tid & 7u;
            const uint r_local = tid >> 3;
            const size_t ex_row_base = size_t(ex) * size_t(N_OUT) + size_t(n0);
            const size_t row0 = ex_row_base + size_t(r_local);
            const size_t row1 = row0 + 32u;
            const size_t row2 = row0 + 64u;
            const size_t row3 = row0 + 96u;

            // Load g=0 metadata bitmaps once and piggyback (g=0, hk=0) unpack onto the initial barrier
            // for the unrolled HINT4L path; the rolled `kMs8Bit` (`s16d16`) path runs `(g=0, hk=0)` inside the loop.
            ulong m64_g0_0 = 0ul;
            ulong m64_g0_1 = 0ul;
            ulong m64_g0_2 = 0ul;
            ulong m64_g0_3 = 0ul;
            if constexpr (!WeightHook::kMs8Bit) {
                m64_g0_0 = b.qs__op_ms_dn[row0 * size_t(KG)];
                m64_g0_1 = b.qs__op_ms_dn[row1 * size_t(KG)];
                m64_g0_2 = b.qs__op_ms_dn[row2 * size_t(KG)];
                m64_g0_3 = b.qs__op_ms_dn[row3 * size_t(KG)];
                WeightHook::unpack_tile(b, wb, row0, row1, row2, row3, m64_g0_0, m64_g0_1, m64_g0_2, m64_g0_3, r_local, c_in_row, 0, 0, K_IN);
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            }

            mat_i8_t tX(
                const_cast<device int8_t*>(b.qs__op_act_q) + size_t(row_start) * size_t(K_IN),
                metal::dextents<int32_t, 2>(K_IN, tile_rows),
                metal::array<int32_t, 2>({1, K_IN}));

            float acc[CAP];
            if constexpr (WeightHook::kMs8Bit) {
                // Keep the (g, hk) unpack+MMA loop rolled for 8-bit selector decode (`s16d16`)
                // so a single compact copy of `unpack_tile` executes across all 4 half-groups.
#pragma clang loop unroll(disable)
                for (int g = 0; g < KG; ++g) {
                    if (g > 0) metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
#pragma clang loop unroll(disable)
                    for (int hk = 0; hk < 2; ++hk) {
                        if (hk > 0) metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                        WeightHook::unpack_tile(b, wb, row0, row1, row2, row3, 0ul, 0ul, 0ul, 0ul, r_local, c_in_row, g, hk, K_IN);
                        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                        auto sa = tX.template slice<BK, BM>(g * FG + hk * BK, 0);
                        if (hk == 0) op_m.run(sa, sWb, cT);
                        else op_ma.run(sa, sWb, cT);
                    }
                    const threadgroup float* xsg = xs_t + g * BM;
                    const threadgroup float* wsg = ws_t + g * BN;
                    if (g == 0) {
                        if (hfull) {
#pragma clang loop unroll(full)
                            TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
                                acc[i] = float(cT[i]) * (xsg[r_c] * wsg[n_c]);
                            }
                        } else {
#pragma clang loop unroll(full)
                            TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
                                acc[i] = float(cT[i]) * (xsg[r_c] * wsg[n_c]);
                            }
                        }
                    } else {
                        if (hfull) {
#pragma clang loop unroll(full)
                            TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
                                acc[i] = metal::fma(float(cT[i]), xsg[r_c] * wsg[n_c], acc[i]);
                            }
                        } else {
#pragma clang loop unroll(full)
                            TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
                                acc[i] = metal::fma(float(cT[i]), xsg[r_c] * wsg[n_c], acc[i]);
                            }
                        }
                    }
                }
            } else {

                // Group g=0 (k=0..255): hk=0 multiply + hk=1 multiply_accumulate -> exact int32 sum.
                auto sa00 = tX.template slice<BK, BM>(0, 0);
                op_m.run(sa00, sWb, cT);
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                WeightHook::unpack_tile(b, wb, row0, row1, row2, row3, m64_g0_0, m64_g0_1, m64_g0_2, m64_g0_3, r_local, c_in_row, 0, 1, K_IN);
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                auto sa01 = tX.template slice<BK, BM>(BK, 0);
                op_ma.run(sa01, sWb, cT);

                const threadgroup float* xsg0 = xs_t;
                const threadgroup float* wsg0 = ws_t;
                if (hfull) {
#pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
                        acc[i] = float(cT[i]) * (xsg0[r_c] * wsg0[n_c]);
                    }
                } else {
#pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
                        acc[i] = float(cT[i]) * (xsg0[r_c] * wsg0[n_c]);
                    }
                }

                // Group g=1 (k=256..511): load g=1 metadata once, hk=0 multiply + hk=1 multiply_accumulate.
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                const ulong m64_g1_0 = b.qs__op_ms_dn[row0 * size_t(KG) + 1u];
                const ulong m64_g1_1 = b.qs__op_ms_dn[row1 * size_t(KG) + 1u];
                const ulong m64_g1_2 = b.qs__op_ms_dn[row2 * size_t(KG) + 1u];
                const ulong m64_g1_3 = b.qs__op_ms_dn[row3 * size_t(KG) + 1u];
                WeightHook::unpack_tile(b, wb, row0, row1, row2, row3, m64_g1_0, m64_g1_1, m64_g1_2, m64_g1_3, r_local, c_in_row, 1, 0, K_IN);
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                auto sa10 = tX.template slice<BK, BM>(FG, 0);
                op_m.run(sa10, sWb, cT);
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                WeightHook::unpack_tile(b, wb, row0, row1, row2, row3, m64_g1_0, m64_g1_1, m64_g1_2, m64_g1_3, r_local, c_in_row, 1, 1, K_IN);
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                auto sa11 = tX.template slice<BK, BM>(FG + BK, 0);
                op_ma.run(sa11, sWb, cT);

                const threadgroup float* xs_g1 = xs_t + BM;
                const threadgroup float* ws_g1 = ws_t + BN;
                if (hfull) {
#pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
                        acc[i] = metal::fma(float(cT[i]), xs_g1[r_c] * ws_g1[n_c], acc[i]);
                    }
                } else {
#pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
                        acc[i] = metal::fma(float(cT[i]), xs_g1[r_c] * ws_g1[n_c], acc[i]);
                    }
                }
            }

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            threadgroup float* ot = reinterpret_cast<threadgroup float*>(smem);
            device metal::atomic_int* y_base_all = Store::y_atomic_ptr(b);

#pragma clang loop unroll(full)
            for (int h = 0; h < (BM + OT_ROWS - 1) / OT_ROWS; ++h) {
                if (OT_ROWS * h < tile_rows) {
                    if (h > 0) metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                    if (hfull) {
#pragma clang loop unroll(full)
                        TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
                            const int r = r_c - OT_ROWS * h;
                            if (r >= 0 && r < OT_ROWS) ot[r * OTP + n_c] = acc[i];
                        }
                    } else {
#pragma clang loop unroll(full)
                        TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
                            const int r = r_c - OT_ROWS * h;
                            if (r >= 0 && r < OT_ROWS) ot[r * OTP + n_c] = acc[i];
                        }
                    }
                    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                    const int row_base = int(sgid) * ROWS_PER_SG;
#pragma clang loop unroll(full)
                    for (int r_sub = 0; r_sub < ROWS_PER_SG; ++r_sub) {
                        const int lr = row_base + r_sub;
                        const int row = OT_ROWS * h + lr;
                        if (row < tile_rows) {
                            const int tok = tok_t[row];
                            if (tok >= 0 && tok < m_rows) {
                                const float w_row = wt_t[row];
                                const threadgroup float* ot_row = ot + lr * OTP + int(lane);
                                device metal::atomic_int* y_ptr = y_base_all + size_t(tok) * size_t(N_OUT) + size_t(n0) + size_t(lane);
                                const float vh0 = ot_row[0] * w_row;
                                const float vh1 = ot_row[32] * w_row;
                                const float vh2 = ot_row[64] * w_row;
                                const float vh3 = ot_row[96] * w_row;
                                const uint vmax_bits = metal::max(
                                    metal::max(as_type<uint>(vh0) & 0x7FFFFFFFu, as_type<uint>(vh1) & 0x7FFFFFFFu),
                                    metal::max(as_type<uint>(vh2) & 0x7FFFFFFFu, as_type<uint>(vh3) & 0x7FFFFFFFu));
                                const bool any_ovf = hover | (vmax_bits >= 0x42000000u);
                                if (!metal::simd_any(any_ovf)) {
                                    metal::atomic_fetch_add_explicit(&y_ptr[0], int(metal::rint(vh0 * 4194304.0f)), metal::memory_order_relaxed);
                                    metal::atomic_fetch_add_explicit(&y_ptr[32], int(metal::rint(vh1 * 4194304.0f)), metal::memory_order_relaxed);
                                    metal::atomic_fetch_add_explicit(&y_ptr[64], int(metal::rint(vh2 * 4194304.0f)), metal::memory_order_relaxed);
                                    metal::atomic_fetch_add_explicit(&y_ptr[96], int(metal::rint(vh3 * 4194304.0f)), metal::memory_order_relaxed);
                                } else {
                                    Store::det5_atomic_scatter(b, &y_ptr[0], vh0, hover);
                                    Store::det5_atomic_scatter(b, &y_ptr[32], vh1, hover);
                                    Store::det5_atomic_scatter(b, &y_ptr[64], vh2, hover);
                                    Store::det5_atomic_scatter(b, &y_ptr[96], vh3, hover);
                                }
                            }
                        }
                    }
                }
            }
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_MOE_COOP_STAGE2_DET5_B256_CORE_QKH_HPP


// SPDX-License-Identifier: Apache-2.0
// AUTO-GENERATED by quickgroup-fusion from Zig comptime KernelNode graph `nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32` (backend=metal).
// MathOrder selector: .fast_lossless (no precision or bit-exact claim).

namespace qs_hooks {
struct MoeCoopStage2Det5Hint4lLoader;
#ifndef QS_NODE_CTX__MoeCoopStage2Det5Hint4lLoader__DEFINED
#define QS_NODE_CTX__MoeCoopStage2Det5Hint4lLoader__DEFINED
struct MoeCoopStage2Det5Hint4lLoader__Ctx {
    qs_u32 row_idx;
    qs_u32 col_idx;
    QS_GLOBAL_CONST_PTR(qs_i8) qs__op_act_q;
    QS_GLOBAL_CONST_PTR(qs_u8) qs__op_w_dn_pack;
    QS_GLOBAL_CONST_PTR(qs_u8) qs__op_ms_dn;
    QS_GLOBAL_CONST_PTR(float) qs__op_act_s;
    QS_GLOBAL_CONST_PTR(float) qs__op_ws_dn;
    QS_GLOBAL_CONST_PTR(qs_u32) qs__op_tiles;
    QS_CONST_PTR(qs_u32) qs__op_tcount;
    QS_GLOBAL_CONST_PTR(qs_u32) qs__op_order;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_scores;
};
#endif
} // namespace qs_hooks
namespace qs_hooks {
struct Stage2Bm32Hint4v2S16D16PolicyHook;
#ifndef QS_NODE_CTX__Stage2Bm32Hint4v2S16D16PolicyHook__DEFINED
#define QS_NODE_CTX__Stage2Bm32Hint4v2S16D16PolicyHook__DEFINED
struct Stage2Bm32Hint4v2S16D16PolicyHook__Ctx {
    qs_u32 qs__empty;
};
#endif
} // namespace qs_hooks
namespace qs_hooks {
struct MoeCoopStage2Det5Store;
#ifndef QS_NODE_CTX__MoeCoopStage2Det5Store__DEFINED
#define QS_NODE_CTX__MoeCoopStage2Det5Store__DEFINED
struct MoeCoopStage2Det5Store__Ctx {
    qs_u32 row_idx;
    qs_u32 col_idx;
    QS_GLOBAL_PTR(qs_i32) qs__op_y;
    QS_GLOBAL_PTR(qs_u32) qs__op_ovf_idx;
    QS_GLOBAL_PTR(qs_i32) qs__op_ovf_val;
    QS_GLOBAL_PTR(qs_u32) qs__op_ovf_cnt;
};
#endif
} // namespace qs_hooks

namespace qs_gen__nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32__metal {

struct Params {
    qs_u32 qs__op_total_pairs;
};
QS_STATIC_ASSERT(sizeof(Params) == 4u, "Params size mismatch vs Zig HostParams");
QS_STATIC_ASSERT(alignof(Params) == 4u, "Params align mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_total_pairs) == 0u, "Params.total_pairs offset mismatch vs Zig HostParams");

struct BindingSlots {
    QS_STATIC_CONSTEXPR qs_u32 slot__act_q = 0u;
    QS_STATIC_CONSTEXPR qs_u32 slot__w_dn_pack = 1u;
    QS_STATIC_CONSTEXPR qs_u32 slot__ms_dn = 2u;
    QS_STATIC_CONSTEXPR qs_u32 slot__act_s = 3u;
    QS_STATIC_CONSTEXPR qs_u32 slot__ws_dn = 4u;
    QS_STATIC_CONSTEXPR qs_u32 slot__tiles = 5u;
    QS_STATIC_CONSTEXPR qs_u32 slot__tcount = 6u;
    QS_STATIC_CONSTEXPR qs_u32 slot__order = 7u;
    QS_STATIC_CONSTEXPR qs_u32 slot__scores = 8u;
    QS_STATIC_CONSTEXPR qs_u32 slot__y = 9u;
    QS_STATIC_CONSTEXPR qs_u32 slot__ovf_idx = 10u;
    QS_STATIC_CONSTEXPR qs_u32 slot__ovf_val = 11u;
    QS_STATIC_CONSTEXPR qs_u32 slot__ovf_cnt = 12u;
    QS_STATIC_CONSTEXPR qs_u32 slot_params = 13u;
    QS_STATIC_CONSTEXPR qs_u32 buffer_count = 13u;
};

struct Bindings {
    QS_GLOBAL_CONST_PTR(qs_i8) qs__op_act_q;
    QS_GLOBAL_CONST_PTR(qs_u8) qs__op_w_dn_pack;
    QS_GLOBAL_CONST_PTR(qs_u8) qs__op_ms_dn;
    QS_GLOBAL_CONST_PTR(float) qs__op_act_s;
    QS_GLOBAL_CONST_PTR(float) qs__op_ws_dn;
    QS_GLOBAL_CONST_PTR(qs_u32) qs__op_tiles;
    QS_CONST_PTR(qs_u32) qs__op_tcount;
    QS_GLOBAL_CONST_PTR(qs_u32) qs__op_order;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_scores;
    QS_GLOBAL_PTR(qs_i32) qs__op_y;
    QS_GLOBAL_PTR(qs_u32) qs__op_ovf_idx;
    QS_GLOBAL_PTR(qs_i32) qs__op_ovf_val;
    QS_GLOBAL_PTR(qs_u32) qs__op_ovf_cnt;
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
// Node: nax_int8_coop_s2_bm32_hint4v2_s16d16_loader (granularity=.row_segment)
template <typename Qs__HookT>
struct MoeCoopStage2Det5Hint4lLoader__CheckSig {
    typedef qs_i8 (*qs__expected_fn_t)(qs_i8, const ::qs_hooks::MoeCoopStage2Det5Hint4lLoader__Ctx&);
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
    QS_STATIC_ASSERT(qs__complete, "nax_int8_coop_s2_bm32_hint4v2_s16d16_loader: non-element HookT must be a complete type");
    QS_STATIC_ASSERT(!qs__has_apply || qs__sig_ok, "nax_int8_coop_s2_bm32_hint4v2_s16d16_loader: non-element HookT::apply signature mismatch vs matched TypePair");
    QS_STATIC_CONSTEXPR bool ok = qs__complete && (!qs__has_apply || qs__sig_ok);
};

// Node: nax_int8_coop_s2_bm32_hint4v2_s16d16_hook (granularity=.row_segment)
template <typename Qs__HookT>
struct Stage2Bm32Hint4v2S16D16PolicyHook__CheckSig {
    typedef qs_i8 (*qs__expected_fn_t)(qs_i8, const ::qs_hooks::Stage2Bm32Hint4v2S16D16PolicyHook__Ctx&);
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
    QS_STATIC_ASSERT(qs__complete, "nax_int8_coop_s2_bm32_hint4v2_s16d16_hook: non-element HookT must be a complete type");
    QS_STATIC_ASSERT(!qs__has_apply || qs__sig_ok, "nax_int8_coop_s2_bm32_hint4v2_s16d16_hook: non-element HookT::apply signature mismatch vs matched TypePair");
    QS_STATIC_CONSTEXPR bool ok = qs__complete && (!qs__has_apply || qs__sig_ok);
};

// Node: nax_int8_coop_s2_det5_store (granularity=.row_segment)
template <typename Qs__HookT>
struct MoeCoopStage2Det5Store__CheckSig {
    typedef qs_i32 (*qs__expected_fn_t)(qs_i32, const ::qs_hooks::MoeCoopStage2Det5Store__Ctx&);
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
    QS_STATIC_ASSERT(qs__complete, "nax_int8_coop_s2_det5_store: non-element HookT must be a complete type");
    QS_STATIC_ASSERT(!qs__has_apply || qs__sig_ok, "nax_int8_coop_s2_det5_store: non-element HookT::apply signature mismatch vs matched TypePair");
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
    ::QsChain<::QsIdentityHook, ::qs_hooks::MoeCoopStage2Det5Hint4lLoader, ::qs_hooks::Stage2Bm32Hint4v2S16D16PolicyHook>,
    ::qs_hooks::MoeCoopStage2Det5Store
> InstBinding;

struct Binding {
    typedef ::qs_gen__nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32__metal::Coord Coord;
    typedef ::qs_gen__nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32__metal::Bindings Bindings;
    typedef ::qs_gen__nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32__metal::Params Params;
    typedef InstBinding::src_index_t src_index_t;
    typedef InstBinding::dst_index_t dst_index_t;
    typedef InstBinding::in_t in_t;
    typedef InstBinding::store_t store_t;
    template <typename Qs__T, typename> struct qs__defer { typedef Qs__T type; };
#ifdef QS_HOST_ABI_CHECK
    template <typename Qs__Dummy = void>
    struct VerifyHooks {
        QS_STATIC_CONSTEXPR bool ok =
            MoeCoopStage2Det5Hint4lLoader__CheckSig<typename qs__defer<::qs_hooks::MoeCoopStage2Det5Hint4lLoader, Qs__Dummy>::type>::ok &&
            Stage2Bm32Hint4v2S16D16PolicyHook__CheckSig<typename qs__defer<::qs_hooks::Stage2Bm32Hint4v2S16D16PolicyHook, Qs__Dummy>::type>::ok &&
            MoeCoopStage2Det5Store__CheckSig<typename qs__defer<::qs_hooks::MoeCoopStage2Det5Store, Qs__Dummy>::type>::ok;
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
    static QS_DEVICE QS_FORCEINLINE qs_i8 eval_in(qs_i8 qs__in, QS_CONST_REF(Bindings) qs__b, QS_PARAM_REF(Qs__Params) qs__p, QS_CONST_REF(Coord) qs__c) {
        (void)qs__b;
        (void)qs__p;
        (void)qs__c;
        ::qs_hooks::MoeCoopStage2Det5Hint4lLoader__Ctx qs__ctx_0;
        qs__ctx_0.row_idx = qs__c.row_idx;
        qs__ctx_0.col_idx = qs__c.col_idx;
        qs__ctx_0.qs__op_act_q = qs__b.qs__op_act_q;
        qs__ctx_0.qs__op_w_dn_pack = qs__b.qs__op_w_dn_pack;
        qs__ctx_0.qs__op_ms_dn = qs__b.qs__op_ms_dn;
        qs__ctx_0.qs__op_act_s = qs__b.qs__op_act_s;
        qs__ctx_0.qs__op_ws_dn = qs__b.qs__op_ws_dn;
        qs__ctx_0.qs__op_tiles = qs__b.qs__op_tiles;
        qs__ctx_0.qs__op_tcount = qs__b.qs__op_tcount;
        qs__ctx_0.qs__op_order = qs__b.qs__op_order;
        qs__ctx_0.qs__op_scores = qs__b.qs__op_scores;
        const qs_i8 qs__v_0 = qs__defer<::qs_hooks::MoeCoopStage2Det5Hint4lLoader, Qs__Params>::type::apply(qs__in, qs__ctx_0);
        ::qs_hooks::Stage2Bm32Hint4v2S16D16PolicyHook__Ctx qs__ctx_1;
        qs__ctx_1.qs__empty = 0u;
        const qs_i8 qs__v_1 = qs__defer<::qs_hooks::Stage2Bm32Hint4v2S16D16PolicyHook, Qs__Params>::type::apply(qs__v_0, qs__ctx_1);
        return qs__v_1;
    }
    template <typename Qs__Params = Params>
    static QS_DEVICE QS_FORCEINLINE qs_i32 eval_store(qs_i32 qs__in, QS_CONST_REF(Bindings) qs__b, QS_PARAM_REF(Qs__Params) qs__p, QS_CONST_REF(Coord) qs__c) {
        (void)qs__b;
        (void)qs__p;
        (void)qs__c;
        ::qs_hooks::MoeCoopStage2Det5Store__Ctx qs__ctx_0;
        qs__ctx_0.row_idx = qs__c.row_idx;
        qs__ctx_0.col_idx = qs__c.col_idx;
        qs__ctx_0.qs__op_y = qs__b.qs__op_y;
        qs__ctx_0.qs__op_ovf_idx = qs__b.qs__op_ovf_idx;
        qs__ctx_0.qs__op_ovf_val = qs__b.qs__op_ovf_val;
        qs__ctx_0.qs__op_ovf_cnt = qs__b.qs__op_ovf_cnt;
        const qs_i32 qs__v_0 = qs__defer<::qs_hooks::MoeCoopStage2Det5Store, Qs__Params>::type::apply(qs__in, qs__ctx_0);
        return qs__v_0;
    }
    template <typename Qs__Params = Params, typename... Qs__Args>
    static QS_DEVICE QS_FORCEINLINE void call_store(QS_CONST_REF(Bindings) qs__b, QS_PARAM_REF(Qs__Params) qs__p, QS_CONST_REF(Coord) qs__c, Qs__Args... qs__args) {
        (void)qs__b;
        (void)qs__p;
        (void)qs__c;
        ::qs_hooks::MoeCoopStage2Det5Store__Ctx qs__ctx;
        qs__ctx.row_idx = qs__c.row_idx;
        qs__ctx.col_idx = qs__c.col_idx;
        qs__ctx.qs__op_y = qs__b.qs__op_y;
        qs__ctx.qs__op_ovf_idx = qs__b.qs__op_ovf_idx;
        qs__ctx.qs__op_ovf_val = qs__b.qs__op_ovf_val;
        qs__ctx.qs__op_ovf_cnt = qs__b.qs__op_ovf_cnt;
        qs__defer<::qs_hooks::MoeCoopStage2Det5Store, Qs__Params>::type::apply(qs__args..., qs__ctx);
    }
};

} // namespace qs_gen__nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32__metal

#define QS_ARGS__nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32__metal \
    QS_BUF_IN(qs_i8, qs__op_act_q, 0), \
    QS_BUF_IN(qs_u8, qs__op_w_dn_pack, 1), \
    QS_BUF_IN(qs_u8, qs__op_ms_dn, 2), \
    QS_BUF_IN(float, qs__op_act_s, 3), \
    QS_BUF_IN(float, qs__op_ws_dn, 4), \
    QS_BUF_IN(qs_u32, qs__op_tiles, 5), \
    QS_BUF_CONST(qs_u32, qs__op_tcount, 6), \
    QS_BUF_IN(qs_u32, qs__op_order, 7), \
    QS_BUF_IN(qs_bf16, qs__op_scores, 8), \
    QS_BUF_OUT(qs_i32, qs__op_y, 9), \
    QS_BUF_OUT(qs_u32, qs__op_ovf_idx, 10), \
    QS_BUF_OUT(qs_i32, qs__op_ovf_val, 11), \
    QS_BUF_OUT(qs_u32, qs__op_ovf_cnt, 12), \
    QS_PARAM(::qs_gen__nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32__metal::Params, qs__params, 13)

#ifdef QS_HOST_ABI_CHECK
namespace qs_gen__nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32__metal {
static inline void verify_row_abi(QS_ARGS__nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32__metal) {
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32__metal::Params::qs__op_total_pairs), qs_u32>::value), "total_pairs: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_act_q), const qs_i8*>::value), "act_q: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32__metal::BindingSlots::slot__act_q == 0u, "act_q: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_act_q;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_w_dn_pack), const qs_u8*>::value), "w_dn_pack: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32__metal::BindingSlots::slot__w_dn_pack == 1u, "w_dn_pack: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_w_dn_pack;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_ms_dn), const qs_u8*>::value), "ms_dn: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32__metal::BindingSlots::slot__ms_dn == 2u, "ms_dn: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_ms_dn;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_act_s), const float*>::value), "act_s: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32__metal::BindingSlots::slot__act_s == 3u, "act_s: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_act_s;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_ws_dn), const float*>::value), "ws_dn: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32__metal::BindingSlots::slot__ws_dn == 4u, "ws_dn: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_ws_dn;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_tiles), const qs_u32*>::value), "tiles: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32__metal::BindingSlots::slot__tiles == 5u, "tiles: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_tiles;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_tcount), const qs_u32*>::value), "tcount: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32__metal::BindingSlots::slot__tcount == 6u, "tcount: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_tcount;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_order), const qs_u32*>::value), "order: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32__metal::BindingSlots::slot__order == 7u, "order: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_order;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_scores), const qs_bf16*>::value), "scores: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32__metal::BindingSlots::slot__scores == 8u, "scores: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_scores;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_y), qs_i32*>::value), "y: buffer_rw must be writable");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32__metal::BindingSlots::slot__y == 9u, "y: buffer_rw slot must be dense 0..N-1");
    (void)qs__op_y;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_ovf_idx), qs_u32*>::value), "ovf_idx: buffer_rw must be writable");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32__metal::BindingSlots::slot__ovf_idx == 10u, "ovf_idx: buffer_rw slot must be dense 0..N-1");
    (void)qs__op_ovf_idx;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_ovf_val), qs_i32*>::value), "ovf_val: buffer_rw must be writable");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32__metal::BindingSlots::slot__ovf_val == 11u, "ovf_val: buffer_rw slot must be dense 0..N-1");
    (void)qs__op_ovf_val;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_ovf_cnt), qs_u32*>::value), "ovf_cnt: buffer_rw must be writable");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32__metal::BindingSlots::slot__ovf_cnt == 12u, "ovf_cnt: buffer_rw slot must be dense 0..N-1");
    (void)qs__op_ovf_cnt;
    QS_STATIC_ASSERT(::qs_gen__nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32__metal::BindingSlots::slot_params == 13u, "Params slot must equal buffer_count");
    (void)qs__params;
}
} // namespace qs_gen__nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32__metal
#endif // QS_HOST_ABI_CHECK

// SPDX-License-Identifier: Apache-2.0
// AUTO-GENERATED portable device kernel for `nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32` (backend=metal, order=.fast_lossless).

QS_KERNEL qs_fus__nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32(
    QS_ARGS__nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32__metal
    QS_METAL_MIN_ATTRS
) {
    ::qs_gen__nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32__metal::Bindings qs__b = { qs__op_act_q, qs__op_w_dn_pack, qs__op_ms_dn, qs__op_act_s, qs__op_ws_dn, qs__op_tiles, qs__op_tcount, qs__op_order, qs__op_scores, qs__op_y, qs__op_ovf_idx, qs__op_ovf_val, qs__op_ovf_cnt };
    QS_SHARED(qs_u8, qs__tg_smem, 17920u) __attribute__((aligned(16)));
    ::qs_cores::MoeCoopStage2Det5B256Core::template run<::qs_gen__nax_int8_moe_coop_stage2_det5_rc_b256_hint4v2_s16d16_bm32__metal::Binding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
}

