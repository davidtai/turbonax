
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
// Composable Apple Metal 4.0 NAX Compact Active-Tile Affine Q4-G64 MoE Prefill Core
// (`NaxBf16MoeCompactQ4G64Core`) and stateless KGDAG hooks.
//
// ONE core serving BOTH MoE prefill GEMMs via compile-time hook specialization:
//   1. `Mapped=true,  PairSwiglu=true`  (`nax_bf16_moe_compact_q4_g64_gateup_swiglu`):
//        Reads `x [M, K]` via `row_map` (zero `[TA, K]` token copy), interleaves gate+up
//        Q4-G64 weight rows (`32` gate + `32` up = `64` BN rows per TG), runs `16x32x16`
//        Metal 4.0 NAX `matmul2d` in exact `qmm_t_nax` K-order, fuses `sigtab` SwiGLU in
//        registers, and writes ONLY `[TA, I]` `act` (zero `[TA, 2*I]` intermediate!).
//   2. `Mapped=false, PairSwiglu=false` (`nax_bf16_moe_compact_q4_g64_down`):
//        Reads contiguous `act [TA, I]`, computes Q4-G64 `down [E, H, I]`, writes contiguous
//        `[TA, H]` `down_out` (zero `DET_I32` zero-fill, zero atomic scatter!).
//
// Tile geometry: `BM=64, BN=64, BK=64`, `TG=128` (4 simdgroups `2x2`), `BKP=72`,
// `SMEM = 64 * 72 * 2 = 9,216 B <= 16 KiB` (high occupancy).
// All accumulators, fragments, and row offsets stay in explicit named SSA registers
// (0 LLVM AIR stack allocas across both graphs).
//
// Grid:
//   - Gate+Up SwiGLU: `(half_n / 32, max_active_tiles, 1)`
//   - Down:           `(n_dim / 64,  max_active_tiles, 1)`
//   Threadgroups with `gid.y >= tile_count[0]` exit immediately in 1 cycle.

#ifndef QS_NAX_BF16_MOE_COMPACT_Q4G64_CORE_QKH_HPP
#define QS_NAX_BF16_MOE_COMPACT_Q4G64_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

namespace qs_hooks {

template <bool Mapped, bool PairSwiglu>
struct NaxBf16MoeCompactQ4Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR bool kMapped = Mapped;
    QS_STATIC_CONSTEXPR bool kPairSwiglu = PairSwiglu;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_x[ctx.row_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE short2 fragCoord(ushort lane) {
        const short qid = short(lane >> 2);
        const short fm = (qid & 4) | ((short(lane) >> 1) & 3);
        const short fn = ((qid & 2) | (short(lane) & 1)) * 4;
        return short2(fn, fm);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint32_t loadTileCount(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device uint32_t*>(b.qs__op_tile_count)[0];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 loadTileDesc(QS_CONST_REF(Bindings) b, uint tile_idx) {
        return reinterpret_cast<const device uint4*>(b.qs__op_tiles)[tile_idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void computeRowOffsets(
        QS_CONST_REF(Bindings) b,
        int row_start,
        int tile_rows,
        int tm,
        int K,
        short2 fc,
        thread uint64_t& off00,
        thread uint64_t& off01,
        thread uint64_t& off10,
        thread uint64_t& off11
    ) {
        const int r_max = tile_rows - 1;
        const int r00 = (tm + int(fc.y) + 0)  < r_max ? (tm + int(fc.y) + 0)  : r_max;
        const int r01 = (tm + int(fc.y) + 8)  < r_max ? (tm + int(fc.y) + 8)  : r_max;
        const int r10 = (tm + int(fc.y) + 16) < r_max ? (tm + int(fc.y) + 16) : r_max;
        const int r11 = (tm + int(fc.y) + 24) < r_max ? (tm + int(fc.y) + 24) : r_max;
        if constexpr (Mapped) {
            const device uint32_t* rmap = reinterpret_cast<const device uint32_t*>(b.qs__op_row_map);
            off00 = uint64_t(rmap[row_start + r00]) * uint64_t(K) + uint64_t(fc.x);
            off01 = uint64_t(rmap[row_start + r01]) * uint64_t(K) + uint64_t(fc.x);
            off10 = uint64_t(rmap[row_start + r10]) * uint64_t(K) + uint64_t(fc.x);
            off11 = uint64_t(rmap[row_start + r11]) * uint64_t(K) + uint64_t(fc.x);
        } else {
            off00 = uint64_t(row_start + r00) * uint64_t(K) + uint64_t(fc.x);
            off01 = uint64_t(row_start + r01) * uint64_t(K) + uint64_t(fc.x);
            off10 = uint64_t(row_start + r10) * uint64_t(K) + uint64_t(fc.x);
            off11 = uint64_t(row_start + r11) * uint64_t(K) + uint64_t(fc.x);
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadWeightTileQ4G64(
        QS_CONST_REF(Bindings) b,
        uint64_t wrow,
        int K,
        int k,
        int bj,
        threadgroup qs_native_bf16* wdst
    ) {
        // Q4-G64: 8 nibbles/uint32 -> K/8 uint32 words/row, K/64 G64 groups/row.
        // Each of 128 threads loads 4 uint32 words (16 B uint4, 32 Q4 elements) in ONE G64 group!
        const uint64_t kw_u32 = uint64_t(K >> 3);
        const uint64_t kg = uint64_t(K >> 6);
        const device uint32_t* wsrc = reinterpret_cast<const device uint32_t*>(b.qs__op_w_q)
            + wrow * kw_u32 + uint64_t(k >> 3) + uint64_t(bj >> 3);
        const uint64_t gi = wrow * kg + uint64_t(k >> 6);
        const float sc = float(reinterpret_cast<const device bfloat*>(b.qs__op_w_s)[gi]);
        const float bi = float(reinterpret_cast<const device bfloat*>(b.qs__op_w_b)[gi]);

        const uint4 wv = *reinterpret_cast<const device uint4*>(wsrc);
        threadgroup metal::vec<bfloat, 4>* dst4 = reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(wdst);

        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            const uint32_t w = wv[i];
            dst4[2 * i + 0] = metal::vec<bfloat, 4>(
                bfloat(sc * float((w >> 0)  & 0xfu) + bi),
                bfloat(sc * float((w >> 4)  & 0xfu) + bi),
                bfloat(sc * float((w >> 8)  & 0xfu) + bi),
                bfloat(sc * float((w >> 12) & 0xfu) + bi)
            );
            dst4[2 * i + 1] = metal::vec<bfloat, 4>(
                bfloat(sc * float((w >> 16) & 0xfu) + bi),
                bfloat(sc * float((w >> 20) & 0xfu) + bi),
                bfloat(sc * float((w >> 24) & 0xfu) + bi),
                bfloat(sc * float((w >> 28) & 0xfu) + bi)
            );
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 8> loadAFragPair(
        QS_CONST_REF(Bindings) b,
        uint64_t off_lo,
        uint64_t off_hi,
        int k_col
    ) {
        const device bfloat* x = reinterpret_cast<const device bfloat*>(b.qs__op_x);
        const metal::vec<bfloat, 4> q0 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(x + off_lo + uint64_t(k_col));
        const metal::vec<bfloat, 4> q1 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(x + off_hi + uint64_t(k_col));
        metal::vec<bfloat, 8> out;
        out[0] = q0[0]; out[1] = q0[1]; out[2] = q0[2]; out[3] = q0[3];
        out[4] = q1[0]; out[5] = q1[1]; out[6] = q1[2]; out[7] = q1[3];
        return out;
    }

    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 8> loadBFrag(
        const threadgroup qs_native_bf16* src,
        short2 fc
    ) {
        constexpr int BKP = 72;
        const metal::vec<bfloat, 4> q0 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(
            src + int(fc.y) * BKP + int(fc.x)
        );
        const metal::vec<bfloat, 4> q1 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(
            src + (int(fc.y) + 8) * BKP + int(fc.x)
        );
        metal::vec<bfloat, 8> out;
        out[0] = q0[0]; out[1] = q0[1]; out[2] = q0[2]; out[3] = q0[3];
        out[4] = q1[0]; out[5] = q1[1]; out[6] = q1[2]; out[7] = q1[3];
        return out;
    }

    static QS_DEVICE QS_FORCEINLINE void mma16x32x16(
        thread metal::vec<float, 8>& c0,
        thread metal::vec<float, 8>& c1,
        metal::vec<bfloat, 8> a,
        metal::vec<bfloat, 8> b0,
        metal::vec<bfloat, 8> b1
    ) {
        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
            16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
        );
        mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;
        auto ct_a = gemm_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto ct_b = gemm_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
        auto ct_c = gemm_op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(ct_a)>,
            metal::remove_addrspace_t<decltype(ct_b)>,
            float
        >();
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) ct_a[i] = a[i];
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            ct_b[i] = b0[i];
            ct_b[8 + i] = b1[i];
        }
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            ct_c[i] = c0[i];
            ct_c[8 + i] = c1[i];
        }
        gemm_op.run(ct_a, ct_b, ct_c);
        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            c0[i] = ct_c[i];
            c1[i] = ct_c[8 + i];
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat lookupSigmoid(QS_CONST_REF(Bindings) b, bfloat x) {
        if constexpr (PairSwiglu) {
            const device bfloat* sigtab = reinterpret_cast<const device bfloat*>(b.qs__op_sigtab);
            return sigtab[as_type<ushort>(x)];
        } else {
            (void)b;
            (void)x;
            return bfloat(0.0f);
        }
    }
#endif
};

template <bool PairSwiglu>
struct NaxBf16MoeCompactQ4Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool kPairSwiglu = PairSwiglu;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE void store(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y[ctx.row_idx] = qs_f32_to_bf16(v);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeVec4(
        QS_CONST_REF(Bindings) b,
        uint64_t row,
        uint64_t ld,
        uint64_t col,
        metal::vec<bfloat, 4> val
    ) {
        device bfloat* y = reinterpret_cast<device bfloat*>(b.qs__op_y);
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(y + row * ld + col) = val;
    }
#endif
};

struct NaxBf16MoeCompactQ4GateUpSwigluLoader {
    typedef NaxBf16MoeCompactQ4Loader<true, true> Impl;
    template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); }
};
struct NaxBf16MoeCompactQ4DownLoader {
    typedef NaxBf16MoeCompactQ4Loader<false, false> Impl;
    template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); }
};
struct NaxBf16MoeCompactQ4GateUpSwigluStore {
    typedef NaxBf16MoeCompactQ4Store<true> Impl;
    template <typename C> static QS_DEVICE QS_FORCEINLINE void store(float v, QS_CONST_REF(C) ctx) { Impl::store(v, ctx); }
};
struct NaxBf16MoeCompactQ4DownStore {
    typedef NaxBf16MoeCompactQ4Store<false> Impl;
    template <typename C> static QS_DEVICE QS_FORCEINLINE void store(float v, QS_CONST_REF(C) ctx) { Impl::store(v, ctx); }
};

} // namespace qs_hooks

namespace qs_cores {

template <typename StoreT>
struct qs_nax_bf16_compact_q4_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_nax_bf16_compact_q4_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

struct NaxBf16MoeCompactQ4G64Core {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Loader, typename Store, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeSwigluRow(
        QS_CONST_REF(Bindings) b,
        int row_start,
        int tm,
        int lr,
        int rows_left,
        int ldy,
        int out_col,
        metal::vec<float, 4> g4,
        metal::vec<float, 4> u4
    ) {
        if (lr >= rows_left) return;
        const bfloat g0 = bfloat(g4[0]);
        const bfloat g1 = bfloat(g4[1]);
        const bfloat g2 = bfloat(g4[2]);
        const bfloat g3 = bfloat(g4[3]);
        const bfloat a0 = bfloat(g0 * Loader::lookupSigmoid(b, g0));
        const bfloat a1 = bfloat(g1 * Loader::lookupSigmoid(b, g1));
        const bfloat a2 = bfloat(g2 * Loader::lookupSigmoid(b, g2));
        const bfloat a3 = bfloat(g3 * Loader::lookupSigmoid(b, g3));
        const metal::vec<bfloat, 4> out(
            bfloat(a0 * bfloat(u4[0])),
            bfloat(a1 * bfloat(u4[1])),
            bfloat(a2 * bfloat(u4[2])),
            bfloat(a3 * bfloat(u4[3]))
        );
        Store::storeVec4(b, uint64_t(row_start + tm + lr), uint64_t(ldy), uint64_t(out_col), out);
    }

    template <typename Store, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeDownRow(
        QS_CONST_REF(Bindings) b,
        int row_start,
        int tm,
        int lr,
        int rows_left,
        int ldy,
        int out_col0,
        metal::vec<float, 4> v0,
        metal::vec<float, 4> v1
    ) {
        if (lr >= rows_left) return;
        const uint64_t r = uint64_t(row_start + tm + lr);
        Store::storeVec4(b, r, uint64_t(ldy), uint64_t(out_col0),      metal::vec<bfloat, 4>(bfloat(v0[0]), bfloat(v0[1]), bfloat(v0[2]), bfloat(v0[3])));
        Store::storeVec4(b, r, uint64_t(ldy), uint64_t(out_col0 + 16), metal::vec<bfloat, 4>(bfloat(v1[0]), bfloat(v1[1]), bfloat(v1[2]), bfloat(v1[3])));
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) params,
        QS_SHARED_PTR(qs_native_bf16) ws
        QS_METAL_MIN_TIDX_ATTRS
    ) {
        typedef typename Binding::in_t::Impl Loader;
        typedef typename qs_nax_bf16_compact_q4_unwrap_store<typename Binding::store_t>::type::Impl Store;

        constexpr int BKP = 72; // 64 + 16 / sizeof(bfloat)

        const uint tile_idx = QS_BLOCK_IDX_Y();
        if (tile_idx >= Loader::loadTileCount(b)) return;

        const uint4 desc = Loader::loadTileDesc(b, tile_idx);
        const int row_start = int(desc.x);
        const uint32_t expert = desc.y;
        const int tile_rows = int(desc.z);
        if (tile_rows <= 0) return;

        const int N = int(params.qs__op_n_dim);
        const int K = int(params.qs__op_k_dim);
        const uint t = QS_THREAD_IDX_FLAT();
        const uint sg = QS_HW_WARP_ID();
        const ushort lane = ushort(QS_HW_LANE_ID());

        const int bi = int(t) >> 1;          // 0..63
        const int bj = (int(t) & 1) * 32;    // 0 or 32
        threadgroup qs_native_bf16* wdst = ws + bi * BKP + bj;

        const int half_n = N >> 1;
        uint64_t wrow;
        int out_col_base;
        int ldy;
        if constexpr (Loader::kPairSwiglu) {
            // Fused [E, 2*half_n, K] gate_up bank: gate rows 0..half_n-1, up rows half_n..2*half_n-1.
            // Interleave 16-row blocks so each simdgroup holds (gate, up) in (c0, c1)!
            const int w_col = int(QS_BLOCK_IDX_X()) * 32;
            const int w_off = ((bi >> 5) << 4) + (bi & 15);
            const bool use_up = ((bi >> 4) & 1) != 0;
            wrow = uint64_t(expert) * uint64_t(N) + uint64_t(w_col + w_off + (use_up ? half_n : 0));
            out_col_base = w_col + 16 * int(sg & 1u);
            ldy = half_n;
        } else {
            const int y_col = int(QS_BLOCK_IDX_X()) * 64;
            wrow = uint64_t(expert) * uint64_t(N) + uint64_t(y_col + bi);
            out_col_base = y_col + 32 * int(sg & 1u);
            ldy = N;
        }

        const int tm = 32 * int(sg >> 1);    // 0 or 32
        const int tn = 32 * int(sg & 1u);    // 0 or 32
        const short2 fc = Loader::fragCoord(lane);
        const int rows_left = tile_rows - tm;
        const bool sg_active = rows_left > 0;

        uint64_t off00 = 0u, off01 = 0u, off10 = 0u, off11 = 0u;
        if (sg_active) {
            Loader::computeRowOffsets(b, row_start, tile_rows, tm, K, fc, off00, off01, off10, off11);
        }

        metal::vec<float, 8> c00 = metal::vec<float, 8>(0.0f);
        metal::vec<float, 8> c01 = metal::vec<float, 8>(0.0f);
        metal::vec<float, 8> c10 = metal::vec<float, 8>(0.0f);
        metal::vec<float, 8> c11 = metal::vec<float, 8>(0.0f);

        const threadgroup qs_native_bf16* wt = ws + tn * BKP;

        for (int k = 0; k < K; k += 64) {
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            Loader::loadWeightTileQ4G64(b, wrow, K, k, bj, wdst);
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            if (sg_active) {
                #pragma clang loop unroll(disable)
                for (short kk1 = 0; kk1 < 64; kk1 += 32) {
                    const metal::vec<bfloat, 8> a00 = Loader::loadAFragPair(b, off00, off01, k + int(kk1) + 0);
                    const metal::vec<bfloat, 8> a01 = Loader::loadAFragPair(b, off00, off01, k + int(kk1) + 16);
                    const metal::vec<bfloat, 8> a10 = Loader::loadAFragPair(b, off10, off11, k + int(kk1) + 0);
                    const metal::vec<bfloat, 8> a11 = Loader::loadAFragPair(b, off10, off11, k + int(kk1) + 16);

                    const metal::vec<bfloat, 8> b00 = Loader::loadBFrag(wt + 0  * BKP + int(kk1) + 0,  fc);
                    const metal::vec<bfloat, 8> b01 = Loader::loadBFrag(wt + 0  * BKP + int(kk1) + 16, fc);
                    const metal::vec<bfloat, 8> b10 = Loader::loadBFrag(wt + 16 * BKP + int(kk1) + 0,  fc);
                    const metal::vec<bfloat, 8> b11 = Loader::loadBFrag(wt + 16 * BKP + int(kk1) + 16, fc);

                    Loader::mma16x32x16(c00, c01, a00, b00, b10);
                    Loader::mma16x32x16(c00, c01, a01, b01, b11);
                    Loader::mma16x32x16(c10, c11, a10, b00, b10);
                    Loader::mma16x32x16(c10, c11, a11, b01, b11);
                }
            }
        }

        if (!sg_active) return;

        const metal::vec<float, 4> c00_lo(c00[0], c00[1], c00[2], c00[3]);
        const metal::vec<float, 4> c00_hi(c00[4], c00[5], c00[6], c00[7]);
        const metal::vec<float, 4> c01_lo(c01[0], c01[1], c01[2], c01[3]);
        const metal::vec<float, 4> c01_hi(c01[4], c01[5], c01[6], c01[7]);
        const metal::vec<float, 4> c10_lo(c10[0], c10[1], c10[2], c10[3]);
        const metal::vec<float, 4> c10_hi(c10[4], c10[5], c10[6], c10[7]);
        const metal::vec<float, 4> c11_lo(c11[0], c11[1], c11[2], c11[3]);
        const metal::vec<float, 4> c11_hi(c11[4], c11[5], c11[6], c11[7]);

        const int lr00 = 0 + int(fc.y);
        const int lr01 = 8 + int(fc.y);
        const int lr10 = 16 + int(fc.y);
        const int lr11 = 24 + int(fc.y);
        const int out_col = out_col_base + int(fc.x);

        if constexpr (Loader::kPairSwiglu) {
            storeSwigluRow<Loader, Store>(b, row_start, tm, lr00, rows_left, ldy, out_col, c00_lo, c01_lo);
            storeSwigluRow<Loader, Store>(b, row_start, tm, lr01, rows_left, ldy, out_col, c00_hi, c01_hi);
            storeSwigluRow<Loader, Store>(b, row_start, tm, lr10, rows_left, ldy, out_col, c10_lo, c11_lo);
            storeSwigluRow<Loader, Store>(b, row_start, tm, lr11, rows_left, ldy, out_col, c10_hi, c11_hi);
        } else {
            storeDownRow<Store>(b, row_start, tm, lr00, rows_left, ldy, out_col, c00_lo, c01_lo);
            storeDownRow<Store>(b, row_start, tm, lr01, rows_left, ldy, out_col, c00_hi, c01_hi);
            storeDownRow<Store>(b, row_start, tm, lr10, rows_left, ldy, out_col, c10_lo, c11_lo);
            storeDownRow<Store>(b, row_start, tm, lr11, rows_left, ldy, out_col, c10_hi, c11_hi);
        }
    }
#endif
};

} // namespace qs_cores

#endif // QS_NAX_BF16_MOE_COMPACT_Q4G64_CORE_QKH_HPP


// SPDX-License-Identifier: Apache-2.0
// AUTO-GENERATED by quickgroup-fusion from Zig comptime KernelNode graph `nax_bf16_moe_compact_q4_g64_gateup_swiglu` (backend=metal).
// MathOrder selector: .fast_lossless (no precision or bit-exact claim).

namespace qs_hooks {
struct NaxBf16MoeCompactQ4GateUpSwigluLoader;
#ifndef QS_NODE_CTX__NaxBf16MoeCompactQ4GateUpSwigluLoader__DEFINED
#define QS_NODE_CTX__NaxBf16MoeCompactQ4GateUpSwigluLoader__DEFINED
struct NaxBf16MoeCompactQ4GateUpSwigluLoader__Ctx {
    qs_u32 row_idx;
    qs_u32 col_idx;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_x;
    QS_GLOBAL_CONST_PTR(qs_u32) qs__op_w_q;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_w_s;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_w_b;
    QS_GLOBAL_CONST_PTR(qs_u32) qs__op_tiles;
    QS_GLOBAL_CONST_PTR(qs_u32) qs__op_tile_count;
    QS_GLOBAL_CONST_PTR(qs_u32) qs__op_row_map;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_sigtab;
};
#endif
} // namespace qs_hooks
namespace qs_hooks {
struct NaxBf16MoeCompactQ4GateUpSwigluStore;
#ifndef QS_NODE_CTX__NaxBf16MoeCompactQ4GateUpSwigluStore__DEFINED
#define QS_NODE_CTX__NaxBf16MoeCompactQ4GateUpSwigluStore__DEFINED
struct NaxBf16MoeCompactQ4GateUpSwigluStore__Ctx {
    qs_u32 row_idx;
    qs_u32 col_idx;
    QS_GLOBAL_PTR(qs_bf16) qs__op_y;
};
#endif
} // namespace qs_hooks

namespace qs_gen__nax_bf16_moe_compact_q4_g64_gateup_swiglu__metal {

struct Params {
    qs_u32 qs__op_n_dim;
    qs_u32 qs__op_k_dim;
};
QS_STATIC_ASSERT(sizeof(Params) == 8u, "Params size mismatch vs Zig HostParams");
QS_STATIC_ASSERT(alignof(Params) == 4u, "Params align mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_n_dim) == 0u, "Params.n_dim offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_k_dim) == 4u, "Params.k_dim offset mismatch vs Zig HostParams");

struct BindingSlots {
    QS_STATIC_CONSTEXPR qs_u32 slot__x = 0u;
    QS_STATIC_CONSTEXPR qs_u32 slot__w_q = 1u;
    QS_STATIC_CONSTEXPR qs_u32 slot__w_s = 2u;
    QS_STATIC_CONSTEXPR qs_u32 slot__w_b = 3u;
    QS_STATIC_CONSTEXPR qs_u32 slot__tiles = 4u;
    QS_STATIC_CONSTEXPR qs_u32 slot__tile_count = 5u;
    QS_STATIC_CONSTEXPR qs_u32 slot__row_map = 6u;
    QS_STATIC_CONSTEXPR qs_u32 slot__sigtab = 7u;
    QS_STATIC_CONSTEXPR qs_u32 slot__y = 8u;
    QS_STATIC_CONSTEXPR qs_u32 slot_params = 9u;
    QS_STATIC_CONSTEXPR qs_u32 buffer_count = 9u;
};

struct Bindings {
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_x;
    QS_GLOBAL_CONST_PTR(qs_u32) qs__op_w_q;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_w_s;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_w_b;
    QS_GLOBAL_CONST_PTR(qs_u32) qs__op_tiles;
    QS_GLOBAL_CONST_PTR(qs_u32) qs__op_tile_count;
    QS_GLOBAL_CONST_PTR(qs_u32) qs__op_row_map;
    QS_GLOBAL_CONST_PTR(qs_bf16) qs__op_sigtab;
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
// Node: nax_bf16_moe_compact_q4_g64_gateup_swiglu_loader (granularity=.row_segment)
template <typename Qs__HookT>
struct NaxBf16MoeCompactQ4GateUpSwigluLoader__CheckSig {
    typedef float (*qs__expected_fn_t)(const ::qs_hooks::NaxBf16MoeCompactQ4GateUpSwigluLoader__Ctx&);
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
    QS_STATIC_ASSERT(qs__complete, "nax_bf16_moe_compact_q4_g64_gateup_swiglu_loader: non-element HookT must be a complete type");
    QS_STATIC_ASSERT(!qs__has_apply || qs__sig_ok, "nax_bf16_moe_compact_q4_g64_gateup_swiglu_loader: non-element HookT::apply signature mismatch vs matched TypePair");
    QS_STATIC_CONSTEXPR bool ok = qs__complete && (!qs__has_apply || qs__sig_ok);
};

// Node: nax_bf16_moe_compact_q4_g64_gateup_swiglu_store (granularity=.row_segment)
template <typename Qs__HookT>
struct NaxBf16MoeCompactQ4GateUpSwigluStore__CheckSig {
    typedef qs_bf16 (*qs__expected_fn_t)(float, const ::qs_hooks::NaxBf16MoeCompactQ4GateUpSwigluStore__Ctx&);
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
    QS_STATIC_ASSERT(qs__complete, "nax_bf16_moe_compact_q4_g64_gateup_swiglu_store: non-element HookT must be a complete type");
    QS_STATIC_ASSERT(!qs__has_apply || qs__sig_ok, "nax_bf16_moe_compact_q4_g64_gateup_swiglu_store: non-element HookT::apply signature mismatch vs matched TypePair");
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
    ::qs_hooks::NaxBf16MoeCompactQ4GateUpSwigluLoader,
    ::qs_hooks::NaxBf16MoeCompactQ4GateUpSwigluStore
> InstBinding;

struct Binding {
    typedef ::qs_gen__nax_bf16_moe_compact_q4_g64_gateup_swiglu__metal::Coord Coord;
    typedef ::qs_gen__nax_bf16_moe_compact_q4_g64_gateup_swiglu__metal::Bindings Bindings;
    typedef ::qs_gen__nax_bf16_moe_compact_q4_g64_gateup_swiglu__metal::Params Params;
    typedef InstBinding::src_index_t src_index_t;
    typedef InstBinding::dst_index_t dst_index_t;
    typedef InstBinding::in_t in_t;
    typedef InstBinding::store_t store_t;
    template <typename Qs__T, typename> struct qs__defer { typedef Qs__T type; };
#ifdef QS_HOST_ABI_CHECK
    template <typename Qs__Dummy = void>
    struct VerifyHooks {
        QS_STATIC_CONSTEXPR bool ok =
            NaxBf16MoeCompactQ4GateUpSwigluLoader__CheckSig<typename qs__defer<::qs_hooks::NaxBf16MoeCompactQ4GateUpSwigluLoader, Qs__Dummy>::type>::ok &&
            NaxBf16MoeCompactQ4GateUpSwigluStore__CheckSig<typename qs__defer<::qs_hooks::NaxBf16MoeCompactQ4GateUpSwigluStore, Qs__Dummy>::type>::ok;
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
    static QS_DEVICE QS_FORCEINLINE float eval_in(QS_CONST_REF(Bindings) qs__b, QS_PARAM_REF(Qs__Params) qs__p, QS_CONST_REF(Coord) qs__c) {
        (void)qs__b;
        (void)qs__p;
        (void)qs__c;
        ::qs_hooks::NaxBf16MoeCompactQ4GateUpSwigluLoader__Ctx qs__ctx_0;
        qs__ctx_0.row_idx = qs__c.row_idx;
        qs__ctx_0.col_idx = qs__c.col_idx;
        qs__ctx_0.qs__op_x = qs__b.qs__op_x;
        qs__ctx_0.qs__op_w_q = qs__b.qs__op_w_q;
        qs__ctx_0.qs__op_w_s = qs__b.qs__op_w_s;
        qs__ctx_0.qs__op_w_b = qs__b.qs__op_w_b;
        qs__ctx_0.qs__op_tiles = qs__b.qs__op_tiles;
        qs__ctx_0.qs__op_tile_count = qs__b.qs__op_tile_count;
        qs__ctx_0.qs__op_row_map = qs__b.qs__op_row_map;
        qs__ctx_0.qs__op_sigtab = qs__b.qs__op_sigtab;
        const float qs__v_0 = qs__defer<::qs_hooks::NaxBf16MoeCompactQ4GateUpSwigluLoader, Qs__Params>::type::apply(qs__ctx_0);
        return qs__v_0;
    }
    template <typename Qs__Params = Params>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 eval_store(float qs__in, QS_CONST_REF(Bindings) qs__b, QS_PARAM_REF(Qs__Params) qs__p, QS_CONST_REF(Coord) qs__c) {
        (void)qs__b;
        (void)qs__p;
        (void)qs__c;
        ::qs_hooks::NaxBf16MoeCompactQ4GateUpSwigluStore__Ctx qs__ctx_0;
        qs__ctx_0.row_idx = qs__c.row_idx;
        qs__ctx_0.col_idx = qs__c.col_idx;
        qs__ctx_0.qs__op_y = qs__b.qs__op_y;
        const qs_bf16 qs__v_0 = qs__defer<::qs_hooks::NaxBf16MoeCompactQ4GateUpSwigluStore, Qs__Params>::type::apply(qs__in, qs__ctx_0);
        return qs__v_0;
    }
    template <typename Qs__Params = Params, typename... Qs__Args>
    static QS_DEVICE QS_FORCEINLINE void call_store(QS_CONST_REF(Bindings) qs__b, QS_PARAM_REF(Qs__Params) qs__p, QS_CONST_REF(Coord) qs__c, Qs__Args... qs__args) {
        (void)qs__b;
        (void)qs__p;
        (void)qs__c;
        ::qs_hooks::NaxBf16MoeCompactQ4GateUpSwigluStore__Ctx qs__ctx;
        qs__ctx.row_idx = qs__c.row_idx;
        qs__ctx.col_idx = qs__c.col_idx;
        qs__ctx.qs__op_y = qs__b.qs__op_y;
        qs__defer<::qs_hooks::NaxBf16MoeCompactQ4GateUpSwigluStore, Qs__Params>::type::apply(qs__args..., qs__ctx);
    }
};

} // namespace qs_gen__nax_bf16_moe_compact_q4_g64_gateup_swiglu__metal

#define QS_ARGS__nax_bf16_moe_compact_q4_g64_gateup_swiglu__metal \
    QS_BUF_IN(qs_bf16, qs__op_x, 0), \
    QS_BUF_IN(qs_u32, qs__op_w_q, 1), \
    QS_BUF_IN(qs_bf16, qs__op_w_s, 2), \
    QS_BUF_IN(qs_bf16, qs__op_w_b, 3), \
    QS_BUF_IN(qs_u32, qs__op_tiles, 4), \
    QS_BUF_IN(qs_u32, qs__op_tile_count, 5), \
    QS_BUF_IN(qs_u32, qs__op_row_map, 6), \
    QS_BUF_IN(qs_bf16, qs__op_sigtab, 7), \
    QS_BUF_OUT(qs_bf16, qs__op_y, 8), \
    QS_PARAM(::qs_gen__nax_bf16_moe_compact_q4_g64_gateup_swiglu__metal::Params, qs__params, 9)

#ifdef QS_HOST_ABI_CHECK
namespace qs_gen__nax_bf16_moe_compact_q4_g64_gateup_swiglu__metal {
static inline void verify_row_abi(QS_ARGS__nax_bf16_moe_compact_q4_g64_gateup_swiglu__metal) {
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__nax_bf16_moe_compact_q4_g64_gateup_swiglu__metal::Params::qs__op_n_dim), qs_u32>::value), "n_dim: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__nax_bf16_moe_compact_q4_g64_gateup_swiglu__metal::Params::qs__op_k_dim), qs_u32>::value), "k_dim: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_x), const qs_bf16*>::value), "x: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_bf16_moe_compact_q4_g64_gateup_swiglu__metal::BindingSlots::slot__x == 0u, "x: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_x;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_w_q), const qs_u32*>::value), "w_q: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_bf16_moe_compact_q4_g64_gateup_swiglu__metal::BindingSlots::slot__w_q == 1u, "w_q: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_w_q;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_w_s), const qs_bf16*>::value), "w_s: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_bf16_moe_compact_q4_g64_gateup_swiglu__metal::BindingSlots::slot__w_s == 2u, "w_s: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_w_s;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_w_b), const qs_bf16*>::value), "w_b: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_bf16_moe_compact_q4_g64_gateup_swiglu__metal::BindingSlots::slot__w_b == 3u, "w_b: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_w_b;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_tiles), const qs_u32*>::value), "tiles: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_bf16_moe_compact_q4_g64_gateup_swiglu__metal::BindingSlots::slot__tiles == 4u, "tiles: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_tiles;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_tile_count), const qs_u32*>::value), "tile_count: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_bf16_moe_compact_q4_g64_gateup_swiglu__metal::BindingSlots::slot__tile_count == 5u, "tile_count: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_tile_count;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_row_map), const qs_u32*>::value), "row_map: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_bf16_moe_compact_q4_g64_gateup_swiglu__metal::BindingSlots::slot__row_map == 6u, "row_map: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_row_map;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_sigtab), const qs_bf16*>::value), "sigtab: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_bf16_moe_compact_q4_g64_gateup_swiglu__metal::BindingSlots::slot__sigtab == 7u, "sigtab: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_sigtab;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_y), qs_bf16*>::value), "y: buffer_wo must be writable");
    QS_STATIC_ASSERT(::qs_gen__nax_bf16_moe_compact_q4_g64_gateup_swiglu__metal::BindingSlots::slot__y == 8u, "y: buffer_wo slot must be dense 0..N-1");
    (void)qs__op_y;
    QS_STATIC_ASSERT(::qs_gen__nax_bf16_moe_compact_q4_g64_gateup_swiglu__metal::BindingSlots::slot_params == 9u, "Params slot must equal buffer_count");
    (void)qs__params;
}
} // namespace qs_gen__nax_bf16_moe_compact_q4_g64_gateup_swiglu__metal
#endif // QS_HOST_ABI_CHECK

// SPDX-License-Identifier: Apache-2.0
// AUTO-GENERATED portable device kernel for `nax_bf16_moe_compact_q4_g64_gateup_swiglu` (backend=metal, order=.fast_lossless).

QS_KERNEL qs_fus__nax_bf16_moe_compact_q4_g64_gateup_swiglu(
    QS_ARGS__nax_bf16_moe_compact_q4_g64_gateup_swiglu__metal
    QS_METAL_MIN_TIDX_ATTRS
) {
    ::qs_gen__nax_bf16_moe_compact_q4_g64_gateup_swiglu__metal::Bindings qs__b = { qs__op_x, qs__op_w_q, qs__op_w_s, qs__op_w_b, qs__op_tiles, qs__op_tile_count, qs__op_row_map, qs__op_sigtab, qs__op_y };
    QS_SHARED(qs_native_bf16, qs__tg_ws, 4608u) __attribute__((aligned(16)));
    ::qs_cores::NaxBf16MoeCompactQ4G64Core::template run<::qs_gen__nax_bf16_moe_compact_q4_g64_gateup_swiglu__metal::Binding>(qs__b, qs__params, qs__tg_ws QS_METAL_MIN_TIDX_PASS_ATTRS);
}

