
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
// Extended DeepSeek Q2-G64 LM-head loaders and single-owner SIMT implementation (`groups/nax_int8/`):
//   - 9x `Q2G64GemvTop32Core` extended SIMT GEMV (`bm1..bm8` single-chunk + `wide` `TM=8` for `M>8`,
//     all `nolse`), sharing `tnx_q2_decode16`, `tnx_q2_dot32_dev`, `tnx_q2_x_sum64_row`, and
//     `tnx_q2_bitonic_merge`, with compile-time `BM` + `#pragma clang loop unroll(full)` so AGX
//     promotes `[BM x float]` accumulators into registers.
//   - 1x `Q2Top32RerankBlkCore` extended `f16` greedy top-32 rerank (`greedy_k32`, 2304 B SMEM).
//
// All extended kernels preserve `#131` non-finite propagation: any NaN/Inf score on a row produces
// Pass-1 `NAN`/`VOCAB` and Pass-2 `top_ids = VOCAB`.
// Function constants (`tnx_fc_lmh_*`, `tnx_fc_n8g_*`) live exclusively here and in
// `nax_int8_f5b_common.qkh.hpp`, leaving all 9 served Q2 LM-head shaders byte-identical.

#ifndef QS_NAX_INT8_F5B_Q2_EXT_QKH_HPP
#define QS_NAX_INT8_F5B_Q2_EXT_QKH_HPP

// SPDX-License-Identifier: Apache-2.0
// Shared Metal 4.0 function constants (`217..226`), single-owner Q2 decode, and `#131`-compliant
// finite predicates for Package E F5b (`groups/nax_int8/` DeepSeek Q2-G64 LM Head: STEP 15 & STEP 17).
//
// Disjoint from `quant` (`0..5`), `dense_int8` (`100..111`), `nax_int8_moe_core` (`200..204`),
// and `nax_int8_f5a_common` (`205..216`).

#ifndef QS_NAX_INT8_F5B_COMMON_QKH_HPP
#define QS_NAX_INT8_F5B_COMMON_QKH_HPP

// SPDX-License-Identifier: Apache-2.0
// Shared F5a function constants (`205..216`), single-owner HINT8 16-element vector load/dot helper,
// shared accumulator banks (`qs_gemv_ssa_bank`, `qs_gemv_static_arr_bank`, `qs_gemv_arr_view`),
// and caller-backed store hooks (`H8GemvExtStoreBf16`, `H8GemvExtStoreF32`) for `groups/nax_int8/`.
// Disjoint from `quant` FCs (`0..5`), `dense_int8` FCs (`100..111`), and `nax_int8_moe_core` FCs (`200..204`).

#ifndef QS_NAX_INT8_F5A_COMMON_QKH_HPP
#define QS_NAX_INT8_F5A_COMMON_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>

constant uint tnx_fc_n8g_n [[function_constant(205)]];
constant uint tnx_fc_n8g_k [[function_constant(206)]];
constant uint tnx_fc_n8g_m [[function_constant(207)]];
constant uint tnx_fc_n8g_bblk [[function_constant(208)]];
constant uint tnx_fc_n8g_row [[function_constant(209)]];
constant uint tnx_fc_n8g_nsg [[function_constant(210)]];
constant uint tnx_fc_n8g_fast [[function_constant(211)]];
constant uint tnx_fc_n8g_n0 [[function_constant(212)]];
constant uint tnx_fc_n8g_n01 [[function_constant(213)]];
constant uint tnx_fc_n8g_invb [[function_constant(214)]];
constant uint tnx_fc_n8g_stage_x [[function_constant(215)]];
constant uint tnx_fc_n8g_sum64 [[function_constant(216)]];
#endif

namespace qs_hooks {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Single-owner HINT8 16-element vector load helper shared across `NaxInt8GemvCore` and LM-head cores.
template <typename XT>
static QS_DEVICE QS_FORCEINLINE void tnx_h8_load_x16(
    const device XT* ptr,
    thread float4& x0,
    thread float4& x1,
    thread float4& x2,
    thread float4& x3
) {
    if constexpr (sizeof(XT) == 2) {
        const device uint4* xu = reinterpret_cast<const device uint4*>(ptr);
        const uint4 u0 = xu[0];
        const uint4 u1 = xu[1];
        x0 = float4(as_type<metal::vec<XT, 4>>(u0.xy));
        x1 = float4(as_type<metal::vec<XT, 4>>(u0.zw));
        x2 = float4(as_type<metal::vec<XT, 4>>(u1.xy));
        x3 = float4(as_type<metal::vec<XT, 4>>(u1.zw));
    } else {
        const device metal::vec<XT, 4>* xf = reinterpret_cast<const device metal::vec<XT, 4>*>(ptr);
        x0 = float4(xf[0]);
        x1 = float4(xf[1]);
        x2 = float4(xf[2]);
        x3 = float4(xf[3]);
    }
}

template <typename XT>
static QS_DEVICE QS_FORCEINLINE float tnx_h8_dot_x16_w4(const device XT* ptr, uint4 w4) {
    float4 x0, x1, x2, x3;
    tnx_h8_load_x16<XT>(ptr, x0, x1, x2, x3);
    const float4 w0 = float4(as_type<char4>(w4.x));
    const float4 w1 = float4(as_type<char4>(w4.y));
    const float4 w2 = float4(as_type<char4>(w4.z));
    const float4 w3 = float4(as_type<char4>(w4.w));
    return metal::dot(x0, w0) + metal::dot(x1, w1) + metal::dot(x2, w2) + metal::dot(x3, w3);
}
#endif

struct H8GemvExtStoreBf16 {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    typedef bfloat OutT;
#endif
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 o = qs_f32_to_bf16_rne(v);
        ctx.qs__op_y[ctx.col_idx] = o;
        return o;
    }
};

struct H8GemvExtStoreF32 {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    typedef float OutT;
#endif
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y[ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Zero-alloca scalar SSA accumulator bank for `kMaxM == 1` and STEP 11 (`M in 1..4`).
template <int kMaxM>
struct qs_gemv_ssa_bank {
    float v0, v1, v2, v3, v4, v5;
    QS_DEVICE QS_FORCEINLINE void zero(int) thread {
        v0 = 0.0f;
        if constexpr (kMaxM >= 2) v1 = 0.0f;
        if constexpr (kMaxM >= 3) v2 = 0.0f;
        if constexpr (kMaxM >= 4) v3 = 0.0f;
        if constexpr (kMaxM >= 5) v4 = 0.0f;
        if constexpr (kMaxM >= 6) v5 = 0.0f;
    }
    template <typename Fn>
    QS_DEVICE QS_FORCEINLINE void for_each(int M, Fn fn) thread {
        fn(0, &v0);
        if constexpr (kMaxM >= 2) { if (M > 1) fn(1, &v1); }
        if constexpr (kMaxM >= 3) { if (M > 2) fn(2, &v2); }
        if constexpr (kMaxM >= 4) { if (M > 3) fn(3, &v3); }
        if constexpr (kMaxM >= 5) { if (M > 4) fn(4, &v4); }
        if constexpr (kMaxM >= 6) { if (M > 5) fn(5, &v5); }
    }
};

/// Non-owning dynamic-M view over a caller-owned `float buf[kMaxM]` so multi-branch FC dispatch
/// shares one `[kMaxM x float]` alloca across `B_BLK in {64, 128, 256}` branches.
template <int kMaxM>
struct qs_gemv_arr_view {
    thread float* arr;
    QS_DEVICE QS_FORCEINLINE void zero(int M) {
        for (int m = 0; m < M; ++m) arr[m] = 0.0f;
    }
    template <typename Fn>
    QS_DEVICE QS_FORCEINLINE void for_each(int M, Fn fn) {
        for (int m = 0; m < M; ++m) fn(m, &arr[m]);
    }
};
#endif

} // namespace qs_cores

#endif // QS_NAX_INT8_F5A_COMMON_QKH_HPP



#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>

constant uint tnx_fc_lmh_vocab       [[function_constant(217)]];
constant uint tnx_fc_lmh_num_tgs     [[function_constant(218)]];
constant uint tnx_fc_lmh_has_mask    [[function_constant(220)]];
constant uint tnx_fc_lmh_out_dt      [[function_constant(221)]]; // 0=bf16, 1=f16, 2=f32
constant uint tnx_fc_lmh_topk_p1     [[function_constant(223)]];
constant uint tnx_fc_lmh_topk1       [[function_constant(224)]];
constant uint tnx_fc_lmh_has_softcap [[function_constant(226)]]; // 0=none (eliminates tanh), 1=softcap
#endif

namespace qs_hooks {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
static QS_DEVICE QS_FORCEINLINE int tnx_lmh_imin(int a, int b) { return (a < b) ? a : b; }
static QS_DEVICE QS_FORCEINLINE bool tnx_lmh_isfinite(float x) {
    return (as_type<uint>(x) & 0x7f800000u) != 0x7f800000u;
}

/// Single-owner 16-weight 2-bit unpack into 4 `half4` vectors (used by STEP 15 SIMT GEMV).
static QS_DEVICE QS_FORCEINLINE void tnx_q2_decode16(
    uint uv,
    thread half4& h0,
    thread half4& h1,
    thread half4& h2,
    thread half4& h3
) {
    using namespace metal;
    const ushort4 q2_mask_h = ushort4(0x6400u);
    const half4 q2_bias_h = half4(1024.0h);
    const ushort4 a0 = ushort4(uv, uv >> 2, uv >> 4, uv >> 6) & ushort4(3u);
    const ushort4 a1 = ushort4(uv >> 8, uv >> 10, uv >> 12, uv >> 14) & ushort4(3u);
    const ushort4 a2 = ushort4(uv >> 16, uv >> 18, uv >> 20, uv >> 22) & ushort4(3u);
    const ushort4 a3 = ushort4(uv >> 24, uv >> 26, uv >> 28, uv >> 30) & ushort4(3u);
    h0 = as_type<half4>(a0 | q2_mask_h) - q2_bias_h;
    h1 = as_type<half4>(a1 | q2_mask_h) - q2_bias_h;
    h2 = as_type<half4>(a2 | q2_mask_h) - q2_bias_h;
    h3 = as_type<half4>(a3 | q2_mask_h) - q2_bias_h;
}

/// Exact v1 LM-head dtype rounding + FC-gated FP32 logit softcapping (`out_dt_code`: 0=bf16, 1=f16, 2=f32).
/// When `has_softcap == false` (FC 226 == 0), `metal::precise::tanh` is dead-code-eliminated.
static QS_DEVICE QS_FORCEINLINE float tnx_lmh_round_cap(
    float raw_acc,
    uint out_dt_code,
    bool has_softcap,
    uint cap_bits,
    uint inv_cap_bits
) {
    float v;
    if (out_dt_code == 0u) v = float(bfloat(raw_acc));
    else if (out_dt_code == 1u) v = float(half(raw_acc));
    else v = raw_acc;
    if (has_softcap) {
        const float cap = as_type<float>(cap_bits);
        const float inv_cap = as_type<float>(inv_cap_bits);
        return cap * metal::precise::tanh(v * inv_cap);
    }
    return v;
}
#endif

} // namespace qs_hooks

#endif // QS_NAX_INT8_F5B_COMMON_QKH_HPP



namespace qs_hooks {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Single-owner per-64-group x_rot row sum into TG SRAM (`x_sum64_row[0..ng64-1]`).
static QS_DEVICE QS_FORCEINLINE void tnx_q2_x_sum64_row(
    const device half* x_row,
    int K,
    int ng64,
    uint tid,
    threadgroup float* dst_row
) {
    using namespace metal;
    const int k_base = int(tid) * 8;
    const int g64 = int(tid >> 3);
    const int sub = int(tid & 7u);
    float s8 = 0.0f;
    if (k_base < K) {
        const device half4* xr = reinterpret_cast<const device half4*>(x_row + size_t(k_base));
        const half4 x0 = xr[0], x1 = xr[1];
        s8 = (float(x0.x) + float(x0.y) + float(x0.z) + float(x0.w))
           + (float(x1.x) + float(x1.y) + float(x1.z) + float(x1.w));
    }
    s8 += simd_shuffle_xor(s8, ushort(1));
    s8 += simd_shuffle_xor(s8, ushort(2));
    s8 += simd_shuffle_xor(s8, ushort(4));
    if (sub == 0 && g64 < ng64) dst_row[g64] = s8;
}

/// Single-owner 32-element half4 dot product (+ optional x-sum) for SIMT Q2-G64 GEMV & WideGemv.
static QS_DEVICE QS_FORCEINLINE float tnx_q2_dot32_dev(
    const device half4* xp,
    half4 h0, half4 h1, half4 h2, half4 h3,
    half4 h4, half4 h5, half4 h6, half4 h7,
    bool want_sum,
    thread float& sum_out
) {
    using namespace metal;
    const half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    const half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
    half4 ha = h0 * x0;
    ha = fma(h1, x1, ha); ha = fma(h2, x2, ha); ha = fma(h3, x3, ha);
    ha = fma(h4, x4, ha); ha = fma(h5, x5, ha); ha = fma(h6, x6, ha);
    ha = fma(h7, x7, ha);
    if (want_sum) {
        const half4 xs = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
        sum_out = (float(xs.x) + float(xs.y)) + (float(xs.z) + float(xs.w));
    }
    return (float(ha.x) + float(ha.y)) + (float(ha.z) + float(ha.w));
}

/// Single-owner 32-lane bitonic sort/merge for SIMT Q2-G64 top-K Pass 1.
static QS_DEVICE QS_FORCEINLINE void tnx_q2_bitonic_merge(
    int pass,
    uint lane,
    float v,
    int id,
    thread float& top_v,
    thread int& top_i
) {
    using namespace metal;
    if (pass == 0) {
        for (uint kb = 2u; kb <= 32u; kb <<= 1) {
            for (uint jb = kb >> 1; jb > 0u; jb >>= 1) {
                const float ov = simd_shuffle_xor(v, ushort(jb));
                const int oi = simd_shuffle_xor(id, ushort(jb));
                const bool want_hi = ((lane & kb) == 0u) ^ ((lane & jb) != 0u);
                const bool o_gt = (ov > v) || (ov == v && oi < id);
                if (o_gt == want_hi) { v = ov; id = oi; }
            }
        }
        top_v = v;
        top_i = id;
    } else {
        for (uint kb = 2u; kb <= 32u; kb <<= 1) {
            for (uint jb = kb >> 1; jb > 0u; jb >>= 1) {
                const float ov = simd_shuffle_xor(v, ushort(jb));
                const int oi = simd_shuffle_xor(id, ushort(jb));
                const bool want_hi = ((lane & kb) != 0u) ^ ((lane & jb) != 0u);
                const bool o_gt = (ov > v) || (ov == v && oi < id);
                if (o_gt == want_hi) { v = ov; id = oi; }
            }
        }
        float mv = top_v;
        int mi = top_i;
        if (v > mv || (v == mv && id < mi)) { mv = v; mi = id; }
        for (uint jb = 16u; jb > 0u; jb >>= 1) {
            const float ov = simd_shuffle_xor(mv, ushort(jb));
            const int oi = simd_shuffle_xor(mi, ushort(jb));
            const bool want_hi = ((lane & jb) == 0u);
            const bool o_gt = (ov > mv) || (ov == mv && oi < mi);
            if (o_gt == want_hi) { mv = ov; mi = oi; }
        }
        top_v = mv;
        top_i = mi;
    }
}

/// Single-owner extended STEP 15 SIMT GEMV (`BM = 1..8` single-chunk exact match to v1
/// `Q2_WIDE_M == 0`, plus `kMultiChunk = true` `TM = 8` for `M = 9..1024` matching v1
/// `Q2_WIDE_M == 1, WIDE_REG_W == 0`, `NEED_LSE == 0`) with compile-time `BM` +
/// `#pragma clang loop unroll(full)` so AGX promotes `[BM x float]` accumulators into
/// registers (0 stack traffic) + `#131` poison.
template <typename Loader, typename Bindings, typename Params>
static QS_DEVICE QS_FORCEINLINE void tnx_q2_gemv_ext_run(
    QS_CONST_REF(Bindings) b,
    QS_PARAM_REF(Params) p,
    QS_SHARED_PTR(qs_u8) smem_raw,
    int tgid,
    uint sgi,
    uint lane
) {
    using namespace metal;
    constexpr int BM = Loader::kBm;
    constexpr bool MULTI_CHUNK = Loader::kMultiChunk;
    constexpr int NSG = 8, LPR = 8, ROWS_SG = 4, ROWS_PASS = 32, N_PASSES = 4, BN = 128;

    const int M = int(p.qs__op_m_rows);
    const int K = Loader::k_dim();
    const int ng64 = K / 64;
    const int VOCAB = Loader::vocab();
    const int NUM_TGS = Loader::num_tgs();
    const int TOP_K_P1 = Loader::topk_p1();
    const bool has_mask = Loader::has_mask();
    const bool sum64_tg = Loader::sum64_tg();
    const bool topk1 = Loader::topk1();

    const uint tid = sgi * 32u + lane;
    const int row_in_sg = int(lane) / LPR;
    const int lk = int(lane) & (LPR - 1);
    const int n0 = tgid * BN;
    const int tg_row32 = int(sgi) * ROWS_SG + row_in_sg;

    const device half* x_rot = reinterpret_cast<const device half*>(b.qs__op_x_rot);
    const device half* ws_q2 = reinterpret_cast<const device half*>(b.qs__op_ws_q2);
    const device half* wb_q2 = reinterpret_cast<const device half*>(b.qs__op_wb_q2);

    threadgroup float* x_sum64 = reinterpret_cast<threadgroup float*>(smem_raw);
    threadgroup float* tg_v = x_sum64 + BM * 32;
    threadgroup int* tg_i = reinterpret_cast<threadgroup int*>(tg_v + BM * ROWS_PASS);

    const auto run_chunk = [&](int m_base) __attribute__((always_inline)) {
        int m_idx[BM];
        if constexpr (MULTI_CHUNK) {
#pragma clang loop unroll(full)
            for (int ml = 0; ml < BM; ++ml) {
                m_idx[ml] = tnx_lmh_imin(m_base + ml, M - 1);
            }
        }

        if (sum64_tg) {
            for (int ml = 0; ml < BM; ++ml) {
                const int m_row = MULTI_CHUNK ? m_idx[ml] : ml;
                tnx_q2_x_sum64_row(x_rot + size_t(m_row) * size_t(K), K, ng64, tid, x_sum64 + ml * 32);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float best_v[BM];
        int best_i[BM];
        if (topk1) {
#pragma clang loop unroll(full)
            for (int ml = 0; ml < BM; ++ml) {
                best_v[ml] = -INFINITY;
                best_i[ml] = VOCAB;
            }
        }
        float top_v = -INFINITY;
        int top_i = VOCAB;

        for (int pass = 0; pass < N_PASSES; ++pass) {
            const int n = n0 + pass * ROWS_PASS + tg_row32;
            const bool live_n = (n < VOCAB);
            const int n_safe = tnx_lmh_imin(n, VOCAB - 1);
            const device uchar* w_row = b.qs__op_wq_q2 + size_t(n_safe) * size_t(K / 4);
            const device half* ws_row = ws_q2 + size_t(n_safe) * size_t(ng64);
            const device half* wb_row = wb_q2 + size_t(n_safe) * size_t(ng64);

            float acc[BM];
#pragma clang loop unroll(full)
            for (int ml = 0; ml < BM; ++ml) acc[ml] = 0.0f;

            if (lk < ng64) {
                uint4 pw_cur = *reinterpret_cast<const device uint4*>(w_row + size_t(lk) * 16u);
                half qs_cur = ws_row[lk];
                half qb_cur = wb_row[lk];
                for (int g = lk; g < ng64; g += LPR) {
                    uint4 pw_nxt = uint4(0);
                    half qs_nxt = 0.0h, qb_nxt = 0.0h;
                    const int g_nxt = g + LPR;
                    if (g_nxt < ng64) {
                        pw_nxt = *reinterpret_cast<const device uint4*>(w_row + size_t(g_nxt) * 16u);
                        qs_nxt = ws_row[g_nxt];
                        qb_nxt = wb_row[g_nxt];
                    }
                    const float qs_f = float(qs_cur);
                    const float qb_f = float(qb_cur);

                    half4 h0, h1, h2, h3, h4, h5, h6, h7;
                    tnx_q2_decode16(pw_cur.x, h0, h1, h2, h3);
                    tnx_q2_decode16(pw_cur.y, h4, h5, h6, h7);
                    float d_grp[BM];
                    float s_grp[BM];
#pragma clang loop unroll(full)
                    for (int ml = 0; ml < BM; ++ml) {
                        const int m_row = MULTI_CHUNK ? m_idx[ml] : ml;
                        const device half4* xp = reinterpret_cast<const device half4*>(x_rot + size_t(m_row) * size_t(K) + size_t(g) * 64u);
                        float s_lo = 0.0f;
                        d_grp[ml] = tnx_q2_dot32_dev(xp, h0, h1, h2, h3, h4, h5, h6, h7, !sum64_tg, s_lo);
                        if (!sum64_tg) s_grp[ml] = s_lo;
                    }
                    tnx_q2_decode16(pw_cur.z, h0, h1, h2, h3);
                    tnx_q2_decode16(pw_cur.w, h4, h5, h6, h7);
#pragma clang loop unroll(full)
                    for (int ml = 0; ml < BM; ++ml) {
                        const int m_row = MULTI_CHUNK ? m_idx[ml] : ml;
                        const device half4* xp = reinterpret_cast<const device half4*>(x_rot + size_t(m_row) * size_t(K) + size_t(g) * 64u + 32u);
                        float s_hi = 0.0f;
                        const float d = d_grp[ml] + tnx_q2_dot32_dev(xp, h0, h1, h2, h3, h4, h5, h6, h7, !sum64_tg, s_hi);
                        const float sx = sum64_tg ? x_sum64[ml * 32 + g] : (s_grp[ml] + s_hi);
                        acc[ml] = fma(d, qs_f, fma(sx, qb_f, acc[ml]));
                    }
                    pw_cur = pw_nxt; qs_cur = qs_nxt; qb_cur = qb_nxt;
                }
            }

#pragma clang loop unroll(full)
            for (int ml = 0; ml < BM; ++ml) {
                float a = acc[ml];
                a += simd_shuffle_xor(a, ushort(1));
                a += simd_shuffle_xor(a, ushort(2));
                a += simd_shuffle_xor(a, ushort(4));
                acc[ml] = a;
            }

            bool masked = false;
            if (lk == 0 && live_n && has_mask) masked = (b.qs__op_mask[n] != 0u);
            const bool active = (lk == 0) && live_n && !masked;

            if (topk1) {
                if (lk == 0) {
#pragma clang loop unroll(full)
                    for (int ml = 0; ml < BM; ++ml) {
                        if (active) {
                            const float cval = Loader::round_score(acc[ml], p);
                            if (tnx_lmh_isfinite(cval)) {
                                if (cval > best_v[ml] || (cval == best_v[ml] && n < best_i[ml])) {
                                    best_v[ml] = cval;
                                    best_i[ml] = n;
                                }
                            } else {
                                best_v[ml] = INFINITY;
                                best_i[ml] = -1;
                            }
                        }
                    }
                }
            } else {
                if (lk == 0) {
#pragma clang loop unroll(full)
                    for (int ml = 0; ml < BM; ++ml) {
                        float val = -INFINITY;
                        int idx = VOCAB;
                        if (active) {
                            const float cval = Loader::round_score(acc[ml], p);
                            const bool fin = tnx_lmh_isfinite(cval);
                            val = fin ? cval : INFINITY;
                            idx = fin ? n : -1;
                        }
                        tg_v[ml * ROWS_PASS + tg_row32] = val;
                        tg_i[ml * ROWS_PASS + tg_row32] = idx;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const int m_sg = MULTI_CHUNK ? (m_base + int(sgi)) : int(sgi);
                if (int(sgi) < BM && (!MULTI_CHUNK || m_sg < M)) {
                    const float v = tg_v[int(sgi) * ROWS_PASS + int(lane)];
                    const int id = tg_i[int(sgi) * ROWS_PASS + int(lane)];
                    tnx_q2_bitonic_merge(pass, lane, v, id, top_v, top_i);
                }
                if (pass + 1 < N_PASSES) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (topk1) {
#pragma clang loop unroll(full)
            for (int ml = 0; ml < BM; ++ml) {
                float bv = best_v[ml];
                int bi = best_i[ml];
                const float ov8 = simd_shuffle_xor(bv, ushort(8));
                const int oi8 = simd_shuffle_xor(bi, ushort(8));
                if (ov8 > bv || (ov8 == bv && oi8 < bi)) { bv = ov8; bi = oi8; }
                const float ov16 = simd_shuffle_xor(bv, ushort(16));
                const int oi16 = simd_shuffle_xor(bi, ushort(16));
                if (ov16 > bv || (ov16 == bv && oi16 < bi)) { bv = ov16; bi = oi16; }
                if (lane == 0u) {
                    tg_v[ml * NSG + int(sgi)] = bv;
                    tg_i[ml * NSG + int(sgi)] = bi;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int m_sg = MULTI_CHUNK ? (m_base + int(sgi)) : int(sgi);
            if (int(sgi) < BM && (!MULTI_CHUNK || m_sg < M)) {
                float bv = (lane < uint(NSG)) ? tg_v[int(sgi) * NSG + int(lane)] : -INFINITY;
                int bi = (lane < uint(NSG)) ? tg_i[int(sgi) * NSG + int(lane)] : VOCAB;
#pragma clang loop unroll(full)
                for (ushort off = 1u; off < ushort(NSG); off <<= 1) {
                    const float ov = simd_shuffle_xor(bv, off);
                    const int oi = simd_shuffle_xor(bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0u) {
                    const size_t ms_idx = size_t(m_sg) * size_t(NUM_TGS) + size_t(tgid);
                    const bool is_nf = (as_type<uint>(bv) == 0x7F800000u);
                    b.qs__op_out_v[ms_idx] = is_nf ? NAN : bv;
                    b.qs__op_out_i[ms_idx] = (!is_nf && tnx_lmh_isfinite(bv)) ? bi : VOCAB;
                }
            }
        } else {
            const int m_sg = MULTI_CHUNK ? (m_base + int(sgi)) : int(sgi);
            if (int(sgi) < BM && (!MULTI_CHUNK || m_sg < M)) {
                const size_t ms_idx = size_t(m_sg) * size_t(NUM_TGS) + size_t(tgid);
                const bool is_nf = (as_type<uint>(top_v) == 0x7F800000u);
                if (lane < uint(TOP_K_P1)) {
                    const size_t base_k = ms_idx * size_t(TOP_K_P1);
                    b.qs__op_out_v[base_k + size_t(lane)] = is_nf ? NAN : top_v;
                    b.qs__op_out_i[base_k + size_t(lane)] = (!is_nf && tnx_lmh_isfinite(top_v)) ? top_i : VOCAB;
                }
            }
        }
    };

    if constexpr (!MULTI_CHUNK) {
        run_chunk(0);
    } else {
        for (int m_base = 0; m_base < M; m_base += BM) {
            if (m_base > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            run_chunk(m_base);
        }
    }
}
#endif

// ── 1. Extended STEP 15 Q2-G64 SIMT GEMV (`BM=1..8`) & WideGemv (`M>8`) loaders (9 nolse graphs) ──
template <int kBmVal, bool kMultiChunkVal = false>
struct Q2G64GemvExtLoaderBase {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kIsExt = true;
    QS_STATIC_CONSTEXPR int kBm = kBmVal;
    QS_STATIC_CONSTEXPR bool kNeedLse = false;
    QS_STATIC_CONSTEXPR bool kMultiChunk = kMultiChunkVal;
    QS_STATIC_CONSTEXPR qs_u32 kSmemBytes = qs_u32(kBmVal) * 384u;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * 2048u + (size_t)ctx.col_idx];
    }
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE int k_dim() { return int(tnx_fc_n8g_k); }
    static QS_DEVICE QS_FORCEINLINE int vocab() { return int(tnx_fc_lmh_vocab); }
    static QS_DEVICE QS_FORCEINLINE int num_tgs() { return int(tnx_fc_lmh_num_tgs); }
    static QS_DEVICE QS_FORCEINLINE int topk_p1() { return int(tnx_fc_lmh_topk_p1); }
    static QS_DEVICE QS_FORCEINLINE bool has_mask() { return tnx_fc_lmh_has_mask != 0u; }
    static QS_DEVICE QS_FORCEINLINE bool sum64_tg() { return tnx_fc_n8g_sum64 != 0u; }
    static QS_DEVICE QS_FORCEINLINE bool topk1() { return tnx_fc_lmh_topk1 != 0u; }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE float round_score(float sc, QS_PARAM_REF(Params) p) {
        return tnx_lmh_round_cap(sc, tnx_fc_lmh_out_dt, tnx_fc_lmh_has_softcap != 0u, p.qs__op_softcap_bits, p.qs__op_inv_softcap_bits);
    }
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_ext(
        QS_CONST_REF(Bindings) b, QS_PARAM_REF(Params) p, QS_SHARED_PTR(qs_u8) smem_raw,
        int tgid, uint sgi, uint lane
    ) {
        tnx_q2_gemv_ext_run<Q2G64GemvExtLoaderBase>(b, p, smem_raw, tgid, sgi, lane);
    }
#endif
};

#define TNX_Q2_GEMV_EXT_LOADER(NAME_, BM_, MC_) \
    struct NAME_ { typedef Q2G64GemvExtLoaderBase<BM_, MC_> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } }
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtBm1NoLseLoader,  1, false);
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtBm2NoLseLoader,  2, false);
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtBm3NoLseLoader,  3, false);
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtBm4NoLseLoader,  4, false);
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtBm5NoLseLoader,  5, false);
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtBm6NoLseLoader,  6, false);
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtBm7NoLseLoader,  7, false);
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtBm8NoLseLoader,  8, false);
TNX_Q2_GEMV_EXT_LOADER(Q2GemvExtWideNoLseLoader, 8, true);
#undef TNX_Q2_GEMV_EXT_LOADER

// ── 2. Extended STEP 17 Q2-G64 rerank loader (1 DeepSeek f16 greedy_k32 graph) ──
struct Q2RerankExtF16GreedyK32Impl {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kIsExt = true;
    QS_STATIC_CONSTEXPR bool kNeedLse = false;
    QS_STATIC_CONSTEXPR int kRerankK = 32;
    QS_STATIC_CONSTEXPR qs_u32 kSmemBytes = 2304u;
    QS_STATIC_CONSTEXPR bool kIsBf16 = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * 2048u + (size_t)ctx.col_idx];
    }
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int vocab(QS_PARAM_REF(Params)) { return int(tnx_fc_lmh_vocab); }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int num_tgs(QS_PARAM_REF(Params)) { return int(tnx_fc_lmh_num_tgs); }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int n_tot(QS_PARAM_REF(Params)) { return int(tnx_fc_n8g_n); }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int k_dim(QS_PARAM_REF(Params)) { return int(tnx_fc_n8g_k); }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int topk(QS_PARAM_REF(Params)) { return 1; }
    static QS_DEVICE QS_FORCEINLINE int topk_p1() { return int(tnx_fc_lmh_topk_p1); }
    static QS_DEVICE QS_FORCEINLINE bool is_row() { return tnx_fc_n8g_row != 0u; }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE float round_score(float sc, QS_PARAM_REF(Params) p) {
        return tnx_lmh_round_cap(sc, tnx_fc_lmh_out_dt, tnx_fc_lmh_has_softcap != 0u, p.qs__op_softcap_bits, p.qs__op_inv_softcap_bits);
    }
#endif
};

struct Q2RerankExtF16GreedyK32Loader {
    typedef Q2RerankExtF16GreedyK32Impl Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
};

} // namespace qs_hooks

#endif // QS_NAX_INT8_F5B_Q2_EXT_QKH_HPP


// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Q2-G64 LM-Head + HINT8 Top-32 Rerank Cores (`groups/nax_int8/`).
//
// Exact 0-ULP ports of `src/w8a8/hint8_decode.metal` (`HINT8_STEP == 14, 15, 17`):
//   1. `Hint8ToQ2G64Core`      (`L750`): `tnx_hint8_to_q2_g64`, 0 B SMEM, TG `(256, 1, 1)`
//   2. `Q2G64NaxSmallMCore`    (`L116`, `L126`, `L291`, `L292`): `Q2_WIDE_NAX_SMALLM`, 9,216 B SMEM, TG `(128, 1, 1)`
//   3. `Q2G64GemvTop32Core`    (`L173`, `L177`, `L260`, `L261`, ...): `BM=1..3, STAGE_X=1, SUM64_TG=1`, TG `(256, 1, 1)`
//   4. `Q2Top32RerankBlkCore`  (`L115`, `L124`, `L153`, `L155`): `IS_ROW_MODE=0`, `lse` (k=32) & `nolse_k16` (k=16), TG `(256, 1, 1)`
// Zero user stack allocas across all 11 generated shaders.

#ifndef QS_Q2_LM_HEAD_CORE_QKH_HPP
#define QS_Q2_LM_HEAD_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

namespace qs_q2_lm_detail {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
struct Q2FiniteBits {
    // Bit-level IEEE-754 f32 finiteness check (paired with the bundle's IEEE-safe math mode to preserve NaN/Inf).
    static QS_DEVICE QS_FORCEINLINE bool is_finite(float v) {
        return (as_type<uint>(v) & 0x7F800000u) != 0x7F800000u;
    }
    // True iff `v` is NaN, +Inf, or -Inf with an active (non-empty) token index.
    static QS_DEVICE QS_FORCEINLINE bool is_nonfinite_payload(float v, int idx, int vocab) {
        return !is_finite(v) && (as_type<uint>(v) != 0xFF800000u || idx != vocab);
    }
};
#endif
} // namespace qs_q2_lm_detail

namespace qs_hooks {

// ── 1. Hint8ToQ2G64 loader / store ──
struct Hint8ToQ2G64Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_wq[(size_t)ctx.row_idx * 2048u + (size_t)ctx.col_idx];
    }
};

struct Hint8ToQ2G64Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u8 apply(qs_u8 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_wq_q2[(size_t)ctx.row_idx * 512u + (size_t)ctx.col_idx] = v;
        return v;
    }
};

// ── 2. Q2G64NaxSmallM loaders / stores ──
template <bool kNeedLseVal>
struct Q2G64NaxSmallMLoaderBase {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kNeedLse = kNeedLseVal;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * 2048u + (size_t)ctx.col_idx];
    }
};

struct Q2G64NaxSmallMLse0Loader { typedef Q2G64NaxSmallMLoaderBase<false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2G64NaxSmallMLse1Loader { typedef Q2G64NaxSmallMLoaderBase<true> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };

struct Q2G64Pass1Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_out_v[(size_t)ctx.row_idx * 4u + (size_t)ctx.col_idx] = v;
        return v;
    }
};

// ── 3. Q2G64GemvTop32 loaders (BM = 1..3 x LSE = 0..1) ──
template <int kBmVal, bool kNeedLseVal>
struct Q2G64GemvTop32LoaderBase {
    static_assert(kBmVal >= 1 && kBmVal <= 3, "Q2G64GemvTop32 supports BM in 1..3");
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kIsExt = false;
    QS_STATIC_CONSTEXPR int kBm = kBmVal;
    QS_STATIC_CONSTEXPR bool kNeedLse = kNeedLseVal;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * 2048u + (size_t)ctx.col_idx];
    }
};

struct Q2G64GemvBm1Lse0Loader { typedef Q2G64GemvTop32LoaderBase<1, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2G64GemvBm1Lse1Loader { typedef Q2G64GemvTop32LoaderBase<1, true> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2G64GemvBm2Lse0Loader { typedef Q2G64GemvTop32LoaderBase<2, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2G64GemvBm2Lse1Loader { typedef Q2G64GemvTop32LoaderBase<2, true> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2G64GemvBm3Lse0Loader { typedef Q2G64GemvTop32LoaderBase<3, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2G64GemvBm3Lse1Loader { typedef Q2G64GemvTop32LoaderBase<3, true> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };

// ── 4. Q2Top32RerankBlk loaders / stores ──
template <bool kNeedLseVal, int kRerankKVal, bool kIsBf16Val = false>
struct Q2Top32RerankBlkLoaderBase {
    static_assert(kRerankKVal == 16 || kRerankKVal == 32, "RERANK_K must be 16 or 32");
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kIsExt = false;
    QS_STATIC_CONSTEXPR bool kNeedLse = kNeedLseVal;
    QS_STATIC_CONSTEXPR int kRerankK = kRerankKVal;
    QS_STATIC_CONSTEXPR bool kIsBf16 = kIsBf16Val;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_rot[(size_t)ctx.row_idx * 2048u + (size_t)ctx.col_idx];
    }
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int vocab(QS_PARAM_REF(Params) p) { return int(p.qs__op_vocab); }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int num_tgs(QS_PARAM_REF(Params) p) { return int(p.qs__op_num_tgs); }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int n_tot(QS_PARAM_REF(Params) p) { return int(p.qs__op_n_tot); }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int k_dim(QS_PARAM_REF(Params) p) { return int(p.qs__op_k_dim); }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE int topk(QS_PARAM_REF(Params) p) { return int(p.qs__op_topk); }
    static QS_DEVICE QS_FORCEINLINE constexpr int topk_p1() { return 4; }
    static QS_DEVICE QS_FORCEINLINE constexpr bool is_row() { return false; }
    static QS_DEVICE QS_FORCEINLINE constexpr uint rerank_k() { return uint(kRerankKVal); }
    template <typename Params> static QS_DEVICE QS_FORCEINLINE float round_score(float sc, QS_PARAM_REF(Params)) { return float(bfloat(sc)); }
#endif
};

struct Q2Top32RerankBlkLseLoader { typedef Q2Top32RerankBlkLoaderBase<true, 32, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2Top32RerankBlkNoLseK16Loader { typedef Q2Top32RerankBlkLoaderBase<false, 16, false> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } };
struct Q2Top32RerankBlkLseBf16Loader { typedef Q2Top32RerankBlkLoaderBase<true, 32, true> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) { return ctx.qs__op_x_rot[(size_t)ctx.row_idx * 2048u + (size_t)ctx.col_idx]; } };
struct Q2Top32RerankBlkNoLseK16Bf16Loader { typedef Q2Top32RerankBlkLoaderBase<false, 16, true> Impl; template <typename CtxT> static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) { return ctx.qs__op_x_rot[(size_t)ctx.row_idx * 2048u + (size_t)ctx.col_idx]; } };

struct Q2Top32RerankStore {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(qs_i32 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_top_ids[(size_t)ctx.row_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

// =============================================================================
// Core 1: Hint8ToQ2G64Core (`L750`, HINT8_STEP == 14)
// =============================================================================
struct Hint8ToQ2G64Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() { return 0u; }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        const int N = int(p.qs__op_n_rows);
        const int K = int(p.qs__op_k_dim);
        const int n_g64 = K / 64;
        const size_t total_g = size_t(N) * size_t(n_g64);
        const size_t idx = size_t(QS_BLOCK_IDX_X()) * 256u + size_t(uint(QS_HW_WARP_ID()) * 32u + uint(QS_HW_LANE_ID()));
        if (idx >= total_g) return;

        const int n = int(idx / size_t(n_g64));
        const int g64 = int(idx % size_t(n_g64));
        const device uint4* win = reinterpret_cast<const device uint4*>(
            b.qs__op_wq + size_t(n) * size_t(K) + size_t(g64) * 64u);
        const uint4 v0 = win[0];
        const uint4 v1 = win[1];
        const uint4 v2 = win[2];
        const uint4 v3 = win[3];

        int cmin = 127;
        int cmax = -128;
#define Q2_MINMAX_U32(W_)                                                                      \
        do {                                                                                   \
            const char4 c_ = as_type<char4>((W_));                                             \
            cmin = min(cmin, min(min(int(c_.x), int(c_.y)), min(int(c_.z), int(c_.w))));       \
            cmax = max(cmax, max(max(int(c_.x), int(c_.y)), max(int(c_.z), int(c_.w))));       \
        } while (0)
#define Q2_MINMAX_U4(V_) \
        do { Q2_MINMAX_U32((V_).x); Q2_MINMAX_U32((V_).y); Q2_MINMAX_U32((V_).z); Q2_MINMAX_U32((V_).w); } while (0)
        Q2_MINMAX_U4(v0);
        Q2_MINMAX_U4(v1);
        Q2_MINMAX_U4(v2);
        Q2_MINMAX_U4(v3);
#undef Q2_MINMAX_U4
#undef Q2_MINMAX_U32

        const float s_blk = float(b.qs__op_ws[size_t(g64 >> 2) * size_t(N) + size_t(n)]);
        const float w0 = float(cmin) * s_blk;
        const float w1 = float(cmax) * s_blk;
        const float w_min = min(w0, w1);
        const float w_max = max(w0, w1);
        const float span = w_max - w_min;
        const half qs_h = half((span > 0.0f) ? (span / 3.0f) : 0.0f);
        const half qb_h = half(w_min);
        reinterpret_cast<device half*>(b.qs__op_ws_q2)[idx] = qs_h;
        reinterpret_cast<device half*>(b.qs__op_wb_q2)[idx] = qb_h;

        const float qs_f = float(qs_h);
        const float qb_f = float(qb_h);
        const float inv_s = (qs_f > 0.0f) ? (1.0f / qs_f) : 0.0f;

#define Q2_PACK_BYTE(W_)                                                                            \
        (uint(clamp(int(rint((float(as_type<char4>((W_)).x) * s_blk - qb_f) * inv_s)), 0, 3))       \
        | (uint(clamp(int(rint((float(as_type<char4>((W_)).y) * s_blk - qb_f) * inv_s)), 0, 3)) << 2) \
        | (uint(clamp(int(rint((float(as_type<char4>((W_)).z) * s_blk - qb_f) * inv_s)), 0, 3)) << 4) \
        | (uint(clamp(int(rint((float(as_type<char4>((W_)).w) * s_blk - qb_f) * inv_s)), 0, 3)) << 6))
#define Q2_PACK_U4(V_) \
        (Q2_PACK_BYTE((V_).x) | (Q2_PACK_BYTE((V_).y) << 8) | (Q2_PACK_BYTE((V_).z) << 16) | (Q2_PACK_BYTE((V_).w) << 24))
        const uint p0 = Q2_PACK_U4(v0);
        const uint p1 = Q2_PACK_U4(v1);
        const uint p2 = Q2_PACK_U4(v2);
        const uint p3 = Q2_PACK_U4(v3);
#undef Q2_PACK_U4
#undef Q2_PACK_BYTE
        *reinterpret_cast<device uint4*>(
            b.qs__op_wq_q2 + size_t(n) * size_t(K / 4) + size_t(g64) * 16u) =
            uint4(p0, p1, p2, p3);
#else
        (void)b;
        (void)p;
#endif
    }
};

// =============================================================================
// Core 2: Q2G64NaxSmallMCore (`L116`/`L126`/`L291`/`L292`, Q2_WIDE_NAX_SMALLM)
// =============================================================================
struct Q2G64NaxSmallMCore {
    QS_STATIC_CONSTEXPR qs_u32 kSmemBytes = 4u * 16u * 72u * 2u; // 9,216 B

    template <typename Binding>
    static constexpr qs_u32 smem_bytes() { return kSmemBytes; }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        constexpr bool NEED_LSE = Binding::in_t::Impl::kNeedLse;
        constexpr int NSG = 4;
        constexpr int BN_SG = 16;
        constexpr int BN = NSG * BN_SG; // 64
        constexpr int BK = 64;
        constexpr int W_STRIDE = 72;
        constexpr int TOP_K_P1 = 4;

        const int M = int(p.qs__op_m_rows);
        const int rows0 = min(16, M);
        const int K = int(p.qs__op_k_dim);
        const int ng64 = K / 64;
        const int VOCAB = int(p.qs__op_vocab);
        const int NUM_TGS = int(p.qs__op_num_tgs);
        const bool has_mask = (p.qs__op_has_mask != 0u);
        const uint sgi = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        const int row_in_sg = int(lane >> 1);
        const int half_k = int(lane & 1u);
        const int tgid = int(QS_BLOCK_IDX_X());
        const int n0 = tgid * BN;
        const int n_sg = n0 + int(sgi) * BN_SG;
        const int n_row = n_sg + row_in_sg;
        const bool live_row = (n_row < VOCAB);

        threadgroup half* w_sg = reinterpret_cast<threadgroup half*>(smem_raw) + int(sgi) * (BN_SG * W_STRIDE);
        threadgroup half* w_dst = w_sg + row_in_sg * W_STRIDE + half_k * 32;
        threadgroup float* scores_all = reinterpret_cast<threadgroup float*>(smem_raw);
        threadgroup float* scores_sg = scores_all + int(sgi) * (16 * BN_SG);

        const ushort4 q2_mask_h = ushort4(0x6400u);
        const half4 q2_bias_h = half4(1024.0h);
#define Q2_NAX_DECODE16(u_, h0_, h1_, h2_, h3_)                                           \
        do {                                                                              \
            const uint uv_ = (u_);                                                        \
            const ushort4 a0_ = ushort4(uv_, uv_ >> 2, uv_ >> 4, uv_ >> 6) & ushort4(3u); \
            const ushort4 a1_ = ushort4(uv_ >> 8, uv_ >> 10, uv_ >> 12, uv_ >> 14) & ushort4(3u); \
            const ushort4 a2_ = ushort4(uv_ >> 16, uv_ >> 18, uv_ >> 20, uv_ >> 22) & ushort4(3u); \
            const ushort4 a3_ = ushort4(uv_ >> 24, uv_ >> 26, uv_ >> 28, uv_ >> 30) & ushort4(3u); \
            (h0_) = as_type<half4>(a0_ | q2_mask_h) - q2_bias_h;                          \
            (h1_) = as_type<half4>(a1_ | q2_mask_h) - q2_bias_h;                          \
            (h2_) = as_type<half4>(a2_ | q2_mask_h) - q2_bias_h;                          \
            (h3_) = as_type<half4>(a3_ | q2_mask_h) - q2_bias_h;                          \
        } while (0)

        const device uchar* w_row = live_row ? (b.qs__op_wq_q2 + size_t(n_row) * size_t(K / 4) + size_t(half_k) * 8u) : nullptr;
        const device half* ws_q2 = reinterpret_cast<const device half*>(b.qs__op_ws_q2);
        const device half* wb_q2 = reinterpret_cast<const device half*>(b.qs__op_wb_q2);
        const size_t sb_row_off = live_row ? (size_t(n_row) * size_t(ng64)) : 0u;

        constexpr auto mm_desc = matmul2d_descriptor(
            16, BN_SG, BK, false, true, false,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<mm_desc, metal::execution_simdgroup> gemm_op;

        const device half* x_p0 = reinterpret_cast<const device half*>(b.qs__op_x_rot);
        tensor<device half, dextents<int32_t, 2>, tensor_inline> tA_ref(
            const_cast<device half*>(x_p0),
            dextents<int32_t, 2>(BK, rows0),
            array<int32_t, 2>({1, K}));
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tB(
            w_sg,
            dextents<int32_t, 2>(BK, BN_SG),
            array<int32_t, 2>({1, W_STRIDE}));
        auto c0 = gemm_op.template get_destination_cooperative_tensor<decltype(tA_ref), decltype(tB), float>();
        TNX_FOR_HELD_V(c0, ci0) c0[ci0] = 0.0f;

        uint2 pw_cur = live_row ? *reinterpret_cast<const device uint2*>(w_row) : uint2(0);
        half qs_cur = live_row ? ws_q2[sb_row_off] : 0.0h;
        half qb_cur = live_row ? wb_q2[sb_row_off] : 0.0h;

        for (int g = 0; g < ng64; ++g) {
            uint2 pw_nxt = uint2(0);
            half qs_nxt = 0.0h;
            half qb_nxt = 0.0h;
            const int g_nxt = g + 1;
            if (g_nxt < ng64 && live_row) {
                pw_nxt = *reinterpret_cast<const device uint2*>(w_row + size_t(g_nxt) * 16u);
                qs_nxt = ws_q2[sb_row_off + size_t(g_nxt)];
                qb_nxt = wb_q2[sb_row_off + size_t(g_nxt)];
            }

            if (live_row) {
                const half4 qs4 = half4(qs_cur);
                const half4 qb4 = half4(qb_cur);
                half4 h0, h1, h2, h3;
                Q2_NAX_DECODE16(pw_cur.x, h0, h1, h2, h3);
                *reinterpret_cast<threadgroup uint4*>(w_dst + 0)  = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
                *reinterpret_cast<threadgroup uint4*>(w_dst + 8)  = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
                Q2_NAX_DECODE16(pw_cur.y, h0, h1, h2, h3);
                *reinterpret_cast<threadgroup uint4*>(w_dst + 16) = uint4(as_type<uint2>(fma(h0, qs4, qb4)), as_type<uint2>(fma(h1, qs4, qb4)));
                *reinterpret_cast<threadgroup uint4*>(w_dst + 24) = uint4(as_type<uint2>(fma(h2, qs4, qb4)), as_type<uint2>(fma(h3, qs4, qb4)));
            } else {
#pragma clang loop unroll(full)
                for (int u = 0; u < 4; ++u) {
                    *reinterpret_cast<threadgroup uint4*>(w_dst + u * 8) = uint4(0);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const size_t k_off = size_t(g) * 64u;
            tensor<device half, dextents<int32_t, 2>, tensor_inline> tA0(
                const_cast<device half*>(x_p0 + k_off),
                dextents<int32_t, 2>(BK, rows0),
                array<int32_t, 2>({1, K}));
            gemm_op.run(tA0, tB, c0);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            pw_cur = pw_nxt;
            qs_cur = qs_nxt;
            qb_cur = qb_nxt;
        }
#undef Q2_NAX_DECODE16

        tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(
            scores_sg,
            dextents<int32_t, 2>(BN_SG, 16),
            array<int32_t, 2>({1, BN_SG}));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c0.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int r = int(sgi); r < rows0; r += NSG) {
            const size_t ms_idx = size_t(r) * size_t(NUM_TGS) + size_t(tgid);
            float top_v = -INFINITY;
            int top_i = VOCAB;
            float acc_max = -INFINITY;
            float acc_sum = 0.0f;
            uint row_nf = 0u;
#pragma clang loop unroll(full)
            for (int c32 = 0; c32 < 2; ++c32) {
                const int sg_c = c32 * 2 + int(lane >> 4);
                const int local_col = int(lane & 15u);
                const int col_n = n0 + c32 * 32 + int(lane);
                float val = -INFINITY;
                int idx = VOCAB;
                if (col_n < VOCAB) {
                    bool is_masked = false;
                    if (has_mask) is_masked = (b.qs__op_mask[col_n] != 0u);
                    if (!is_masked) {
                        const float cval = float(bfloat(scores_all[sg_c * (16 * BN_SG) + r * BN_SG + local_col]));
                        if (qs_q2_lm_detail::Q2FiniteBits::is_finite(cval)) {
                            val = cval;
                            idx = col_n;
                        } else {
                            row_nf = 1u;
                        }
                    }
                }
                if constexpr (NEED_LSE) {
                    const float lmax = simd_max(val);
                    const float lsum = simd_sum((isfinite(val) && isfinite(lmax)) ? exp(val - lmax) : 0.0f);
                    if (isfinite(lmax) && lsum > 0.0f) {
                        if (acc_max == -INFINITY) {
                            acc_max = lmax;
                            acc_sum = lsum;
                        } else if (lmax > acc_max) {
                            acc_sum = acc_sum * exp(acc_max - lmax) + lsum;
                            acc_max = lmax;
                        } else {
                            acc_sum += lsum * exp(lmax - acc_max);
                        }
                    }
                }
                if (c32 == 0) {
#pragma clang loop unroll(full)
                    for (int kr = 0; kr < TOP_K_P1; ++kr) {
                        const float bval = simd_max(val);
                        const uint bidu = simd_min((val == bval) ? uint(idx) : 0xFFFFFFFFu);
                        const uint win = simd_min((val == bval && uint(idx) == bidu) ? lane : 64u);
                        if (lane == uint(kr)) {
                            top_v = bval;
                            top_i = isfinite(bval) ? int(bidu) : VOCAB;
                        }
                        if (lane == win) {
                            val = -INFINITY;
                            idx = VOCAB;
                        }
                    }
                } else {
                    const float thresh_v = simd_shuffle(top_v, ushort(TOP_K_P1 - 1));
                    const int thresh_i = simd_shuffle(top_i, ushort(TOP_K_P1 - 1));
                    const float cmax = simd_max(val);
                    const uint cidu = simd_min((val == cmax) ? uint(idx) : 0xFFFFFFFFu);
                    if (cmax > thresh_v || (cmax == thresh_v && cidu < uint(thresh_i))) {
                        float mv = (lane < uint(TOP_K_P1)) ? top_v : -INFINITY;
                        int mi = (lane < uint(TOP_K_P1)) ? top_i : VOCAB;
#pragma clang loop unroll(full)
                        for (int kr = 0; kr < TOP_K_P1; ++kr) {
                            const float bval = simd_max(val);
                            const uint bidu = simd_min((val == bval) ? uint(idx) : 0xFFFFFFFFu);
                            const uint win = simd_min((val == bval && uint(idx) == bidu) ? lane : 64u);
                            if (lane == uint(TOP_K_P1 + kr)) {
                                mv = bval;
                                mi = isfinite(bval) ? int(bidu) : VOCAB;
                            }
                            if (lane == win) {
                                val = -INFINITY;
                                idx = VOCAB;
                            }
                        }
#pragma clang loop unroll(full)
                        for (int kr = 0; kr < TOP_K_P1; ++kr) {
                            const float bval = simd_max(mv);
                            const uint bidu = simd_min((mv == bval) ? uint(mi) : 0xFFFFFFFFu);
                            const uint win = simd_min((mv == bval && uint(mi) == bidu) ? lane : 64u);
                            if (lane == uint(kr)) {
                                top_v = bval;
                                top_i = isfinite(bval) ? int(bidu) : VOCAB;
                            }
                            if (lane == win) {
                                mv = -INFINITY;
                                mi = VOCAB;
                            }
                        }
                    }
                }
            }
            const bool tg_row_nonfinite = simd_any(row_nf != 0u);
            if constexpr (NEED_LSE) {
                if (lane == 0u) {
                    b.qs__op_out_max[ms_idx] = tg_row_nonfinite ? NAN : acc_max;
                    b.qs__op_out_sum[ms_idx] = tg_row_nonfinite ? NAN : acc_sum;
                }
            }
            if (lane < uint(TOP_K_P1)) {
                const size_t base_k = ms_idx * size_t(TOP_K_P1);
                const bool poison_slot = tg_row_nonfinite && (lane == 0u);
                b.qs__op_out_v[base_k + size_t(lane)] = poison_slot ? NAN : top_v;
                b.qs__op_out_i[base_k + size_t(lane)] = (!poison_slot && qs_q2_lm_detail::Q2FiniteBits::is_finite(top_v)) ? top_i : VOCAB;
            }
        }
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

// =============================================================================
// Core 3: Q2G64GemvTop32Core (`L173`/`L177`/`L260`/`L261`, BM=1..3, sx1_sg1)
// =============================================================================
struct Q2G64GemvTop32Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        typedef typename Binding::in_t::Impl Loader;
        if constexpr (Loader::kIsExt) {
            return Loader::kSmemBytes;
        } else {
            constexpr qs_u32 BM = qs_u32(Loader::kBm);
            return BM * (512u * 8u + 32u * 4u + 2u * 32u * 4u); // BM * 4480 B
        }
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t::Impl Loader;
        if constexpr (Loader::kIsExt) {
            Loader::run_ext(b, p, smem_raw, int(QS_BLOCK_IDX_X()), uint(QS_HW_WARP_ID()), uint(QS_HW_LANE_ID()));
        } else {
        using namespace metal;
        constexpr int BM = Binding::in_t::Impl::kBm;
        constexpr bool NEED_LSE = Binding::in_t::Impl::kNeedLse;
        constexpr int NSG = 8;
        constexpr int LPR = 8;
        constexpr int ROWS_SG = 32 / LPR; // 4
        constexpr int ROWS_PASS = NSG * ROWS_SG; // 32
        constexpr int N_PASSES = 4;
        constexpr int BN = ROWS_PASS * N_PASSES; // 128
        constexpr int TOP_K_P1 = 4;

        const int K = int(p.qs__op_k_dim);
        const int ng64 = K / 64;
        const int VOCAB = int(p.qs__op_vocab);
        const int NUM_TGS = int(p.qs__op_num_tgs);
        const bool has_mask = (p.qs__op_has_mask != 0u);

        const uint sgi = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        const uint tid = uint(QS_HW_WARP_ID()) * 32u + uint(QS_HW_LANE_ID());
        const int row_in_sg = int(lane) / LPR;
        const int lk = int(lane) & (LPR - 1);
        const int tgid = int(QS_BLOCK_IDX_X());
        const int n0 = tgid * BN;

        struct GemvSmem {
            half4 x_tg[BM * 512];
            float x_sum64[BM * 32];
            float tg_v[BM * ROWS_PASS];
            int tg_i[BM * ROWS_PASS];
        };
        threadgroup GemvSmem& sm = *reinterpret_cast<threadgroup GemvSmem*>(smem_raw);
        const device half* x_rot = reinterpret_cast<const device half*>(b.qs__op_x_rot);
        const device half* ws_q2 = reinterpret_cast<const device half*>(b.qs__op_ws_q2);
        const device half* wb_q2 = reinterpret_cast<const device half*>(b.qs__op_wb_q2);

        {
            const int k_base = int(tid) * 8;
            const int g64 = int(tid >> 3);
            const int sub = int(tid & 7u);
            const bool valid_k = (k_base < K);
#pragma clang loop unroll(full)
            for (int m = 0; m < BM; ++m) {
                float s8 = 0.0f;
                if (valid_k) {
                    const device half4* xr = reinterpret_cast<const device half4*>(
                        x_rot + size_t(m) * size_t(K) + size_t(k_base));
                    const half4 x0 = xr[0];
                    const half4 x1 = xr[1];
                    sm.x_tg[size_t(m) * 512u + size_t(tid) * 2u + 0u] = x0;
                    sm.x_tg[size_t(m) * 512u + size_t(tid) * 2u + 1u] = x1;
                    s8 = (float(x0.x) + float(x0.y) + float(x0.z) + float(x0.w))
                       + (float(x1.x) + float(x1.y) + float(x1.z) + float(x1.w));
                }
                s8 += simd_shuffle_xor(s8, ushort(1));
                s8 += simd_shuffle_xor(s8, ushort(2));
                s8 += simd_shuffle_xor(s8, ushort(4));
                if (sub == 0 && g64 < ng64) {
                    sm.x_sum64[m * 32 + g64] = s8;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const ushort4 q2_mask_h = ushort4(0x6400u);
        const half4 q2_bias_h = half4(1024.0h);
#define Q2_DECODE16(u_, h0_, h1_, h2_, h3_)                                               \
        do {                                                                              \
            const uint uv_ = (u_);                                                        \
            const ushort4 a0_ = ushort4(uv_, uv_ >> 2, uv_ >> 4, uv_ >> 6) & ushort4(3u); \
            const ushort4 a1_ = ushort4(uv_ >> 8, uv_ >> 10, uv_ >> 12, uv_ >> 14) & ushort4(3u); \
            const ushort4 a2_ = ushort4(uv_ >> 16, uv_ >> 18, uv_ >> 20, uv_ >> 22) & ushort4(3u); \
            const ushort4 a3_ = ushort4(uv_ >> 24, uv_ >> 26, uv_ >> 28, uv_ >> 30) & ushort4(3u); \
            (h0_) = as_type<half4>(a0_ | q2_mask_h) - q2_bias_h;                          \
            (h1_) = as_type<half4>(a1_ | q2_mask_h) - q2_bias_h;                          \
            (h2_) = as_type<half4>(a2_ | q2_mask_h) - q2_bias_h;                          \
            (h3_) = as_type<half4>(a3_ | q2_mask_h) - q2_bias_h;                          \
        } while (0)

        // Since BM <= 3 < NSG (8), M_SLOTS == 1 (scalar SSA, zero array indexing).
        float acc_max_0 = -INFINITY;
        float acc_sum_0 = 0.0f;
        float top_v_0 = -INFINITY;
        int top_i_0 = VOCAB;

        for (int pass = 0; pass < N_PASSES; ++pass) {
            const int n = n0 + pass * ROWS_PASS + int(sgi) * ROWS_SG + row_in_sg;
            const bool live_n = (n < VOCAB);
            const int n_safe = min(n, VOCAB - 1);

            const device uchar* w_row = b.qs__op_wq_q2 + size_t(n_safe) * size_t(K / 4);
            const device half* ws_row = ws_q2 + size_t(n_safe) * size_t(ng64);
            const device half* wb_row = wb_q2 + size_t(n_safe) * size_t(ng64);

            float acc0 = 0.0f;
            float acc1 = 0.0f;
            float acc2 = 0.0f;

#define Q2_GEMV_LO(M_, D_)                                                         \
            do {                                                                   \
                const threadgroup half4* xp_ = &sm.x_tg[size_t(M_) * 512u + size_t(g) * 16u]; \
                half4 ha_ = h0 * xp_[0];                                           \
                ha_ = fma(h1, xp_[1], ha_);                                        \
                ha_ = fma(h2, xp_[2], ha_);                                        \
                ha_ = fma(h3, xp_[3], ha_);                                        \
                ha_ = fma(h4, xp_[4], ha_);                                        \
                ha_ = fma(h5, xp_[5], ha_);                                        \
                ha_ = fma(h6, xp_[6], ha_);                                        \
                ha_ = fma(h7, xp_[7], ha_);                                        \
                (D_) = (float(ha_.x) + float(ha_.y)) + (float(ha_.z) + float(ha_.w)); \
            } while (0)
#define Q2_GEMV_HI(M_, D_, ACC_)                                                   \
            do {                                                                   \
                const threadgroup half4* xp_ = &sm.x_tg[size_t(M_) * 512u + size_t(g) * 16u + 8u]; \
                half4 ha_ = h0 * xp_[0];                                           \
                ha_ = fma(h1, xp_[1], ha_);                                        \
                ha_ = fma(h2, xp_[2], ha_);                                        \
                ha_ = fma(h3, xp_[3], ha_);                                        \
                ha_ = fma(h4, xp_[4], ha_);                                        \
                ha_ = fma(h5, xp_[5], ha_);                                        \
                ha_ = fma(h6, xp_[6], ha_);                                        \
                ha_ = fma(h7, xp_[7], ha_);                                        \
                const float d_ = (D_) + ((float(ha_.x) + float(ha_.y)) + (float(ha_.z) + float(ha_.w))); \
                const float sx_ = sm.x_sum64[(M_) * 32 + g];                       \
                (ACC_) = fma(d_, qs_f, fma(sx_, qb_f, (ACC_)));                    \
            } while (0)

            if (lk < ng64) {
                uint4 pw_cur = *reinterpret_cast<const device uint4*>(w_row + size_t(lk) * 16u);
                half qs_cur = ws_row[lk];
                half qb_cur = wb_row[lk];
                for (int g = lk; g < ng64; g += LPR) {
                    uint4 pw_nxt = uint4(0);
                    half qs_nxt = 0.0h;
                    half qb_nxt = 0.0h;
                    const int g_nxt = g + LPR;
                    if (g_nxt < ng64) {
                        pw_nxt = *reinterpret_cast<const device uint4*>(w_row + size_t(g_nxt) * 16u);
                        qs_nxt = ws_row[g_nxt];
                        qb_nxt = wb_row[g_nxt];
                    }
                    const float qs_f = float(qs_cur);
                    const float qb_f = float(qb_cur);

                    half4 h0, h1, h2, h3, h4, h5, h6, h7;
                    Q2_DECODE16(pw_cur.x, h0, h1, h2, h3);
                    Q2_DECODE16(pw_cur.y, h4, h5, h6, h7);
                    float d_grp0 = 0.0f, d_grp1 = 0.0f, d_grp2 = 0.0f;
                    Q2_GEMV_LO(0, d_grp0);
                    if constexpr (BM > 1) Q2_GEMV_LO(1, d_grp1);
                    if constexpr (BM > 2) Q2_GEMV_LO(2, d_grp2);

                    Q2_DECODE16(pw_cur.z, h0, h1, h2, h3);
                    Q2_DECODE16(pw_cur.w, h4, h5, h6, h7);
                    Q2_GEMV_HI(0, d_grp0, acc0);
                    if constexpr (BM > 1) Q2_GEMV_HI(1, d_grp1, acc1);
                    if constexpr (BM > 2) Q2_GEMV_HI(2, d_grp2, acc2);

                    pw_cur = pw_nxt;
                    qs_cur = qs_nxt;
                    qb_cur = qb_nxt;
                }
            }
#undef Q2_GEMV_LO
#undef Q2_GEMV_HI

            acc0 += simd_shuffle_xor(acc0, ushort(1));
            acc0 += simd_shuffle_xor(acc0, ushort(2));
            acc0 += simd_shuffle_xor(acc0, ushort(4));
            if constexpr (BM > 1) {
                acc1 += simd_shuffle_xor(acc1, ushort(1));
                acc1 += simd_shuffle_xor(acc1, ushort(2));
                acc1 += simd_shuffle_xor(acc1, ushort(4));
            }
            if constexpr (BM > 2) {
                acc2 += simd_shuffle_xor(acc2, ushort(1));
                acc2 += simd_shuffle_xor(acc2, ushort(2));
                acc2 += simd_shuffle_xor(acc2, ushort(4));
            }

            bool masked = false;
            if (lk == 0 && live_n) {
                if (has_mask) masked = (b.qs__op_mask[n] != 0u);
            }
            const bool active = (lk == 0) && live_n && !masked;
            const int tg_row32 = int(sgi) * ROWS_SG + row_in_sg;
            if (lk == 0) {
#define Q2_GEMV_STORE_TG(M_, ACC_)                                                   \
                do {                                                                 \
                    float val_ = -INFINITY;                                          \
                    int idx_ = VOCAB;                                                \
                    if (active) {                                                    \
                        const float cval_ = float(bfloat((ACC_)));                   \
                        const bool fin_ = qs_q2_lm_detail::Q2FiniteBits::is_finite(cval_); \
                        val_ = fin_ ? cval_ : INFINITY;                              \
                        idx_ = fin_ ? n : -1;                                        \
                    }                                                                \
                    sm.tg_v[(M_) * ROWS_PASS + tg_row32] = val_;                     \
                    sm.tg_i[(M_) * ROWS_PASS + tg_row32] = idx_;                     \
                } while (0)
                Q2_GEMV_STORE_TG(0, acc0);
                if constexpr (BM > 1) Q2_GEMV_STORE_TG(1, acc1);
                if constexpr (BM > 2) Q2_GEMV_STORE_TG(2, acc2);
#undef Q2_GEMV_STORE_TG
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (int(sgi) < BM) {
                const int m = int(sgi);
                float v = sm.tg_v[m * ROWS_PASS + int(lane)];
                int id = sm.tg_i[m * ROWS_PASS + int(lane)];
                if constexpr (NEED_LSE) {
                    const float pmax = simd_max(v);
                    const float psum = simd_sum((isfinite(v) && isfinite(pmax)) ? exp(v - pmax) : 0.0f);
                    if (isfinite(pmax) && psum > 0.0f) {
                        if (acc_max_0 == -INFINITY) {
                            acc_max_0 = pmax;
                            acc_sum_0 = psum;
                        } else if (pmax > acc_max_0) {
                            acc_sum_0 = acc_sum_0 * exp(acc_max_0 - pmax) + psum;
                            acc_max_0 = pmax;
                        } else {
                            acc_sum_0 += psum * exp(pmax - acc_max_0);
                        }
                    }
                }
                if (pass == 0) {
                    for (uint kb = 2u; kb <= 32u; kb <<= 1) {
                        for (uint jb = kb >> 1; jb > 0u; jb >>= 1) {
                            const float ov = simd_shuffle_xor(v, ushort(jb));
                            const int oi = simd_shuffle_xor(id, ushort(jb));
                            const bool want_hi = ((lane & kb) == 0u) ^ ((lane & jb) != 0u);
                            const bool o_gt = (ov > v) || (ov == v && oi < id);
                            if (o_gt == want_hi) { v = ov; id = oi; }
                        }
                    }
                    top_v_0 = v;
                    top_i_0 = id;
                } else {
                    for (uint kb = 2u; kb <= 32u; kb <<= 1) {
                        for (uint jb = kb >> 1; jb > 0u; jb >>= 1) {
                            const float ov = simd_shuffle_xor(v, ushort(jb));
                            const int oi = simd_shuffle_xor(id, ushort(jb));
                            const bool want_hi = ((lane & kb) != 0u) ^ ((lane & jb) != 0u);
                            const bool o_gt = (ov > v) || (ov == v && oi < id);
                            if (o_gt == want_hi) { v = ov; id = oi; }
                        }
                    }
                    float mv = top_v_0;
                    int mi = top_i_0;
                    if (v > mv || (v == mv && id < mi)) { mv = v; mi = id; }
                    for (uint jb = 16u; jb > 0u; jb >>= 1) {
                        const float ov = simd_shuffle_xor(mv, ushort(jb));
                        const int oi = simd_shuffle_xor(mi, ushort(jb));
                        const bool want_hi = ((lane & jb) == 0u);
                        const bool o_gt = (ov > mv) || (ov == mv && oi < mi);
                        if (o_gt == want_hi) { mv = ov; mi = oi; }
                    }
                    top_v_0 = mv;
                    top_i_0 = mi;
                }
            }
            if (pass + 1 < N_PASSES) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
#undef Q2_DECODE16

        if (int(sgi) < BM) {
            const size_t ms_idx = size_t(sgi) * size_t(NUM_TGS) + size_t(tgid);
            const bool is_nf = (as_type<uint>(top_v_0) == 0x7F800000u);
            if constexpr (NEED_LSE) {
                if (lane == 0u) {
                    b.qs__op_out_max[ms_idx] = is_nf ? NAN : acc_max_0;
                    b.qs__op_out_sum[ms_idx] = is_nf ? NAN : acc_sum_0;
                }
            }
            if (lane < uint(TOP_K_P1)) {
                const size_t base_k = ms_idx * size_t(TOP_K_P1);
                b.qs__op_out_v[base_k + size_t(lane)] = is_nf ? NAN : top_v_0;
                b.qs__op_out_i[base_k + size_t(lane)] = (!is_nf && qs_q2_lm_detail::Q2FiniteBits::is_finite(top_v_0)) ? top_i_0 : VOCAB;
            }
        }
        }
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

// =============================================================================
// Core 4: Q2Top32RerankBlkCore (`L115`/`L124`/`L153`/`L155` served + F5b f16)
// =============================================================================
struct Q2Top32RerankBlkCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        typedef typename Binding::in_t::Impl Loader;
        if constexpr (Loader::kIsExt) {
            return Loader::kSmemBytes;
        } else {
            return Loader::kNeedLse ? 2512u : 1152u;
        }
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Loader, uint TOPK32, typename RerankLseSmem, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_rerank_body(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
        using namespace metal;
        constexpr bool NEED_LSE = Loader::kNeedLse;
        constexpr bool IS_BF16 = Loader::kIsBf16;
        constexpr uint TG_SIZE = 256u;
        constexpr uint SIMD_SIZE = 32u;
        constexpr uint NSIMD = TG_SIZE / SIMD_SIZE; // 8
        constexpr uint PB = (NSIMD * TOPK32) / SIMD_SIZE; // 8 or 4

        const int VOCAB = Loader::vocab(p);
        const int NUM_TGS = Loader::num_tgs(p);
        const int N_TOT = Loader::n_tot(p);
        const int K = Loader::k_dim(p);
        const int TOPK = Loader::topk(p);
        const int TOP_K_P1 = Loader::topk_p1();
        const bool is_row = Loader::is_row();
        const uint m = uint(QS_BLOCK_IDX_Y());
        const uint tid = uint(QS_HW_WARP_ID()) * 32u + uint(QS_HW_LANE_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        const uint sgi = uint(QS_HW_WARP_ID());
        const size_t row_off = size_t(m) * size_t(NUM_TGS);

        threadgroup float* sc_v = reinterpret_cast<threadgroup float*>(smem_raw);
        threadgroup int* sc_i = reinterpret_cast<threadgroup int*>(sc_v + NSIMD * TOPK32);
        threadgroup int* tg_cand_ids = sc_i + NSIMD * TOPK32;
        threadgroup float* tg_h8_v = reinterpret_cast<threadgroup float*>(tg_cand_ids + TOPK32);

        if constexpr (NEED_LSE) {
            threadgroup RerankLseSmem& sml = *reinterpret_cast<threadgroup RerankLseSmem*>(smem_raw);
            float cur_m = -INFINITY;
            float cur_s = 0.0f;
            for (uint col = tid; col < uint(NUM_TGS); col += TG_SIZE) {
                const size_t ms_idx = row_off + size_t(col);
                const float bm = b.qs__op_out_max[ms_idx];
                const float bs = b.qs__op_out_sum[ms_idx];
                if (qs_q2_lm_detail::Q2FiniteBits::is_finite(bm) && qs_q2_lm_detail::Q2FiniteBits::is_finite(bs)) {
                    if (bs > 0.0f) {
                        if (cur_m == -INFINITY) {
                            cur_m = bm;
                            cur_s = bs;
                        } else if (bm > cur_m) {
                            cur_s = cur_s * exp(cur_m - bm) + bs;
                            cur_m = bm;
                        } else {
                            cur_s += bs * exp(bm - cur_m);
                        }
                    }
                } else if (as_type<uint>(bm) != 0xFF800000u || !qs_q2_lm_detail::Q2FiniteBits::is_finite(bs)) {
                    cur_m = INFINITY;
                }
            }
            const float sg_m = simd_max(cur_m);
            const float sg_s = simd_sum((isfinite(cur_m) && isfinite(sg_m)) ? (cur_s * exp(cur_m - sg_m)) : 0.0f);
            if (lane == 0u) {
                sml.tg_m[sgi] = sg_m;
                sml.tg_s[sgi] = sg_s;
            }
        }

        // 2. Stride over Pass 1 candidates keeping sorted top-8 in scalar SSA registers (0 allocas).
        float lv0 = -INFINITY, lv1 = -INFINITY, lv2 = -INFINITY, lv3 = -INFINITY;
        float lv4 = -INFINITY, lv5 = -INFINITY, lv6 = -INFINITY, lv7 = -INFINITY;
        int li0 = VOCAB, li1 = VOCAB, li2 = VOCAB, li3 = VOCAB;
        int li4 = VOCAB, li5 = VOCAB, li6 = VOCAB, li7 = VOCAB;
        const size_t cand_base = row_off * size_t(TOP_K_P1);
        const uint total_cands = uint(NUM_TGS) * uint(TOP_K_P1);
#define Q2_INS_SLOT(LV_, LI_)                                              \
        do {                                                               \
            const bool gt_ = (cv > (LV_)) || (cv == (LV_) && ci < (LI_));  \
            const float tv_ = (LV_);                                       \
            const int ti_ = (LI_);                                         \
            (LV_) = gt_ ? cv : tv_;                                        \
            (LI_) = gt_ ? ci : ti_;                                        \
            cv = gt_ ? tv_ : cv;                                           \
            ci = gt_ ? ti_ : ci;                                           \
        } while (0)
        for (uint i = tid; i < total_cands; i += TG_SIZE) {
            const float fv = b.qs__op_out_v[cand_base + size_t(i)];
            const int iv = b.qs__op_out_i[cand_base + size_t(i)];
            if (qs_q2_lm_detail::Q2FiniteBits::is_finite(fv) && uint(iv) < uint(VOCAB)) {
                if (fv > lv7 || (fv == lv7 && iv < li7)) {
                    float cv = fv;
                    int ci = iv;
                    Q2_INS_SLOT(lv0, li0); Q2_INS_SLOT(lv1, li1);
                    Q2_INS_SLOT(lv2, li2); Q2_INS_SLOT(lv3, li3);
                    Q2_INS_SLOT(lv4, li4); Q2_INS_SLOT(lv5, li5);
                    Q2_INS_SLOT(lv6, li6); Q2_INS_SLOT(lv7, li7);
                }
            } else if (qs_q2_lm_detail::Q2FiniteBits::is_nonfinite_payload(fv, iv, VOCAB)) {
                lv0 = INFINITY;
                li0 = -1;
            }
        }
#undef Q2_INS_SLOT

        // 3. Per-simdgroup top-TOPK32 extraction into TG memory.
        for (uint r = 0; r < TOPK32; ++r) {
            const float best = simd_max(lv0);
            const uint best_idu = simd_min((lv0 == best) ? uint(li0) : 0xFFFFFFFFu);
            const uint win = simd_min((lv0 == best && uint(li0) == best_idu) ? lane : 64u);
            if (lane == 0u) {
                sc_v[sgi * TOPK32 + r] = best;
                sc_i[sgi * TOPK32 + r] = isfinite(best) ? int(best_idu) : VOCAB;
            }
            if (lane == win) {
                lv0 = lv1; li0 = li1; lv1 = lv2; li1 = li2;
                lv2 = lv3; li2 = li3; lv3 = lv4; li3 = li4;
                lv4 = lv5; li4 = li5; lv5 = lv6; li5 = li6;
                lv6 = lv7; li6 = li7; lv7 = -INFINITY; li7 = VOCAB;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi == 0u) {
            float v2_0 = sc_v[0u * SIMD_SIZE + lane], v2_1 = sc_v[1u * SIMD_SIZE + lane];
            float v2_2 = sc_v[2u * SIMD_SIZE + lane], v2_3 = sc_v[3u * SIMD_SIZE + lane];
            float v2_4 = (PB > 4u) ? sc_v[4u * SIMD_SIZE + lane] : -INFINITY;
            float v2_5 = (PB > 5u) ? sc_v[5u * SIMD_SIZE + lane] : -INFINITY;
            float v2_6 = (PB > 6u) ? sc_v[6u * SIMD_SIZE + lane] : -INFINITY;
            float v2_7 = (PB > 7u) ? sc_v[7u * SIMD_SIZE + lane] : -INFINITY;
            int i2_0 = sc_i[0u * SIMD_SIZE + lane], i2_1 = sc_i[1u * SIMD_SIZE + lane];
            int i2_2 = sc_i[2u * SIMD_SIZE + lane], i2_3 = sc_i[3u * SIMD_SIZE + lane];
            int i2_4 = (PB > 4u) ? sc_i[4u * SIMD_SIZE + lane] : VOCAB;
            int i2_5 = (PB > 5u) ? sc_i[5u * SIMD_SIZE + lane] : VOCAB;
            int i2_6 = (PB > 6u) ? sc_i[6u * SIMD_SIZE + lane] : VOCAB;
            int i2_7 = (PB > 7u) ? sc_i[7u * SIMD_SIZE + lane] : VOCAB;

            uint tk2 = 0u;
            float bv2 = -INFINITY;
            int bi2 = VOCAB;
            uint bs2 = 0xFFFFFFFFu;
#define Q2_PICK_PB(T_, V_, I_)                                                           \
            do {                                                                         \
                if ((T_) < PB && ((tk2 & (1u << (T_))) == 0u)) {                         \
                    if ((V_) > bv2 || ((V_) == bv2 && (I_) < bi2)) {                     \
                        bv2 = (V_); bi2 = (I_); bs2 = (T_);                              \
                    }                                                                    \
                }                                                                        \
            } while (0)
            Q2_PICK_PB(0u, v2_0, i2_0); Q2_PICK_PB(1u, v2_1, i2_1);
            Q2_PICK_PB(2u, v2_2, i2_2); Q2_PICK_PB(3u, v2_3, i2_3);
            if constexpr (PB > 4u) {
                Q2_PICK_PB(4u, v2_4, i2_4); Q2_PICK_PB(5u, v2_5, i2_5);
                Q2_PICK_PB(6u, v2_6, i2_6); Q2_PICK_PB(7u, v2_7, i2_7);
            }
            for (uint r = 0; r < TOPK32; ++r) {
                const float best = simd_max(bv2);
                const uint best_idu = simd_min((bv2 == best) ? uint(bi2) : 0xFFFFFFFFu);
                if (bs2 != 0xFFFFFFFFu && bv2 == best && uint(bi2) == best_idu) {
                    tk2 |= (1u << bs2);
                    bv2 = -INFINITY; bi2 = VOCAB; bs2 = 0xFFFFFFFFu;
                    Q2_PICK_PB(0u, v2_0, i2_0); Q2_PICK_PB(1u, v2_1, i2_1);
                    Q2_PICK_PB(2u, v2_2, i2_2); Q2_PICK_PB(3u, v2_3, i2_3);
                    if constexpr (PB > 4u) {
                        Q2_PICK_PB(4u, v2_4, i2_4); Q2_PICK_PB(5u, v2_5, i2_5);
                        Q2_PICK_PB(6u, v2_6, i2_6); Q2_PICK_PB(7u, v2_7, i2_7);
                    }
                }
                if (lane == 0u) {
                    const bool is_nf = (as_type<uint>(best) == 0x7F800000u);
                    const bool valid = !is_nf && isfinite(best) && (best_idu < uint(VOCAB));
                    tg_cand_ids[r] = is_nf ? -1 : (valid ? int(best_idu) : VOCAB);
                    if constexpr (NEED_LSE) {
                        threadgroup RerankLseSmem& sml = *reinterpret_cast<threadgroup RerankLseSmem*>(smem_raw);
                        sml.tg_cand_q2[r] = valid ? best : -INFINITY;
                    }
                }
            }
#undef Q2_PICK_PB
        } else if constexpr (NEED_LSE) {
            if (sgi == 1u) {
                threadgroup RerankLseSmem& sml = *reinterpret_cast<threadgroup RerankLseSmem*>(smem_raw);
                const float tm = (lane < NSIMD) ? sml.tg_m[lane] : -INFINITY;
                const float ts = (lane < NSIMD) ? sml.tg_s[lane] : 0.0f;
                const float gm = simd_max(tm);
                const float gs = simd_sum((isfinite(tm) && isfinite(gm)) ? (ts * exp(tm - gm)) : 0.0f);
                if (lane == 0u) {
                    sml.tg_q2_gmax = gm;
                    sml.tg_q2_gsum = gs;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if constexpr (NEED_LSE) {
            if (sgi == 0u) {
                threadgroup RerankLseSmem& sml = *reinterpret_cast<threadgroup RerankLseSmem*>(smem_raw);
                const float q2v = sml.tg_cand_q2[lane];
                const float q2gm = sml.tg_q2_gmax;
                const float s32_q2 = simd_sum((isfinite(q2v) && isfinite(q2gm)) ? exp(q2v - q2gm) : 0.0f);
                if (lane == 0u) {
                    sml.tg_tail_q2 = max(0.0f, sml.tg_q2_gsum - s32_q2);
                }
            }
        }

        // Exact HINT8 block-256 evaluation of the TOPK32 candidate rows.
        constexpr int LPR = 16;
        constexpr int ROWS_SG = 2;
        const int nb = K / 256;
        const int row_in_sg = int(lane) / LPR;
        const int lk = int(lane) & (LPR - 1);

        constexpr int N_PASSES = int(TOPK32 / 16u);
        for (int pass = 0; pass < N_PASSES; ++pass) {
            const int r = pass * 16 + int(sgi) * ROWS_SG + row_in_sg;
            const int cand_id = tg_cand_ids[r];
            if (uint(cand_id) < uint(VOCAB)) {
                const device int8_t* w_row = b.qs__op_wq + size_t(cand_id) * size_t(K);
                float acc = 0.0f;
                for (int blk = 0; blk < nb; ++blk) {
                    const int k = blk * 256 + lk * 16;
                    const uint4 w4 = *reinterpret_cast<const device uint4*>(w_row + k);
                    const char4 c0 = as_type<char4>(w4.x);
                    const char4 c1 = as_type<char4>(w4.y);
                    const char4 c2 = as_type<char4>(w4.z);
                    const char4 c3 = as_type<char4>(w4.w);
                    const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
                    const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
                    const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
                    const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
                    float d;
                    if constexpr (IS_BF16) {
                        const device bfloat* x_rot_bf = reinterpret_cast<const device bfloat*>(b.qs__op_x_rot);
                        const device metal::vec<bfloat, 4>* xp = reinterpret_cast<const device metal::vec<bfloat, 4>*>(
                            x_rot_bf + size_t(m) * size_t(K) + size_t(k));
                        d = dot(float4(xp[0]), w0) + dot(float4(xp[1]), w1)
                          + dot(float4(xp[2]), w2) + dot(float4(xp[3]), w3);
                    } else {
                        const device half* x_rot = reinterpret_cast<const device half*>(b.qs__op_x_rot);
                        const device half4* xp = reinterpret_cast<const device half4*>(
                            x_rot + size_t(m) * size_t(K) + size_t(k));
                        d = dot(float4(xp[0]), w0) + dot(float4(xp[1]), w1)
                          + dot(float4(xp[2]), w2) + dot(float4(xp[3]), w3);
                    }
                    const float ws_cur = is_row
                        ? float(b.qs__op_ws[size_t(cand_id)])
                        : float(b.qs__op_ws[size_t(blk) * size_t(N_TOT) + size_t(cand_id)]);
                    acc = fma(d, ws_cur, acc);
                }
#pragma clang loop unroll(full)
                for (ushort off = 1; off < ushort(LPR); off <<= 1) {
                    acc += simd_shuffle_xor(acc, off);
                }
                if (lk == 0) {
                    const float cval = Loader::round_score(acc, p);
                    tg_h8_v[r] = qs_q2_lm_detail::Q2FiniteBits::is_finite(cval) ? cval : INFINITY;
                }
            } else {
                if (lk == 0) tg_h8_v[r] = (cand_id < 0) ? INFINITY : -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi != 0u) return;

        float v = (lane < TOPK32) ? tg_h8_v[lane] : -INFINITY;
        int id = (lane < TOPK32) ? tg_cand_ids[lane] : VOCAB;
        if constexpr (NEED_LSE) {
            threadgroup RerankLseSmem& sml = *reinterpret_cast<threadgroup RerankLseSmem*>(smem_raw);
            const float h8_max = simd_max(v);
            const float q2_gm = sml.tg_q2_gmax;
            if (as_type<uint>(h8_max) == 0x7F800000u || as_type<uint>(q2_gm) == 0x7F800000u) {
                if (lane == 0u) {
                    for (int r = 0; r < TOPK; ++r) {
                        const size_t out_at = size_t(m) * size_t(TOPK) + size_t(r);
                        b.qs__op_top_ids[out_at] = VOCAB;
                        b.qs__op_top_lps[out_at] = NAN;
                    }
                }
                return;
            }
            const float s32_h8 = simd_sum((isfinite(v) && isfinite(h8_max)) ? exp(v - h8_max) : 0.0f);
            const float tail_rel = (isfinite(q2_gm) && isfinite(h8_max)) ? (sml.tg_tail_q2 * exp(q2_gm - h8_max)) : 0.0f;
            const float z_tot = s32_h8 + tail_rel;
            const float lse = (h8_max > -INFINITY && z_tot > 0.0f) ? (h8_max + log(z_tot)) : 0.0f;

            for (int r = 0; r < TOPK; ++r) {
                const float best = simd_max(v);
                const uint best_idu = simd_min((v == best) ? uint(id) : 0xFFFFFFFFu);
                const uint win = simd_min((v == best && uint(id) == best_idu) ? lane : 64u);
                if (lane == 0u) {
                    const size_t out_at = size_t(m) * size_t(TOPK) + size_t(r);
                    b.qs__op_top_ids[out_at] = (best > -INFINITY && h8_max > -INFINITY && best_idu < uint(VOCAB)) ? int(best_idu) : 0;
                    b.qs__op_top_lps[out_at] = (best > -INFINITY && h8_max > -INFINITY) ? (best - lse) : -INFINITY;
                }
                if (lane == win) {
                    v = -INFINITY;
                    id = VOCAB;
                }
            }
        } else {
            const float best = simd_max(v);
            const uint best_idu = simd_min((v == best) ? uint(id) : 0xFFFFFFFFu);
            if (lane == 0u) {
                if (as_type<uint>(best) == 0x7F800000u) {
                    b.qs__op_top_ids[m] = VOCAB;
                } else {
                    b.qs__op_top_ids[m] = (qs_q2_lm_detail::Q2FiniteBits::is_finite(best) && best_idu < uint(VOCAB)) ? int(best_idu) : 0;
                }
            }
        }
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t::Impl Loader;
        constexpr uint NSIMD = 8u;
        struct RerankLseSmem {
            float sc_v[NSIMD * 32];
            int sc_i[NSIMD * 32];
            int tg_cand_ids[32];
            float tg_h8_v[32];
            float tg_cand_q2[32];
            float tg_m[NSIMD];
            float tg_s[NSIMD];
            float tg_q2_gmax;
            float tg_q2_gsum;
            float tg_tail_q2;
            float pad;
        };
        struct RerankNoLseK16Smem {
            float sc_v[NSIMD * 16];
            int sc_i[NSIMD * 16];
            int tg_cand_ids[16];
            float tg_h8_v[16];
        };
        static_assert(sizeof(RerankLseSmem) == 2512u, "RerankLseSmem size");
        static_assert(sizeof(RerankNoLseK16Smem) == 1152u, "RerankNoLseK16Smem size");

        run_rerank_body<Loader, uint(Loader::kRerankK), RerankLseSmem>(b, p, smem_raw QS_METAL_MIN_PASS_ATTRS);
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // QS_Q2_LM_HEAD_CORE_QKH_HPP


// SPDX-License-Identifier: Apache-2.0
// AUTO-GENERATED by quickgroup-fusion from Zig comptime KernelNode graph `nax_int8_f5b_s15_gemv_wide_nolse` (backend=metal).
// MathOrder selector: .fast_lossless (no precision or bit-exact claim).

namespace qs_hooks {
struct Q2GemvExtWideNoLseLoader;
#ifndef QS_NODE_CTX__Q2GemvExtWideNoLseLoader__DEFINED
#define QS_NODE_CTX__Q2GemvExtWideNoLseLoader__DEFINED
struct Q2GemvExtWideNoLseLoader__Ctx {
    qs_u32 row_idx;
    qs_u32 col_idx;
    QS_GLOBAL_CONST_PTR(qs_f16) qs__op_x_rot;
    QS_GLOBAL_CONST_PTR(qs_u8) qs__op_wq_q2;
    QS_GLOBAL_CONST_PTR(qs_f16) qs__op_ws_q2;
    QS_GLOBAL_CONST_PTR(qs_f16) qs__op_wb_q2;
    QS_GLOBAL_CONST_PTR(qs_u8) qs__op_mask;
};
#endif
} // namespace qs_hooks
namespace qs_hooks {
struct Q2G64Pass1Store;
#ifndef QS_NODE_CTX__Q2G64Pass1Store__DEFINED
#define QS_NODE_CTX__Q2G64Pass1Store__DEFINED
struct Q2G64Pass1Store__Ctx {
    qs_u32 row_idx;
    qs_u32 col_idx;
    QS_GLOBAL_PTR(float) qs__op_out_v;
    QS_GLOBAL_PTR(qs_i32) qs__op_out_i;
};
#endif
} // namespace qs_hooks

namespace qs_gen__nax_int8_f5b_s15_gemv_wide_nolse__metal {

struct Params {
    qs_u32 qs__op_m_rows;
    qs_u32 qs__op_softcap_bits;
    qs_u32 qs__op_inv_softcap_bits;
};
QS_STATIC_ASSERT(sizeof(Params) == 12u, "Params size mismatch vs Zig HostParams");
QS_STATIC_ASSERT(alignof(Params) == 4u, "Params align mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_m_rows) == 0u, "Params.m_rows offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_softcap_bits) == 4u, "Params.softcap_bits offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_inv_softcap_bits) == 8u, "Params.inv_softcap_bits offset mismatch vs Zig HostParams");

struct BindingSlots {
    QS_STATIC_CONSTEXPR qs_u32 slot__x_rot = 0u;
    QS_STATIC_CONSTEXPR qs_u32 slot__wq_q2 = 1u;
    QS_STATIC_CONSTEXPR qs_u32 slot__ws_q2 = 2u;
    QS_STATIC_CONSTEXPR qs_u32 slot__wb_q2 = 3u;
    QS_STATIC_CONSTEXPR qs_u32 slot__mask = 4u;
    QS_STATIC_CONSTEXPR qs_u32 slot__out_v = 5u;
    QS_STATIC_CONSTEXPR qs_u32 slot__out_i = 6u;
    QS_STATIC_CONSTEXPR qs_u32 slot_params = 7u;
    QS_STATIC_CONSTEXPR qs_u32 buffer_count = 7u;
};

struct Bindings {
    QS_GLOBAL_CONST_PTR(qs_f16) qs__op_x_rot;
    QS_GLOBAL_CONST_PTR(qs_u8) qs__op_wq_q2;
    QS_GLOBAL_CONST_PTR(qs_f16) qs__op_ws_q2;
    QS_GLOBAL_CONST_PTR(qs_f16) qs__op_wb_q2;
    QS_GLOBAL_CONST_PTR(qs_u8) qs__op_mask;
    QS_GLOBAL_PTR(float) qs__op_out_v;
    QS_GLOBAL_PTR(qs_i32) qs__op_out_i;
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
// Node: nax_int8_f5b_s15_gemv_wide_nolse_loader (granularity=.row_segment)
template <typename Qs__HookT>
struct Q2GemvExtWideNoLseLoader__CheckSig {
    typedef float (*qs__expected_fn_t)(const ::qs_hooks::Q2GemvExtWideNoLseLoader__Ctx&);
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
    QS_STATIC_ASSERT(qs__complete, "nax_int8_f5b_s15_gemv_wide_nolse_loader: non-element HookT must be a complete type");
    QS_STATIC_ASSERT(!qs__has_apply || qs__sig_ok, "nax_int8_f5b_s15_gemv_wide_nolse_loader: non-element HookT::apply signature mismatch vs matched TypePair");
    QS_STATIC_CONSTEXPR bool ok = qs__complete && (!qs__has_apply || qs__sig_ok);
};

// Node: nax_int8_f5b_s15_gemv_wide_nolse_store (granularity=.row_segment)
template <typename Qs__HookT>
struct Q2G64Pass1Store__CheckSig {
    typedef float (*qs__expected_fn_t)(float, const ::qs_hooks::Q2G64Pass1Store__Ctx&);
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
    QS_STATIC_ASSERT(qs__complete, "nax_int8_f5b_s15_gemv_wide_nolse_store: non-element HookT must be a complete type");
    QS_STATIC_ASSERT(!qs__has_apply || qs__sig_ok, "nax_int8_f5b_s15_gemv_wide_nolse_store: non-element HookT::apply signature mismatch vs matched TypePair");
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
    ::qs_hooks::Q2GemvExtWideNoLseLoader,
    ::qs_hooks::Q2G64Pass1Store
> InstBinding;

struct Binding {
    typedef ::qs_gen__nax_int8_f5b_s15_gemv_wide_nolse__metal::Coord Coord;
    typedef ::qs_gen__nax_int8_f5b_s15_gemv_wide_nolse__metal::Bindings Bindings;
    typedef ::qs_gen__nax_int8_f5b_s15_gemv_wide_nolse__metal::Params Params;
    typedef InstBinding::src_index_t src_index_t;
    typedef InstBinding::dst_index_t dst_index_t;
    typedef InstBinding::in_t in_t;
    typedef InstBinding::store_t store_t;
    template <typename Qs__T, typename> struct qs__defer { typedef Qs__T type; };
#ifdef QS_HOST_ABI_CHECK
    template <typename Qs__Dummy = void>
    struct VerifyHooks {
        QS_STATIC_CONSTEXPR bool ok =
            Q2GemvExtWideNoLseLoader__CheckSig<typename qs__defer<::qs_hooks::Q2GemvExtWideNoLseLoader, Qs__Dummy>::type>::ok &&
            Q2G64Pass1Store__CheckSig<typename qs__defer<::qs_hooks::Q2G64Pass1Store, Qs__Dummy>::type>::ok;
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
        ::qs_hooks::Q2GemvExtWideNoLseLoader__Ctx qs__ctx_0;
        qs__ctx_0.row_idx = qs__c.row_idx;
        qs__ctx_0.col_idx = qs__c.col_idx;
        qs__ctx_0.qs__op_x_rot = qs__b.qs__op_x_rot;
        qs__ctx_0.qs__op_wq_q2 = qs__b.qs__op_wq_q2;
        qs__ctx_0.qs__op_ws_q2 = qs__b.qs__op_ws_q2;
        qs__ctx_0.qs__op_wb_q2 = qs__b.qs__op_wb_q2;
        qs__ctx_0.qs__op_mask = qs__b.qs__op_mask;
        const float qs__v_0 = qs__defer<::qs_hooks::Q2GemvExtWideNoLseLoader, Qs__Params>::type::apply(qs__ctx_0);
        return qs__v_0;
    }
    template <typename Qs__Params = Params>
    static QS_DEVICE QS_FORCEINLINE float eval_store(float qs__in, QS_CONST_REF(Bindings) qs__b, QS_PARAM_REF(Qs__Params) qs__p, QS_CONST_REF(Coord) qs__c) {
        (void)qs__b;
        (void)qs__p;
        (void)qs__c;
        ::qs_hooks::Q2G64Pass1Store__Ctx qs__ctx_0;
        qs__ctx_0.row_idx = qs__c.row_idx;
        qs__ctx_0.col_idx = qs__c.col_idx;
        qs__ctx_0.qs__op_out_v = qs__b.qs__op_out_v;
        qs__ctx_0.qs__op_out_i = qs__b.qs__op_out_i;
        const float qs__v_0 = qs__defer<::qs_hooks::Q2G64Pass1Store, Qs__Params>::type::apply(qs__in, qs__ctx_0);
        return qs__v_0;
    }
    template <typename Qs__Params = Params, typename... Qs__Args>
    static QS_DEVICE QS_FORCEINLINE void call_store(QS_CONST_REF(Bindings) qs__b, QS_PARAM_REF(Qs__Params) qs__p, QS_CONST_REF(Coord) qs__c, Qs__Args... qs__args) {
        (void)qs__b;
        (void)qs__p;
        (void)qs__c;
        ::qs_hooks::Q2G64Pass1Store__Ctx qs__ctx;
        qs__ctx.row_idx = qs__c.row_idx;
        qs__ctx.col_idx = qs__c.col_idx;
        qs__ctx.qs__op_out_v = qs__b.qs__op_out_v;
        qs__ctx.qs__op_out_i = qs__b.qs__op_out_i;
        qs__defer<::qs_hooks::Q2G64Pass1Store, Qs__Params>::type::apply(qs__args..., qs__ctx);
    }
};

} // namespace qs_gen__nax_int8_f5b_s15_gemv_wide_nolse__metal

#define QS_ARGS__nax_int8_f5b_s15_gemv_wide_nolse__metal \
    QS_BUF_IN(qs_f16, qs__op_x_rot, 0), \
    QS_BUF_IN(qs_u8, qs__op_wq_q2, 1), \
    QS_BUF_IN(qs_f16, qs__op_ws_q2, 2), \
    QS_BUF_IN(qs_f16, qs__op_wb_q2, 3), \
    QS_BUF_IN(qs_u8, qs__op_mask, 4), \
    QS_BUF_OUT(float, qs__op_out_v, 5), \
    QS_BUF_OUT(qs_i32, qs__op_out_i, 6), \
    QS_PARAM(::qs_gen__nax_int8_f5b_s15_gemv_wide_nolse__metal::Params, qs__params, 7)

#ifdef QS_HOST_ABI_CHECK
namespace qs_gen__nax_int8_f5b_s15_gemv_wide_nolse__metal {
static inline void verify_row_abi(QS_ARGS__nax_int8_f5b_s15_gemv_wide_nolse__metal) {
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__nax_int8_f5b_s15_gemv_wide_nolse__metal::Params::qs__op_m_rows), qs_u32>::value), "m_rows: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__nax_int8_f5b_s15_gemv_wide_nolse__metal::Params::qs__op_softcap_bits), qs_u32>::value), "softcap_bits: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__nax_int8_f5b_s15_gemv_wide_nolse__metal::Params::qs__op_inv_softcap_bits), qs_u32>::value), "inv_softcap_bits: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_x_rot), const qs_f16*>::value), "x_rot: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_f5b_s15_gemv_wide_nolse__metal::BindingSlots::slot__x_rot == 0u, "x_rot: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_x_rot;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_wq_q2), const qs_u8*>::value), "wq_q2: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_f5b_s15_gemv_wide_nolse__metal::BindingSlots::slot__wq_q2 == 1u, "wq_q2: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_wq_q2;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_ws_q2), const qs_f16*>::value), "ws_q2: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_f5b_s15_gemv_wide_nolse__metal::BindingSlots::slot__ws_q2 == 2u, "ws_q2: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_ws_q2;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_wb_q2), const qs_f16*>::value), "wb_q2: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_f5b_s15_gemv_wide_nolse__metal::BindingSlots::slot__wb_q2 == 3u, "wb_q2: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_wb_q2;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_mask), const qs_u8*>::value), "mask: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_f5b_s15_gemv_wide_nolse__metal::BindingSlots::slot__mask == 4u, "mask: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_mask;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_out_v), float*>::value), "out_v: buffer_wo must be writable");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_f5b_s15_gemv_wide_nolse__metal::BindingSlots::slot__out_v == 5u, "out_v: buffer_wo slot must be dense 0..N-1");
    (void)qs__op_out_v;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_out_i), qs_i32*>::value), "out_i: buffer_wo must be writable");
    QS_STATIC_ASSERT(::qs_gen__nax_int8_f5b_s15_gemv_wide_nolse__metal::BindingSlots::slot__out_i == 6u, "out_i: buffer_wo slot must be dense 0..N-1");
    (void)qs__op_out_i;
    QS_STATIC_ASSERT(::qs_gen__nax_int8_f5b_s15_gemv_wide_nolse__metal::BindingSlots::slot_params == 7u, "Params slot must equal buffer_count");
    (void)qs__params;
}
} // namespace qs_gen__nax_int8_f5b_s15_gemv_wide_nolse__metal
#endif // QS_HOST_ABI_CHECK

// SPDX-License-Identifier: Apache-2.0
// AUTO-GENERATED portable device kernel for `nax_int8_f5b_s15_gemv_wide_nolse` (backend=metal, order=.fast_lossless).

QS_KERNEL qs_fus__nax_int8_f5b_s15_gemv_wide_nolse(
    QS_ARGS__nax_int8_f5b_s15_gemv_wide_nolse__metal
    QS_METAL_MIN_ATTRS
) {
    ::qs_gen__nax_int8_f5b_s15_gemv_wide_nolse__metal::Bindings qs__b = { qs__op_x_rot, qs__op_wq_q2, qs__op_ws_q2, qs__op_wb_q2, qs__op_mask, qs__op_out_v, qs__op_out_i };
    QS_SHARED(qs_u8, qs__tg_smem, 3072u) __attribute__((aligned(16)));
    ::qs_cores::Q2G64GemvTop32Core::template run<::qs_gen__nax_int8_f5b_s15_gemv_wide_nolse__metal::Binding>(qs__b, qs__params, qs__tg_smem QS_METAL_MIN_PASS_ATTRS);
}

