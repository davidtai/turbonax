// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2023-2026 Apple Inc.
// Adapted from Apple MLX steel/{attn,gemm}/nax.h and steel/utils/integral_constant.h (MIT, see LICENSE-MIT and NOTICE)
// via oMLX (https://github.com/jundot/omlx, Apache-2.0).
// Generic Apple Metal 4.0 NAX 16x16 cooperative tile primitives and KGDAG tile prologue hooks.
// Assembled after `qs_kernel.h` by `turbonax-fusion-gen`.

#ifndef QS_ATTN_TILES_QKH_HPP
#define QS_ATTN_TILES_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#define QS_ATTN_CONST static constant constexpr const
#define QS_ATTN_UNROLL _Pragma("clang loop unroll(full)")
#define QS_ATTN_NO_UNROLL _Pragma("clang loop unroll(disable)")
#ifndef QS_LOG2E_F
#define QS_LOG2E_F 1.44269504088896340736f
#endif
#define QS_ATTN_LOG2E_F QS_LOG2E_F

// Safe iteration over valid cooperative-tensor elements owned by the current thread.
#define QS_ATTN_FOR_HELD(c, i, row, col)                                                     \
  for (ushort i = 0, i##_cap = ushort((c).get_capacity()); i < i##_cap; ++i)                 \
    if ((c).is_valid_element(i))                                                             \
      for (bool i##_go = true; i##_go; i##_go = false)                                       \
        for (const auto i##_ids = (c).get_multidimensional_index(i); i##_go; i##_go = false) \
          for (const int col = int(i##_ids[0]), row = int(i##_ids[1]); i##_go; i##_go = false)

#define QS_ATTN_FOR_HELD_V(c, i)                                                \
  for (ushort i = 0, i##_cap = ushort((c).get_capacity()); i < i##_cap; ++i)    \
    if ((c).is_valid_element(i))

namespace qs_attn {

using namespace metal;
using namespace mpp::tensor_ops;

static QS_DEVICE QS_FORCEINLINE int64_t unpack_i64(qs_u32 lo, qs_u32 hi) {
  return (int64_t)(((uint64_t)hi << 32u) | (uint64_t)lo);
}

template <typename T>
METAL_FUNC constexpr T finite_min() {
  return metal::numeric_limits<T>::lowest();
}

template <typename T>
struct pointer_element {};
template <typename T>
struct pointer_element<thread T*> {
  using type = remove_cv_t<T>;
};
template <typename T>
struct pointer_element<device T*> {
  using type = remove_cv_t<T>;
};
template <typename T>
struct pointer_element<constant T*> {
  using type = remove_cv_t<T>;
};
template <typename T>
struct pointer_element<threadgroup T*> {
  using type = remove_cv_t<T>;
};
template <typename T>
using pointer_element_t = typename pointer_element<remove_cv_t<T>>::type;

template <typename T, T v>
struct integral_constant {
  static constexpr constant T value = v;
  using value_type = T;
  using type = integral_constant;

  METAL_FUNC constexpr operator value_type() const thread noexcept {
    return value;
  }
};

template <bool B>
using bool_constant = integral_constant<bool, B>;
using true_type = bool_constant<true>;
using false_type = bool_constant<false>;

template <int val>
using Int = integral_constant<int, val>;

#define QS_ATTN_CONST_BINOP(__op__, __operator__)           \
  template <typename T, T tv, typename U, U uv>             \
  METAL_FUNC constexpr auto __operator__(                   \
      integral_constant<T, tv>, integral_constant<U, uv>) { \
    constexpr auto res = tv __op__ uv;                      \
    using res_t = metal::remove_addrspace_t<decltype(res)>; \
    return integral_constant<res_t, res>{};                 \
  }

QS_ATTN_CONST_BINOP(+, operator+);
QS_ATTN_CONST_BINOP(-, operator-);
QS_ATTN_CONST_BINOP(*, operator*);
QS_ATTN_CONST_BINOP(/, operator/);

#undef QS_ATTN_CONST_BINOP

template <int start, int stop, int step, typename F>
QS_FORCEINLINE constexpr void const_for_loop(F f) {
  if constexpr (start < stop) {
    constexpr auto idx = Int<start>{};
    f(idx);
    const_for_loop<start + step, stop, step, F>(f);
  }
}

struct MaxOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return metal::max(x, y);
  }
};

struct SumOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return x + y;
  }
};

struct MulOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    return x * y;
  }
};

struct Exp2SubOp {
  template <typename T>
  METAL_FUNC static constexpr T apply(T x, T y) {
    static_assert(metal::is_same_v<T, float>, "Exp2SubOp requires float tile (metal::fast::exp2)");
    // Guard on score `x`, not row max `y`: when every visible score is `NaN`, `metal::max(NaN, -FLT_MAX)`
    // leaves `y == -FLT_MAX <= -1e30f`, so guarding on `y` would swallow `x == NaN` into `0.0f`.
    return (x <= T(-1e30f)) ? T(0) : T(metal::fast::exp2(float(x - y)));
  }
};

struct BaseNAXFrag {
  QS_ATTN_CONST short kFragRows = 16;
  QS_ATTN_CONST short kFragCols = 16;
  QS_ATTN_CONST short kElemsPerFrag = (kFragRows * kFragCols) / 32;
  QS_ATTN_CONST short kElemRows = 2;
  QS_ATTN_CONST short kElemCols = 4;
  QS_ATTN_CONST short kElemRowsJump = 8;

  template <typename U>
  using dtype_frag_t = typename metal::vec<U, kElemsPerFrag>;

  METAL_FUNC static short2 get_coord() {
    const ushort simd_lane_id = __metal_get_thread_index_in_simdgroup(ushort());
    const short qid = simd_lane_id >> 2;
    const short fm = ((qid & 4) | ((simd_lane_id >> 1) & 3));
    const short fn = ((qid & 2) | (simd_lane_id & 1)) * 4;
    return short2{fn, fm};
  }

  template <
      typename T,
      typename SrcPtrType,
      typename StrX,
      typename StrY,
      typename OffX = Int<0>,
      typename OffY = Int<0>>
  METAL_FUNC static constexpr void load(
      thread dtype_frag_t<T>& dst,
      SrcPtrType src,
      StrX str_x,
      StrY str_y,
      OffX off_x = {},
      OffY off_y = {}) {
    const short2 sc = get_coord();
    src += sc.y * str_x + sc.x * str_y;
    QS_ATTN_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      const auto r = off_x + i * kElemRowsJump;
      const auto c = off_y;
      if constexpr (metal::is_same_v<StrY, Int<1>>) {
        QS_ATTN_UNROLL
        for (short j = 0; j < kElemCols; j++) {
          dst[i * kElemCols + j] = static_cast<T>(src[r * str_x + c + j]);
        }
      } else {
        QS_ATTN_UNROLL
        for (short j = 0; j < kElemCols; j++) {
          dst[i * kElemCols + j] =
              static_cast<T>(src[r * str_x + (c + j) * str_y]);
        }
      }
    }
  }

  template <
      typename T,
      typename SrcPtrType,
      typename StrX,
      typename StrY,
      typename LimX,
      typename OffX = Int<0>,
      typename OffY = Int<0>>
  METAL_FUNC static constexpr void load_rows(
      thread dtype_frag_t<T>& dst,
      SrcPtrType src,
      StrX str_x,
      StrY str_y,
      LimX lim_x,
      OffX off_x = {},
      OffY off_y = {}) {
    const short2 sc = get_coord();
    src += sc.y * str_x + sc.x * str_y;
    auto lx = lim_x - sc.y;
    QS_ATTN_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      const auto r = off_x + i * kElemRowsJump;
      const auto c = off_y;
      if (r < lx) {
        if constexpr (metal::is_same_v<StrY, Int<1>>) {
          QS_ATTN_UNROLL
          for (short j = 0; j < kElemCols; j++) {
            dst[i * kElemCols + j] = static_cast<T>(src[r * str_x + (c + j)]);
          }
        } else {
          QS_ATTN_UNROLL
          for (short j = 0; j < kElemCols; j++) {
            dst[i * kElemCols + j] =
                static_cast<T>(src[r * str_x + (c + j) * str_y]);
          }
        }
      } else {
        QS_ATTN_UNROLL
        for (short j = 0; j < kElemCols; j++) {
          dst[i * kElemCols + j] = T(0);
        }
      }
    }
  }

  template <
      typename T,
      typename DstPtrType,
      typename StrX,
      typename StrY,
      typename OffX = Int<0>,
      typename OffY = Int<0>>
  METAL_FUNC static constexpr void store(
      const thread dtype_frag_t<T>& src,
      DstPtrType dst,
      StrX str_x,
      StrY str_y,
      OffX off_x = {},
      OffY off_y = {}) {
    using U = pointer_element_t<DstPtrType>;
    const short2 sc = get_coord();
    dst += sc.y * str_x + sc.x * str_y;
    QS_ATTN_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      const auto r = off_x + i * kElemRowsJump;
      const auto c = off_y;
      if constexpr (metal::is_same_v<StrY, Int<1>>) {
        QS_ATTN_UNROLL
        for (short j = 0; j < kElemCols; j++) {
          dst[r * str_x + c + j] = static_cast<U>(src[i * kElemCols + j]);
        }
      } else {
        QS_ATTN_UNROLL
        for (short j = 0; j < kElemCols; j++) {
          dst[r * str_x + (c + j) * str_y] =
              static_cast<U>(src[i * kElemCols + j]);
        }
      }
    }
  }

  template <
      typename T,
      typename DstPtrType,
      typename StrX,
      typename StrY,
      typename LimX,
      typename OffX = Int<0>,
      typename OffY = Int<0>>
  METAL_FUNC static constexpr void store_rows(
      const thread dtype_frag_t<T>& src,
      DstPtrType dst,
      StrX str_x,
      StrY str_y,
      LimX lim_x,
      OffX off_x = {},
      OffY off_y = {}) {
    using U = pointer_element_t<DstPtrType>;
    const short2 sc = get_coord();
    dst += sc.y * str_x + sc.x * str_y;
    auto lx = lim_x - sc.y;
    QS_ATTN_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      const auto r = off_x + i * kElemRowsJump;
      const auto c = off_y;
      if (r < lx) {
        if constexpr (metal::is_same_v<StrY, Int<1>>) {
          QS_ATTN_UNROLL
          for (short j = 0; j < kElemCols; j++) {
            dst[r * str_x + c + j] = static_cast<U>(src[i * kElemCols + j]);
          }
        } else {
          QS_ATTN_UNROLL
          for (short j = 0; j < kElemCols; j++) {
            dst[r * str_x + (c + j) * str_y] =
                static_cast<U>(src[i * kElemCols + j]);
          }
        }
      }
    }
  }

  template <typename Op, typename T>
  METAL_FUNC static constexpr void row_reduce(
      thread const dtype_frag_t<T>& inp_vals,
      thread T* reduced_vals) {
    QS_ATTN_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      T thr_reduce = Op::apply(
          Op::apply(inp_vals[i * kElemCols + 0], inp_vals[i * kElemCols + 1]),
          Op::apply(inp_vals[i * kElemCols + 2], inp_vals[i * kElemCols + 3]));
      T qgr_reduce = simd_shuffle_xor(thr_reduce, ushort(1));
      qgr_reduce = Op::apply(thr_reduce, qgr_reduce);
      T sgr_reduce = simd_shuffle_xor(qgr_reduce, ushort(8));
      sgr_reduce = Op::apply(qgr_reduce, sgr_reduce);
      reduced_vals[i] = Op::apply(reduced_vals[i], sgr_reduce);
    }
  }

  template <typename Op, typename T>
  METAL_FUNC static constexpr void row_bin_op(
      thread dtype_frag_t<T>& inp_vals,
      thread T* row_vals) {
    QS_ATTN_UNROLL
    for (short i = 0; i < kElemRows; i++) {
      QS_ATTN_UNROLL
      for (short j = 0; j < kElemCols; j++) {
        inp_vals[i * kElemCols + j] =
            Op::apply(inp_vals[i * kElemCols + j], row_vals[i]);
      }
    }
  }

  template <
      typename CType,
      typename AType,
      typename BType,
      bool transpose_a = false,
      bool transpose_b = false>
  METAL_FUNC static constexpr void mma(
      thread dtype_frag_t<CType>& Cn0,
      thread dtype_frag_t<CType>& Cn1,
      const thread dtype_frag_t<AType>& A,
      metal::bool_constant<transpose_a>,
      const thread dtype_frag_t<BType>& Bn0,
      const thread dtype_frag_t<BType>& Bn1,
      metal::bool_constant<transpose_b>) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16,
        32,
        16,
        transpose_a,
        transpose_b,
        true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> gemm_op;
    auto ct_a =
        gemm_op.template get_left_input_cooperative_tensor<AType, BType, CType>();
    auto ct_b =
        gemm_op.template get_right_input_cooperative_tensor<AType, BType, CType>();
    auto ct_c = gemm_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>,
        CType>();
    QS_ATTN_UNROLL
    for (short i = 0; i < kElemsPerFrag; i++) ct_a[i] = A[i];
    QS_ATTN_UNROLL
    for (short i = 0; i < kElemsPerFrag; i++) {
      ct_b[i] = Bn0[i];
      ct_b[kElemsPerFrag + i] = Bn1[i];
    }
    QS_ATTN_UNROLL
    for (short i = 0; i < kElemsPerFrag; i++) {
      ct_c[i] = Cn0[i];
      ct_c[kElemsPerFrag + i] = Cn1[i];
    }
    gemm_op.run(ct_a, ct_b, ct_c);
    QS_ATTN_UNROLL
    for (short i = 0; i < kElemsPerFrag; i++) {
      Cn0[i] = ct_c[i];
      Cn1[i] = ct_c[kElemsPerFrag + i];
    }
  }
};

template <
    typename T,
    short kTileRows_,
    short kTileCols_,
    class NAXFrag_ = BaseNAXFrag>
struct NAXTile {
  using NAXFrag_t = NAXFrag_;
  using elem_type = T;

  QS_ATTN_CONST short kFragRows = NAXFrag_t::kFragRows;
  QS_ATTN_CONST short kFragCols = NAXFrag_t::kFragCols;
  QS_ATTN_CONST short kElemsPerFrag = NAXFrag_t::kElemsPerFrag;
  QS_ATTN_CONST short kTileRows = kTileRows_;
  QS_ATTN_CONST short kTileCols = kTileCols_;
  QS_ATTN_CONST short kRows = kTileRows * kFragRows;
  QS_ATTN_CONST short kCols = kTileCols * kFragCols;
  QS_ATTN_CONST short kNumFrags = kTileRows * kTileCols;
  QS_ATTN_CONST short kElemsPerTile = kNumFrags * kElemsPerFrag;
  QS_ATTN_CONST short kFragThrRows = NAXFrag_t::kElemRows;
  QS_ATTN_CONST short kFragThrCols = NAXFrag_t::kElemCols;
  QS_ATTN_CONST short kFragRowsJump = NAXFrag_t::kElemRowsJump;
  QS_ATTN_CONST short kRowsPerThread = kTileRows * NAXFrag_t::kElemRows;
  QS_ATTN_CONST short kColsPerThread = kTileCols * NAXFrag_t::kElemCols;

  typedef typename NAXFrag_t::template dtype_frag_t<T> frag_type;
  frag_type val_frags[kNumFrags];

  METAL_FUNC NAXTile() thread {}

  METAL_FUNC constexpr void clear() thread {
    QS_ATTN_UNROLL
    for (short i = 0; i < kNumFrags; ++i) val_frags[i] = frag_type(0);
  }

  METAL_FUNC constexpr thread frag_type& frag_at(const short i, const short j) thread {
    return val_frags[i * kTileCols + j];
  }

  METAL_FUNC constexpr const thread frag_type& frag_at(const short i, const short j) const thread {
    return val_frags[i * kTileCols + j];
  }

  template <int i, int j>
  METAL_FUNC constexpr thread frag_type& frag_at() thread {
    return val_frags[i * kTileCols + j];
  }

  template <int i, int j>
  METAL_FUNC constexpr const thread frag_type& frag_at() const thread {
    return val_frags[i * kTileCols + j];
  }

  METAL_FUNC thread elem_type* elems() thread {
    return reinterpret_cast<thread elem_type*>(val_frags);
  }

  METAL_FUNC const thread elem_type* elems() const thread {
    return reinterpret_cast<const thread elem_type*>(val_frags);
  }

  template <typename Op>
  METAL_FUNC void row_reduce(thread metal::vec<T, kRowsPerThread>& vals) const thread {
    auto vptr = (thread T*)(&vals);
    QS_ATTN_UNROLL
    for (short i = 0; i < kTileRows; ++i) {
      QS_ATTN_UNROLL
      for (short j = 0; j < kTileCols; ++j) {
        NAXFrag_t::template row_reduce<Op>(frag_at(i, j), &vptr[i * kFragThrRows]);
      }
    }
  }

  template <typename Op>
  METAL_FUNC void row_bin_op(thread metal::vec<T, kRowsPerThread>& vals) thread {
    auto vptr = (thread T*)(&vals);
    QS_ATTN_UNROLL
    for (short i = 0; i < kTileRows; ++i) {
      QS_ATTN_UNROLL
      for (short j = 0; j < kTileCols; ++j) {
        NAXFrag_t::template row_bin_op<Op>(frag_at(i, j), &vptr[i * kFragThrRows]);
      }
    }
  }

  template <typename U>
  METAL_FUNC void load(const device U* src, const int ld) thread {
    const_for_loop<0, kTileRows, 1>([&](auto idx_row) __attribute__((always_inline)) {
      const_for_loop<0, kTileCols, 1>([&](auto idx_col) __attribute__((always_inline)) {
        NAXFrag_t::load(
            frag_at<idx_row.value, idx_col.value>(),
            src,
            ld,
            Int<1>{},
            idx_row * Int<kFragRows>{},
            idx_col * Int<kFragCols>{});
      });
    });
  }

  template <typename U>
  METAL_FUNC void load_rows(const device U* src, const int ld, const short n_rows) thread {
    const_for_loop<0, kTileRows, 1>([&](auto idx_row) __attribute__((always_inline)) {
      const_for_loop<0, kTileCols, 1>([&](auto idx_col) __attribute__((always_inline)) {
        NAXFrag_t::load_rows(
            frag_at<idx_row.value, idx_col.value>(),
            src,
            ld,
            Int<1>{},
            n_rows,
            idx_row * Int<kFragRows>{},
            idx_col * Int<kFragCols>{});
      });
    });
  }

  template <typename U>
  METAL_FUNC void store(device U* dst, const int ld) const thread {
    const_for_loop<0, kTileRows, 1>([&](auto idx_row) __attribute__((always_inline)) {
      const_for_loop<0, kTileCols, 1>([&](auto idx_col) __attribute__((always_inline)) {
        NAXFrag_t::store(
            frag_at<idx_row.value, idx_col.value>(),
            dst,
            ld,
            Int<1>{},
            idx_row * Int<kFragRows>{},
            idx_col * Int<kFragCols>{});
      });
    });
  }

  template <typename U>
  METAL_FUNC void store_rows(device U* dst, const int ld, const short n_rows) const thread {
    const_for_loop<0, kTileRows, 1>([&](auto idx_row) __attribute__((always_inline)) {
      const_for_loop<0, kTileCols, 1>([&](auto idx_col) __attribute__((always_inline)) {
        NAXFrag_t::store_rows(
            frag_at<idx_row.value, idx_col.value>(),
            dst,
            ld,
            Int<1>{},
            n_rows,
            idx_row * Int<kFragRows>{},
            idx_col * Int<kFragCols>{});
      });
    });
  }
};

} // namespace qs_attn
#endif // __METAL_VERSION__ >= 400

namespace qs_hooks {

/// Zero-overhead KGDAG source prologue that pulls `attn/shared/attn_tiles.qkh.hpp` into every
/// NAX Metal 4.0 attention translation unit in topological order before core headers.
struct AttnNaxTilePrologue {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename T, int M, int N>
    using Tile = qs_attn::NAXTile<T, M, N>;
    using Exp2SubOp = qs_attn::Exp2SubOp;
    using SumOp = qs_attn::SumOp;
    using MulOp = qs_attn::MulOp;

    static QS_DEVICE QS_FORCEINLINE int64_t unpack_i64(qs_u32 lo, qs_u32 hi) {
        return qs_attn::unpack_i64(lo, hi);
    }
    static QS_DEVICE QS_FORCEINLINE float neg_inf() {
        return qs_attn::finite_min<float>();
    }
#endif
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        qs_bf16 z;
        z.bits = 0u;
        return z;
    }
};

/// INT8-typed sibling prologue marker for NAX Metal 4.0 INT8 attention cores.
struct AttnNaxTileI8Prologue {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename T, int M, int N>
    using Tile = qs_attn::NAXTile<T, M, N>;
    using Exp2SubOp = qs_attn::Exp2SubOp;
    using SumOp = qs_attn::SumOp;
    using MulOp = qs_attn::MulOp;

    static QS_DEVICE QS_FORCEINLINE int64_t unpack_i64(qs_u32 lo, qs_u32 hi) {
        return qs_attn::unpack_i64(lo, hi);
    }
    static QS_DEVICE QS_FORCEINLINE float neg_inf() {
        return qs_attn::finite_min<float>();
    }
#endif
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return 0;
    }
};


/// FP16-typed sibling prologue marker for NAX Metal 4.0 FP16 attention cores.
struct AttnNaxTileF16Prologue {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename T, int M, int N>
    using Tile = qs_attn::NAXTile<T, M, N>;
    using Exp2SubOp = qs_attn::Exp2SubOp;
    using SumOp = qs_attn::SumOp;
    using MulOp = qs_attn::MulOp;

    static QS_DEVICE QS_FORCEINLINE int64_t unpack_i64(qs_u32 lo, qs_u32 hi) {
        return qs_attn::unpack_i64(lo, hi);
    }
    static QS_DEVICE QS_FORCEINLINE float neg_inf() {
        return qs_attn::finite_min<float>();
    }
#endif
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        qs_f16 z;
        z.bits = 0u;
        return z;
    }
};

} // namespace qs_hooks

#endif // QS_ATTN_TILES_QKH_HPP
