// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Split-K Reduction Core (`DenseSplitKReduceCore`, `groups/dense_int8/`).
//
// Exact 0-ULP equivalence with verbatim `src/kernels/reduce.metal` across all 3 epilogue modes
// and all 3 output dtypes (`bfloat16`, `float16`, `float32`) with runtime `n_splits in 2..16`:
//   1. Plain f32 (`WROW=0, INT8=0`): `y[i] = T(sum_{s=0}^{S-1} part[s * M * N + i])`
//   2. B/R wrow  (`WROW=1, INT8=0`): `y[i] = T((sum_{s=0}^{S-1} part[s * M * N + i]) * ws[i % N])`
//   3. Row INT8  (`WROW=0, INT8=1`): `y[i] = T(float(sum_{s=0}^{S-1} part_i32[s * M * N + i]) * xs[i / N] * ws[i % N])`
//
// Composable KGDAG slots (zero direct buffer accesses in core):
//   - `.in`    (`SplitKPartF32Loader`, `SplitKPartI32Loader`): sums `[S, M, N]` slices in exact
//              ascending `s = 0..S-1` order.
//   - `.store` (`SplitKReducePlain{Bf16,F16,F32}Store`, `SplitKReduceWrow{Bf16,F16,F32}Store`,
//              `SplitKReduceI32Scale{Bf16,F16,F32}Store`): applies optional scale epilogue and stores `y`.
//
// Grid: `(ceilDiv(M * N, 256), 1, 1)` threadgroups, Threadgroup: `(256, 1, 1)`.
// SMEM: `0 B`, stack allocas: `0`, math mode: `.mlx_safe`.

#ifndef QS_DENSE_SPLITK_REDUCE_CORE_QKH_HPP
#define QS_DENSE_SPLITK_REDUCE_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

/// Sums `float` partial slices `part [n_splits * M, N]` in ascending order `s = 0 .. n_splits - 1`.
struct SplitKPartF32Loader {
    typedef float AccT;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_part[0];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_sum(
        QS_CONST_REF(Bindings) b,
        uint32_t idx,
        size_t total,
        uint32_t n_splits
    ) {
        float acc = b.qs__op_part[size_t(idx)];
        for (uint32_t s = 1u; s < n_splits; ++s) {
            acc += b.qs__op_part[size_t(s) * total + size_t(idx)];
        }
        return acc;
    }
#endif
};

/// Sums `int32_t` partial slices `part [n_splits * M, N]` in ascending order `s = 0 .. n_splits - 1`.
struct SplitKPartI32Loader {
    typedef int32_t AccT;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_part[0];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE int32_t load_sum(
        QS_CONST_REF(Bindings) b,
        uint32_t idx,
        size_t total,
        uint32_t n_splits
    ) {
        int32_t acc = b.qs__op_part[size_t(idx)];
        for (uint32_t s = 1u; s < n_splits; ++s) {
            acc += b.qs__op_part[size_t(s) * total + size_t(idx)];
        }
        return acc;
    }
#endif
};

QS_DEVICE QS_FORCEINLINE qs_f16 qs_splitk_f32_to_f16(float v) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    qs_f16 out;
    out.bits = as_type<ushort>(half(v));
    return out;
#else
    (void)v;
    qs_f16 out = {};
    return out;
#endif
}

#define QS_DEFINE_SPLITK_PLAIN_STORE(NAME, OUT_HOST_T, OUT_MTL_T, HOST_CONV) \
struct NAME { \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE OUT_HOST_T apply(float v, QS_CONST_REF(CtxT) ctx) { \
        const OUT_HOST_T out = HOST_CONV(v); \
        ctx.qs__op_y[0] = out; \
        return out; \
    } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE void store_elem( \
        QS_CONST_REF(Bindings) b, \
        uint32_t idx, \
        uint32_t n_cols, \
        float acc \
    ) { \
        (void)n_cols; \
        reinterpret_cast<device OUT_MTL_T*>(b.qs__op_y)[size_t(idx)] = OUT_MTL_T(acc); \
    } \
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
QS_DEFINE_SPLITK_PLAIN_STORE(SplitKReducePlainBf16Store, qs_bf16, bfloat, qs_f32_to_bf16_rne)
QS_DEFINE_SPLITK_PLAIN_STORE(SplitKReducePlainF16Store,  qs_f16,  half,   qs_splitk_f32_to_f16)
QS_DEFINE_SPLITK_PLAIN_STORE(SplitKReducePlainF32Store,  float,   float,  float)
#else
QS_DEFINE_SPLITK_PLAIN_STORE(SplitKReducePlainBf16Store, qs_bf16, qs_bf16, qs_f32_to_bf16_rne)
QS_DEFINE_SPLITK_PLAIN_STORE(SplitKReducePlainF16Store,  qs_f16,  qs_f16,  qs_splitk_f32_to_f16)
QS_DEFINE_SPLITK_PLAIN_STORE(SplitKReducePlainF32Store,  float,   float,   float)
#endif
#undef QS_DEFINE_SPLITK_PLAIN_STORE

#define QS_DEFINE_SPLITK_WROW_STORE(NAME, OUT_HOST_T, OUT_MTL_T, HOST_CONV) \
struct NAME { \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE OUT_HOST_T apply(float v, QS_CONST_REF(CtxT) ctx) { \
        const OUT_HOST_T out = HOST_CONV(v * ctx.qs__op_ws[0]); \
        ctx.qs__op_y[0] = out; \
        return out; \
    } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE void store_elem( \
        QS_CONST_REF(Bindings) b, \
        uint32_t idx, \
        uint32_t n_cols, \
        float acc \
    ) { \
        const uint32_t n = idx % n_cols; \
        reinterpret_cast<device OUT_MTL_T*>(b.qs__op_y)[size_t(idx)] = OUT_MTL_T(acc * b.qs__op_ws[size_t(n)]); \
    } \
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
QS_DEFINE_SPLITK_WROW_STORE(SplitKReduceWrowBf16Store, qs_bf16, bfloat, qs_f32_to_bf16_rne)
QS_DEFINE_SPLITK_WROW_STORE(SplitKReduceWrowF16Store,  qs_f16,  half,   qs_splitk_f32_to_f16)
QS_DEFINE_SPLITK_WROW_STORE(SplitKReduceWrowF32Store,  float,   float,  float)
#else
QS_DEFINE_SPLITK_WROW_STORE(SplitKReduceWrowBf16Store, qs_bf16, qs_bf16, qs_f32_to_bf16_rne)
QS_DEFINE_SPLITK_WROW_STORE(SplitKReduceWrowF16Store,  qs_f16,  qs_f16,  qs_splitk_f32_to_f16)
QS_DEFINE_SPLITK_WROW_STORE(SplitKReduceWrowF32Store,  float,   float,   float)
#endif
#undef QS_DEFINE_SPLITK_WROW_STORE

#define QS_DEFINE_SPLITK_I32_SCALE_STORE(NAME, OUT_HOST_T, OUT_MTL_T, HOST_CONV) \
struct NAME { \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE OUT_HOST_T apply(qs_i32 v, QS_CONST_REF(CtxT) ctx) { \
        const OUT_HOST_T out = HOST_CONV(float(v) * ctx.qs__op_xs[0] * ctx.qs__op_ws[0]); \
        ctx.qs__op_y[0] = out; \
        return out; \
    } \
    template <typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE void store_elem( \
        QS_CONST_REF(Bindings) b, \
        uint32_t idx, \
        uint32_t n_cols, \
        int32_t acc \
    ) { \
        const uint32_t n = idx % n_cols; \
        const uint32_t m = idx / n_cols; \
        reinterpret_cast<device OUT_MTL_T*>(b.qs__op_y)[size_t(idx)] = OUT_MTL_T(float(acc) * b.qs__op_xs[size_t(m)] * b.qs__op_ws[size_t(n)]); \
    } \
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
QS_DEFINE_SPLITK_I32_SCALE_STORE(SplitKReduceI32ScaleBf16Store, qs_bf16, bfloat, qs_f32_to_bf16_rne)
QS_DEFINE_SPLITK_I32_SCALE_STORE(SplitKReduceI32ScaleF16Store,  qs_f16,  half,   qs_splitk_f32_to_f16)
QS_DEFINE_SPLITK_I32_SCALE_STORE(SplitKReduceI32ScaleF32Store,  float,   float,  float)
#else
QS_DEFINE_SPLITK_I32_SCALE_STORE(SplitKReduceI32ScaleBf16Store, qs_bf16, qs_bf16, qs_f32_to_bf16_rne)
QS_DEFINE_SPLITK_I32_SCALE_STORE(SplitKReduceI32ScaleF16Store,  qs_f16,  qs_f16,  qs_splitk_f32_to_f16)
QS_DEFINE_SPLITK_I32_SCALE_STORE(SplitKReduceI32ScaleF32Store,  float,   float,   float)
#endif
#undef QS_DEFINE_SPLITK_I32_SCALE_STORE

} // namespace qs_hooks

namespace qs_cores {

struct DenseSplitKReduceCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 0u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;
        typedef typename Loader::AccT AccT;

        const uint32_t m_rows = p.qs__op_m_rows;
        const uint32_t n_cols = p.qs__op_n_cols;
        const uint32_t n_splits = p.qs__op_n_splits;
        const size_t total = size_t(m_rows) * size_t(n_cols);
        const size_t idx64 = size_t(QS_BLOCK_IDX_X()) * 256ul + size_t(QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID());
        if (idx64 >= total) return;

        const uint32_t idx = uint32_t(idx64);
        const AccT acc = Loader::load_sum(b, idx, total, n_splits);
        Store::store_elem(b, idx, n_cols, acc);
#else
        (void)b; (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_DENSE_SPLITK_REDUCE_CORE_QKH_HPP
