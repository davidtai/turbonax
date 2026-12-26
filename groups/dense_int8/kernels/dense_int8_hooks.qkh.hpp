// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Dense B256F Int8 GEMM Hooks (`groups/dense_int8/`).
//
// Swappable KGDAG slots shared across `DenseInt8FoldCore` (16 served `turbonax_gemm_fold_m2_*` rows)
// and `DenseInt8NarrowCore` (`L188` `tnx_gemm_i8_narrow_b256f_bmaj_bn64_sg4` + zero-copy block-major xs):
//   - `.in`   (`DenseFold128x64S3Loader`, `DenseFold64x128S3_2DLoader`,
//              `DenseFold64x128S4_2DLoader`, `DenseFold64x128S0Loader`,
//              `DenseNarrowRowXsLoader`, `DenseNarrowBlkXsLoader`):
//              owns tile dimensions `(BM, BN, NSG, SWZ, ORDER2D)`, TG coordinate mapping,
//              device `tA`/`tB` tensor views, and per-block scale staging/lookup.
//   - `.store` (`DenseFoldBf16Store`, `DenseNarrowBf16Store`):
//              owns output cooperative-tensor / edge-tile BF16 store (`0-ULP` bit-exact with
//              `src/kernels/gemm.metal` MODE 2 and `src/w8a8/hint8_decode_narrow.metal` NARROW_OP 1).

#ifndef QS_DENSE_INT8_HOOKS_QKH_HPP
#define QS_DENSE_INT8_HOOKS_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "nax_int8/det5_lookup.qkh.hpp"
#include "quant/fwht_butterfly.qkh.hpp"

// Fail-closed Metal function constants for Package E extended `dense_int8` cores (indices 100..111,
// disjoint from `quant_h256_hooks.qkh.hpp` indices 0..5 so cross-group includes never collide).
// Served `dense_int8` graphs do not reference these constants and compile with FnConstants.none.
constant int  tnx_fc_di8_k          [[function_constant(100)]];
constant int  tnx_fc_di8_fb         [[function_constant(101)]];
constant int  tnx_fc_di8_swz        [[function_constant(102)]];
constant bool tnx_fc_di8_order2d    [[function_constant(103)]];
constant int  tnx_fc_di8_split      [[function_constant(104)]];
constant bool tnx_fc_di8_no_dead_tg [[function_constant(105)]];
constant bool tnx_fc_di8_mode2_pipe [[function_constant(106)]];
constant int  tnx_fc_di8_nsg        [[function_constant(107)]];
constant bool tnx_fc_di8_ws_blk     [[function_constant(108)]];
constant bool tnx_fc_di8_xs_blk     [[function_constant(109)]];
constant bool tnx_fc_di8_is_block   [[function_constant(110)]];
constant int  tnx_fc_di8_mode       [[function_constant(111)]];
#endif

namespace qs_hooks {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
// Always-inline held-mask helper (mirrors src/mpp.metal::tnx_held_mask without modifying src/;
// Metal 4.0 AIR lint rejects unintended outlines when mpp.metal's non-always_inline wrapper outlines).
template <int CAP, typename C>
static QS_DEVICE QS_FORCEINLINE ulong qs_dense_i8_held_mask(thread C& c, thread bool& over) {
    static_assert(CAP <= 64, "one bit an element");
    over = over || short(c.get_capacity()) > CAP;
    ulong m = 0;
#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; i++) m |= (i < short(c.get_capacity()) && c.is_valid_element(i)) ? (1ul << i) : 0ul;
    return m;
}

/// Scale-fold accumulator shared by `DenseInt8FoldCore` and `DenseInt8NarrowCore`: one float per
/// element, as v1 keeps it. A `cooperative_tensor<float>` here is never passed to a NAX op, so each
/// `acc[i]` in the fold loop became an opaque `get_element_pointer` call.
template <int CAP>
using qs_dense_i8_acc = float[CAP];

template <int CAP>
static QS_DEVICE QS_FORCEINLINE void qs_dense_i8_acc_zero(thread qs_dense_i8_acc<CAP>& acc) {
#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; ++i) acc[i] = 0.0f;
}
#endif

/// Parameterized B256F block-major fold schedule & loader policy for `DenseInt8FoldCore`.
/// Matches `src/kernels/gemm.metal` (`MODE == 2, INT8 == 1, FB == 256, WROW == 0,
/// SPLIT in {1, 2, 4}, NO_DEAD_TG == 0`) with compile-time `K_V` and `SPLIT_V`
/// (`NB = (K_V / SPLIT_V) / 256`, exact `SG_B = NB` TG SRAM) and 0-ULP bit-exact arithmetic.
template <int BM_V, int BN_V, int NSG_V, int SWZ_V, bool ORDER2D_V, int K_V, int SPLIT_V = 1>
struct DenseFoldB256LoaderImpl {
    QS_STATIC_CONSTEXPR bool kIsExt = false;
    QS_STATIC_CONSTEXPR bool kWrow = false;
    QS_STATIC_CONSTEXPR int kBm = BM_V;
    QS_STATIC_CONSTEXPR int kBn = BN_V;
    QS_STATIC_CONSTEXPR int kNsg = NSG_V;
    QS_STATIC_CONSTEXPR int kSwz = SWZ_V;
    QS_STATIC_CONSTEXPR bool kOrder2d = ORDER2D_V;
    QS_STATIC_CONSTEXPR int kK = K_V;
    QS_STATIC_CONSTEXPR int kSplit = SPLIT_V;
    QS_STATIC_CONSTEXPR int kKl = K_V / SPLIT_V;
    QS_STATIC_CONSTEXPR int kFb = 256;
    QS_STATIC_CONSTEXPR int kNb = (K_V / SPLIT_V) / 256;
    QS_STATIC_CONSTEXPR int kSgB = (K_V / SPLIT_V) / 256;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    /// Decodes `tg_x` into `(tm, tn)` matching `src/kernels/gemm.metal` (`NO_DEAD_TG == 0`, `SPLIT == 1`).
    /// Returns false if this padded threadgroup is outside `[0, TM) x [0, TN)`.
    static QS_DEVICE QS_FORCEINLINE bool decode_tile(
        int tg_x,
        int m_rows,
        int n_cols,
        thread int& tm_out,
        thread int& tn_out
    ) {
        const int tn_tot = (n_cols + kBn - 1) / kBn;
        const int tm_tot = (m_rows + kBm - 1) / kBm;
        const int grp = metal::min(1 << kSwz, tm_tot);
        int tm;
        int tn;
        if constexpr (kOrder2d) {
            const int gc = ((1 << kSwz) < tn_tot) ? (1 << kSwz) : tn_tot;
            const int bc = (tn_tot + gc - 1) / gc;
            const int blk = tg_x / (grp * gc);
            const int w_ = tg_x % (grp * gc);
            tm = (blk / bc) * grp + (w_ % grp);
            tn = (blk % bc) * gc + (w_ / grp);
        } else {
            const int gi = tg_x / (grp * tn_tot);
            const int rr = tg_x % (grp * tn_tot);
            tm = gi * grp + (rr % grp);
            tn = rr / grp;
        }
        if (tm >= tm_tot || tn >= tn_tot) return false;
        tm_out = tm;
        tn_out = tn;
        return true;
    }

    /// Decodes `tg_x` into `(ks, tm, tn)` matching `src/kernels/gemm.metal` (`NO_DEAD_TG == 0`, `SPLIT > 1`).
    static QS_DEVICE QS_FORCEINLINE bool decode_tile_split(
        int tg_x,
        int m_rows,
        int n_cols,
        thread int& ks_out,
        thread int& tm_out,
        thread int& tn_out
    ) {
        const int tn_tot = (n_cols + kBn - 1) / kBn;
        const int tm_tot = (m_rows + kBm - 1) / kBm;
        const int grp = metal::min(1 << kSwz, tm_tot);
        int ks;
        int tm;
        int tn;
        if constexpr (kOrder2d) {
            const int gc = ((1 << kSwz) < tn_tot) ? (1 << kSwz) : tn_tot;
            const int bc = (tn_tot + gc - 1) / gc;
            const int per_slice = ((tm_tot + grp - 1) / grp) * grp * bc * gc;
            ks = tg_x / per_slice;
            const int t = tg_x % per_slice;
            const int blk = t / (grp * gc);
            const int w_ = t % (grp * gc);
            tm = (blk / bc) * grp + (w_ % grp);
            tn = (blk % bc) * gc + (w_ / grp);
        } else {
            const int per_slice = ((tm_tot + grp - 1) / grp) * grp * tn_tot;
            ks = tg_x / per_slice;
            const int t = tg_x % per_slice;
            const int gi = t / (grp * tn_tot);
            const int rr = t % (grp * tn_tot);
            tm = gi * grp + (rr % grp);
            tn = rr / grp;
        }
        if (ks >= kSplit || tm >= tm_tot || tn >= tn_tot) return false;
        ks_out = ks;
        tm_out = tm;
        tn_out = tn;
        return true;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void stage_scales(
        QS_CONST_REF(Bindings) b,
        int tid,
        int m0,
        int n0,
        int m_rows,
        int n_cols,
        threadgroup float* sx,
        threadgroup float* sw
    ) {
        constexpr int NT = kNsg * 32;
        if constexpr (kNb * kBm <= NT) {
            if (tid < kNb * kBm) {
                const int bi = tid / kBm;
                const int r = tid % kBm;
                sx[tid] = float(b.qs__op_xs[size_t(bi) * size_t(m_rows) + size_t(metal::min(m0 + r, m_rows - 1))]);
            }
        } else {
            static_assert((kNb * kBm) % NT == 0, "kNb * kBm must divide NT");
            constexpr int ITERS_X = (kNb * kBm) / NT;
#pragma clang loop unroll(full)
            for (int it = 0; it < ITERS_X; ++it) {
                const int idx = it * NT + tid;
                const int bi = idx / kBm;
                const int r = idx % kBm;
                sx[idx] = float(b.qs__op_xs[size_t(bi) * size_t(m_rows) + size_t(metal::min(m0 + r, m_rows - 1))]);
            }
        }
        if constexpr (kNb * kBn <= NT) {
            if (tid < kNb * kBn) {
                const int bi = tid / kBn;
                const int col = tid % kBn;
                sw[tid] = float(b.qs__op_ws[size_t(bi) * size_t(n_cols) + size_t(metal::min(n0 + col, n_cols - 1))]);
            }
        } else {
            static_assert((kNb * kBn) % NT == 0, "kNb * kBn must divide NT");
            constexpr int ITERS_W = (kNb * kBn) / NT;
#pragma clang loop unroll(full)
            for (int it = 0; it < ITERS_W; ++it) {
                const int idx = it * NT + tid;
                const int bi = idx / kBn;
                const int col = idx % kBn;
                sw[idx] = float(b.qs__op_ws[size_t(bi) * size_t(n_cols) + size_t(metal::min(n0 + col, n_cols - 1))]);
            }
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void stage_scales_split(
        QS_CONST_REF(Bindings) b,
        int tid,
        int ks,
        int m0,
        int n0,
        int m_rows,
        int n_cols,
        threadgroup float* sx,
        threadgroup float* sw
    ) {
        constexpr int NT = kNsg * 32;
        const size_t kb0 = size_t(ks) * size_t(kNb);
        if constexpr (kNb * kBm <= NT) {
            if (tid < kNb * kBm) {
                const int bi = tid / kBm;
                const int r = tid % kBm;
                sx[tid] = float(b.qs__op_xs[(kb0 + size_t(bi)) * size_t(m_rows) + size_t(metal::min(m0 + r, m_rows - 1))]);
            }
        } else {
            static_assert((kNb * kBm) % NT == 0, "kNb * kBm must divide NT");
            constexpr int ITERS_X = (kNb * kBm) / NT;
#pragma clang loop unroll(full)
            for (int it = 0; it < ITERS_X; ++it) {
                const int idx = it * NT + tid;
                const int bi = idx / kBm;
                const int r = idx % kBm;
                sx[idx] = float(b.qs__op_xs[(kb0 + size_t(bi)) * size_t(m_rows) + size_t(metal::min(m0 + r, m_rows - 1))]);
            }
        }
        if constexpr (kNb * kBn <= NT) {
            if (tid < kNb * kBn) {
                const int bi = tid / kBn;
                const int col = tid % kBn;
                sw[tid] = float(b.qs__op_ws[(kb0 + size_t(bi)) * size_t(n_cols) + size_t(metal::min(n0 + col, n_cols - 1))]);
            }
        } else {
            static_assert((kNb * kBn) % NT == 0, "kNb * kBn must divide NT");
            constexpr int ITERS_W = (kNb * kBn) / NT;
#pragma clang loop unroll(full)
            for (int it = 0; it < ITERS_W; ++it) {
                const int idx = it * NT + tid;
                const int bi = idx / kBn;
                const int col = idx % kBn;
                sw[idx] = float(b.qs__op_ws[(kb0 + size_t(bi)) * size_t(n_cols) + size_t(metal::min(n0 + col, n_cols - 1))]);
            }
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int8_t* x_tile_ptr(
        QS_CONST_REF(Bindings) b,
        int m0
    ) {
        return const_cast<device int8_t*>(reinterpret_cast<const device int8_t*>(b.qs__op_x)) + size_t(m0) * size_t(kK);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int8_t* w_tile_ptr(
        QS_CONST_REF(Bindings) b,
        int n0
    ) {
        return const_cast<device int8_t*>(reinterpret_cast<const device int8_t*>(b.qs__op_w)) + size_t(n0) * size_t(kK);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int8_t* x_tile_ptr_split(
        QS_CONST_REF(Bindings) b,
        int m0,
        int ks
    ) {
        return const_cast<device int8_t*>(reinterpret_cast<const device int8_t*>(b.qs__op_x)) +
            size_t(m0) * size_t(kK) + size_t(ks) * size_t(kKl);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int8_t* w_tile_ptr_split(
        QS_CONST_REF(Bindings) b,
        int n0,
        int ks
    ) {
        return const_cast<device int8_t*>(reinterpret_cast<const device int8_t*>(b.qs__op_w)) +
            size_t(n0) * size_t(kK) + size_t(ks) * size_t(kKl);
    }
#endif
};

#define QS_DEFINE_DENSE_FOLD_LOADER(NAME, BM_V, BN_V, NSG_V, SWZ_V, ORDER2D_V, K_V) \
struct NAME { \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true; \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true; \
    typedef DenseFoldB256LoaderImpl<BM_V, BN_V, NSG_V, SWZ_V, ORDER2D_V, K_V, 1> Impl; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { \
        return float(ctx.qs__op_x[0]); \
    } \
};

#define QS_DEFINE_DENSE_FOLD_SPLIT_LOADER(NAME, BM_V, BN_V, NSG_V, SWZ_V, ORDER2D_V, K_V, SPLIT_V) \
struct NAME { \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true; \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true; \
    typedef DenseFoldB256LoaderImpl<BM_V, BN_V, NSG_V, SWZ_V, ORDER2D_V, K_V, SPLIT_V> Impl; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { \
        return float(ctx.qs__op_x[0]); \
    } \
};

QS_DEFINE_DENSE_FOLD_LOADER(DenseFold128x64S3K512Loader,    128,  64, 8, 3, false,  512)
QS_DEFINE_DENSE_FOLD_LOADER(DenseFold128x64S3K2048Loader,   128,  64, 8, 3, false, 2048)
QS_DEFINE_DENSE_FOLD_LOADER(DenseFold128x64S3K4096Loader,   128,  64, 8, 3, false, 4096)
QS_DEFINE_DENSE_FOLD_LOADER(DenseFold64x128S3_2DK512Loader,  64, 128, 8, 3, true,   512)
QS_DEFINE_DENSE_FOLD_LOADER(DenseFold64x128S3_2DK1024Loader, 64, 128, 8, 3, true,  1024)
QS_DEFINE_DENSE_FOLD_LOADER(DenseFold64x128S3_2DK2048Loader, 64, 128, 8, 3, true,  2048)
QS_DEFINE_DENSE_FOLD_LOADER(DenseFold64x128S3_2DK4096Loader, 64, 128, 8, 3, true,  4096)
QS_DEFINE_DENSE_FOLD_LOADER(DenseFold64x128S4_2DK2048Loader, 64, 128, 8, 4, true,  2048)
QS_DEFINE_DENSE_FOLD_LOADER(DenseFold64x128S0K1024Loader,    64, 128, 8, 0, false, 1024)
QS_DEFINE_DENSE_FOLD_LOADER(DenseFold64x128S0K2048Loader,    64, 128, 8, 0, false, 2048)

QS_DEFINE_DENSE_FOLD_SPLIT_LOADER(DenseFold128x64S3K2048Sp2Loader,    128,  64, 8, 3, false, 2048, 2)
QS_DEFINE_DENSE_FOLD_SPLIT_LOADER(DenseFold128x64S3K4096Sp2Loader,    128,  64, 8, 3, false, 4096, 2)
QS_DEFINE_DENSE_FOLD_SPLIT_LOADER(DenseFold128x64S3K2048Sp4Loader,    128,  64, 8, 3, false, 2048, 4)
QS_DEFINE_DENSE_FOLD_SPLIT_LOADER(DenseFold128x64S3K4096Sp4Loader,    128,  64, 8, 3, false, 4096, 4)
QS_DEFINE_DENSE_FOLD_SPLIT_LOADER(DenseFold64x128S3_2DK1024Sp2Loader,  64, 128, 8, 3, true,  1024, 2)
QS_DEFINE_DENSE_FOLD_SPLIT_LOADER(DenseFold64x128S3_2DK2048Sp2Loader,  64, 128, 8, 3, true,  2048, 2)
QS_DEFINE_DENSE_FOLD_SPLIT_LOADER(DenseFold64x128S3_2DK4096Sp2Loader,  64, 128, 8, 3, true,  4096, 2)
QS_DEFINE_DENSE_FOLD_SPLIT_LOADER(DenseFold64x128S3_2DK2048Sp4Loader,  64, 128, 8, 3, true,  2048, 4)
QS_DEFINE_DENSE_FOLD_SPLIT_LOADER(DenseFold64x128S3_2DK4096Sp4Loader,  64, 128, 8, 3, true,  4096, 4)
QS_DEFINE_DENSE_FOLD_SPLIT_LOADER(DenseFold64x128S0K1024Sp2Loader,     64, 128, 8, 0, false, 1024, 2)
QS_DEFINE_DENSE_FOLD_SPLIT_LOADER(DenseFold64x128S0K2048Sp2Loader,     64, 128, 8, 0, false, 2048, 2)
QS_DEFINE_DENSE_FOLD_SPLIT_LOADER(DenseFold64x128S0K2048Sp4Loader,     64, 128, 8, 0, false, 2048, 4)
#undef QS_DEFINE_DENSE_FOLD_LOADER
#undef QS_DEFINE_DENSE_FOLD_SPLIT_LOADER

/// F32 split-K slice partial store for `DenseInt8FoldCore` (`SPLIT > 1`, writes `qs__op_part` `[SPLIT * M, N]`).
/// Exact 0-ULP match with `src/kernels/gemm.metal` (`MODE == 2, SPLIT > 1`).
struct DenseFoldSplitF32Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_part[0] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <int BM_V, int BN_V, int CAP_V, typename OpT, typename AT, typename BT, typename AccT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_tile_split(
        QS_CONST_REF(Bindings) b,
        thread OpT& op,
        thread const AT& a0,
        thread const BT& b0,
        ulong hm,
        bool all_held,
        bool over,
        thread AccT& acc,
        int ks,
        int m0,
        int n0,
        int rows,
        int cols,
        int m_rows,
        int n_cols
    ) {
        using namespace mpp::tensor_ops;
        (void)a0;
        (void)b0;
        auto pT = op.template get_destination_cooperative_tensor<AT, BT, float>();
        device float* part = b.qs__op_part;
        const size_t base = size_t(ks) * size_t(m_rows) * size_t(n_cols);
        if (rows == BM_V && cols == BN_V) {
            if (all_held) {
#pragma clang loop unroll(full)
                for (short i_ = 0; i_ < CAP_V; ++i_) pT[i_] = acc[i_];
            } else {
#pragma clang loop unroll(full)
                TNX_FOR_HELD_IN_V(hm, CAP_V, i_) pT[i_] = acc[i_];
            }
            if (over) {
                TNX_FOR_HELD_V(pT, i_) pT[i_] = TNX_NAN;
            }
            tensor<device float, extents<int32_t, BN_V, BM_V>, tensor_inline> tP(
                part + base + size_t(m0) * size_t(n_cols) + size_t(n0),
                extents<int32_t, BN_V, BM_V>(),
                array<int32_t, 2>({1, n_cols})
            );
            pT.store(tP);
        } else if (over) {
            TNX_FOR_HELD(pT, i_, r_, c_) {
                const int n = n0 + c_;
                const int m = m0 + r_;
                if (m < m_rows && n < n_cols) {
                    part[base + size_t(m) * size_t(n_cols) + size_t(n)] = TNX_NAN;
                }
            }
        } else {
#pragma clang loop unroll(full)
            TNX_FOR_HELD_IN(hm, CAP_V, pT, i_, r_, c_) {
                const int n = n0 + c_;
                const int m = m0 + r_;
                if (m < m_rows && n < n_cols) {
                    part[base + size_t(m) * size_t(n_cols) + size_t(n)] = acc[i_];
                }
            }
        }
    }
#endif
};

/// BF16 cooperative-tensor + edge-tile store for `DenseInt8FoldCore` (writes `qs__op_y`).
struct DenseFoldBf16Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_y[0] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <int BM_V, int BN_V, int CAP_V, typename OpT, typename AT, typename BT, typename AccT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_tile(
        QS_CONST_REF(Bindings) b,
        thread OpT& op,
        thread const AT& a0,
        thread const BT& b0,
        ulong hm,
        bool all_held,
        bool over,
        thread AccT& acc,
        int m0,
        int n0,
        int rows,
        int cols,
        int m_rows,
        int n_cols
    ) {
        using namespace mpp::tensor_ops;
        (void)a0;
        (void)b0;
        auto dT = op.template get_destination_cooperative_tensor<AT, BT, bfloat>();
        device bfloat* y = reinterpret_cast<device bfloat*>(b.qs__op_y);
        if (rows == BM_V && cols == BN_V) {
            if (all_held) {
#pragma clang loop unroll(full)
                for (short i_ = 0; i_ < CAP_V; ++i_) dT[i_] = bfloat(acc[i_]);
            } else {
#pragma clang loop unroll(full)
                TNX_FOR_HELD_IN_V(hm, CAP_V, i_) dT[i_] = bfloat(acc[i_]);
            }
            if (over) {
                TNX_FOR_HELD_V(dT, i_) dT[i_] = bfloat(TNX_NAN);
            }
            tensor<device bfloat, extents<int32_t, BN_V, BM_V>, tensor_inline> tC(
                y + size_t(m0) * size_t(n_cols) + size_t(n0),
                extents<int32_t, BN_V, BM_V>(),
                array<int32_t, 2>({1, n_cols})
            );
            dT.store(tC);
        } else if (over) {
            // Edge tile: dT only maps elements to (row, col); the values go straight from acc to y.
            TNX_FOR_HELD(dT, i_, r_, c_) {
                const int n = n0 + c_;
                const int m = m0 + r_;
                if (m < m_rows && n < n_cols) {
                    y[size_t(m) * size_t(n_cols) + size_t(n)] = bfloat(TNX_NAN);
                }
            }
        } else {
#pragma clang loop unroll(full)
            TNX_FOR_HELD_IN(hm, CAP_V, dT, i_, r_, c_) {
                const int n = n0 + c_;
                const int m = m0 + r_;
                if (m < m_rows && n < n_cols) {
                    y[size_t(m) * size_t(n_cols) + size_t(n)] = bfloat(acc[i_]);
                }
            }
        }
    }
#endif
};

/// Parameterized narrow 16x64 B256F loader policy (`XS_BLK_MAJOR = false` for served `L188`
/// `tnx_gemm_i8_narrow_b256f_bmaj_bn64_sg4`, or `true` for zero-copy block-major `xs [K/256, M]`).
template <bool XS_BLK_MAJOR_V>
struct DenseNarrowB256LoaderImpl {
    QS_STATIC_CONSTEXPR bool kIsExt = false;
    QS_STATIC_CONSTEXPR bool kIsFused = false;
    QS_STATIC_CONSTEXPR bool kMulti3 = false;
    QS_STATIC_CONSTEXPR int kBm = 16;
    QS_STATIC_CONSTEXPR int kBn = 64;
    QS_STATIC_CONSTEXPR int kNsg = 4;
    QS_STATIC_CONSTEXPR bool kXsBlkMajor = XS_BLK_MAJOR_V;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* xq_ptr_for(QS_CONST_REF(Bindings) b, int) {
        return reinterpret_cast<const device int8_t*>(b.qs__op_xq);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int8_t* wq_ptr(QS_CONST_REF(Bindings) b) {
        return const_cast<device int8_t*>(reinterpret_cast<const device int8_t*>(b.qs__op_wq));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_xs_blk(
        QS_CONST_REF(Bindings) b,
        int,
        int g,
        int row,
        int m_rows,
        int nb
    ) {
        if (row >= m_rows) return 0.0f;
        if constexpr (kXsBlkMajor) {
            return float(b.qs__op_xs[size_t(g) * size_t(m_rows) + size_t(row)]);
        } else {
            return float(b.qs__op_xs[size_t(row) * size_t(nb) + size_t(g)]);
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_ws_blk(
        QS_CONST_REF(Bindings) b,
        int g,
        int col,
        int n_cols,
        int
    ) {
        return float(b.qs__op_ws[size_t(g) * size_t(n_cols) + size_t(col)]);
    }
#endif
};

/// Narrow 16x64 B256F loader with row-major `xs [M, K/256]` and block-major `ws [K/256, N]` (L188).
struct DenseNarrowRowXsLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    typedef DenseNarrowB256LoaderImpl<false> Impl;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return float(ctx.qs__op_xq[0]);
    }
};

/// Narrow 16x64 B256F loader with block-major `xs [K/256, M]` and block-major `ws [K/256, N]`.
struct DenseNarrowBlkXsLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    typedef DenseNarrowB256LoaderImpl<true> Impl;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return float(ctx.qs__op_xq[0]);
    }
};

/// BF16 output store for `DenseInt8NarrowCore` (writes `qs__op_y`).
struct DenseNarrowBf16Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    typedef bfloat OutT;
#else
    typedef qs_bf16 OutT;
#endif

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_y[0] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <int CAP_V, typename CT, typename AccT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_tile(
        QS_CONST_REF(Bindings) b,
        thread CT& ct_c,
        ulong hm,
        bool all_held,
        bool over,
        thread AccT& acc,
        int m0,
        int n0,
        int m_rows,
        int n_cols
    ) {
        device bfloat* y = reinterpret_cast<device bfloat*>(b.qs__op_y);
        if (over) {
            TNX_FOR_HELD(ct_c, idx_, row_, col_) {
                if (m0 + row_ < m_rows && n0 + col_ < n_cols) {
                    y[size_t(m0 + row_) * size_t(n_cols) + size_t(n0 + col_)] = bfloat(TNX_NAN);
                }
            }
        } else if (all_held) {
#pragma clang loop unroll(full)
            TNX_FOR_ALL_IN(CAP_V, ct_c, idx_, row_, col_) {
                if (m0 + row_ < m_rows && n0 + col_ < n_cols) {
                    y[size_t(m0 + row_) * size_t(n_cols) + size_t(n0 + col_)] = bfloat(acc[idx_]);
                }
            }
        } else {
#pragma clang loop unroll(full)
            TNX_FOR_HELD_IN(hm, CAP_V, ct_c, idx_, row_, col_) {
                if (m0 + row_ < m_rows && n0 + col_ < n_cols) {
                    y[size_t(m0 + row_) * size_t(n_cols) + size_t(n0 + col_)] = bfloat(acc[idx_]);
                }
            }
        }
    }
#endif
};

// ── Package E Extended Dense-Int8 Loaders & Stores ────────────────────────────

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
static QS_DEVICE QS_FORCEINLINE bool qs_di8_decode_tile_fc(
    int tg_x, int m_rows, int n_cols, int bm, int bn,
    thread int& ks_out, thread int& tm_out, thread int& tn_out
) {
    const int tn_tot = (n_cols + bn - 1) / bn;
    const int tm_tot = (m_rows + bm - 1) / bm;
    const int swz = tnx_fc_di8_swz;
    const int grp = metal::min(1 << swz, tm_tot);
    const int split_v = tnx_fc_di8_split;
    int ks = 0, tm = 0, tn = 0;
    if (tnx_fc_di8_no_dead_tg) {
        const int per_slice = tm_tot * tn_tot;
        ks = tg_x / per_slice;
        const int t = tg_x % per_slice;
        const int full_m_tiles = (tm_tot / grp) * grp * tn_tot;
        int tm_base, band_h, t_band;
        if (t < full_m_tiles) {
            const int row_band = t / (grp * tn_tot);
            tm_base = row_band * grp;
            band_h = grp;
            t_band = t % (grp * tn_tot);
        } else {
            tm_base = (tm_tot / grp) * grp;
            band_h = tm_tot - tm_base;
            t_band = t - full_m_tiles;
        }
        if (tnx_fc_di8_order2d) {
            const int gc = ((1 << swz) < tn_tot) ? (1 << swz) : tn_tot;
            const int bc_full = tn_tot / gc;
            const int full_n_tiles = band_h * (bc_full * gc);
            int tn_base, w_;
            if (t_band < full_n_tiles) {
                const int col_blk = t_band / (band_h * gc);
                tn_base = col_blk * gc;
                w_ = t_band % (band_h * gc);
            } else {
                tn_base = bc_full * gc;
                w_ = t_band - full_n_tiles;
            }
            tm = tm_base + (w_ % band_h);
            tn = tn_base + (w_ / band_h);
        } else {
            tm = tm_base + (t_band % band_h);
            tn = t_band / band_h;
        }
    } else {
        if (tnx_fc_di8_order2d) {
            const int gc = ((1 << swz) < tn_tot) ? (1 << swz) : tn_tot;
            const int bc = (tn_tot + gc - 1) / gc;
            const int per_slice = ((tm_tot + grp - 1) / grp) * grp * bc * gc;
            ks = tg_x / per_slice;
            const int t = tg_x % per_slice;
            const int blk = t / (grp * gc);
            const int w_ = t % (grp * gc);
            tm = (blk / bc) * grp + (w_ % grp);
            tn = (blk % bc) * gc + (w_ / grp);
        } else {
            const int per_slice = ((tm_tot + grp - 1) / grp) * grp * tn_tot;
            ks = tg_x / per_slice;
            const int t = tg_x % per_slice;
            const int gi = t / (grp * tn_tot);
            const int rr = t % (grp * tn_tot);
            tm = gi * grp + (rr % grp);
            tn = rr / grp;
        }
    }
    if (ks >= split_v || tm >= tm_tot || tn >= tn_tot) return false;
    ks_out = ks; tm_out = tm; tn_out = tn;
    return true;
}
#endif

/// Extended `DenseInt8FoldCore` loader supporting runtime/FC `K`, `FB in {32,64,128,256}`,
/// `WROW in {0,1}`, `MODE2_PIPE`, `NO_DEAD_TG`, `SWZ`, `ORDER2D`, `SPLIT in 1..16`.
template <int BM_V, int BN_V, int NSG_V, bool WROW_V, bool SPLIT_GT1_V>
struct DenseFoldExtLoaderImpl {
    QS_STATIC_CONSTEXPR bool kIsExt = true;
    QS_STATIC_CONSTEXPR int kBm = BM_V;
    QS_STATIC_CONSTEXPR int kBn = BN_V;
    QS_STATIC_CONSTEXPR int kNsg = NSG_V;
    QS_STATIC_CONSTEXPR bool kWrow = WROW_V;
    QS_STATIC_CONSTEXPR bool kSplitGt1 = SPLIT_GT1_V;
    QS_STATIC_CONSTEXPR int kSgB = 16; // max staged blocks (NB <= 16 ? NB : 8)
    QS_STATIC_CONSTEXPR int kSplit = SPLIT_GT1_V ? 2 : 1;
    QS_STATIC_CONSTEXPR int kK = 256;
    QS_STATIC_CONSTEXPR int kKl = 256;
    QS_STATIC_CONSTEXPR int kFb = 256;
    QS_STATIC_CONSTEXPR int kNb = 2;
};

#define QS_DEFINE_DENSE_FOLD_EXT_LOADER(NAME, BM_V, BN_V, NSG_V, WROW_V, SPLIT_GT1_V) \
struct NAME { \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true; \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true; \
    typedef DenseFoldExtLoaderImpl<BM_V, BN_V, NSG_V, WROW_V, SPLIT_GT1_V> Impl; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return float(ctx.qs__op_x[0]); } \
};

QS_DEFINE_DENSE_FOLD_EXT_LOADER(DenseFoldExt64x128W0Loader,     64, 128, 8, false, false)
QS_DEFINE_DENSE_FOLD_EXT_LOADER(DenseFoldExt128x64W0Loader,    128,  64, 8, false, false)
QS_DEFINE_DENSE_FOLD_EXT_LOADER(DenseFoldExt64x128W1Loader,     64, 128, 8, true,  false)
QS_DEFINE_DENSE_FOLD_EXT_LOADER(DenseFoldExt128x64W1Loader,    128,  64, 8, true,  false)
QS_DEFINE_DENSE_FOLD_EXT_LOADER(DenseFoldExt64x128W0SpLoader,   64, 128, 8, false, true)
QS_DEFINE_DENSE_FOLD_EXT_LOADER(DenseFoldExt128x64W0SpLoader,  128,  64, 8, false, true)
QS_DEFINE_DENSE_FOLD_EXT_LOADER(DenseFoldExt64x128W1SpLoader,   64, 128, 8, true,  true)
QS_DEFINE_DENSE_FOLD_EXT_LOADER(DenseFoldExt128x64W1SpLoader,  128,  64, 8, true,  true)
#undef QS_DEFINE_DENSE_FOLD_EXT_LOADER

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
template <typename OutMtlT, bool WROW_V, int BM_V, int BN_V, int CAP_V, typename OpT, typename AT, typename BT, typename AccT, typename Bindings>
static QS_DEVICE QS_FORCEINLINE void qs_dense_fold_store_typed(
    QS_CONST_REF(Bindings) b, thread OpT& op, thread const AT&, thread const BT&,
    ulong hm, bool all_held, bool over, thread AccT& acc,
    int m0, int n0, int rows, int cols, int m_rows, int n_cols
) {
    using namespace mpp::tensor_ops;
    auto dT = op.template get_destination_cooperative_tensor<AT, BT, OutMtlT>();
    device OutMtlT* y = reinterpret_cast<device OutMtlT*>(b.qs__op_y);
    if constexpr (!WROW_V) {
        if (all_held) {
#pragma clang loop unroll(full)
            for (short i_ = 0; i_ < CAP_V; ++i_) dT[i_] = OutMtlT(acc[i_]);
        } else {
#pragma clang loop unroll(full)
            TNX_FOR_HELD_IN_V(hm, CAP_V, i_) dT[i_] = OutMtlT(acc[i_]);
        }
    } else {
#pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(hm, CAP_V, dT, i_, r_, c_) {
            (void)r_;
            const int n = metal::min(n0 + c_, n_cols - 1);
            dT[i_] = OutMtlT(acc[i_] * float(b.qs__op_ws[n]));
        }
    }
    if (over) {
        TNX_FOR_HELD_V(dT, i_) dT[i_] = OutMtlT(TNX_NAN);
    }
    if (rows == BM_V && cols == BN_V) {
        tensor<device OutMtlT, dextents<int32_t, 2>, tensor_inline> tC(
            y + size_t(m0) * size_t(n_cols) + size_t(n0),
            dextents<int32_t, 2>(BN_V, BM_V),
            array<int32_t, 2>({1, n_cols})
        );
        dT.store(tC);
    } else {
        TNX_FOR_HELD(dT, i_, r_, c_) {
            const int n = n0 + c_;
            const int m = m0 + r_;
            if (m < m_rows && n < n_cols) y[size_t(m) * size_t(n_cols) + size_t(n)] = dT[i_];
        }
    }
}
#endif

#define QS_DEFINE_DENSE_FOLD_TYPED_STORE(NAME, HOST_T, MTL_T, WROW_V) \
struct NAME { \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE HOST_T apply(float v, QS_CONST_REF(CtxT) ctx) { (void)v; return ctx.qs__op_y[0]; } \
    template <int BM_V, int BN_V, int CAP_V, typename OpT, typename AT, typename BT, typename AccT, typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE void store_tile( \
        QS_CONST_REF(Bindings) b, thread OpT& op, thread const AT& a0, thread const BT& b0, \
        ulong hm, bool all_held, bool over, thread AccT& acc, \
        int m0, int n0, int rows, int cols, int m_rows, int n_cols \
    ) { \
        qs_dense_fold_store_typed<MTL_T, WROW_V, BM_V, BN_V, CAP_V>(b, op, a0, b0, hm, all_held, over, acc, m0, n0, rows, cols, m_rows, n_cols); \
    } \
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
QS_DEFINE_DENSE_FOLD_TYPED_STORE(DenseFoldF16Store,      qs_f16,  half,   false)
QS_DEFINE_DENSE_FOLD_TYPED_STORE(DenseFoldF32Store,      float,   float,  false)
QS_DEFINE_DENSE_FOLD_TYPED_STORE(DenseFoldWrowBf16Store, qs_bf16, bfloat, true)
QS_DEFINE_DENSE_FOLD_TYPED_STORE(DenseFoldWrowF16Store,  qs_f16,  half,   true)
QS_DEFINE_DENSE_FOLD_TYPED_STORE(DenseFoldWrowF32Store,  float,   float,  true)
#else
QS_DEFINE_DENSE_FOLD_TYPED_STORE(DenseFoldF16Store,      qs_f16,  qs_f16,  false)
QS_DEFINE_DENSE_FOLD_TYPED_STORE(DenseFoldF32Store,      float,   float,   false)
QS_DEFINE_DENSE_FOLD_TYPED_STORE(DenseFoldWrowBf16Store, qs_bf16, qs_bf16, true)
QS_DEFINE_DENSE_FOLD_TYPED_STORE(DenseFoldWrowF16Store,  qs_f16,  qs_f16,  true)
QS_DEFINE_DENSE_FOLD_TYPED_STORE(DenseFoldWrowF32Store,  float,   float,   true)
#endif
#undef QS_DEFINE_DENSE_FOLD_TYPED_STORE

/// Fused DET5 MoE finalize + gated shared-expert BF16 store (`src/kernels/gemm.metal:291-320`, `TNX_FINAL_DN`).
/// `dn_vals` is `int32_t` matching `src/root.zig:581` and `src/w8a8/hint8_moe_fused.zig:3015`.
struct DenseFoldDet5DnBf16Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)v;
        return ctx.qs__op_y[0];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <int BM_V, int BN_V, int CAP_V, typename OpT, typename AT, typename BT, typename AccT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_tile(
        QS_CONST_REF(Bindings) b, thread OpT& op, thread const AT&, thread const BT&,
        ulong hm, bool /*all_held*/, bool over, thread AccT& acc,
        int m0, int n0, int rows, int cols, int m_rows, int n_cols
    ) {
        using namespace mpp::tensor_ops;
        auto dT = op.template get_destination_cooperative_tensor<AT, BT, bfloat>();
        device bfloat* y = reinterpret_cast<device bfloat*>(b.qs__op_y);
        const device bfloat* dn_gate = reinterpret_cast<const device bfloat*>(b.qs__op_dn_gate);
        const uint st_dn = b.qs__op_dn_stat[0];
#pragma clang loop unroll(full)
        TNX_FOR_HELD_IN(hm, CAP_V, dT, i_, r_, c_) {
            const int rr = m0 + r_;
            const int cc = n0 + c_;
            if (rr < m_rows && cc < n_cols) {
                const uint off_dn = uint(rr) * uint(n_cols) + uint(cc);
                float routed_dn = float(b.qs__op_dn_acc[off_dn]) * 0x1p-22f;
                if ((st_dn & 2u) != 0u) {
                    routed_dn = TNX_NAN;
                } else if ((st_dn & 1u) != 0u) {
                    routed_dn = ::qs_det5::lookup_elem(
                        off_dn, routed_dn, b.qs__op_dn_bloom, b.qs__op_dn_keys, b.qs__op_dn_vals
                    );
                }
                const float gate_dn = 1.0f / (1.0f + metal::exp(-float(dn_gate[rr])));
                dT[i_] = bfloat(metal::fma(float(bfloat(acc[i_])), gate_dn, routed_dn));
            } else {
                dT[i_] = bfloat(0);
            }
        }
        if (over) {
            TNX_FOR_HELD_V(dT, i_) dT[i_] = bfloat(TNX_NAN);
        }
        if (rows == BM_V && cols == BN_V) {
            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tC(
                y + size_t(m0) * size_t(n_cols) + size_t(n0),
                dextents<int32_t, 2>(BN_V, BM_V),
                array<int32_t, 2>({1, n_cols})
            );
            dT.store(tC);
        } else {
            TNX_FOR_HELD(dT, i_, r_, c_) {
                const int n = n0 + c_;
                const int m = m0 + r_;
                if (m < m_rows && n < n_cols) y[size_t(m) * size_t(n_cols) + size_t(n)] = dT[i_];
            }
        }
    }
#endif
};

/// Extended `DenseInt8NarrowCore` loader supporting `BM in {16, 32, 64}`, `BN in {32, 64, 128}`,
/// `NSG` (FC for `BM=16`, template for `BM>16`), `MULTI3 in {0, 1}`, and FC `IS_BLOCK`/`WS_BLK`/`XS_BLK`.
template <int BM_V, int BN_V, int NSG_V, bool MULTI3_V>
struct DenseNarrowExtLoaderImpl {
    QS_STATIC_CONSTEXPR bool kIsExt = true;
    QS_STATIC_CONSTEXPR bool kIsFused = false;
    QS_STATIC_CONSTEXPR int kBm = BM_V;
    QS_STATIC_CONSTEXPR int kBn = BN_V;
    QS_STATIC_CONSTEXPR int kNsg = NSG_V;
    QS_STATIC_CONSTEXPR bool kMulti3 = MULTI3_V;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* xq_ptr_for(QS_CONST_REF(Bindings) b, int xs_seg) {
        if constexpr (!MULTI3_V) {
            (void)xs_seg;
            return reinterpret_cast<const device int8_t*>(b.qs__op_xq);
        } else {
            const device int8_t* p0 = reinterpret_cast<const device int8_t*>(b.qs__op_xq0);
            const device int8_t* p1 = reinterpret_cast<const device int8_t*>(b.qs__op_xq1);
            const device int8_t* p2 = reinterpret_cast<const device int8_t*>(b.qs__op_xq2);
            return (xs_seg == 0) ? p0 : ((xs_seg == 1) ? p1 : p2);
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int8_t* wq_ptr(QS_CONST_REF(Bindings) b) {
        return const_cast<device int8_t*>(reinterpret_cast<const device int8_t*>(b.qs__op_wq));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float read_xs_idx(QS_CONST_REF(Bindings) b, int xs_seg, size_t idx) {
        if constexpr (!MULTI3_V) {
            (void)xs_seg;
            return float(b.qs__op_xs[idx]);
        } else {
            return (xs_seg == 0) ? float(b.qs__op_xs0[idx])
                : ((xs_seg == 1) ? float(b.qs__op_xs1[idx]) : float(b.qs__op_xs2[idx]));
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_xs_blk(
        QS_CONST_REF(Bindings) b, int xs_seg, int g, int row, int m_rows, int nb
    ) {
        if (row >= m_rows) return 0.0f;
        const size_t idx = tnx_fc_di8_xs_blk
            ? (size_t(g) * size_t(m_rows) + size_t(row))
            : (size_t(row) * size_t(nb) + size_t(g));
        return read_xs_idx(b, xs_seg, idx);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_ws_blk(
        QS_CONST_REF(Bindings) b, int g, int col, int n_cols, int nb
    ) {
        if (col >= n_cols) return 0.0f;
        const size_t idx = tnx_fc_di8_ws_blk
            ? (size_t(g) * size_t(n_cols) + size_t(col))
            : (size_t(col) * size_t(nb) + size_t(g));
        return float(b.qs__op_ws[idx]);
    }
#endif
};

#define QS_DEFINE_DENSE_NARROW_EXT_LOADER(NAME, BM_V, BN_V, NSG_V, MULTI3_V) \
struct NAME { \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true; \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = ((BM_V) == 16); \
    typedef DenseNarrowExtLoaderImpl<BM_V, BN_V, NSG_V, MULTI3_V> Impl; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { \
        if constexpr (MULTI3_V) return float(ctx.qs__op_xq0[0]); \
        else return float(ctx.qs__op_xq[0]); \
    } \
};

// BM=16 (NSG_V is max SMEM NSG: 4 for BN=32/64, 2 for BN=128; actual NSG comes from tnx_fc_di8_nsg)
QS_DEFINE_DENSE_NARROW_EXT_LOADER(DenseNarrow16x32Loader,      16,  32, 4, false)
QS_DEFINE_DENSE_NARROW_EXT_LOADER(DenseNarrow16x64Loader,      16,  64, 4, false)
QS_DEFINE_DENSE_NARROW_EXT_LOADER(DenseNarrow16x128Loader,     16, 128, 2, false)
QS_DEFINE_DENSE_NARROW_EXT_LOADER(DenseNarrow16x32M3Loader,    16,  32, 4, true)
QS_DEFINE_DENSE_NARROW_EXT_LOADER(DenseNarrow16x64M3Loader,    16,  64, 4, true)
QS_DEFINE_DENSE_NARROW_EXT_LOADER(DenseNarrow16x128M3Loader,   16, 128, 2, true)
// BM=32 (smem_bytes = 0)
QS_DEFINE_DENSE_NARROW_EXT_LOADER(DenseNarrow32x32Sg2Loader,   32,  32, 2, false)
QS_DEFINE_DENSE_NARROW_EXT_LOADER(DenseNarrow32x32Sg4Loader,   32,  32, 4, false)
QS_DEFINE_DENSE_NARROW_EXT_LOADER(DenseNarrow32x64Sg2Loader,   32,  64, 2, false)
QS_DEFINE_DENSE_NARROW_EXT_LOADER(DenseNarrow32x64Sg4Loader,   32,  64, 4, false)
QS_DEFINE_DENSE_NARROW_EXT_LOADER(DenseNarrow32x128Sg2Loader,  32, 128, 2, false)
QS_DEFINE_DENSE_NARROW_EXT_LOADER(DenseNarrow32x128Sg4Loader,  32, 128, 4, false)
QS_DEFINE_DENSE_NARROW_EXT_LOADER(DenseNarrow32x32Sg2M3Loader, 32,  32, 2, true)
QS_DEFINE_DENSE_NARROW_EXT_LOADER(DenseNarrow32x32Sg4M3Loader, 32,  32, 4, true)
QS_DEFINE_DENSE_NARROW_EXT_LOADER(DenseNarrow32x64Sg2M3Loader, 32,  64, 2, true)
QS_DEFINE_DENSE_NARROW_EXT_LOADER(DenseNarrow32x64Sg4M3Loader, 32,  64, 4, true)
QS_DEFINE_DENSE_NARROW_EXT_LOADER(DenseNarrow32x128Sg2M3Loader,32, 128, 2, true)
QS_DEFINE_DENSE_NARROW_EXT_LOADER(DenseNarrow32x128Sg4M3Loader,32, 128, 4, true)
// BM=64 (smem_bytes = 0; 64x128 requires NSG=4 so CAP=64 <= 64)
QS_DEFINE_DENSE_NARROW_EXT_LOADER(DenseNarrow64x32Sg2Loader,   64,  32, 2, false)
QS_DEFINE_DENSE_NARROW_EXT_LOADER(DenseNarrow64x32Sg4Loader,   64,  32, 4, false)
QS_DEFINE_DENSE_NARROW_EXT_LOADER(DenseNarrow64x64Sg2Loader,   64,  64, 2, false)
QS_DEFINE_DENSE_NARROW_EXT_LOADER(DenseNarrow64x64Sg4Loader,   64,  64, 4, false)
QS_DEFINE_DENSE_NARROW_EXT_LOADER(DenseNarrow64x128Sg4Loader,  64, 128, 4, false)
QS_DEFINE_DENSE_NARROW_EXT_LOADER(DenseNarrow64x32Sg2M3Loader, 64,  32, 2, true)
QS_DEFINE_DENSE_NARROW_EXT_LOADER(DenseNarrow64x32Sg4M3Loader, 64,  32, 4, true)
QS_DEFINE_DENSE_NARROW_EXT_LOADER(DenseNarrow64x64Sg2M3Loader, 64,  64, 2, true)
QS_DEFINE_DENSE_NARROW_EXT_LOADER(DenseNarrow64x64Sg4M3Loader, 64,  64, 4, true)
QS_DEFINE_DENSE_NARROW_EXT_LOADER(DenseNarrow64x128Sg4M3Loader,64, 128, 4, true)
#undef QS_DEFINE_DENSE_NARROW_EXT_LOADER

/// Fused on-the-fly FWHT-256 + symmetric int8 quantizer loader for `DenseInt8NarrowCore`
/// (`src/w8a8/hint8_decode_narrow.metal` NARROW_OP 3, `M=1..16`, `BM=16, BN=64, NSG=4`).
/// Shares `qs_fwht::rot_quant_b256_u2` with `QuantSmallMB256Core` (zero duplicated quant code).
template <int kInKind> // 0=bf16, 1=f16, 2=f32
struct DenseNarrowFusedLoaderImpl {
    QS_STATIC_CONSTEXPR bool kIsExt = false;
    QS_STATIC_CONSTEXPR bool kIsFused = true;
    QS_STATIC_CONSTEXPR bool kMulti3 = false;
    QS_STATIC_CONSTEXPR int kBm = 16;
    QS_STATIC_CONSTEXPR int kBn = 64;
    QS_STATIC_CONSTEXPR int kNsg = 4;
    QS_STATIC_CONSTEXPR int kSgStride = 272;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int8_t* wq_ptr(QS_CONST_REF(Bindings) b) {
        return const_cast<device int8_t*>(reinterpret_cast<const device int8_t*>(b.qs__op_wq));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load1(QS_CONST_REF(Bindings) b, size_t idx) {
        if constexpr (kInKind == 0) return float(reinterpret_cast<const device bfloat*>(b.qs__op_x)[idx]);
        else if constexpr (kInKind == 1) return float(reinterpret_cast<const device half*>(b.qs__op_x)[idx]);
        else return reinterpret_cast<const device float*>(b.qs__op_x)[idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void prepare_block_smem(
        QS_CONST_REF(Bindings) b,
        int g,
        int m_rows,
        int k_dim,
        qs_u32 lane,
        threadgroup int8_t* sg_xq_base,
        threadgroup float* sg_xs_base
    ) {
        const uint k0 = uint(g * 256) + lane * 8u;
        const uint mask8 = tnx_sign_mask8(size_t(k0));
        for (int m = 0; m < m_rows; ++m) {
            const size_t base = size_t(m) * size_t(k_dim) + size_t(k0);
            float sv = 0.0f;
            const uint2 packed = ::qs_fwht::rot_quant_b256_u2(
                mask8, lane,
                load1(b, base + 0u), load1(b, base + 1u), load1(b, base + 2u), load1(b, base + 3u),
                load1(b, base + 4u), load1(b, base + 5u), load1(b, base + 6u), load1(b, base + 7u),
                sv
            );
            if (lane == 0u) sg_xs_base[m] = sv;
            *reinterpret_cast<threadgroup uint2*>(sg_xq_base + size_t(m) * size_t(kSgStride) + size_t(lane) * 8u) = packed;
        }
    }
#endif
};

struct DenseNarrowFusedBf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    typedef DenseNarrowFusedLoaderImpl<0> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return qs_bf16_to_f32(ctx.qs__op_x[0]); }
};
struct DenseNarrowFusedF16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    typedef DenseNarrowFusedLoaderImpl<1> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { (void)ctx; return 0.0f; }
};
struct DenseNarrowFusedF32Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    typedef DenseNarrowFusedLoaderImpl<2> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return ctx.qs__op_x[0]; }
};

#define QS_DEFINE_DENSE_NARROW_TYPED_STORE(NAME, HOST_T, MTL_T, WROW_V) \
struct NAME { \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true; \
    typedef MTL_T OutT; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE HOST_T apply(float v, QS_CONST_REF(CtxT) ctx) { (void)v; return ctx.qs__op_y[0]; } \
    template <int CAP_V, typename CT, typename AccT, typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE void store_tile( \
        QS_CONST_REF(Bindings) b, thread CT& ct_c, ulong hm, bool all_held, bool over, \
        thread AccT& acc, int m0, int n0, int m_rows, int n_cols \
    ) { \
        device MTL_T* y = reinterpret_cast<device MTL_T*>(b.qs__op_y); \
        if (over) { \
            TNX_FOR_HELD(ct_c, idx_, row_, col_) { \
                if (m0 + row_ < m_rows && n0 + col_ < n_cols) y[size_t(m0 + row_) * size_t(n_cols) + size_t(n0 + col_)] = MTL_T(TNX_NAN); \
            } \
        } else if (all_held) { \
            _Pragma("clang loop unroll(full)") \
            TNX_FOR_ALL_IN(CAP_V, ct_c, idx_, row_, col_) { \
                if (m0 + row_ < m_rows && n0 + col_ < n_cols) { \
                    const float val = WROW_V ? (acc[idx_] * float(b.qs__op_ws[n0 + col_])) : acc[idx_]; \
                    y[size_t(m0 + row_) * size_t(n_cols) + size_t(n0 + col_)] = MTL_T(val); \
                } \
            } \
        } else { \
            _Pragma("clang loop unroll(full)") \
            TNX_FOR_HELD_IN(hm, CAP_V, ct_c, idx_, row_, col_) { \
                if (m0 + row_ < m_rows && n0 + col_ < n_cols) { \
                    const float val = WROW_V ? (acc[idx_] * float(b.qs__op_ws[n0 + col_])) : acc[idx_]; \
                    y[size_t(m0 + row_) * size_t(n_cols) + size_t(n0 + col_)] = MTL_T(val); \
                } \
            } \
        } \
    } \
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
QS_DEFINE_DENSE_NARROW_TYPED_STORE(DenseNarrowF16Store,      qs_f16,  half,   false)
QS_DEFINE_DENSE_NARROW_TYPED_STORE(DenseNarrowF32Store,      float,   float,  false)
QS_DEFINE_DENSE_NARROW_TYPED_STORE(DenseNarrowWrowBf16Store, qs_bf16, bfloat, true)
QS_DEFINE_DENSE_NARROW_TYPED_STORE(DenseNarrowWrowF16Store,  qs_f16,  half,   true)
QS_DEFINE_DENSE_NARROW_TYPED_STORE(DenseNarrowWrowF32Store,  float,   float,  true)
#else
QS_DEFINE_DENSE_NARROW_TYPED_STORE(DenseNarrowF16Store,      qs_f16,  qs_f16,  false)
QS_DEFINE_DENSE_NARROW_TYPED_STORE(DenseNarrowF32Store,      float,   float,   false)
QS_DEFINE_DENSE_NARROW_TYPED_STORE(DenseNarrowWrowBf16Store, qs_bf16, qs_bf16, true)
QS_DEFINE_DENSE_NARROW_TYPED_STORE(DenseNarrowWrowF16Store,  qs_f16,  qs_f16,  true)
QS_DEFINE_DENSE_NARROW_TYPED_STORE(DenseNarrowWrowF32Store,  float,   float,   true)
#endif
#undef QS_DEFINE_DENSE_NARROW_TYPED_STORE

} // namespace qs_hooks

#endif // QS_DENSE_INT8_HOOKS_QKH_HPP
