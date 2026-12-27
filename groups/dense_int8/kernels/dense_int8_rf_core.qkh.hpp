// SPDX-License-Identifier: Apache-2.0
// Unified Dense-Int8 & BF16 Row-Factor (RF) NAX GEMM Core (`DenseInt8RfGemmCore`, `groups/dense_int8/`):
//   - Covers `src/kernels/gemm.metal` MODE 0 (whole-K `matmul2d`) and MODE 1 (BK=64 loop)
//     for `INT8=0|1`, `SPLIT=1|>1`, `SWZ`, `ORDER2D`, `N`, `K` via Metal function constants
//     (indices 100..104, 111; disjoint from `quant_h256_hooks` 0..5). `no_dead_tg` is dropped
//     (no served engine or plugin sets `TNX_GEMM_NO_DEAD_TG`).
//   - Supports `bf16`, `f16`, and `f32` outputs for unsplit `int8` RF tiles, `i32` partials for
//     split-K `int8` RF tiles, and `f32` outputs/partials for `bf16` router tiles.
//   - Uses inline signed tile decode matching `gemm.metal` (`per_slice`/`ks`/`t` hoisted into AGX constant
//     program), integer-only `rf_imin` (`metal::min` -> `@air.min.s.i32`), split-K narrow power-of-2
//     `N` stride specialization, and a single `store_tile` epilogue body. Zero stack arrays, IEEE-safe.

#ifndef QS_DENSE_INT8_RF_CORE_QKH_HPP
#define QS_DENSE_INT8_RF_CORE_QKH_HPP

#include "dense_int8/dense_int8_hooks.qkh.hpp"

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// Fail-closed Metal function constants for extended `dense_int8` RF cores
// (indices 100..104, 111, disjoint from `quant_h256_hooks.qkh.hpp` indices 0..5).
constant int  tnx_fc_di8_k          [[function_constant(100)]];
constant int  tnx_fc_di8_n          [[function_constant(101)]];
constant int  tnx_fc_di8_swz        [[function_constant(102)]];
constant bool tnx_fc_di8_order2d    [[function_constant(103)]];
constant int  tnx_fc_di8_split      [[function_constant(104)]];
constant int  tnx_fc_di8_mode       [[function_constant(111)]];
#endif

namespace qs_hooks {

template <int BM_V, int BN_V, int NSG_V, bool IS_INT8_V, bool SPLIT_GT1_V, int FIXED_N_V = 0>
struct DenseRfGemmLoaderImpl {
    QS_STATIC_CONSTEXPR int kBm = BM_V;
    QS_STATIC_CONSTEXPR int kBn = BN_V;
    QS_STATIC_CONSTEXPR int kNsg = NSG_V;
    QS_STATIC_CONSTEXPR bool kIsInt8 = IS_INT8_V;
    QS_STATIC_CONSTEXPR bool kSplitGt1 = SPLIT_GT1_V;
    QS_STATIC_CONSTEXPR int kFixedN = FIXED_N_V;
};

#define QS_DEFINE_RF_GEMM_LOADER_N(NAME, BM_V, BN_V, NSG_V, IS_I8, SP_GT1, FIXED_N_V) \
struct NAME { \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true; \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false; \
    typedef DenseRfGemmLoaderImpl<BM_V, BN_V, NSG_V, IS_I8, SP_GT1, FIXED_N_V> Impl; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { \
        if constexpr (IS_I8) return float(ctx.qs__op_x[0]); \
        else return qs_bf16_to_f32(ctx.qs__op_x[0]); \
    } \
};
#define QS_DEFINE_RF_GEMM_LOADER(NAME, BM_V, BN_V, NSG_V, IS_I8, SP_GT1) \
    QS_DEFINE_RF_GEMM_LOADER_N(NAME, BM_V, BN_V, NSG_V, IS_I8, SP_GT1, 0)

// Caller-backed Option-B tile loaders (`int8` RF: 8 unsplit + 3 split; `bf16`: 1 unsplit + 2 split)
QS_DEFINE_RF_GEMM_LOADER(DenseGemmI8_32x128Sg4Loader,     32, 128,  4, true,  false)
QS_DEFINE_RF_GEMM_LOADER(DenseGemmI8_64x128Sg4Loader,     64, 128,  4, true,  false)
QS_DEFINE_RF_GEMM_LOADER(DenseGemmI8_64x128Sg8Loader,     64, 128,  8, true,  false)
QS_DEFINE_RF_GEMM_LOADER(DenseGemmI8_128x64Sg8Loader,    128,  64,  8, true,  false)
QS_DEFINE_RF_GEMM_LOADER(DenseGemmI8_128x128Sg8Loader,   128, 128,  8, true,  false)
QS_DEFINE_RF_GEMM_LOADER(DenseGemmI8_256x64Sg8Loader,    256,  64,  8, true,  false)
QS_DEFINE_RF_GEMM_LOADER(DenseGemmI8_256x128Sg16Loader,  256, 128, 16, true,  false)
QS_DEFINE_RF_GEMM_LOADER(DenseGemmI8_128x256Sg16Loader,  128, 256, 16, true,  false)
QS_DEFINE_RF_GEMM_LOADER(DenseGemmI8_32x128Sg4SpLoader,   32, 128,  4, true,  true)
QS_DEFINE_RF_GEMM_LOADER(DenseGemmI8_64x128Sg4SpLoader,   64, 128,  4, true,  true)
QS_DEFINE_RF_GEMM_LOADER(DenseGemmI8_128x64Sg8SpLoader,  128,  64,  8, true,  true)
// Inkling 2 step router (`N = 128` fixed at compile time so MPP store folds stride/offset shifts)
QS_DEFINE_RF_GEMM_LOADER_N(DenseGemmBf16_32x32Sg4SpLoader, 32, 32,  4, false, true, 128)
QS_DEFINE_RF_GEMM_LOADER(DenseGemmBf16_64x128Sg4Loader,   64, 128,  4, false, false)
QS_DEFINE_RF_GEMM_LOADER(DenseGemmBf16_64x128Sg4SpLoader, 64, 128,  4, false, true)
#undef QS_DEFINE_RF_GEMM_LOADER
#undef QS_DEFINE_RF_GEMM_LOADER_N

// Store policy kinds for DenseInt8RfGemmCore: 0=plain, 2=split
template <typename OutMtlT, int kKind>
struct DenseRfGemmStoreImpl {
    QS_STATIC_CONSTEXPR int kStoreKind = kKind;
    typedef OutMtlT OutT;
};

#define QS_DEFINE_RF_GEMM_STORE(NAME, HOST_T, MTL_T, KIND) \
struct NAME { \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true; \
    typedef DenseRfGemmStoreImpl<MTL_T, KIND> Impl; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE HOST_T apply(float v, QS_CONST_REF(CtxT) ctx) { (void)v; return ctx.qs__op_y[0]; } \
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
QS_DEFINE_RF_GEMM_STORE(DenseRfPlainBf16Store, qs_bf16, bfloat,  0)
QS_DEFINE_RF_GEMM_STORE(DenseRfPlainF16Store,  qs_f16,  half,    0)
QS_DEFINE_RF_GEMM_STORE(DenseRfPlainF32Store,  float,   float,   0)
QS_DEFINE_RF_GEMM_STORE(DenseRfSplitI32Store,  qs_i32,  int32_t, 2)
QS_DEFINE_RF_GEMM_STORE(DenseRfSplitF32Store,  float,   float,   2)
#else
QS_DEFINE_RF_GEMM_STORE(DenseRfPlainBf16Store, qs_bf16, qs_bf16, 0)
QS_DEFINE_RF_GEMM_STORE(DenseRfPlainF16Store,  qs_f16,  qs_f16,  0)
QS_DEFINE_RF_GEMM_STORE(DenseRfPlainF32Store,  float,   float,   0)
QS_DEFINE_RF_GEMM_STORE(DenseRfSplitI32Store,  qs_i32,  qs_i32,  2)
QS_DEFINE_RF_GEMM_STORE(DenseRfSplitF32Store,  float,   float,   2)
#endif
#undef QS_DEFINE_RF_GEMM_STORE

} // namespace qs_hooks

namespace qs_cores {

/// Unified whole-K / BK=64 NAX GEMM core (`gemm.metal` MODE 0/1).
struct DenseInt8RfGemmCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 0u;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    /// Integer-only `metal::min` wrapper: emits `@air.min.s.i32` (ternary `(a < b) ? a : b`
    /// lowers to `@llvm.smin.i32` and costs +2..3 AGX uniform/register slots inside `TNX_FOR_HELD`).
    /// Overloaded on `int` only so floating-point values cannot call it.
    static QS_DEVICE QS_FORCEINLINE int rf_imin(int a, int b) {
        return metal::min(a, b);
    }

    /// Direct activation row-scale reader for `DenseInt8RfGemmCore::run`.
    struct DirectRfXsLoader {
        template <typename Bindings>
        static QS_DEVICE QS_FORCEINLINE float read_xs(QS_CONST_REF(Bindings) b, int, int m) {
            return float(b.qs__op_xs[m]);
        }
    };

    /// Single full-tile / edge-tile store helper shared by split-K partials and plain outputs.
    template <int BM, int BN, typename OutT, typename TileT>
    static QS_DEVICE QS_FORCEINLINE void store_tile(
        device OutT* dst,
        size_t base,
        thread TileT& tile,
        int m0,
        int n0,
        int rows,
        int cols,
        int m_rows,
        int n_cols
    ) {
        using namespace mpp::tensor_ops;
        if (rows == BM && cols == BN) {
            tensor<device OutT, dextents<int32_t, 2>, tensor_inline> tOut(
                dst + base + size_t(m0) * size_t(n_cols) + size_t(n0),
                dextents<int32_t, 2>(BN, BM),
                array<int32_t, 2>({1, n_cols})
            );
            tile.store(tOut);
        } else {
            TNX_FOR_HELD(tile, i_, r_, c_) {
                const int n = n0 + c_;
                const int m = m0 + r_;
                if (m < m_rows && n < n_cols) dst[base + size_t(m) * size_t(n_cols) + size_t(n)] = tile[i_];
            }
        }
    }

    /// Epilogue for split-K raw partials and plain (scaled INT8 or BF16) outputs.
    /// `XsLoader::read_xs(b, xs_seg, m)` parameterizes direct vs Multi3 activation scales.
    /// When `kCheckOver` is true (Narrow BM=32/64 RF), poisons elements with `TNX_NAN` on capacity overflow.
    template <
        int BM, int BN, int NSG, bool IS_INT8, int kStoreKind, typename OutT,
        typename XsLoader, bool kCheckOver,
        typename Bindings, typename OpT, typename AT, typename BT, typename CT>
    static QS_DEVICE QS_FORCEINLINE void emit_out(
        QS_CONST_REF(Bindings) b,
        thread OpT& op,
        thread AT& tA,
        thread BT& tB,
        thread CT& cT,
        int ks,
        int m0,
        int n0,
        int rows,
        int cols,
        int m_rows,
        int n_cols,
        int xs_seg
    ) {
        (void)tA;
        (void)tB;
        (void)xs_seg;
        device OutT* dst = reinterpret_cast<device OutT*>(b.qs__op_y);
        if constexpr (kStoreKind == 2) {
            // Fold power-of-2 narrow split-K output strides (router N=128, kd/vd N=64/32)
            // into compile-time shifts on the function-constant `n_cols`; untaken branches DCE.
            if (n_cols == 128) {
                const size_t base = size_t(ks) * size_t(m_rows) * 128u;
                store_tile<BM, BN, OutT>(dst, base, cT, m0, n0, rows, cols, m_rows, 128);
            } else if (n_cols == 64) {
                const size_t base = size_t(ks) * size_t(m_rows) * 64u;
                store_tile<BM, BN, OutT>(dst, base, cT, m0, n0, rows, cols, m_rows, 64);
            } else if (n_cols == 32) {
                const size_t base = size_t(ks) * size_t(m_rows) * 32u;
                store_tile<BM, BN, OutT>(dst, base, cT, m0, n0, rows, cols, m_rows, 32);
            } else {
                const size_t base = size_t(ks) * size_t(m_rows) * size_t(n_cols);
                store_tile<BM, BN, OutT>(dst, base, cT, m0, n0, rows, cols, m_rows, n_cols);
            }
        } else {
            auto dT = op.template get_destination_cooperative_tensor<AT, BT, OutT>();
            bool over = false;
            if constexpr (kCheckOver) {
                constexpr int CAP = (BM * BN) / (NSG * 32);
                (void)::qs_hooks::qs_dense_i8_held_mask<CAP>(cT, over);
            }
            if constexpr (IS_INT8) {
                if constexpr (kCheckOver) {
                    if (over) {
                        TNX_FOR_HELD_V(dT, i_) dT[i_] = OutT(TNX_NAN);
                    } else {
                        TNX_FOR_HELD(cT, i_, r_, c_) {
                            const int n = rf_imin(n0 + c_, n_cols - 1);
                            const int m = rf_imin(m0 + r_, m_rows - 1);
                            dT[i_] = OutT((float(cT[i_]) * XsLoader::read_xs(b, xs_seg, m)) * float(b.qs__op_ws[n]));
                        }
                    }
                } else {
                    TNX_FOR_HELD(cT, i_, r_, c_) {
                        const int n = rf_imin(n0 + c_, n_cols - 1);
                        const int m = rf_imin(m0 + r_, m_rows - 1);
                        dT[i_] = OutT((float(cT[i_]) * XsLoader::read_xs(b, xs_seg, m)) * float(b.qs__op_ws[n]));
                    }
                }
            } else {
                TNX_FOR_HELD_V(cT, i_) dT[i_] = OutT(cT[i_]);
            }
            store_tile<BM, BN, OutT>(dst, 0u, dT, m0, n0, rows, cols, m_rows, n_cols);
        }
    }

    /// Unified whole-K `matmul2d(BM, BN, dynamic_extent, multiply)` + `emit_out`.
    /// Called by both `DenseInt8RfGemmCore::run` (MODE 0) and `DenseInt8NarrowExtCore` BM=32/64 RF.
    template <
        int BM, int BN, int NSG, bool IS_INT8, int kStoreKind, typename OutT,
        typename XsLoader, bool kCheckOver,
        typename Bindings, typename AT, typename BT>
    static QS_DEVICE QS_FORCEINLINE void run_whole_k(
        QS_CONST_REF(Bindings) b,
        thread AT& tA,
        thread BT& tB,
        int ks,
        int m0,
        int n0,
        int rows,
        int cols,
        int m_rows,
        int n_cols,
        int xs_seg
    ) {
        using namespace mpp::tensor_ops;
        typedef metal::conditional_t<IS_INT8, int32_t, float> TACC;
        constexpr auto desc = matmul2d_descriptor(
            BM, BN, static_cast<int>(dynamic_extent), false, true, false,
            matmul2d_descriptor::mode::multiply);
        matmul2d<desc, execution_simdgroups<NSG>> op;
        auto cT = op.template get_destination_cooperative_tensor<AT, BT, TACC>();
        op.run(tA, tB, cT);
        emit_out<BM, BN, NSG, IS_INT8, kStoreKind, OutT, XsLoader, kCheckOver>(
            b, op, tA, tB, cT, ks, m0, n0, rows, cols, m_rows, n_cols, xs_seg);
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace mpp::tensor_ops;
        typedef typename Binding::in_t::Impl Loader;
        typedef typename Binding::store_t::Impl Store;
        constexpr int BM = Loader::kBm;
        constexpr int BN = Loader::kBn;
        constexpr int NSG = Loader::kNsg;
        constexpr bool IS_INT8 = Loader::kIsInt8;
        typedef metal::conditional_t<IS_INT8, int8_t, bfloat> TX;
        typedef metal::conditional_t<IS_INT8, int32_t, float> TACC;
        typedef typename Store::OutT OutT;

        constexpr int FIXED_N = Loader::kFixedN;
        const int m_rows = int(p.qs__op_m_rows);
        const int n_cols = (FIXED_N > 0) ? FIXED_N : tnx_fc_di8_n;
        const int k_dim = tnx_fc_di8_k;
        const int split = tnx_fc_di8_split;
        const int kl = k_dim / split;
        const int tn_tot = (n_cols + BN - 1) / BN;
        const int tm_tot = (m_rows + BM - 1) / BM;
        const int swz_span = 1 << tnx_fc_di8_swz;
        const int grp = rf_imin(swz_span, tm_tot);
        const int tg_x = int(QS_BLOCK_IDX_X());
        // Signed 1D tile decode matching `src/kernels/gemm.metal` (`NO_DEAD_TG == 0`):
        // inline (no out-param helper) with unconditional `per_slice`/`ks`/`t` so Metal 4.0
        // hoists reciprocals into `_agc.main.constant_program` with zero prologue bloat.
        int ks = 0;
        int tm;
        int tn;
        if (tnx_fc_di8_order2d) {
            const int gc = rf_imin(swz_span, tn_tot);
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
        if ((Loader::kSplitGt1 && ks >= split) || tm >= tm_tot || tn >= tn_tot) return;
        const int m0 = tm * BM;
        const int n0 = tn * BN;
        const int rows = rf_imin(BM, m_rows - m0);
        const int cols = rf_imin(BN, n_cols - n0);
        device TX* x_ptr = const_cast<device TX*>(reinterpret_cast<const device TX*>(b.qs__op_x)) + size_t(m0) * size_t(k_dim) + size_t(ks) * size_t(kl);
        device TX* w_ptr = const_cast<device TX*>(reinterpret_cast<const device TX*>(b.qs__op_w)) + size_t(n0) * size_t(k_dim) + size_t(ks) * size_t(kl);
        tensor<device TX, dextents<int32_t, 2>, tensor_inline> tA(x_ptr, dextents<int32_t, 2>(kl, rows), array<int32_t, 2>({1, k_dim}));
        tensor<device TX, dextents<int32_t, 2>, tensor_inline> tB(w_ptr, dextents<int32_t, 2>(kl, cols), array<int32_t, 2>({1, k_dim}));

        if (tnx_fc_di8_mode == 0) {
            constexpr auto desc = matmul2d_descriptor(
                BM, BN, static_cast<int>(dynamic_extent), false, true, false,
                matmul2d_descriptor::mode::multiply);
            matmul2d<desc, execution_simdgroups<NSG>> op;
            auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), TACC>();
            op.run(tA, tB, cT);
            emit_out<BM, BN, NSG, IS_INT8, Store::kStoreKind, OutT, DirectRfXsLoader, false>(
                b, op, tA, tB, cT, ks, m0, n0, rows, cols, m_rows, n_cols, 0);
        } else {
            constexpr auto desc = matmul2d_descriptor(
                BM, BN, 64, false, true, false,
                matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc, execution_simdgroups<NSG>> op;
            auto a0 = tA.template slice<64, BM>(0, 0);
            auto b0 = tB.template slice<64, BN>(0, 0);
            auto cT = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), TACC>();
            TNX_FOR_HELD_V(cT, i_) cT[i_] = 0;
            for (int kb = 0; kb < kl / 64; ++kb) {
                auto sa = tA.template slice<64, BM>(kb * 64, 0);
                auto sb = tB.template slice<64, BN>(kb * 64, 0);
                op.run(sa, sb, cT);
            }
            emit_out<BM, BN, NSG, IS_INT8, Store::kStoreKind, OutT, DirectRfXsLoader, false>(
                b, op, a0, b0, cT, ks, m0, n0, rows, cols, m_rows, n_cols, 0);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_DENSE_INT8_RF_CORE_QKH_HPP
