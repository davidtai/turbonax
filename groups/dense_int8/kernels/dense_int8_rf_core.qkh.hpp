// SPDX-License-Identifier: Apache-2.0
// Unified Dense-Int8 & BF16 Row-Factor (RF) NAX GEMM Core (`DenseInt8RfGemmCore`, `groups/dense_int8/`):
//   - Covers `src/kernels/gemm.metal` MODE 0 (whole-K `matmul2d`) and MODE 1 (BK=64 loop)
//     for `INT8=0|1`, `SPLIT=1|>1`, `NO_DEAD_TG`, `SWZ`, `ORDER2D`, `N`, `K` via Metal function
//     constants (indices 100..105, 111; disjoint from `quant_h256_hooks` 0..5).
//   - Exposes `run_whole_k<BM, BN, NSG, IS_INT8, kStoreKind, OutT, XsLoader, kCheckOver>` and a single
//     `emit_out` epilogue so both `GemmMode01` and `DenseInt8NarrowCore` BM=32/64 RF share one body.
//   - Standalone header: served `dense_int8` graphs on `main` do not include it, keeping served AIR
//     100% byte-identical. Zero stack arrays, IEEE-safe arithmetic.

#ifndef QS_DENSE_INT8_RF_CORE_QKH_HPP
#define QS_DENSE_INT8_RF_CORE_QKH_HPP

#include "dense_int8/dense_int8_hooks.qkh.hpp"

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// Fail-closed Metal function constants for extended `dense_int8` RF/Fold/Narrow cores
// (indices 100..111, disjoint from `quant_h256_hooks.qkh.hpp` indices 0..5).
constant int  tnx_fc_di8_k          [[function_constant(100)]];
constant int  tnx_fc_di8_n          [[function_constant(101)]];
constant int  tnx_fc_di8_swz        [[function_constant(102)]];
constant bool tnx_fc_di8_order2d    [[function_constant(103)]];
constant int  tnx_fc_di8_split      [[function_constant(104)]];
constant bool tnx_fc_di8_no_dead_tg [[function_constant(105)]];
constant int  tnx_fc_di8_mode       [[function_constant(111)]];
#endif

namespace qs_hooks {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
static QS_DEVICE QS_FORCEINLINE int qs_di8_imin(int a, int b) {
    return (a < b) ? a : b;
}

/// Decodes 1D threadgroup index `tgx` into `(ks, tm, tn)` matching `src/kernels/gemm.metal:28-76`
/// for all combinations of `SWZ` (`0..8`), `ORDER2D`, `NO_DEAD_TG`, and `SPLIT` (`1..16`).
static QS_DEVICE QS_FORCEINLINE bool qs_di8_decode_tile_fc(
    int tgx,
    int m_rows,
    int n_cols,
    int bm,
    int bn,
    thread int& ks,
    thread int& tm,
    thread int& tn
) {
    const int tn_tot = (n_cols + bn - 1) / bn;
    const int tm_tot = (m_rows + bm - 1) / bm;
    const int swz_span = 1 << tnx_fc_di8_swz;
    const int grp = qs_di8_imin(swz_span, tm_tot);
    if (tnx_fc_di8_no_dead_tg) {
        const int per_slice = tm_tot * tn_tot;
        ks = tgx / per_slice;
        const int t = tgx % per_slice;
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
            const int gc = qs_di8_imin(swz_span, tn_tot);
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
    } else if (tnx_fc_di8_order2d) {
        const int gc = qs_di8_imin(swz_span, tn_tot);
        const int bc = (tn_tot + gc - 1) / gc;
        const int per_slice = ((tm_tot + grp - 1) / grp) * grp * bc * gc;
        ks = tgx / per_slice;
        const int t = tgx % per_slice;
        const int blk = t / (grp * gc);
        const int w_ = t % (grp * gc);
        tm = (blk / bc) * grp + (w_ % grp);
        tn = (blk % bc) * gc + (w_ / grp);
    } else {
        const int per_slice = ((tm_tot + grp - 1) / grp) * grp * tn_tot;
        ks = tgx / per_slice;
        const int t = tgx % per_slice;
        const int gi = t / (grp * tn_tot);
        const int rr = t % (grp * tn_tot);
        tm = gi * grp + (rr % grp);
        tn = rr / grp;
    }
    return (tm < tm_tot) && (tn < tn_tot);
}
#endif

/// Direct single-segment row-scale reader for `DenseInt8RfGemmCore`.
/// `DenseInt8NarrowCore` BM=32/64 RF passes its own `XsLoader` (supporting Multi3 `xs_seg`).
struct DenseRfDirectXsLoader {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float read_xs(QS_CONST_REF(Bindings) b, int, int m) {
        return float(b.qs__op_xs[m]);
    }
#endif
};

template <int BM_V, int BN_V, int NSG_V, bool IS_INT8_V, bool SPLIT_GT1_V>
struct DenseRfGemmLoaderImpl {
    QS_STATIC_CONSTEXPR int kBm = BM_V;
    QS_STATIC_CONSTEXPR int kBn = BN_V;
    QS_STATIC_CONSTEXPR int kNsg = NSG_V;
    QS_STATIC_CONSTEXPR bool kIsInt8 = IS_INT8_V;
    QS_STATIC_CONSTEXPR bool kSplitGt1 = SPLIT_GT1_V;
};

#define QS_DEFINE_RF_GEMM_LOADER(NAME, BM_V, BN_V, NSG_V, IS_I8, SP_GT1) \
struct NAME { \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true; \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false; \
    typedef DenseRfGemmLoaderImpl<BM_V, BN_V, NSG_V, IS_I8, SP_GT1> Impl; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { \
        if constexpr (IS_I8) return float(ctx.qs__op_x[0]); \
        else return qs_bf16_to_f32(ctx.qs__op_x[0]); \
    } \
};

// Exact caller-backed Option-B tile loaders (`int8` RF: 8 unsplit + 5 split; `bf16`: 1 unsplit + 2 split)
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
QS_DEFINE_RF_GEMM_LOADER(DenseGemmI8_128x128Sg8SpLoader, 128, 128,  8, true,  true)
QS_DEFINE_RF_GEMM_LOADER(DenseGemmI8_256x128Sg16SpLoader,256, 128, 16, true,  true)
QS_DEFINE_RF_GEMM_LOADER(DenseGemmBf16_32x32Sg4SpLoader,  32,  32,  4, false, true)
QS_DEFINE_RF_GEMM_LOADER(DenseGemmBf16_64x128Sg4Loader,   64, 128,  4, false, false)
QS_DEFINE_RF_GEMM_LOADER(DenseGemmBf16_64x128Sg4SpLoader, 64, 128,  4, false, true)
#undef QS_DEFINE_RF_GEMM_LOADER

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
QS_DEFINE_RF_GEMM_STORE(DenseRfPlainF32Store,  float,   float,   0)
QS_DEFINE_RF_GEMM_STORE(DenseRfSplitI32Store,  qs_i32,  int32_t, 2)
QS_DEFINE_RF_GEMM_STORE(DenseRfSplitF32Store,  float,   float,   2)
#else
QS_DEFINE_RF_GEMM_STORE(DenseRfPlainBf16Store, qs_bf16, qs_bf16, 0)
QS_DEFINE_RF_GEMM_STORE(DenseRfPlainF32Store,  float,   float,   0)
QS_DEFINE_RF_GEMM_STORE(DenseRfSplitI32Store,  qs_i32,  qs_i32,  2)
QS_DEFINE_RF_GEMM_STORE(DenseRfSplitF32Store,  float,   float,   2)
#endif
#undef QS_DEFINE_RF_GEMM_STORE

} // namespace qs_hooks

namespace qs_cores {

/// Unified whole-K / BK=64 NAX GEMM core (`gemm.metal` MODE 0/1 and `DenseInt8NarrowCore` BM=32/64 RF).
struct DenseInt8RfGemmCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 0u;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    /// Single shared epilogue for split-K raw partials and plain (scaled INT8 or BF16) output.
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
        using namespace mpp::tensor_ops;
        (void)tA;
        (void)tB;
        (void)xs_seg;
        if constexpr (kStoreKind == 2) {
            const size_t base = size_t(ks) * size_t(m_rows) * size_t(n_cols);
            device OutT* part = reinterpret_cast<device OutT*>(b.qs__op_y);
            if (rows == BM && cols == BN) {
                tensor<device OutT, dextents<int32_t, 2>, tensor_inline> tP(
                    part + base + size_t(m0) * size_t(n_cols) + size_t(n0),
                    dextents<int32_t, 2>(BN, BM),
                    array<int32_t, 2>({1, n_cols})
                );
                cT.store(tP);
            } else {
                TNX_FOR_HELD(cT, i_, r_, c_) {
                    const int n = n0 + c_;
                    const int m = m0 + r_;
                    if (m < m_rows && n < n_cols) part[base + size_t(m) * size_t(n_cols) + size_t(n)] = cT[i_];
                }
            }
        } else {
            auto dT = op.template get_destination_cooperative_tensor<AT, BT, OutT>();
            bool over = false;
            if constexpr (kCheckOver) {
                constexpr int CAP = (BM * BN) / (NSG * 32);
                (void)::qs_hooks::qs_dense_i8_held_mask<CAP>(cT, over);
            }
            if constexpr (IS_INT8) {
                if (kCheckOver && over) {
                    TNX_FOR_HELD_V(dT, i_) dT[i_] = OutT(TNX_NAN);
                } else {
                    TNX_FOR_HELD(cT, i_, r_, c_) {
                        const int n = ::qs_hooks::qs_di8_imin(n0 + c_, n_cols - 1);
                        const int m = ::qs_hooks::qs_di8_imin(m0 + r_, m_rows - 1);
                        dT[i_] = OutT((float(cT[i_]) * XsLoader::read_xs(b, xs_seg, m)) * float(b.qs__op_ws[n]));
                    }
                }
            } else {
                TNX_FOR_HELD_V(cT, i_) dT[i_] = OutT(cT[i_]);
            }
            device OutT* y = reinterpret_cast<device OutT*>(b.qs__op_y);
            if (rows == BM && cols == BN) {
                tensor<device OutT, dextents<int32_t, 2>, tensor_inline> tC(
                    y + size_t(m0) * size_t(n_cols) + size_t(n0),
                    dextents<int32_t, 2>(BN, BM),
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
    }

    /// Unified whole-K `matmul2d(BM, BN, dynamic_extent, multiply)` + `emit_out`.
    /// Called by both `DenseInt8RfGemmCore::run` (MODE 0) and `DenseInt8NarrowCore` BM=32/64 RF.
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

        const int m_rows = int(p.qs__op_m_rows);
        const int n_cols = tnx_fc_di8_n;
        int ks = 0, tm = 0, tn = 0;
        if (!::qs_hooks::qs_di8_decode_tile_fc(int(QS_BLOCK_IDX_X()), m_rows, n_cols, BM, BN, ks, tm, tn)) return;
        const int m0 = tm * BM;
        const int n0 = tn * BN;
        const int k_dim = tnx_fc_di8_k;
        const int kl = k_dim / tnx_fc_di8_split;

        const int rows = ::qs_hooks::qs_di8_imin(BM, m_rows - m0);
        const int cols = ::qs_hooks::qs_di8_imin(BN, n_cols - n0);
        device TX* x_ptr = const_cast<device TX*>(reinterpret_cast<const device TX*>(b.qs__op_x)) + size_t(m0) * size_t(k_dim) + size_t(ks) * size_t(kl);
        device TX* w_ptr = const_cast<device TX*>(reinterpret_cast<const device TX*>(b.qs__op_w)) + size_t(n0) * size_t(k_dim) + size_t(ks) * size_t(kl);
        tensor<device TX, dextents<int32_t, 2>, tensor_inline> tA(x_ptr, dextents<int32_t, 2>(kl, rows), array<int32_t, 2>({1, k_dim}));
        tensor<device TX, dextents<int32_t, 2>, tensor_inline> tB(w_ptr, dextents<int32_t, 2>(kl, cols), array<int32_t, 2>({1, k_dim}));

        if (tnx_fc_di8_mode == 0) {
            run_whole_k<BM, BN, NSG, IS_INT8, Store::kStoreKind, OutT, ::qs_hooks::DenseRfDirectXsLoader, false>(
                b, tA, tB, ks, m0, n0, rows, cols, m_rows, n_cols, 0);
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
            emit_out<BM, BN, NSG, IS_INT8, Store::kStoreKind, OutT, ::qs_hooks::DenseRfDirectXsLoader, false>(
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
