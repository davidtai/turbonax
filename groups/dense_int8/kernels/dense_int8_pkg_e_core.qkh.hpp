// SPDX-License-Identifier: Apache-2.0
// Package E Unique Dense-Int8 KGDAG Cores (`groups/dense_int8/`):
//   1. `DenseInt8RfGemmCore`: unified core for `w8a8_gemm_body.metal` + `w8a8_epi_{plain,swiglu}.metal`
//      AND `src/kernels/gemm.metal` MODE 0 & MODE 1 (`INT8=0|1`, `SPLIT=1|>1`, `NO_DEAD_TG`, `SWZ`, `ORDER2D`).
//   2. `W8A8FoldSmemCore`: `src/w8a8/w8a8_fold.metal` (layout S / config mode 3, double-buffered SMEM weight
//      staging, `FB in {32,64,128,256}`, `WROW in {0,1}`, supports half last tile `N % 64 == 0`).
//   3. `DenseInt8NarrowFusedCore`: `src/w8a8/hint8_decode_narrow.metal` (`NARROW_OP == 3`, `M=1..16`,
//      reusing `QuantFwht256FixedKHook<256u>` via `#include "quant/quant_h256_hooks.qkh.hpp"`, all 9 `(x, y)` dtypes).

#ifndef QS_DENSE_INT8_PKG_E_CORE_QKH_HPP
#define QS_DENSE_INT8_PKG_E_CORE_QKH_HPP

#include "dense_int8/dense_int8_hooks.qkh.hpp"
#include "quant/quant_h256_hooks.qkh.hpp"

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

namespace qs_hooks {

// ── 1. DenseInt8RfGemmCore loaders & stores ──────────────────────────────────

template <int BM_V, int BN_V, int NSG_V, bool IS_INT8_V, bool IS_W8A8_BODY_V, bool SPLIT_GT1_V>
struct DenseRfGemmLoaderImpl {
    QS_STATIC_CONSTEXPR int kBm = BM_V;
    QS_STATIC_CONSTEXPR int kBn = BN_V;
    QS_STATIC_CONSTEXPR int kNsg = NSG_V;
    QS_STATIC_CONSTEXPR bool kIsInt8 = IS_INT8_V;
    QS_STATIC_CONSTEXPR bool kIsW8A8Body = IS_W8A8_BODY_V;
    QS_STATIC_CONSTEXPR bool kSplitGt1 = SPLIT_GT1_V;
};

#define QS_DEFINE_RF_GEMM_LOADER(NAME, BM_V, BN_V, NSG_V, IS_I8, IS_BODY, SP_GT1) \
struct NAME { \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true; \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false; \
    typedef DenseRfGemmLoaderImpl<BM_V, BN_V, NSG_V, IS_I8, IS_BODY, SP_GT1> Impl; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { \
        if constexpr (IS_I8) return float(ctx.qs__op_x[0]); \
        else return qs_bf16_to_f32(ctx.qs__op_x[0]); \
    } \
};

QS_DEFINE_RF_GEMM_LOADER(DenseW8A8Body64x64Loader,       64,  64, 4, true,  true,  false)
QS_DEFINE_RF_GEMM_LOADER(DenseGemmI8_64x128Sg4Loader,    64, 128, 4, true,  false, false)
QS_DEFINE_RF_GEMM_LOADER(DenseGemmI8_128x64Sg8Loader,   128,  64, 8, true,  false, false)
QS_DEFINE_RF_GEMM_LOADER(DenseGemmI8_64x128Sg4SpLoader,  64, 128, 4, true,  false, true)
QS_DEFINE_RF_GEMM_LOADER(DenseGemmI8_128x64Sg8SpLoader, 128,  64, 8, true,  false, true)
QS_DEFINE_RF_GEMM_LOADER(DenseGemmBf16_64x128Sg4Loader,  64, 128, 4, false, false, false)
QS_DEFINE_RF_GEMM_LOADER(DenseGemmBf16_128x64Sg8Loader, 128,  64, 8, false, false, false)
QS_DEFINE_RF_GEMM_LOADER(DenseGemmBf16_64x128Sg4SpLoader,64, 128, 4, false, false, true)
QS_DEFINE_RF_GEMM_LOADER(DenseGemmBf16_128x64Sg8SpLoader,128, 64, 8, false, false, true)
#undef QS_DEFINE_RF_GEMM_LOADER

// Store policy kinds for DenseInt8RfGemmCore: 0=plain, 1=swiglu, 2=split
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
QS_DEFINE_RF_GEMM_STORE(DenseRfPlainBf16Store,  qs_bf16, bfloat,  0)
QS_DEFINE_RF_GEMM_STORE(DenseRfPlainF16Store,   qs_f16,  half,    0)
QS_DEFINE_RF_GEMM_STORE(DenseRfPlainF32Store,   float,   float,   0)
QS_DEFINE_RF_GEMM_STORE(DenseRfSwigluBf16Store, qs_bf16, bfloat,  1)
QS_DEFINE_RF_GEMM_STORE(DenseRfSwigluF16Store,  qs_f16,  half,    1)
QS_DEFINE_RF_GEMM_STORE(DenseRfSwigluF32Store,  float,   float,   1)
QS_DEFINE_RF_GEMM_STORE(DenseRfSplitI32Store,   qs_i32,  int32_t, 2)
QS_DEFINE_RF_GEMM_STORE(DenseRfSplitF32Store,   float,   float,   2)
#else
QS_DEFINE_RF_GEMM_STORE(DenseRfPlainBf16Store,  qs_bf16, qs_bf16, 0)
QS_DEFINE_RF_GEMM_STORE(DenseRfPlainF16Store,   qs_f16,  qs_f16,  0)
QS_DEFINE_RF_GEMM_STORE(DenseRfPlainF32Store,   float,   float,   0)
QS_DEFINE_RF_GEMM_STORE(DenseRfSwigluBf16Store, qs_bf16, qs_bf16, 1)
QS_DEFINE_RF_GEMM_STORE(DenseRfSwigluF16Store,  qs_f16,  qs_f16,  1)
QS_DEFINE_RF_GEMM_STORE(DenseRfSwigluF32Store,  float,   float,   1)
QS_DEFINE_RF_GEMM_STORE(DenseRfSplitI32Store,   qs_i32,  qs_i32,  2)
QS_DEFINE_RF_GEMM_STORE(DenseRfSplitF32Store,   float,   float,   2)
#endif
#undef QS_DEFINE_RF_GEMM_STORE

// ── 2. W8A8FoldSmemCore loaders & stores ─────────────────────────────────────

template <bool WROW_V>
struct W8A8FoldSmemLoaderImpl {
    QS_STATIC_CONSTEXPR bool kWrow = WROW_V;
};

struct W8A8FoldSmemW0Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    typedef W8A8FoldSmemLoaderImpl<false> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return float(ctx.qs__op_x[0]); }
};

struct W8A8FoldSmemW1Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    typedef W8A8FoldSmemLoaderImpl<true> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return float(ctx.qs__op_x[0]); }
};

// ── 3. DenseInt8NarrowFusedCore loaders ──────────────────────────────────────

template <int kInKind> // 0=bf16, 1=f16, 2=f32
struct DenseNarrowFusedLoaderImpl {
    QS_STATIC_CONSTEXPR int kKind = kInKind;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load1(QS_CONST_REF(Bindings) b, size_t idx) {
        if constexpr (kInKind == 0) return float(reinterpret_cast<const device bfloat*>(b.qs__op_x)[idx]);
        else if constexpr (kInKind == 1) return float(reinterpret_cast<const device half*>(b.qs__op_x)[idx]);
        else return reinterpret_cast<const device float*>(b.qs__op_x)[idx];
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

} // namespace qs_hooks

namespace qs_cores {

// =============================================================================
// Core 1: DenseInt8RfGemmCore (`w8a8_gemm_body` plain/swiglu + `gemm.metal` MODE 0/1)
// =============================================================================
struct DenseInt8RfGemmCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() { return 0u; }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <int BM, int BN, int NSG, bool IS_INT8, int STORE_KIND, typename OutT, typename OpT, typename CT, typename AT, typename BT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void emit_out(
        QS_CONST_REF(Bindings) b, thread OpT& op, thread const AT&, thread const BT&, thread CT& cT,
        int ks, int m0, int n0, int rows, int cols, int m_rows, int n_cols
    ) {
        using namespace mpp::tensor_ops;
        if constexpr (STORE_KIND == 2) {
            // Split-K raw TACC slice partial store -> `qs__op_y` `[SPLIT * M, N]`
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
        } else if constexpr (STORE_KIND == 1) {
            // `src/w8a8/w8a8_epi_swiglu.metal` verbatim
            const int no = n_cols / 2;
            constexpr int CAP = (BM * BN) / (NSG * 32);
            bool over = false;
            const ulong hm = ::qs_hooks::qs_dense_i8_held_mask<CAP>(cT, over);
            device OutT* y = reinterpret_cast<device OutT*>(b.qs__op_y);
#pragma clang loop unroll(full)
            TNX_FOR_HELD_IN(hm, CAP, cT, i_, r_, c_) {
                if ((i_ & 3) != 0) continue;
                const int n = n0 + c_;
                const int m = m0 + r_;
                if (m >= m_rows || n >= n_cols) continue;
                const float xsm = float(b.qs__op_xs[m]);
                const float g0 = float(cT[i_]) * xsm * float(b.qs__op_ws[n]);
                const float u0 = float(cT[i_ + 1]) * xsm * float(b.qs__op_ws[n + 1]);
                const float g1 = float(cT[i_ + 2]) * xsm * float(b.qs__op_ws[n + 2]);
                const float u1 = float(cT[i_ + 3]) * xsm * float(b.qs__op_ws[n + 3]);
                const bool bad = over || ((hm >> i_) & 15ul) != 15ul;
                *reinterpret_cast<device metal::vec<OutT, 2>*>(y + size_t(m) * size_t(no) + size_t(n / 2)) =
                    bad ? metal::vec<OutT, 2>(OutT(TNX_NAN), OutT(TNX_NAN))
                        : metal::vec<OutT, 2>(OutT(g0 / (1.0f + metal::exp(-g0)) * u0), OutT(g1 / (1.0f + metal::exp(-g1)) * u1));
            }
        } else {
            // Plain epilogue (`w8a8_epi_plain.metal` / `gemm.metal:383-401`)
            auto dT = op.template get_destination_cooperative_tensor<AT, BT, OutT>();
            if constexpr (IS_INT8) {
                TNX_FOR_HELD(cT, i_, r_, c_) {
                    const int n = metal::min(n0 + c_, n_cols - 1);
                    const int m = metal::min(m0 + r_, m_rows - 1);
                    dT[i_] = OutT(float(cT[i_]) * float(b.qs__op_xs[m]) * float(b.qs__op_ws[n]));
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
        const int n_cols = int(p.qs__op_n_cols);
        int ks = 0, m0 = 0, n0 = 0, k_dim = 0, kl = 0;

        if constexpr (Loader::kIsW8A8Body) {
            m0 = int(QS_BLOCK_IDX_Y()) * BM;
            n0 = int(QS_BLOCK_IDX_X()) * BN;
            if (m0 >= m_rows || n0 >= n_cols) return;
            k_dim = int(p.qs__op_k_dim);
            kl = k_dim;
        } else {
            int tm = 0, tn = 0;
            if (!::qs_hooks::qs_di8_decode_tile_fc(int(QS_BLOCK_IDX_X()), m_rows, n_cols, BM, BN, ks, tm, tn)) return;
            m0 = tm * BM;
            n0 = tn * BN;
            k_dim = tnx_fc_di8_k;
            kl = k_dim / tnx_fc_di8_split;
        }

        const int rows = metal::min(BM, m_rows - m0);
        const int cols = metal::min(BN, n_cols - n0);
        device TX* x_ptr = const_cast<device TX*>(reinterpret_cast<const device TX*>(b.qs__op_x)) + size_t(m0) * size_t(k_dim) + size_t(ks) * size_t(kl);
        device TX* w_ptr = const_cast<device TX*>(reinterpret_cast<const device TX*>(b.qs__op_w)) + size_t(n0) * size_t(k_dim) + size_t(ks) * size_t(kl);
        tensor<device TX, dextents<int32_t, 2>, tensor_inline> tA(x_ptr, dextents<int32_t, 2>(kl, rows), array<int32_t, 2>({1, k_dim}));
        tensor<device TX, dextents<int32_t, 2>, tensor_inline> tB(w_ptr, dextents<int32_t, 2>(kl, cols), array<int32_t, 2>({1, k_dim}));

        if constexpr (Loader::kIsW8A8Body) {
            constexpr auto desc = matmul2d_descriptor(BM, BN, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc, execution_simdgroups<NSG>> op;
            auto a0 = tA.template slice<64, BM>(0, 0);
            auto b0 = tB.template slice<64, BN>(0, 0);
            auto cT = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), TACC>();
            TNX_FOR_HELD_V(cT, i_) cT[i_] = 0;
            for (int k0 = 0; k0 < kl; k0 += 64) {
                auto sa = tA.template slice<64, BM>(k0, 0);
                auto sb = tB.template slice<64, BN>(k0, 0);
                op.run(sa, sb, cT);
            }
            emit_out<BM, BN, NSG, IS_INT8, Store::kStoreKind, OutT>(b, op, a0, b0, cT, ks, m0, n0, rows, cols, m_rows, n_cols);
        } else if (tnx_fc_di8_mode == 0) {
            constexpr auto desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
            matmul2d<desc, execution_simdgroups<NSG>> op;
            auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), TACC>();
            op.run(tA, tB, cT);
            emit_out<BM, BN, NSG, IS_INT8, Store::kStoreKind, OutT>(b, op, tA, tB, cT, ks, m0, n0, rows, cols, m_rows, n_cols);
        } else {
            constexpr auto desc = matmul2d_descriptor(BM, BN, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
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
            emit_out<BM, BN, NSG, IS_INT8, Store::kStoreKind, OutT>(b, op, a0, b0, cT, ks, m0, n0, rows, cols, m_rows, n_cols);
        }
#else
        (void)b; (void)p;
#endif
    }
};

// =============================================================================
// Core 2: W8A8FoldSmemCore (`src/w8a8/w8a8_fold.metal`, layout S / config mode 3)
// =============================================================================
struct W8A8FoldSmemCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        typedef typename Binding::in_t::Impl Loader;
        // Ws[2 * 128 * 80] = 20,480 B; Ss[2 * 2 * 128] = 2,048 B when !WROW
        return Loader::kWrow ? (2u * 128u * 80u) : (2u * 128u * 80u + 2u * 2u * 128u * 4u);
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace mpp::tensor_ops;
        typedef typename Binding::in_t::Impl Loader;
        typedef typename Binding::store_t::Impl Store;
        typedef typename Store::OutT OutT;
        constexpr bool WROW = Loader::kWrow;
        constexpr int BM = 64, BN = 128, BK = 64, BKP = 80;

        const int m_rows = int(p.qs__op_m_rows);
        const int n_cols = int(p.qs__op_n_cols);
        const int k_dim = tnx_fc_di8_k;
        const int fb = tnx_fc_di8_fb;
        const int ks = k_dim / BK;
        const int gps = (fb < BK) ? (BK / fb) : 1; // 2 at FB=32, 1 otherwise

        const uint sgid = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = sgid * 32u + lane;
        const int n0 = int(QS_BLOCK_IDX_X()) * BN;
        const int m0 = int(QS_BLOCK_IDX_Y()) * BM;
        const int tile_rows = metal::min(BM, m_rows - m0);
        if (tile_rows <= 0 || n0 >= n_cols) return;

        threadgroup int8_t* Ws = reinterpret_cast<threadgroup int8_t*>(smem_raw);
        threadgroup float* Ss = reinterpret_cast<threadgroup float*>(smem_raw + 2u * 128u * 80u);
        float wsv0 = 0.0f, wsv1 = 0.0f;

        const int rs = 16 * int(sgid / 2u);
        const int cs = 64 * int(sgid % 2u);
        // Supports half last tile (`N % 64 == 0`, including `N % 128 == 64`):
        const bool live = (rs < tile_rows) && (n0 + cs < n_cols);
        const short qid = short(lane >> 2);
        const short fm = short((qid & 4) | ((lane >> 1) & 3));
        const short fn = short(((qid & 2) | (lane & 1)) * 4);
        const int xa = m0 + metal::min(rs + int(fm), tile_rows - 1);
        const int xb = m0 + metal::min(rs + int(fm) + 8, tile_rows - 1);
        const device int8_t* x_ptr = reinterpret_cast<const device int8_t*>(b.qs__op_x);
        const device int8_t* w_ptr = reinterpret_cast<const device int8_t*>(b.qs__op_w);
        const device int8_t* pa = x_ptr + size_t(xa) * size_t(k_dim) + fn;
        const device int8_t* pb = x_ptr + size_t(xb) * size_t(k_dim) + fn;
        const device int8_t* wsrc = w_ptr + size_t(metal::min(n0 + int(tid / 2u), n_cols - 1)) * size_t(k_dim) + (tid % 2u) * 32u;
        threadgroup int8_t* wdst = Ws + (tid / 2u) * BKP + (tid % 2u) * 32u;
        const size_t wcol = size_t(metal::min(n0 + int(metal::min(tid, uint(BN - 1))), n_cols - 1));
        uint4 wr0 = uint4(0), wr1 = uint4(0);

        auto ends_step = [&](int s) __attribute__((always_inline)) -> bool {
            return (fb <= BK) || ((((s + 1) * BK) % fb) == 0);
        };
        auto g0_step = [&](int s) __attribute__((always_inline)) -> int {
            return (fb <= BK) ? (s * gps) : (((s + 1) * BK) / fb - 1);
        };
        auto fetch_step = [&](int s) __attribute__((always_inline)) {
            const device uint4* src_ = reinterpret_cast<const device uint4*>(wsrc + s * BK);
            wr0 = src_[0];
            wr1 = src_[1];
            if constexpr (!WROW) {
                if (tid < uint(BN) && ends_step(s)) {
                    const int g0s = g0_step(s);
                    wsv0 = float(b.qs__op_ws[size_t(g0s) * size_t(n_cols) + wcol]);
                    if (gps > 1) wsv1 = float(b.qs__op_ws[size_t(g0s + 1) * size_t(n_cols) + wcol]);
                }
            }
        };
        auto stash_step = [&](int s) __attribute__((always_inline)) {
            threadgroup uint4* dst_ = reinterpret_cast<threadgroup uint4*>(wdst + (s & 1) * (BN * BKP));
            dst_[0] = wr0;
            dst_[1] = wr1;
            if constexpr (!WROW) {
                if (tid < uint(BN) && ends_step(s)) {
                    Ss[(s & 1) * gps * BN + tid] = wsv0;
                    if (gps > 1) Ss[(s & 1) * gps * BN + BN + tid] = wsv1;
                }
            }
        };

        constexpr auto mm_desc = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<mm_desc, metal::execution_simdgroup> mm;
        using b_extents = extents<int, 32, 64>;
        using b_tensor = tensor<threadgroup int8_t, b_extents, tensor_inline>;
        auto ct_a = mm.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
        auto ct_c = mm.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, b_tensor, int>();
#pragma clang loop unroll(full)
        for (short i = 0; i < 32; ++i) ct_c[i] = 0;
        float acc[32];
#pragma clang loop unroll(full)
        for (short i = 0; i < 32; ++i) acc[i] = 0.0f;

        uint a_lo0 = 0u, a_lo1 = 0u, a_hi0 = 0u, a_hi1 = 0u;
        fetch_step(0);
        stash_step(0);
        if (live) {
            a_lo0 = *reinterpret_cast<const device uint*>(pa);
            a_hi0 = *reinterpret_cast<const device uint*>(pa + 16);
            a_lo1 = *reinterpret_cast<const device uint*>(pb);
            a_hi1 = *reinterpret_cast<const device uint*>(pb + 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int kb = 0; kb < ks; ++kb) {
            const bool more = (kb + 1 < ks);
            if (more) fetch_step(kb + 1);
            if (live) {
                threadgroup int8_t* wt = Ws + (kb & 1) * (BN * BKP) + cs * BKP;
#pragma clang loop unroll(full)
                for (short st = 0; st < 2; ++st) {
                    const int k = kb * BK + 32 * int(st);
                    const int kn = (k + 32 < k_dim) ? (k + 32) : k;
                    const uint n_lo0 = *reinterpret_cast<const device uint*>(pa + kn);
                    const uint n_lo1 = *reinterpret_cast<const device uint*>(pb + kn);
                    const uint n_hi0 = *reinterpret_cast<const device uint*>(pa + kn + 16);
                    const uint n_hi1 = *reinterpret_cast<const device uint*>(pb + kn + 16);
                    const char4 lo0 = as_type<char4>(a_lo0), hi0 = as_type<char4>(a_hi0);
                    const char4 lo1 = as_type<char4>(a_lo1), hi1 = as_type<char4>(a_hi1);
#pragma clang loop unroll(full)
                    for (short c = 0; c < 4; ++c) {
                        ct_a[c] = lo0[c]; ct_a[8 + c] = hi0[c];
                        ct_a[4 + c] = lo1[c]; ct_a[12 + c] = hi1[c];
                    }
                    b_tensor tB(wt + 32 * int(st), b_extents(), array<int, 2>{1, BKP});
                    mm.run(ct_a, tB, ct_c);
                    a_lo0 = n_lo0; a_lo1 = n_lo1; a_hi0 = n_hi0; a_hi1 = n_hi1;
                    if (((k + 32) % fb) == 0) {
                        const int gi = (k + 32) / fb - 1;
                        const size_t ga = size_t(gi) * size_t(m_rows);
                        const float xg0 = float(b.qs__op_xs[ga + size_t(xa)]);
                        const float xg1 = float(b.qs__op_xs[ga + size_t(xb)]);
                        const threadgroup float* sw = WROW ? nullptr : (Ss + (kb & 1) * gps * BN + ((fb < BK) ? int(st) : 0) * BN + cs);
#pragma clang loop unroll(full)
                        for (short n = 0; n < 4; ++n) {
                            const float4 w4 = WROW ? float4(1.0f) : *reinterpret_cast<const threadgroup float4*>(sw + 16 * n + fn);
#pragma clang loop unroll(full)
                            for (short e = 0; e < 8; ++e) {
                                const float xg = (e < 4) ? xg0 : xg1;
                                const float s = WROW ? xg : (xg * w4[e & 3]);
                                acc[8 * n + e] = metal::fma(float(ct_c[8 * n + e]), s, acc[8 * n + e]);
                                ct_c[8 * n + e] = 0;
                            }
                        }
                    }
                }
            }
            if (more) stash_step(kb + 1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (live) {
            device OutT* y = reinterpret_cast<device OutT*>(b.qs__op_y);
#pragma clang loop unroll(full)
            for (short n = 0; n < 4; ++n) {
#pragma clang loop unroll(full)
                for (short r = 0; r < 2; ++r) {
                    const int lr = rs + int(fm) + 8 * int(r);
                    if (lr < tile_rows) {
                        const int col = n0 + cs + 16 * int(n) + int(fn);
                        metal::vec<OutT, 4> v;
#pragma clang loop unroll(full)
                        for (short c = 0; c < 4; ++c) {
                            if constexpr (!WROW) {
                                v[c] = OutT(acc[8 * n + 4 * r + c]);
                            } else {
                                v[c] = OutT(acc[8 * n + 4 * r + c] * float(b.qs__op_ws[col + c]));
                            }
                        }
                        *reinterpret_cast<device metal::vec<OutT, 4>*>(y + size_t(m0 + lr) * size_t(n_cols) + size_t(col)) = v;
                    }
                }
            }
        }
#else
        (void)b; (void)p; (void)smem_raw;
#endif
    }
};

// =============================================================================
// Core 3: DenseInt8NarrowFusedCore (`hint8_decode_narrow.metal` NARROW_OP 3, M=1..16)
// =============================================================================
struct DenseInt8NarrowFusedCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        // NSG=4, MAX_M=16, SG_STRIDE=272: TG_XQ=17408 B, TG_XS=256 B -> P1=17664 B > P2=12288 B
        return 17664u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace mpp::tensor_ops;
        typedef typename Binding::in_t::Impl Loader;
        typedef typename Binding::store_t::Impl Store;
        typedef typename Store::OutT OutT;
        typedef ::qs_hooks::QuantFwht256FixedKHook<256u> Fwht256;

        constexpr int NSG = 4;
        constexpr int MAX_M = 16;
        constexpr int SG_STRIDE = 272;
        constexpr int TG_XQ_BYTES = NSG * MAX_M * SG_STRIDE; // 17,408 B
        constexpr float FLOOR_S = 1e-20f;

        const int m_rows = int(p.qs__op_m_rows);
        const int n_cols = int(p.qs__op_n_cols);
        const int k_dim = int(p.qs__op_k_dim);
        const int n0 = int(QS_BLOCK_IDX_X()) * 64;
        if (m_rows <= 0 || n0 >= n_cols) return;

        const uint sg = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const short qid = short(lane >> 2);
        const short fm = short((qid & 4) | ((lane >> 1) & 3));
        const short fn = short(((qid & 2) | (lane & 1)) * 4);

        threadgroup int8_t* sg_xq_base = reinterpret_cast<threadgroup int8_t*>(smem_raw) + size_t(sg) * size_t(MAX_M) * size_t(SG_STRIDE);
        threadgroup float* sg_xs_base = reinterpret_cast<threadgroup float*>(smem_raw + TG_XQ_BYTES) + size_t(sg) * size_t(MAX_M);

        const int xr0 = int(fm);
        const int xr1 = xr0 + 8;
        const bool live0 = xr0 < m_rows;
        const bool live1 = xr1 < m_rows;
        const threadgroup int8_t* pa = sg_xq_base + size_t(live0 ? xr0 : 0) * size_t(SG_STRIDE) + fn;
        const threadgroup int8_t* pb = sg_xq_base + size_t(live1 ? xr1 : 0) * size_t(SG_STRIDE) + fn;

        constexpr auto mm_desc = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<mm_desc, metal::execution_simdgroup> mm;
        using b_extents = extents<int, 32, 64>;
        using b_tensor = tensor<device int8_t, b_extents, tensor_inline>;
        auto ct_a = mm.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
        auto ct_c = mm.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ct_a)>, b_tensor, int>();

        bool over = false;
        const ulong hm = ::qs_hooks::qs_dense_i8_held_mask<32>(ct_c, over);
        const bool all_held = (hm == TNX_FULL_MASK(32));
#pragma clang loop unroll(full)
        TNX_FOR_HELD_IN_V(hm, 32, idx_) ct_c[idx_] = 0;

        const int nb = k_dim / 256;
        const int per = (nb + NSG - 1) / NSG;
        const int g0 = int(sg) * per;
        const int g1 = metal::min(nb, g0 + per);
        ::qs_hooks::qs_dense_i8_acc<32> acc;
        ::qs_hooks::qs_dense_i8_acc_zero<32>(acc);

        device int8_t* wq = const_cast<device int8_t*>(reinterpret_cast<const device int8_t*>(b.qs__op_wq));

        for (int g = g0; g < g1; ++g) {
            const uint k0 = uint(g * 256) + lane * 8u;
            const uint mask8 = tnx_sign_mask8(size_t(k0));
            for (int m = 0; m < m_rows; ++m) {
                const size_t base = size_t(m) * size_t(k_dim) + size_t(k0);
                float v0 = Loader::load1(b, base + 0u);
                float v1 = Loader::load1(b, base + 1u);
                float v2 = Loader::load1(b, base + 2u);
                float v3 = Loader::load1(b, base + 3u);
                float v4 = Loader::load1(b, base + 4u);
                float v5 = Loader::load1(b, base + 5u);
                float v6 = Loader::load1(b, base + 6u);
                float v7 = Loader::load1(b, base + 7u);
                Fwht256::apply_sign_mask8(mask8, v0, v1, v2, v3, v4, v5, v6, v7);
                Fwht256::fwht256_scaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);

                float t = 0.0f;
                t = metal::max(t, metal::abs(v0)); t = metal::max(t, metal::abs(v1));
                t = metal::max(t, metal::abs(v2)); t = metal::max(t, metal::abs(v3));
                t = metal::max(t, metal::abs(v4)); t = metal::max(t, metal::abs(v5));
                t = metal::max(t, metal::abs(v6)); t = metal::max(t, metal::abs(v7));
                const float a = metal::simd_max(t);
                const float sv = metal::max(metal::precise::divide(a, 127.0f), FLOOR_S);
                const float inv = metal::precise::divide(1.0f, sv);
                if (lane == 0u) sg_xs_base[m] = sv;

                const char4 q0(
                    char(metal::clamp(metal::rint(v0 * inv), -127.0f, 127.0f)),
                    char(metal::clamp(metal::rint(v1 * inv), -127.0f, 127.0f)),
                    char(metal::clamp(metal::rint(v2 * inv), -127.0f, 127.0f)),
                    char(metal::clamp(metal::rint(v3 * inv), -127.0f, 127.0f))
                );
                const char4 q1(
                    char(metal::clamp(metal::rint(v4 * inv), -127.0f, 127.0f)),
                    char(metal::clamp(metal::rint(v5 * inv), -127.0f, 127.0f)),
                    char(metal::clamp(metal::rint(v6 * inv), -127.0f, 127.0f)),
                    char(metal::clamp(metal::rint(v7 * inv), -127.0f, 127.0f))
                );
                *reinterpret_cast<threadgroup uint2*>(sg_xq_base + size_t(m) * size_t(SG_STRIDE) + size_t(lane) * 8u) =
                    uint2(as_type<uint>(q0), as_type<uint>(q1));
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
            for (int st = 0; st < 8; ++st) {
                const int k_loc = st * 32;
                const int k = g * 256 + k_loc;
                const uint a_lo0 = live0 ? *reinterpret_cast<const threadgroup uint*>(pa + k_loc) : 0u;
                const uint a_hi0 = live0 ? *reinterpret_cast<const threadgroup uint*>(pa + k_loc + 16) : 0u;
                const uint a_lo1 = live1 ? *reinterpret_cast<const threadgroup uint*>(pb + k_loc) : 0u;
                const uint a_hi1 = live1 ? *reinterpret_cast<const threadgroup uint*>(pb + k_loc + 16) : 0u;
                const char4 c_lo0 = as_type<char4>(a_lo0), c_hi0 = as_type<char4>(a_hi0);
                const char4 c_lo1 = as_type<char4>(a_lo1), c_hi1 = as_type<char4>(a_hi1);
#pragma clang loop unroll(full)
                for (short c = 0; c < 4; ++c) {
                    ct_a[c] = c_lo0[c]; ct_a[4 + c] = c_lo1[c];
                    ct_a[8 + c] = c_hi0[c]; ct_a[12 + c] = c_hi1[c];
                }
                b_tensor tB(wq + size_t(n0) * size_t(k_dim) + k, b_extents(), array<int, 2>{1, k_dim});
                mm.run(ct_a, tB, ct_c);
            }

            if (all_held) {
#pragma clang loop unroll(full)
                TNX_FOR_ALL_IN(32, ct_c, idx_, row_, col_) {
                    (void)col_;
                    const float xsv = (row_ < m_rows) ? sg_xs_base[row_] : 0.0f;
                    acc[idx_] = metal::fma(float(ct_c[idx_]), xsv, acc[idx_]);
                    ct_c[idx_] = 0;
                }
            } else {
#pragma clang loop unroll(full)
                TNX_FOR_HELD_IN(hm, 32, ct_c, idx_, row_, col_) {
                    (void)col_;
                    const float xsv = (row_ < m_rows) ? sg_xs_base[row_] : 0.0f;
                    acc[idx_] = metal::fma(float(ct_c[idx_]), xsv, acc[idx_]);
                    ct_c[idx_] = 0;
                }
            }
            metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* red = reinterpret_cast<threadgroup float*>(smem_raw);
        if (sg > 0u) {
#pragma clang loop unroll(full)
            TNX_FOR_HELD_IN_V(hm, 32, idx_) red[size_t(sg - 1u) * 1024u + size_t(idx_) * 32u + lane] = acc[idx_];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg != 0u) return;
#pragma clang loop unroll(full)
        for (int s = 1; s < NSG; ++s) {
#pragma clang loop unroll(full)
            TNX_FOR_HELD_IN_V(hm, 32, idx_) acc[idx_] += red[size_t(s - 1) * 1024u + size_t(idx_) * 32u + lane];
        }

        device OutT* y = reinterpret_cast<device OutT*>(b.qs__op_y);
        if (over) {
            TNX_FOR_HELD(ct_c, idx_, row_, col_) {
                if (row_ < m_rows && n0 + col_ < n_cols) y[size_t(row_) * size_t(n_cols) + size_t(n0 + col_)] = OutT(TNX_NAN);
            }
        } else if (all_held) {
#pragma clang loop unroll(full)
            TNX_FOR_ALL_IN(32, ct_c, idx_, row_, col_) {
                if (row_ < m_rows && n0 + col_ < n_cols) y[size_t(row_) * size_t(n_cols) + size_t(n0 + col_)] = OutT(acc[idx_] * float(b.qs__op_ws[n0 + col_]));
            }
        } else {
#pragma clang loop unroll(full)
            TNX_FOR_HELD_IN(hm, 32, ct_c, idx_, row_, col_) {
                if (row_ < m_rows && n0 + col_ < n_cols) y[size_t(row_) * size_t(n_cols) + size_t(n0 + col_)] = OutT(acc[idx_] * float(b.qs__op_ws[n0 + col_]));
            }
        }
#else
        (void)b; (void)p; (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // QS_DENSE_INT8_PKG_E_CORE_QKH_HPP
