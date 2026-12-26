// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Batched BF16 NAX GEMM Core (`BmmBf16Core`).
//
// Computes `y[b] = x[b] @ w[b]^T` (`.nk`, `kWkn = false`) or `y[b] = x[b] @ w[b]`
// (`.kn`, `kWkn = true`) across up to 1,024 independent batches (`grid.z = B`) over
// arbitrary strided views (64-bit batch stride, 32-bit inner strides), writing contiguous
// `[B, M, N]` (`.bmn`) or `[M, B * N]` (`.mbn`) in `bfloat`, `half`, or `float`.
//
// Zero-overhead KGDAG decomposition:
//   - `in` slot (`Loader`): compile-time schedule + weight-layout trait struct
//     (`kMode`, `kBM`, `kBN`, `kNSG`, `kBK`, `kWkn`).
//   - `store` slot (`Store`): output element type trait struct (`out_t`: `bfloat`/`half`/`float`).
//   - Model-fixed dimensions, input/weight strides, output layout stride, and swizzle config
//     are bound via fail-closed Metal `[[function_constant]]`s; runtime `Params` carries only
//     per-call `(m_dim, x_sb_lo, x_sb_hi)`.
//
// Bit-identical to TurboNAX v1 `src/batched/bmm.metal` across all configs, layouts, and dtypes.
// Zero threadgroup memory, zero private stack allocas, zero barriers.

#ifndef QS_BMM_BF16_CORE_QKH_HPP
#define QS_BMM_BF16_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
constant int  tnx_fc_bmm_n        [[function_constant(0)]];
constant int  tnx_fc_bmm_k        [[function_constant(1)]];
constant int  tnx_fc_bmm_x_sm     [[function_constant(2)]];
constant int  tnx_fc_bmm_x_sk     [[function_constant(3)]];
constant uint tnx_fc_bmm_w_sb_lo  [[function_constant(4)]];
constant uint tnx_fc_bmm_w_sb_hi  [[function_constant(5)]];
constant int  tnx_fc_bmm_w_s1     [[function_constant(6)]];
constant int  tnx_fc_bmm_w_s2     [[function_constant(7)]];
constant int  tnx_fc_bmm_y_sr     [[function_constant(8)]];
constant uint tnx_fc_bmm_swz      [[function_constant(9)]];
constant bool tnx_fc_bmm_order_2d [[function_constant(10)]];
constant bool tnx_fc_bmm_out_mbn  [[function_constant(11)]];
#endif

namespace qs_hooks {

#define QS_DEFINE_BMM_TILE_LOADER(Name, Mode, Bm, Bn, Nsg, Bk, Wkn) \
    struct Name { \
        QS_STATIC_CONSTEXPR int kMode = Mode; \
        QS_STATIC_CONSTEXPR int kBM = Bm; \
        QS_STATIC_CONSTEXPR int kBN = Bn; \
        QS_STATIC_CONSTEXPR int kNSG = Nsg; \
        QS_STATIC_CONSTEXPR int kBK = Bk; \
        QS_STATIC_CONSTEXPR bool kWkn = Wkn; \
        template <typename CtxT> \
        static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { \
            (void)ctx; \
            return 0.0f; \
        } \
    }

// Served tile schedules (from `tune.bmm_rows` + explicit k-loop Mode 1):
//   - Mode 0: dynamic-K NAX matmul2d
//   - Mode 1: explicit BK=64 k-loop multiply_accumulate
QS_DEFINE_BMM_TILE_LOADER(BmmM0_128x128_Sg16_Nk, 0, 128, 128, 16, 64, false);
QS_DEFINE_BMM_TILE_LOADER(BmmM0_128x128_Sg16_Kn, 0, 128, 128, 16, 64, true);
QS_DEFINE_BMM_TILE_LOADER(BmmM0_256x128_Sg16_Nk, 0, 256, 128, 16, 64, false);
QS_DEFINE_BMM_TILE_LOADER(BmmM0_256x128_Sg16_Kn, 0, 256, 128, 16, 64, true);
QS_DEFINE_BMM_TILE_LOADER(BmmM0_64x128_Sg4_Nk,   0, 64,  128, 4,  64, false);
QS_DEFINE_BMM_TILE_LOADER(BmmM0_64x128_Sg4_Kn,   0, 64,  128, 4,  64, true);
QS_DEFINE_BMM_TILE_LOADER(BmmM0_128x128_Sg8_Nk,  0, 128, 128, 8,  64, false);
QS_DEFINE_BMM_TILE_LOADER(BmmM0_128x128_Sg8_Kn,  0, 128, 128, 8,  64, true);
QS_DEFINE_BMM_TILE_LOADER(BmmM1_64x128_Sg4_Nk,   1, 64,  128, 4,  64, false);
QS_DEFINE_BMM_TILE_LOADER(BmmM1_64x128_Sg4_Kn,   1, 64,  128, 4,  64, true);

#undef QS_DEFINE_BMM_TILE_LOADER

struct BmmStoreBf16 {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    using out_t = bfloat;
#endif
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }
};

struct BmmStoreF16 {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    using out_t = half;
#endif
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }
};

struct BmmStoreF32 {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    using out_t = float;
#endif
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct BmmBf16Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace mpp::tensor_ops;
        using Loader = typename Binding::in_t;
        using Store = typename Binding::store_t;
        using T = typename Store::out_t;

        constexpr int MODE = Loader::kMode;
        constexpr int BM = Loader::kBM;
        constexpr int BN = Loader::kBN;
        constexpr int NSG = Loader::kNSG;
        constexpr int BK = Loader::kBK;
        constexpr bool WKN = Loader::kWkn;
        constexpr bool TRANS_R = !WKN;

        const int M = int(p.qs__op_m_dim);
        const int N = tnx_fc_bmm_n;
        const int K = tnx_fc_bmm_k;

        const size_t xsb = (size_t(p.qs__op_x_sb_hi) << 32) | size_t(p.qs__op_x_sb_lo);
        const int xsm = tnx_fc_bmm_x_sm;
        const int xsk = tnx_fc_bmm_x_sk;
        const size_t wsb = (size_t(tnx_fc_bmm_w_sb_hi) << 32) | size_t(tnx_fc_bmm_w_sb_lo);
        const int ws1 = tnx_fc_bmm_w_s1;
        const int ws2 = tnx_fc_bmm_w_s2;
        const int ysr = tnx_fc_bmm_y_sr;

        const int TN = (N + BN - 1) / BN;
        const int TM = (M + BM - 1) / BM;
        const int swz_cap = 1 << int(tnx_fc_bmm_swz);
        const int GRP = metal::min(swz_cap, TM);
        const int t = int(QS_BLOCK_IDX_X());

        int tm, tn;
        if (tnx_fc_bmm_order_2d) {
            const int GC = swz_cap < TN ? swz_cap : TN;
            const int BC = (TN + GC - 1) / GC;
            const int blk = t / (GRP * GC);
            const int w_ = t % (GRP * GC);
            tm = (blk / BC) * GRP + w_ % GRP;
            tn = (blk % BC) * GC + w_ / GRP;
        } else {
            const int gi = t / (GRP * TN);
            const int rr = t % (GRP * TN);
            tm = gi * GRP + rr % GRP;
            tn = rr / GRP;
        }
        if (tm >= TM || tn >= TN) return;

        const int batch = int(QS_BLOCK_IDX_Z());
        const int m0 = tm * BM;
        const int n0 = tn * BN;
        const int rows = metal::min(BM, M - m0);
        const int cols = metal::min(BN, N - n0);

        const device bfloat* x_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_x_in);
        const device bfloat* w_ptr = reinterpret_cast<const device bfloat*>(b.qs__op_w_in);
        device T* y_ptr = reinterpret_cast<device T*>(b.qs__op_y_out);

        metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tA(
            const_cast<device bfloat*>(x_ptr) + size_t(batch) * xsb + size_t(m0) * size_t(xsm),
            metal::dextents<int32_t, 2>(K, rows),
            metal::array<int32_t, 2>({xsk, xsm}));

        const size_t w_off = WKN
            ? (size_t(batch) * wsb + size_t(n0) * size_t(ws2))
            : (size_t(batch) * wsb + size_t(n0) * size_t(ws1));
        metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tB(
            const_cast<device bfloat*>(w_ptr) + w_off,
            WKN ? metal::dextents<int32_t, 2>(cols, K) : metal::dextents<int32_t, 2>(K, cols),
            metal::array<int32_t, 2>({ws2, ws1}));

        const size_t base = tnx_fc_bmm_out_mbn
            ? (size_t(m0) * size_t(ysr) + size_t(batch) * size_t(N) + size_t(n0))
            : ((size_t(batch) * size_t(M) + size_t(m0)) * size_t(N) + size_t(n0));

        if constexpr (MODE == 0) {
            constexpr auto desc = matmul2d_descriptor(
                BM, BN, static_cast<int>(dynamic_extent), false, TRANS_R, false,
                matmul2d_descriptor::mode::multiply);
            matmul2d<desc, metal::execution_simdgroups<NSG>> op;
            auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
            op.run(tA, tB, cT);
            auto dT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), T>();
            TNX_FOR_HELD_V(cT, i) dT[i] = T(cT[i]);
            if (rows == BM && cols == BN) {
                metal::tensor<device T, metal::dextents<int32_t, 2>, metal::tensor_inline> tC(
                    y_ptr + base,
                    metal::dextents<int32_t, 2>(BN, BM),
                    metal::array<int32_t, 2>({1, ysr}));
                dT.store(tC);
            } else {
                TNX_FOR_HELD(dT, i, m, n) {
                    if (m < rows && n < cols) y_ptr[base + size_t(m) * size_t(ysr) + size_t(n)] = dT[i];
                }
            }
        } else {
            constexpr auto desc = matmul2d_descriptor(
                BM, BN, BK, false, TRANS_R, false,
                matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<desc, metal::execution_simdgroups<NSG>> op;
            constexpr int B_DIM0 = WKN ? BN : BK;
            constexpr int B_DIM1 = WKN ? BK : BN;
            auto a0 = tA.template slice<BK, BM>(0, 0);
            auto b0 = tB.template slice<B_DIM0, B_DIM1>(0, 0);
            auto cT = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
            TNX_FOR_HELD_V(cT, i) cT[i] = 0.0f;
            for (int kb = 0; kb < K / BK; ++kb) {
                auto sa = tA.template slice<BK, BM>(kb * BK, 0);
                auto sb = tB.template slice<B_DIM0, B_DIM1>(WKN ? 0 : kb * BK, WKN ? kb * BK : 0);
                op.run(sa, sb, cT);
            }
            auto dT = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), T>();
            TNX_FOR_HELD_V(cT, i) dT[i] = T(cT[i]);
            if (rows == BM && cols == BN) {
                metal::tensor<device T, metal::dextents<int32_t, 2>, metal::tensor_inline> tC(
                    y_ptr + base,
                    metal::dextents<int32_t, 2>(BN, BM),
                    metal::array<int32_t, 2>({1, ysr}));
                dT.store(tC);
            } else {
                TNX_FOR_HELD(dT, i, m, n) {
                    if (m < rows && n < cols) y_ptr[base + size_t(m) * size_t(ysr) + size_t(n)] = dT[i];
                }
            }
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_BMM_BF16_CORE_QKH_HPP
