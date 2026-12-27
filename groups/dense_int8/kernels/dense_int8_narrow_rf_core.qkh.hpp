// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Narrow Row-Factor (RF) Int8 NAX GEMM Core (`DenseInt8NarrowRfCore`,
// `groups/dense_int8/`).
//
// Exact 0-ULP equivalence with `src/w8a8/hint8_nax_narrow.metal` (`NARROW_OP in {1, 3}`,
// `IS_BLOCK == 0`, `BM in {16, 32, 64}`, `BN in {32, 64, 128}`, `NSG in {2, 4}`):
//   - Serves Inkling 2 Mini's small-M RF trunk, LM-head, and DFlash2 narrow routes
//     (`M = 1..64`, `K % 256 == 0`, `xs [M]`, `ws [N]`), both single-input (`NARROW_OP == 1`)
//     and 3-input QKV (`NARROW_OP == 3`, `n0 < n0_end` / `n0 < n1_end` / else).
//   - `BM == 16`: `execution_simdgroup` `matmul2d(16, BN, 32, multiply_accumulate)` splitting K
//     across `NSG` simdgroups with `(NSG - 1) * 16 * BN * 4` bytes of `int32_t` TG SRAM reduction.
//   - `BM == 32 | 64`: `execution_simdgroups<NSG>` `matmul2d(BM, BN, dynamic_extent, multiply)`
//     with `0` TG SRAM and full-tile cooperative-tensor store (`dT.store(dS)`).
//   - Zero private stack allocas, zero `min`/`max` calls (outside-loop integer clamp only),
//     safe math with FMA contraction, and zero edits to any pre-existing `.qkh.hpp` file.

#ifndef QS_DENSE_INT8_NARROW_RF_CORE_QKH_HPP
#define QS_DENSE_INT8_NARROW_RF_CORE_QKH_HPP

#include "dense_int8/dense_int8_hooks.qkh.hpp"

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

namespace qs_hooks {

template <int BM_V, int BN_V, int NSG_V, bool MULTI3_V>
struct DenseNarrowRfLoaderImpl {
    QS_STATIC_CONSTEXPR int kBm = BM_V;
    QS_STATIC_CONSTEXPR int kBn = BN_V;
    QS_STATIC_CONSTEXPR int kNsg = NSG_V;
    QS_STATIC_CONSTEXPR bool kMulti3 = MULTI3_V;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE int select_seg(QS_CONST_REF(Bindings) b, QS_PARAM_REF(Params) p, int n0) {
        (void)b;
        if constexpr (MULTI3_V) {
            const int n0_end = int(p.qs__op_n0_end);
            const int n1_end = int(p.qs__op_n1_end);
            return (n0 < n0_end) ? 0 : ((n0 < n1_end) ? 1 : 2);
        } else {
            (void)p;
            (void)n0;
            return 0;
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* xq_ptr(QS_CONST_REF(Bindings) b, int seg) {
        if constexpr (MULTI3_V) {
            return (seg == 0) ? b.qs__op_xq0 : ((seg == 1) ? b.qs__op_xq1 : b.qs__op_xq2);
        } else {
            (void)seg;
            return b.qs__op_xq;
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int8_t* wq_ptr(QS_CONST_REF(Bindings) b) {
        return const_cast<device int8_t*>(b.qs__op_wq);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float read_xs(QS_CONST_REF(Bindings) b, int seg, int row) {
        if constexpr (MULTI3_V) {
            return (seg == 0) ? float(b.qs__op_xs0[row])
                              : ((seg == 1) ? float(b.qs__op_xs1[row]) : float(b.qs__op_xs2[row]));
        } else {
            (void)seg;
            return float(b.qs__op_xs[row]);
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float read_ws(QS_CONST_REF(Bindings) b, int col) {
        return float(b.qs__op_ws[col]);
    }
#endif
};

#define QS_DEFINE_NARROW_RF_LOADER(NAME, BM_V, BN_V, NSG_V, MULTI3_V) \
struct NAME { \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true; \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false; \
    typedef DenseNarrowRfLoaderImpl<BM_V, BN_V, NSG_V, MULTI3_V> Impl; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { \
        if constexpr (MULTI3_V) return float(ctx.qs__op_xq0[0]); \
        else return float(ctx.qs__op_xq[0]); \
    } \
};

// Primary served Inkling 2 BN=64 NSG=4 loaders (M=1..16, 17..32, 33..64)
QS_DEFINE_NARROW_RF_LOADER(DenseNarrowRf16x64Sg4Loader,    16,  64, 4, false)
QS_DEFINE_NARROW_RF_LOADER(DenseNarrowRf32x64Sg4Loader,    32,  64, 4, false)
QS_DEFINE_NARROW_RF_LOADER(DenseNarrowRf64x64Sg4Loader,    64,  64, 4, false)
// DFlash2 batched RF narrow loaders (BN=32 NSG=2, BN=128 NSG=2 / BM=64 NSG=4)
QS_DEFINE_NARROW_RF_LOADER(DenseNarrowRf16x32Sg2Loader,    16,  32, 2, false)
QS_DEFINE_NARROW_RF_LOADER(DenseNarrowRf32x32Sg2Loader,    32,  32, 2, false)
QS_DEFINE_NARROW_RF_LOADER(DenseNarrowRf64x32Sg2Loader,    64,  32, 2, false)
QS_DEFINE_NARROW_RF_LOADER(DenseNarrowRf16x128Sg2Loader,   16, 128, 2, false)
QS_DEFINE_NARROW_RF_LOADER(DenseNarrowRf32x128Sg2Loader,   32, 128, 2, false)
QS_DEFINE_NARROW_RF_LOADER(DenseNarrowRf64x128Sg4Loader,   64, 128, 4, false)
// Multi-3 combined QKV RF narrow loaders (BN=64 NSG=4)
QS_DEFINE_NARROW_RF_LOADER(DenseNarrowRfM3_16x64Sg4Loader, 16,  64, 4, true)
QS_DEFINE_NARROW_RF_LOADER(DenseNarrowRfM3_32x64Sg4Loader, 32,  64, 4, true)
QS_DEFINE_NARROW_RF_LOADER(DenseNarrowRfM3_64x64Sg4Loader, 64,  64, 4, true)
#undef QS_DEFINE_NARROW_RF_LOADER

template <typename OutMtlT>
struct DenseNarrowRfStoreImpl {
    typedef OutMtlT OutT;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device OutMtlT* y_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device OutMtlT*>(b.qs__op_y);
    }
#endif
};

#define QS_DEFINE_NARROW_RF_STORE(NAME, HOST_T, MTL_T) \
struct NAME { \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true; \
    typedef DenseNarrowRfStoreImpl<MTL_T> Impl; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE HOST_T apply(float v, QS_CONST_REF(CtxT) ctx) { \
        (void)v; \
        return ctx.qs__op_y[0]; \
    } \
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
QS_DEFINE_NARROW_RF_STORE(DenseNarrowRfBf16Store, qs_bf16, bfloat)
QS_DEFINE_NARROW_RF_STORE(DenseNarrowRfF16Store,  qs_f16,  half)
QS_DEFINE_NARROW_RF_STORE(DenseNarrowRfF32Store,  float,   float)
#else
QS_DEFINE_NARROW_RF_STORE(DenseNarrowRfBf16Store, qs_bf16, qs_bf16)
QS_DEFINE_NARROW_RF_STORE(DenseNarrowRfF16Store,  qs_f16,  qs_f16)
QS_DEFINE_NARROW_RF_STORE(DenseNarrowRfF32Store,  float,   float)
#endif
#undef QS_DEFINE_NARROW_RF_STORE

} // namespace qs_hooks

namespace qs_cores {

struct DenseInt8NarrowRfCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        typedef typename Binding::in_t::Impl Loader;
        return (Loader::kBm == 16)
            ? (qs_u32(Loader::kNsg - 1) * qs_u32(16 * Loader::kBn) * 4u)
            : 0u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
        run_impl<Binding>(b, p, static_cast<QS_SHARED_PTR(qs_u8)>(nullptr) QS_METAL_MIN_PASS_ATTRS);
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
        run_impl<Binding>(b, p, smem_raw QS_METAL_MIN_PASS_ATTRS);
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_impl(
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

        constexpr int BM = Loader::kBm;
        constexpr int BN = Loader::kBn;
        constexpr int NSG = Loader::kNsg;
        static_assert(NSG == 2 || NSG == 4, "NSG must be 2 or 4");
        static_assert(BM == 16 || BM == 32 || BM == 64, "BM must be 16, 32, or 64");
        static_assert(BN == 32 || BN == 64 || BN == 128, "BN must be 32, 64, or 128");
        static_assert(BM > 16 || BN != 128 || NSG <= 2, "BM=16 BN=128 requires NSG <= 2");
        static_assert(BM == 16 || (BM * BN) <= (NSG * 32 * 64), "CAP <= 64");

        const int m_rows = int(p.qs__op_m_rows);
        const int n_cols = int(p.qs__op_n_cols);
        const int k_dim = int(p.qs__op_k_dim);

        const int tm_tot = (m_rows + BM - 1) / BM;
        const int tg_id = int(QS_BLOCK_IDX_X());
        const int tm = tg_id % tm_tot;
        const int tn = tg_id / tm_tot;
        const int m0 = tm * BM;
        const int n0 = tn * BN;
        if (m0 >= m_rows || n0 >= n_cols) return;

        const int xs_seg = Loader::select_seg(b, p, n0);
        const device int8_t* xq = Loader::xq_ptr(b, xs_seg);
        device int8_t* wq = Loader::wq_ptr(b);
        device OutT* y = Store::y_ptr(b);

        if constexpr (BM > 16) {
            (void)smem_raw;
            constexpr int CAP = (BM * BN) / (NSG * 32);

            const int rem_m = m_rows - m0;
            const int rem_n = n_cols - n0;
            const int rows = (rem_m < BM) ? rem_m : BM;
            const int cols = (rem_n < BN) ? rem_n : BN;

            tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
                const_cast<device int8_t*>(xq) + size_t(m0) * size_t(k_dim),
                dextents<int32_t, 2>(k_dim, rows),
                array<int32_t, 2>({1, k_dim}));
            tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
                wq + size_t(n0) * size_t(k_dim),
                dextents<int32_t, 2>(k_dim, cols),
                array<int32_t, 2>({1, k_dim}));

            constexpr auto mm_desc = matmul2d_descriptor(
                BM, BN, int(dynamic_extent), false, true, false,
                matmul2d_descriptor::mode::multiply);
            matmul2d<mm_desc, execution_simdgroups<NSG>> mm;
            auto ct_c = mm.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();

            bool over = false;
            const ulong hm = ::qs_hooks::qs_dense_i8_held_mask<CAP>(ct_c, over);
            const bool all_held = (hm == TNX_FULL_MASK(CAP));

            mm.run(tA, tB, ct_c);

            if (rows == BM && cols == BN) {
                auto dT = mm.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), OutT>();
                if (all_held) {
#pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(CAP, ct_c, idx_, row_, col_) {
                        dT[idx_] = OutT((float(ct_c[idx_]) * Loader::read_xs(b, xs_seg, m0 + row_)) * Loader::read_ws(b, n0 + col_));
                    }
                } else {
#pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
                        dT[idx_] = OutT((float(ct_c[idx_]) * Loader::read_xs(b, xs_seg, m0 + row_)) * Loader::read_ws(b, n0 + col_));
                    }
                }
                if (over) TNX_FOR_HELD_V(dT, idx_) dT[idx_] = OutT(TNX_NAN);
                tensor<device OutT, dextents<int, 2>, tensor_inline> D(
                    y + size_t(m0) * size_t(n_cols) + size_t(n0),
                    dextents<int, 2>(n_cols - n0, m_rows - m0),
                    array<int, 2>({1, n_cols}));
                auto dS = D.template slice<BN, BM>(0, 0);
                dT.store(dS);
            } else if (over) {
                TNX_FOR_HELD(ct_c, idx_, row_, col_) {
                    if (m0 + row_ < m_rows && n0 + col_ < n_cols) {
                        y[size_t(m0 + row_) * size_t(n_cols) + size_t(n0 + col_)] = OutT(TNX_NAN);
                    }
                }
            } else if (all_held) {
#pragma clang loop unroll(full)
                TNX_FOR_ALL_IN(CAP, ct_c, idx_, row_, col_) {
                    if (m0 + row_ < m_rows && n0 + col_ < n_cols) {
                        const float val = (float(ct_c[idx_]) * Loader::read_xs(b, xs_seg, m0 + row_)) * Loader::read_ws(b, n0 + col_);
                        y[size_t(m0 + row_) * size_t(n_cols) + size_t(n0 + col_)] = OutT(val);
                    }
                }
            } else {
#pragma clang loop unroll(full)
                TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
                    if (m0 + row_ < m_rows && n0 + col_ < n_cols) {
                        const float val = (float(ct_c[idx_]) * Loader::read_xs(b, xs_seg, m0 + row_)) * Loader::read_ws(b, n0 + col_);
                        y[size_t(m0 + row_) * size_t(n_cols) + size_t(n0 + col_)] = OutT(val);
                    }
                }
            }
        } else {
            // BM == 16: NSG simdgroups split K in 32-element steps, reduce int32 partials in TG SRAM.
            constexpr int TILE_ELEMS = 16 * BN;
            constexpr int CAP = TILE_ELEMS / 32;

            const uint sg = QS_HW_WARP_ID();
            const uint lane = QS_HW_LANE_ID();
            const short qid = short(lane >> 2);
            const short fm = short((qid & 4) | ((lane >> 1) & 3));
            const short fn = short(((qid & 2) | (lane & 1)) * 4);

            const int xr0 = m0 + int(fm);
            const int xr1 = xr0 + 8;
            const bool live0 = xr0 < m_rows;
            const bool live1 = xr1 < m_rows;
            const device int8_t* pa = xq + size_t(live0 ? xr0 : 0) * size_t(k_dim) + fn;
            const device int8_t* pb = xq + size_t(live1 ? xr1 : 0) * size_t(k_dim) + fn;

            constexpr auto mm_desc = matmul2d_descriptor(
                16, BN, 32, false, true, false,
                matmul2d_descriptor::mode::multiply_accumulate);
            matmul2d<mm_desc, metal::execution_simdgroup> mm;
            using b_extents = extents<int, 32, BN>;
            using b_tensor = tensor<device int8_t, b_extents, tensor_inline>;
            auto ct_a = mm.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
            auto ct_c = mm.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ct_a)>, b_tensor, int>();

            bool over = false;
            const ulong hm = ::qs_hooks::qs_dense_i8_held_mask<CAP>(ct_c, over);
            const bool all_held = (hm == TNX_FULL_MASK(CAP));

#pragma clang loop unroll(full)
            TNX_FOR_HELD_IN_V(hm, CAP, idx_) ct_c[idx_] = 0;

            const int nsteps = int(uint(k_dim) >> 5u);
            const int per = int(uint(nsteps) / uint(NSG));
            const int s0 = int(sg) * per;
            const int s1 = s0 + per;

            for (int st = s0; st < s1; ++st) {
                const int k = st * 32;
                const uint a_lo0 = live0 ? *(const device uint*)(pa + k) : 0u;
                const uint a_hi0 = live0 ? *(const device uint*)(pa + k + 16) : 0u;
                const uint a_lo1 = live1 ? *(const device uint*)(pb + k) : 0u;
                const uint a_hi1 = live1 ? *(const device uint*)(pb + k + 16) : 0u;
                const char4 c_lo0 = as_type<char4>(a_lo0);
                const char4 c_hi0 = as_type<char4>(a_hi0);
                const char4 c_lo1 = as_type<char4>(a_lo1);
                const char4 c_hi1 = as_type<char4>(a_hi1);
#pragma clang loop unroll(full)
                for (short c = 0; c < 4; ++c) {
                    ct_a[c] = c_lo0[c];
                    ct_a[4 + c] = c_lo1[c];
                    ct_a[8 + c] = c_hi0[c];
                    ct_a[12 + c] = c_hi1[c];
                }
                b_tensor tB(wq + size_t(n0) * size_t(k_dim) + k, b_extents(), array<int, 2>{1, k_dim});
                mm.run(ct_a, tB, ct_c);
            }

            threadgroup int32_t* red = reinterpret_cast<threadgroup int32_t*>(smem_raw);
            if (sg > 0u) {
#pragma clang loop unroll(full)
                TNX_FOR_HELD_IN_V(hm, CAP, idx_) {
                    red[size_t(sg - 1u) * TILE_ELEMS + size_t(idx_) * 32u + lane] = ct_c[idx_];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg != 0u) return;
#pragma clang loop unroll(full)
            for (int s = 1; s < NSG; ++s) {
#pragma clang loop unroll(full)
                TNX_FOR_HELD_IN_V(hm, CAP, idx_) {
                    ct_c[idx_] += red[size_t(s - 1) * TILE_ELEMS + size_t(idx_) * 32u + lane];
                }
            }

            if (over) {
                TNX_FOR_HELD(ct_c, idx_, row_, col_) {
                    if (m0 + row_ < m_rows && n0 + col_ < n_cols) {
                        y[size_t(m0 + row_) * size_t(n_cols) + size_t(n0 + col_)] = OutT(TNX_NAN);
                    }
                }
            } else if (all_held) {
#pragma clang loop unroll(full)
                TNX_FOR_ALL_IN(CAP, ct_c, idx_, row_, col_) {
                    if (m0 + row_ < m_rows && n0 + col_ < n_cols) {
                        const float val = (float(ct_c[idx_]) * Loader::read_xs(b, xs_seg, m0 + row_)) * Loader::read_ws(b, n0 + col_);
                        y[size_t(m0 + row_) * size_t(n_cols) + size_t(n0 + col_)] = OutT(val);
                    }
                }
            } else {
#pragma clang loop unroll(full)
                TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
                    if (m0 + row_ < m_rows && n0 + col_ < n_cols) {
                        const float val = (float(ct_c[idx_]) * Loader::read_xs(b, xs_seg, m0 + row_)) * Loader::read_ws(b, n0 + col_);
                        y[size_t(m0 + row_) * size_t(n_cols) + size_t(n0 + col_)] = OutT(val);
                    }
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

} // namespace qs_cores

#endif // QS_DENSE_INT8_NARROW_RF_CORE_QKH_HPP
