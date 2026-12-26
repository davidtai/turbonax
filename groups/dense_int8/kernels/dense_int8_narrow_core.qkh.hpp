// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Narrow Int8 NAX GEMM Core (`DenseInt8NarrowCore`).
//
// Single-body core serving:
//   1. Served `L188` (`16x64 NSG=4`, B256F, row/block-major `xs`, 0 FC references),
//   2. Package E extended narrow (`BM in {16,32,64}`, `BN in {32,64,128}`, RF + B256F, Single + Multi3),
//   3. Package E fused rot+quant narrow (`NARROW_OP == 3`, `16x64 NSG=4`, `M=1..16`, all 9 `(x,y)` dtypes).
//
// All three `BM == 16` paths share one MMA/scale-fold/cross-SG-reduce body and one `run_mma_32` helper.

#ifndef QS_DENSE_INT8_NARROW_CORE_QKH_HPP
#define QS_DENSE_INT8_NARROW_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "dense_int8/dense_int8_hooks.qkh.hpp"
#include "quant/fwht_butterfly.qkh.hpp"
#endif

namespace qs_hooks {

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

} // namespace qs_hooks

namespace qs_cores {

struct DenseInt8NarrowCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        typedef typename Binding::in_t::Impl Loader;
        if constexpr (Loader::kIsFused) {
            // NSG=4, MAX_M=16, SG_STRIDE=272: TG_XQ=17408 B, TG_XS=256 B -> 17664 B (> 12288 B reduce)
            return 17664u;
        } else if constexpr (Loader::kBm > 16) {
            return 0u;
        } else {
            return qs_u32(Loader::kNsg - 1) * qs_u32(Loader::kBm * Loader::kBn) * 4u;
        }
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <int BN, typename CtAT, typename MmT, typename CtCT>
    static QS_DEVICE QS_FORCEINLINE void run_mma_32_dev(
        const device int8_t* pa,
        const device int8_t* pb,
        bool live0,
        bool live1,
        int k_b,
        int k_dim,
        device int8_t* wq,
        int n0,
        thread CtAT& ct_a,
        thread MmT& mm,
        thread CtCT& ct_c
    ) {
        using namespace mpp::tensor_ops;
        using b_extents = extents<int, 32, BN>;
        using b_tensor = tensor<device int8_t, b_extents, tensor_inline>;
        const uint a_lo0 = live0 ? *reinterpret_cast<const device uint*>(pa + k_b) : 0u;
        const uint a_hi0 = live0 ? *reinterpret_cast<const device uint*>(pa + k_b + 16) : 0u;
        const uint a_lo1 = live1 ? *reinterpret_cast<const device uint*>(pb + k_b) : 0u;
        const uint a_hi1 = live1 ? *reinterpret_cast<const device uint*>(pb + k_b + 16) : 0u;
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
        b_tensor tB(wq + size_t(n0) * size_t(k_dim) + k_b, b_extents(), array<int, 2>{1, k_dim});
        mm.run(ct_a, tB, ct_c);
    }

    template <int BN, typename CtAT, typename MmT, typename CtCT>
    static QS_DEVICE QS_FORCEINLINE void run_mma_32_tg(
        const threadgroup int8_t* pa,
        const threadgroup int8_t* pb,
        bool live0,
        bool live1,
        int k_loc,
        int k_b,
        int k_dim,
        device int8_t* wq,
        int n0,
        thread CtAT& ct_a,
        thread MmT& mm,
        thread CtCT& ct_c
    ) {
        using namespace mpp::tensor_ops;
        using b_extents = extents<int, 32, BN>;
        using b_tensor = tensor<device int8_t, b_extents, tensor_inline>;
        const uint a_lo0 = live0 ? *reinterpret_cast<const threadgroup uint*>(pa + k_loc) : 0u;
        const uint a_hi0 = live0 ? *reinterpret_cast<const threadgroup uint*>(pa + k_loc + 16) : 0u;
        const uint a_lo1 = live1 ? *reinterpret_cast<const threadgroup uint*>(pb + k_loc) : 0u;
        const uint a_hi1 = live1 ? *reinterpret_cast<const threadgroup uint*>(pb + k_loc + 16) : 0u;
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
        b_tensor tB(wq + size_t(n0) * size_t(k_dim) + k_b, b_extents(), array<int, 2>{1, k_dim});
        mm.run(ct_a, tB, ct_c);
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
        run<Binding>(b, p, static_cast<QS_SHARED_PTR(qs_u8)>(nullptr) QS_METAL_MIN_PASS_ATTRS);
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
        typedef typename Binding::store_t Store;

        constexpr int BM = Loader::kBm;
        constexpr int BN = Loader::kBn;
        constexpr int NSG = Loader::kNsg;
        constexpr bool IS_EXT = Loader::kIsExt;
        constexpr bool IS_FUSED = Loader::kIsFused;

        const int m_rows = int(p.qs__op_m_rows);
        const int n_cols = int(p.qs__op_n_cols);
        const int k_dim = int(p.qs__op_k_dim);
        const int tm_tot = IS_FUSED ? 1 : ((m_rows + BM - 1) / BM);
        const int tg_id = int(QS_BLOCK_IDX_X());
        const int tm = IS_FUSED ? 0 : (tg_id % tm_tot);
        const int tn = IS_FUSED ? tg_id : (tg_id / tm_tot);
        const int m0 = tm * BM;
        const int n0 = tn * BN;
        if (m0 >= m_rows || n0 >= n_cols) return;

        int xs_seg = 0;
        if constexpr (Loader::kMulti3) {
            const int n0_s = int(p.qs__op_n0_split);
            const int n01_s = int(p.qs__op_n01_split);
            xs_seg = (n0 < n0_s) ? 0 : ((n0 < n01_s) ? 1 : 2);
        }
        device int8_t* wq = Loader::wq_ptr(b);

        if constexpr (BM == 16) {
            // Single unified BM == 16 body for served L188, extended BM=16 (B256F + RF), and narrow_fused.
            constexpr int TILE_ELEMS = 16 * BN;
            constexpr int CAP = TILE_ELEMS / 32;
            const int nsg_run = IS_EXT ? tnx_fc_di8_nsg : NSG;
            const bool is_block = IS_EXT ? tnx_fc_di8_is_block : true;

            const uint sg = QS_HW_WARP_ID();
            const uint lane = QS_HW_LANE_ID();
            const short qid = short(lane >> 2);
            const short fm = short((qid & 4) | ((lane >> 1) & 3));
            const short fn = short(((qid & 2) | (lane & 1)) * 4);

            const int xr0 = m0 + int(fm);
            const int xr1 = xr0 + 8;
            const bool live0 = xr0 < m_rows;
            const bool live1 = xr1 < m_rows;

            constexpr auto mm_desc = matmul2d_descriptor(
                16, BN, 32, false, true, false,
                matmul2d_descriptor::mode::multiply_accumulate
            );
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

            ::qs_hooks::qs_dense_i8_acc<CAP> acc;
            ::qs_hooks::qs_dense_i8_acc_zero<CAP>(acc);

            if (is_block) {
                const int nb = k_dim / 256;
                const int per = (nb + nsg_run - 1) / nsg_run;
                const int g0 = int(sg) * per;
                const int g1 = metal::min(nb, g0 + per);

                threadgroup int8_t* sg_xq_base = nullptr;
                threadgroup float* sg_xs_base = nullptr;
                const device int8_t* pa_dev = nullptr;
                const device int8_t* pb_dev = nullptr;
                const threadgroup int8_t* pa_tg = nullptr;
                const threadgroup int8_t* pb_tg = nullptr;
                if constexpr (IS_FUSED) {
                    constexpr int MAX_M = 16;
                    constexpr int SG_STRIDE = 272;
                    constexpr int TG_XQ_BYTES = NSG * MAX_M * SG_STRIDE; // 17,408 B
                    sg_xq_base = reinterpret_cast<threadgroup int8_t*>(smem_raw) + size_t(sg) * size_t(MAX_M) * size_t(SG_STRIDE);
                    sg_xs_base = reinterpret_cast<threadgroup float*>(smem_raw + TG_XQ_BYTES) + size_t(sg) * size_t(MAX_M);
                    pa_tg = sg_xq_base + size_t(live0 ? xr0 : 0) * size_t(SG_STRIDE) + fn;
                    pb_tg = sg_xq_base + size_t(live1 ? xr1 : 0) * size_t(SG_STRIDE) + fn;
                } else {
                    const device int8_t* xq = Loader::xq_ptr_for(b, xs_seg);
                    pa_dev = xq + size_t(live0 ? xr0 : 0) * size_t(k_dim) + fn;
                    pb_dev = xq + size_t(live1 ? xr1 : 0) * size_t(k_dim) + fn;
                }

                for (int g = g0; g < g1; ++g) {
                    if constexpr (IS_FUSED) {
                        Loader::prepare_block_smem(b, g, m_rows, k_dim, lane, sg_xq_base, sg_xs_base);
                        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                    }
                    for (int st = 0; st < 8; ++st) {
                        const int k_loc = st * 32;
                        const int k = g * 256 + k_loc;
                        if constexpr (IS_FUSED) {
                            run_mma_32_tg<BN>(pa_tg, pb_tg, live0, live1, k_loc, k, k_dim, wq, n0, ct_a, mm, ct_c);
                        } else {
                            run_mma_32_dev<BN>(pa_dev, pb_dev, live0, live1, k, k_dim, wq, n0, ct_a, mm, ct_c);
                        }
                    }
                    if (all_held) {
#pragma clang loop unroll(full)
                        TNX_FOR_ALL_IN(CAP, ct_c, idx_, row_, col_) {
                            float scale = 0.0f;
                            if constexpr (IS_FUSED) {
                                (void)col_;
                                scale = (row_ < m_rows) ? sg_xs_base[row_] : 0.0f;
                            } else {
                                const float xsv = Loader::load_xs_blk(b, xs_seg, g, m0 + row_, m_rows, nb);
                                const float wsv = Loader::load_ws_blk(b, g, n0 + col_, n_cols, nb);
                                scale = xsv * wsv;
                            }
                            // DenseInt8NarrowCore B256F scale fold
                            acc[idx_] = metal::fma(float(ct_c[idx_]), scale, acc[idx_]);
                            ct_c[idx_] = 0;
                        }
                    } else {
#pragma clang loop unroll(full)
                        TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
                            float scale = 0.0f;
                            if constexpr (IS_FUSED) {
                                (void)col_;
                                scale = (row_ < m_rows) ? sg_xs_base[row_] : 0.0f;
                            } else {
                                const float xsv = Loader::load_xs_blk(b, xs_seg, g, m0 + row_, m_rows, nb);
                                const float wsv = Loader::load_ws_blk(b, g, n0 + col_, n_cols, nb);
                                scale = xsv * wsv;
                            }
                            acc[idx_] = metal::fma(float(ct_c[idx_]), scale, acc[idx_]);
                            ct_c[idx_] = 0;
                        }
                    }
                    if constexpr (IS_FUSED) {
                        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);
                    }
                }

                if constexpr (IS_FUSED) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (nsg_run > 1) {
                    threadgroup float* red = reinterpret_cast<threadgroup float*>(smem_raw);
                    if (sg > 0u) {
#pragma clang loop unroll(full)
                        TNX_FOR_HELD_IN_V(hm, CAP, idx_) {
                            red[size_t(sg - 1u) * TILE_ELEMS + size_t(idx_) * 32u + lane] = acc[idx_];
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg != 0u) return;
                    for (int s = 1; s < nsg_run; ++s) {
#pragma clang loop unroll(full)
                        TNX_FOR_HELD_IN_V(hm, CAP, idx_) {
                            acc[idx_] = acc[idx_] + red[size_t(s - 1) * TILE_ELEMS + size_t(idx_) * 32u + lane];
                        }
                    }
                }
                Store::template store_tile<CAP>(b, ct_c, hm, all_held, over, acc, m0, n0, m_rows, n_cols);
            } else if constexpr (IS_EXT) {
                // RF (!IS_BLOCK) for BM == 16: exact int32 cross-SG reduction
                const device int8_t* xq = Loader::xq_ptr_for(b, xs_seg);
                const device int8_t* pa_dev = xq + size_t(live0 ? xr0 : 0) * size_t(k_dim) + fn;
                const device int8_t* pb_dev = xq + size_t(live1 ? xr1 : 0) * size_t(k_dim) + fn;
                const int nsteps = k_dim / 32;
                const int per = nsteps / nsg_run;
                const int s0 = int(sg) * per;
                const int s1 = s0 + per;
                for (int st = s0; st < s1; ++st) {
                    run_mma_32_dev<BN>(pa_dev, pb_dev, live0, live1, st * 32, k_dim, wq, n0, ct_a, mm, ct_c);
                }
                if (nsg_run > 1) {
                    threadgroup int32_t* red = reinterpret_cast<threadgroup int32_t*>(smem_raw);
                    if (sg > 0u) {
#pragma clang loop unroll(full)
                        TNX_FOR_HELD_IN_V(hm, CAP, idx_) red[size_t(sg - 1u) * TILE_ELEMS + size_t(idx_) * 32u + lane] = ct_c[idx_];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (sg != 0u) return;
                    for (int s = 1; s < nsg_run; ++s) {
#pragma clang loop unroll(full)
                        TNX_FOR_HELD_IN_V(hm, CAP, idx_) ct_c[idx_] += red[size_t(s - 1) * TILE_ELEMS + size_t(idx_) * 32u + lane];
                    }
                }
                if (all_held) {
#pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(CAP, ct_c, idx_, row_, col_) {
                        if (m0 + row_ < m_rows && n0 + col_ < n_cols) {
                            acc[idx_] = (float(ct_c[idx_]) * Loader::read_xs_idx(b, xs_seg, size_t(m0 + row_))) * float(b.qs__op_ws[n0 + col_]);
                        }
                    }
                } else {
#pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
                        if (m0 + row_ < m_rows && n0 + col_ < n_cols) {
                            acc[idx_] = (float(ct_c[idx_]) * Loader::read_xs_idx(b, xs_seg, size_t(m0 + row_))) * float(b.qs__op_ws[n0 + col_]);
                        }
                    }
                }
                Store::template store_tile<CAP>(b, ct_c, hm, all_held, over, acc, m0, n0, m_rows, n_cols);
            }
        } else {
            // BM in {32, 64} (multi-SG NAX matmul2d, smem = 0)
            constexpr int CAP = (BM * BN) / (NSG * 32);
            static_assert(CAP <= 64, "BM > 16 narrow tile CAP must fit 64-bit held mask");
            (void)smem_raw;
            const device int8_t* xq = Loader::xq_ptr_for(b, xs_seg);
            const int rows = metal::min(BM, m_rows - m0);
            const int cols = metal::min(BN, n_cols - n0);
            tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
                const_cast<device int8_t*>(xq) + size_t(m0) * size_t(k_dim),
                dextents<int32_t, 2>(k_dim, rows),
                array<int32_t, 2>({1, k_dim})
            );
            tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
                wq + size_t(n0) * size_t(k_dim),
                dextents<int32_t, 2>(k_dim, cols),
                array<int32_t, 2>({1, k_dim})
            );

            if (tnx_fc_di8_is_block) {
                const int nb = k_dim / 256;
                constexpr auto mm_desc = matmul2d_descriptor(BM, BN, 256, false, true, false, matmul2d_descriptor::mode::multiply);
                matmul2d<mm_desc, execution_simdgroups<NSG>> mm;
                auto a0 = tA.template slice<256, BM>(0, 0);
                auto b0 = tB.template slice<256, BN>(0, 0);
                auto ct_c = mm.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int32_t>();
                bool over = false;
                const ulong hm = ::qs_hooks::qs_dense_i8_held_mask<CAP>(ct_c, over);
                const bool all_held = (hm == TNX_FULL_MASK(CAP));
                ::qs_hooks::qs_dense_i8_acc<CAP> acc;
                ::qs_hooks::qs_dense_i8_acc_zero<CAP>(acc);
                for (int g = 0; g < nb; ++g) {
                    auto sa = tA.template slice<256, BM>(g * 256, 0);
                    auto sb = tB.template slice<256, BN>(g * 256, 0);
                    mm.run(sa, sb, ct_c);
                    if (all_held) {
#pragma clang loop unroll(full)
                        TNX_FOR_ALL_IN(CAP, ct_c, idx_, row_, col_) {
                            const float xsv = Loader::load_xs_blk(b, xs_seg, g, m0 + row_, m_rows, nb);
                            const float wsv = Loader::load_ws_blk(b, g, n0 + col_, n_cols, nb);
                            acc[idx_] = metal::fma(float(ct_c[idx_]), xsv * wsv, acc[idx_]);
                        }
                    } else {
#pragma clang loop unroll(full)
                        TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
                            const float xsv = Loader::load_xs_blk(b, xs_seg, g, m0 + row_, m_rows, nb);
                            const float wsv = Loader::load_ws_blk(b, g, n0 + col_, n_cols, nb);
                            acc[idx_] = metal::fma(float(ct_c[idx_]), xsv * wsv, acc[idx_]);
                        }
                    }
                }
                Store::template store_tile<CAP>(b, ct_c, hm, all_held, over, acc, m0, n0, m_rows, n_cols);
            } else {
                typedef typename Store::OutT OutT;
                constexpr auto mm_desc = matmul2d_descriptor(BM, BN, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply);
                matmul2d<mm_desc, execution_simdgroups<NSG>> mm;
                auto ct_c = mm.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
                bool over = false;
                const ulong hm = ::qs_hooks::qs_dense_i8_held_mask<CAP>(ct_c, over);
                const bool all_held = (hm == TNX_FULL_MASK(CAP));
                mm.run(tA, tB, ct_c);
                device OutT* y = reinterpret_cast<device OutT*>(b.qs__op_y);
                if (rows == BM && cols == BN) {
                    auto dT = mm.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), OutT>();
                    if (all_held) {
#pragma clang loop unroll(full)
                        TNX_FOR_ALL_IN(CAP, ct_c, idx_, row_, col_) {
                            dT[idx_] = OutT((float(ct_c[idx_]) * Loader::read_xs_idx(b, xs_seg, size_t(m0 + row_))) * float(b.qs__op_ws[n0 + col_]));
                        }
                    } else {
#pragma clang loop unroll(full)
                        TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
                            dT[idx_] = OutT((float(ct_c[idx_]) * Loader::read_xs_idx(b, xs_seg, size_t(m0 + row_))) * float(b.qs__op_ws[n0 + col_]));
                        }
                    }
                    if (over) TNX_FOR_HELD_V(dT, idx_) dT[idx_] = OutT(TNX_NAN);
                    tensor<device OutT, dextents<int32_t, 2>, tensor_inline> D(
                        y + size_t(m0) * size_t(n_cols) + size_t(n0),
                        dextents<int32_t, 2>(n_cols - n0, m_rows - m0),
                        array<int32_t, 2>({1, n_cols})
                    );
                    auto dS = D.template slice<BN, BM>(0, 0);
                    dT.store(dS);
                } else if (over) {
                    TNX_FOR_HELD(ct_c, idx_, row_, col_) {
                        if (m0 + row_ < m_rows && n0 + col_ < n_cols) y[size_t(m0 + row_) * size_t(n_cols) + size_t(n0 + col_)] = OutT(TNX_NAN);
                    }
                } else if (all_held) {
#pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(CAP, ct_c, idx_, row_, col_) {
                        if (m0 + row_ < m_rows && n0 + col_ < n_cols) {
                            y[size_t(m0 + row_) * size_t(n_cols) + size_t(n0 + col_)] = OutT((float(ct_c[idx_]) * Loader::read_xs_idx(b, xs_seg, size_t(m0 + row_))) * float(b.qs__op_ws[n0 + col_]));
                        }
                    }
                } else {
#pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
                        if (m0 + row_ < m_rows && n0 + col_ < n_cols) {
                            y[size_t(m0 + row_) * size_t(n_cols) + size_t(n0 + col_)] = OutT((float(ct_c[idx_]) * Loader::read_xs_idx(b, xs_seg, size_t(m0 + row_))) * float(b.qs__op_ws[n0 + col_]));
                        }
                    }
                }
            }
        }
#else
        (void)b; (void)p; (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // QS_DENSE_INT8_NARROW_CORE_QKH_HPP
