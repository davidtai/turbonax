// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Zero-SMEM Register-Direct HINT4L-G16 MoE Stage-2 Sorted Core
// (`Hint4lMoeRegdirectS2Core`, `L278`).
//
// Exact 0-ULP port of `src/hint4l/moe.metal` (`HINT4_MOE_MODE == 37`, `hint4l_moe_regdirect_s2_sorted`,
// `K_IN=512, N_OUT=2048, TILE_BM_T=32, BN_SG_T=16, W_PREF_T=0, NSG_T=4, GRID_SWAP_T=1, BUCKET_MODE_T=0, T=bfloat16`):
//   - Zero SMEM, zero barriers, zero atomics -> peak simdgroup occupancy.
//   - `16x16x32` register-direct `bT` INT8 NAX MMA (`BN_TG = 64`).
//   - Dynamic `cnt <= 16` fast path + `17..32` dual-M-step 2x weight reuse path.
//   - Multiplies `SCORES[SORTED_PAIR[row]]` in epilogue and writes `Y2_SORTED [total_pairs, N_OUT]` bf16.
//   - Reuses `tnx_hint4l_g16_decode4` & `tnx_hint4l_regdir_transpose4` from `hint4l_lut_g16.qkh.hpp`.
//
// Grid: `(max_tiles, N_OUT / 64, 1)` threadgroups (`GRID_SWAP_T=1`), Threadgroup: `(128, 1, 1)` (4 SGs/TG).
// Zero stack allocas, `.mlx_safe`.

#ifndef QS_HINT4L_MOE_REGDIRECT_S2_CORE_QKH_HPP
#define QS_HINT4L_MOE_REGDIRECT_S2_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

#include "nax_int8/hint4l_lut_g16.qkh.hpp"
#include "nax_int8/hint4l_lut_g16_pair.qkh.hpp"

#ifndef TNX_SUPPORTED_K_OUT
#error "TNX_SUPPORTED_K_OUT must be defined by turbonax-fusion-gen"
#endif
#ifndef TNX_SUPPORTED_INTER
#error "TNX_SUPPORTED_INTER must be defined by turbonax-fusion-gen"
#endif

namespace qs_hooks {

struct Hint4lMoeRegdirectS2Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_act_q[(size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint load_tile_cnt(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device uint*>(b.qs__op_tile_meta)[1];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_tile(QS_CONST_REF(Bindings) b, uint idx) {
        return reinterpret_cast<const device uint4*>(b.qs__op_tiles)[idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* act_q_ptr(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device int8_t*>(b.qs__op_act_q) + off;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device uint4* w_dn_q_u4_ptr(QS_CONST_REF(Bindings) b, size_t byte_off) {
        return reinterpret_cast<const device uint4*>(reinterpret_cast<const device uchar*>(b.qs__op_w_dn_q) + byte_off);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device uint* w_dn_m_u32_ptr(QS_CONST_REF(Bindings) b, size_t u32_off) {
        return reinterpret_cast<const device uint*>(b.qs__op_w_dn_m) + u32_off;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_act_s(QS_CONST_REF(Bindings) b, size_t idx) {
        return reinterpret_cast<const device float*>(b.qs__op_act_s)[idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_ws_dn(QS_CONST_REF(Bindings) b, size_t idx) {
        return reinterpret_cast<const device float*>(b.qs__op_ws_dn)[idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_score_for_sorted_row(QS_CONST_REF(Bindings) b, uint row) {
        const uint sp = reinterpret_cast<const device uint*>(b.qs__op_sorted_pair)[row];
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_scores)[sp]);
    }
#endif
};

struct Hint4lMoeRegdirectS2Bf16Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y2_sorted[(size_t)ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_bf16x4(
        QS_CONST_REF(Bindings) b, size_t off, metal::vec<bfloat, 4> v
    ) {
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(
            reinterpret_cast<device bfloat*>(b.qs__op_y2_sorted) + off) = v;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct Hint4lMoeRegdirectS2Core {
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
        typedef typename Binding::in_t LoaderT;
        typedef typename Binding::store_t StoreT;

        constexpr int K_IN = TNX_SUPPORTED_INTER;  // 512
        constexpr int N_OUT = TNX_SUPPORTED_K_OUT; // 2048
        constexpr int BN_SG = 16;
        constexpr int NSG = 4;
        constexpr int BN_TG = NSG * BN_SG;         // 64
        constexpr int KG = K_IN / 256;             // 2
        constexpr size_t ROW_U4_STRIDE = size_t(K_IN / 32);
        constexpr size_t ROW_WM_U32_STRIDE = size_t(KG) * 2ul;

        const uint sgid = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tile_idx = QS_BLOCK_IDX_X(); // GRID_SWAP_T = 1
        const uint n_blk = QS_BLOCK_IDX_Y();
        const uint tile_cnt = LoaderT::load_tile_cnt(b);
        if (n_blk >= uint(N_OUT / BN_TG) || tile_idx >= tile_cnt) return;

        const uint4 td = LoaderT::load_tile(b, tile_idx);
        const uint ex = td.x;
        const uint p0 = td.y;
        const int cnt = int(td.z);
        if (cnt <= 0) return;

        const short qid = short(lane >> 2);
        const short fm = short((qid & 4) | ((lane >> 1) & 3));
        const uint fn_idx = ((lane >> 2) & 2u) | (lane & 1u);
        const short fn = short(fn_idx * 4u);
        const bool b3 = ((lane >> 3) & 1u) != 0u;
        const bool b0 = (lane & 1u) != 0u;

        const int n_sg = int(n_blk) * BN_TG + int(sgid) * BN_SG;
        const size_t as_stride = size_t(p.qs__op_as_stride);
        const size_t ex_row_base = size_t(ex) * size_t(N_OUT);
        const size_t w_row0 = ex_row_base + size_t(n_sg + int(fm));
        const device uint4* w_u4_0 = LoaderT::w_dn_q_u4_ptr(b, w_row0 * size_t(K_IN / 2)) + size_t(fn_idx);
        const device uint* wm_u32 = LoaderT::w_dn_m_u32_ptr(b, w_row0 * ROW_WM_U32_STRIDE);
        const size_t ws0_base = (ex_row_base + size_t(n_sg + int(fn))) * size_t(KG);

        constexpr auto desc_m = mpp::tensor_ops::matmul2d_descriptor(
            16, BN_SG, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
        constexpr auto desc_a = mpp::tensor_ops::matmul2d_descriptor(
            16, BN_SG, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<desc_m, metal::execution_simdgroup> op_m;
        mpp::tensor_ops::matmul2d<desc_a, metal::execution_simdgroup> op_a;
        auto ct_a = op_m.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
        auto bT = op_m.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();

        auto store4 = [](thread auto& ct, int off, uint u32) __attribute__((always_inline)) {
            const char4 c4 = as_type<char4>(u32);
            ct[off + 0] = c4[0];
            ct[off + 1] = c4[1];
            ct[off + 2] = c4[2];
            ct[off + 3] = c4[3];
        };
        auto decode_row = [&](int r, uint m32, int s, uint lh) __attribute__((always_inline)) {
            const uint mb = (m32 >> (8u * uint(s))) & 0xFFu;
            const uint b_lo = ::qs_hooks::tnx_hint4l_g16_decode4_pair((mb & 0xFu) << 8, lh);
            const uint b_hi = ::qs_hooks::tnx_hint4l_g16_decode4_pair(((mb >> 4) & 0xFu) << 8, lh >> 16);
            store4(bT, r * 4, b_lo);
            store4(bT, 8 + r * 4, b_hi);
        };

        if (cnt <= 16) {
            auto cT = op_m.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ct_a)>,
                metal::remove_addrspace_t<decltype(bT)>,
                int32_t>();
            const uint row0 = p0 + uint(metal::min(int(fm), cnt - 1));
            const uint row1 = p0 + uint(metal::min(int(fm) + 8, cnt - 1));
            const device int8_t* xa_base = LoaderT::act_q_ptr(b, size_t(row0) * size_t(K_IN) + size_t(fn));
            const device int8_t* xb_base = LoaderT::act_q_ptr(b, size_t(row1) * size_t(K_IN) + size_t(fn));

            float4 acc_lo = float4(0.0f);
            float4 acc_hi = float4(0.0f);
            uint a_lo0 = *reinterpret_cast<const device uint*>(xa_base);
            uint a_lo1 = *reinterpret_cast<const device uint*>(xb_base);
            uint a_hi0 = *reinterpret_cast<const device uint*>(xa_base + 16);
            uint a_hi1 = *reinterpret_cast<const device uint*>(xb_base + 16);

            for (int g = 0; g < KG; ++g) {
                #pragma clang loop unroll(full)
                for (int h = 0; h < 2; ++h) {
                    const int gh = g * 2 + h;
                    const uint m0 = wm_u32[size_t(gh)];
                    const uint m1 = wm_u32[8ul * ROW_WM_U32_STRIDE + size_t(gh)];
                    const size_t kh_u4 = size_t(gh) * 4ul;
                    const uint4 pw0 = w_u4_0[kh_u4];
                    const uint4 pw1 = w_u4_0[8ul * ROW_U4_STRIDE + kh_u4];
                    const uint4 ws0 = ::qs_hooks::tnx_hint4l_regdir_transpose4(pw0, b3, b0);
                    const uint4 ws1 = ::qs_hooks::tnx_hint4l_regdir_transpose4(pw1, b3, b0);

                    #pragma clang loop unroll(full)
                    for (int s = 0; s < 4; ++s) {
                        const int sl = g * 8 + h * 4 + s;
                        const bool has_nxt = (h == 0) || (s < 3) || (g + 1 < KG);

                        store4(ct_a, 0, a_lo0);
                        store4(ct_a, 4, a_lo1);
                        store4(ct_a, 8, a_hi0);
                        store4(ct_a, 12, a_hi1);
                        decode_row(0, m0, s, ws0[s]);
                        decode_row(1, m1, s, ws1[s]);

                        uint n_lo0 = 0u, n_lo1 = 0u, n_hi0 = 0u, n_hi1 = 0u;
                        if (has_nxt) {
                            const int kn = (sl + 1) * 32;
                            n_lo0 = *reinterpret_cast<const device uint*>(xa_base + kn);
                            n_lo1 = *reinterpret_cast<const device uint*>(xb_base + kn);
                            n_hi0 = *reinterpret_cast<const device uint*>(xa_base + kn + 16);
                            n_hi1 = *reinterpret_cast<const device uint*>(xb_base + kn + 16);
                        }
                        if (h == 0 && s == 0) op_m.run(ct_a, bT, cT);
                        else op_a.run(ct_a, bT, cT);
                        if (has_nxt) {
                            a_lo0 = n_lo0; a_lo1 = n_lo1; a_hi0 = n_hi0; a_hi1 = n_hi1;
                        }
                    }
                }
                const float as0 = LoaderT::load_act_s(b, size_t(g) * as_stride + size_t(row0));
                const float as1 = LoaderT::load_act_s(b, size_t(g) * as_stride + size_t(row1));
                const float4 w0 = float4(
                    LoaderT::load_ws_dn(b, ws0_base + 0ul * size_t(KG) + size_t(g)),
                    LoaderT::load_ws_dn(b, ws0_base + 1ul * size_t(KG) + size_t(g)),
                    LoaderT::load_ws_dn(b, ws0_base + 2ul * size_t(KG) + size_t(g)),
                    LoaderT::load_ws_dn(b, ws0_base + 3ul * size_t(KG) + size_t(g)));
                const float4 c0v = float4(cT[0], cT[1], cT[2], cT[3]);
                const float4 c1v = float4(cT[4], cT[5], cT[6], cT[7]);
                if (g == 0) {
                    acc_lo = c0v * (as0 * w0);
                    acc_hi = c1v * (as1 * w0);
                } else {
                    acc_lo = metal::fma(c0v, as0 * w0, acc_lo);
                    acc_hi = metal::fma(c1v, as1 * w0, acc_hi);
                }
            }
            if (int(fm) < cnt) {
                const float sc0 = LoaderT::load_score_for_sorted_row(b, row0);
                StoreT::store_bf16x4(b, size_t(row0) * size_t(N_OUT) + size_t(n_sg + int(fn)),
                                     metal::vec<bfloat, 4>(acc_lo * sc0));
            }
            if (int(fm) + 8 < cnt) {
                const float sc1 = LoaderT::load_score_for_sorted_row(b, row1);
                StoreT::store_bf16x4(b, size_t(row1) * size_t(N_OUT) + size_t(n_sg + int(fn)),
                                     metal::vec<bfloat, 4>(acc_hi * sc1));
            }
        } else {
            auto cT0 = op_m.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ct_a)>,
                metal::remove_addrspace_t<decltype(bT)>,
                int32_t>();
            auto cT1 = op_m.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ct_a)>,
                metal::remove_addrspace_t<decltype(bT)>,
                int32_t>();
            const uint row0 = p0 + uint(fm);
            const uint row1 = p0 + uint(fm) + 8u;
            const uint row2 = p0 + uint(metal::min(16 + int(fm), cnt - 1));
            const uint row3 = p0 + uint(metal::min(24 + int(fm), cnt - 1));

            float4 acc0_lo = float4(0.0f), acc0_hi = float4(0.0f);
            float4 acc1_lo = float4(0.0f), acc1_hi = float4(0.0f);
            const device int8_t* x0_0 = LoaderT::act_q_ptr(b, size_t(row0) * size_t(K_IN) + size_t(fn));
            const device int8_t* x1_0 = LoaderT::act_q_ptr(b, size_t(row1) * size_t(K_IN) + size_t(fn));
            uint a_lo0 = *reinterpret_cast<const device uint*>(x0_0);
            uint a_lo1 = *reinterpret_cast<const device uint*>(x1_0);
            uint a_hi0 = *reinterpret_cast<const device uint*>(x0_0 + 16);
            uint a_hi1 = *reinterpret_cast<const device uint*>(x1_0 + 16);

            for (int g = 0; g < KG; ++g) {
                #pragma clang loop unroll(full)
                for (int h = 0; h < 2; ++h) {
                    const int gh = g * 2 + h;
                    const uint m0 = wm_u32[size_t(gh)];
                    const uint m1 = wm_u32[8ul * ROW_WM_U32_STRIDE + size_t(gh)];
                    const size_t kh_u4 = size_t(gh) * 4ul;
                    const uint4 pw0 = w_u4_0[kh_u4];
                    const uint4 pw1 = w_u4_0[8ul * ROW_U4_STRIDE + kh_u4];
                    const uint4 ws0 = ::qs_hooks::tnx_hint4l_regdir_transpose4(pw0, b3, b0);
                    const uint4 ws1 = ::qs_hooks::tnx_hint4l_regdir_transpose4(pw1, b3, b0);

                    #pragma clang loop unroll(full)
                    for (int s = 0; s < 4; ++s) {
                        const int sl = g * 8 + h * 4 + s;
                        const bool has_nxt = (h == 0) || (s < 3) || (g + 1 < KG);
                        const size_t k_fn = size_t(sl) * 32ul + size_t(fn);

                        store4(ct_a, 0, a_lo0);
                        store4(ct_a, 4, a_lo1);
                        store4(ct_a, 8, a_hi0);
                        store4(ct_a, 12, a_hi1);
                        decode_row(0, m0, s, ws0[s]);
                        decode_row(1, m1, s, ws1[s]);

                        const device int8_t* x2p = LoaderT::act_q_ptr(b, size_t(row2) * size_t(K_IN) + k_fn);
                        const device int8_t* x3p = LoaderT::act_q_ptr(b, size_t(row3) * size_t(K_IN) + k_fn);
                        const uint b_lo0 = *reinterpret_cast<const device uint*>(x2p);
                        const uint b_lo1 = *reinterpret_cast<const device uint*>(x3p);
                        const uint b_hi0 = *reinterpret_cast<const device uint*>(x2p + 16);
                        const uint b_hi1 = *reinterpret_cast<const device uint*>(x3p + 16);

                        if (h == 0 && s == 0) op_m.run(ct_a, bT, cT0);
                        else op_a.run(ct_a, bT, cT0);

                        store4(ct_a, 0, b_lo0);
                        store4(ct_a, 4, b_lo1);
                        store4(ct_a, 8, b_hi0);
                        store4(ct_a, 12, b_hi1);

                        uint n_lo0 = 0u, n_lo1 = 0u, n_hi0 = 0u, n_hi1 = 0u;
                        if (has_nxt) {
                            const size_t kn_fn = size_t(sl + 1) * 32ul + size_t(fn);
                            const device int8_t* x0p = LoaderT::act_q_ptr(b, size_t(row0) * size_t(K_IN) + kn_fn);
                            const device int8_t* x1p = LoaderT::act_q_ptr(b, size_t(row1) * size_t(K_IN) + kn_fn);
                            n_lo0 = *reinterpret_cast<const device uint*>(x0p);
                            n_lo1 = *reinterpret_cast<const device uint*>(x1p);
                            n_hi0 = *reinterpret_cast<const device uint*>(x0p + 16);
                            n_hi1 = *reinterpret_cast<const device uint*>(x1p + 16);
                        }

                        if (h == 0 && s == 0) op_m.run(ct_a, bT, cT1);
                        else op_a.run(ct_a, bT, cT1);

                        a_lo0 = n_lo0; a_lo1 = n_lo1; a_hi0 = n_hi0; a_hi1 = n_hi1;
                    }
                }
                const size_t as_g_off = size_t(g) * as_stride;
                const float as0 = LoaderT::load_act_s(b, as_g_off + size_t(row0));
                const float as1 = LoaderT::load_act_s(b, as_g_off + size_t(row1));
                const float as2 = LoaderT::load_act_s(b, as_g_off + size_t(row2));
                const float as3 = LoaderT::load_act_s(b, as_g_off + size_t(row3));
                const float4 w0 = float4(
                    LoaderT::load_ws_dn(b, ws0_base + 0ul * size_t(KG) + size_t(g)),
                    LoaderT::load_ws_dn(b, ws0_base + 1ul * size_t(KG) + size_t(g)),
                    LoaderT::load_ws_dn(b, ws0_base + 2ul * size_t(KG) + size_t(g)),
                    LoaderT::load_ws_dn(b, ws0_base + 3ul * size_t(KG) + size_t(g)));
                const float4 c00 = float4(cT0[0], cT0[1], cT0[2], cT0[3]);
                const float4 c01 = float4(cT0[4], cT0[5], cT0[6], cT0[7]);
                const float4 c10 = float4(cT1[0], cT1[1], cT1[2], cT1[3]);
                const float4 c11 = float4(cT1[4], cT1[5], cT1[6], cT1[7]);
                if (g == 0) {
                    acc0_lo = c00 * (as0 * w0);
                    acc0_hi = c01 * (as1 * w0);
                    acc1_lo = c10 * (as2 * w0);
                    acc1_hi = c11 * (as3 * w0);
                } else {
                    acc0_lo = metal::fma(c00, as0 * w0, acc0_lo);
                    acc0_hi = metal::fma(c01, as1 * w0, acc0_hi);
                    acc1_lo = metal::fma(c10, as2 * w0, acc1_lo);
                    acc1_hi = metal::fma(c11, as3 * w0, acc1_hi);
                }
            }
            {
                const float sc0 = LoaderT::load_score_for_sorted_row(b, row0);
                StoreT::store_bf16x4(b, size_t(row0) * size_t(N_OUT) + size_t(n_sg + int(fn)),
                                     metal::vec<bfloat, 4>(acc0_lo * sc0));
            }
            {
                const float sc1 = LoaderT::load_score_for_sorted_row(b, row1);
                StoreT::store_bf16x4(b, size_t(row1) * size_t(N_OUT) + size_t(n_sg + int(fn)),
                                     metal::vec<bfloat, 4>(acc0_hi * sc1));
            }
            if (16 + int(fm) < cnt) {
                const uint r2 = p0 + 16u + uint(fm);
                const float sc2 = LoaderT::load_score_for_sorted_row(b, r2);
                StoreT::store_bf16x4(b, size_t(r2) * size_t(N_OUT) + size_t(n_sg + int(fn)),
                                     metal::vec<bfloat, 4>(acc1_lo * sc2));
            }
            if (24 + int(fm) < cnt) {
                const uint r3 = p0 + 24u + uint(fm);
                const float sc3 = LoaderT::load_score_for_sorted_row(b, r3);
                StoreT::store_bf16x4(b, size_t(r3) * size_t(N_OUT) + size_t(n_sg + int(fn)),
                                     metal::vec<bfloat, 4>(acc1_hi * sc3));
            }
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_HINT4L_MOE_REGDIRECT_S2_CORE_QKH_HPP
