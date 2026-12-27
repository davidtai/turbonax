// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Prefill Coop B256 Pre-Gathered MoE Stage-1 + SwiGLU + FWHT + INT8 Quant Core
// (`MoeCoopStage1PreB256Core`, `L367`).
//
// Exact 0-ULP port of `src/w8a8/hint8_moe_fused.metal` (`FUSED_MOE_MODE == 20`,
// `hint8_moe_coop_stage1_pre_b256`, `K=2048, INTER=512, TILE_X=0, BM_SUB=32, BM_IN=64, BN_T=256,
// NSG_T=8, OT_ROWS_T=16, SG_B_MAX=8, EXPERT_PERSIST=0, TILE_PAIR_T=1, HALF_REG=1`):
//   - Reads pre-gathered `XQ [total_rows, K]` int8 and `XS [KG, total_rows]` f32 (`MoeGatherXCore`)
//   - Computes Gate `32x256x256` NAX INT8 MMA -> stages BF16 gate in `s_gate` (16,384 B)
//   - Computes Up `32x256x256` NAX INT8 MMA -> fused fast SiLU * Up
//   - Transposes `OT_ROWS=16` rows through SMEM -> SplitMix64 sign flip + FWHT-256 + block-256 INT8 quant
//   - Emits `ACT_Q [total_rows, INTER]` int8 and `ACT_S [INTER / 256, total_rows]` f32.
//
// Grid: `(INTER / 256, max_tiles * 2, 1)` threadgroups, Threadgroup: `(256, 1, 1)` (8 SGs/TG).
// SMEM: `25,600 B <= 32,768 B` (`16,384 B s_gate + 9,216 B hr_sx/hr_sw`, aliased with `16,384 B s_ot`).
// Zero stack allocas, `.mlx_safe`.

#ifndef QS_MOE_COOP_STAGE1_PRE_B256_CORE_QKH_HPP
#define QS_MOE_COOP_STAGE1_PRE_B256_CORE_QKH_HPP

#include "nax_int8/moe_coop_stage1_b256_core.qkh.hpp"
#include "hc/hc_fwht256.qkh.hpp"

namespace qs_hooks {

struct MoeCoopStage1PreB256Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_xq[(size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint load_tcount(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device uint*>(b.qs__op_tcount)[0];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_tile(QS_CONST_REF(Bindings) b, uint tile_idx) {
        return reinterpret_cast<const device uint4*>(b.qs__op_tiles)[tile_idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int8_t* xq_ptr(QS_CONST_REF(Bindings) b, size_t off) {
        return const_cast<device int8_t*>(reinterpret_cast<const device int8_t*>(b.qs__op_xq)) + off;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int8_t* w_gu_ptr(QS_CONST_REF(Bindings) b, size_t off) {
        return const_cast<device int8_t*>(reinterpret_cast<const device int8_t*>(b.qs__op_w_gu)) + off;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_xs(QS_CONST_REF(Bindings) b, size_t idx) {
        return reinterpret_cast<const device float*>(b.qs__op_xs)[idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* ws_gu_ptr(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device float*>(b.qs__op_ws_gu) + off;
    }
#endif
};

struct MoeCoopStage1PreB256Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(qs_i8 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_act_q[(size_t)ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_q8(
        QS_CONST_REF(Bindings) b, size_t off, uint2 q8
    ) {
        *reinterpret_cast<device uint2*>(reinterpret_cast<device int8_t*>(b.qs__op_act_q) + off) = q8;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_s(
        QS_CONST_REF(Bindings) b, size_t idx, float sv
    ) {
        reinterpret_cast<device float*>(b.qs__op_act_s)[idx] = sv;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct MoeCoopStage1PreB256Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        // s_gate: 32 * 256 * 2 = 16,384 B; hr_sx + hr_sw: 8 * (32 + 256) * 4 = 9,216 B -> 25,600 B
        return 25600u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t LoaderT;
        typedef typename Binding::store_t StoreT;

        constexpr int K = TNX_SUPPORTED_K_OUT;     // 2048
        constexpr int INTER = TNX_SUPPORTED_INTER; // 512
        constexpr int BM = 32;
        constexpr int SUB_N = 2;                   // BM_IN=64 / BM=32
        constexpr int BN = 256;
        constexpr int NSG = 8;
        constexpr int NT = 256;
        constexpr int FG = 256;
        constexpr int KG = K / FG;                 // 8
        constexpr int SG_B = KG;                   // 8
        constexpr int CAP = (BM * BN) / NT;        // 32
        constexpr int OT_ROWS = 16;
        constexpr int GATE_BYTES = BM * BN * 2;    // 16,384 B
        constexpr float FLOOR_S = 1e-20f;
        constexpr float QNAN_F = as_type<float>(0x7FC00000u);

        const uint sgid = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = sgid * 32u + lane;
        const uint tc = LoaderT::load_tcount(b);
        const uint nb_i = uint(INTER / 256);
        const uint ig = QS_BLOCK_IDX_X();
        const uint tile_raw = QS_BLOCK_IDX_Y();
        if (tc == 0u || ig >= nb_i) return;

        const uint tile = tile_raw / uint(SUB_N);
        if (tile >= tc) return;

        const uint4 td = LoaderT::load_tile(b, tile);
        const uint ex = td.y;
        const int sub_off = int((tile_raw % uint(SUB_N)) * uint(BM));
        const int row_start = int(td.x) + sub_off;
        const int tile_rows = metal::min(BM, int(td.z) - sub_off);
        if (tile_rows <= 0) return;

        const int n0 = int(ig) * 256;
        const size_t total_rows = size_t(p.qs__op_total_rows);
        const size_t xs_rows = size_t(p.qs__op_xs_rows);
        const size_t w_ex_off = size_t(ex) * size_t(2 * INTER) * size_t(K);

        using mat_i8_t = metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline>;
        constexpr auto desc_m = mpp::tensor_ops::matmul2d_descriptor(
            BM, BN, FG, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
        mpp::tensor_ops::matmul2d<desc_m, metal::execution_simdgroups<NSG>> op_m;
        auto c0 = op_m.template get_destination_cooperative_tensor<
            decltype(mat_i8_t(LoaderT::xq_ptr(b, 0), metal::dextents<int32_t, 2>(K, BM), metal::array<int32_t, 2>({1, K})).template slice<FG, BM>(0, 0)),
            decltype(mat_i8_t(LoaderT::w_gu_ptr(b, 0), metal::dextents<int32_t, 2>(K, BN), metal::array<int32_t, 2>({1, K})).template slice<FG, BN>(0, 0)),
            int>();

        bool hover = false;
        const ulong hm = qs_coop_s1_held_mask<CAP>(c0, hover);
        const bool hfull = (hm == TNX_FULL_MASK(CAP));

        mat_i8_t tX(
            LoaderT::xq_ptr(b, size_t(row_start) * size_t(K)),
            metal::dextents<int32_t, 2>(K, tile_rows),
            metal::array<int32_t, 2>({1, K}));
        mat_i8_t tWg(
            LoaderT::w_gu_ptr(b, w_ex_off + size_t(n0) * size_t(K)),
            metal::dextents<int32_t, 2>(K, BN),
            metal::array<int32_t, 2>({1, K}));
        mat_i8_t tWu(
            LoaderT::w_gu_ptr(b, w_ex_off + size_t(INTER + n0) * size_t(K)),
            metal::dextents<int32_t, 2>(K, BN),
            metal::array<int32_t, 2>({1, K}));

        threadgroup bfloat* s_gate = reinterpret_cast<threadgroup bfloat*>(smem_raw);
        threadgroup float* hr_sx = reinterpret_cast<threadgroup float*>(smem_raw + GATE_BYTES);
        threadgroup float* hr_sw = hr_sx + SG_B * BM;

        float acc[CAP];
        // 1. Gate pass
        for (int i = int(tid); i < KG * BM; i += NT) {
            const int bk = i / BM;
            const int r = i % BM;
            hr_sx[bk * BM + r] = LoaderT::load_xs(b, size_t(bk) * xs_rows + size_t(row_start + metal::min(r, tile_rows - 1)));
        }
        {
            const int col = int(tid);
            const size_t ws_off = (size_t(ex) * size_t(2 * INTER) + size_t(n0 + col)) * size_t(KG);
            const device float* wsp = LoaderT::ws_gu_ptr(b, ws_off);
            const float4 v0 = *reinterpret_cast<const device float4*>(wsp);
            const float4 v1 = *reinterpret_cast<const device float4*>(wsp + 4u);
            hr_sw[0 * BN + col] = v0.x;
            hr_sw[1 * BN + col] = v0.y;
            hr_sw[2 * BN + col] = v0.z;
            hr_sw[3 * BN + col] = v0.w;
            hr_sw[4 * BN + col] = v1.x;
            hr_sw[5 * BN + col] = v1.y;
            hr_sw[6 * BN + col] = v1.z;
            hr_sw[7 * BN + col] = v1.w;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (int g = 0; g < KG; ++g) {
            const threadgroup float* sxb = hr_sx + g * BM;
            const threadgroup float* swb = hr_sw + g * BN;
            auto sa = tX.template slice<FG, BM>(g * FG, 0);
            auto sbg = tWg.template slice<FG, BN>(g * FG, 0);
            op_m.run(sa, sbg, c0);
            if (g == 0) {
                if (hfull) {
                    #pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) acc[i] = float(c0[i]) * (sxb[r_c] * swb[n_c]);
                } else {
                    #pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) acc[i] = float(c0[i]) * (sxb[r_c] * swb[n_c]);
                }
            } else {
                if (hfull) {
                    #pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) acc[i] = metal::fma(float(c0[i]), sxb[r_c] * swb[n_c], acc[i]);
                } else {
                    #pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) acc[i] = metal::fma(float(c0[i]), sxb[r_c] * swb[n_c], acc[i]);
                }
            }
        }
        if (hfull) {
            #pragma clang loop unroll(full)
            TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))] = bfloat(acc[i]);
        } else {
            #pragma clang loop unroll(full)
            TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))] = bfloat(acc[i]);
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        // 2. Up pass (hr_sx already holds all KG=8 activation scales)
        {
            const int col = int(tid);
            const size_t ws_off = (size_t(ex) * size_t(2 * INTER) + size_t(INTER + n0 + col)) * size_t(KG);
            const device float* wsp = LoaderT::ws_gu_ptr(b, ws_off);
            const float4 v0 = *reinterpret_cast<const device float4*>(wsp);
            const float4 v1 = *reinterpret_cast<const device float4*>(wsp + 4u);
            hr_sw[0 * BN + col] = v0.x;
            hr_sw[1 * BN + col] = v0.y;
            hr_sw[2 * BN + col] = v0.z;
            hr_sw[3 * BN + col] = v0.w;
            hr_sw[4 * BN + col] = v1.x;
            hr_sw[5 * BN + col] = v1.y;
            hr_sw[6 * BN + col] = v1.z;
            hr_sw[7 * BN + col] = v1.w;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (int g = 0; g < KG; ++g) {
            const threadgroup float* sxb = hr_sx + g * BM;
            const threadgroup float* swb = hr_sw + g * BN;
            auto sa = tX.template slice<FG, BM>(g * FG, 0);
            auto sbu = tWu.template slice<FG, BN>(g * FG, 0);
            op_m.run(sa, sbu, c0);
            if (g == 0) {
                if (hfull) {
                    #pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) acc[i] = float(c0[i]) * (sxb[r_c] * swb[n_c]);
                } else {
                    #pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) acc[i] = float(c0[i]) * (sxb[r_c] * swb[n_c]);
                }
            } else {
                if (hfull) {
                    #pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) acc[i] = metal::fma(float(c0[i]), sxb[r_c] * swb[n_c], acc[i]);
                } else {
                    #pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) acc[i] = metal::fma(float(c0[i]), sxb[r_c] * swb[n_c], acc[i]);
                }
            }
        }

        if (hfull) {
            #pragma clang loop unroll(full)
            TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
                const float gv = float(s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))]);
                acc[i] = hover ? QNAN_F : (metal::fast::divide(gv, 1.0f + metal::fast::exp(-gv)) * acc[i]);
            }
        } else {
            #pragma clang loop unroll(full)
            TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
                const float gv = float(s_gate[r_c * BN + (n_c ^ ((r_c & 7) << 3))]);
                acc[i] = hover ? QNAN_F : (metal::fast::divide(gv, 1.0f + metal::fast::exp(-gv)) * acc[i]);
            }
        }

        // 3. Epilogue: transpose OT_ROWS=16 through smem -> SplitMix64 + FWHT-256 + block-256 INT8 quant
        threadgroup float* s_ot = reinterpret_cast<threadgroup float*>(smem_raw);
        for (int rb = 0; rb < BM; rb += OT_ROWS) {
            if (rb >= tile_rows) break;
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (hfull) {
                #pragma clang loop unroll(full)
                TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
                    const int lr = r_c - rb;
                    if (lr >= 0 && lr < OT_ROWS) {
                        s_ot[lr * 256 + (((n_c & 7) << 5) | (n_c >> 3))] = acc[i];
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
                    const int lr = r_c - rb;
                    if (lr >= 0 && lr < OT_ROWS) {
                        s_ot[lr * 256 + (((n_c & 7) << 5) | (n_c >> 3))] = acc[i];
                    }
                }
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            constexpr int EP_IT = (OT_ROWS + NSG - 1) / NSG;
            for (int r_sub = 0; r_sub < EP_IT; ++r_sub) {
                const int lr = r_sub * NSG + int(sgid);
                if (lr < OT_ROWS) {
                    const int row_l = rb + lr;
                    if (row_l < tile_rows) {
                        const int r_g = row_start + row_l;
                        const int col0 = int(lane) * 8;
                        const uint smask = tnx_sign_mask8(size_t(n0) + size_t(col0));
                        float4 v0, v1;
                        #pragma clang loop unroll(full)
                        for (int r = 0; r < 4; ++r) {
                            const float x0 = s_ot[lr * 256 + r * 32 + int(lane)];
                            v0[r] = ((smask >> uint(r)) & 1u) != 0u ? -x0 : x0;
                            const float x1 = s_ot[lr * 256 + (4 + r) * 32 + int(lane)];
                            v1[r] = ((smask >> uint(4 + r)) & 1u) != 0u ? -x1 : x1;
                        }
                        ::qs_hooks::tnx_hc_fwht256_scaled_f4(v0, v1, lane);
                        const float t = metal::fast::max(
                            metal::fast::max(
                                metal::fast::max(metal::fast::abs(v0.x), metal::fast::abs(v0.y)),
                                metal::fast::max(metal::fast::abs(v0.z), metal::fast::abs(v0.w))),
                            metal::fast::max(
                                metal::fast::max(metal::fast::abs(v1.x), metal::fast::abs(v1.y)),
                                metal::fast::max(metal::fast::abs(v1.z), metal::fast::abs(v1.w))));
                        const float a = metal::simd_max(t);
                        const float sv = hover ? QNAN_F : metal::fast::max(metal::precise::divide(a, 127.0f), FLOOR_S);
                        const float inv = metal::precise::divide(1.0f, sv);
                        char4 q0, q1;
                        #pragma clang loop unroll(full)
                        for (int r = 0; r < 4; ++r) {
                            q0[r] = char(metal::fast::clamp(metal::fast::rint(v0[r] * inv), -127.0f, 127.0f));
                            q1[r] = char(metal::fast::clamp(metal::fast::rint(v1[r] * inv), -127.0f, 127.0f));
                        }
                        StoreT::store_q8(
                            b,
                            size_t(r_g) * size_t(INTER) + size_t(n0 + col0),
                            uint2(as_type<uint>(q0), as_type<uint>(q1)));
                        if (lane == 0u) {
                            StoreT::store_s(b, size_t(ig) * total_rows + size_t(r_g), sv);
                        }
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

#endif // QS_MOE_COOP_STAGE1_PRE_B256_CORE_QKH_HPP
