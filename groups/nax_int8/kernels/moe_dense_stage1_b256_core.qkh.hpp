// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Dense Stage-1 HINT8 B256F NAX GEMM + SwiGLU + FWHT-256 + INT8 Quant Core
// (`MoeDenseStage1SwigluQuantB256Core`).
//
// Exact 0-ULP equivalence with verbatim `src/w8a8/hint8_moe_fused.metal` (`FUSED_MOE_MODE == 18`,
// `hint8_moe_dense_stage1_swiglu_quant_b256`, `L142`: `K=2048, INTER=512, BM=32, BN=256, NSG=8, SGB=4`):
//   XQ    [M, 2048]  int8
//   W_GU  [1024, 2048] int8 (rows 0..511 = shared_gate, rows 512..1023 = shared_up)
//   XS    [8, M]     float32
//   WS_GU [8, 1024]  float32
// -> ACT_Q [M, 512] int8, ACT_S [2, M] float32 (ready for `shared_down` `dense_fold` [2048, 512]).
//
// Composable KGDAG slots (zero direct buffer accesses in core, zero duplicated FWHT/sign math):
//   - `Binding::in_t` mid      (`MoeDenseStage1Loader`): owns geometry & scale/tensor accessors
//   - `Binding::in_t` epilogue (`Fwht256TransformHook` from `nax_int8/fwht256_row_core.qkh.hpp`)
//   - `Binding::store_t`       (`MoeDenseStage1QuantStore`): writes `act_q` (`uint2`) and `act_s`
//
// Grid: `(ceilDiv(M, 32) * 2, 1, 1)` threadgroups, Threadgroup: `(256, 1, 1)`.
// SMEM: `8,704 B` (`max(4 * (32 + 512) * 4 = 8704, 8 * 256 * 4 = 8192)`), `.mlx_safe`.

#ifndef QS_MOE_DENSE_STAGE1_B256_CORE_QKH_HPP
#define QS_MOE_DENSE_STAGE1_B256_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

#ifndef TNX_SUPPORTED_K_OUT
#error "TNX_SUPPORTED_K_OUT must be defined by turbonax-fusion-gen from graphs.SUPPORTED_K_OUT"
#endif
#ifndef TNX_SUPPORTED_INTER
#error "TNX_SUPPORTED_INTER must be defined by turbonax-fusion-gen from graphs.SUPPORTED_INTER"
#endif

static_assert(TNX_SUPPORTED_K_OUT == 2048, "MoeDenseStage1SwigluQuantB256Core requires K == 2048");
static_assert(TNX_SUPPORTED_INTER == 512, "MoeDenseStage1SwigluQuantB256Core requires INTER == 512");

namespace qs_hooks {

struct MoeDenseStage1Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kK = TNX_SUPPORTED_K_OUT;
    QS_STATIC_CONSTEXPR int kInter = TNX_SUPPORTED_INTER;
    QS_STATIC_CONSTEXPR int kBM = 32;
    QS_STATIC_CONSTEXPR int kBN = 256;
    QS_STATIC_CONSTEXPR int kNSG = 8;
    QS_STATIC_CONSTEXPR int kSGB = 4;
    QS_STATIC_CONSTEXPR int kFG = 256;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_xq[(size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int8_t* xq_ptr(QS_CONST_REF(Bindings) b) {
        return const_cast<device int8_t*>(b.qs__op_xq);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int8_t* wgu_ptr(QS_CONST_REF(Bindings) b) {
        return const_cast<device int8_t*>(b.qs__op_w_gu);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_xs(QS_CONST_REF(Bindings) b, int g, int row, int m_rows) {
        const int r_clamped = (row < m_rows) ? row : (m_rows - 1);
        return b.qs__op_xs[size_t(g) * size_t(m_rows) + size_t(r_clamped)];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_ws_gu(QS_CONST_REF(Bindings) b, int g, int col) {
        return b.qs__op_ws_gu[size_t(g) * size_t(2 * kInter) + size_t(col)];
    }
#endif
};

struct MoeDenseStage1QuantStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(qs_i8 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_act_q[(size_t)ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_q8_and_scale(
        QS_CONST_REF(Bindings) b,
        int out_row,
        int g_inter,
        int k0,
        int m_rows,
        uint lane,
        uint2 q8,
        float sv
    ) {
        *(device uint2*)(b.qs__op_act_q + size_t(out_row) * size_t(TNX_SUPPORTED_INTER) + size_t(k0)) = q8;
        if (lane == 0u) {
            b.qs__op_act_s[size_t(g_inter) * size_t(m_rows) + size_t(out_row)] = sv;
        }
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename T>
struct qs_dense_s1_unwrap_in {
    typedef T loader_t;
    typedef ::qs_hooks::Fwht256TransformHook fwht_t;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_dense_s1_unwrap_in<::QsChain<Pro, Mid, Epi>> {
    typedef Mid loader_t;
    typedef Epi fwht_t;
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
template <int CAP, typename CoopT>
static QS_DEVICE QS_FORCEINLINE ulong qs_dense_s1_held_mask(thread CoopT& c, thread bool& over) {
    over = over || (short(c.get_capacity()) > CAP);
    ulong m = 0ul;
#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; ++i) {
        m |= tnx_held(c, i) ? (1ul << i) : 0ul;
    }
    return m;
}
#endif

struct MoeDenseStage1SwigluQuantB256Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        // max(SGB * (BM + 2*BN) * 4 = 8704, OT_ROWS * 256 * 4 = 8192)
        return 8704u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace mpp::tensor_ops;
        typedef typename qs_dense_s1_unwrap_in<typename Binding::in_t>::loader_t Loader;
        typedef typename qs_dense_s1_unwrap_in<typename Binding::in_t>::fwht_t FwhtHook;
        typedef typename Binding::store_t Store;

        constexpr int K = Loader::kK;
        constexpr int INTER = Loader::kInter;
        constexpr int BM = Loader::kBM;
        constexpr int BN = Loader::kBN;
        constexpr int NSG = Loader::kNSG;
        constexpr int NT = 32 * NSG;
        constexpr int FG = Loader::kFG;
        constexpr int KG = K / FG;
        constexpr int SG_B = (KG < Loader::kSGB) ? KG : Loader::kSGB;
        constexpr int CAP = (BM * BN) / NT; // 32 * 256 / 256 = 32
        constexpr int OT_ROWS = (NSG < BM) ? NSG : BM; // 8
        constexpr float FLOOR_S = 1e-20f;
        constexpr float QNAN_VAL = as_type<float>(0x7fc00000u);

        const uint sgid = qs_sgi;
        const uint lane = qs_lane;
        const uint tid = sgid * 32u + lane;

        const int M = int(p.qs__op_m_rows);
        constexpr int NB_I = INTER / 256; // 2
        const int t_idx = int(qs_tgid3.x);
        const int tm = t_idx / NB_I;
        const int g_inter = t_idx % NB_I;
        const int m0 = tm * BM;
        const int n_base = g_inter * 256;
        const int tile_rows = (M - m0 < BM) ? (M - m0) : BM;
        if (m0 >= M || n_base >= INTER || tile_rows <= 0) return;

        metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline> tX(
            Loader::xq_ptr(b) + size_t(m0) * size_t(K),
            metal::dextents<int32_t, 2>(K, tile_rows),
            metal::array<int32_t, 2>({ 1, K }));
        metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline> tWg(
            Loader::wgu_ptr(b) + size_t(n_base) * size_t(K),
            metal::dextents<int32_t, 2>(K, BN),
            metal::array<int32_t, 2>({ 1, K }));
        metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline> tWu(
            Loader::wgu_ptr(b) + size_t(INTER + n_base) * size_t(K),
            metal::dextents<int32_t, 2>(K, BN),
            metal::array<int32_t, 2>({ 1, K }));

        constexpr auto desc_m = matmul2d_descriptor(
            BM, BN, FG, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc_m, metal::execution_simdgroups<NSG>> op_m;
        auto a0 = tX.template slice<FG, BM>(0, 0);
        auto b0 = tWg.template slice<FG, BN>(0, 0);
        auto c0 = op_m.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int>();

        bool hover = false;
        const ulong hm = qs_dense_s1_held_mask<CAP>(c0, hover);
        const bool all_held = (hm == TNX_FULL_MASK(CAP));

        threadgroup float* sx = reinterpret_cast<threadgroup float*>(smem);
        threadgroup float* swg = sx + SG_B * BM;
        threadgroup float* swu = swg + SG_B * BN;

        float acc_g[CAP];
        float acc_u[CAP];
#pragma clang loop unroll(full)
        for (short i_ = 0; i_ < CAP; ++i_) {
            acc_g[i_] = 0.0f;
            acc_u[i_] = 0.0f;
        }

        for (int g0 = 0; g0 < KG; g0 += SG_B) {
            if (g0 > 0) threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            const int cnt = (KG - g0 < SG_B) ? (KG - g0) : SG_B;
            for (int idx = int(tid); idx < cnt * BM; idx += NT) {
                const int bi = idx / BM;
                const int r = idx % BM;
                sx[bi * BM + r] = Loader::load_xs(b, g0 + bi, m0 + r, M);
            }
            for (int idx = int(tid); idx < cnt * BN; idx += NT) {
                const int bi = idx / BN;
                const int col = idx % BN;
                swg[bi * BN + col] = Loader::load_ws_gu(b, g0 + bi, n_base + col);
                swu[bi * BN + col] = Loader::load_ws_gu(b, g0 + bi, INTER + n_base + col);
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            for (int bi = 0; bi < cnt; ++bi) {
                const int g = g0 + bi;
                auto sA = tX.template slice<FG, BM>(g * FG, 0);
                auto sWg = tWg.template slice<FG, BN>(g * FG, 0);
                op_m.run(sA, sWg, c0);
                const threadgroup float* sxb = sx + bi * BM;
                const threadgroup float* swgb = swg + bi * BN;
                if (all_held) {
#pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(CAP, c0, i_, r_c_, n_c_) {
                        acc_g[i_] = metal::fma(float(c0[i_]), sxb[r_c_] * swgb[n_c_], acc_g[i_]);
                    }
                } else {
#pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(hm, CAP, c0, i_, r_c_, n_c_) {
                        acc_g[i_] = metal::fma(float(c0[i_]), sxb[r_c_] * swgb[n_c_], acc_g[i_]);
                    }
                }
                auto sWu = tWu.template slice<FG, BN>(g * FG, 0);
                op_m.run(sA, sWu, c0);
                const threadgroup float* swub = swu + bi * BN;
                if (all_held) {
#pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(CAP, c0, i_, r_c_, n_c_) {
                        acc_u[i_] = metal::fma(float(c0[i_]), sxb[r_c_] * swub[n_c_], acc_u[i_]);
                    }
                } else {
#pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(hm, CAP, c0, i_, r_c_, n_c_) {
                        acc_u[i_] = metal::fma(float(c0[i_]), sxb[r_c_] * swub[n_c_], acc_u[i_]);
                    }
                }
            }
        }

#pragma clang loop unroll(full)
        for (short i_ = 0; i_ < CAP; ++i_) {
            const float g_val = acc_g[i_];
            acc_g[i_] = hover ? QNAN_VAL : ((g_val / (1.0f + metal::exp(-g_val))) * acc_u[i_]);
        }

        threadgroup float* ot_ = reinterpret_cast<threadgroup float*>(smem);
        for (int h_ = 0; h_ < BM / OT_ROWS; ++h_) {
            if (OT_ROWS * h_ >= tile_rows) break;
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (all_held) {
#pragma clang loop unroll(full)
                TNX_FOR_ALL_IN(CAP, c0, i_, r_c_, n_c_) {
                    const int r_ = r_c_ - OT_ROWS * h_;
                    if (r_ >= 0 && r_ < OT_ROWS) {
                        const int c0_ = n_c_;
                        ot_[r_ * 256 + (((c0_ & 7) << 5) | (c0_ >> 3))] = acc_g[i_];
                    }
                }
            } else {
#pragma clang loop unroll(full)
                TNX_FOR_HELD_IN(hm, CAP, c0, i_, r_c_, n_c_) {
                    const int r_ = r_c_ - OT_ROWS * h_;
                    if (r_ >= 0 && r_ < OT_ROWS) {
                        const int c0_ = n_c_;
                        ot_[r_ * 256 + (((c0_ & 7) << 5) | (c0_ >> 3))] = acc_g[i_];
                    }
                }
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            const int lr_ = int(sgid);
            const int row_ = OT_ROWS * h_ + lr_;
            if (row_ < tile_rows) {
                const int k0_ = n_base + int(lane) * 8;
                const int ot_base = lr_ * 256 + int(lane);
                float v0 = ot_[ot_base + 0 * 32];
                float v1 = ot_[ot_base + 1 * 32];
                float v2 = ot_[ot_base + 2 * 32];
                float v3 = ot_[ot_base + 3 * 32];
                float v4 = ot_[ot_base + 4 * 32];
                float v5 = ot_[ot_base + 5 * 32];
                float v6 = ot_[ot_base + 6 * 32];
                float v7 = ot_[ot_base + 7 * 32];
                FwhtHook::template apply_sign_mask8<INTER>(k0_, v0, v1, v2, v3, v4, v5, v6, v7);
                FwhtHook::fwht256_scaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);
                float t_ = metal::max(metal::max(metal::fabs(v0), metal::fabs(v1)), metal::max(metal::fabs(v2), metal::fabs(v3)));
                t_ = metal::max(t_, metal::max(metal::max(metal::fabs(v4), metal::fabs(v5)), metal::max(metal::fabs(v6), metal::fabs(v7))));
                const float a_ = metal::simd_max(t_);
                const float sv_ = hover ? QNAN_VAL : metal::max(metal::precise::divide(a_, 127.0f), FLOOR_S);
                const float inv_ = metal::precise::divide(1.0f, sv_);
                const char4 q0_(
                    char(metal::clamp(metal::rint(v0 * inv_), -127.0f, 127.0f)),
                    char(metal::clamp(metal::rint(v1 * inv_), -127.0f, 127.0f)),
                    char(metal::clamp(metal::rint(v2 * inv_), -127.0f, 127.0f)),
                    char(metal::clamp(metal::rint(v3 * inv_), -127.0f, 127.0f)));
                const char4 q1_(
                    char(metal::clamp(metal::rint(v4 * inv_), -127.0f, 127.0f)),
                    char(metal::clamp(metal::rint(v5 * inv_), -127.0f, 127.0f)),
                    char(metal::clamp(metal::rint(v6 * inv_), -127.0f, 127.0f)),
                    char(metal::clamp(metal::rint(v7 * inv_), -127.0f, 127.0f)));
                Store::store_q8_and_scale(
                    b, m0 + row_, g_inter, k0_, M, lane, uint2(as_type<uint>(q0_), as_type<uint>(q1_)), sv_);
            }
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_MOE_DENSE_STAGE1_B256_CORE_QKH_HPP
