// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Hyper-Connection Small-M Split-K NAX Down GEMM Core
// (`HcSmallMDownSplitKCore`, `HC_MODE == 22`, `PART_F16 == 1`).
//
// Exact 0-ULP KGDAG port of `src/qwen4/hc.metal` `HC_MODE == 22` (`PART_F16 = 1`):
//   - L268 `tnx_hc_smallm_down_splitk_f16` (`K=8192, BM=64, BN=32, NSG=4, SPLIT_K=16`)
//   - L269 `tnx_hc_smallm_down_splitk_f16` (`K=8192, BM=64, BN=32, NSG=4, SPLIT_K=8`)
//   - L307 `tnx_hc_smallm_down_splitk_f16` (`K=8192, BM=32, BN=32, NSG=4, SPLIT_K=16`)
//
// Runtime `split_k` (`1 <= split_k <= K/256`) lets two graphs (`bm32`, `bm64`) cover all
// split factors (`SPLIT_K in {4, 8, 16, ...}`) with identical arithmetic and 0 private spills.

#ifndef QS_HC_SMALLM_DOWN_SPLITK_CORE_QKH_HPP
#define QS_HC_SMALLM_DOWN_SPLITK_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#if !defined(TNX_HC_COUNT) || !defined(TNX_HC_HIDDEN) || !defined(TNX_HC_N_DOWN)
#error "TNX_HC_{COUNT,HIDDEN,N_DOWN} must be defined by turbonax-fusion-gen from groups/hc/src/graphs.zig"
#endif

static_assert((TNX_HC_COUNT * TNX_HC_HIDDEN) == 8192 && TNX_HC_N_DOWN == 256, "HcSmallMDownSplitKCore serves K=8192, N_DOWN=256");

namespace qs_hooks {

template <int Bm, int Bn, int Nsg, int SplitK = 0>
struct HcSmallMDownSplitKLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR int kBm = Bm;
    QS_STATIC_CONSTEXPR int kBn = Bn;
    QS_STATIC_CONSTEXPR int kNsg = Nsg;
    QS_STATIC_CONSTEXPR int kSplitK = SplitK;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return float(ctx.qs__op_xq[(size_t)ctx.row_idx * (size_t)(TNX_HC_COUNT * TNX_HC_HIDDEN) + (size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Params>
    static QS_DEVICE QS_FORCEINLINE int getSplitK(QS_PARAM_REF(Params) p) {
        if constexpr (SplitK > 0) {
            (void)p;
            return SplitK;
        } else {
            return int(p.qs__op_split_k);
        }
    }
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* xqPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device int8_t*>(b.qs__op_xq);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* xsPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_xs);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* downQPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device int8_t*>(b.qs__op_down_q);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device float* downSPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device float*>(b.qs__op_down_s);
    }
#endif
};

template <int Bm, int Bn>
struct HcSmallMDownSplitKF16Store {
    QS_STATIC_CONSTEXPR int kBm = Bm;
    QS_STATIC_CONSTEXPR int kBn = Bn;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device half* downPartPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device half*>(b.qs__op_down_part);
    }
#endif
};

struct HcSmallMDownSplitKBm32Bn32Nsg4Loader      { typedef HcSmallMDownSplitKLoader<32,  32, 4, 0>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcSmallMDownSplitKBm64Bn32Nsg4Loader      { typedef HcSmallMDownSplitKLoader<64,  32, 4, 0>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcSmallMDownSplitKBm128Bn32Nsg4Loader     { typedef HcSmallMDownSplitKLoader<128, 32, 4, 0>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcSmallMDownSplitKBm32Bn32Nsg4Sk16Loader  { typedef HcSmallMDownSplitKLoader<32,  32, 4, 16> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcSmallMDownSplitKBm64Bn32Nsg4Sk16Loader  { typedef HcSmallMDownSplitKLoader<64,  32, 4, 16> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcSmallMDownSplitKBm128Bn32Nsg4Sk16Loader { typedef HcSmallMDownSplitKLoader<128, 32, 4, 16> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcSmallMDownSplitKBm64Bn32Nsg4Sk8Loader   { typedef HcSmallMDownSplitKLoader<64,  32, 4, 8>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcSmallMDownSplitKBm32Bn32F16Store        { typedef HcSmallMDownSplitKF16Store<32,  32>      Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };
struct HcSmallMDownSplitKBm64Bn32F16Store        { typedef HcSmallMDownSplitKF16Store<64,  32>      Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };
struct HcSmallMDownSplitKBm128Bn32F16Store       { typedef HcSmallMDownSplitKF16Store<128, 32>      Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };

} // namespace qs_hooks

namespace qs_cores {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
template <int CAP, typename C>
static QS_DEVICE QS_FORCEINLINE ulong qs_hc22_held_mask(thread C& c, thread bool& over) {
    static_assert(CAP <= 64, "one bit an element");
    over = over || short(c.get_capacity()) > CAP;
    ulong m = 0;
#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; i++) m |= tnx_held(c, i) ? (1ul << i) : 0ul;
    return m;
}
#endif

struct HcSmallMDownSplitKCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return (4u * Binding::in_t::Impl::kBm + 4u * Binding::in_t::Impl::kBn) * 4u;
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
        constexpr int BM = Loader::kBm;
        constexpr int BN = Loader::kBn;
        constexpr int NSG = Loader::kNsg;
        constexpr int K = TNX_HC_COUNT * TNX_HC_HIDDEN;
        constexpr int N_DOWN = TNX_HC_N_DOWN;
        constexpr int FB = 256;
        constexpr int NB = K / FB; // 32
        constexpr int NT = 32 * NSG;
        constexpr int CAP = (BM * BN) / NT;
        static_assert(CAP <= 64, "HcSmallMDownSplitKCore CAP must fit in ulong");
        constexpr int MAX_SG_B = 4;
        constexpr int XS_SLOT = MAX_SG_B * BM;

        const int m_rows = int(p.qs__op_m_rows);
        const int split_k = Loader::getSplitK(p);
        const int n0 = int(QS_BLOCK_IDX_X()) * BN;
        const int m0 = int(QS_BLOCK_IDX_Y()) * BM;
        const int sk_idx = int(QS_BLOCK_IDX_Z());
        const int m_live = metal::min(BM, m_rows - m0);
        if (m_live <= 0 || n0 >= N_DOWN || sk_idx >= split_k) return;

        const int g_begin = (NB * sk_idx) / split_k;
        const int g_end = (NB * (sk_idx + 1)) / split_k;
        const uint tid = QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID();

        const device int8_t* xq = Loader::xqPtr(b);
        const device float* xs = Loader::xsPtr(b);
        const device int8_t* down_q = Loader::downQPtr(b);
        const device float* down_s = Loader::downSPtr(b);
        device half* down_part = Store::downPartPtr(b);

        using a_tensor_t = metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline>;
        using w_tensor_t = metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline>;
        a_tensor_t tX(
            const_cast<device int8_t*>(xq) + size_t(m0) * size_t(K),
            metal::dextents<int32_t, 2>(K, m_live),
            metal::array<int32_t, 2>({1, K}));
        w_tensor_t tW(
            const_cast<device int8_t*>(down_q) + size_t(n0) * size_t(K),
            metal::dextents<int32_t, 2>(K, BN),
            metal::array<int32_t, 2>({1, K}));

        constexpr auto desc_m = matmul2d_descriptor(BM, BN, FB, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
        auto a0 = tX.template slice<FB, BM>(0, 0);
        auto b0 = tW.template slice<FB, BN>(0, 0);
        auto cT = op_m.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int32_t>();

        bool hover = false;
        const ulong hm = qs_hc22_held_mask<CAP>(cT, hover);
        const bool all_held = (hm == TNX_FULL_MASK(CAP));

        float acc[CAP];
        #pragma clang loop unroll(full)
        for (short i_ = 0; i_ < CAP; ++i_) acc[i_] = 0.0f;

        threadgroup float* xs_t = reinterpret_cast<threadgroup float*>(smem_raw);
        threadgroup float* ws_t = xs_t + XS_SLOT;

        const bool xs_vec4 = ((m_rows & 3) == 0) && ((m0 & 3) == 0) && (m0 + BM <= m_rows);
        for (int g0 = g_begin; g0 < g_end; g0 += MAX_SG_B) {
            if (g0 > g_begin) metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            const int cnt = metal::min(MAX_SG_B, g_end - g0);
            if (xs_vec4) {
                constexpr int XM4 = BM / 4;
                for (int idx = int(tid); idx < cnt * XM4; idx += NT) {
                    const int b_l = idx / XM4;
                    const int r4_l = idx % XM4;
                    *reinterpret_cast<threadgroup float4*>(xs_t + b_l * BM + r4_l * 4) =
                        *reinterpret_cast<const device float4*>(xs + size_t(g0 + b_l) * size_t(m_rows) + size_t(m0 + r4_l * 4));
                }
            } else {
                for (int idx = int(tid); idx < cnt * BM; idx += NT) {
                    const int b_l = idx / BM;
                    const int r_l = idx % BM;
                    xs_t[b_l * BM + r_l] = float(xs[size_t(g0 + b_l) * size_t(m_rows) + size_t(metal::min(m0 + r_l, m_rows - 1))]);
                }
            }
            constexpr int WN4 = BN / 4;
            for (int idx = int(tid); idx < cnt * WN4; idx += NT) {
                const int b_l = idx / WN4;
                const int c4_l = idx % WN4;
                *reinterpret_cast<threadgroup float4*>(ws_t + b_l * BN + c4_l * 4) =
                    *reinterpret_cast<const device float4*>(down_s + size_t(g0 + b_l) * size_t(N_DOWN) + size_t(n0) + size_t(c4_l * 4));
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (int b_l = 0; b_l < cnt; ++b_l) {
                const int g_cur = g0 + b_l;
                auto sa = tX.template slice<FB, BM>(g_cur * FB, 0);
                auto sb = tW.template slice<FB, BN>(g_cur * FB, 0);
                op_m.run(sa, sb, cT);
                const threadgroup float* xsb = xs_t + b_l * BM;
                const threadgroup float* wsb = ws_t + b_l * BN;
                if (all_held) {
                    #pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(CAP, cT, i_, r_c, n_c) {
                        acc[i_] = metal::fma(float(cT[i_]), xsb[r_c] * wsb[n_c], acc[i_]);
                    }
                } else {
                    #pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(hm, CAP, cT, i_, r_c, n_c) {
                        acc[i_] = metal::fma(float(cT[i_]), xsb[r_c] * wsb[n_c], acc[i_]);
                    }
                }
            }
        }

        if (hover) {
            #pragma clang loop unroll(full)
            for (short i_ = 0; i_ < CAP; ++i_) acc[i_] = TNX_NAN;
        }

        auto dT = op_m.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), half>();
        if (all_held) {
            #pragma clang loop unroll(full)
            for (short i_ = 0; i_ < CAP; ++i_) dT[i_] = half(acc[i_]);
        } else {
            #pragma clang loop unroll(full)
            TNX_FOR_HELD_IN_V(hm, CAP, i_) dT[i_] = half(acc[i_]);
        }
        if (hover) TNX_FOR_HELD_V(dT, i_) dT[i_] = half(TNX_NAN);

        if (m_live == BM) {
            metal::tensor<device half, metal::dextents<int32_t, 2>, metal::tensor_inline> tC(
                down_part + (size_t(sk_idx) * size_t(m_rows) + size_t(m0)) * size_t(N_DOWN) + size_t(n0),
                metal::dextents<int32_t, 2>(BN, BM),
                metal::array<int32_t, 2>({1, N_DOWN}));
            dT.store(tC);
        } else {
            if (all_held) {
                #pragma clang loop unroll(full)
                TNX_FOR_ALL_IN(CAP, cT, i_, r_c, n_c) {
                    if (r_c < m_live) {
                        down_part[(size_t(sk_idx) * size_t(m_rows) + size_t(m0 + r_c)) * size_t(N_DOWN) + size_t(n0 + n_c)] = half(acc[i_]);
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                TNX_FOR_HELD_IN(hm, CAP, cT, i_, r_c, n_c) {
                    if (r_c < m_live) {
                        down_part[(size_t(sk_idx) * size_t(m_rows) + size_t(m0 + r_c)) * size_t(N_DOWN) + size_t(n0 + n_c)] = half(acc[i_]);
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

#endif // QS_HC_SMALLM_DOWN_SPLITK_CORE_QKH_HPP
