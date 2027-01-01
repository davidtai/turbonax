// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Hyper-Connection Prefill Up-Mix From-H Core
// (`HcUpMixPrefillFromHCore`) and hooks.
//
// Fused prefill Hyper-Connection Launch 3 (`HC_MODE == 6`, `FROM_H=1`, `QUANT_OUT=0`,
// `WRITE_MIXED=1`, `UP_V2=1`, `Q_USE_HTILE=0`, `UP_FAST=0`, `MT_UP=1`, `UP_EXP2=0`, `UP_VEC4=0`,
// `HC=4`, `HIDDEN=2048`, `BM=32`, `NSG=4`, `BN in {128, 32}`, `HC6_SWZ in {1, 0}`):
//   - Apple10 Metal 4.0 NAX `matmul2d(32, BN, 256)` of `act_q [M, 256]` against `up_q [4, 2048, 256]`
//   - Recomputes `n4 = bf16(bf16(h_cur * inv_rms) * norm_w)` in registers from `h_cur`, `norm_w`, `inv_rms`
//   - Accumulates `mix_acc = fma(fast::divide(1, 1 + fast::exp(-(int32*act_s*up_s))), n4, mix_acc)` across 4 streams
//   - Stores `mixed [1, M, 2048]` bf16 (`mix_acc * 0.25f`) via direct cooperative tensor store.
//
// Exact 0-ULP equivalence with verbatim `src/qwen4/hc.metal` (`HC_MODE == 6`,
// `tnx_hc_up_mix_prefill_from_h` L131 `BN=128, SWZ=1` and L252 `BN=32, SWZ=0`; 260 calls).
//
// Swappable KGDAG slots (zero direct buffer accesses in core):
//   - `Binding::in_t`    (`HcUpMixPrefillLoader<Bn, Swz>`)
//   - `Binding::store_t` (`HcUpMixPrefillStore<Bn>`)
//
// Grid:
//   - `Swz == 1` (`BN=128`): `((HIDDEN / BN) * ceilDiv(M, 32), 1, 1)` threadgroups, TG: `(128, 1, 1)`
//   - `Swz == 0` (`BN=32`):  `(HIDDEN / BN, ceilDiv(M, 32), 1)` threadgroups, TG: `(128, 1, 1)`
// Requires `qs_kernel.h` and `mpp.metal` prepended at build time.

#ifndef QS_HC_UP_MIX_PREFILL_FROM_H_CORE_QKH_HPP
#define QS_HC_UP_MIX_PREFILL_FROM_H_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#if !defined(TNX_HC_COUNT) || !defined(TNX_HC_HIDDEN)
#error "TNX_HC_{COUNT,HIDDEN} must be defined by turbonax-fusion-gen from groups/hc/src/graphs.zig"
#endif

static_assert(TNX_HC_COUNT == 4 && TNX_HC_HIDDEN == 2048, "HcUpMixPrefillFromHCore serves HC=4, HIDDEN=2048");

namespace qs_hooks {

template <int Bn, bool Swz, int Bm = 32, bool Db = false>
struct HcUpMixPrefillLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR int kBm = Bm;
    QS_STATIC_CONSTEXPR int kBn = Bn;
    QS_STATIC_CONSTEXPR bool kSwz = Swz;
    QS_STATIC_CONSTEXPR bool kDb = Db;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_h_cur[(size_t)ctx.row_idx * (size_t)(TNX_HC_COUNT * TNX_HC_HIDDEN) + (size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* actQPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device int8_t*>(b.qs__op_act_q);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device int8_t* upQPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device int8_t*>(b.qs__op_up_q);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* hCurPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_h_cur);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadActS(QS_CONST_REF(Bindings) b, int m_idx) {
        const device float* act_s = reinterpret_cast<const device float*>(b.qs__op_act_s);
        return act_s[m_idx];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadInvRms(QS_CONST_REF(Bindings) b, int m_idx, int s_idx) {
        const device float* inv_rms = reinterpret_cast<const device float*>(b.qs__op_inv_rms);
        return inv_rms[size_t(m_idx) * size_t(TNX_HC_COUNT) + size_t(s_idx)];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float4 loadUpS4(QS_CONST_REF(Bindings) b, int s_idx, int d0, uint c4) {
        const device float* up_s = reinterpret_cast<const device float*>(b.qs__op_up_s);
        return *reinterpret_cast<const device float4*>(up_s + size_t(s_idx) * size_t(TNX_HC_HIDDEN) + size_t(d0) + size_t(c4));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 loadNormW8(QS_CONST_REF(Bindings) b, int s_idx, int d0, uint c8) {
        const device bfloat* norm_w = reinterpret_cast<const device bfloat*>(b.qs__op_norm_w);
        return *reinterpret_cast<const device uint4*>(norm_w + size_t(s_idx) * size_t(TNX_HC_HIDDEN) + size_t(d0) + size_t(c8));
    }
#endif
};

template <int Bn>
struct HcUpMixPrefillStore {
    QS_STATIC_CONSTEXPR int kBn = Bn;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_mixed[(size_t)ctx.row_idx * size_t(TNX_HC_HIDDEN) + (size_t)ctx.col_idx] = qs_f32_to_bf16(v);
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* mixedPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device bfloat*>(b.qs__op_mixed);
    }
#endif
};

struct HcUpMixPrefillBn128Swz1Loader    { typedef HcUpMixPrefillLoader<128, true,  32, false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcUpMixPrefillBn32Swz0Loader     { typedef HcUpMixPrefillLoader<32,  false, 32, false> Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcUpMixPrefillBm64Bn32Swz1DbLoader { typedef HcUpMixPrefillLoader<32, true, 64, true>  Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); } };
struct HcUpMixPrefillBn128Store         { typedef HcUpMixPrefillStore<128>                    Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };
struct HcUpMixPrefillBn32Store          { typedef HcUpMixPrefillStore<32>                     Impl; template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(C) ctx) { return Impl::apply(v, ctx); } };

} // namespace qs_hooks

namespace qs_cores {

template <typename StoreT>
struct qs_hc6_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_hc6_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
// Always-inline held-mask helper (mirrors src/mpp.metal::tnx_held_mask without modifying src/;
// Metal 4.0 AIR lint rejects unintended outlines when mpp.metal's non-always_inline wrapper outlines).
template <int CAP, typename C>
static QS_DEVICE QS_FORCEINLINE ulong qs_hc6_held_mask(thread C& c, thread bool& over) {
    static_assert(CAP <= 64, "one bit an element");
    over = over || short(c.get_capacity()) > CAP;
    ulong m = 0;
#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; i++) m |= tnx_held(c, i) ? (1ul << i) : 0ul;
    return m;
}
#endif

struct HcUpMixPrefillFromHCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        // C_SC = (BM + HC*BM + HC*BN)*4 + (HC*BN)*2
        //   BM=32, BN=128: (32 + 128 + 512)*4 + 512*2 = 2688 + 1024 = 3712 B
        //   BM=32, BN=32:  (32 + 128 + 128)*4 + 128*2 = 1152 + 256  = 1408 B
        //   BM=64, BN=32:  (64 + 256 + 128)*4 + 128*2 = 1792 + 256  = 2048 B
        return (qs_u32(Binding::in_t::Impl::kBm) + 4u * qs_u32(Binding::in_t::Impl::kBm) + 4u * qs_u32(Binding::in_t::Impl::kBn)) * 4u +
               (4u * qs_u32(Binding::in_t::Impl::kBn)) * 2u;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) params,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
        const qs_u32 tg_x = QS_BLOCK_IDX_X();
        const qs_u32 tg_y = QS_BLOCK_IDX_Y();
        const qs_u32 sgid = QS_HW_WARP_ID();
        const qs_u32 lane = QS_HW_LANE_ID();
        using namespace mpp::tensor_ops;
        typedef typename Binding::in_t::Impl Loader;
        typedef typename qs_hc6_unwrap_store<typename Binding::store_t>::type::Impl Store;
        static_assert(Loader::kBn == Store::kBn, "HcUpMixPrefillFromHCore loader/store kBn mismatch");

        constexpr int HC = TNX_HC_COUNT;      // 4
        constexpr int HIDDEN = TNX_HC_HIDDEN; // 2048
        constexpr int BM = Loader::kBm;       // 32 or 64
        constexpr int BN = Loader::kBn;       // 128 or 32
        static_assert(BM == 32 || BM == 64, "HcUpMixPrefillFromHCore serves BM in {32, 64}");
        static_assert(BN == 32 || BN == 128, "HcUpMixPrefillFromHCore serves BN in {32, 128}");
        static_assert((HIDDEN % BN) == 0, "HIDDEN must be divisible by BN");
        constexpr int AK = 256;
        constexpr int NSG = 4;
        constexpr int NT = 32 * NSG;          // 128
        constexpr int CAP = (BM * BN) / NT;   // 32 (BN=128) or 8 (BN=32)
        static_assert(CAP >= 8 && CAP <= 64, "HcUpMixPrefillFromHCore CAP must fit 8..64");
        static_assert(HcUpMixPrefillFromHCore::template smem_bytes<Binding>() <= 32768u, "HcUpMixPrefillFromHCore SMEM exceeds 32 KiB limit");
        constexpr int HC6_TN = HIDDEN / BN;
        constexpr int HC6_SWZ_W = (HC6_TN >= 8) ? 8 : HC6_TN;

        const int M = int(params.qs__op_m_rows);
        const int HC6_TM = (M + BM - 1) / BM;
        int d0;
        int m0;
        if constexpr (Loader::kSwz) {
            const int hc6_tg = int(tg_x);
            const int hc6_blk_n = hc6_tg / (HC6_TM * HC6_SWZ_W);
            const int hc6_rem = hc6_tg % (HC6_TM * HC6_SWZ_W);
            const int hc6_tn = hc6_blk_n * HC6_SWZ_W + (hc6_rem % HC6_SWZ_W);
            const int hc6_tm = hc6_rem / HC6_SWZ_W;
            if (hc6_tn >= HC6_TN || hc6_tm >= HC6_TM) return;
            d0 = hc6_tn * BN;
            m0 = hc6_tm * BM;
        } else {
            d0 = int(tg_x) * BN;
            m0 = int(tg_y) * BM;
        }
        if (m0 >= M || d0 >= HIDDEN) return;
        const int m_live = metal::min(BM, M - m0);
        const uint tid = sgid * 32u + lane;

        threadgroup float* xs_t = reinterpret_cast<threadgroup float*>(smem_raw);
        threadgroup float* ws_t = xs_t + BM;
        threadgroup float* ir_t = ws_t + HC * BN;
        threadgroup bfloat* nw_t = reinterpret_cast<threadgroup bfloat*>(ir_t + HC * BM);

        if (tid < uint(BM)) {
            const int xr = metal::min(int(tid), m_live - 1);
            xs_t[tid] = Loader::loadActS(b, m0 + xr);
        }
        {
            constexpr uint WS_VECS = uint(HC * BN) / 4u;
            constexpr uint WS_VECS_PER_S = uint(BN) / 4u;
            for (uint vi = tid; vi < WS_VECS; vi += uint(NT)) {
                const uint ws_s = vi / WS_VECS_PER_S;
                const uint ws_c = (vi % WS_VECS_PER_S) * 4u;
                *reinterpret_cast<threadgroup float4*>(ws_t + vi * 4u) = Loader::loadUpS4(b, int(ws_s), d0, ws_c);
            }
        }
        for (uint ii = tid; ii < uint(HC * BM); ii += uint(NT)) {
            const int ir_s = int(ii / uint(BM));
            const int ir_r = metal::min(int(ii % uint(BM)), m_live - 1);
            ir_t[ii] = Loader::loadInvRms(b, m0 + ir_r, ir_s);
        }
        {
            constexpr uint NW_VECS = uint(HC * BN) / 8u;
            constexpr uint NW_VECS_PER_S = uint(BN) / 8u;
            for (uint vi = tid; vi < NW_VECS; vi += uint(NT)) {
                const uint nw_s = vi / NW_VECS_PER_S;
                const uint nw_c = (vi % NW_VECS_PER_S) * 8u;
                *reinterpret_cast<threadgroup uint4*>(nw_t + vi * 8u) = Loader::loadNormW8(b, int(nw_s), d0, nw_c);
            }
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        constexpr auto desc_m = matmul2d_descriptor(BM, BN, AK, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
        using a_tensor = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
        using w_tensor = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
        const device int8_t* act_q = Loader::actQPtr(b);
        const device int8_t* up_q = Loader::upQPtr(b);
        const device bfloat* h_src_base = Loader::hCurPtr(b);

        a_tensor tX(
            const_cast<device int8_t*>(act_q) + size_t(m0) * 256u,
            dextents<int32_t, 2>(256, m_live),
            array<int32_t, 2>({1, 256}));
        auto sX = tX.template slice<AK, BM>(0, 0);
        w_tensor tW0(
            const_cast<device int8_t*>(up_q) + size_t(d0) * 256u,
            dextents<int32_t, 2>(256, BN),
            array<int32_t, 2>({1, 256}));
        auto sW0 = tW0.template slice<AK, BN>(0, 0);
        auto cT = op_m.template get_destination_cooperative_tensor<decltype(sX), decltype(sW0), int>();

        bool hover = false;
        const ulong hm = qs_hc6_held_mask<CAP>(cT, hover);
        const bool all_held = (hm == TNX_FULL_MASK(CAP));
        const bool all_live = all_held && (m_live == BM);

        ulong live_mask = 0ul;
        if (!all_live) {
            if (all_held) {
                #pragma clang loop unroll(full)
                TNX_FOR_ALL_IN(CAP, cT, i, r_c, n_c) {
                    (void)n_c;
                    if (r_c < m_live) live_mask |= (1ul << i);
                }
            } else {
                #pragma clang loop unroll(full)
                TNX_FOR_HELD_IN(hm, CAP, cT, i, r_c, n_c) {
                    (void)n_c;
                    if (r_c < m_live) live_mask |= (1ul << i);
                }
            }
        }

        float mix_acc[CAP];
        #pragma clang loop unroll(full)
        for (short i = 0; i < CAP; ++i) mix_acc[i] = 0.0f;

        #define TNX_HC6_MIX_ONE(h_val_expr_, r_idx_, col_idx_, idx_i_)                              \
          do {                                                                                      \
            const bfloat h_val_ = (h_val_expr_);                                                    \
            const float u_val_ = float(cT[idx_i_]) * xs_t[r_idx_] * ws_s_ptr[col_idx_];             \
            const float sig_ = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-u_val_));         \
            const float n_norm_ = float(bfloat(float(h_val_) * ir_s_ptr[r_idx_]));                  \
            const float n_v_ = float(bfloat(n_norm_ * float(nw_s_ptr[col_idx_])));                  \
            mix_acc[idx_i_] = metal::fma(sig_, n_v_, mix_acc[idx_i_]);                              \
          } while (0)

        if constexpr (Loader::kDb && CAP <= 32) {
            if (m_live == BM) {
                auto hT_0 = op_m.template get_destination_cooperative_tensor<decltype(sX), decltype(sW0), bfloat>();
                auto hT_1 = op_m.template get_destination_cooperative_tensor<decltype(sX), decltype(sW0), bfloat>();
                {
                    const device bfloat* h_s0_base = h_src_base + size_t(m0) * size_t(HC) * size_t(HIDDEN) + size_t(d0);
                    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tH0(
                        const_cast<device bfloat*>(h_s0_base),
                        dextents<int32_t, 2>(BN, BM),
                        array<int32_t, 2>({1, HC * HIDDEN}));
                    hT_0.load(tH0);
                }
                #define TNX_HC6_DB_STEP(h_cur_, h_nxt_)                                                         \
                  do {                                                                                          \
                    if (s + 1 < HC) {                                                                           \
                      const device bfloat* h_nxt_base =                                                         \
                          h_src_base + (size_t(m0) * size_t(HC) + size_t(s + 1)) * size_t(HIDDEN) + size_t(d0); \
                      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tH_nxt(                        \
                          const_cast<device bfloat*>(h_nxt_base),                                               \
                          dextents<int32_t, 2>(BN, BM),                                                         \
                          array<int32_t, 2>({1, HC * HIDDEN}));                                                 \
                      (h_nxt_).load(tH_nxt);                                                                    \
                    }                                                                                           \
                    w_tensor tW(                                                                                \
                        const_cast<device int8_t*>(up_q) + (size_t(s) * size_t(HIDDEN) + size_t(d0)) * 256u,    \
                        dextents<int32_t, 2>(256, BN),                                                          \
                        array<int32_t, 2>({1, 256}));                                                           \
                    auto sW = tW.template slice<AK, BN>(0, 0);                                                  \
                    op_m.run(sX, sW, cT);                                                                       \
                    const threadgroup float* ws_s_ptr = ws_t + s * BN;                                          \
                    const threadgroup float* ir_s_ptr = ir_t + s * BM;                                          \
                    const threadgroup bfloat* nw_s_ptr = nw_t + s * BN;                                         \
                    if (all_held) {                                                                             \
                      _Pragma("clang loop unroll(full)")                                                        \
                      TNX_FOR_ALL_IN(CAP, cT, i, r, col) {                                                      \
                        TNX_HC6_MIX_ONE((h_cur_)[i], r, col, i);                                                \
                      }                                                                                         \
                    } else {                                                                                    \
                      _Pragma("clang loop unroll(full)")                                                        \
                      TNX_FOR_HELD_IN(hm, CAP, cT, i, r, col) {                                                 \
                        TNX_HC6_MIX_ONE((h_cur_)[i], r, col, i);                                                \
                      }                                                                                         \
                    }                                                                                           \
                  } while (0)
                for (int s = 0; s < HC; ++s) {
                    if ((s & 1) == 0) {
                        TNX_HC6_DB_STEP(hT_0, hT_1);
                    } else {
                        TNX_HC6_DB_STEP(hT_1, hT_0);
                    }
                }
                #undef TNX_HC6_DB_STEP
            } else {
                for (int s = 0; s < HC; ++s) {
                    const device bfloat* h_s_base = h_src_base + (size_t(m0) * size_t(HC) + size_t(s)) * size_t(HIDDEN) + size_t(d0);
                    bfloat h_reg[CAP];
                    #pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(live_mask, CAP, cT, i, r, col) {
                        h_reg[i] = h_s_base[size_t(r) * size_t(HC * HIDDEN) + size_t(col)];
                    }

                    w_tensor tW(
                        const_cast<device int8_t*>(up_q) + (size_t(s) * size_t(HIDDEN) + size_t(d0)) * 256u,
                        dextents<int32_t, 2>(256, BN),
                        array<int32_t, 2>({1, 256}));
                    auto sW = tW.template slice<AK, BN>(0, 0);
                    op_m.run(sX, sW, cT);

                    const threadgroup float* ws_s_ptr = ws_t + s * BN;
                    const threadgroup float* ir_s_ptr = ir_t + s * BM;
                    const threadgroup bfloat* nw_s_ptr = nw_t + s * BN;
                    #pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(live_mask, CAP, cT, i, r, col) {
                        TNX_HC6_MIX_ONE(h_reg[i], r, col, i);
                    }
                }
            }
        } else {
        for (int s = 0; s < HC; ++s) {
            const device bfloat* h_s_base = h_src_base + (size_t(m0) * size_t(HC) + size_t(s)) * size_t(HIDDEN) + size_t(d0);
            if (m_live == BM) {
                auto hT = op_m.template get_destination_cooperative_tensor<decltype(sX), decltype(sW0), bfloat>();
                tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tH(
                    const_cast<device bfloat*>(h_s_base),
                    dextents<int32_t, 2>(BN, BM),
                    array<int32_t, 2>({1, HC * HIDDEN}));
                hT.load(tH);

                w_tensor tW(
                    const_cast<device int8_t*>(up_q) + (size_t(s) * size_t(HIDDEN) + size_t(d0)) * 256u,
                    dextents<int32_t, 2>(256, BN),
                    array<int32_t, 2>({1, 256}));
                auto sW = tW.template slice<AK, BN>(0, 0);
                op_m.run(sX, sW, cT);

                const threadgroup float* ws_s_ptr = ws_t + s * BN;
                const threadgroup float* ir_s_ptr = ir_t + s * BM;
                const threadgroup bfloat* nw_s_ptr = nw_t + s * BN;
                if (all_held) {
                    #pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(CAP, cT, i, r, col) {
                        TNX_HC6_MIX_ONE(hT[i], r, col, i);
                    }
                } else {
                    #pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(hm, CAP, cT, i, r, col) {
                        TNX_HC6_MIX_ONE(hT[i], r, col, i);
                    }
                }
            } else {
                bfloat h_reg[CAP];
                #pragma clang loop unroll(full)
                TNX_FOR_HELD_IN(live_mask, CAP, cT, i, r, col) {
                    h_reg[i] = h_s_base[size_t(r) * size_t(HC * HIDDEN) + size_t(col)];
                }

                w_tensor tW(
                    const_cast<device int8_t*>(up_q) + (size_t(s) * size_t(HIDDEN) + size_t(d0)) * 256u,
                    dextents<int32_t, 2>(256, BN),
                    array<int32_t, 2>({1, 256}));
                auto sW = tW.template slice<AK, BN>(0, 0);
                op_m.run(sX, sW, cT);

                const threadgroup float* ws_s_ptr = ws_t + s * BN;
                const threadgroup float* ir_s_ptr = ir_t + s * BM;
                const threadgroup bfloat* nw_s_ptr = nw_t + s * BN;
                #pragma clang loop unroll(full)
                TNX_FOR_HELD_IN(live_mask, CAP, cT, i, r, col) {
                    TNX_HC6_MIX_ONE(h_reg[i], r, col, i);
                }
            }
        }
        }
        #undef TNX_HC6_MIX_ONE

        constexpr float inv_hc = 1.0f / float(HC);
        if (hover) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < CAP; ++i) mix_acc[i] = TNX_NAN;
        } else {
            #pragma clang loop unroll(full)
            for (short i = 0; i < CAP; ++i) mix_acc[i] *= inv_hc;
        }

        device bfloat* mixed = Store::mixedPtr(b);
        auto dT = op_m.template get_destination_cooperative_tensor<decltype(sX), decltype(sW0), bfloat>();
        if (all_held) {
            #pragma clang loop unroll(full)
            for (short i = 0; i < CAP; ++i) dT[i] = bfloat(mix_acc[i]);
        } else {
            #pragma clang loop unroll(full)
            TNX_FOR_HELD_IN_V(hm, CAP, i) dT[i] = bfloat(mix_acc[i]);
        }
        if (hover) TNX_FOR_HELD_V(dT, i) dT[i] = bfloat(TNX_NAN);

        if (m_live == BM) {
            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tC(
                mixed + size_t(m0) * size_t(HIDDEN) + size_t(d0),
                dextents<int32_t, 2>(BN, BM),
                array<int32_t, 2>({1, HIDDEN}));
            dT.store(tC);
        } else {
            TNX_FOR_HELD(dT, i, r_c, n_c) {
                if (r_c < m_live) mixed[size_t(m0 + r_c) * size_t(HIDDEN) + size_t(d0 + n_c)] = dT[i];
            }
        }
    }
#endif
};

} // namespace qs_cores

#endif // QS_HC_UP_MIX_PREFILL_FROM_H_CORE_QKH_HPP
