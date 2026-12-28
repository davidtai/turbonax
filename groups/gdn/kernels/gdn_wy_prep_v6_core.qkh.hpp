// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 GDN Prefill WY-Prep Core (`GdnWyPrepV6Core`) and swappable hooks.
//
// Fused prefill Stage 1 (`tnx_gdn_wy_prep_prework_fused_v6`, `HK=16, HV=32, QKV_STRIDE=12288,
// QKV_OFF=0, A_STRIDE=64, A_OFF=0, B_STRIDE=64, B_OFF=32, EPS_BITS=897988541, QK_CHUNK=0,
// WY_PREP_NAX=1, WY_FAST=1, WY_V6=1, WY_STEP2_NAX=0`):
//   1. Conv1d(k=4) + SiLU + L2-RMSNorm on Q and K (`q_out`, `k_out`, trailing 3 rows -> `conv_out`)
//   2. NAX 64x64x128 `K@K^T` and `Q@K^T` via `mpp::tensor_ops::matmul2d`
//   3. Per-head decay/beta prefix sum (`g_cum`), factored causal `A` store (`a`)
//   4. 4x4 -> 8x8 -> 16x16 -> 32x32 Neumann inverse in <= 16 KB `PrepSmem`
//   5. NAX 64x128x64 `W` store (`w`), fused V-conv+SiLU + NAX 64x64x64 `U` store (`u`)
//
// Exact 0-ULP equivalence with verbatim `src/qwen4/gdn_chunk.metal` (`WY_KERNEL==1, PREWORK==1,
// WY_PREP_NAX==1, WY_FAST==1, WY_V6==1`). Scalar SSA conv weights (`cw0..cw3`) keep user stack
// allocas at 0.
//
// Swappable KGDAG slots (zero direct buffer accesses in core):
//   - `Binding::in_t`:
//       * `GdnWyPrepBf16NoInitLoader`          (`ALogT=bfloat, HasConvInit=false, GateF32=false`, main served row)
//       * `GdnWyPrepBf16InitLoader`            (`ALogT=bfloat, HasConvInit=true,  GateF32=false`)
//       * `GdnWyPrepF32ALogNoInitLoader`       (`ALogT=float,  HasConvInit=false, GateF32=false`)
//       * `GdnWyPrepF32ALogInitLoader`         (`ALogT=float,  HasConvInit=true,  GateF32=false`)
//       * `GdnWyPrep*F32GateLoader`            (opt-in `GateF32=true`: exact F32 gate `g = exp(-(exp(a_log) * log1p_exact(exp(a + dt_bias))))` & exact BF16 sigmoid `beta`; cumulative log-domain decay uses `fast::exp2`)
//   - `Binding::store_t` (`GdnWyPrepStore`): writes `w, u, a, g_cum, q_out, k_out, conv_out`
//
// Grid: `(HK, ceilDiv(S, 64), B)` threadgroups, Threadgroup: `(256, 1, 1)`.
// Requires `qs_kernel.h` and `src/mpp.metal` prepended at build time.

#ifndef QS_GDN_WY_PREP_V6_CORE_QKH_HPP
#define QS_GDN_WY_PREP_V6_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif
#include "gdn/gdn_f32_gate.qkh.hpp"

#if !defined(TNX_GDN_HK) || !defined(TNX_GDN_HV) || !defined(TNX_GDN_DK) || !defined(TNX_GDN_DV) || !defined(TNX_GDN_CHUNK_BT) || !defined(TNX_GDN_CONV_DIM) || !defined(TNX_GDN_CONV_TAPS) || !defined(TNX_GDN_CONV_STATE_ROWS) || !defined(TNX_GDN_QKV_STRIDE) || !defined(TNX_GDN_QKV_OFF) || !defined(TNX_GDN_AB_STRIDE) || !defined(TNX_GDN_A_OFF) || !defined(TNX_GDN_B_OFF) || !defined(TNX_GDN_EPS_BITS) || !defined(TNX_GDN_WY_PREP_SMEM_BYTES)
#error "TNX_GDN_* constants must be defined by turbonax-fusion-gen from groups/gdn/src/graphs.zig"
#endif

static_assert(TNX_GDN_DK == 128 && TNX_GDN_DV == 128 && TNX_GDN_CHUNK_BT == 64, "GdnWyPrepV6Core requires DK == 128, DV == 128, CHUNK_BT == 64");
static_assert(TNX_GDN_CONV_TAPS == 4 && TNX_GDN_CONV_STATE_ROWS == 3, "GdnWyPrepV6Core requires CONV_TAPS == 4 and CONV_STATE_ROWS == 3");
static_assert(TNX_GDN_HK >= 1 && TNX_GDN_HV >= TNX_GDN_HK && (TNX_GDN_HV % TNX_GDN_HK) == 0, "GdnWyPrepV6Core requires HV >= HK >= 1 and HV % HK == 0");
static_assert((TNX_GDN_QKV_OFF % 4) == 0 && (TNX_GDN_QKV_STRIDE % 4) == 0, "GdnWyPrepV6Core vec4 loads require QKV_OFF % 4 == 0 and QKV_STRIDE % 4 == 0");
static_assert(TNX_GDN_QKV_OFF + TNX_GDN_CONV_DIM <= TNX_GDN_QKV_STRIDE, "GdnWyPrepV6Core requires QKV_OFF + CONV_DIM <= QKV_STRIDE");
static_assert(TNX_GDN_A_OFF + TNX_GDN_HV <= TNX_GDN_AB_STRIDE && TNX_GDN_B_OFF + TNX_GDN_HV <= TNX_GDN_AB_STRIDE, "GdnWyPrepV6Core requires A/B_OFF + HV <= AB_STRIDE");

namespace qs_hooks {

template <bool ALogIsF32, bool HasConvInit, bool GateF32 = false>
struct GdnWyPrepLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kHk = TNX_GDN_HK;
    QS_STATIC_CONSTEXPR int kHv = TNX_GDN_HV;
    QS_STATIC_CONSTEXPR int kQkvStride = TNX_GDN_QKV_STRIDE;
    QS_STATIC_CONSTEXPR int kQkvOff = TNX_GDN_QKV_OFF;
    QS_STATIC_CONSTEXPR int kAStride = TNX_GDN_AB_STRIDE;
    QS_STATIC_CONSTEXPR int kAOff = TNX_GDN_A_OFF;
    QS_STATIC_CONSTEXPR int kBStride = TNX_GDN_AB_STRIDE;
    QS_STATIC_CONSTEXPR int kBOff = TNX_GDN_B_OFF;
    QS_STATIC_CONSTEXPR qs_u32 kEpsBits = TNX_GDN_EPS_BITS;
    QS_STATIC_CONSTEXPR bool kHasConvInit = HasConvInit;
    QS_STATIC_CONSTEXPR bool kGateF32 = GateF32;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_qkv[(size_t)ctx.row_idx * (size_t)kQkvStride + (size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadQScale(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_q_scale)[0];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadKScale(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_k_scale)[0];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadALog(QS_CONST_REF(Bindings) b, int hv_h) {
        if constexpr (ALogIsF32) {
            return reinterpret_cast<const device float*>(b.qs__op_a_log)[hv_h];
        } else {
            return float(reinterpret_cast<const device bfloat*>(b.qs__op_a_log)[hv_h]);
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadDtBias(QS_CONST_REF(Bindings) b, int hv_h) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_dt_bias)[hv_h]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadAIn(QS_CONST_REF(Bindings) b, size_t idx) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_a_in)[idx]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadBIn(QS_CONST_REF(Bindings) b, size_t idx) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_b_in)[idx]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadConvW4(
        QS_CONST_REF(Bindings) b,
        size_t ch,
        thread metal::vec<bfloat, 4>& cw0,
        thread metal::vec<bfloat, 4>& cw1,
        thread metal::vec<bfloat, 4>& cw2,
        thread metal::vec<bfloat, 4>& cw3
    ) {
        const device bfloat* wp = reinterpret_cast<const device bfloat*>(b.qs__op_conv_w) + ch * 4u;
        const uint4 w0 = *reinterpret_cast<const device uint4*>(wp);
        const uint4 w1 = *reinterpret_cast<const device uint4*>(wp + 8u);
        cw0 = as_type<metal::vec<bfloat, 4>>(w0.xy);
        cw1 = as_type<metal::vec<bfloat, 4>>(w0.zw);
        cw2 = as_type<metal::vec<bfloat, 4>>(w1.xy);
        cw3 = as_type<metal::vec<bfloat, 4>>(w1.zw);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadConvW2(
        QS_CONST_REF(Bindings) b,
        size_t ch,
        thread metal::vec<bfloat, 4>& cw0,
        thread metal::vec<bfloat, 4>& cw1
    ) {
        const device bfloat* wp = reinterpret_cast<const device bfloat*>(b.qs__op_conv_w) + ch * 4u;
        const uint4 wu = *reinterpret_cast<const device uint4*>(wp);
        cw0 = as_type<metal::vec<bfloat, 4>>(wu.xy);
        cw1 = as_type<metal::vec<bfloat, 4>>(wu.zw);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> loadQkvRow4(
        QS_CONST_REF(Bindings) b,
        int batch,
        int seq_len,
        int chunk,
        int local_r,
        size_t ch
    ) {
        constexpr int C_DIM = 2 * kHk * 128 + kHv * 128;
        const int gr = chunk * 64 + local_r;
        if (gr < 0) {
            if constexpr (!HasConvInit) {
                return metal::vec<bfloat, 4>(bfloat(0));
            } else {
                const device bfloat* conv_state = reinterpret_cast<const device bfloat*>(b.qs__op_conv_state);
                const size_t off = (size_t(batch) * 3u + size_t(gr + 3)) * size_t(C_DIM) + ch;
                return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(conv_state + off);
            }
        }
        if (gr >= seq_len) {
            return metal::vec<bfloat, 4>(bfloat(0));
        }
        const device bfloat* qkv = reinterpret_cast<const device bfloat*>(b.qs__op_qkv);
        const size_t off = (size_t(batch) * size_t(seq_len) + size_t(gr)) * size_t(kQkvStride) + size_t(kQkvOff) + ch;
        return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(qkv + off);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 2> loadQkvRow2(
        QS_CONST_REF(Bindings) b,
        int batch,
        int seq_len,
        int chunk,
        int local_r,
        size_t ch
    ) {
        constexpr int C_DIM = 2 * kHk * 128 + kHv * 128;
        const int gr = chunk * 64 + local_r;
        if (gr < 0) {
            if constexpr (!HasConvInit) {
                return metal::vec<bfloat, 2>(bfloat(0));
            } else {
                const device bfloat* conv_state = reinterpret_cast<const device bfloat*>(b.qs__op_conv_state);
                const size_t off = (size_t(batch) * 3u + size_t(gr + 3)) * size_t(C_DIM) + ch;
                return *reinterpret_cast<const device metal::vec<bfloat, 2>*>(conv_state + off);
            }
        }
        if (gr >= seq_len) {
            return metal::vec<bfloat, 2>(bfloat(0));
        }
        const device bfloat* qkv = reinterpret_cast<const device bfloat*>(b.qs__op_qkv);
        const size_t off = (size_t(batch) * size_t(seq_len) + size_t(gr)) * size_t(kQkvStride) + size_t(kQkvOff) + ch;
        return *reinterpret_cast<const device metal::vec<bfloat, 2>*>(qkv + off);
    }
#endif
};

struct GdnWyPrepBf16NoInitLoader {
    typedef GdnWyPrepLoader<false, false> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
};

struct GdnWyPrepBf16InitLoader {
    typedef GdnWyPrepLoader<false, true> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
};

struct GdnWyPrepF32ALogNoInitLoader {
    typedef GdnWyPrepLoader<true, false> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
};

struct GdnWyPrepF32ALogInitLoader {
    typedef GdnWyPrepLoader<true, true> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
};

struct GdnWyPrepBf16NoInitF32GateLoader {
    typedef GdnWyPrepLoader<false, false, true> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
};

struct GdnWyPrepBf16InitF32GateLoader {
    typedef GdnWyPrepLoader<false, true, true> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
};

struct GdnWyPrepF32ALogNoInitF32GateLoader {
    typedef GdnWyPrepLoader<true, false, true> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
};

struct GdnWyPrepF32ALogInitF32GateLoader {
    typedef GdnWyPrepLoader<true, true, true> Impl;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); }
};

struct GdnWyPrepStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_w[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* qOutPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device bfloat*>(b.qs__op_q_out);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* kOutPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device bfloat*>(b.qs__op_k_out);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* convOutPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device bfloat*>(b.qs__op_conv_out);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device float* gCumPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device float*>(b.qs__op_g_cum);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* aOutPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device bfloat*>(b.qs__op_a);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* wOutPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device bfloat*>(b.qs__op_w);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device bfloat* uOutPtr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<device bfloat*>(b.qs__op_u);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename StoreT>
struct qs_gdn_wy_prep_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_gdn_wy_prep_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
// Always-inline held-mask helper (mirrors src/mpp.metal::tnx_held_mask without modifying src/;
// Metal 4.0 AIR lint rejects unintended outlines when mpp.metal's non-always_inline wrapper outlines).
template <int CAP, typename C>
static QS_DEVICE QS_FORCEINLINE ulong qs_gdn_wy_prep_held_mask(thread C& c, thread bool& over) {
    static_assert(CAP <= 64, "one bit an element");
    over = over || short(c.get_capacity()) > CAP;
    ulong m = 0;
#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; i++) m |= tnx_held(c, i) ? (1ul << i) : 0ul;
    return m;
}
#endif

struct GdnWyPrepV6Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return TNX_GDN_WY_PREP_SMEM_BYTES;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b_args,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) qs__tg_smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t::Impl InLoader;
        typedef typename qs_gdn_wy_prep_unwrap_store<typename Binding::store_t>::type Store;

        constexpr int HK = InLoader::kHk;
        constexpr int HV = InLoader::kHv;
        constexpr int DK = TNX_GDN_DK;
        constexpr int DV = TNX_GDN_DV;
        constexpr int BT = TNX_GDN_CHUNK_BT;
        constexpr int GQA = HV / HK;
        constexpr int C_DIM = 2 * HK * DK + HV * DV;
        constexpr int F_STR = 32;
        constexpr int QK_ROW_STRIDE = HK * DK;

        const int hk = (int)QS_BLOCK_IDX_X();
        const int c = (int)QS_BLOCK_IDX_Y();
        const int b = (int)QS_BLOCK_IDX_Z();
        const uint sg = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = sg * 32u + lane;

        const int S = (int)p.qs__op_seq_len;
        const int n_chunks = int((p.qs__op_seq_len + uint(BT - 1)) >> 6);
        const int S_qk = n_chunks * BT;
        const float qk_eps = as_type<float>(InLoader::kEpsBits);
        const bfloat q_sc = InLoader::loadQScale(b_args);
        const bfloat k_sc = InLoader::loadKScale(b_args);

        union PrepSmem {
            struct {
                bfloat k64[64 * 64];
                bfloat q64[64 * 64];
            } qk;
            struct {
                bfloat t_bf[64 * 64];
                bfloat rhs64[64 * 64];
            } mat;
            struct {
                union {
                    float f_blk[2][32 * F_STR];
                    struct {
                        bfloat t_bf[64 * 64];
                    } s3_t;
                } top;
                bfloat scratch32[32 * 32];
                bfloat scratch32_b[32 * 32];
                struct {
                    float g_cum_s[64];
                    float beta_s[64];
                    float exp_pos_s[64];
                    float exp_neg_s[64];
                    float exp_lb_s[64];
                    int ok_flag;
                } meta[2];
            } wy;
        };
        static_assert(sizeof(PrepSmem) <= TNX_GDN_WY_PREP_SMEM_BYTES, "PrepSmem must stay <= TNX_GDN_WY_PREP_SMEM_BYTES");
        threadgroup PrepSmem& smem = *reinterpret_cast<threadgroup PrepSmem*>(qs__tg_smem);

        const size_t qk_base = ((size_t(b) * size_t(S_qk) + size_t(c) * 64u) * size_t(HK) * 128u + size_t(hk) * 128u);
        device bfloat* const q_out = Store::qOutPtr(b_args);
        device bfloat* const k_out = Store::kOutPtr(b_args);
        device bfloat* const conv_out = Store::convOutPtr(b_args);
        device float* const g_cum = Store::gCumPtr(b_args);
        device bfloat* const a_out = Store::aOutPtr(b_args);
        device bfloat* const w_out = Store::wOutPtr(b_args);
        device bfloat* const u_out = Store::uOutPtr(b_args);

        auto eval_conv_silu1 = [](
            bfloat t0, bfloat t1, bfloat t2, bfloat t3, metal::vec<bfloat, 4> cw
        ) __attribute__((always_inline)) -> bfloat {
            const float acc = metal::fma(float(t0), float(cw[0]),
                              metal::fma(float(t1), float(cw[1]),
                              metal::fma(float(t2), float(cw[2]), float(t3) * float(cw[3]))));
            const float cv_f = float(bfloat(acc));
            const float em = metal::fast::exp(-metal::abs(cv_f));
            const float sy = metal::fast::divide(em, 1.0f + em);
            const float sg_v = (cv_f < 0.0f) ? sy : (1.0f - sy);
            return bfloat(cv_f * sg_v);
        };

#pragma clang loop unroll(disable)
        for (int qk_pass = 0; qk_pass < 2; ++qk_pass) {
            const size_t ch_base = (qk_pass == 0) ? (size_t(hk) * 128u) : (size_t(HK + hk) * 128u);
            const bfloat scale_val = (qk_pass == 0) ? q_sc : k_sc;
            device bfloat* const out_ptr = (qk_pass == 0) ? q_out : k_out;
            const size_t ch = ch_base + size_t(lane) * 4u;

            metal::vec<bfloat, 4> cw0, cw1, cw2, cw3;
            InLoader::loadConvW4(b_args, ch, cw0, cw1, cw2, cw3);

            const int r_sg = int(sg) * 8;
            metal::vec<bfloat, 4> t0 = InLoader::loadQkvRow4(b_args, b, S, c, r_sg - 3, ch);
            metal::vec<bfloat, 4> t1 = InLoader::loadQkvRow4(b_args, b, S, c, r_sg - 2, ch);
            metal::vec<bfloat, 4> t2 = InLoader::loadQkvRow4(b_args, b, S, c, r_sg - 1, ch);
#pragma clang loop unroll_count(2)
            for (int rr = 0; rr < 8; ++rr) {
                const int lr = r_sg + rr;
                const int gr = c * 64 + lr;
                if (gr < S) {
                    const metal::vec<bfloat, 4> t3 = InLoader::loadQkvRow4(b_args, b, S, c, lr, ch);
                    if (gr >= S - 3) {
                        *reinterpret_cast<device metal::vec<bfloat, 4>*>(
                            conv_out + (size_t(b) * 3u + size_t(gr - (S - 3))) * size_t(C_DIM) + ch) = t3;
                    }
                    const bfloat a0 = eval_conv_silu1(t0[0], t1[0], t2[0], t3[0], cw0);
                    const bfloat a1 = eval_conv_silu1(t0[1], t1[1], t2[1], t3[1], cw1);
                    const bfloat a2 = eval_conv_silu1(t0[2], t1[2], t2[2], t3[2], cw2);
                    const bfloat a3 = eval_conv_silu1(t0[3], t1[3], t2[3], t3[3], cw3);
                    float sumsq = metal::fma(float(a0), float(a0),
                                  metal::fma(float(a1), float(a1),
                                  metal::fma(float(a2), float(a2), float(a3) * float(a3))));
                    sumsq = metal::simd_sum(sumsq);
                    const float inv = metal::rsqrt(sumsq * 0.0078125f + qk_eps);
                    const metal::vec<bfloat, 4> out_v = metal::vec<bfloat, 4>(
                        bfloat(scale_val * bfloat(float(a0) * inv)),
                        bfloat(scale_val * bfloat(float(a1) * inv)),
                        bfloat(scale_val * bfloat(float(a2) * inv)),
                        bfloat(scale_val * bfloat(float(a3) * inv)));
                    *reinterpret_cast<device metal::vec<bfloat, 4>*>(
                        out_ptr + qk_base + size_t(lr) * size_t(QK_ROW_STRIDE) + size_t(lane) * 4u) = out_v;
                    t0 = t1; t1 = t2; t2 = t3;
                } else {
                    *reinterpret_cast<device metal::vec<bfloat, 4>*>(
                        out_ptr + qk_base + size_t(lr) * size_t(QK_ROW_STRIDE) + size_t(lane) * 4u) =
                        metal::vec<bfloat, 4>(bfloat(0.0f));
                }
            }
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_device);

        constexpr auto qk128_desc = matmul2d_descriptor(64, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<qk128_desc, execution_simdgroups<8>> op_qk128;
        metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tK_in128(
            k_out + qk_base, metal::dextents<int32_t, 2>(128, 64), metal::array<int32_t, 2>({1, QK_ROW_STRIDE}));
        metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tQ_in128(
            q_out + qk_base, metal::dextents<int32_t, 2>(128, 64), metal::array<int32_t, 2>({1, QK_ROW_STRIDE}));
        auto c_kkt = op_qk128.template get_destination_cooperative_tensor<decltype(tK_in128), decltype(tK_in128), float>();
        auto c_qkt = op_qk128.template get_destination_cooperative_tensor<decltype(tQ_in128), decltype(tK_in128), float>();
        op_qk128.run(tK_in128, tK_in128, c_kkt);
        op_qk128.run(tQ_in128, tK_in128, c_qkt);

        auto compute_2a = [&](int hv_h, int m_slot, bool write_g_cum) __attribute__((always_inline)) {
            const int r0 = c * 64 + int(lane);
            const int r1 = r0 + 32;
            const float ea = metal::precise::exp(InLoader::loadALog(b_args, hv_h));
            const float dtb = InLoader::loadDtBias(b_args, hv_h);
            float lg0 = 0.0f, lg1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
            if (r0 < S) {
                const size_t row0 = size_t(b) * size_t(S) + size_t(r0);
                const size_t a_idx0 = row0 * size_t(InLoader::kAStride) + size_t(InLoader::kAOff) + size_t(hv_h);
                const size_t b_idx0 = row0 * size_t(InLoader::kBStride) + size_t(InLoader::kBOff) + size_t(hv_h);
                if constexpr (InLoader::kGateF32) {
                    const float apd0 = InLoader::loadAIn(b_args, a_idx0) + dtb;
                    const float sp0 = ::qs_gdn_f32_gate::Helpers::softplus_f32_exact(apd0);
                    lg0 = -(ea * sp0);
                    b0 = float(::qs_gdn_f32_gate::Helpers::sigmoid_exact_bf16(bfloat(InLoader::loadBIn(b_args, b_idx0))));
                } else {
                    const float apd0 = float(bfloat(InLoader::loadAIn(b_args, a_idx0) + dtb));
                    const float sp0 = (apd0 > 20.0f) ? apd0 : ((apd0 < -20.0f) ? metal::fast::exp(apd0) : metal::fast::log(1.0f + metal::fast::exp(apd0)));
                    lg0 = -(ea * sp0);
                    const float bv0_f = InLoader::loadBIn(b_args, b_idx0);
                    const float em0 = metal::fast::exp(-metal::abs(bv0_f));
                    const float sy0 = metal::fast::divide(em0, 1.0f + em0);
                    b0 = (bv0_f < 0.0f) ? sy0 : (1.0f - sy0);
                }
            }
            if (r1 < S) {
                const size_t row1 = size_t(b) * size_t(S) + size_t(r1);
                const size_t a_idx1 = row1 * size_t(InLoader::kAStride) + size_t(InLoader::kAOff) + size_t(hv_h);
                const size_t b_idx1 = row1 * size_t(InLoader::kBStride) + size_t(InLoader::kBOff) + size_t(hv_h);
                if constexpr (InLoader::kGateF32) {
                    const float apd1 = InLoader::loadAIn(b_args, a_idx1) + dtb;
                    const float sp1 = ::qs_gdn_f32_gate::Helpers::softplus_f32_exact(apd1);
                    lg1 = -(ea * sp1);
                    b1 = float(::qs_gdn_f32_gate::Helpers::sigmoid_exact_bf16(bfloat(InLoader::loadBIn(b_args, b_idx1))));
                } else {
                    const float apd1 = float(bfloat(InLoader::loadAIn(b_args, a_idx1) + dtb));
                    const float sp1 = (apd1 > 20.0f) ? apd1 : ((apd1 < -20.0f) ? metal::fast::exp(apd1) : metal::fast::log(1.0f + metal::fast::exp(apd1)));
                    lg1 = -(ea * sp1);
                    const float bv1_f = InLoader::loadBIn(b_args, b_idx1);
                    const float em1 = metal::fast::exp(-metal::abs(bv1_f));
                    const float sy1 = metal::fast::divide(em1, 1.0f + em1);
                    b1 = (bv1_f < 0.0f) ? sy1 : (1.0f - sy1);
                }
            }
            const float p0 = metal::simd_prefix_inclusive_sum(lg0);
            const float tot0 = metal::simd_broadcast(p0, ushort(31));
            const float p1 = tot0 + metal::simd_prefix_inclusive_sum(lg1);
            if (write_g_cum) {
                const size_t gc_base = (((size_t(b) * size_t(HV) + size_t(hv_h)) * size_t(n_chunks) + size_t(c)) * 64u);
                g_cum[gc_base + size_t(lane)] = p0;
                g_cum[gc_base + size_t(32u + lane)] = p1;
            }
            smem.wy.meta[m_slot].g_cum_s[lane] = p0;
            smem.wy.meta[m_slot].g_cum_s[32u + lane] = p1;
            smem.wy.meta[m_slot].beta_s[lane] = b0;
            smem.wy.meta[m_slot].beta_s[32u + lane] = b1;
            const float mn = metal::min(metal::simd_min(p0), metal::simd_min(p1));
            const float mx = metal::max(metal::simd_max(p0), metal::simd_max(p1));
            const bool ok = (mn > -75.0f && mx < 75.0f);
            constexpr float LOG2E_2A = 1.4426950408889634f;
            const float p0_l2 = p0 * LOG2E_2A;
            const float p1_l2 = p1 * LOG2E_2A;
            const float ep0 = ok ? metal::fast::exp2(p0_l2) : 1.0f;
            const float ep1 = ok ? metal::fast::exp2(p1_l2) : 1.0f;
            const float en0 = ok ? metal::fast::exp2(-p0_l2) : 1.0f;
            const float en1 = ok ? metal::fast::exp2(-p1_l2) : 1.0f;
            smem.wy.meta[m_slot].exp_pos_s[lane] = ep0;
            smem.wy.meta[m_slot].exp_pos_s[32u + lane] = ep1;
            smem.wy.meta[m_slot].exp_neg_s[lane] = en0;
            smem.wy.meta[m_slot].exp_neg_s[32u + lane] = en1;
            smem.wy.meta[m_slot].exp_lb_s[lane] = b0 * (ok ? ep0 : metal::fast::exp2(p0_l2));
            smem.wy.meta[m_slot].exp_lb_s[32u + lane] = b1 * (ok ? ep1 : metal::fast::exp2(p1_l2));
            if (lane == 0u) smem.wy.meta[m_slot].ok_flag = ok ? 1 : 0;
        };

        if (int(sg) < metal::min(GQA, 2)) {
            compute_2a(hk * GQA + int(sg), int(sg), true);
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        bool over_qk = false;
        const ulong hm_qk = qs_gdn_wy_prep_held_mask<16>(c_qkt, over_qk);
        for (int gqa_i = 0; gqa_i < GQA; ++gqa_i) {
            const int hv = hk * GQA + gqa_i;
            const size_t a_base = (((size_t(b) * size_t(HV) + size_t(hv)) * size_t(n_chunks) + size_t(c)) * 64u) * 64u;
            const int m_idx = (gqa_i < 2) ? gqa_i : 0;
            if (gqa_i >= 2) {
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                if (sg == 0u) compute_2a(hv, 0, true);
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            }
            const bool use_factored = (smem.wy.meta[m_idx].ok_flag != 0);
            auto d_a = op_qk128.template get_destination_cooperative_tensor<decltype(tQ_in128), decltype(tK_in128), bfloat>();
            if (!over_qk && hm_qk == TNX_FULL_MASK(16)) {
#pragma clang loop unroll(full)
                TNX_FOR_ALL_IN(16, c_qkt, i, row, col) {
                    if (row >= col) {
                        const float dec = use_factored
                            ? (smem.wy.meta[m_idx].exp_pos_s[row] * smem.wy.meta[m_idx].exp_neg_s[col])
                            : metal::exp(smem.wy.meta[m_idx].g_cum_s[row] - smem.wy.meta[m_idx].g_cum_s[col]);
                        d_a[i] = bfloat(c_qkt[i] * dec);
                    } else {
                        d_a[i] = bfloat(0.0f);
                    }
                }
            } else {
                TNX_FOR_HELD(c_qkt, i, row, col) {
                    if (row >= col) {
                        const float dec = use_factored
                            ? (smem.wy.meta[m_idx].exp_pos_s[row] * smem.wy.meta[m_idx].exp_neg_s[col])
                            : metal::exp(smem.wy.meta[m_idx].g_cum_s[row] - smem.wy.meta[m_idx].g_cum_s[col]);
                        d_a[i] = bfloat(c_qkt[i] * dec);
                    } else {
                        d_a[i] = bfloat(0.0f);
                    }
                }
            }
            metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> outA(
                a_out + a_base, metal::dextents<int32_t, 2>(64, 64), metal::array<int32_t, 2>({1, 64}));
            d_a.store(outA);
        }

        float m1_gc = 0.0f, m1_bt = 0.0f, m1_en = 0.0f, m1_elb = 0.0f;
        int m1_ok = 1;
        if constexpr (GQA >= 2) {
            if (tid < 64u) {
                m1_gc = smem.wy.meta[1].g_cum_s[tid];
                m1_bt = smem.wy.meta[1].beta_s[tid];
                m1_en = smem.wy.meta[1].exp_neg_s[tid];
                m1_elb = smem.wy.meta[1].exp_lb_s[tid];
                m1_ok = smem.wy.meta[1].ok_flag;
            }
        }

        for (int gqa_i = 0; gqa_i < GQA; ++gqa_i) {
            const int hv = hk * GQA + gqa_i;
            const size_t ch_base = (((size_t(b) * size_t(HV) + size_t(hv)) * size_t(n_chunks) + size_t(c)) * 64u) * 128u;
            if (gqa_i == 1) {
                if (tid < 64u) {
                    smem.wy.meta[0].g_cum_s[tid] = m1_gc;
                    smem.wy.meta[0].beta_s[tid] = m1_bt;
                    smem.wy.meta[0].exp_neg_s[tid] = m1_en;
                    smem.wy.meta[0].exp_lb_s[tid] = m1_elb;
                    if (tid == 0u) smem.wy.meta[0].ok_flag = m1_ok;
                }
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            } else if (gqa_i >= 2 || (GQA > 2 && gqa_i == 0)) {
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                if (sg == 0u) compute_2a(hv, 0, false);
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            }
            const bool use_factored = (smem.wy.meta[0].ok_flag != 0);

            bool over_kk = false;
            const ulong hm_kk = qs_gdn_wy_prep_held_mask<16>(c_kkt, over_kk);
            if (!over_kk && hm_kk == TNX_FULL_MASK(16)) {
#pragma clang loop unroll(full)
                TNX_FOR_ALL_IN(16, c_kkt, i, row, col) {
                    float val = 0.0f;
                    if (row > col) {
                        val = c_kkt[i] * (use_factored
                            ? (smem.wy.meta[0].exp_lb_s[row] * smem.wy.meta[0].exp_neg_s[col])
                            : (smem.wy.meta[0].beta_s[row] * metal::exp(smem.wy.meta[0].g_cum_s[row] - smem.wy.meta[0].g_cum_s[col])));
                    }
                    if (row < 32 && col < 32) {
                        smem.wy.top.f_blk[0][row * F_STR + col] = val;
                    } else if (row >= 32 && col >= 32) {
                        smem.wy.top.f_blk[1][(row - 32) * F_STR + (col - 32)] = val;
                    } else if (row >= 32 && col < 32) {
                        smem.wy.scratch32[(row - 32) * 32 + col] = bfloat(val);
                    }
                }
            } else {
                TNX_FOR_HELD(c_kkt, i, row, col) {
                    float val = 0.0f;
                    if (row > col) {
                        val = c_kkt[i] * (use_factored
                            ? (smem.wy.meta[0].exp_lb_s[row] * smem.wy.meta[0].exp_neg_s[col])
                            : (smem.wy.meta[0].beta_s[row] * metal::exp(smem.wy.meta[0].g_cum_s[row] - smem.wy.meta[0].g_cum_s[col])));
                    }
                    if (row < 32 && col < 32) {
                        smem.wy.top.f_blk[0][row * F_STR + col] = val;
                    } else if (row >= 32 && col >= 32) {
                        smem.wy.top.f_blk[1][(row - 32) * F_STR + (col - 32)] = val;
                    } else if (row >= 32 && col < 32) {
                        smem.wy.scratch32[(row - 32) * 32 + col] = bfloat(val);
                    }
                }
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            // Step 0: 4x4 -> 8x8 diagonal inverse in SIMD shuffles.
            {
                const uint pair = sg >> 2;
                const int b8 = int((sg & 3u) << 3);
                threadgroup float* blk = smem.wy.top.f_blk[pair];
                const bool hi = (lane >= 16u);
                const uint l16 = lane & 15u;
                const int r4 = int(l16 >> 2);
                const int c4 = int(l16 & 3u);
                const int base4 = b8 + (hi ? 4 : 0);
                const float l_diag = (r4 > c4) ? blk[(base4 + r4) * F_STR + (base4 + c4)] : 0.0f;
                const float l_off = (!hi) ? blk[(b8 + 4 + r4) * F_STR + (b8 + c4)] : 0.0f;
                const uint hbase = hi ? 16u : 0u;
                const float l10 = metal::simd_shuffle(l_diag, hbase + 4u);
                const float l20 = metal::simd_shuffle(l_diag, hbase + 8u);
                const float l21 = metal::simd_shuffle(l_diag, hbase + 9u);
                const float l30 = metal::simd_shuffle(l_diag, hbase + 12u);
                const float l31 = metal::simd_shuffle(l_diag, hbase + 13u);
                const float l32 = metal::simd_shuffle(l_diag, hbase + 14u);
                const float t10 = -l10;
                const float t21 = -l21;
                const float t32 = -l32;
                const float t20 = metal::fma(l21, l10, -l20);
                const float t31 = metal::fma(l32, l21, -l31);
                const float t30 = metal::fma(-l32, t20, metal::fma(-l31, t10, -l30));
                float t_self = (r4 == c4) ? 1.0f : 0.0f;
                if (r4 == 1 && c4 == 0) t_self = t10;
                else if (r4 == 2 && c4 == 0) t_self = t20;
                else if (r4 == 2 && c4 == 1) t_self = t21;
                else if (r4 == 3 && c4 == 0) t_self = t30;
                else if (r4 == 3 && c4 == 1) t_self = t31;
                else if (r4 == 3 && c4 == 2) t_self = t32;
                float s_val = 0.0f;
#pragma clang loop unroll(full)
                for (int kk = 0; kk < 4; ++kk) {
                    const float tk = metal::simd_shuffle(t_self, uint(16 + r4 * 4 + kk));
                    const float lk = metal::simd_shuffle(l_off, uint(kk * 4 + c4));
                    if (kk <= r4) s_val = metal::fma(tk, lk, s_val);
                }
                float t_off = 0.0f;
#pragma clang loop unroll(full)
                for (int kk = 0; kk < 4; ++kk) {
                    const float sk = metal::simd_shuffle(s_val, uint(r4 * 4 + kk));
                    const float tk = metal::simd_shuffle(t_self, uint(kk * 4 + c4));
                    if (kk >= c4) t_off = metal::fma(sk, tk, t_off);
                }
                if (!hi) blk[(b8 + 4 + r4) * F_STR + (b8 + c4)] = -t_off;
                if (r4 >= c4) blk[(base4 + r4) * F_STR + (base4 + c4)] = t_self;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            // Step 1: 8x8 -> 16x16.
            {
                const uint pair = tid >> 7;
                const uint lid = tid & 127u;
                const int sub = int((lid >> 6) << 4);
                const int r = int((lid & 63u) >> 3);
                const int cc = int(lid & 7u);
                threadgroup float* blk = smem.wy.top.f_blk[pair];
                float s = 0.0f;
                for (int kk = 0; kk <= r; ++kk) {
                    s = metal::fma(blk[(sub + 8 + r) * F_STR + (sub + 8 + kk)], blk[(sub + 8 + kk) * F_STR + (sub + cc)], s);
                }
                blk[(sub + r) * F_STR + (sub + 8 + cc)] = s;
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                s = 0.0f;
                for (int kk = cc; kk < 8; ++kk) {
                    s = metal::fma(blk[(sub + r) * F_STR + (sub + 8 + kk)], blk[(sub + kk) * F_STR + (sub + cc)], s);
                }
                blk[(sub + 8 + r) * F_STR + (sub + cc)] = -s;
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            }

            // Step 2 (WY_STEP2_NAX == 0): 16x16 -> 32x32 in f32 SMEM.
            {
                const uint pair = tid >> 7;
                const uint lid = tid & 127u;
                threadgroup float* blk = smem.wy.top.f_blk[pair];
#pragma clang loop unroll(full)
                for (uint e = 0u; e < 2u; ++e) {
                    const uint idx = lid + (e << 7);
                    const int r = int(idx >> 4);
                    const int cc = int(idx & 15u);
                    float s = 0.0f;
                    for (int kk = 0; kk <= r; ++kk) {
                        s = metal::fma(blk[(16 + r) * F_STR + (16 + kk)], blk[(16 + kk) * F_STR + cc], s);
                    }
                    blk[r * F_STR + (16 + cc)] = s;
                }
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
                for (uint e = 0u; e < 2u; ++e) {
                    const uint idx = lid + (e << 7);
                    const int r = int(idx >> 4);
                    const int cc = int(idx & 15u);
                    float s = 0.0f;
                    for (int kk = cc; kk < 16; ++kk) {
                        s = metal::fma(blk[r * F_STR + (16 + kk)], blk[kk * F_STR + cc], s);
                    }
                    blk[(16 + r) * F_STR + cc] = -s;
                }
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            }

            // Step 3: pack T00/T11 into bf16 and compute T10 = -(T11 @ L10) @ T00 via NAX 32x32.
            const int r_s3 = int(tid >> 3);
            const int c4_s3 = int((tid & 7u) << 2);
            const bool upper_zero = ((r_s3 & ~3) < c4_s3);
            const float4 f0 = upper_zero ? float4(0.0f) : *reinterpret_cast<const threadgroup float4*>(smem.wy.top.f_blk[0] + r_s3 * F_STR + c4_s3);
            const float4 f1 = upper_zero ? float4(0.0f) : *reinterpret_cast<const threadgroup float4*>(smem.wy.top.f_blk[1] + r_s3 * F_STR + c4_s3);
            const metal::vec<bfloat, 4> b0_s3 = metal::vec<bfloat, 4>(bfloat(f0.x), bfloat(f0.y), bfloat(f0.z), bfloat(f0.w));
            const metal::vec<bfloat, 4> b1_s3 = metal::vec<bfloat, 4>(bfloat(f1.x), bfloat(f1.y), bfloat(f1.z), bfloat(f1.w));
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(smem.wy.top.s3_t.t_bf + r_s3 * 64 + c4_s3) = b0_s3;
            *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(smem.wy.top.s3_t.t_bf + r_s3 * 64 + 32 + c4_s3) = metal::vec<bfloat, 4>(bfloat(0.0f));
            *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(smem.wy.top.s3_t.t_bf + (32 + r_s3) * 64 + 32 + c4_s3) = b1_s3;
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            constexpr auto m32_desc = matmul2d_descriptor(32, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply);
            matmul2d<m32_desc, execution_simdgroups<8>> op32;
            metal::tensor<threadgroup bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tT00(
                smem.wy.top.s3_t.t_bf, metal::dextents<int32_t, 2>(32, 32), metal::array<int32_t, 2>({1, 64}));
            metal::tensor<threadgroup bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tT11(
                smem.wy.top.s3_t.t_bf + 32 * 64 + 32, metal::dextents<int32_t, 2>(32, 32), metal::array<int32_t, 2>({1, 64}));
            metal::tensor<threadgroup bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tT10(
                smem.wy.top.s3_t.t_bf + 32 * 64, metal::dextents<int32_t, 2>(32, 32), metal::array<int32_t, 2>({1, 64}));
            metal::tensor<threadgroup bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tS32(
                smem.wy.scratch32, metal::dextents<int32_t, 2>(32, 32), metal::array<int32_t, 2>({1, 32}));
            metal::tensor<threadgroup bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tS32b(
                smem.wy.scratch32_b, metal::dextents<int32_t, 2>(32, 32), metal::array<int32_t, 2>({1, 32}));

            auto c_b = op32.template get_destination_cooperative_tensor<decltype(tT11), decltype(tS32), float>();
            op32.run(tT11, tS32, c_b);
            auto d_b = op32.template get_destination_cooperative_tensor<decltype(tT11), decltype(tS32), bfloat>();
            bool over_b = false;
            const ulong hm_b = qs_gdn_wy_prep_held_mask<8>(c_b, over_b);
            if (!over_b && hm_b == TNX_FULL_MASK(8)) {
#pragma clang loop unroll(full)
                for (short i = 0; i < 8; ++i) d_b[i] = bfloat(c_b[i]);
            } else {
                TNX_FOR_HELD_V(c_b, i) d_b[i] = bfloat(c_b[i]);
            }
            d_b.store(tS32b);
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            auto c_t10 = op32.template get_destination_cooperative_tensor<decltype(tS32b), decltype(tT00), float>();
            op32.run(tS32b, tT00, c_t10);

            auto d_t10_w = op32.template get_destination_cooperative_tensor<decltype(tS32b), decltype(tT00), bfloat>();
            auto d_t10_u = op32.template get_destination_cooperative_tensor<decltype(tS32b), decltype(tT00), bfloat>();
            if (!over_b && hm_b == TNX_FULL_MASK(8)) {
#pragma clang loop unroll(full)
                TNX_FOR_ALL_IN(8, c_t10, i, row, col) {
                    (void)row;
                    const float tv = -c_t10[i];
                    d_t10_w[i] = bfloat(tv * smem.wy.meta[0].exp_lb_s[col]);
                    d_t10_u[i] = bfloat(tv * smem.wy.meta[0].beta_s[col]);
                }
            } else {
                TNX_FOR_HELD(c_t10, i, row, col) {
                    (void)row;
                    const float tv = -c_t10[i];
                    d_t10_w[i] = bfloat(tv * smem.wy.meta[0].exp_lb_s[col]);
                    d_t10_u[i] = bfloat(tv * smem.wy.meta[0].beta_s[col]);
                }
            }

            const float4 eg0_v = float4(
                smem.wy.meta[0].exp_lb_s[c4_s3 + 0], smem.wy.meta[0].exp_lb_s[c4_s3 + 1],
                smem.wy.meta[0].exp_lb_s[c4_s3 + 2], smem.wy.meta[0].exp_lb_s[c4_s3 + 3]);
            const float4 eg1_v = float4(
                smem.wy.meta[0].exp_lb_s[32 + c4_s3 + 0], smem.wy.meta[0].exp_lb_s[32 + c4_s3 + 1],
                smem.wy.meta[0].exp_lb_s[32 + c4_s3 + 2], smem.wy.meta[0].exp_lb_s[32 + c4_s3 + 3]);
            const metal::vec<bfloat, 4> b0_w = metal::vec<bfloat, 4>(float4(b0_s3) * eg0_v);
            const metal::vec<bfloat, 4> b1_w = metal::vec<bfloat, 4>(float4(b1_s3) * eg1_v);

            const float4 bt0_v = float4(
                smem.wy.meta[0].beta_s[c4_s3 + 0], smem.wy.meta[0].beta_s[c4_s3 + 1],
                smem.wy.meta[0].beta_s[c4_s3 + 2], smem.wy.meta[0].beta_s[c4_s3 + 3]);
            const float4 bt1_v = float4(
                smem.wy.meta[0].beta_s[32 + c4_s3 + 0], smem.wy.meta[0].beta_s[32 + c4_s3 + 1],
                smem.wy.meta[0].beta_s[32 + c4_s3 + 2], smem.wy.meta[0].beta_s[32 + c4_s3 + 3]);
            const metal::vec<bfloat, 4> b0_u = metal::vec<bfloat, 4>(float4(b0_s3) * bt0_v);
            const metal::vec<bfloat, 4> b1_u = metal::vec<bfloat, 4>(float4(b1_s3) * bt1_v);

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            constexpr auto wy128_desc = matmul2d_descriptor(64, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply);
            matmul2d<wy128_desc, execution_simdgroups<8>> op_wy128;
            metal::tensor<threadgroup bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tTw(
                smem.mat.t_bf, metal::dextents<int32_t, 2>(64, 64), metal::array<int32_t, 2>({1, 64}));
            *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(smem.mat.t_bf + r_s3 * 64 + c4_s3) = b0_w;
            *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(smem.mat.t_bf + (32 + r_s3) * 64 + 32 + c4_s3) = b1_w;
            d_t10_w.store(tT10);
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            {
                metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tK_in(
                    k_out + qk_base, metal::dextents<int32_t, 2>(128, 64), metal::array<int32_t, 2>({1, QK_ROW_STRIDE}));
                auto c_w = op_wy128.template get_destination_cooperative_tensor<decltype(tTw), decltype(tK_in), float>();
                op_wy128.run(tTw, tK_in, c_w);
                auto d_w = op_wy128.template get_destination_cooperative_tensor<decltype(tTw), decltype(tK_in), bfloat>();
                bool over_w = false;
                const ulong hm_w = qs_gdn_wy_prep_held_mask<32>(c_w, over_w);
                if (!over_w && hm_w == TNX_FULL_MASK(32)) {
#pragma clang loop unroll(full)
                    for (short i = 0; i < 32; ++i) d_w[i] = bfloat(c_w[i]);
                } else {
                    TNX_FOR_HELD_V(c_w, i) d_w[i] = bfloat(c_w[i]);
                }
                metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> outW(
                    w_out + ch_base, metal::dextents<int32_t, 2>(128, 64), metal::array<int32_t, 2>({1, 128}));
                d_w.store(outW);
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(smem.mat.t_bf + r_s3 * 64 + c4_s3) = b0_u;
            *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(smem.mat.t_bf + (32 + r_s3) * 64 + 32 + c4_s3) = b1_u;
            d_t10_u.store(tT10);

            constexpr auto wy64_desc = matmul2d_descriptor(64, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply);
            matmul2d<wy64_desc, execution_simdgroups<8>> op_wy64;
            metal::tensor<threadgroup bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tT(
                smem.mat.t_bf, metal::dextents<int32_t, 2>(64, 64), metal::array<int32_t, 2>({1, 64}));
            metal::tensor<threadgroup bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> tR64(
                smem.mat.rhs64, metal::dextents<int32_t, 2>(64, 64), metal::array<int32_t, 2>({1, 64}));
            auto c_wy_probe = op_wy64.template get_destination_cooperative_tensor<decltype(tT), decltype(tR64), float>();
            bool over_wy = false;
            const ulong hm_wy = qs_gdn_wy_prep_held_mask<16>(c_wy_probe, over_wy);
#pragma clang loop unroll(disable)
            for (int h = 0; h < 2; ++h) {
                const int d0 = h * 64;
                const int r_vsg = int(sg) * 8;
                const int d_v2 = int(lane) * 2;
                const size_t ch_v = size_t(2 * HK * 128 + hv * 128 + d0 + d_v2);
                metal::vec<bfloat, 4> cw0, cw1;
                InLoader::loadConvW2(b_args, ch_v, cw0, cw1);

                metal::vec<bfloat, 2> t0 = InLoader::loadQkvRow2(b_args, b, S, c, r_vsg - 3, ch_v);
                metal::vec<bfloat, 2> t1 = InLoader::loadQkvRow2(b_args, b, S, c, r_vsg - 2, ch_v);
                metal::vec<bfloat, 2> t2 = InLoader::loadQkvRow2(b_args, b, S, c, r_vsg - 1, ch_v);
#pragma clang loop unroll_count(2)
                for (int rr = 0; rr < 8; ++rr) {
                    const int lr = r_vsg + rr;
                    const int gr = c * 64 + lr;
                    if (gr < S) {
                        const metal::vec<bfloat, 2> t3 = InLoader::loadQkvRow2(b_args, b, S, c, lr, ch_v);
                        if (gr >= S - 3) {
                            *reinterpret_cast<device metal::vec<bfloat, 2>*>(
                                conv_out + (size_t(b) * 3u + size_t(gr - (S - 3))) * size_t(C_DIM) + ch_v) = t3;
                        }
                        const metal::vec<bfloat, 2> act = metal::vec<bfloat, 2>(
                            eval_conv_silu1(t0[0], t1[0], t2[0], t3[0], cw0),
                            eval_conv_silu1(t0[1], t1[1], t2[1], t3[1], cw1));
                        *reinterpret_cast<threadgroup metal::vec<bfloat, 2>*>(
                            smem.mat.rhs64 + size_t(lr) * 64u + size_t(d_v2)) = act;
                        t0 = t1; t1 = t2; t2 = t3;
                    } else {
                        *reinterpret_cast<threadgroup metal::vec<bfloat, 2>*>(
                            smem.mat.rhs64 + size_t(lr) * 64u + size_t(d_v2)) = metal::vec<bfloat, 2>(bfloat(0.0f));
                    }
                }
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                auto c_u = op_wy64.template get_destination_cooperative_tensor<decltype(tT), decltype(tR64), float>();
                op_wy64.run(tT, tR64, c_u);
                auto d_u = op_wy64.template get_destination_cooperative_tensor<decltype(tT), decltype(tR64), bfloat>();
                if (!over_wy && hm_wy == TNX_FULL_MASK(16)) {
#pragma clang loop unroll(full)
                    for (short i = 0; i < 16; ++i) d_u[i] = bfloat(c_u[i]);
                } else {
                    TNX_FOR_HELD_V(c_u, i) d_u[i] = bfloat(c_u[i]);
                }
                metal::tensor<device bfloat, metal::dextents<int32_t, 2>, metal::tensor_inline> outU(
                    u_out + ch_base + size_t(h) * 64u, metal::dextents<int32_t, 2>(64, 64), metal::array<int32_t, 2>({1, 128}));
                d_u.store(outU);
                if (h == 0 || gqa_i + 1 < GQA) {
                    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }
        }
#else
        (void)b_args;
        (void)p;
        (void)qs__tg_smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_GDN_WY_PREP_V6_CORE_QKH_HPP
