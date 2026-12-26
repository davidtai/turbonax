// SPDX-License-Identifier: Apache-2.0
// Package E unique LM-head cores for `groups/nax_int8/` (`src/w8a8/hint8_decode.metal`):
//   - `Hint8BlockArgmaxCore`       (STEP 6: coalesced HINT8 GEMV + block argmax, reuses `tnx_h8_dot_x16_w4`)
//   - `Hint8BlockArgmaxReduceCore` (STEP 7: stage-2 shard reduction -> `pmass [M, shards, 4]`)
//   - `Hint8ToQ4G64Core`           (STEP 9: HINT8 -> symmetric Q4-G64 weight conversion)
//   - `Q4G64BlockArgmaxCore`       (STEP 10: Q4-G64 GEMV + block argmax, shares `tnx_q4_g64_gemv_acc`)
//   - `Q4G64TopKPass1Core`         (STEP 12: Q4-G64 Top-K + LSE Pass 1, shares `tnx_q4_g64_gemv_acc`)
//   - `Q4G64TopKPass2Core`         (STEP 13: Q4-G64 Top-K + LSE Pass 2, scalar SSA 0 allocas)
//   - `Q2G64FastMergeCore`         (STEP 16: fast no-rerank Q2-G64 greedy argmax merge)
//   - `Q2W2A8RotQuantCore`         (STEP 19: FWHT + per-64 i8 quant + exact f32 sum, reuses `Fwht256TransformHook`)
// Note: `HINT8_STEP == 4` is dead in v1 (wrapper removed in commit `de2605a`, zero callers in `src/`).

#ifndef QS_NAX_INT8_PKG_E_LMH_CORE_QKH_HPP
#define QS_NAX_INT8_PKG_E_LMH_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

#include "nax_int8/fwht256_row_core.qkh.hpp"
#include "nax_int8/nax_int8_pkg_e_common.qkh.hpp"

namespace qs_hooks {

// ── Shared Q4-G64 GEMV dot-product helper (STEP 10 & STEP 12, zero duplication) ──
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
template <typename XT, int kMaxM, typename Bindings>
static QS_DEVICE QS_FORCEINLINE void tnx_q4_g64_gemv_acc(
    QS_CONST_REF(Bindings) b,
    int n_safe,
    int K,
    int M,
    int lk,
    thread float (&acc)[kMaxM]
) {
    const int nb = K / 256;
    const int ng64 = K / 64;
    const device uchar* w_row = b.qs__op_wq_q4 + size_t(n_safe) * size_t(K / 2);
    const device half* ws_row = reinterpret_cast<const device half*>(b.qs__op_ws_q4) + size_t(n_safe) * size_t(ng64);
    const device XT* x_rot = reinterpret_cast<const device XT*>(b.qs__op_x_rot);

    const ushort4 q4_mask_h = ushort4(0x6400u);
    const half4 q4_bias_h = half4(1032.0h);
#define Q4_LMH_DECODE8(u_, w_lo_, w_hi_)                                                     \
    do {                                                                                     \
        const uint uv_ = (u_);                                                               \
        const ushort4 nl_ = ushort4(uv_, uv_ >> 4, uv_ >> 8, uv_ >> 12) & ushort4(0xFu);     \
        const ushort4 nh_ = ushort4(uv_ >> 16, uv_ >> 20, uv_ >> 24, uv_ >> 28) & ushort4(0xFu); \
        (w_lo_) = as_type<half4>(nl_ | q4_mask_h) - q4_bias_h;                               \
        (w_hi_) = as_type<half4>(nh_ | q4_mask_h) - q4_bias_h;                               \
    } while (0)

    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    if (nb > 0) {
        const int k_init = lk * 32;
        uint4 pw_cur = *reinterpret_cast<const device uint4*>(w_row + (k_init >> 1));
        float ws_cur = float(ws_row[lk >> 1]);
        for (int blk = 0; blk < nb; ++blk) {
            uint4 pw_nxt = uint4(0u);
            float ws_nxt = 0.0f;
            if (blk + 1 < nb) {
                const int k_nxt = (blk + 1) * 256 + lk * 32;
                pw_nxt = *reinterpret_cast<const device uint4*>(w_row + (k_nxt >> 1));
                ws_nxt = float(ws_row[(blk + 1) * 4 + (lk >> 1)]);
            }
            half4 w0, w1, w2, w3, w4, w5, w6, w7;
            Q4_LMH_DECODE8(pw_cur.x, w0, w1);
            Q4_LMH_DECODE8(pw_cur.y, w2, w3);
            Q4_LMH_DECODE8(pw_cur.z, w4, w5);
            Q4_LMH_DECODE8(pw_cur.w, w6, w7);
            const int k = blk * 256 + lk * 32;
            for (int m = 0; m < M; ++m) {
                const device metal::vec<XT, 4>* xp = reinterpret_cast<const device metal::vec<XT, 4>*>(
                    x_rot + size_t(m) * size_t(K) + size_t(k)
                );
                half4 ha = w0 * half4(xp[0]);
                ha = metal::fma(w1, half4(xp[1]), ha);
                ha = metal::fma(w2, half4(xp[2]), ha);
                ha = metal::fma(w3, half4(xp[3]), ha);
                ha = metal::fma(w4, half4(xp[4]), ha);
                ha = metal::fma(w5, half4(xp[5]), ha);
                ha = metal::fma(w6, half4(xp[6]), ha);
                ha = metal::fma(w7, half4(xp[7]), ha);
                const float d = float(ha.x) + float(ha.y) + float(ha.z) + float(ha.w);
                acc[m] = metal::fma(d, ws_cur, acc[m]);
            }
            pw_cur = pw_nxt;
            ws_cur = ws_nxt;
        }
    }
#undef Q4_LMH_DECODE8

    for (int m = 0; m < M; ++m) {
        acc[m] += metal::simd_shuffle_xor(acc[m], ushort(1));
        acc[m] += metal::simd_shuffle_xor(acc[m], ushort(2));
        acc[m] += metal::simd_shuffle_xor(acc[m], ushort(4));
    }
}
#endif

// ── Loaders & Stores ──
template <int kXDt, int kMaxMVal>
struct LmhXRotLoaderImpl {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kXDtCode = kXDt; // 0=f16, 1=bf16, 2=f32
    QS_STATIC_CONSTEXPR int kMaxM = kMaxMVal;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        if constexpr (kXDt == 0) return qs_f16_to_f32(ctx.qs__op_x_rot[ctx.col_idx]);
        else if constexpr (kXDt == 1) return qs_bf16_to_f32(ctx.qs__op_x_rot[ctx.col_idx]);
        else return ctx.qs__op_x_rot[ctx.col_idx];
    }
};
#define QS_DEF_LMH_XROT_LOADER(NAME_, XDT_, MAXM_)                          \
struct NAME_ {                                                              \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;                       \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;                      \
    QS_STATIC_CONSTEXPR int kXDtCode = XDT_;                                \
    QS_STATIC_CONSTEXPR int kMaxM = MAXM_;                                  \
    template <typename CtxT>                                                \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {   \
        return LmhXRotLoaderImpl<XDT_, MAXM_>::apply(ctx);                  \
    }                                                                       \
};
QS_DEF_LMH_XROT_LOADER(LmhXRotF16Bm1Loader, 0, 1)
QS_DEF_LMH_XROT_LOADER(LmhXRotF16Bm16Loader, 0, 16)
QS_DEF_LMH_XROT_LOADER(LmhXRotBf16Bm1Loader, 1, 1)
QS_DEF_LMH_XROT_LOADER(LmhXRotBf16Bm16Loader, 1, 16)
QS_DEF_LMH_XROT_LOADER(LmhXRotF32Bm1Loader, 2, 1)
QS_DEF_LMH_XROT_LOADER(LmhXRotF32Bm16Loader, 2, 16)
#undef QS_DEF_LMH_XROT_LOADER

struct LmhOutVLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return ctx.qs__op_out_v[ctx.col_idx]; }
};

struct LmhWqI8Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return (float)ctx.qs__op_wq[ctx.col_idx]; }
};

template <int kXDt>
struct LmhS19XLoaderImpl {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kXDtCode = kXDt; // 0=bf16, 1=f16, 2=f32
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        if constexpr (kXDt == 0) return qs_bf16_to_f32(ctx.qs__op_x[ctx.col_idx]);
        else if constexpr (kXDt == 1) return qs_f16_to_f32(ctx.qs__op_x[ctx.col_idx]);
        else return ctx.qs__op_x[ctx.col_idx];
    }
};
#define QS_DEF_LMH_S19_XLOADER(NAME_, XDT_)                                 \
struct NAME_ {                                                              \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;                       \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;                      \
    QS_STATIC_CONSTEXPR int kXDtCode = XDT_;                                \
    template <typename CtxT>                                                \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {   \
        return LmhS19XLoaderImpl<XDT_>::apply(ctx);                         \
    }                                                                       \
};
QS_DEF_LMH_S19_XLOADER(LmhS19Xbf16Loader, 0)
QS_DEF_LMH_S19_XLOADER(LmhS19Xf16Loader, 1)
QS_DEF_LMH_S19_XLOADER(LmhS19Xf32Loader, 2)
#undef QS_DEF_LMH_S19_XLOADER

struct LmhOutVStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_out_v[ctx.col_idx] = v;
        return v;
    }
};

struct LmhPmassStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_pmass[ctx.col_idx] = v;
        return v;
    }
};

struct LmhQ4Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u8 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_u8 o = (qs_u8)v;
        ctx.qs__op_wq_q4[ctx.col_idx] = o;
        return o;
    }
};

struct LmhTopIdsStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_i32 o = (qs_i32)v;
        ctx.qs__op_top_ids[ctx.col_idx] = o;
        return o;
    }
};

template <int kOutDt>
struct LmhS19StoreImpl {
    QS_STATIC_CONSTEXPR int kOutDtCode = kOutDt; // 0=bf16, 1=f16, 2=f32
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_i8 o = (qs_i8)v;
        ctx.qs__op_xq[ctx.col_idx] = o;
        return o;
    }
};
#define QS_DEF_LMH_S19_STORE(NAME_, OUTDT_)                                 \
struct NAME_ {                                                              \
    QS_STATIC_CONSTEXPR int kOutDtCode = OUTDT_;                            \
    template <typename CtxT>                                                \
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(float v, QS_CONST_REF(CtxT) ctx) { \
        return LmhS19StoreImpl<OUTDT_>::apply(v, ctx);                      \
    }                                                                       \
};
QS_DEF_LMH_S19_STORE(LmhS19OutBf16Store, 0)
QS_DEF_LMH_S19_STORE(LmhS19OutF16Store, 1)
QS_DEF_LMH_S19_STORE(LmhS19OutF32Store, 2)
#undef QS_DEF_LMH_S19_STORE

} // namespace qs_hooks

namespace qs_cores {

// =============================================================================
// Core 1: Hint8BlockArgmaxCore (`src/w8a8/hint8_decode.metal` STEP 6)
// Restores v1 w4_cur/w4_nxt prefetch, supports fast_mode 0..3, B_BLK 64/128/256,
// IS_ROW_MODE 0/1, HAS_MASK 0/1, OUT_DT bf16/f16/f32, XT f16/bf16/f32, M 1..16.
// =============================================================================
struct Hint8BlockArgmaxCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return (Binding::in_t::kMaxM == 1) ? 64u : 1024u; // BM * 8 * (4+4)
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename XT, int kMaxM, int B_BLK, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_bblk(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem,
        thread float (&acc0)[kMaxM],
        thread float (&acc1)[kMaxM],
        int tgid,
        uint sgi,
        uint lane
    ) {
        using namespace metal;
        constexpr int LPR = B_BLK / 16;
        constexpr int BASE_ROWS_SG = 32 / LPR;

        const int K = int(tnx_fc_n8g_k);
        const int N_TOT = int(tnx_fc_n8g_n);
        const int VOCAB = int(tnx_fc_lmh_vocab);
        const int NUM_TGS = int(tnx_fc_lmh_num_tgs);
        const int M = (kMaxM == 1) ? 1 : min(int(tnx_fc_n8g_m), kMaxM);
        const bool is_row = (tnx_fc_n8g_row != 0u);
        const bool has_mask = (tnx_fc_lmh_has_mask != 0u);
        const uint out_dt_code = tnx_fc_lmh_out_dt;
        const uint fast_mode = tnx_fc_n8g_fast; // 0: nsg8 rpt1, 1: nsg4 rpt2, 2: nsg8 rpt2, 3: nsg4 pair1
        const int NSG = (fast_mode == 1u || fast_mode == 3u) ? 4 : 8;
        const int RPT = (fast_mode == 1u || fast_mode == 2u) ? 2 : 1;
        const bool pair_mode = (fast_mode == 3u);
        const int ROWS_SG = BASE_ROWS_SG * RPT;
        const int BN = NSG * ROWS_SG;
        const int nb = K / B_BLK;

        const uint tid = sgi * 32u + lane;
        const int row_in_sg = int(lane) / LPR;
        const int lk = int(lane) & (LPR - 1);
        const int n0 = tgid * BN;
        const device XT* x_rot = reinterpret_cast<const device XT*>(b.qs__op_x_rot);

        const int n_row0 = n0 + int(sgi) * ROWS_SG + row_in_sg;
        const int n_row1 = n_row0 + BASE_ROWS_SG;
        const bool live0 = (n_row0 < VOCAB);
        const bool live1 = (RPT == 2) && (n_row1 < VOCAB);
        const int n_safe0 = min(n_row0, VOCAB - 1);
        const int n_safe1 = min(n_row1, VOCAB - 1);
        const size_t w_off0 = size_t(n_safe0) * size_t(K);
        const size_t w_off1 = size_t(n_safe1) * size_t(K);

        for (int m = 0; m < M; ++m) {
            acc0[m] = 0.0f;
            acc1[m] = 0.0f;
        }

        if (nb > 0) {
            const int k_init = lk * 16;
            if (pair_mode) {
                uint4 w4_c0 = *reinterpret_cast<const device uint4*>(b.qs__op_wq + w_off0 + k_init);
                float ws_c0 = is_row ? 1.0f : float(b.qs__op_ws[size_t(n_safe0)]);
                uint4 w4_c1 = uint4(0u);
                float ws_c1 = 0.0f;
                if (1 < nb) {
                    w4_c1 = *reinterpret_cast<const device uint4*>(b.qs__op_wq + w_off0 + B_BLK + k_init);
                    if (!is_row) ws_c1 = float(b.qs__op_ws[size_t(N_TOT) + size_t(n_safe0)]);
                }
                for (int blk = 0; blk < nb; blk += 2) {
                    uint4 w4_n0 = uint4(0u), w4_n1 = uint4(0u);
                    float ws_n0 = 0.0f, ws_n1 = 0.0f;
                    if (blk + 2 < nb) {
                        w4_n0 = *reinterpret_cast<const device uint4*>(b.qs__op_wq + w_off0 + (blk + 2) * B_BLK + k_init);
                        if (!is_row) ws_n0 = float(b.qs__op_ws[size_t(blk + 2) * size_t(N_TOT) + size_t(n_safe0)]);
                    }
                    if (blk + 3 < nb) {
                        w4_n1 = *reinterpret_cast<const device uint4*>(b.qs__op_wq + w_off0 + (blk + 3) * B_BLK + k_init);
                        if (!is_row) ws_n1 = float(b.qs__op_ws[size_t(blk + 3) * size_t(N_TOT) + size_t(n_safe0)]);
                    }
                    {
                        const int k = blk * B_BLK + k_init;
                        for (int m = 0; m < M; ++m) {
                            const float d = qs_hooks::tnx_h8_dot_x16_w4<XT>(x_rot + size_t(m) * size_t(K) + k, w4_c0);
                            acc0[m] = is_row ? (acc0[m] + d) : fma(d, ws_c0, acc0[m]);
                        }
                    }
                    if (blk + 1 < nb) {
                        const int k1 = (blk + 1) * B_BLK + k_init;
                        for (int m = 0; m < M; ++m) {
                            const float d = qs_hooks::tnx_h8_dot_x16_w4<XT>(x_rot + size_t(m) * size_t(K) + k1, w4_c1);
                            acc0[m] = is_row ? (acc0[m] + d) : fma(d, ws_c1, acc0[m]);
                        }
                    }
                    w4_c0 = w4_n0; w4_c1 = w4_n1;
                    ws_c0 = ws_n0; ws_c1 = ws_n1;
                }
            } else {
                uint4 w4_c0 = *reinterpret_cast<const device uint4*>(b.qs__op_wq + w_off0 + k_init);
                uint4 w4_c1 = (RPT == 2) ? *reinterpret_cast<const device uint4*>(b.qs__op_wq + w_off1 + k_init) : uint4(0u);
                float ws_c0 = is_row ? 1.0f : float(b.qs__op_ws[size_t(n_safe0)]);
                float ws_c1 = (!is_row && RPT == 2) ? float(b.qs__op_ws[size_t(n_safe1)]) : 0.0f;
                for (int blk = 0; blk < nb; ++blk) {
                    uint4 w4_n0 = uint4(0u), w4_n1 = uint4(0u);
                    float ws_n0 = 0.0f, ws_n1 = 0.0f;
                    if (blk + 1 < nb) {
                        const int k_nxt = (blk + 1) * B_BLK + k_init;
                        w4_n0 = *reinterpret_cast<const device uint4*>(b.qs__op_wq + w_off0 + k_nxt);
                        if (!is_row) ws_n0 = float(b.qs__op_ws[size_t(blk + 1) * size_t(N_TOT) + size_t(n_safe0)]);
                        if (RPT == 2) {
                            w4_n1 = *reinterpret_cast<const device uint4*>(b.qs__op_wq + w_off1 + k_nxt);
                            if (!is_row) ws_n1 = float(b.qs__op_ws[size_t(blk + 1) * size_t(N_TOT) + size_t(n_safe1)]);
                        }
                    }
                    const int k = blk * B_BLK + k_init;
                    if constexpr (kMaxM == 1) {
                        float4 x0, x1, x2, x3;
                        qs_hooks::tnx_h8_load_x16<XT>(x_rot + k, x0, x1, x2, x3);
                        {
                            const float d = dot(x0, float4(as_type<char4>(w4_c0.x))) +
                                            dot(x1, float4(as_type<char4>(w4_c0.y))) +
                                            dot(x2, float4(as_type<char4>(w4_c0.z))) +
                                            dot(x3, float4(as_type<char4>(w4_c0.w)));
                            acc0[0] = is_row ? (acc0[0] + d) : fma(d, ws_c0, acc0[0]);
                        }
                        if (RPT == 2) {
                            const float d = dot(x0, float4(as_type<char4>(w4_c1.x))) +
                                            dot(x1, float4(as_type<char4>(w4_c1.y))) +
                                            dot(x2, float4(as_type<char4>(w4_c1.z))) +
                                            dot(x3, float4(as_type<char4>(w4_c1.w)));
                            acc1[0] = is_row ? (acc1[0] + d) : fma(d, ws_c1, acc1[0]);
                        }
                    } else {
                        for (int m = 0; m < M; ++m) {
                            const float d = qs_hooks::tnx_h8_dot_x16_w4<XT>(x_rot + size_t(m) * size_t(K) + k, w4_c0);
                            acc0[m] = is_row ? (acc0[m] + d) : fma(d, ws_c0, acc0[m]);
                        }
                        if (RPT == 2) {
                            for (int m = 0; m < M; ++m) {
                                const float d = qs_hooks::tnx_h8_dot_x16_w4<XT>(x_rot + size_t(m) * size_t(K) + k, w4_c1);
                                acc1[m] = is_row ? (acc1[m] + d) : fma(d, ws_c1, acc1[m]);
                            }
                        }
                    }
                    w4_c0 = w4_n0; w4_c1 = w4_n1;
                    ws_c0 = ws_n0; ws_c1 = ws_n1;
                }
            }
        }

        for (int m = 0; m < M; ++m) {
#pragma clang loop unroll(full)
            for (ushort off = 1u; off < ushort(LPR); off <<= 1u) {
                acc0[m] += simd_shuffle_xor(acc0[m], off);
                if (RPT == 2) acc1[m] += simd_shuffle_xor(acc1[m], off);
            }
        }

        const uint cap_bits = p.qs__op_softcap_bits;
        const uint inv_cap_bits = p.qs__op_inv_softcap_bits;
        const bool masked0 = (lk == 0 && live0 && has_mask) ? (b.qs__op_mask[n_row0] != 0u) : false;
        const bool active0 = (lk == 0) && live0 && !masked0;
        const float ws_r0 = (is_row && active0) ? float(b.qs__op_ws[n_row0]) : 1.0f;
        const bool masked1 = (RPT == 2 && lk == 0 && live1 && has_mask) ? (b.qs__op_mask[n_row1] != 0u) : false;
        const bool active1 = (RPT == 2) && (lk == 0) && live1 && !masked1;
        const float ws_r1 = (is_row && active1) ? float(b.qs__op_ws[n_row1]) : 1.0f;

        threadgroup float* tg_v = reinterpret_cast<threadgroup float*>(smem);
        threadgroup int* tg_i = reinterpret_cast<threadgroup int*>(tg_v + M * NSG);
        for (int m = 0; m < M; ++m) {
            float bv = -INFINITY;
            int bi = VOCAB;
            if (active0) {
                const float raw_acc = is_row ? (acc0[m] * ws_r0) : acc0[m];
                const float cval = qs_hooks::tnx_lmh_round_cap(raw_acc, out_dt_code, cap_bits, inv_cap_bits);
                if (!isnan(cval) && cval != -INFINITY) {
                    if (cval > bv || (cval == bv && n_row0 < bi)) { bv = cval; bi = n_row0; }
                }
            }
            if (active1) {
                const float raw_acc = is_row ? (acc1[m] * ws_r1) : acc1[m];
                const float cval = qs_hooks::tnx_lmh_round_cap(raw_acc, out_dt_code, cap_bits, inv_cap_bits);
                if (!isnan(cval) && cval != -INFINITY) {
                    if (cval > bv || (cval == bv && n_row1 < bi)) { bv = cval; bi = n_row1; }
                }
            }
#pragma clang loop unroll(full)
            for (ushort off = ushort(LPR); off < 32u; off <<= 1u) {
                const float ov = simd_shuffle_xor(bv, off);
                const int oi = simd_shuffle_xor(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0u) {
                tg_v[m * NSG + int(sgi)] = bv;
                tg_i[m * NSG + int(sgi)] = bi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < uint(M)) {
            const uint m = tid;
            float gmx = tg_v[m * uint(NSG) + 0u];
            int gid = tg_i[m * uint(NSG) + 0u];
            for (uint s = 1u; s < uint(NSG); ++s) {
                const float ov = tg_v[m * uint(NSG) + s];
                const int oi = tg_i[m * uint(NSG) + s];
                if (ov > gmx || (ov == gmx && oi < gid)) { gmx = ov; gid = oi; }
            }
            const size_t at = size_t(m) * size_t(NUM_TGS) + size_t(tgid);
            b.qs__op_out_v[at] = gmx;
            b.qs__op_out_i[at] = gid;
        }
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        constexpr int kXDt = Binding::in_t::kXDtCode;
        constexpr int kMaxM = Binding::in_t::kMaxM;
        const int tgid = int(QS_BLOCK_IDX_X());
        const uint sgi = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        float acc0[kMaxM], acc1[kMaxM];
        if constexpr (kXDt == 0) {
            if (tnx_fc_n8g_bblk == 64u) run_bblk<half, kMaxM, 64>(b, p, smem, acc0, acc1, tgid, sgi, lane);
            else if (tnx_fc_n8g_bblk == 128u) run_bblk<half, kMaxM, 128>(b, p, smem, acc0, acc1, tgid, sgi, lane);
            else run_bblk<half, kMaxM, 256>(b, p, smem, acc0, acc1, tgid, sgi, lane);
        } else if constexpr (kXDt == 1) {
            if (tnx_fc_n8g_bblk == 64u) run_bblk<bfloat, kMaxM, 64>(b, p, smem, acc0, acc1, tgid, sgi, lane);
            else if (tnx_fc_n8g_bblk == 128u) run_bblk<bfloat, kMaxM, 128>(b, p, smem, acc0, acc1, tgid, sgi, lane);
            else run_bblk<bfloat, kMaxM, 256>(b, p, smem, acc0, acc1, tgid, sgi, lane);
        } else {
            if (tnx_fc_n8g_bblk == 64u) run_bblk<float, kMaxM, 64>(b, p, smem, acc0, acc1, tgid, sgi, lane);
            else if (tnx_fc_n8g_bblk == 128u) run_bblk<float, kMaxM, 128>(b, p, smem, acc0, acc1, tgid, sgi, lane);
            else run_bblk<float, kMaxM, 256>(b, p, smem, acc0, acc1, tgid, sgi, lane);
        }
#else
        (void)b; (void)p; (void)smem;
#endif
    }
};

// =============================================================================
// Core 2: Hint8BlockArgmaxReduceCore (`src/w8a8/hint8_decode.metal` STEP 7)
// =============================================================================
struct Hint8BlockArgmaxReduceCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() { return 64u; }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        const int VOCAB = int(tnx_fc_lmh_vocab);
        const uint NUM_TGS = tnx_fc_lmh_num_tgs;
        const uint SHARDS = tnx_fc_lmh_shards;

        const uint m = uint(QS_BLOCK_IDX_Y());
        const uint shard = uint(QS_BLOCK_IDX_X());
        const uint sg = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        const uint tid = sg * 32u + lane;

        const uint chunk = (NUM_TGS + SHARDS - 1u) / SHARDS;
        const uint lo = shard * chunk;
        const uint hi = min(NUM_TGS, lo + chunk);
        const size_t row_off = size_t(m) * size_t(NUM_TGS);

        float bv = -INFINITY;
        int bi = VOCAB;
        for (uint col = lo + tid; col < hi; col += 256u) {
            const float v = b.qs__op_out_v[row_off + col];
            const int id = b.qs__op_out_i[row_off + col];
            if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
        }
        for (ushort off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_xor(bv, off);
            const int oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }

        threadgroup float* tg_mx = reinterpret_cast<threadgroup float*>(smem);
        threadgroup int* tg_id = reinterpret_cast<threadgroup int*>(tg_mx + 8);
        if (lane == 0u) {
            tg_mx[sg] = bv;
            tg_id[sg] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float gmx = tg_mx[0];
            int gid = tg_id[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (tg_mx[s] > gmx || (tg_mx[s] == gmx && tg_id[s] < gid)) {
                    gmx = tg_mx[s];
                    gid = tg_id[s];
                }
            }
            const size_t at = (size_t(m) * size_t(SHARDS) + size_t(shard)) * 4u;
            b.qs__op_pmass[at + 0u] = gmx;
            b.qs__op_pmass[at + 1u] = 0.0f;
            b.qs__op_pmass[at + 2u] = 0.0f;
            b.qs__op_pmass[at + 3u] = as_type<float>(gid);
        }
        (void)p;
#else
        (void)b; (void)p; (void)smem;
#endif
    }
};

// =============================================================================
// Core 3: Hint8ToQ4G64Core (`src/w8a8/hint8_decode.metal` STEP 9, 0 allocas)
// =============================================================================
struct Hint8ToQ4G64Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() { return 0u; }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        const int N = int(tnx_fc_n8g_n);
        const int K = int(tnx_fc_n8g_k);
        const int n_g64 = K / 64;
        const size_t total_g = size_t(N) * size_t(n_g64);
        const size_t idx = size_t(QS_BLOCK_IDX_X()) * 256u + size_t(uint(QS_HW_WARP_ID()) * 32u + uint(QS_HW_LANE_ID()));
        if (idx >= total_g) return;

        const int n = int(idx / size_t(n_g64));
        const int g64 = int(idx % size_t(n_g64));
        const device uint4* win = reinterpret_cast<const device uint4*>(
            b.qs__op_wq + size_t(n) * size_t(K) + size_t(g64) * 64u
        );
        const uint4 v0 = win[0], v1 = win[1], v2 = win[2], v3 = win[3];

        auto max_u32 = [](int ma, uint w) __attribute__((always_inline)) -> int {
            const char4 c = as_type<char4>(w);
            ma = max(ma, abs(int(c.x)));
            ma = max(ma, abs(int(c.y)));
            ma = max(ma, abs(int(c.z)));
            ma = max(ma, abs(int(c.w)));
            return ma;
        };
        int max_abs = 0;
        max_abs = max_u32(max_abs, v0.x); max_abs = max_u32(max_abs, v0.y);
        max_abs = max_u32(max_abs, v0.z); max_abs = max_u32(max_abs, v0.w);
        max_abs = max_u32(max_abs, v1.x); max_abs = max_u32(max_abs, v1.y);
        max_abs = max_u32(max_abs, v1.z); max_abs = max_u32(max_abs, v1.w);
        max_abs = max_u32(max_abs, v2.x); max_abs = max_u32(max_abs, v2.y);
        max_abs = max_u32(max_abs, v2.z); max_abs = max_u32(max_abs, v2.w);
        max_abs = max_u32(max_abs, v3.x); max_abs = max_u32(max_abs, v3.y);
        max_abs = max_u32(max_abs, v3.z); max_abs = max_u32(max_abs, v3.w);

        const float s_blk = float(b.qs__op_ws[size_t(g64 >> 2) * size_t(N) + size_t(n)]);
        const float s_q4 = (max_abs > 0) ? (float(max_abs) / 7.0f) * s_blk : 0.0f;
        const float inv_s = (max_abs > 0) ? (7.0f / float(max_abs)) : 0.0f;
        reinterpret_cast<device half*>(b.qs__op_ws_q4)[size_t(n) * size_t(n_g64) + size_t(g64)] = half(s_q4);

        auto pack_pair = [&](uint wa, uint wb) __attribute__((always_inline)) -> uint {
            const char4 ca = as_type<char4>(wa);
            const char4 cb = as_type<char4>(wb);
            const uint q0 = uint(clamp(int(rint(float(ca.x) * inv_s)), -7, 7) + 8);
            const uint q1 = uint(clamp(int(rint(float(ca.y) * inv_s)), -7, 7) + 8);
            const uint q2 = uint(clamp(int(rint(float(ca.z) * inv_s)), -7, 7) + 8);
            const uint q3 = uint(clamp(int(rint(float(ca.w) * inv_s)), -7, 7) + 8);
            const uint q4 = uint(clamp(int(rint(float(cb.x) * inv_s)), -7, 7) + 8);
            const uint q5 = uint(clamp(int(rint(float(cb.y) * inv_s)), -7, 7) + 8);
            const uint q6 = uint(clamp(int(rint(float(cb.z) * inv_s)), -7, 7) + 8);
            const uint q7 = uint(clamp(int(rint(float(cb.w) * inv_s)), -7, 7) + 8);
            return q0 | (q1 << 4) | (q2 << 8) | (q3 << 12) |
                   (q4 << 16) | (q5 << 20) | (q6 << 24) | (q7 << 28);
        };
        device uint4* wout = reinterpret_cast<device uint4*>(
            b.qs__op_wq_q4 + size_t(n) * size_t(K / 2) + size_t(g64) * 32u
        );
        wout[0] = uint4(pack_pair(v0.x, v0.y), pack_pair(v0.z, v0.w), pack_pair(v1.x, v1.y), pack_pair(v1.z, v1.w));
        wout[1] = uint4(pack_pair(v2.x, v2.y), pack_pair(v2.z, v2.w), pack_pair(v3.x, v3.y), pack_pair(v3.z, v3.w));
        (void)p;
#else
        (void)b; (void)p;
#endif
    }
};

// =============================================================================
// Core 4: Q4G64BlockArgmaxCore (`src/w8a8/hint8_decode.metal` STEP 10)
// =============================================================================
struct Q4G64BlockArgmaxCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return (Binding::in_t::kMaxM == 1) ? 64u : 1024u;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename XT, int kMaxM, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_impl(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem,
        int tgid,
        uint sgi,
        uint lane
    ) {
        using namespace metal;
        constexpr int NSG = 8, LPR = 8, ROWS_SG = 4, BN = 32;
        const int K = int(tnx_fc_n8g_k);
        const int VOCAB = int(tnx_fc_lmh_vocab);
        const int NUM_TGS = int(tnx_fc_lmh_num_tgs);
        const int M = (kMaxM == 1) ? 1 : min(int(tnx_fc_n8g_m), kMaxM);
        const bool has_mask = (tnx_fc_lmh_has_mask != 0u);
        const uint out_dt_code = tnx_fc_lmh_out_dt;

        const uint tid = sgi * 32u + lane;
        const int row_in_sg = int(lane) / LPR;
        const int lk = int(lane) & (LPR - 1);
        const int n = tgid * BN + int(sgi) * ROWS_SG + row_in_sg;
        const bool live_n = (n < VOCAB);
        const int n_safe = min(n, VOCAB - 1);

        float acc[kMaxM];
        qs_hooks::tnx_q4_g64_gemv_acc<XT, kMaxM>(b, n_safe, K, M, lk, acc);

        bool masked = false;
        if (lk == 0 && live_n && has_mask) masked = (b.qs__op_mask[n] != 0u);
        const bool active = (lk == 0) && live_n && !masked;
        const uint cap_bits = p.qs__op_softcap_bits;
        const uint inv_cap_bits = p.qs__op_inv_softcap_bits;

        threadgroup float* tg_v = reinterpret_cast<threadgroup float*>(smem);
        threadgroup int* tg_i = reinterpret_cast<threadgroup int*>(tg_v + M * NSG);
        for (int m = 0; m < M; ++m) {
            float bv = -INFINITY;
            int bi = VOCAB;
            if (active) {
                const float cval = qs_hooks::tnx_lmh_round_cap(acc[m], out_dt_code, cap_bits, inv_cap_bits);
                if (!isnan(cval) && cval != -INFINITY) { bv = cval; bi = n; }
            }
#pragma clang loop unroll(full)
            for (ushort off = ushort(LPR); off < 32u; off <<= 1u) {
                const float ov = simd_shuffle_xor(bv, off);
                const int oi = simd_shuffle_xor(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0u) {
                tg_v[m * NSG + int(sgi)] = bv;
                tg_i[m * NSG + int(sgi)] = bi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < uint(M)) {
            const uint m = tid;
            float gmx = tg_v[m * uint(NSG) + 0u];
            int gid = tg_i[m * uint(NSG) + 0u];
#pragma clang loop unroll(full)
            for (uint s = 1u; s < uint(NSG); ++s) {
                const float ov = tg_v[m * uint(NSG) + s];
                const int oi = tg_i[m * uint(NSG) + s];
                if (ov > gmx || (ov == gmx && oi < gid)) { gmx = ov; gid = oi; }
            }
            const size_t at = size_t(m) * size_t(NUM_TGS) + size_t(tgid);
            b.qs__op_out_v[at] = gmx;
            b.qs__op_out_i[at] = gid;
        }
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        constexpr int kXDt = Binding::in_t::kXDtCode;
        constexpr int kMaxM = Binding::in_t::kMaxM;
        const int tgid = int(QS_BLOCK_IDX_X());
        const uint sgi = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        if constexpr (kXDt == 0) run_impl<half, kMaxM>(b, p, smem, tgid, sgi, lane);
        else if constexpr (kXDt == 1) run_impl<bfloat, kMaxM>(b, p, smem, tgid, sgi, lane);
        else run_impl<float, kMaxM>(b, p, smem, tgid, sgi, lane);
#else
        (void)b; (void)p; (void)smem;
#endif
    }
};

// =============================================================================
// Core 5: Q4G64TopKPass1Core (`src/w8a8/hint8_decode.metal` STEP 12)
// =============================================================================
struct Q4G64TopKPass1Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return (Binding::in_t::kMaxM == 1) ? 256u : 4096u; // BM * 32 * (4+4)
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename XT, int kMaxM, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_impl(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem,
        int tgid,
        uint sgi,
        uint lane
    ) {
        using namespace metal;
        constexpr int NSG = 8, LPR = 8, ROWS_SG = 4, BN = 32;
        const int K = int(tnx_fc_n8g_k);
        const int VOCAB = int(tnx_fc_lmh_vocab);
        const int NUM_TGS = int(tnx_fc_lmh_num_tgs);
        const int TOPK = int(tnx_fc_lmh_topk);
        const int M = (kMaxM == 1) ? 1 : min(int(tnx_fc_n8g_m), kMaxM);
        const bool has_mask = (tnx_fc_lmh_has_mask != 0u);
        const uint out_dt_code = tnx_fc_lmh_out_dt;

        const int row_in_sg = int(lane) / LPR;
        const int lk = int(lane) & (LPR - 1);
        const int n = tgid * BN + int(sgi) * ROWS_SG + row_in_sg;
        const bool live_n = (n < VOCAB);
        const int n_safe = min(n, VOCAB - 1);

        float acc[kMaxM];
        qs_hooks::tnx_q4_g64_gemv_acc<XT, kMaxM>(b, n_safe, K, M, lk, acc);

        bool masked = false;
        if (lk == 0 && live_n && has_mask) masked = (b.qs__op_mask[n] != 0u);
        const bool active = (lk == 0) && live_n && !masked;
        const int tg_row = int(sgi) * ROWS_SG + row_in_sg;
        const uint cap_bits = p.qs__op_softcap_bits;
        const uint inv_cap_bits = p.qs__op_inv_softcap_bits;

        threadgroup float* tg_v = reinterpret_cast<threadgroup float*>(smem);
        threadgroup int* tg_i = reinterpret_cast<threadgroup int*>(tg_v + M * 32);
        if (lk == 0) {
            for (int m = 0; m < M; ++m) {
                float val = -INFINITY;
                int idx = VOCAB;
                if (active) {
                    const float cval = qs_hooks::tnx_lmh_round_cap(acc[m], out_dt_code, cap_bits, inv_cap_bits);
                    if (!isnan(cval) && cval != -INFINITY) { val = cval; idx = n; }
                }
                tg_v[m * 32 + tg_row] = val;
                tg_i[m * 32 + tg_row] = idx;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int m = int(sgi); m < M; m += NSG) {
            float v = tg_v[m * 32 + int(lane)];
            int id = tg_i[m * 32 + int(lane)];
            const float bmax = simd_max(v);
            const float term = (v > -INFINITY && bmax > -INFINITY) ? exp(v - bmax) : 0.0f;
            const float bsum = simd_sum(term);
            const size_t ms_idx = size_t(m) * size_t(NUM_TGS) + size_t(tgid);
            if (lane == 0u) {
                b.qs__op_out_max[ms_idx] = bmax;
                b.qs__op_out_sum[ms_idx] = bsum;
            }
            const size_t base_k = ms_idx * size_t(TOPK);
            for (int r = 0; r < TOPK; ++r) {
                const float best = simd_max(v);
                const uint win = simd_min((v == best) ? lane : 64u);
                const int bid = simd_shuffle(id, ushort(win & 31u));
                if (lane == 0u) {
                    b.qs__op_out_v[base_k + size_t(r)] = best;
                    b.qs__op_out_i[base_k + size_t(r)] = bid;
                }
                if (lane == win) { v = -INFINITY; id = VOCAB; }
            }
        }
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        constexpr int kXDt = Binding::in_t::kXDtCode;
        constexpr int kMaxM = Binding::in_t::kMaxM;
        const int tgid = int(QS_BLOCK_IDX_X());
        const uint sgi = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        if constexpr (kXDt == 0) run_impl<half, kMaxM>(b, p, smem, tgid, sgi, lane);
        else if constexpr (kXDt == 1) run_impl<bfloat, kMaxM>(b, p, smem, tgid, sgi, lane);
        else run_impl<float, kMaxM>(b, p, smem, tgid, sgi, lane);
#else
        (void)b; (void)p; (void)smem;
#endif
    }
};

// =============================================================================
// Core 6: Q4G64TopKPass2Core (`src/w8a8/hint8_decode.metal` STEP 13, 0 allocas!)
// Scalar SSA top-8 registers (`lv0..lv7, li0..li7`) for exact TOPK in 1..8.
// =============================================================================
struct Q4G64TopKPass2Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() { return 576u; } // 8*4 + 8*4 + 64*4 + 64*4

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        const int VOCAB = int(tnx_fc_lmh_vocab);
        const int NUM_TGS = int(tnx_fc_lmh_num_tgs);
        const int TOPK = int(tnx_fc_lmh_topk);

        const uint m = uint(QS_BLOCK_IDX_Y());
        const uint sgi = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        const uint tid = sgi * 32u + lane;

        float lv0 = -INFINITY, lv1 = -INFINITY, lv2 = -INFINITY, lv3 = -INFINITY;
        float lv4 = -INFINITY, lv5 = -INFINITY, lv6 = -INFINITY, lv7 = -INFINITY;
        int li0 = VOCAB, li1 = VOCAB, li2 = VOCAB, li3 = VOCAB;
        int li4 = VOCAB, li5 = VOCAB, li6 = VOCAB, li7 = VOCAB;
        float cur_m = -INFINITY;
        float cur_s = 0.0f;

#define S13_INS(IDX_, LV_, LI_)                                              \
        if ((IDX_) < TOPK) {                                                 \
            const bool gt_ = (c > (LV_)) || (c == (LV_) && ci < (LI_));      \
            const float tv_ = (LV_);                                         \
            const int ti_ = (LI_);                                           \
            (LV_) = gt_ ? c : tv_;                                           \
            (LI_) = gt_ ? ci : ti_;                                          \
            c = gt_ ? tv_ : c;                                               \
            ci = gt_ ? ti_ : ci;                                             \
        }

        const size_t row_off = size_t(m) * size_t(NUM_TGS);
        for (uint col = tid; col < uint(NUM_TGS); col += 256u) {
            const size_t ms_idx = row_off + size_t(col);
            const float bm = b.qs__op_out_max[ms_idx];
            const float bs = b.qs__op_out_sum[ms_idx];
            if (bm > -INFINITY && bs > 0.0f) {
                if (cur_m == -INFINITY) {
                    cur_m = bm; cur_s = bs;
                } else if (bm > cur_m) {
                    cur_s = cur_s * exp(cur_m - bm) + bs;
                    cur_m = bm;
                } else {
                    cur_s += bs * exp(bm - cur_m);
                }
            }

            const size_t base_k = ms_idx * size_t(TOPK);
            for (int r = 0; r < TOPK; ++r) {
                float c = b.qs__op_out_v[base_k + size_t(r)];
                int ci = b.qs__op_out_i[base_k + size_t(r)];
                const float last_v = (TOPK == 1) ? lv0 : (TOPK == 2) ? lv1 : (TOPK == 3) ? lv2 :
                                     (TOPK == 4) ? lv3 : (TOPK == 5) ? lv4 : (TOPK == 6) ? lv5 :
                                     (TOPK == 7) ? lv6 : lv7;
                const int last_i = (TOPK == 1) ? li0 : (TOPK == 2) ? li1 : (TOPK == 3) ? li2 :
                                   (TOPK == 4) ? li3 : (TOPK == 5) ? li4 : (TOPK == 6) ? li5 :
                                   (TOPK == 7) ? li6 : li7;
                if (!(c > last_v || (c == last_v && ci < last_i))) break;
                S13_INS(0, lv0, li0); S13_INS(1, lv1, li1); S13_INS(2, lv2, li2); S13_INS(3, lv3, li3);
                S13_INS(4, lv4, li4); S13_INS(5, lv5, li5); S13_INS(6, lv6, li6); S13_INS(7, lv7, li7);
            }
        }
#undef S13_INS

        threadgroup float* tg_m = reinterpret_cast<threadgroup float*>(smem);
        threadgroup float* tg_s = tg_m + 8;
        threadgroup float* sv = tg_s + 8;
        threadgroup int* si = reinterpret_cast<threadgroup int*>(sv + 64);

        const float sg_m = simd_max(cur_m);
        const float sg_s = simd_sum((cur_m > -INFINITY && sg_m > -INFINITY) ? (cur_s * exp(cur_m - sg_m)) : 0.0f);
        if (lane == 0u) {
            tg_m[sgi] = sg_m;
            tg_s[sgi] = sg_s;
        }

        for (int r = 0; r < TOPK; ++r) {
            const float best = simd_max(lv0);
            const uint best_idu = simd_min((lv0 == best) ? uint(li0) : 0xFFFFFFFFu);
            const uint win = simd_min((lv0 == best && uint(li0) == best_idu) ? lane : 64u);
            if (lane == 0u) {
                sv[sgi * uint(TOPK) + uint(r)] = best;
                si[sgi * uint(TOPK) + uint(r)] = int(best_idu);
            }
            if (lane == win) {
                lv0 = lv1; li0 = li1; lv1 = lv2; li1 = li2;
                lv2 = lv3; li2 = li3; lv3 = lv4; li3 = li4;
                lv4 = lv5; li4 = li5; lv5 = lv6; li5 = li6;
                lv6 = lv7; li6 = li7; lv7 = -INFINITY; li7 = VOCAB;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi != 0u) return;

        const float tm = (lane < 8u) ? tg_m[lane] : -INFINITY;
        const float ts = (lane < 8u) ? tg_s[lane] : 0.0f;
        const float gm = simd_max(tm);
        const float gs = simd_sum((tm > -INFINITY && gm > -INFINITY) ? (ts * exp(tm - gm)) : 0.0f);
        const float lse = (gm > -INFINITY && gs > 0.0f) ? (gm + log(gs)) : 0.0f;

        lv0 = (lane < 8u && 0 < TOPK) ? sv[lane * uint(TOPK) + 0u] : -INFINITY;
        lv1 = (lane < 8u && 1 < TOPK) ? sv[lane * uint(TOPK) + 1u] : -INFINITY;
        lv2 = (lane < 8u && 2 < TOPK) ? sv[lane * uint(TOPK) + 2u] : -INFINITY;
        lv3 = (lane < 8u && 3 < TOPK) ? sv[lane * uint(TOPK) + 3u] : -INFINITY;
        lv4 = (lane < 8u && 4 < TOPK) ? sv[lane * uint(TOPK) + 4u] : -INFINITY;
        lv5 = (lane < 8u && 5 < TOPK) ? sv[lane * uint(TOPK) + 5u] : -INFINITY;
        lv6 = (lane < 8u && 6 < TOPK) ? sv[lane * uint(TOPK) + 6u] : -INFINITY;
        lv7 = (lane < 8u && 7 < TOPK) ? sv[lane * uint(TOPK) + 7u] : -INFINITY;
        li0 = (lane < 8u && 0 < TOPK) ? si[lane * uint(TOPK) + 0u] : VOCAB;
        li1 = (lane < 8u && 1 < TOPK) ? si[lane * uint(TOPK) + 1u] : VOCAB;
        li2 = (lane < 8u && 2 < TOPK) ? si[lane * uint(TOPK) + 2u] : VOCAB;
        li3 = (lane < 8u && 3 < TOPK) ? si[lane * uint(TOPK) + 3u] : VOCAB;
        li4 = (lane < 8u && 4 < TOPK) ? si[lane * uint(TOPK) + 4u] : VOCAB;
        li5 = (lane < 8u && 5 < TOPK) ? si[lane * uint(TOPK) + 5u] : VOCAB;
        li6 = (lane < 8u && 6 < TOPK) ? si[lane * uint(TOPK) + 6u] : VOCAB;
        li7 = (lane < 8u && 7 < TOPK) ? si[lane * uint(TOPK) + 7u] : VOCAB;

        for (int r = 0; r < TOPK; ++r) {
            const float best = simd_max(lv0);
            const uint best_idu = simd_min((lv0 == best) ? uint(li0) : 0xFFFFFFFFu);
            const uint win = simd_min((lv0 == best && uint(li0) == best_idu) ? lane : 64u);
            if (lane == 0u) {
                const size_t out_at = size_t(m) * size_t(TOPK) + size_t(r);
                b.qs__op_top_ids[out_at] = (best > -INFINITY && gm > -INFINITY && best_idu < uint(VOCAB)) ? int(best_idu) : 0;
                b.qs__op_top_lps[out_at] = (best > -INFINITY && gm > -INFINITY) ? (best - lse) : -INFINITY;
            }
            if (lane == win) {
                lv0 = lv1; li0 = li1; lv1 = lv2; li1 = li2;
                lv2 = lv3; li2 = li3; lv3 = lv4; li3 = li4;
                lv4 = lv5; li4 = li5; lv5 = lv6; li5 = li6;
                lv6 = lv7; li6 = li7; lv7 = -INFINITY; li7 = VOCAB;
            }
        }
        (void)p;
#else
        (void)b; (void)p; (void)smem;
#endif
    }
};

// =============================================================================
// Core 7: Q2G64FastMergeCore (`src/w8a8/hint8_decode.metal` STEP 16)
// =============================================================================
struct Q2G64FastMergeCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() { return 64u; }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace metal;
        constexpr uint TG_SIZE = 256u;
        constexpr uint NSIMD = 8u;
        const int VOCAB = int(tnx_fc_lmh_vocab);
        const uint NUM_TGS = tnx_fc_lmh_num_tgs;

        const uint m = uint(QS_BLOCK_IDX_Y());
        const uint sgi = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        const uint tid = sgi * 32u + lane;

        float bv = -INFINITY;
        int bi = VOCAB;
        const size_t row_off = size_t(m) * size_t(NUM_TGS);
        for (uint i = tid; i < NUM_TGS; i += TG_SIZE) {
            const float fv = b.qs__op_out_v[row_off + size_t(i)];
            const int iv = b.qs__op_out_i[row_off + size_t(i)];
            if (isfinite(fv) && iv >= 0 && iv < VOCAB) {
                if (fv > bv || (fv == bv && iv < bi)) { bv = fv; bi = iv; }
            }
        }

        const float sg_max = simd_max(bv);
        const uint sg_idu = simd_min((bv == sg_max) ? uint(bi) : 0xFFFFFFFFu);
        threadgroup float* tg_v = reinterpret_cast<threadgroup float*>(smem);
        threadgroup int* tg_i = reinterpret_cast<threadgroup int*>(tg_v + NSIMD);
        if (lane == 0u) {
            tg_v[sgi] = sg_max;
            tg_i[sgi] = isfinite(sg_max) ? int(sg_idu) : VOCAB;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgi == 0u) {
            const float tv = (lane < NSIMD) ? tg_v[lane] : -INFINITY;
            const int ti = (lane < NSIMD) ? tg_i[lane] : VOCAB;
            const float best = simd_max(tv);
            const uint best_idu = simd_min((tv == best) ? uint(ti) : 0xFFFFFFFFu);
            if (lane == 0u) {
                b.qs__op_top_ids[m] = (isfinite(best) && best_idu < uint(VOCAB)) ? int(best_idu) : 0;
            }
        }
        (void)p;
#else
        (void)b; (void)p; (void)smem;
#endif
    }
};

// =============================================================================
// Core 8: Q2W2A8RotQuantCore (`src/w8a8/hint8_decode.metal` STEP 19)
// Reuses `Fwht256TransformHook`, exact sequential `amax` from 0.0f & `lsum` from +0.0f,
// 0 SMEM, 0 allocas, grid `{ceilDiv(K / H_BLK, 4), M, 1}`, TG `(128, 1, 1)`.
// =============================================================================
struct Q2W2A8RotQuantCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() { return 0u; }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename XT, typename OT, int H_BLK, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run_hblk(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        uint tgid_x,
        uint tgid_y,
        uint sgi,
        uint lane
    ) {
        using namespace metal;
        constexpr int NSG = 4;
        constexpr int RR = H_BLK / 32;
        constexpr int G64_PER_HBLK = H_BLK / 64;
        constexpr int LANES_PER_G64 = 64 / RR;

        const int M = int(p.qs__op_m_rows);
        const int K = int(tnx_fc_n8g_k);
        const int nb = K / H_BLK;
        const float c = as_type<float>(tnx_fc_n8g_invb);
        const int seg = int(tgid_x) * NSG + int(sgi);
        const int m = int(tgid_y);
        if (seg >= nb || m >= M) return;

        const size_t row = size_t(m) * size_t(K);
        const int k0 = seg * H_BLK + int(lane) * RR;
        const device XT* x_in = reinterpret_cast<const device XT*>(b.qs__op_x);
        device OT* x_rot = reinterpret_cast<device OT*>(b.qs__op_x_rot);

        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
        v0 = float(x_in[row + size_t(k0 + 0)]) * tnx_splitmix_sign(size_t(k0 + 0));
        v1 = float(x_in[row + size_t(k0 + 1)]) * tnx_splitmix_sign(size_t(k0 + 1));
        if constexpr (RR >= 4) {
            v2 = float(x_in[row + size_t(k0 + 2)]) * tnx_splitmix_sign(size_t(k0 + 2));
            v3 = float(x_in[row + size_t(k0 + 3)]) * tnx_splitmix_sign(size_t(k0 + 3));
        }
        if constexpr (RR == 8) {
            v4 = float(x_in[row + size_t(k0 + 4)]) * tnx_splitmix_sign(size_t(k0 + 4));
            v5 = float(x_in[row + size_t(k0 + 5)]) * tnx_splitmix_sign(size_t(k0 + 5));
            v6 = float(x_in[row + size_t(k0 + 6)]) * tnx_splitmix_sign(size_t(k0 + 6));
            v7 = float(x_in[row + size_t(k0 + 7)]) * tnx_splitmix_sign(size_t(k0 + 7));
        }

        if constexpr (H_BLK == 256) {
            qs_hooks::Fwht256TransformHook::fwht256_scaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);
        } else if constexpr (H_BLK == 128) {
            qs_hooks::Fwht256TransformHook::fwht128_scaled(v0, v1, v2, v3, lane, c);
        } else {
            qs_hooks::Fwht256TransformHook::fwht64_scaled(v0, v1, lane, c);
        }

        // Write rotated x_rot
        *reinterpret_cast<device vec<OT, 2>*>(x_rot + row + size_t(k0 + 0)) = vec<OT, 2>(OT(v0), OT(v1));
        if constexpr (RR >= 4) {
            *reinterpret_cast<device vec<OT, 2>*>(x_rot + row + size_t(k0 + 2)) = vec<OT, 2>(OT(v2), OT(v3));
        }
        if constexpr (RR == 8) {
            *reinterpret_cast<device vec<OT, 2>*>(x_rot + row + size_t(k0 + 4)) = vec<OT, 2>(OT(v4), OT(v5));
            *reinterpret_cast<device vec<OT, 2>*>(x_rot + row + size_t(k0 + 6)) = vec<OT, 2>(OT(v6), OT(v7));
        }

        // Exact v1 sequential amax from 0.0f and sequential lsum from +0.0f!
        float amax = 0.0f;
        float lsum = 0.0f;
        amax = max(amax, abs(v0)); lsum += v0;
        amax = max(amax, abs(v1)); lsum += v1;
        if constexpr (RR >= 4) {
            amax = max(amax, abs(v2)); lsum += v2;
            amax = max(amax, abs(v3)); lsum += v3;
        }
        if constexpr (RR == 8) {
            amax = max(amax, abs(v4)); lsum += v4;
            amax = max(amax, abs(v5)); lsum += v5;
            amax = max(amax, abs(v6)); lsum += v6;
            amax = max(amax, abs(v7)); lsum += v7;
        }
#pragma clang loop unroll(full)
        for (ushort off = 1u; off < ushort(LANES_PER_G64); off <<= 1u) {
            amax = max(amax, simd_shuffle_xor(amax, off));
            lsum += simd_shuffle_xor(lsum, off);
        }
        const bool finite_g = isfinite(amax) && isfinite(lsum);
        const bool valid_scale = (amax > 1e-30f) && finite_g;
        const float scale = valid_scale ? (amax / 127.0f) : 0.0f;
        const float inv_s = valid_scale ? (127.0f / amax) : 0.0f;

        if constexpr (RR == 8) {
            if (valid_scale) {
                const char4 q0 = char4(
                    char(clamp(rint(v0 * inv_s), -127.0f, 127.0f)),
                    char(clamp(rint(v1 * inv_s), -127.0f, 127.0f)),
                    char(clamp(rint(v2 * inv_s), -127.0f, 127.0f)),
                    char(clamp(rint(v3 * inv_s), -127.0f, 127.0f))
                );
                const char4 q1 = char4(
                    char(clamp(rint(v4 * inv_s), -127.0f, 127.0f)),
                    char(clamp(rint(v5 * inv_s), -127.0f, 127.0f)),
                    char(clamp(rint(v6 * inv_s), -127.0f, 127.0f)),
                    char(clamp(rint(v7 * inv_s), -127.0f, 127.0f))
                );
                *reinterpret_cast<device uint2*>(b.qs__op_xq + row + size_t(k0)) =
                    uint2(as_type<uint>(q0), as_type<uint>(q1));
            } else {
                *reinterpret_cast<device uint2*>(b.qs__op_xq + row + size_t(k0)) = uint2(0u, 0u);
            }
        } else if constexpr (RR == 4) {
            if (valid_scale) {
                const char4 q0 = char4(
                    char(clamp(rint(v0 * inv_s), -127.0f, 127.0f)),
                    char(clamp(rint(v1 * inv_s), -127.0f, 127.0f)),
                    char(clamp(rint(v2 * inv_s), -127.0f, 127.0f)),
                    char(clamp(rint(v3 * inv_s), -127.0f, 127.0f))
                );
                *reinterpret_cast<device uint*>(b.qs__op_xq + row + size_t(k0)) = as_type<uint>(q0);
            } else {
                *reinterpret_cast<device uint*>(b.qs__op_xq + row + size_t(k0)) = 0u;
            }
        } else {
            b.qs__op_xq[row + size_t(k0 + 0)] = valid_scale ? int8_t(clamp(rint(v0 * inv_s), -127.0f, 127.0f)) : int8_t(0);
            b.qs__op_xq[row + size_t(k0 + 1)] = valid_scale ? int8_t(clamp(rint(v1 * inv_s), -127.0f, 127.0f)) : int8_t(0);
        }

        if ((lane & uint(LANES_PER_G64 - 1)) == 0u) {
            const int g64 = seg * G64_PER_HBLK + int(lane) / LANES_PER_G64;
            reinterpret_cast<device float2*>(b.qs__op_xs_sum)[size_t(g64) * size_t(M) + size_t(m)] =
                float2(0.5f * scale, finite_g ? lsum : 0.0f);
        }
    }
#endif

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename XT, typename OT, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void dispatch_s19(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        uint tgid_x,
        uint tgid_y,
        uint sgi,
        uint lane
    ) {
        if (tnx_fc_n8g_bblk == 64u) run_hblk<XT, OT, 64>(b, p, tgid_x, tgid_y, sgi, lane);
        else if (tnx_fc_n8g_bblk == 128u) run_hblk<XT, OT, 128>(b, p, tgid_x, tgid_y, sgi, lane);
        else run_hblk<XT, OT, 256>(b, p, tgid_x, tgid_y, sgi, lane);
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        constexpr int kXDt = Binding::in_t::kXDtCode;
        constexpr int kOutDt = Binding::store_t::kOutDtCode;
        const uint tgid_x = uint(QS_BLOCK_IDX_X());
        const uint tgid_y = uint(QS_BLOCK_IDX_Y());
        const uint sgi = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        if constexpr (kXDt == 0 && kOutDt == 0) dispatch_s19<bfloat, bfloat>(b, p, tgid_x, tgid_y, sgi, lane);
        else if constexpr (kXDt == 0 && kOutDt == 1) dispatch_s19<bfloat, half>(b, p, tgid_x, tgid_y, sgi, lane);
        else if constexpr (kXDt == 0 && kOutDt == 2) dispatch_s19<bfloat, float>(b, p, tgid_x, tgid_y, sgi, lane);
        else if constexpr (kXDt == 1 && kOutDt == 0) dispatch_s19<half, bfloat>(b, p, tgid_x, tgid_y, sgi, lane);
        else if constexpr (kXDt == 1 && kOutDt == 1) dispatch_s19<half, half>(b, p, tgid_x, tgid_y, sgi, lane);
        else if constexpr (kXDt == 1 && kOutDt == 2) dispatch_s19<half, float>(b, p, tgid_x, tgid_y, sgi, lane);
        else if constexpr (kXDt == 2 && kOutDt == 0) dispatch_s19<float, bfloat>(b, p, tgid_x, tgid_y, sgi, lane);
        else if constexpr (kXDt == 2 && kOutDt == 1) dispatch_s19<float, half>(b, p, tgid_x, tgid_y, sgi, lane);
        else dispatch_s19<float, float>(b, p, tgid_x, tgid_y, sgi, lane);
#else
        (void)b; (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_NAX_INT8_PKG_E_LMH_CORE_QKH_HPP
