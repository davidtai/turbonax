// SPDX-License-Identifier: Apache-2.0
// Package E unique decode GEMV cores for `groups/nax_int8/`:
//   - `Hint8FusedRotGemvCore`  (`src/w8a8/hint8_decode.metal` STEP 3, reuses `Fwht256TransformHook`)
//   - `Hint8I8SmallMGemvCore`  (`src/w8a8/hint8_decode.metal` STEP 8, W8A8 B256F small-M SIMD GEMV)
//   - `Hint8SwigluRotGemvCore` (`src/w8a8/hint8_decode.metal` STEP 11, reuses `Fwht256TransformHook`)
//   - `Hint8Q4G64AffineGemvCore` (`src/w8a8/hint8_decode.metal` STEP 18, all 3 STAGE_X/SUM64 modes)

#ifndef QS_NAX_INT8_PKG_E_DECODE_CORE_QKH_HPP
#define QS_NAX_INT8_PKG_E_DECODE_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#include "nax_int8/fwht256_row_core.qkh.hpp"
#include "nax_int8/nax_int8_pkg_e_common.qkh.hpp"

namespace qs_hooks {

// ── STEP 3 (Fused rotate + GEMV) loaders ──
template <int kXDt, int kMaxMVal>
struct H8FusedRotLoaderImpl {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kXDtCode = kXDt; // 0=bf16, 1=f16, 2=f32
    QS_STATIC_CONSTEXPR int kMaxM = kMaxMVal;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        if constexpr (kXDt == 0) return qs_bf16_to_f32(ctx.qs__op_x[ctx.col_idx]);
        else if constexpr (kXDt == 1) return qs_f16_to_f32(ctx.qs__op_x[ctx.col_idx]);
        else return ctx.qs__op_x[ctx.col_idx];
    }
};
#define QS_DEF_H8_FUSED_ROT_LOADER(NAME_, XDT_, MAXM_)                      \
struct NAME_ {                                                              \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;                       \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;                      \
    QS_STATIC_CONSTEXPR int kXDtCode = XDT_;                                \
    QS_STATIC_CONSTEXPR int kMaxM = MAXM_;                                  \
    template <typename CtxT>                                                \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {   \
        return H8FusedRotLoaderImpl<XDT_, MAXM_>::apply(ctx);               \
    }                                                                       \
};
QS_DEF_H8_FUSED_ROT_LOADER(H8FusedRotBf16Bm1Loader, 0, 1)
QS_DEF_H8_FUSED_ROT_LOADER(H8FusedRotBf16Bm16Loader, 0, 16)
QS_DEF_H8_FUSED_ROT_LOADER(H8FusedRotF16Bm1Loader, 1, 1)
QS_DEF_H8_FUSED_ROT_LOADER(H8FusedRotF16Bm16Loader, 1, 16)
QS_DEF_H8_FUSED_ROT_LOADER(H8FusedRotF32Bm1Loader, 2, 1)
QS_DEF_H8_FUSED_ROT_LOADER(H8FusedRotF32Bm16Loader, 2, 16)
#undef QS_DEF_H8_FUSED_ROT_LOADER

// ── STEP 8 (W8A8 B256F small-M SIMD GEMV) loaders ──
template <int kMaxMVal>
struct H8I8SmallMLoaderImpl {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kMaxM = kMaxMVal;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return (float)ctx.qs__op_xq[ctx.col_idx];
    }
};
#define QS_DEF_H8_I8_SMALLM_LOADER(NAME_, MAXM_)                            \
struct NAME_ {                                                              \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;                       \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;                      \
    QS_STATIC_CONSTEXPR int kMaxM = MAXM_;                                  \
    template <typename CtxT>                                                \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {   \
        return H8I8SmallMLoaderImpl<MAXM_>::apply(ctx);                     \
    }                                                                       \
};
QS_DEF_H8_I8_SMALLM_LOADER(H8I8SmallMBm1Loader, 1)
QS_DEF_H8_I8_SMALLM_LOADER(H8I8SmallMBm16Loader, 16)
#undef QS_DEF_H8_I8_SMALLM_LOADER

// ── STEP 11 (SwiGLU + FWHT256 + HINT8 GEMV, K=512, M=1..4) loaders ──
template <int kXDt>
struct H8SwigluRotLoaderImpl {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kXDtCode = kXDt; // 0=bf16, 1=f16, 2=f32
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        if constexpr (kXDt == 0) return qs_bf16_to_f32(ctx.qs__op_x_gu[ctx.col_idx]);
        else if constexpr (kXDt == 1) return qs_f16_to_f32(ctx.qs__op_x_gu[ctx.col_idx]);
        else return ctx.qs__op_x_gu[ctx.col_idx];
    }
};
#define QS_DEF_H8_SWIGLU_ROT_LOADER(NAME_, XDT_)                            \
struct NAME_ {                                                              \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;                       \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;                      \
    QS_STATIC_CONSTEXPR int kXDtCode = XDT_;                                \
    template <typename CtxT>                                                \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {   \
        return H8SwigluRotLoaderImpl<XDT_>::apply(ctx);                     \
    }                                                                       \
};
QS_DEF_H8_SWIGLU_ROT_LOADER(H8SwigluRotBf16Loader, 0)
QS_DEF_H8_SWIGLU_ROT_LOADER(H8SwigluRotF16Loader, 1)
QS_DEF_H8_SWIGLU_ROT_LOADER(H8SwigluRotF32Loader, 2)
#undef QS_DEF_H8_SWIGLU_ROT_LOADER

// ── STEP 18 (Affine Q4-G64 GEMV) loaders ──
template <int kXDt, int kSbDt, bool kStaged>
struct H8Q4G64AffineLoaderImpl {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kXDtCode = kXDt;   // 0=bf16, 1=f16, 2=f32
    QS_STATIC_CONSTEXPR int kSbDtCode = kSbDt; // 0=bf16, 1=f16, 2=f32
    QS_STATIC_CONSTEXPR bool kUseSmem = kStaged;
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        if constexpr (kXDt == 0) return qs_bf16_to_f32(ctx.qs__op_x_rot[ctx.col_idx]);
        else if constexpr (kXDt == 1) return qs_f16_to_f32(ctx.qs__op_x_rot[ctx.col_idx]);
        else return ctx.qs__op_x_rot[ctx.col_idx];
    }
};
// Direct (smem = 0):
#define QS_DEF_H8_Q4_AFF_LOADER(NAME_, XDT_, SBDT_, STG_)                   \
struct NAME_ {                                                              \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;                       \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;                      \
    QS_STATIC_CONSTEXPR int kXDtCode = XDT_;                                \
    QS_STATIC_CONSTEXPR int kSbDtCode = SBDT_;                              \
    QS_STATIC_CONSTEXPR bool kUseSmem = STG_;                               \
    template <typename CtxT>                                                \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {   \
        return H8Q4G64AffineLoaderImpl<XDT_, SBDT_, STG_>::apply(ctx);      \
    }                                                                       \
};
QS_DEF_H8_Q4_AFF_LOADER(H8Q4AffDirBfBfLoader, 0, 0, false)
QS_DEF_H8_Q4_AFF_LOADER(H8Q4AffDirBfF16Loader, 0, 1, false)
QS_DEF_H8_Q4_AFF_LOADER(H8Q4AffDirF16F16Loader, 1, 1, false)
QS_DEF_H8_Q4_AFF_LOADER(H8Q4AffDirF16BfLoader, 1, 0, false)
QS_DEF_H8_Q4_AFF_LOADER(H8Q4AffDirF32F32Loader, 2, 2, false)
QS_DEF_H8_Q4_AFF_LOADER(H8Q4AffDirF32BfLoader, 2, 0, false)
// Staged (smem = 16384):
QS_DEF_H8_Q4_AFF_LOADER(H8Q4AffStgBfBfLoader, 0, 0, true)
QS_DEF_H8_Q4_AFF_LOADER(H8Q4AffStgBfF16Loader, 0, 1, true)
QS_DEF_H8_Q4_AFF_LOADER(H8Q4AffStgF16F16Loader, 1, 1, true)
QS_DEF_H8_Q4_AFF_LOADER(H8Q4AffStgF16BfLoader, 1, 0, true)
#undef QS_DEF_H8_Q4_AFF_LOADER

} // namespace qs_hooks

namespace qs_cores {

// =============================================================================
// Core 1: Hint8FusedRotGemvCore (`src/w8a8/hint8_decode.metal` STEP 3)
// =============================================================================
struct Hint8FusedRotGemvCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return (Binding::in_t::kMaxM == 1) ? 1024u : 16384u;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename XT, typename OutT, int kMaxM, int B_BLK, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void run_bblk(
        QS_CONST_REF(Bindings) b,
        QS_SHARED_PTR(qs_u8) smem,
        thread float (&acc)[kMaxM],
        uint tgid_x,
        uint sgi,
        uint lane
    ) {
        constexpr int NSG = 4;
        constexpr int RR = B_BLK / 32;
        constexpr int LPR = B_BLK / 16;
        constexpr int ROWS_SG = 32 / LPR;
        constexpr int BN = NSG * ROWS_SG;

        const int N = int(tnx_fc_n8g_n);
        const int K = int(tnx_fc_n8g_k);
        const int M = (kMaxM == 1) ? 1 : metal::min(int(tnx_fc_n8g_m), kMaxM);
        const bool is_row = (tnx_fc_n8g_row != 0u);
        const float c = as_type<float>(tnx_fc_n8g_invb);
        const int nb = K / B_BLK;

        const int row_in_sg = int(lane) / LPR;
        const int lk = int(lane) & (LPR - 1);
        const int n = int(tgid_x) * BN + int(sgi) * ROWS_SG + row_in_sg;
        const bool live_n = (n < N);
        const int n_safe = metal::min(n, N - 1);

        const device int8_t* w_row = b.qs__op_wq + size_t(n_safe) * size_t(K);
        const device XT* x_in = reinterpret_cast<const device XT*>(b.qs__op_x);
        threadgroup float* xs_rot = reinterpret_cast<threadgroup float*>(smem);

        for (int m = 0; m < M; ++m) acc[m] = 0.0f;

        for (int blk = 0; blk < nb; ++blk) {
            if (blk > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            const int k = blk * B_BLK + lk * 16;
            const uint4 w4 = *reinterpret_cast<const device uint4*>(w_row + k);
            const float w_scale = is_row ? 1.0f : float(b.qs__op_ws[size_t(blk) * size_t(N) + size_t(n_safe)]);

            if (int(sgi) < M) {
                const int k0 = blk * B_BLK + int(lane) * RR;
                if constexpr (B_BLK == 256) {
                    const float s0 = tnx_splitmix_sign(size_t(k0 + 0));
                    const float s1 = tnx_splitmix_sign(size_t(k0 + 1));
                    const float s2 = tnx_splitmix_sign(size_t(k0 + 2));
                    const float s3 = tnx_splitmix_sign(size_t(k0 + 3));
                    const float s4 = tnx_splitmix_sign(size_t(k0 + 4));
                    const float s5 = tnx_splitmix_sign(size_t(k0 + 5));
                    const float s6 = tnx_splitmix_sign(size_t(k0 + 6));
                    const float s7 = tnx_splitmix_sign(size_t(k0 + 7));
                    for (int m = int(sgi); m < M; m += NSG) {
                        const size_t x_off = size_t(m) * size_t(K) + size_t(k0);
                        float v0 = float(x_in[x_off + 0u]) * s0;
                        float v1 = float(x_in[x_off + 1u]) * s1;
                        float v2 = float(x_in[x_off + 2u]) * s2;
                        float v3 = float(x_in[x_off + 3u]) * s3;
                        float v4 = float(x_in[x_off + 4u]) * s4;
                        float v5 = float(x_in[x_off + 5u]) * s5;
                        float v6 = float(x_in[x_off + 6u]) * s6;
                        float v7 = float(x_in[x_off + 7u]) * s7;
                        qs_hooks::Fwht256TransformHook::fwht256_scaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);
                        const int tg_off = m * B_BLK + int(lane) * 8;
                        xs_rot[tg_off + 0] = v0; xs_rot[tg_off + 1] = v1;
                        xs_rot[tg_off + 2] = v2; xs_rot[tg_off + 3] = v3;
                        xs_rot[tg_off + 4] = v4; xs_rot[tg_off + 5] = v5;
                        xs_rot[tg_off + 6] = v6; xs_rot[tg_off + 7] = v7;
                    }
                } else if constexpr (B_BLK == 128) {
                    const float s0 = tnx_splitmix_sign(size_t(k0 + 0));
                    const float s1 = tnx_splitmix_sign(size_t(k0 + 1));
                    const float s2 = tnx_splitmix_sign(size_t(k0 + 2));
                    const float s3 = tnx_splitmix_sign(size_t(k0 + 3));
                    for (int m = int(sgi); m < M; m += NSG) {
                        const size_t x_off = size_t(m) * size_t(K) + size_t(k0);
                        float v0 = float(x_in[x_off + 0u]) * s0;
                        float v1 = float(x_in[x_off + 1u]) * s1;
                        float v2 = float(x_in[x_off + 2u]) * s2;
                        float v3 = float(x_in[x_off + 3u]) * s3;
                        qs_hooks::Fwht256TransformHook::fwht128_scaled(v0, v1, v2, v3, lane, c);
                        const int tg_off = m * B_BLK + int(lane) * 4;
                        xs_rot[tg_off + 0] = v0; xs_rot[tg_off + 1] = v1;
                        xs_rot[tg_off + 2] = v2; xs_rot[tg_off + 3] = v3;
                    }
                } else {
                    const float s0 = tnx_splitmix_sign(size_t(k0 + 0));
                    const float s1 = tnx_splitmix_sign(size_t(k0 + 1));
                    for (int m = int(sgi); m < M; m += NSG) {
                        const size_t x_off = size_t(m) * size_t(K) + size_t(k0);
                        float v0 = float(x_in[x_off + 0u]) * s0;
                        float v1 = float(x_in[x_off + 1u]) * s1;
                        qs_hooks::Fwht256TransformHook::fwht64_scaled(v0, v1, lane, c);
                        const int tg_off = m * B_BLK + int(lane) * 2;
                        xs_rot[tg_off + 0] = v0; xs_rot[tg_off + 1] = v1;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float4 w0 = float4(as_type<char4>(w4.x));
            const float4 w1 = float4(as_type<char4>(w4.y));
            const float4 w2 = float4(as_type<char4>(w4.z));
            const float4 w3 = float4(as_type<char4>(w4.w));
            for (int m = 0; m < M; ++m) {
                const threadgroup float4* xp = reinterpret_cast<const threadgroup float4*>(
                    xs_rot + m * B_BLK + lk * 16
                );
                const float d = metal::dot(xp[0], w0) + metal::dot(xp[1], w1) +
                                metal::dot(xp[2], w2) + metal::dot(xp[3], w3);
                acc[m] = is_row ? (acc[m] + d) : metal::fma(d, w_scale, acc[m]);
            }
        }

        for (int m = 0; m < M; ++m) {
#pragma clang loop unroll(full)
            for (ushort off = 1u; off < ushort(LPR); off <<= 1u) {
                acc[m] += metal::simd_shuffle_xor(acc[m], off);
            }
        }
        if (lk == 0 && live_n) {
            const float ws_r = is_row ? float(b.qs__op_ws[n]) : 1.0f;
            device OutT* y = reinterpret_cast<device OutT*>(b.qs__op_y);
            for (int m = 0; m < M; ++m) {
                y[size_t(m) * size_t(N) + size_t(n)] = OutT(is_row ? (acc[m] * ws_r) : acc[m]);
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
        typedef typename Binding::store_t::OutT OutT;
        constexpr int kXDt = Binding::in_t::kXDtCode;
        constexpr int kMaxM = Binding::in_t::kMaxM;
        const uint tgid_x = uint(QS_BLOCK_IDX_X());
        const uint sgi = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        float acc[kMaxM];
        if constexpr (kXDt == 0) {
            if (tnx_fc_n8g_bblk == 64u) run_bblk<bfloat, OutT, kMaxM, 64>(b, smem, acc, tgid_x, sgi, lane);
            else if (tnx_fc_n8g_bblk == 128u) run_bblk<bfloat, OutT, kMaxM, 128>(b, smem, acc, tgid_x, sgi, lane);
            else run_bblk<bfloat, OutT, kMaxM, 256>(b, smem, acc, tgid_x, sgi, lane);
        } else if constexpr (kXDt == 1) {
            if (tnx_fc_n8g_bblk == 64u) run_bblk<half, OutT, kMaxM, 64>(b, smem, acc, tgid_x, sgi, lane);
            else if (tnx_fc_n8g_bblk == 128u) run_bblk<half, OutT, kMaxM, 128>(b, smem, acc, tgid_x, sgi, lane);
            else run_bblk<half, OutT, kMaxM, 256>(b, smem, acc, tgid_x, sgi, lane);
        } else {
            if (tnx_fc_n8g_bblk == 64u) run_bblk<float, OutT, kMaxM, 64>(b, smem, acc, tgid_x, sgi, lane);
            else if (tnx_fc_n8g_bblk == 128u) run_bblk<float, OutT, kMaxM, 128>(b, smem, acc, tgid_x, sgi, lane);
            else run_bblk<float, OutT, kMaxM, 256>(b, smem, acc, tgid_x, sgi, lane);
        }
        (void)p;
#else
        (void)b; (void)p; (void)smem;
#endif
    }
};

// =============================================================================
// Core 2: Hint8I8SmallMGemvCore (`src/w8a8/hint8_decode.metal` STEP 8)
// =============================================================================
struct Hint8I8SmallMGemvCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() { return 0u; }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::store_t::OutT OutT;
        constexpr int kMaxM = Binding::in_t::kMaxM;
        constexpr int LPR = 16;
        constexpr int ROWS_SG = 2;

        const int N = int(tnx_fc_n8g_n);
        const int K = int(tnx_fc_n8g_k);
        const int M = (kMaxM == 1) ? 1 : metal::min(int(tnx_fc_n8g_m), kMaxM);
        const int NSG = int(tnx_fc_n8g_nsg);
        const int BN = NSG * ROWS_SG;
        const int nb = K / 256;

        const uint sgi = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        const int row_in_sg = int(lane) / LPR;
        const int lk = int(lane) & (LPR - 1);
        const int n = int(QS_BLOCK_IDX_X()) * BN + int(sgi) * ROWS_SG + row_in_sg;
        const bool live_n = (n < N);
        const int n_safe = metal::min(n, N - 1);
        const device int8_t* w_row = b.qs__op_wq + size_t(n_safe) * size_t(K);

        float acc[kMaxM];
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;

        for (int blk = 0; blk < nb; ++blk) {
            const int k = blk * 256 + lk * 16;
            const uint4 w4 = *reinterpret_cast<const device uint4*>(w_row + k);
            const char4 wc0 = as_type<char4>(w4.x);
            const char4 wc1 = as_type<char4>(w4.y);
            const char4 wc2 = as_type<char4>(w4.z);
            const char4 wc3 = as_type<char4>(w4.w);
            const float w_scale = float(b.qs__op_ws[size_t(blk) * size_t(N) + size_t(n_safe)]);

            for (int m = 0; m < M; ++m) {
                const uint4 x4 = *reinterpret_cast<const device uint4*>(b.qs__op_xq + size_t(m) * size_t(K) + k);
                const char4 xc0 = as_type<char4>(x4.x);
                const char4 xc1 = as_type<char4>(x4.y);
                const char4 xc2 = as_type<char4>(x4.z);
                const char4 xc3 = as_type<char4>(x4.w);
                int32_t d =
                    int32_t(wc0.x) * int32_t(xc0.x) + int32_t(wc0.y) * int32_t(xc0.y) + int32_t(wc0.z) * int32_t(xc0.z) + int32_t(wc0.w) * int32_t(xc0.w) +
                    int32_t(wc1.x) * int32_t(xc1.x) + int32_t(wc1.y) * int32_t(xc1.y) + int32_t(wc1.z) * int32_t(xc1.z) + int32_t(wc1.w) * int32_t(xc1.w) +
                    int32_t(wc2.x) * int32_t(xc2.x) + int32_t(wc2.y) * int32_t(xc2.y) + int32_t(wc2.z) * int32_t(xc2.z) + int32_t(wc2.w) * int32_t(xc2.w) +
                    int32_t(wc3.x) * int32_t(xc3.x) + int32_t(wc3.y) * int32_t(xc3.y) + int32_t(wc3.z) * int32_t(xc3.z) + int32_t(wc3.w) * int32_t(xc3.w);
                d += metal::simd_shuffle_xor(d, ushort(1));
                d += metal::simd_shuffle_xor(d, ushort(2));
                d += metal::simd_shuffle_xor(d, ushort(4));
                d += metal::simd_shuffle_xor(d, ushort(8));
                const float xs_v = float(b.qs__op_xs[size_t(m) * size_t(nb) + size_t(blk)]);
                acc[m] = metal::fma(float(d), xs_v * w_scale, acc[m]);
            }
        }
        if (lk == 0 && live_n) {
            device OutT* y = reinterpret_cast<device OutT*>(b.qs__op_y);
            for (int m = 0; m < M; ++m) {
                y[size_t(m) * size_t(N) + size_t(n)] = OutT(acc[m]);
            }
        }
        (void)p;
#else
        (void)b; (void)p;
#endif
    }
};

// =============================================================================
// Core 3: Hint8SwigluRotGemvCore (`src/w8a8/hint8_decode.metal` STEP 11)
// Reuses `Fwht256TransformHook` (0 allocas, scalar a0..a3 for M=1..4, K=512).
// =============================================================================
struct Hint8SwigluRotGemvCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() { return 4u * 512u * 2u; } // 4096 B

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::store_t::OutT OutT;
        constexpr int kXDt = Binding::in_t::kXDtCode;
        constexpr int NSG = 4;
        constexpr int LPR = 16;
        constexpr int ROWS_SG = 2;
        constexpr int BN = NSG * ROWS_SG;

        const int N = int(tnx_fc_n8g_n);
        const int M = metal::min(int(tnx_fc_n8g_m), 4);
        const uint sgi = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());
        threadgroup bfloat* x_rot_tg = reinterpret_cast<threadgroup bfloat*>(smem);

        if (sgi < 2u) {
            const int k0 = int(sgi) * 256 + int(lane) * 8;
            for (int m = 0; m < M; ++m) {
                const size_t base = size_t(m) * 1024u;
                float g0f, g1f, g2f, g3f, g4f, g5f, g6f, g7f;
                float u0f, u1f, u2f, u3f, u4f, u5f, u6f, u7f;
                if constexpr (kXDt == 0) {
                    const device bfloat* xp = reinterpret_cast<const device bfloat*>(b.qs__op_x_gu);
                    const metal::vec<bfloat, 4> g0 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(xp + base + size_t(k0));
                    const metal::vec<bfloat, 4> g1 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(xp + base + size_t(k0) + 4u);
                    const metal::vec<bfloat, 4> u0 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(xp + base + 512u + size_t(k0));
                    const metal::vec<bfloat, 4> u1 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(xp + base + 512u + size_t(k0) + 4u);
                    g0f = float(g0[0]); g1f = float(g0[1]); g2f = float(g0[2]); g3f = float(g0[3]);
                    g4f = float(g1[0]); g5f = float(g1[1]); g6f = float(g1[2]); g7f = float(g1[3]);
                    u0f = float(u0[0]); u1f = float(u0[1]); u2f = float(u0[2]); u3f = float(u0[3]);
                    u4f = float(u1[0]); u5f = float(u1[1]); u6f = float(u1[2]); u7f = float(u1[3]);
                } else if constexpr (kXDt == 1) {
                    const device half* xp = reinterpret_cast<const device half*>(b.qs__op_x_gu);
                    const half4 g0 = *reinterpret_cast<const device half4*>(xp + base + size_t(k0));
                    const half4 g1 = *reinterpret_cast<const device half4*>(xp + base + size_t(k0) + 4u);
                    const half4 u0 = *reinterpret_cast<const device half4*>(xp + base + 512u + size_t(k0));
                    const half4 u1 = *reinterpret_cast<const device half4*>(xp + base + 512u + size_t(k0) + 4u);
                    g0f = float(g0[0]); g1f = float(g0[1]); g2f = float(g0[2]); g3f = float(g0[3]);
                    g4f = float(g1[0]); g5f = float(g1[1]); g6f = float(g1[2]); g7f = float(g1[3]);
                    u0f = float(u0[0]); u1f = float(u0[1]); u2f = float(u0[2]); u3f = float(u0[3]);
                    u4f = float(u1[0]); u5f = float(u1[1]); u6f = float(u1[2]); u7f = float(u1[3]);
                } else {
                    const device float* xp = reinterpret_cast<const device float*>(b.qs__op_x_gu);
                    const float4 g0 = *reinterpret_cast<const device float4*>(xp + base + size_t(k0));
                    const float4 g1 = *reinterpret_cast<const device float4*>(xp + base + size_t(k0) + 4u);
                    const float4 u0 = *reinterpret_cast<const device float4*>(xp + base + 512u + size_t(k0));
                    const float4 u1 = *reinterpret_cast<const device float4*>(xp + base + 512u + size_t(k0) + 4u);
                    g0f = g0[0]; g1f = g0[1]; g2f = g0[2]; g3f = g0[3];
                    g4f = g1[0]; g5f = g1[1]; g6f = g1[2]; g7f = g1[3];
                    u0f = u0[0]; u1f = u0[1]; u2f = u0[2]; u3f = u0[3];
                    u4f = u1[0]; u5f = u1[1]; u6f = u1[2]; u7f = u1[3];
                }
                float v0 = (g0f / (1.0f + metal::exp(-g0f))) * u0f;
                float v1 = (g1f / (1.0f + metal::exp(-g1f))) * u1f;
                float v2 = (g2f / (1.0f + metal::exp(-g2f))) * u2f;
                float v3 = (g3f / (1.0f + metal::exp(-g3f))) * u3f;
                float v4 = (g4f / (1.0f + metal::exp(-g4f))) * u4f;
                float v5 = (g5f / (1.0f + metal::exp(-g5f))) * u5f;
                float v6 = (g6f / (1.0f + metal::exp(-g6f))) * u6f;
                float v7 = (g7f / (1.0f + metal::exp(-g7f))) * u7f;
                qs_hooks::Fwht256TransformHook::apply_sign_mask8<512>(k0, v0, v1, v2, v3, v4, v5, v6, v7);
                qs_hooks::Fwht256TransformHook::fwht256_scaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);
                const metal::vec<bfloat, 4> o0 = metal::vec<bfloat, 4>(bfloat(v0), bfloat(v1), bfloat(v2), bfloat(v3));
                const metal::vec<bfloat, 4> o1 = metal::vec<bfloat, 4>(bfloat(v4), bfloat(v5), bfloat(v6), bfloat(v7));
                *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(x_rot_tg + size_t(m) * 512u + size_t(k0)) = o0;
                *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(x_rot_tg + size_t(m) * 512u + size_t(k0) + 4u) = o1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int row_in_sg = int(lane) / LPR;
        const int lk = int(lane) & (LPR - 1);
        const int n = int(QS_BLOCK_IDX_X()) * BN + int(sgi) * ROWS_SG + row_in_sg;
        const bool live_n = (n < N);
        const int n_safe = metal::min(n, N - 1);
        const device int8_t* w_row = b.qs__op_wq + size_t(n_safe) * 512u;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma clang loop unroll(full)
        for (int blk = 0; blk < 2; ++blk) {
            const int k = blk * 256 + lk * 16;
            const uint4 w4 = *reinterpret_cast<const device uint4*>(w_row + k);
            const float4 w0 = float4(as_type<char4>(w4.x));
            const float4 w1 = float4(as_type<char4>(w4.y));
            const float4 w2 = float4(as_type<char4>(w4.z));
            const float4 w3 = float4(as_type<char4>(w4.w));
            const float w_scale = float(b.qs__op_ws[size_t(blk) * size_t(N) + size_t(n_safe)]);
            auto step_m = [&](int m_idx, thread float& acc_m) __attribute__((always_inline)) {
                const threadgroup metal::vec<bfloat, 4>* xp =
                    reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(
                        x_rot_tg + size_t(m_idx) * 512u + size_t(k)
                    );
                const float d = metal::dot(float4(xp[0]), w0) + metal::dot(float4(xp[1]), w1) +
                                metal::dot(float4(xp[2]), w2) + metal::dot(float4(xp[3]), w3);
                acc_m = metal::fma(d, w_scale, acc_m);
            };
            step_m(0, a0);
            if (M > 1) step_m(1, a1);
            if (M > 2) step_m(2, a2);
            if (M > 3) step_m(3, a3);
        }

#pragma clang loop unroll(full)
        for (ushort off = 1u; off < ushort(LPR); off <<= 1u) {
            a0 += metal::simd_shuffle_xor(a0, off);
            if (M > 1) a1 += metal::simd_shuffle_xor(a1, off);
            if (M > 2) a2 += metal::simd_shuffle_xor(a2, off);
            if (M > 3) a3 += metal::simd_shuffle_xor(a3, off);
        }

        if (lk == 0 && live_n) {
            device OutT* y = reinterpret_cast<device OutT*>(b.qs__op_y);
            y[size_t(n)] = OutT(a0);
            if (M > 1) y[size_t(N) + size_t(n)] = OutT(a1);
            if (M > 2) y[2u * size_t(N) + size_t(n)] = OutT(a2);
            if (M > 3) y[3u * size_t(N) + size_t(n)] = OutT(a3);
        }
        (void)p;
#else
        (void)b; (void)p; (void)smem;
#endif
    }
};

// =============================================================================
// Core 4: Hint8Q4G64AffineGemvCore (`src/w8a8/hint8_decode.metal` STEP 18)
// Supports all 3 v1 modes: (STAGE_X=0,SUM64=0), (STAGE_X=1,SUM64=0), (STAGE_X=1,SUM64=1).
// =============================================================================
struct Hint8Q4G64AffineGemvCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return Binding::in_t::kUseSmem ? 16384u : 0u;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename XT, typename SBT, typename OutT, bool kUseSmem, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void run_impl(
        QS_CONST_REF(Bindings) b,
        QS_SHARED_PTR(qs_u8) smem,
        uint tgid_x,
        uint sgi,
        uint lane
    ) {
        constexpr int NSG = 4;
        constexpr int LPR = 8;
        constexpr int ROWS_SG = 32 / LPR;
        constexpr int BN = NSG * ROWS_SG;

        const int N = int(tnx_fc_n8g_n);
        const int K = int(tnx_fc_n8g_k);
        const int M = metal::min(int(tnx_fc_n8g_m), 16);
        const int NG64 = K / 64;
        const int NB = K / 256;
        const bool stage_x = kUseSmem && (tnx_fc_n8g_stage_x != 0u);
        const bool sum64_tg = kUseSmem && (tnx_fc_n8g_sum64 != 0u);

        const uint tid = sgi * 32u + lane;
        const int row_in_sg = int(lane) / LPR;
        const int lk = int(lane) & (LPR - 1);
        const int n = int(tgid_x) * BN + int(sgi) * ROWS_SG + row_in_sg;
        const bool live_n = (n < N);
        const int n_safe = metal::min(n, N - 1);

        const device XT* x_rot = reinterpret_cast<const device XT*>(b.qs__op_x_rot);
        threadgroup half4* x_tg = kUseSmem ? reinterpret_cast<threadgroup half4*>(smem) : nullptr;
        threadgroup float* x_sum64 = kUseSmem
            ? reinterpret_cast<threadgroup float*>(smem + size_t(M) * size_t(K / 4) * sizeof(half4))
            : nullptr;

        if constexpr (kUseSmem) {
            if (stage_x || sum64_tg) {
                const int g_step = int(tid >> 4u);
                const int sub = int(tid & 15u);
                for (int g = g_step; g < NG64; g += 8) {
                    const int idx4 = g * 16 + sub;
                    for (int m = 0; m < M; ++m) {
                        const half4 xv = half4(*reinterpret_cast<const device metal::vec<XT, 4>*>(
                            x_rot + size_t(m) * size_t(K) + size_t(idx4) * 4u
                        ));
                        if (stage_x) {
                            x_tg[size_t(m) * size_t(K / 4) + size_t(idx4)] = xv;
                        }
                        if (sum64_tg) {
                            float s4 = (float(xv.x) + float(xv.y)) + (float(xv.z) + float(xv.w));
                            s4 += metal::simd_shuffle_xor(s4, ushort(1));
                            s4 += metal::simd_shuffle_xor(s4, ushort(2));
                            s4 += metal::simd_shuffle_xor(s4, ushort(4));
                            s4 += metal::simd_shuffle_xor(s4, ushort(8));
                            if (sub == 0) {
                                x_sum64[size_t(m) * size_t(NG64) + size_t(g)] = s4;
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        const device uint* w_row = b.qs__op_w + size_t(n_safe) * size_t(K / 8);
        const device SBT* ws_row = reinterpret_cast<const device SBT*>(b.qs__op_scales) + size_t(n_safe) * size_t(NG64);
        const device SBT* wb_row = reinterpret_cast<const device SBT*>(b.qs__op_biases) + size_t(n_safe) * size_t(NG64);

        const ushort4 q4_mask_h = ushort4(0x6400u);
        const half4 q4_bias_h = half4(1024.0h);
#define Q4A_PE_DECODE8(u_, w_lo_, w_hi_)                                                     \
        do {                                                                                 \
            const uint uv_ = (u_);                                                           \
            const ushort4 nl_ = ushort4(uv_, uv_ >> 4, uv_ >> 8, uv_ >> 12) & ushort4(0xFu); \
            const ushort4 nh_ = ushort4(uv_ >> 16, uv_ >> 20, uv_ >> 24, uv_ >> 28) & ushort4(0xFu); \
            (w_lo_) = as_type<half4>(nl_ | q4_mask_h) - q4_bias_h;                           \
            (w_hi_) = as_type<half4>(nh_ | q4_mask_h) - q4_bias_h;                           \
        } while (0)

        float acc[16];
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;

        if (NB > 0) {
            uint4 pw_cur = *reinterpret_cast<const device uint4*>(w_row + size_t(lk) * 4u);
            float ws_cur = float(ws_row[lk >> 1]);
            float wb_cur = float(wb_row[lk >> 1]);
            for (int blk = 0; blk < NB; ++blk) {
                uint4 pw_nxt = uint4(0u);
                float ws_nxt = 0.0f;
                float wb_nxt = 0.0f;
                if (blk + 1 < NB) {
                    pw_nxt = *reinterpret_cast<const device uint4*>(w_row + size_t(blk + 1) * 32u + size_t(lk) * 4u);
                    const int g_nxt = (blk + 1) * 4 + (lk >> 1);
                    ws_nxt = float(ws_row[g_nxt]);
                    wb_nxt = float(wb_row[g_nxt]);
                }
                half4 w0, w1, w2, w3, w4, w5, w6, w7;
                Q4A_PE_DECODE8(pw_cur.x, w0, w1);
                Q4A_PE_DECODE8(pw_cur.y, w2, w3);
                Q4A_PE_DECODE8(pw_cur.z, w4, w5);
                Q4A_PE_DECODE8(pw_cur.w, w6, w7);
                const int k = blk * 256 + lk * 32;
                const int g = blk * 4 + (lk >> 1);
                for (int m = 0; m < M; ++m) {
                    if constexpr (kUseSmem) {
                        const threadgroup half4* xp = x_tg + size_t(m) * size_t(K / 4) + size_t(k >> 2);
                        const half4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
                        const half4 x4 = xp[4], x5 = xp[5], x6 = xp[6], x7 = xp[7];
                        half4 ha = w0 * x0;
                        ha = metal::fma(w1, x1, ha); ha = metal::fma(w2, x2, ha);
                        ha = metal::fma(w3, x3, ha); ha = metal::fma(w4, x4, ha);
                        ha = metal::fma(w5, x5, ha); ha = metal::fma(w6, x6, ha);
                        ha = metal::fma(w7, x7, ha);
                        const float d = (float(ha.x) + float(ha.y)) + (float(ha.z) + float(ha.w));
                        if (sum64_tg) {
                            acc[m] = metal::fma(d, ws_cur, acc[m]);
                            if ((lk & 1) == 0) {
                                acc[m] = metal::fma(x_sum64[size_t(m) * size_t(NG64) + size_t(g)], wb_cur, acc[m]);
                            }
                        } else {
                            const half4 xs = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
                            const float sx = (float(xs.x) + float(xs.y)) + (float(xs.z) + float(xs.w));
                            acc[m] = metal::fma(d, ws_cur, metal::fma(sx, wb_cur, acc[m]));
                        }
                    } else {
                        const device metal::vec<XT, 4>* xp = reinterpret_cast<const device metal::vec<XT, 4>*>(
                            x_rot + size_t(m) * size_t(K) + size_t(k)
                        );
                        if constexpr (sizeof(XT) == 4) {
                            const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
                            const float4 x4 = float4(xp[4]), x5 = float4(xp[5]), x6 = float4(xp[6]), x7 = float4(xp[7]);
                            const float d = metal::dot(x0, float4(w0)) + metal::dot(x1, float4(w1)) +
                                            metal::dot(x2, float4(w2)) + metal::dot(x3, float4(w3)) +
                                            metal::dot(x4, float4(w4)) + metal::dot(x5, float4(w5)) +
                                            metal::dot(x6, float4(w6)) + metal::dot(x7, float4(w7));
                            const float4 xs = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
                            const float sx = (xs.x + xs.y) + (xs.z + xs.w);
                            acc[m] = metal::fma(d, ws_cur, metal::fma(sx, wb_cur, acc[m]));
                        } else {
                            const half4 x0 = half4(xp[0]), x1 = half4(xp[1]), x2 = half4(xp[2]), x3 = half4(xp[3]);
                            const half4 x4 = half4(xp[4]), x5 = half4(xp[5]), x6 = half4(xp[6]), x7 = half4(xp[7]);
                            half4 ha = w0 * x0;
                            ha = metal::fma(w1, x1, ha); ha = metal::fma(w2, x2, ha);
                            ha = metal::fma(w3, x3, ha); ha = metal::fma(w4, x4, ha);
                            ha = metal::fma(w5, x5, ha); ha = metal::fma(w6, x6, ha);
                            ha = metal::fma(w7, x7, ha);
                            const float d = (float(ha.x) + float(ha.y)) + (float(ha.z) + float(ha.w));
                            const half4 xs = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
                            const float sx = (float(xs.x) + float(xs.y)) + (float(xs.z) + float(xs.w));
                            acc[m] = metal::fma(d, ws_cur, metal::fma(sx, wb_cur, acc[m]));
                        }
                    }
                }
                pw_cur = pw_nxt;
                ws_cur = ws_nxt;
                wb_cur = wb_nxt;
            }
        }
#undef Q4A_PE_DECODE8

        for (int m = 0; m < M; ++m) {
#pragma clang loop unroll(full)
            for (ushort off = 1u; off < ushort(LPR); off <<= 1u) {
                acc[m] += metal::simd_shuffle_xor(acc[m], off);
            }
        }
        if (lk == 0 && live_n) {
            device OutT* y = reinterpret_cast<device OutT*>(b.qs__op_y);
            for (int m = 0; m < M; ++m) {
                y[size_t(m) * size_t(N) + size_t(n)] = OutT(acc[m]);
            }
        }
    }
#endif

    template <typename Binding, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void dispatch_s18(
        QS_CONST_REF(Bindings) b,
        QS_SHARED_PTR(qs_u8) smem,
        uint tgid_x,
        uint sgi,
        uint lane
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::store_t::OutT OutT;
        constexpr int kXDt = Binding::in_t::kXDtCode;
        constexpr int kSbDt = Binding::in_t::kSbDtCode;
        constexpr bool kUseSmem = Binding::in_t::kUseSmem;
        if constexpr (kXDt == 0 && kSbDt == 0) run_impl<bfloat, bfloat, OutT, kUseSmem>(b, smem, tgid_x, sgi, lane);
        else if constexpr (kXDt == 0 && kSbDt == 1) run_impl<bfloat, half, OutT, kUseSmem>(b, smem, tgid_x, sgi, lane);
        else if constexpr (kXDt == 1 && kSbDt == 1) run_impl<half, half, OutT, kUseSmem>(b, smem, tgid_x, sgi, lane);
        else if constexpr (kXDt == 1 && kSbDt == 0) run_impl<half, bfloat, OutT, kUseSmem>(b, smem, tgid_x, sgi, lane);
        else if constexpr (kXDt == 2 && kSbDt == 2) run_impl<float, float, OutT, kUseSmem>(b, smem, tgid_x, sgi, lane);
        else run_impl<float, bfloat, OutT, kUseSmem>(b, smem, tgid_x, sgi, lane);
#else
        (void)b; (void)smem; (void)tgid_x; (void)sgi; (void)lane;
#endif
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        dispatch_s18<Binding>(b, smem, uint(QS_BLOCK_IDX_X()), uint(QS_HW_WARP_ID()), uint(QS_HW_LANE_ID()));
        (void)p;
#else
        (void)b; (void)p; (void)smem;
#endif
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        dispatch_s18<Binding>(b, nullptr, uint(QS_BLOCK_IDX_X()), uint(QS_HW_WARP_ID()), uint(QS_HW_LANE_ID()));
        (void)p;
#else
        (void)b; (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_NAX_INT8_PKG_E_DECODE_CORE_QKH_HPP
