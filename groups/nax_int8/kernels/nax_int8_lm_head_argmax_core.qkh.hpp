// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 LM-Head Block-Argmax & Shard-Reduction Cores for `turbonax-nax-int8`.
//
// Matches TurboNAX v1 `hint8_decode.metal` `HINT8_STEP == 6` (HINT8 B256F), `HINT8_STEP == 10`
// (Q4-G64), and `HINT8_STEP == 7` (shard reduction -> `pmass [M, SHARDS, 4] f32`) bit-for-bit (0-ULP):
//   - `LmHeadBlockArgmaxCore`: single shared core (`NSG=8, TG=256`, `smem_bytes=1024`) with:
//       * Swappable `Binding::in_t` weight+dot loaders parameterized by compile-time `FIXED_BM`
//         in `{1, 4, 8, 16}` (matching Apple GPU per-PSO register budgets with zero K-loop branches):
//           - `LmHeadHint8B256LoaderT<XT, FIXED_BM>` (`LPR=16, ROWS_SG=2, BN=16`, HINT8 B256F)
//           - `LmHeadQ4G64LoaderT<XT, FIXED_BM>`     (`LPR=8,  ROWS_SG=4, BN=32`, Q4-G64 FP16 0x6400u bit-trick)
//       * Swappable `Binding::store_t`:
//           - `LmHeadBlockArgmaxStore` (optional `softcap * precise::tanh`, optional `suppress_mask`,
//             NaN/-Inf skip, lowest-index tie break, simd + TG reduction -> `out_v`, `out_i`)
//   - `BlockArgmaxReduceCore`: single shared shard-reduction core (`TG=256, smem_bytes=64`) with:
//       * Swappable `Binding::in_t`: `BlockArgmaxPairLoader`
//       * Swappable `Binding::store_t`: `BlockArgmaxPmassStore`

#ifndef QS_NAX_INT8_LM_HEAD_ARGMAX_CORE_QKH_HPP
#define QS_NAX_INT8_LM_HEAD_ARGMAX_CORE_QKH_HPP

namespace qs_hooks {

/// `Binding::in_t` coalesced HINT8 B256F LM-head dot loader (`LPR=16, NSG=8, BN=16`, `XT` = `bfloat` or `half`).
/// Exact match to TurboNAX v1 `hint8_decode.metal` `HINT8_STEP == 6` (`BMAX_NSG=8, BMAX_RPT=1`).
template <typename XT, int FIXED_BM, bool IS_EXACT_BM>
struct LmHeadHint8B256LoaderT {
    QS_STATIC_CONSTEXPR qs_u32 LPR = 16u;
    QS_STATIC_CONSTEXPR qs_u32 ROWS_SG = 2u;
    QS_STATIC_CONSTEXPR qs_u32 BN = 16u;
    QS_STATIC_CONSTEXPR int kFixedBM = FIXED_BM;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_wq[ctx.col_idx];
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void dot_rows(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        int n_safe,
        int m_rows,
        int K,
        int lk,
        thread float (&acc)[FIXED_BM]
    ) {
        const device XT* x_rot = reinterpret_cast<const device XT*>(b.qs__op_x_rot);
        const device int8_t* wq = reinterpret_cast<const device int8_t*>(b.qs__op_wq);
        const device float* ws = reinterpret_cast<const device float*>(b.qs__op_ws);

        const int n_tot = int(p.qs__op_n_tot);
        const int nb = K >> 8;
        const size_t w_off = size_t(n_safe) * size_t(K);

        if constexpr (FIXED_BM == 1) {
            (void)m_rows;
            float a0 = 0.0f;
            if (nb > 0) {
                const int k_init = lk * 16;
                uint4 w4_cur = *(const device uint4*)(wq + w_off + size_t(k_init));
                float ws_cur = ws[size_t(n_safe)];
                for (int blk = 0; blk < nb; ++blk) {
                    uint4 w4_nxt = uint4(0);
                    float ws_nxt = 0.0f;
                    if (blk + 1 < nb) {
                        const int k_nxt = (blk + 1) * 256 + k_init;
                        w4_nxt = *(const device uint4*)(wq + w_off + size_t(k_nxt));
                        ws_nxt = ws[size_t(blk + 1) * size_t(n_tot) + size_t(n_safe)];
                    }
                    const device uint4* xu = reinterpret_cast<const device uint4*>(x_rot + size_t(blk * 256 + k_init));
                    const uint4 u0 = xu[0];
                    const uint4 u1 = xu[1];
                    const float4 x0 = float4(as_type<vec<XT, 4>>(u0.xy));
                    const float4 x1 = float4(as_type<vec<XT, 4>>(u0.zw));
                    const float4 x2 = float4(as_type<vec<XT, 4>>(u1.xy));
                    const float4 x3 = float4(as_type<vec<XT, 4>>(u1.zw));
                    const char4 c0 = as_type<char4>(w4_cur.x);
                    const char4 c1 = as_type<char4>(w4_cur.y);
                    const char4 c2 = as_type<char4>(w4_cur.z);
                    const char4 c3 = as_type<char4>(w4_cur.w);
                    const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
                    const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
                    const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
                    const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
                    const float d = metal::dot(x0, w0) + metal::dot(x1, w1) +
                                    metal::dot(x2, w2) + metal::dot(x3, w3);
                    a0 = metal::fma(d, ws_cur, a0);
                    w4_cur = w4_nxt;
                    ws_cur = ws_nxt;
                }
            }
            a0 += simd_shuffle_xor(a0, ushort(1));
            a0 += simd_shuffle_xor(a0, ushort(2));
            a0 += simd_shuffle_xor(a0, ushort(4));
            a0 += simd_shuffle_xor(a0, ushort(8));
            acc[0] = a0;
        } else {
#pragma clang loop unroll(full)
            for (int m = 0; m < FIXED_BM; ++m) acc[m] = 0.0f;

            if (nb > 0) {
                const int k_init = lk * 16;
                uint4 w4_cur = *(const device uint4*)(wq + w_off + size_t(k_init));
                float ws_cur = ws[size_t(n_safe)];
                const int m_last = m_rows - 1;
                for (int blk = 0; blk < nb; ++blk) {
                    uint4 w4_nxt = uint4(0);
                    float ws_nxt = 0.0f;
                    if (blk + 1 < nb) {
                        const int k_nxt = (blk + 1) * 256 + k_init;
                        w4_nxt = *(const device uint4*)(wq + w_off + size_t(k_nxt));
                        ws_nxt = ws[size_t(blk + 1) * size_t(n_tot) + size_t(n_safe)];
                    }
                    const char4 c0 = as_type<char4>(w4_cur.x);
                    const char4 c1 = as_type<char4>(w4_cur.y);
                    const char4 c2 = as_type<char4>(w4_cur.z);
                    const char4 c3 = as_type<char4>(w4_cur.w);
                    const float4 w0 = float4(float(c0.x), float(c0.y), float(c0.z), float(c0.w));
                    const float4 w1 = float4(float(c1.x), float(c1.y), float(c1.z), float(c1.w));
                    const float4 w2 = float4(float(c2.x), float(c2.y), float(c2.z), float(c2.w));
                    const float4 w3 = float4(float(c3.x), float(c3.y), float(c3.z), float(c3.w));
                    const device XT* x_base = x_rot + size_t(blk * 256 + k_init);
#pragma clang loop unroll(full)
                    for (int m = 0; m < FIXED_BM; ++m) {
                        const int rm = IS_EXACT_BM ? m : metal::min(m, m_last);
                        const device uint4* xu = reinterpret_cast<const device uint4*>(x_base + size_t(rm) * size_t(K));
                        const uint4 u0 = xu[0];
                        const uint4 u1 = xu[1];
                        const float4 x0 = float4(as_type<vec<XT, 4>>(u0.xy));
                        const float4 x1 = float4(as_type<vec<XT, 4>>(u0.zw));
                        const float4 x2 = float4(as_type<vec<XT, 4>>(u1.xy));
                        const float4 x3 = float4(as_type<vec<XT, 4>>(u1.zw));
                        const float d = metal::dot(x0, w0) + metal::dot(x1, w1) +
                                        metal::dot(x2, w2) + metal::dot(x3, w3);
                        acc[m] = metal::fma(d, ws_cur, acc[m]);
                    }
                    w4_cur = w4_nxt;
                    ws_cur = ws_nxt;
                }
            }

#pragma clang loop unroll(full)
            for (int m = 0; m < FIXED_BM; ++m) {
                float v_ = acc[m];
                v_ += simd_shuffle_xor(v_, ushort(1));
                v_ += simd_shuffle_xor(v_, ushort(2));
                v_ += simd_shuffle_xor(v_, ushort(4));
                v_ += simd_shuffle_xor(v_, ushort(8));
                acc[m] = v_;
            }
        }
    }
#endif
};

#if defined(__METAL_VERSION__)
#define QS_DEFINE_LM_HEAD_HINT8_LOADER(NAME_, METAL_XT_, HOST_XT_, FIXED_BM_, EXACT_) \
struct NAME_ { \
    QS_STATIC_CONSTEXPR qs_u32 LPR = 16u; \
    QS_STATIC_CONSTEXPR qs_u32 ROWS_SG = 2u; \
    QS_STATIC_CONSTEXPR qs_u32 BN = 16u; \
    QS_STATIC_CONSTEXPR int kFixedBM = FIXED_BM_; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) { \
        return LmHeadHint8B256LoaderT<HOST_XT_, FIXED_BM_, EXACT_>::apply(ctx); \
    } \
    template <typename Bindings, typename Params> \
    static QS_DEVICE QS_FORCEINLINE void dot_rows( \
        QS_CONST_REF(Bindings) b, QS_PARAM_REF(Params) p, \
        int n_safe, int m_rows, int K, int lk, thread float (&acc)[FIXED_BM_] \
    ) { \
        LmHeadHint8B256LoaderT<METAL_XT_, FIXED_BM_, EXACT_>::dot_rows(b, p, n_safe, m_rows, K, lk, acc); \
    } \
};
#else
#define QS_DEFINE_LM_HEAD_HINT8_LOADER(NAME_, METAL_XT_, HOST_XT_, FIXED_BM_, EXACT_) \
struct NAME_ { \
    QS_STATIC_CONSTEXPR qs_u32 LPR = 16u; \
    QS_STATIC_CONSTEXPR qs_u32 ROWS_SG = 2u; \
    QS_STATIC_CONSTEXPR qs_u32 BN = 16u; \
    QS_STATIC_CONSTEXPR int kFixedBM = FIXED_BM_; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) { \
        return LmHeadHint8B256LoaderT<HOST_XT_, FIXED_BM_, EXACT_>::apply(ctx); \
    } \
};
#endif

QS_DEFINE_LM_HEAD_HINT8_LOADER(LmHeadHint8B256Loader, bfloat, qs_bf16, 1, true)
QS_DEFINE_LM_HEAD_HINT8_LOADER(LmHeadHint8B256Bm4Loader, bfloat, qs_bf16, 4, true)
QS_DEFINE_LM_HEAD_HINT8_LOADER(LmHeadHint8B256Bm8Loader, bfloat, qs_bf16, 8, true)
QS_DEFINE_LM_HEAD_HINT8_LOADER(LmHeadHint8B256Bm16Loader, bfloat, qs_bf16, 16, true)
QS_DEFINE_LM_HEAD_HINT8_LOADER(LmHeadHint8B256GenLoader, bfloat, qs_bf16, 16, false)
QS_DEFINE_LM_HEAD_HINT8_LOADER(LmHeadHint8B256F16Loader, half, qs_f16, 1, true)
QS_DEFINE_LM_HEAD_HINT8_LOADER(LmHeadHint8B256F16Bm4Loader, half, qs_f16, 4, true)
QS_DEFINE_LM_HEAD_HINT8_LOADER(LmHeadHint8B256F16Bm8Loader, half, qs_f16, 8, true)
QS_DEFINE_LM_HEAD_HINT8_LOADER(LmHeadHint8B256F16Bm16Loader, half, qs_f16, 16, true)
QS_DEFINE_LM_HEAD_HINT8_LOADER(LmHeadHint8B256F16GenLoader, half, qs_f16, 16, false)
#undef QS_DEFINE_LM_HEAD_HINT8_LOADER

/// `Binding::in_t` coalesced Q4-G64 LM-head dot loader (`LPR=8, NSG=8, BN=32`, `XT` = `bfloat` or `half`).
/// Exact match to TurboNAX v1 `hint8_decode.metal` `HINT8_STEP == 10` (IEEE-754 `0x6400u` FP16 bit-trick).
template <typename XT, int FIXED_BM, bool IS_EXACT_BM>
struct LmHeadQ4G64LoaderT {
    QS_STATIC_CONSTEXPR qs_u32 LPR = 8u;
    QS_STATIC_CONSTEXPR qs_u32 ROWS_SG = 4u;
    QS_STATIC_CONSTEXPR qs_u32 BN = 32u;
    QS_STATIC_CONSTEXPR int kFixedBM = FIXED_BM;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_wq_q4[ctx.col_idx];
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void dot_rows(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        int n_safe,
        int m_rows,
        int K,
        int lk,
        thread float (&acc)[FIXED_BM]
    ) {
        (void)p;
        const device XT* x_rot = reinterpret_cast<const device XT*>(b.qs__op_x_rot);
        const device uchar* wq_q4 = reinterpret_cast<const device uchar*>(b.qs__op_wq_q4);
        const device half* ws_q4 = reinterpret_cast<const device half*>(b.qs__op_ws_q4);

        const int nb = K >> 8;
        const int ng64 = K >> 6;
        const device uchar* w_row = wq_q4 + size_t(n_safe) * size_t(K >> 1);
        const device half* ws_row = ws_q4 + size_t(n_safe) * size_t(ng64);

        const ushort4 q4_mask_h = ushort4(0x6400u);
        const half4 q4_bias_h = half4(1032.0h);

        if constexpr (FIXED_BM == 1) {
            (void)m_rows;
            float a0 = 0.0f;
            if (nb > 0) {
                const int k_init = lk * 32;
                uint4 pw_cur = *(const device uint4*)(w_row + size_t(k_init >> 1));
                float ws_cur = float(ws_row[lk >> 1]);
                for (int blk = 0; blk < nb; ++blk) {
                    uint4 pw_nxt = uint4(0);
                    float ws_nxt = 0.0f;
                    if (blk + 1 < nb) {
                        const int k_nxt = (blk + 1) * 256 + k_init;
                        pw_nxt = *(const device uint4*)(w_row + size_t(k_nxt >> 1));
                        ws_nxt = float(ws_row[(blk + 1) * 4 + (lk >> 1)]);
                    }
                    const uint u0 = pw_cur.x;
                    const half4 w0 = as_type<half4>((ushort4(u0, u0 >> 4, u0 >> 8, u0 >> 12) & ushort4(0xFu)) | q4_mask_h) - q4_bias_h;
                    const half4 w1 = as_type<half4>((ushort4(u0 >> 16, u0 >> 20, u0 >> 24, u0 >> 28) & ushort4(0xFu)) | q4_mask_h) - q4_bias_h;
                    const uint u1 = pw_cur.y;
                    const half4 w2 = as_type<half4>((ushort4(u1, u1 >> 4, u1 >> 8, u1 >> 12) & ushort4(0xFu)) | q4_mask_h) - q4_bias_h;
                    const half4 w3 = as_type<half4>((ushort4(u1 >> 16, u1 >> 20, u1 >> 24, u1 >> 28) & ushort4(0xFu)) | q4_mask_h) - q4_bias_h;
                    const uint u2 = pw_cur.z;
                    const half4 w4 = as_type<half4>((ushort4(u2, u2 >> 4, u2 >> 8, u2 >> 12) & ushort4(0xFu)) | q4_mask_h) - q4_bias_h;
                    const half4 w5 = as_type<half4>((ushort4(u2 >> 16, u2 >> 20, u2 >> 24, u2 >> 28) & ushort4(0xFu)) | q4_mask_h) - q4_bias_h;
                    const uint u3 = pw_cur.w;
                    const half4 w6 = as_type<half4>((ushort4(u3, u3 >> 4, u3 >> 8, u3 >> 12) & ushort4(0xFu)) | q4_mask_h) - q4_bias_h;
                    const half4 w7 = as_type<half4>((ushort4(u3 >> 16, u3 >> 20, u3 >> 24, u3 >> 28) & ushort4(0xFu)) | q4_mask_h) - q4_bias_h;
                    const device vec<XT, 4>* xp = reinterpret_cast<const device vec<XT, 4>*>(x_rot + size_t(blk * 256 + k_init));
                    half4 ha = w0 * half4(xp[0]);
                    ha = metal::fma(w1, half4(xp[1]), ha);
                    ha = metal::fma(w2, half4(xp[2]), ha);
                    ha = metal::fma(w3, half4(xp[3]), ha);
                    ha = metal::fma(w4, half4(xp[4]), ha);
                    ha = metal::fma(w5, half4(xp[5]), ha);
                    ha = metal::fma(w6, half4(xp[6]), ha);
                    ha = metal::fma(w7, half4(xp[7]), ha);
                    const float d = float(ha.x) + float(ha.y) + float(ha.z) + float(ha.w);
                    a0 = metal::fma(d, ws_cur, a0);
                    pw_cur = pw_nxt;
                    ws_cur = ws_nxt;
                }
            }
            a0 += simd_shuffle_xor(a0, ushort(1));
            a0 += simd_shuffle_xor(a0, ushort(2));
            a0 += simd_shuffle_xor(a0, ushort(4));
            acc[0] = a0;
        } else {
#pragma clang loop unroll(full)
            for (int m = 0; m < FIXED_BM; ++m) acc[m] = 0.0f;

            if (nb > 0) {
                const int k_init = lk * 32;
                uint4 pw_cur = *(const device uint4*)(w_row + size_t(k_init >> 1));
                float ws_cur = float(ws_row[lk >> 1]);
                const int m_last = m_rows - 1;
                for (int blk = 0; blk < nb; ++blk) {
                    uint4 pw_nxt = uint4(0);
                    float ws_nxt = 0.0f;
                    if (blk + 1 < nb) {
                        const int k_nxt = (blk + 1) * 256 + k_init;
                        pw_nxt = *(const device uint4*)(w_row + size_t(k_nxt >> 1));
                        ws_nxt = float(ws_row[(blk + 1) * 4 + (lk >> 1)]);
                    }
                    const uint u0 = pw_cur.x;
                    const half4 w0 = as_type<half4>((ushort4(u0, u0 >> 4, u0 >> 8, u0 >> 12) & ushort4(0xFu)) | q4_mask_h) - q4_bias_h;
                    const half4 w1 = as_type<half4>((ushort4(u0 >> 16, u0 >> 20, u0 >> 24, u0 >> 28) & ushort4(0xFu)) | q4_mask_h) - q4_bias_h;
                    const uint u1 = pw_cur.y;
                    const half4 w2 = as_type<half4>((ushort4(u1, u1 >> 4, u1 >> 8, u1 >> 12) & ushort4(0xFu)) | q4_mask_h) - q4_bias_h;
                    const half4 w3 = as_type<half4>((ushort4(u1 >> 16, u1 >> 20, u1 >> 24, u1 >> 28) & ushort4(0xFu)) | q4_mask_h) - q4_bias_h;
                    const uint u2 = pw_cur.z;
                    const half4 w4 = as_type<half4>((ushort4(u2, u2 >> 4, u2 >> 8, u2 >> 12) & ushort4(0xFu)) | q4_mask_h) - q4_bias_h;
                    const half4 w5 = as_type<half4>((ushort4(u2 >> 16, u2 >> 20, u2 >> 24, u2 >> 28) & ushort4(0xFu)) | q4_mask_h) - q4_bias_h;
                    const uint u3 = pw_cur.w;
                    const half4 w6 = as_type<half4>((ushort4(u3, u3 >> 4, u3 >> 8, u3 >> 12) & ushort4(0xFu)) | q4_mask_h) - q4_bias_h;
                    const half4 w7 = as_type<half4>((ushort4(u3 >> 16, u3 >> 20, u3 >> 24, u3 >> 28) & ushort4(0xFu)) | q4_mask_h) - q4_bias_h;

                    const device XT* x_base = x_rot + size_t(blk * 256 + k_init);
#pragma clang loop unroll(full)
                    for (int m = 0; m < FIXED_BM; ++m) {
                        const int rm = IS_EXACT_BM ? m : metal::min(m, m_last);
                        const device vec<XT, 4>* xp = reinterpret_cast<const device vec<XT, 4>*>(x_base + size_t(rm) * size_t(K));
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

#pragma clang loop unroll(full)
            for (int m = 0; m < FIXED_BM; ++m) {
                float v_ = acc[m];
                v_ += simd_shuffle_xor(v_, ushort(1));
                v_ += simd_shuffle_xor(v_, ushort(2));
                v_ += simd_shuffle_xor(v_, ushort(4));
                acc[m] = v_;
            }
        }
    }
#endif
};

#if defined(__METAL_VERSION__)
#define QS_DEFINE_LM_HEAD_Q4_LOADER(NAME_, METAL_XT_, HOST_XT_, FIXED_BM_, EXACT_) \
struct NAME_ { \
    QS_STATIC_CONSTEXPR qs_u32 LPR = 8u; \
    QS_STATIC_CONSTEXPR qs_u32 ROWS_SG = 4u; \
    QS_STATIC_CONSTEXPR qs_u32 BN = 32u; \
    QS_STATIC_CONSTEXPR int kFixedBM = FIXED_BM_; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE qs_u8 apply(QS_CONST_REF(CtxT) ctx) { \
        return LmHeadQ4G64LoaderT<HOST_XT_, FIXED_BM_, EXACT_>::apply(ctx); \
    } \
    template <typename Bindings, typename Params> \
    static QS_DEVICE QS_FORCEINLINE void dot_rows( \
        QS_CONST_REF(Bindings) b, QS_PARAM_REF(Params) p, \
        int n_safe, int m_rows, int K, int lk, thread float (&acc)[FIXED_BM_] \
    ) { \
        LmHeadQ4G64LoaderT<METAL_XT_, FIXED_BM_, EXACT_>::dot_rows(b, p, n_safe, m_rows, K, lk, acc); \
    } \
};
#else
#define QS_DEFINE_LM_HEAD_Q4_LOADER(NAME_, METAL_XT_, HOST_XT_, FIXED_BM_, EXACT_) \
struct NAME_ { \
    QS_STATIC_CONSTEXPR qs_u32 LPR = 8u; \
    QS_STATIC_CONSTEXPR qs_u32 ROWS_SG = 4u; \
    QS_STATIC_CONSTEXPR qs_u32 BN = 32u; \
    QS_STATIC_CONSTEXPR int kFixedBM = FIXED_BM_; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE qs_u8 apply(QS_CONST_REF(CtxT) ctx) { \
        return LmHeadQ4G64LoaderT<HOST_XT_, FIXED_BM_, EXACT_>::apply(ctx); \
    } \
};
#endif

QS_DEFINE_LM_HEAD_Q4_LOADER(LmHeadQ4G64Loader, bfloat, qs_bf16, 1, true)
QS_DEFINE_LM_HEAD_Q4_LOADER(LmHeadQ4G64Bm4Loader, bfloat, qs_bf16, 4, true)
QS_DEFINE_LM_HEAD_Q4_LOADER(LmHeadQ4G64Bm8Loader, bfloat, qs_bf16, 8, true)
QS_DEFINE_LM_HEAD_Q4_LOADER(LmHeadQ4G64Bm16Loader, bfloat, qs_bf16, 16, true)
QS_DEFINE_LM_HEAD_Q4_LOADER(LmHeadQ4G64GenLoader, bfloat, qs_bf16, 16, false)
QS_DEFINE_LM_HEAD_Q4_LOADER(LmHeadQ4G64F16Loader, half, qs_f16, 1, true)
QS_DEFINE_LM_HEAD_Q4_LOADER(LmHeadQ4G64F16Bm4Loader, half, qs_f16, 4, true)
QS_DEFINE_LM_HEAD_Q4_LOADER(LmHeadQ4G64F16Bm8Loader, half, qs_f16, 8, true)
QS_DEFINE_LM_HEAD_Q4_LOADER(LmHeadQ4G64F16Bm16Loader, half, qs_f16, 16, true)
QS_DEFINE_LM_HEAD_Q4_LOADER(LmHeadQ4G64F16GenLoader, half, qs_f16, 16, false)
#undef QS_DEFINE_LM_HEAD_Q4_LOADER

/// `Binding::store_t` tail node owning `out_i [M, NUM_TGS] int32` in `QsChain<LmHeadBlockArgmaxStore, LmHeadBlockArgmaxIdxStore>`.
struct LmHeadBlockArgmaxIdxStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_i32 idx = (qs_i32)v;
        ctx.qs__op_out_i[ctx.col_idx] = idx;
        return idx;
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void write_idx(QS_CONST_REF(Bindings) b, size_t at, int gid) {
        device int* out_i = reinterpret_cast<device int*>(b.qs__op_out_i);
        out_i[at] = gid;
    }
#endif
};

/// `Binding::store_t` zero-softcap, zero-mask plain TG block-argmax store (served Qwen4 decode/spec-verify).
/// Eliminates `metal::precise::tanh` and `mask` register pressure from the PSO to match v1's exact occupancy.
struct LmHeadBlockArgmaxPlainStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_out_v[ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__)
    template <qs_u32 LPR, int FIXED_BM, typename IdxStore, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void reduce_and_store(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        const thread float (&acc)[FIXED_BM],
        int n_row,
        bool live_n,
        int m_rows,
        int lk,
        uint lane,
        uint sgi,
        uint tid,
        int tgid,
        QS_SHARED_PTR(qs_u8) smem
    ) {
        (void)m_rows;
        device float* out_v = reinterpret_cast<device float*>(b.qs__op_out_v);
        const int vocab = int(p.qs__op_vocab);
        const int num_tgs = int(p.qs__op_num_tgs);
        const bool active = (lk == 0) && live_n;

        threadgroup float* tg_v = reinterpret_cast<threadgroup float*>(smem);
        threadgroup int* tg_i = reinterpret_cast<threadgroup int*>(smem + 16u * 8u * 4u);

#pragma clang loop unroll(full)
        for (int m = 0; m < FIXED_BM; ++m) {
            float bv = -INFINITY;
            int bi = vocab;
            if (active) {
                const float cval = float(bfloat(acc[m]));
                if (!metal::isnan(cval) && cval != -INFINITY) {
                    bv = cval;
                    bi = n_row;
                }
            }
#pragma clang loop unroll(full)
            for (ushort off = ushort(LPR); off < 32u; off <<= 1) {
                const float ov = simd_shuffle_xor(bv, off);
                const int oi = simd_shuffle_xor(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0u) {
                tg_v[m * 8 + int(sgi)] = bv;
                tg_i[m * 8 + int(sgi)] = bi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < uint(FIXED_BM)) {
            const uint m = tid;
            float gmx = tg_v[m * 8u + 0u];
            int gid = tg_i[m * 8u + 0u];
#pragma clang loop unroll(full)
            for (uint s = 1u; s < 8u; ++s) {
                const float ov = tg_v[m * 8u + s];
                const int oi = tg_i[m * 8u + s];
                if (ov > gmx || (ov == gmx && oi < gid)) {
                    gmx = ov;
                    gid = oi;
                }
            }
            const size_t at = size_t(m) * size_t(num_tgs) + size_t(tgid);
            out_v[at] = gmx;
            IdxStore::write_idx(b, at, gid);
        }
    }
#endif
};

/// `Binding::store_t` softcap + suppress_mask + TG block-argmax store (`out_v [M, NUM_TGS] f32`, chained with `LmHeadBlockArgmaxIdxStore`).
struct LmHeadBlockArgmaxStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_out_v[ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__)
    template <qs_u32 LPR, int FIXED_BM, typename IdxStore, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void reduce_and_store(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        const thread float (&acc)[FIXED_BM],
        int n_row,
        bool live_n,
        int m_rows,
        int lk,
        uint lane,
        uint sgi,
        uint tid,
        int tgid,
        QS_SHARED_PTR(qs_u8) smem
    ) {
        const device uchar* mask = reinterpret_cast<const device uchar*>(b.qs__op_mask);
        device float* out_v = reinterpret_cast<device float*>(b.qs__op_out_v);

        const int vocab = int(p.qs__op_vocab);
        const int num_tgs = int(p.qs__op_num_tgs);
        const uint has_mask = p.qs__op_has_mask;
        const uint softcap_bits = p.qs__op_softcap_bits;
        const float softcap = as_type<float>(softcap_bits);
        const float inv_softcap = as_type<float>(p.qs__op_inv_softcap_bits);

        bool masked = false;
        if (lk == 0 && live_n && has_mask != 0u) {
            masked = (mask[n_row] != 0u);
        }
        const bool active = (lk == 0) && live_n && !masked;

        threadgroup float* tg_v = reinterpret_cast<threadgroup float*>(smem);
        threadgroup int* tg_i = reinterpret_cast<threadgroup int*>(smem + 16u * 8u * 4u);

#pragma clang loop unroll(full)
        for (int m = 0; m < FIXED_BM; ++m) {
            float bv = -INFINITY;
            int bi = vocab;
            if (active) {
                const float raw_v = float(bfloat(acc[m]));
                const float cval = (softcap_bits != 0u) ? (softcap * metal::precise::tanh(raw_v * inv_softcap)) : raw_v;
                if (!metal::isnan(cval) && cval != -INFINITY) {
                    bv = cval;
                    bi = n_row;
                }
            }
#pragma clang loop unroll(full)
            for (ushort off = ushort(LPR); off < 32u; off <<= 1) {
                const float ov = simd_shuffle_xor(bv, off);
                const int oi = simd_shuffle_xor(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0u) {
                tg_v[m * 8 + int(sgi)] = bv;
                tg_i[m * 8 + int(sgi)] = bi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < uint(m_rows)) {
            const uint m = tid;
            float gmx = tg_v[m * 8u + 0u];
            int gid = tg_i[m * 8u + 0u];
#pragma clang loop unroll(full)
            for (uint s = 1u; s < 8u; ++s) {
                const float ov = tg_v[m * 8u + s];
                const int oi = tg_i[m * 8u + s];
                if (ov > gmx || (ov == gmx && oi < gid)) {
                    gmx = ov;
                    gid = oi;
                }
            }
            const size_t at = size_t(m) * size_t(num_tgs) + size_t(tgid);
            out_v[at] = gmx;
            IdxStore::write_idx(b, at, gid);
        }
    }
#endif
};

template <typename StoreT>
struct LmHeadStoreDispatch {
    template <qs_u32 LPR, int FIXED_BM, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        const thread float (&acc)[FIXED_BM],
        int n_row,
        bool live_n,
        int m_rows,
        int lk,
        uint lane,
        uint sgi,
        uint tid,
        int tgid,
        QS_SHARED_PTR(qs_u8) smem
    ) {
#if defined(__METAL_VERSION__)
        StoreT::template reduce_and_store<LPR, FIXED_BM, LmHeadBlockArgmaxIdxStore>(
            b, p, acc, n_row, live_n, m_rows, lk, lane, sgi, tid, tgid, smem
        );
#else
        (void)b; (void)p; (void)acc; (void)n_row; (void)live_n; (void)m_rows;
        (void)lk; (void)lane; (void)sgi; (void)tid; (void)tgid; (void)smem;
#endif
    }
};

template <typename Pro, typename ValStore, typename IdxStore>
struct LmHeadStoreDispatch<::QsChain<Pro, ValStore, IdxStore>> {
    template <qs_u32 LPR, int FIXED_BM, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        const thread float (&acc)[FIXED_BM],
        int n_row,
        bool live_n,
        int m_rows,
        int lk,
        uint lane,
        uint sgi,
        uint tid,
        int tgid,
        QS_SHARED_PTR(qs_u8) smem
    ) {
#if defined(__METAL_VERSION__)
        ValStore::template reduce_and_store<LPR, FIXED_BM, IdxStore>(
            b, p, acc, n_row, live_n, m_rows, lk, lane, sgi, tid, tgid, smem
        );
#else
        (void)b; (void)p; (void)acc; (void)n_row; (void)live_n; (void)m_rows;
        (void)lk; (void)lane; (void)sgi; (void)tid; (void)tgid; (void)smem;
#endif
    }
};

/// `Binding::in_t` loader for Stage-2 block-argmax shard reduction (`out_v`, `out_i`).
struct BlockArgmaxPairLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_out_v[ctx.col_idx];
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_pair(
        QS_CONST_REF(Bindings) b,
        size_t idx,
        thread float& v,
        thread int& id
    ) {
        const device float* out_v = reinterpret_cast<const device float*>(b.qs__op_out_v);
        const device int* out_i = reinterpret_cast<const device int*>(b.qs__op_out_i);
        v = out_v[idx];
        id = out_i[idx];
    }
#endif
};

/// `Binding::store_t` shard writer -> `pmass [M, SHARDS, 4] f32` (`gmx, 0, 0, as_type<float>(gid)`).
struct BlockArgmaxPmassStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_pmass[ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_shard(
        QS_CONST_REF(Bindings) b,
        uint m,
        uint shard,
        uint shards,
        float gmx,
        int gid
    ) {
        device float* pmass = reinterpret_cast<device float*>(b.qs__op_pmass);
        const size_t at = (size_t(m) * size_t(shards) + size_t(shard)) * 4u;
        pmass[at + 0u] = gmx;
        pmass[at + 1u] = 0.0f;
        pmass[at + 2u] = 0.0f;
        pmass[at + 3u] = as_type<float>(gid);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

/// Composable LM-Head Block-Argmax Core (`NSG=8, TG=256, smem_bytes=1024`).
/// Grid: `(ceilDiv(vocab, BN), 1, 1)`, TG: `(256, 1, 1)`.
struct LmHeadBlockArgmaxCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        constexpr int LPR = int(Loader::LPR);
        constexpr int ROWS_SG = int(Loader::ROWS_SG);
        constexpr int BN = int(Loader::BN);
        constexpr int FIXED_BM = Loader::kFixedBM;

        const int m_rows = int(p.qs__op_m_rows);
        const int vocab = int(p.qs__op_vocab);
        const int K = int(p.qs__op_k_dim);
        if (m_rows <= 0 || m_rows > FIXED_BM || vocab <= 0 || K <= 0) return;

        const uint sgi = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = sgi * 32u + lane;
        const int row_in_sg = int(lane) / LPR;
        const int lk = int(lane) & (LPR - 1);
        const int tgid = int(qs_tgid3.x);
        const int n_row = tgid * BN + int(sgi) * ROWS_SG + row_in_sg;
        const bool live_n = n_row < vocab;
        const int n_safe = metal::min(n_row, vocab - 1);

        float acc[FIXED_BM];
        Loader::dot_rows(b, p, n_safe, m_rows, K, lk, acc);
        ::qs_hooks::LmHeadStoreDispatch<Store>::template run<Loader::LPR, FIXED_BM>(
            b, p, acc, n_row, live_n, m_rows, lk, lane, sgi, tid, tgid, smem
        );
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

/// Composable Stage-2 Block-Argmax Shard-Reduction Core (`TG=256, smem_bytes=64`).
/// Grid: `(shards, m_rows, 1)`, TG: `(256, 1, 1)`.
struct BlockArgmaxReduceCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        const uint m = qs_tgid3.y;
        const uint shard = qs_tgid3.x;
        const uint sg = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = sg * 32u + lane;

        const uint m_rows = p.qs__op_m_rows;
        const uint num_tgs = p.qs__op_num_tgs;
        const uint shards = p.qs__op_shards;
        const int vocab = int(p.qs__op_vocab);
        if (m >= m_rows || shard >= shards) return;

        const uint chunk = (num_tgs + shards - 1u) / shards;
        const uint lo = shard * chunk;
        const uint hi = metal::min(num_tgs, lo + chunk);
        const size_t row_off = size_t(m) * size_t(num_tgs);

        float bv = -INFINITY;
        int bi = vocab;
        for (uint col = lo + tid; col < hi; col += 256u) {
            float v = 0.0f;
            int id = vocab;
            Loader::load_pair(b, row_off + size_t(col), v, id);
            if (v > bv || (v == bv && id < bi)) {
                bv = v;
                bi = id;
            }
        }

#pragma clang loop unroll(full)
        for (ushort off = 16u; off > 0u; off >>= 1) {
            const float ov = simd_shuffle_xor(bv, off);
            const int oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }

        threadgroup float* tg_v = reinterpret_cast<threadgroup float*>(smem);
        threadgroup int* tg_i = reinterpret_cast<threadgroup int*>(smem + 8u * 4u);
        if (lane == 0u) {
            tg_v[sg] = bv;
            tg_i[sg] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float gmx = tg_v[0];
            int gid = tg_i[0];
#pragma clang loop unroll(full)
            for (uint s = 1u; s < 8u; ++s) {
                const float ov = tg_v[s];
                const int oi = tg_i[s];
                if (ov > gmx || (ov == gmx && oi < gid)) {
                    gmx = ov;
                    gid = oi;
                }
            }
            Store::store_shard(b, m, shard, shards, gmx, gid);
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_NAX_INT8_LM_HEAD_ARGMAX_CORE_QKH_HPP
