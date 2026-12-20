// SPDX-License-Identifier: Apache-2.0
// Portable C++14 swappable in-TGP OCP MXFP4 -> INT8 (FG = 32) weight loader and FTZ-safe
// inline E8M0 scale fold hook for quickgroup-nax-int8.
// Reads the exact 17-byte OCP MXFP4 block layout (16B packed E2M1 nibbles [0..15], low nibble
// first + 1B E8M0 exponent at [16]) shared with quickformats and quickgroup-nax-bf16. Maps E2M1
// values x 2 losslessly into exact int8_t {-12..12} threadgroup tiles and folds 0.5 * 2^(e8m0 - 127)
// into KFold without subnormal flush-to-zero loss for e8m0 in {0, 1}.
// Requires `qs_kernel.h` to be concatenated/included before this unit.

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

namespace qs_hooks {

/// Swappable in-TGP weight loader for 17-byte OCP MXFP4 blocks (`[N, K/32] * 17` bytes:
/// bytes 0..15 = 32 E2M1 nibbles, low nibble first; byte 16 = E8M0 exponent).
/// Maps each nibble to exact `2 * E2M1` in `int8_t` via `qs_mxfp4_e2m1_x2_i8[16]` directly into
/// padded double-buffered threadgroup memory, paired with `Mxfp4Int8InlineScaleFold`.
struct Mxfp4Int8TgpWeightLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = false;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR bool has_inline_w_scales = true;
    QS_STATIC_CONSTEXPR qs_u32 k_quantum = 32u;
    QS_STATIC_CONSTEXPR qs_u32 tgp_bk = 32u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 blk = ctx.k_idx >> 5u;
        const qs_u32 elem = ctx.k_idx & 31u;
        const qs_u8 packed = ctx.qs__op_w_packed[ctx.col_idx + blk * 17u + (elem >> 1u)];
        const qs_u32 nib = ((elem & 1u) != 0u) ? ((qs_u32)packed >> 4u) : ((qs_u32)packed & 0xFu);
        return qs_mxfp4_e2m1_x2_i8[nib];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <qs_u32 BN, qs_u32 BK, qs_u32 BK_PAD, qs_u32 NT, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void stage_tgp(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        threadgroup int8_t* w_tg,
        int tid,
        int n0,
        size_t k_offset,
        int N,
        int K
    ) {
        (void)p;
        constexpr qs_u32 CHUNKS_PER_ROW = BK / 16u;
        constexpr qs_u32 TOTAL_CHUNKS = BN * CHUNKS_PER_ROW;
        const size_t nb_total = (size_t)K >> 5u;
        const size_t k_blk = k_offset >> 5u;
        const size_t k_in_blk_bytes = (k_offset & 31ul) >> 1u;
        const device qs_u8* base_u8 = reinterpret_cast<const device qs_u8*>(b.qs__op_w_packed);

        for (qs_u32 c = (qs_u32)tid; c < TOTAL_CHUNKS; c += NT) {
            const qs_u32 row = c / CHUNKS_PER_ROW;
            const qs_u32 k_ch = c % CHUNKS_PER_ROW;
            const int n_global = n0 + (int)row;
            threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(
                w_tg + (size_t)row * (size_t)BK_PAD + (size_t)k_ch * 16u
            );
            if (n_global < N) {
                const size_t blk_idx = (size_t)n_global * nb_total + k_blk;
                const device qs_u8* src = base_u8 + blk_idx * 17ul + k_in_blk_bytes + (size_t)k_ch * 8u;
                const qs_u8 b0 = src[0];
                const qs_u8 b1 = src[1];
                const qs_u8 b2 = src[2];
                const qs_u8 b3 = src[3];
                const qs_u8 b4 = src[4];
                const qs_u8 b5 = src[5];
                const qs_u8 b6 = src[6];
                const qs_u8 b7 = src[7];
                const char4 q0(
                    qs_mxfp4_e2m1_x2_i8[b0 & 0xFu],
                    qs_mxfp4_e2m1_x2_i8[b0 >> 4u],
                    qs_mxfp4_e2m1_x2_i8[b1 & 0xFu],
                    qs_mxfp4_e2m1_x2_i8[b1 >> 4u]
                );
                const char4 q1(
                    qs_mxfp4_e2m1_x2_i8[b2 & 0xFu],
                    qs_mxfp4_e2m1_x2_i8[b2 >> 4u],
                    qs_mxfp4_e2m1_x2_i8[b3 & 0xFu],
                    qs_mxfp4_e2m1_x2_i8[b3 >> 4u]
                );
                const char4 q2(
                    qs_mxfp4_e2m1_x2_i8[b4 & 0xFu],
                    qs_mxfp4_e2m1_x2_i8[b4 >> 4u],
                    qs_mxfp4_e2m1_x2_i8[b5 & 0xFu],
                    qs_mxfp4_e2m1_x2_i8[b5 >> 4u]
                );
                const char4 q3(
                    qs_mxfp4_e2m1_x2_i8[b6 & 0xFu],
                    qs_mxfp4_e2m1_x2_i8[b6 >> 4u],
                    qs_mxfp4_e2m1_x2_i8[b7 & 0xFu],
                    qs_mxfp4_e2m1_x2_i8[b7 >> 4u]
                );
                *dst = uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
            } else {
                *dst = uint4(0u);
            }
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_gemv_16(
        QS_CONST_REF(Bindings) b,
        int n_safe,
        int blk_idx,
        int lk,
        int /*N*/,
        int K
    ) {
        const size_t nb_total = (size_t)K >> 5u;
        const device qs_u8* base_u8 = reinterpret_cast<const device qs_u8*>(b.qs__op_w_packed);
        const size_t blk = (size_t)n_safe * nb_total + (size_t)blk_idx;
        const device qs_u8* src = base_u8 + blk * 17ul + (size_t)lk * 8u;
        const qs_u8 b0 = src[0];
        const qs_u8 b1 = src[1];
        const qs_u8 b2 = src[2];
        const qs_u8 b3 = src[3];
        const qs_u8 b4 = src[4];
        const qs_u8 b5 = src[5];
        const qs_u8 b6 = src[6];
        const qs_u8 b7 = src[7];
        const char4 q0(qs_mxfp4_e2m1_x2_i8[b0 & 0xFu], qs_mxfp4_e2m1_x2_i8[b0 >> 4u], qs_mxfp4_e2m1_x2_i8[b1 & 0xFu], qs_mxfp4_e2m1_x2_i8[b1 >> 4u]);
        const char4 q1(qs_mxfp4_e2m1_x2_i8[b2 & 0xFu], qs_mxfp4_e2m1_x2_i8[b2 >> 4u], qs_mxfp4_e2m1_x2_i8[b3 & 0xFu], qs_mxfp4_e2m1_x2_i8[b3 >> 4u]);
        const char4 q2(qs_mxfp4_e2m1_x2_i8[b4 & 0xFu], qs_mxfp4_e2m1_x2_i8[b4 >> 4u], qs_mxfp4_e2m1_x2_i8[b5 & 0xFu], qs_mxfp4_e2m1_x2_i8[b5 >> 4u]);
        const char4 q3(qs_mxfp4_e2m1_x2_i8[b6 & 0xFu], qs_mxfp4_e2m1_x2_i8[b6 >> 4u], qs_mxfp4_e2m1_x2_i8[b7 & 0xFu], qs_mxfp4_e2m1_x2_i8[b7 >> 4u]);
        return uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_gemv_scale(
        QS_CONST_REF(Bindings) b,
        int n_safe,
        int blk_idx,
        int /*N*/,
        int nb
    ) {
        const device qs_u8* base_u8 = reinterpret_cast<const device qs_u8*>(b.qs__op_w_packed);
        const size_t blk = (size_t)n_safe * (size_t)nb + (size_t)blk_idx;
        const qs_u8 e8m0 = base_u8[blk * 17ul + 16ul];
        if (e8m0 == 255u) return as_type<float>(0x7fc00000u);
        if (e8m0 == 0u) return -1.0f;
        if (e8m0 == 1u) return -2.0f;
        return as_type<float>(((uint)(e8m0 - 1u)) << 23u);
    }
#endif
};

/// Companion K-block scale fold for `Mxfp4Int8TgpWeightLoader`: stages row-major per-32-element
/// activation scales `x_scale [M, K/32]` and extracts inline E8M0 weight scale bytes from byte 16
/// of each 17-byte OCP MXFP4 block in `w_packed [(n * (K/32) + g) * 17 + 16]`.
/// Encodes `0.5 * 2^(e8m0 - 127)` for `e8m0 in 2..254` as a normal positive float32; marks
/// `e8m0 == 0` (-1.0f) and `e8m0 == 1` (-2.0f) with negative sentinels (impossible for positive
/// E8M0 scales) so `fold_elem` applies `(c_val * 0.25f) * sxb * 2^-126` / `(c_val * 0.5f) * sxb * 2^-126`
/// using normal float32 arithmetic with zero subnormal flush-to-zero loss; `e8m0 == 255` -> NaN.
struct Mxfp4Int8InlineScaleFold {
    QS_STATIC_CONSTEXPR bool uses_w_scales = true;
    QS_STATIC_CONSTEXPR bool uses_smem = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float c_val, QS_CONST_REF(CtxT) ctx) {
        return qs_fma(c_val, ctx.qs__op_x_scale[ctx.row_idx], 0.0f);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <qs_u32 BM, qs_u32 BN, qs_u32 SG_B, qs_u32 NT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void stage_scales_inline(
        QS_CONST_REF(Bindings) b,
        int M,
        int N,
        size_t nb_total,
        threadgroup float* sx,
        threadgroup float* sw,
        int tid,
        size_t kb0,
        int g0,
        int cnt,
        int m0,
        int n0
    ) {
        const qs_u32 total_m = (qs_u32)cnt * BM;
        for (qs_u32 idx = (qs_u32)tid; idx < total_m; idx += NT) {
            const qs_u32 blk = idx / BM;
            const qs_u32 r = idx % BM;
            const int rr = metal::min(m0 + (int)r, M - 1);
            sx[idx] = b.qs__op_x_scale[(size_t)rr * nb_total + (kb0 + (size_t)(g0 + (int)blk))];
        }
        const device qs_u8* base_u8 = reinterpret_cast<const device qs_u8*>(b.qs__op_w_packed);
        const qs_u32 total_n = (qs_u32)cnt * BN;
        for (qs_u32 idx = (qs_u32)tid; idx < total_n; idx += NT) {
            const qs_u32 blk = idx / BN;
            const qs_u32 col = idx % BN;
            const int cc = metal::min(n0 + (int)col, N - 1);
            const size_t blk_idx = (size_t)cc * nb_total + (kb0 + (size_t)(g0 + (int)blk));
            const qs_u8 e8m0 = base_u8[blk_idx * 17ul + 16ul];
            if (e8m0 == 255u) {
                sw[idx] = as_type<float>(0x7fc00000u);
            } else if (e8m0 == 0u) {
                sw[idx] = -1.0f;
            } else if (e8m0 == 1u) {
                sw[idx] = -2.0f;
            } else {
                sw[idx] = as_type<float>(((uint)(e8m0 - 1u)) << 23u);
            }
        }
    }

    template <qs_u32 BM, qs_u32 BN, qs_u32 SG_B, qs_u32 NT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void stage_scales(
        QS_CONST_REF(Bindings), int, int, threadgroup float*, threadgroup float*, int, size_t, int, int, int, int
    ) {}

    template <qs_u32 BM, qs_u32 BN, qs_u32 SG_B, qs_u32 NT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void stage_moe_scales(
        QS_CONST_REF(Bindings) b,
        int num_tokens,
        int N,
        size_t nb_total,
        int expert,
        int row_start,
        int m_tile_off,
        int tile_m_len,
        int n0_local,
        threadgroup float* sx,
        threadgroup float* sw,
        int tid,
        int g0,
        int cnt
    ) {
        (void)num_tokens;
        const qs_u32 total_m = (qs_u32)cnt * BM;
        for (qs_u32 idx = (qs_u32)tid; idx < total_m; idx += NT) {
            const qs_u32 blk = idx / BM;
            const qs_u32 r = idx % BM;
            const int r_safe = ((int)r < tile_m_len) ? (int)r : (tile_m_len - 1);
            const qs_u32 src_tok = b.qs__op_token_indices[row_start + m_tile_off + r_safe];
            sx[idx] = b.qs__op_x_scale[(size_t)src_tok * nb_total + (size_t)(g0 + (int)blk)];
        }
        const device qs_u8* base_u8 = reinterpret_cast<const device qs_u8*>(b.qs__op_w_packed);
        const int expert_n_base = expert * N;
        const qs_u32 total_n = (qs_u32)cnt * BN;
        for (qs_u32 idx = (qs_u32)tid; idx < total_n; idx += NT) {
            const qs_u32 blk = idx / BN;
            const qs_u32 col = idx % BN;
            const int cc = metal::min(n0_local + (int)col, N - 1);
            const size_t blk_idx = (size_t)(expert_n_base + cc) * nb_total + (size_t)(g0 + (int)blk);
            const qs_u8 e8m0 = base_u8[blk_idx * 17ul + 16ul];
            if (e8m0 == 255u) {
                sw[idx] = as_type<float>(0x7fc00000u);
            } else if (e8m0 == 0u) {
                sw[idx] = -1.0f;
            } else if (e8m0 == 1u) {
                sw[idx] = -2.0f;
            } else {
                sw[idx] = as_type<float>(((uint)(e8m0 - 1u)) << 23u);
            }
        }
    }

    static QS_DEVICE QS_FORCEINLINE float fold_gemv(float acc, float d, float w_s) {
        if (w_s < 0.0f) {
            const float half_shift = (w_s == -1.0f) ? 0.25f : 0.5f;
            const float min_normal = as_type<float>(0x00800000u);
            return metal::fma(d * half_shift, min_normal, acc);
        }
        return metal::fma(d, w_s, acc);
    }

    static QS_DEVICE QS_FORCEINLINE float fold_elem(
        float acc,
        float c_val,
        const threadgroup float* sxb,
        const threadgroup float* swb,
        int r,
        int n
    ) {
        const float w_s = swb[n];
        if (w_s < 0.0f) {
            const float half_shift = (w_s == -1.0f) ? 0.25f : 0.5f;
            const float min_normal = as_type<float>(0x00800000u);
            return metal::fma((c_val * half_shift) * sxb[r], min_normal, acc);
        }
        return metal::fma(c_val, sxb[r] * w_s, acc);
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE float load_scale_prod(
        QS_CONST_REF(Bindings), QS_PARAM_REF(Params), int, int, size_t, size_t
    ) {
        return 0.0f;
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE float fold_direct(
        float acc, float, QS_CONST_REF(Bindings), QS_PARAM_REF(Params), int, int, size_t, size_t
    ) {
        return acc;
    }
#endif
};

/// Zero-buffer FTZ-safe K-fold hook for `NaxInt8GemvCore` with `Mxfp4Int8TgpWeightLoader`.
struct Mxfp4GemvScaleFold {
    QS_STATIC_CONSTEXPR bool uses_w_scales = true;
    QS_STATIC_CONSTEXPR bool uses_smem = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float c_val, QS_CONST_REF(CtxT)) {
        return c_val;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE float fold_gemv(float acc, float d, float w_s) {
        if (w_s < 0.0f) {
            const float half_shift = (w_s == -1.0f) ? 0.25f : 0.5f;
            const float min_normal = as_type<float>(0x00800000u);
            return metal::fma(d * half_shift, min_normal, acc);
        }
        return metal::fma(d, w_s, acc);
    }
#endif
};

} // namespace qs_hooks
