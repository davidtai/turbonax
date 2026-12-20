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

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
/// Loads 8 contiguous packed MXFP4 bytes starting at arbitrary byte offset `off` from an
/// 8-byte-aligned device buffer `base_u8` of length `total_bytes`, using 1 aligned 64-bit load
/// when `(off & 7) == 0` and 2 aligned 64-bit loads + funnel shift otherwise (strictly in-bounds
/// at the final tensor block).
static QS_DEVICE QS_FORCEINLINE ulong qs_mxfp4_load_u64(
    const device qs_u8* base_u8,
    size_t off,
    size_t total_bytes
) {
    const device ulong* base_u64 = reinterpret_cast<const device ulong*>(base_u8);
    const size_t q_idx = off >> 3ul;
    const uint rem = (uint)(off & 7ul);
    const ulong q0 = base_u64[q_idx];
    if (rem == 0u) {
        return q0;
    }
    ulong q1 = 0ul;
    if (((q_idx + 2ul) << 3ul) <= total_bytes) {
        q1 = base_u64[q_idx + 1ul];
    } else {
        const size_t tail_off = (q_idx + 1ul) << 3ul;
        for (uint i = 0u; i < rem; ++i) {
            q1 |= ((ulong)base_u8[tail_off + (size_t)i]) << (i << 3u);
        }
    }
    const uint sh = rem << 3u;
    return (q0 >> sh) | (q1 << (64u - sh));
}

/// Decodes 8 packed MXFP4 bytes (16 low-first E2M1 nibbles) into 16 exact `2 * E2M1` int8 values
/// packed as `uint4` using 8 lookups into the 512B constant-cache `qs_mxfp4_byte_to_i8x2[256]` LUT.
static QS_DEVICE QS_FORCEINLINE uint4 qs_mxfp4_unpack_u64_to_i8x16(ulong packed8) {
    const uint2 u = as_type<uint2>(packed8);
    const uchar4 v0 = as_type<uchar4>(u.x);
    const uchar4 v1 = as_type<uchar4>(u.y);
    const ushort p0 = qs_mxfp4_byte_to_i8x2[v0.x];
    const ushort p1 = qs_mxfp4_byte_to_i8x2[v0.y];
    const ushort p2 = qs_mxfp4_byte_to_i8x2[v0.z];
    const ushort p3 = qs_mxfp4_byte_to_i8x2[v0.w];
    const ushort p4 = qs_mxfp4_byte_to_i8x2[v1.x];
    const ushort p5 = qs_mxfp4_byte_to_i8x2[v1.y];
    const ushort p6 = qs_mxfp4_byte_to_i8x2[v1.z];
    const ushort p7 = qs_mxfp4_byte_to_i8x2[v1.w];
    return uint4(
        as_type<uint>(ushort2(p0, p1)),
        as_type<uint>(ushort2(p2, p3)),
        as_type<uint>(ushort2(p4, p5)),
        as_type<uint>(ushort2(p6, p7))
    );
}

/// Branchless FTZ-safe E8M0 scale decoder encoding `4 * (0.5 * 2^(e8m0 - 127)) = 2^(e8m0 - 126)`,
/// paired with `sx = x_scale * 0.25f` (or `d * 0.25f` in GEMV) so `fold_elem` executes a single
/// branchless `fma(c_val * sxb[r], swb[n], acc)` with zero subnormal flush-to-zero loss:
/// - `e8m0 == 0`      -> `2^-126` (normal; `0.25 * 2^-126 = 0.5 * 2^-127`, exact)
/// - `e8m0 == 1`      -> `2^-125` (normal; `0.25 * 2^-125 = 0.5 * 2^-126`, exact)
/// - `e8m0 in 2..253` -> `2^(e8m0 - 126)` (normal, exact)
/// - `e8m0 == 254`    -> `FLT_MAX = (1 - 2^-24) * 2^+128` (finite, 0*FLT_MAX == 0, 0-ULP in BF16)
/// - `e8m0 == 255`    -> `qNaN` (`0x7fc00000u`)
static QS_DEVICE QS_FORCEINLINE float qs_mxfp4_e8m0_to_sw_x4(qs_u8 e8m0) {
    const uint bits = (e8m0 == 255u) ? 0x7fc00000u
                    : (e8m0 == 254u) ? 0x7f7fffffu
                    : (((uint)e8m0 + 1u) << 23u);
    return as_type<float>(bits);
}
#endif

/// Swappable in-TGP weight loader for 17-byte OCP MXFP4 blocks (`[N, K/32] * 17` bytes:
/// bytes 0..15 = 32 E2M1 nibbles, low nibble first; byte 16 = E8M0 exponent).
/// Maps each packed byte to 2 exact `2 * E2M1` values in `int8_t` via `qs_mxfp4_byte_to_i8x2[256]`
/// directly into padded double-buffered threadgroup memory, paired with `Mxfp4Int8InlineScaleFold`.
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
        const size_t total_bytes = (size_t)N * nb_total * 17ul;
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
                const size_t off = blk_idx * 17ul + k_in_blk_bytes + (size_t)k_ch * 8u;
                const ulong packed8 = qs_mxfp4_load_u64(base_u8, off, total_bytes);
                *dst = qs_mxfp4_unpack_u64_to_i8x16(packed8);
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
        int N,
        int K
    ) {
        const size_t nb_total = (size_t)K >> 5u;
        const size_t total_bytes = (size_t)N * nb_total * 17ul;
        const device qs_u8* base_u8 = reinterpret_cast<const device qs_u8*>(b.qs__op_w_packed);
        const size_t blk = (size_t)n_safe * nb_total + (size_t)blk_idx;
        const size_t off = blk * 17ul + (size_t)lk * 8u;
        const ulong packed8 = qs_mxfp4_load_u64(base_u8, off, total_bytes);
        return qs_mxfp4_unpack_u64_to_i8x16(packed8);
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
        return qs_mxfp4_e8m0_to_sw_x4(base_u8[blk * 17ul + 16ul]);
    }
#endif
};

/// Companion K-block scale fold for `Mxfp4Int8TgpWeightLoader`: stages row-major per-32-element
/// activation scales `x_scale [M, K/32]` pre-multiplied by `0.25f` and extracts inline E8M0 weight
/// scale bytes from byte 16 of each 17-byte OCP MXFP4 block as `2^(e8m0 - 126)` (all normal for
/// `e8m0 in 0..253`, finite `FLT_MAX` for `254`, `qNaN` for `255`). This eliminates all branches
/// and sentinels from the 32x-unrolled inner `fold_elem` loop while preserving exact FTZ-safe
/// `0.5 * 2^(e8m0 - 127)` math for `e8m0 in {0, 1}` via `fma(c_val * sxb[r], swb[n], acc)`.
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
        const size_t g_base = kb0 + (size_t)g0;
        const device qs_u8* base_u8 = reinterpret_cast<const device qs_u8*>(b.qs__op_w_packed);

        if (cnt == (int)SG_B) {
            if constexpr (SG_B == 4u) {
                constexpr qs_u32 PAIRS_M = BM * 2u;
                for (qs_u32 idx = (qs_u32)tid; idx < PAIRS_M; idx += NT) {
                    const qs_u32 r = idx >> 1u;
                    const qs_u32 blk0 = (idx & 1u) << 1u;
                    const int rr = metal::min(m0 + (int)r, M - 1);
                    const size_t x_off = (size_t)rr * nb_total + g_base + (size_t)blk0;
                    float2 v;
                    if ((x_off & 1ul) == 0ul) {
                        v = (*reinterpret_cast<const device float2*>(b.qs__op_x_scale + x_off)) * 0.25f;
                    } else {
                        v = float2(b.qs__op_x_scale[x_off], b.qs__op_x_scale[x_off + 1ul]) * 0.25f;
                    }
                    sx[(size_t)blk0 * (size_t)BM + (size_t)r] = v.x;
                    sx[(size_t)(blk0 + 1u) * (size_t)BM + (size_t)r] = v.y;
                }
            } else {
                constexpr qs_u32 TOTAL_M = SG_B * BM;
                for (qs_u32 idx = (qs_u32)tid; idx < TOTAL_M; idx += NT) {
                    const qs_u32 r = idx / SG_B;
                    const qs_u32 blk = idx % SG_B;
                    const int rr = metal::min(m0 + (int)r, M - 1);
                    sx[(size_t)blk * (size_t)BM + (size_t)r] =
                        b.qs__op_x_scale[(size_t)rr * nb_total + g_base + (size_t)blk] * 0.25f;
                }
            }

            constexpr qs_u32 TOTAL_N = SG_B * BN;
            for (qs_u32 idx = (qs_u32)tid; idx < TOTAL_N; idx += NT) {
                const qs_u32 col = idx / SG_B;
                const qs_u32 blk = idx % SG_B;
                const int cc = metal::min(n0 + (int)col, N - 1);
                const size_t blk_idx = (size_t)cc * nb_total + g_base + (size_t)blk;
                sw[(size_t)blk * (size_t)BN + (size_t)col] =
                    qs_mxfp4_e8m0_to_sw_x4(base_u8[blk_idx * 17ul + 16ul]);
            }
        } else {
            const qs_u32 total_m = (qs_u32)cnt * BM;
            for (qs_u32 idx = (qs_u32)tid; idx < total_m; idx += NT) {
                const qs_u32 blk = idx / BM;
                const qs_u32 r = idx % BM;
                const int rr = metal::min(m0 + (int)r, M - 1);
                sx[idx] = b.qs__op_x_scale[(size_t)rr * nb_total + g_base + (size_t)blk] * 0.25f;
            }
            const qs_u32 total_n = (qs_u32)cnt * BN;
            for (qs_u32 idx = (qs_u32)tid; idx < total_n; idx += NT) {
                const qs_u32 blk = idx / BN;
                const qs_u32 col = idx % BN;
                const int cc = metal::min(n0 + (int)col, N - 1);
                const size_t blk_idx = (size_t)cc * nb_total + g_base + (size_t)blk;
                sw[idx] = qs_mxfp4_e8m0_to_sw_x4(base_u8[blk_idx * 17ul + 16ul]);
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
        const device qs_u8* base_u8 = reinterpret_cast<const device qs_u8*>(b.qs__op_w_packed);
        const int expert_n_base = expert * N;

        if (cnt == (int)SG_B) {
            constexpr qs_u32 TOTAL_M = SG_B * BM;
            for (qs_u32 idx = (qs_u32)tid; idx < TOTAL_M; idx += NT) {
                const qs_u32 r = idx / SG_B;
                const qs_u32 blk = idx % SG_B;
                const int r_safe = ((int)r < tile_m_len) ? (int)r : (tile_m_len - 1);
                const qs_u32 src_tok = b.qs__op_token_indices[row_start + m_tile_off + r_safe];
                sx[(size_t)blk * (size_t)BM + (size_t)r] =
                    b.qs__op_x_scale[(size_t)src_tok * nb_total + (size_t)(g0 + (int)blk)] * 0.25f;
            }
            constexpr qs_u32 TOTAL_N = SG_B * BN;
            for (qs_u32 idx = (qs_u32)tid; idx < TOTAL_N; idx += NT) {
                const qs_u32 col = idx / SG_B;
                const qs_u32 blk = idx % SG_B;
                const int cc = metal::min(n0_local + (int)col, N - 1);
                const size_t blk_idx = (size_t)(expert_n_base + cc) * nb_total + (size_t)(g0 + (int)blk);
                sw[(size_t)blk * (size_t)BN + (size_t)col] =
                    qs_mxfp4_e8m0_to_sw_x4(base_u8[blk_idx * 17ul + 16ul]);
            }
        } else {
            const qs_u32 total_m = (qs_u32)cnt * BM;
            for (qs_u32 idx = (qs_u32)tid; idx < total_m; idx += NT) {
                const qs_u32 blk = idx / BM;
                const qs_u32 r = idx % BM;
                const int r_safe = ((int)r < tile_m_len) ? (int)r : (tile_m_len - 1);
                const qs_u32 src_tok = b.qs__op_token_indices[row_start + m_tile_off + r_safe];
                sx[idx] = b.qs__op_x_scale[(size_t)src_tok * nb_total + (size_t)(g0 + (int)blk)] * 0.25f;
            }
            const qs_u32 total_n = (qs_u32)cnt * BN;
            for (qs_u32 idx = (qs_u32)tid; idx < total_n; idx += NT) {
                const qs_u32 blk = idx / BN;
                const qs_u32 col = idx % BN;
                const int cc = metal::min(n0_local + (int)col, N - 1);
                const size_t blk_idx = (size_t)(expert_n_base + cc) * nb_total + (size_t)(g0 + (int)blk);
                sw[idx] = qs_mxfp4_e8m0_to_sw_x4(base_u8[blk_idx * 17ul + 16ul]);
            }
        }
    }

    static QS_DEVICE QS_FORCEINLINE float fold_gemv(float acc, float d, float w_s) {
        return metal::fma(d * 0.25f, w_s, acc);
    }

    static QS_DEVICE QS_FORCEINLINE float fold_elem(
        float acc,
        float c_val,
        const threadgroup float* sxb,
        const threadgroup float* swb,
        int r,
        int n
    ) {
        return metal::fma(c_val * sxb[r], swb[n], acc);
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
        return metal::fma(d * 0.25f, w_s, acc);
    }
#endif
};

} // namespace qs_hooks
