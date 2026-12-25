// SPDX-License-Identifier: Apache-2.0
// Portable C++14 swappable in-TGP HINT4L_G16 and HINT8_H256 weight loaders and inline scale
// fold hook for quickgroup-nax-int8.
// Decodes packed weights directly into padded double-buffered threadgroup int8_t tiles inside
// the NAX MatmulCore K-loop with zero separate DRAM unpack pass.
// Requires `qs_kernel.h` to be concatenated/included before this unit.

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

namespace qs_hooks {

/// Swappable in-TGP weight loader for HINT4L_G16 packed weights (`w_packed [N, K/2]` u8 nibbles
/// + `mscales [N, K/256]` u64 packed 4-bit moduli). Unpacks directly into padded threadgroup
/// `int8_t` tiles via single-owner `qs_hint4_lut_g16[256]`, feeding `B256fScaleFold` and
/// `NaxStoreBf16` with zero extra k_fold or epilogue hooks.
struct Hint4lG16TgpWeightLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = false;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR bool has_inline_w_scales = false;
    QS_STATIC_CONSTEXPR qs_u32 k_quantum = 256u;
    QS_STATIC_CONSTEXPR qs_u32 tgp_bk = 32u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 byte_idx = ctx.k_idx >> 1u;
        const qs_u8 packed = ctx.qs__op_w_packed[byte_idx];
        const qs_u32 nib = ((ctx.k_idx & 1u) != 0u) ? ((qs_u32)packed >> 4u) : ((qs_u32)packed & 0xFu);
        const qs_u64 m64 = ctx.qs__op_mscales[ctx.col_idx];
        const qs_u32 m4 = (qs_u32)((m64 >> (((ctx.k_idx >> 4u) & 15u) << 2u)) & 0xFull);
        return qs_hint4_lut_g16[(m4 << 4u) | nib];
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
        const size_t k_chunks_per_row = (size_t)K >> 4u;
        const size_t nb_total = (size_t)K >> 8u;
        const size_t k_blk = k_offset >> 8u;
        const size_t k_grp_base = (k_offset >> 4u) & 15ul;
        const device uint2* w_ptr = reinterpret_cast<const device uint2*>(b.qs__op_w_packed);
        const device qs_u64* ms_ptr = b.qs__op_mscales;

        for (qs_u32 c = (qs_u32)tid; c < TOTAL_CHUNKS; c += NT) {
            const qs_u32 row = c / CHUNKS_PER_ROW;
            const qs_u32 k_ch = c % CHUNKS_PER_ROW;
            const int n_global = n0 + (int)row;
            threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(
                w_tg + (size_t)row * (size_t)BK_PAD + (size_t)k_ch * 16u
            );
            if (n_global < N) {
                const size_t k_abs_chunk = (k_offset >> 4u) + (size_t)k_ch;
                const uint2 pw = w_ptr[(size_t)n_global * k_chunks_per_row + k_abs_chunk];
                const qs_u64 m64 = ms_ptr[(size_t)n_global * nb_total + k_blk];
                const size_t grp = k_grp_base + (size_t)k_ch;
                const qs_u32 m4 = (qs_u32)((m64 >> (grp << 2u)) & 0xFull);
                constant const int8_t* lut = qs_hint4_lut_g16 + (m4 << 4u);
                const uint a = pw.x;
                const uint d = pw.y;
                const char4 q0(
                    lut[a & 0xFu],
                    lut[(a >> 4u) & 0xFu],
                    lut[(a >> 8u) & 0xFu],
                    lut[(a >> 12u) & 0xFu]
                );
                const char4 q1(
                    lut[(a >> 16u) & 0xFu],
                    lut[(a >> 20u) & 0xFu],
                    lut[(a >> 24u) & 0xFu],
                    lut[a >> 28u]
                );
                const char4 q2(
                    lut[d & 0xFu],
                    lut[(d >> 4u) & 0xFu],
                    lut[(d >> 8u) & 0xFu],
                    lut[(d >> 12u) & 0xFu]
                );
                const char4 q3(
                    lut[(d >> 16u) & 0xFu],
                    lut[(d >> 20u) & 0xFu],
                    lut[(d >> 24u) & 0xFu],
                    lut[d >> 28u]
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
        const size_t k_chunks_per_row = (size_t)K >> 4u;
        const size_t nb_total = (size_t)K >> 8u;
        const device uint2* w_ptr = reinterpret_cast<const device uint2*>(b.qs__op_w_packed);
        const uint2 pw = w_ptr[(size_t)n_safe * k_chunks_per_row + (size_t)blk_idx * 16u + (size_t)lk];
        const qs_u64 m64 = b.qs__op_mscales[(size_t)n_safe * nb_total + (size_t)blk_idx];
        const qs_u32 m4 = (qs_u32)((m64 >> ((qs_u32)lk << 2u)) & 0xFull);
        constant const int8_t* lut = qs_hint4_lut_g16 + (m4 << 4u);
        const uint a = pw.x;
        const uint d = pw.y;
        const char4 q0(lut[a & 0xFu], lut[(a >> 4u) & 0xFu], lut[(a >> 8u) & 0xFu], lut[(a >> 12u) & 0xFu]);
        const char4 q1(lut[(a >> 16u) & 0xFu], lut[(a >> 20u) & 0xFu], lut[(a >> 24u) & 0xFu], lut[a >> 28u]);
        const char4 q2(lut[d & 0xFu], lut[(d >> 4u) & 0xFu], lut[(d >> 8u) & 0xFu], lut[(d >> 12u) & 0xFu]);
        const char4 q3(lut[(d >> 16u) & 0xFu], lut[(d >> 20u) & 0xFu], lut[(d >> 24u) & 0xFu], lut[d >> 28u]);
        return uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_gemv_16(
        QS_CONST_REF(Bindings) b,
        int n_safe,
        int k_off,
        int K
    ) {
        return load_gemv_16(b, n_safe, k_off >> 8, (k_off >> 4) & 15, 0, K);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_gemv_scale(
        QS_CONST_REF(Bindings) b,
        int n_safe,
        int blk_idx,
        int N,
        int /*nb*/
    ) {
        return b.qs__op_w_s[(size_t)blk_idx * (size_t)N + (size_t)n_safe];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_gemv_scale(
        QS_CONST_REF(Bindings) b,
        int n_safe,
        int blk_idx,
        int N
    ) {
        return load_gemv_scale(b, n_safe, blk_idx, N, 0);
    }
#endif
};

/// Swappable in-TGP weight loader for HINT4M_G32 packed weights (`w_packed [N, K/2]` u8 nibbles
/// + `mscales [N, K/256]` u32 packed 8 x 4-bit moduli, one per 32-element group). Unpacks
/// directly into padded threadgroup `int8_t` tiles via single-owner `qs_hint4_lut_g32[256]`,
/// feeding `B256fScaleFold` and `NaxStoreBf16` with zero extra k_fold or epilogue hooks.
struct Hint4mG32TgpWeightLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = false;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR bool has_inline_w_scales = false;
    QS_STATIC_CONSTEXPR qs_u32 k_quantum = 256u;
    QS_STATIC_CONSTEXPR qs_u32 tgp_bk = 32u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 byte_idx = ctx.k_idx >> 1u;
        const qs_u8 packed = ctx.qs__op_w_packed[byte_idx];
        const qs_u32 nib = ((ctx.k_idx & 1u) != 0u) ? ((qs_u32)packed >> 4u) : ((qs_u32)packed & 0xFu);
        const qs_u32 m32 = ctx.qs__op_mscales[ctx.col_idx];
        const qs_u32 m4 = (m32 >> (((ctx.k_idx >> 5u) & 7u) << 2u)) & 0xFu;
        return qs_hint4_lut_g32[(m4 << 4u) | nib];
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
        const size_t k_chunks_per_row = (size_t)K >> 4u;
        const size_t nb_total = (size_t)K >> 8u;
        const size_t k_blk = k_offset >> 8u;
        const size_t k_grp32 = (k_offset >> 5u) & 7ul;
        const device uint2* w_ptr = reinterpret_cast<const device uint2*>(b.qs__op_w_packed);
        const device qs_u32* ms_ptr = b.qs__op_mscales;

        for (qs_u32 c = (qs_u32)tid; c < TOTAL_CHUNKS; c += NT) {
            const qs_u32 row = c / CHUNKS_PER_ROW;
            const qs_u32 k_ch = c % CHUNKS_PER_ROW;
            const int n_global = n0 + (int)row;
            threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(
                w_tg + (size_t)row * (size_t)BK_PAD + (size_t)k_ch * 16u
            );
            if (n_global < N) {
                const size_t k_abs_chunk = (k_offset >> 4u) + (size_t)k_ch;
                const uint2 pw = w_ptr[(size_t)n_global * k_chunks_per_row + k_abs_chunk];
                const qs_u32 m32 = ms_ptr[(size_t)n_global * nb_total + k_blk];
                const qs_u32 m4 = (m32 >> ((qs_u32)(k_grp32 + (k_ch >> 1u)) << 2u)) & 0xFu;
                constant const int8_t* lut = qs_hint4_lut_g32 + (m4 << 4u);
                const uint a = pw.x;
                const uint d = pw.y;
                const char4 q0(
                    lut[a & 0xFu],
                    lut[(a >> 4u) & 0xFu],
                    lut[(a >> 8u) & 0xFu],
                    lut[(a >> 12u) & 0xFu]
                );
                const char4 q1(
                    lut[(a >> 16u) & 0xFu],
                    lut[(a >> 20u) & 0xFu],
                    lut[(a >> 24u) & 0xFu],
                    lut[a >> 28u]
                );
                const char4 q2(
                    lut[d & 0xFu],
                    lut[(d >> 4u) & 0xFu],
                    lut[(d >> 8u) & 0xFu],
                    lut[(d >> 12u) & 0xFu]
                );
                const char4 q3(
                    lut[(d >> 16u) & 0xFu],
                    lut[(d >> 20u) & 0xFu],
                    lut[(d >> 24u) & 0xFu],
                    lut[d >> 28u]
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
        const size_t k_chunks_per_row = (size_t)K >> 4u;
        const size_t nb_total = (size_t)K >> 8u;
        const device uint2* w_ptr = reinterpret_cast<const device uint2*>(b.qs__op_w_packed);
        const uint2 pw = w_ptr[(size_t)n_safe * k_chunks_per_row + (size_t)blk_idx * 16u + (size_t)lk];
        const qs_u32 m32 = b.qs__op_mscales[(size_t)n_safe * nb_total + (size_t)blk_idx];
        const qs_u32 m4 = (m32 >> (((qs_u32)lk >> 1u) << 2u)) & 0xFu;
        constant const int8_t* lut = qs_hint4_lut_g32 + (m4 << 4u);
        const uint a = pw.x;
        const uint d = pw.y;
        const char4 q0(lut[a & 0xFu], lut[(a >> 4u) & 0xFu], lut[(a >> 8u) & 0xFu], lut[(a >> 12u) & 0xFu]);
        const char4 q1(lut[(a >> 16u) & 0xFu], lut[(a >> 20u) & 0xFu], lut[(a >> 24u) & 0xFu], lut[a >> 28u]);
        const char4 q2(lut[d & 0xFu], lut[(d >> 4u) & 0xFu], lut[(d >> 8u) & 0xFu], lut[(d >> 12u) & 0xFu]);
        const char4 q3(lut[(d >> 16u) & 0xFu], lut[(d >> 20u) & 0xFu], lut[(d >> 24u) & 0xFu], lut[d >> 28u]);
        return uint4(as_type<uint>(q0), as_type<uint>(q1), as_type<uint>(q2), as_type<uint>(q3));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_gemv_16(
        QS_CONST_REF(Bindings) b,
        int n_safe,
        int k_off,
        int K
    ) {
        return load_gemv_16(b, n_safe, k_off >> 8, (k_off >> 4) & 15, 0, K);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_gemv_scale(
        QS_CONST_REF(Bindings) b,
        int n_safe,
        int blk_idx,
        int N,
        int /*nb*/
    ) {
        return b.qs__op_w_s[(size_t)blk_idx * (size_t)N + (size_t)n_safe];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_gemv_scale(
        QS_CONST_REF(Bindings) b,
        int n_safe,
        int blk_idx,
        int N
    ) {
        return load_gemv_scale(b, n_safe, blk_idx, N, 0);
    }
#endif
};

/// Swappable in-TGP weight loader for packed HINT8_H256 260-byte blocks (`256B i8 + 4B f32 scale`
/// per `[N, K/256]` block). Stages the 256-byte int8 payloads into padded double-buffered
/// threadgroup memory using 4-byte-aligned loads (safe for 260-byte stride), paired with
/// `Hint8InlineScaleFold` to extract the inline f32 scales from the same packed buffer.
struct Hint8PackedTgpWeightLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = false;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR bool has_inline_w_scales = true;
    QS_STATIC_CONSTEXPR qs_u32 k_quantum = 256u;
    QS_STATIC_CONSTEXPR qs_u32 tgp_bk = 32u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_w_packed[ctx.col_idx + ctx.k_idx];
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
        const size_t nb_total = (size_t)K >> 8u;
        const size_t k_blk = k_offset >> 8u;
        const size_t k_in_blk = k_offset & 255ul;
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
                const size_t src_off = blk_idx * 260ul + k_in_blk + (size_t)k_ch * 16u;
                const device uint* src_u32 = reinterpret_cast<const device uint*>(base_u8 + src_off);
                *dst = uint4(src_u32[0], src_u32[1], src_u32[2], src_u32[3]);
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
        const size_t nb_total = (size_t)K >> 8u;
        const device qs_u8* base_u8 = reinterpret_cast<const device qs_u8*>(b.qs__op_w_packed);
        const size_t blk = (size_t)n_safe * nb_total + (size_t)blk_idx;
        const device uint* src_u32 = reinterpret_cast<const device uint*>(base_u8 + blk * 260ul + (size_t)lk * 16u);
        return uint4(src_u32[0], src_u32[1], src_u32[2], src_u32[3]);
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
        return *reinterpret_cast<const device float*>(base_u8 + blk * 260ul + 256ul);
    }
#endif
};

/// Companion K-block scale fold for `Hint8PackedTgpWeightLoader`: stages activation block scales
/// `x_s [K/256, M]` and extracts inline 4-byte `f32` weight scales at byte offset 256 of each
/// 260-byte HINT8_H256 block in `w_packed [N, K/256]`, then folds with the exact B256F FMA.
struct Hint8InlineScaleFold {
    QS_STATIC_CONSTEXPR bool uses_w_scales = true;
    QS_STATIC_CONSTEXPR bool uses_smem = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float c_val, QS_CONST_REF(CtxT) ctx) {
        return qs_fma(c_val, ctx.qs__op_x_s[ctx.row_idx], 0.0f);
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
            sx[idx] = b.qs__op_x_s[(kb0 + (size_t)(g0 + (int)blk)) * (size_t)M + (size_t)rr];
        }
        const device qs_u8* base_u8 = reinterpret_cast<const device qs_u8*>(b.qs__op_w_packed);
        const qs_u32 total_n = (qs_u32)cnt * BN;
        for (qs_u32 idx = (qs_u32)tid; idx < total_n; idx += NT) {
            const qs_u32 blk = idx / BN;
            const qs_u32 col = idx % BN;
            const int cc = metal::min(n0 + (int)col, N - 1);
            const size_t blk_idx = (size_t)cc * nb_total + (kb0 + (size_t)(g0 + (int)blk));
            sw[idx] = *reinterpret_cast<const device float*>(base_u8 + blk_idx * 260ul + 256ul);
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
        const qs_u32 total_m = (qs_u32)cnt * BM;
        for (qs_u32 idx = (qs_u32)tid; idx < total_m; idx += NT) {
            const qs_u32 blk = idx / BM;
            const qs_u32 r = idx % BM;
            const int r_safe = ((int)r < tile_m_len) ? (int)r : (tile_m_len - 1);
            const qs_u32 src_tok = b.qs__op_token_indices[row_start + m_tile_off + r_safe];
            sx[idx] = b.qs__op_x_s[(size_t)(g0 + (int)blk) * (size_t)num_tokens + (size_t)src_tok];
        }
        const device qs_u8* base_u8 = reinterpret_cast<const device qs_u8*>(b.qs__op_w_packed);
        const int expert_n_base = expert * N;
        const qs_u32 total_n = (qs_u32)cnt * BN;
        for (qs_u32 idx = (qs_u32)tid; idx < total_n; idx += NT) {
            const qs_u32 blk = idx / BN;
            const qs_u32 col = idx % BN;
            const int cc = metal::min(n0_local + (int)col, N - 1);
            const size_t blk_idx = (size_t)(expert_n_base + cc) * nb_total + (size_t)(g0 + (int)blk);
            sw[idx] = *reinterpret_cast<const device float*>(base_u8 + blk_idx * 260ul + 256ul);
        }
    }

    static QS_DEVICE QS_FORCEINLINE float fold_gemv(float acc, float d, float ws) {
        return metal::fma(d, ws, acc);
    }

    static QS_DEVICE QS_FORCEINLINE float fold_elem(
        float acc,
        float c_val,
        const threadgroup float* sxb,
        const threadgroup float* swb,
        int r,
        int n
    ) {
        return metal::fma(c_val, sxb[r] * swb[n], acc);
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

/// Zero-buffer K-fold hook for `NaxInt8GemvCore` with inline-scale weight loaders (`Hint8Packed`).
struct Hint8GemvScaleFold {
    QS_STATIC_CONSTEXPR bool uses_w_scales = true;
    QS_STATIC_CONSTEXPR bool uses_smem = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float c_val, QS_CONST_REF(CtxT)) {
        return c_val;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE float fold_gemv(float acc, float d, float ws) {
        return metal::fma(d, ws, acc);
    }
#endif
};

} // namespace qs_hooks
