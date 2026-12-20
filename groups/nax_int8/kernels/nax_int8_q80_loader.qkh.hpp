// SPDX-License-Identifier: Apache-2.0
// Portable C++14 swappable in-TGP native INT8 GGUF Q8_0 (FG = 32) weight loader for
// quickgroup-nax-int8.
// Stages raw 32-byte int8 payloads from 34-byte Q8_0 blocks (2B LE f16 scale + 32B i8)
// directly into padded double-buffered threadgroup int8_t tiles inside NaxMatmulCore
// with zero dequantization ALU and arbitrary-N zero-padding.
// Requires `qs_kernel.h` to be concatenated/included before this unit.

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

namespace qs_hooks {

/// Swappable in-TGP weight loader for native INT8 GGUF Q8_0 34-byte blocks (`2B LE f16 scale`
/// + `32B int8` per `[N, K/32]` block). Stages the 32 raw `int8_t` bytes directly into padded
/// double-buffered threadgroup memory using 2-byte-aligned loads (safe for 34-byte block stride),
/// paired with `GgufQ80InlineScaleFold` to extract the inline `f16` block scales.
struct GgufQ80Int8TgpWeightLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = false;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;
    QS_STATIC_CONSTEXPR bool has_inline_w_scales = true;
    QS_STATIC_CONSTEXPR qs_u32 k_quantum = 32u;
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
        const size_t nb_total = (size_t)K >> 5u;
        const size_t k_blk = k_offset >> 5u;
        const size_t k_in_blk = k_offset & 31ul;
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
                const size_t src_off = blk_idx * 34ul + 2ul + k_in_blk + (size_t)k_ch * 16u;
                const device qs_u16* src_u16 = reinterpret_cast<const device qs_u16*>(base_u8 + src_off);
                const uint w0 = (uint)src_u16[0] | ((uint)src_u16[1] << 16u);
                const uint w1 = (uint)src_u16[2] | ((uint)src_u16[3] << 16u);
                const uint w2 = (uint)src_u16[4] | ((uint)src_u16[5] << 16u);
                const uint w3 = (uint)src_u16[6] | ((uint)src_u16[7] << 16u);
                *dst = uint4(w0, w1, w2, w3);
            } else {
                *dst = uint4(0u);
            }
        }
    }
#endif
};

} // namespace qs_hooks
