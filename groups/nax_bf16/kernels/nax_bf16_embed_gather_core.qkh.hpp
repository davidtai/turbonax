// SPDX-License-Identifier: Apache-2.0
// Composable Row-Selective MLX Affine Embedding Gather Core (`MlxAffineEmbedGatherCore`).
//
// Reads ONLY the `M` requested token rows `tokens[0..M-1]` from a quantized embedding table
// (`w_q: [V, K * BITS / 32] uint32`, `w_scales: [V, K / GROUP_SIZE] bf16`,
// `w_biases: [V, K / GROUP_SIZE] bf16`) and dequantizes directly into `out: [M, K] bf16`
// via the single-owner `MlxAffineLoaderImpl<BITS, GROUP_SIZE>::dequant_embed_pack`.
//
// Matches Apple MLX `affine_dequantize` + row gather 0-ULP bit-for-bit in `.mlx_safe` order
// while avoiding full-table (`V = 248,320`) dequantization.
//
// Grid: `(ceil(packs_per_row / 128), M, 1)`, Threadgroup: `(128, 1, 1)` (4 simdgroups, 0 B SMEM).

#ifndef QS_NAX_BF16_EMBED_GATHER_CORE_QKH_HPP
#define QS_NAX_BF16_EMBED_GATHER_CORE_QKH_HPP

#include "nax_bf16_mlx_affine_loaders.qkh.hpp"

namespace qs_hooks {

/// Token-index source loader (`tokens: [M] uint32`).
struct MlxAffineEmbedTokLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_tokens[ctx.row_idx];
    }
};

/// BF16 embedding row store (`out: [M, K] bf16`).
struct MlxAffineEmbedStoreBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_out[ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

template <typename InT>
struct qs_embed_unwrap_weight {
    typedef InT weight_t;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_embed_unwrap_weight<::QsChain<Pro, Mid, Epi>> {
    typedef Epi weight_t;
};

struct MlxAffineEmbedGatherCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 0u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename qs_embed_unwrap_weight<typename Binding::in_t>::weight_t WL;

        constexpr qs_u32 PACK_FACTOR = WL::pack_factor_32;
        constexpr qs_u32 BYTES_PER_PACK = WL::bytes_per_pack_32;
        constexpr qs_u32 GROUP_SIZE = WL::group_size;

        const qs_u32 row_m = QS_BLOCK_IDX_Y();
        if (row_m >= p.qs__op_m_dim) return;

        const qs_u32 k_dim = p.qs__op_k_dim;
        const qs_u32 packs_per_row = k_dim / PACK_FACTOR;
        const qs_u32 tid = QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID();
        const qs_u32 pack_idx = QS_BLOCK_IDX_X() * 128u + tid;
        if (pack_idx >= packs_per_row) return;

        const qs_u32 tok_raw = b.qs__op_tokens[row_m];
        const qs_u32 vocab = p.qs__op_vocab_dim;
        // Out-of-range token ids fail-safe to zero output (never OOB device read).
        const qs_u32 col0 = pack_idx * PACK_FACTOR;
        device bfloat* out_p = reinterpret_cast<device bfloat*>(b.qs__op_out) +
            static_cast<size_t>(row_m) * static_cast<size_t>(k_dim) + static_cast<size_t>(col0);
        if (tok_raw >= vocab) {
            #pragma clang loop unroll(full)
            for (qs_u32 i = 0u; i < PACK_FACTOR; ++i) {
                out_p[i] = bfloat(0.0f);
            }
            return;
        }

        const qs_u32 row_bytes = packs_per_row * BYTES_PER_PACK;
        const qs_u32 row_groups = k_dim / GROUP_SIZE;
        const qs_u32 g_idx = col0 / GROUP_SIZE;

        const device uint8_t* w_byte = reinterpret_cast<const device uint8_t*>(b.qs__op_w_q) +
            static_cast<size_t>(tok_raw) * static_cast<size_t>(row_bytes) +
            static_cast<size_t>(pack_idx) * static_cast<size_t>(BYTES_PER_PACK);
        const size_t sb_idx = static_cast<size_t>(tok_raw) * static_cast<size_t>(row_groups) + static_cast<size_t>(g_idx);
        const bfloat scale = reinterpret_cast<const device bfloat*>(b.qs__op_w_scales)[sb_idx];
        const bfloat bias = reinterpret_cast<const device bfloat*>(b.qs__op_w_biases)[sb_idx];

        WL::dequant_embed_pack(w_byte, scale, bias, out_p);
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_NAX_BF16_EMBED_GATHER_CORE_QKH_HPP
