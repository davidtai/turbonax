// SPDX-License-Identifier: Apache-2.0
// Composable Flat 1D Vectorized MLX Affine Dequantization Core (`MlxAffineDequantCore`).
//
// Dequantizes a row-contiguous quantized weight matrix `w_q[N, K * BITS / 32]` (+ BF16
// `w_scales[N, K / GROUP_SIZE]`, `w_biases[N, K / GROUP_SIZE]`) into a transient BF16 matrix
// `out[N, K]` using 128-bit coalesced `uint4` loads and stores (`16` elements/thread) and
// Apple MLX's exact `bfloat` `scale * d + bias` arithmetic (0-ULP bit-exact with
// `affine_dequantize` under `.mlx_safe`).
//
// Grid: `(ceil(total_packs16 / 256), 1, 1)`, Threadgroup: `(256, 1, 1)` (8 simdgroups, 0 B SMEM).

#ifndef QS_NAX_BF16_AFFINE_DEQUANT_CORE_QKH_HPP
#define QS_NAX_BF16_AFFINE_DEQUANT_CORE_QKH_HPP

#include "nax_bf16_mlx_affine_loaders.qkh.hpp"

namespace qs_hooks {

/// BF16 dequantized matrix store (`out: [N, K] bf16`).
struct MlxAffineDequantStoreBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_out[ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

struct MlxAffineDequantCore {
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
        typedef typename Binding::in_t WL;
        QS_STATIC_ASSERT(WL::bits == 8u, "MlxAffineDequantCore currently requires 8-bit affine weights");
        QS_STATIC_ASSERT((WL::group_size % 16u) == 0u, "MlxAffineDequantCore requires group_size % 16 == 0");

        constexpr qs_u32 PACKS_PER_GROUP = WL::group_size / 16u;

        const qs_u32 tid = QS_HW_WARP_ID() * 32u + QS_HW_LANE_ID();
        const qs_u32 pack_idx = QS_BLOCK_IDX_X() * 256u + tid;
        if (pack_idx >= p.qs__op_total_packs16) return;

        const size_t p_idx = static_cast<size_t>(pack_idx);
        const size_t g_idx = p_idx / static_cast<size_t>(PACKS_PER_GROUP);

        const device uint4* w_u4 = reinterpret_cast<const device uint4*>(b.qs__op_w_q) + p_idx;
        const bfloat scale = reinterpret_cast<const device bfloat*>(b.qs__op_w_scales)[g_idx];
        const bfloat bias = reinterpret_cast<const device bfloat*>(b.qs__op_w_biases)[g_idx];
        device uint4* out_u4 = reinterpret_cast<device uint4*>(b.qs__op_out) + (p_idx * 2u);

        WL::dequant_pack16(w_u4, scale, bias, out_u4);
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_NAX_BF16_AFFINE_DEQUANT_CORE_QKH_HPP
