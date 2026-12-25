// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 MoE Pre-Gathered Activation Gather Core (`MoeGatherXCore`, `L368`).
//
// Exact 0-ULP port of `src/w8a8/hint8_moe_fused.metal` (`FUSED_MOE_MODE == 19`,
// `hint8_moe_gather_x`, `K=2048, KG=8`):
//   - Copies `XQ_S[row, :] = XQ[RMAP[row], :]` via 4x unrolled `uint4` transfers (8 SGs = 8 rows/TG).
//   - Copies `XS_S[g, row] = XS[g, RMAP[row]]` across all `KG` scale blocks.
//
// Grid: `(ceil(total_pairs / 8), 1, 1)` threadgroups, Threadgroup: `(256, 1, 1)`.
// SMEM: `32 B` (`uint s_src[8]`), zero stack allocas, `.mlx_safe`.

#ifndef QS_MOE_GATHER_X_CORE_QKH_HPP
#define QS_MOE_GATHER_X_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

namespace qs_hooks {

struct MoeGatherXI8Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_xq[(size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint load_rmap(QS_CONST_REF(Bindings) b, uint row) {
        return reinterpret_cast<const device uint*>(b.qs__op_rmap)[row];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device uint4* xq_row_u4(
        QS_CONST_REF(Bindings) b, uint src_row, uint k_dim
    ) {
        return reinterpret_cast<const device uint4*>(
            reinterpret_cast<const device int8_t*>(b.qs__op_xq) + size_t(src_row) * size_t(k_dim));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_xs(
        QS_CONST_REF(Bindings) b, uint g, uint m_rows, uint src_row
    ) {
        return reinterpret_cast<const device float*>(b.qs__op_xs)[size_t(g) * size_t(m_rows) + size_t(src_row)];
    }
#endif
};

struct MoeGatherXI8Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(qs_i8 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_xq_s[(size_t)ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device uint4* xq_s_row_u4(
        QS_CONST_REF(Bindings) b, uint row, uint k_dim
    ) {
        return reinterpret_cast<device uint4*>(
            reinterpret_cast<device int8_t*>(b.qs__op_xq_s) + size_t(row) * size_t(k_dim));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_xs_s(
        QS_CONST_REF(Bindings) b, uint g, uint total_pairs, uint row, float val
    ) {
        reinterpret_cast<device float*>(b.qs__op_xs_s)[size_t(g) * size_t(total_pairs) + size_t(row)] = val;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct MoeGatherXCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 32u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t LoaderT;
        typedef typename Binding::store_t StoreT;

        const uint sg = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint row_base = QS_BLOCK_IDX_X() * 8u;
        const uint row = row_base + sg;
        const uint total_pairs = p.qs__op_total_pairs;
        if (row_base >= total_pairs) return;

        threadgroup uint* s_src = reinterpret_cast<threadgroup uint*>(smem_raw);
        if (lane == 0u) {
            s_src[sg] = (row < total_pairs) ? LoaderT::load_rmap(b, row) : 0u;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const uint k_dim = p.qs__op_k_dim;
        if (row < total_pairs) {
            const uint src_row = s_src[sg];
            const device uint4* src = LoaderT::xq_row_u4(b, src_row, k_dim);
            device uint4* dst = StoreT::xq_s_row_u4(b, row, k_dim);
            const uint k4 = k_dim >> 4;
            uint i = lane;
            for (; i + 96u < k4; i += 128u) {
                const uint4 v0 = src[i];
                const uint4 v1 = src[i + 32u];
                const uint4 v2 = src[i + 64u];
                const uint4 v3 = src[i + 96u];
                dst[i] = v0;
                dst[i + 32u] = v1;
                dst[i + 64u] = v2;
                dst[i + 96u] = v3;
            }
            for (; i < k4; i += 32u) {
                dst[i] = src[i];
            }
        }
        const uint tid = sg * 32u + lane;
        const uint kg = p.qs__op_kg;
        const uint m_rows = p.qs__op_m_rows;
        for (uint idx = tid; idx < 8u * kg; idx += 256u) {
            const uint r_l = idx & 7u;
            const uint g = idx >> 3u;
            const uint r_g = row_base + r_l;
            if (r_g < total_pairs) {
                StoreT::store_xs_s(b, g, total_pairs, r_g, LoaderT::load_xs(b, g, m_rows, s_src[r_l]));
            }
        }
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // QS_MOE_GATHER_X_CORE_QKH_HPP
