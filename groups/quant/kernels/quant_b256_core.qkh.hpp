// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 H=256 Block-256 Symmetric Int8 Quantization Cores.
//
// Zero threadgroup memory (`smem_bytes() == 0`), zero barriers, zero stack allocas (8 scalar SSA
// registers `v0..v7`), 16-byte `uint4` loads, 8-byte `uint2` int8 stores, and `precise::divide`
// with exact `FLOOR_S = 1e-20f` (`0x1E3CE508`).
//
// Four specialized scheduling cores sharing the exact same KGDAG loader/FWHT/store hooks:
//   1. `QuantB256R1Core` (`L127` K=2048, `L782` K=1024; `turbonax_quant_bf16`):
//        TG=(256,1,1) (8 SGs), Grid=(M, ceil((K/256)/8), 1), block-major `s [K/256, M]`.
//   2. `QuantB256FastCore` (`L128` K=2048; `turbonax_quant_fast_bf16`):
//        TG=(256,1,1) (8 SGs), Grid=(ceil(M/8), ceil((K/256)/8), 1), RPT=8 with 1-row software
//        prefetch and coalesced 8-lane block-major `s [K/256, M]` store.
//   3. `QuantSmallMB256Core` (`L191`; `tnx_quant_smallm_b256f_bf16`):
//        TG=(32,1,1) (1 SG), Grid=(K/256, M, 1), row-major `s [M, K/256]`.
//   4. `QuantMoeRot256Fast2Core` (`L149` INTER=512; `hint8_moe_rot_quant256_fast2`):
//        TG=(256,1,1) (8 SGs), Grid=(ceil(M/64), K/256, 1), RPS=8 rows/SG with 1-row software
//        prefetch, unscaled FWHT-256 + `0.0625f` fold (`a = simd_max(t) * 0.0625f`,
//        `inv = precise::divide(0.0625f, sv)`), and block-major `s [K/256, M]`.

#ifndef QS_QUANT_B256_CORE_QKH_HPP
#define QS_QUANT_B256_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_cores {

template <typename T>
struct qs_quant_b256_unwrap_in {
    typedef T loader_t;
    typedef ::qs_hooks::QuantFwht256Hook rot_t;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_quant_b256_unwrap_in<::QsChain<Pro, Mid, Epi>> {
    typedef Mid loader_t;
    typedef Epi rot_t;
};

namespace quant_b256_detail {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
static QS_DEVICE QS_FORCEINLINE float max_abs8(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7
) {
    float t = metal::max(metal::abs(v0), metal::abs(v1));
    t = metal::max(t, metal::abs(v2));
    t = metal::max(t, metal::abs(v3));
    t = metal::max(t, metal::abs(v4));
    t = metal::max(t, metal::abs(v5));
    t = metal::max(t, metal::abs(v6));
    t = metal::max(t, metal::abs(v7));
    return t;
}
#endif
} // namespace quant_b256_detail

/// 1-row-per-TG H=256 block-256 symmetric int8 quantizer (`turbonax_quant_bf16`, L127 & L782).
struct QuantB256R1Core {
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
        typedef typename qs_quant_b256_unwrap_in<typename Binding::in_t>::loader_t InT;
        typedef typename qs_quant_b256_unwrap_in<typename Binding::in_t>::rot_t RotT;
        typedef typename Binding::store_t StoreT;

        constexpr float FLOOR_S = 1e-20f;
        const qs_u32 sgi = QS_HW_WARP_ID();
        const qs_u32 lane = QS_HW_LANE_ID();
        const qs_u32 m_rows = p.qs__op_m_rows;
        const qs_u32 k_dim = p.qs__op_k_dim;
        const qs_u32 n_blocks = k_dim >> 8u;
        const qs_u32 m = QS_BLOCK_IDX_X();
        const qs_u32 seg = QS_BLOCK_IDX_Y() * 8u + sgi;
        if (m >= m_rows || seg >= n_blocks) return;

        const size_t row_off = (size_t)m * (size_t)k_dim;
        const size_t col_off = (size_t)(seg * 256u + lane * 8u);

        float v0, v1, v2, v3, v4, v5, v6, v7;
        InT::load8(b, row_off, col_off, v0, v1, v2, v3, v4, v5, v6, v7);
        const uint mask8 = RotT::sign_mask8_for(col_off, k_dim);
        RotT::apply_sign_mask8(mask8, v0, v1, v2, v3, v4, v5, v6, v7);
        RotT::fwht256_scaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);

        const float a = metal::simd_max(quant_b256_detail::max_abs8(v0, v1, v2, v3, v4, v5, v6, v7));
        // QuantB256R1Core symmetric scale
        const float sv = metal::max(metal::precise::divide(a, 127.0f), FLOOR_S);
        const float inv = metal::precise::divide(1.0f, sv);
        StoreT::store_q8(b, row_off, col_off, inv, v0, v1, v2, v3, v4, v5, v6, v7);
        if (lane == 0u) {
            StoreT::store_scale(b, seg, m, m_rows, n_blocks, sv);
        }
#else
        (void)b; (void)p;
#endif
    }
};

/// 8-row-per-TG pipelined H=256 block-256 symmetric int8 quantizer (`turbonax_quant_fast_bf16`, L128).
struct QuantB256FastCore {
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
        typedef typename qs_quant_b256_unwrap_in<typename Binding::in_t>::loader_t InT;
        typedef typename qs_quant_b256_unwrap_in<typename Binding::in_t>::rot_t RotT;
        typedef typename Binding::store_t StoreT;

        constexpr qs_u32 RPT = 8u;
        constexpr float FLOOR_S = 1e-20f;
        const qs_u32 sgi = QS_HW_WARP_ID();
        const qs_u32 lane = QS_HW_LANE_ID();
        const qs_u32 m_rows = p.qs__op_m_rows;
        const qs_u32 k_dim = p.qs__op_k_dim;
        const qs_u32 n_blocks = k_dim >> 8u;
        const qs_u32 seg = QS_BLOCK_IDX_Y() * 8u + sgi;
        const qs_u32 m_base = QS_BLOCK_IDX_X() * RPT;
        if (seg >= n_blocks || m_base >= m_rows) return;

        const size_t col_off = (size_t)(seg * 256u + lane * 8u);
        const uint mask8 = RotT::sign_mask8_for(col_off, k_dim);
        uint4 next_raw = InT::load_raw(b, (size_t)m_base * (size_t)k_dim, col_off);
        float sv_lanes = 0.0f;

        #pragma clang loop unroll(full)
        for (qs_u32 r = 0u; r < RPT; ++r) {
            const qs_u32 m = m_base + r;
            if (m >= m_rows) break;
            const size_t row_off = (size_t)m * (size_t)k_dim;
            const uint4 cur_raw = next_raw;
            if (r + 1u < RPT && m + 1u < m_rows) {
                next_raw = InT::load_raw(b, (size_t)(m + 1u) * (size_t)k_dim, col_off);
            }
            float v0, v1, v2, v3, v4, v5, v6, v7;
            InT::unpack_raw(cur_raw, v0, v1, v2, v3, v4, v5, v6, v7);
            RotT::apply_sign_mask8(mask8, v0, v1, v2, v3, v4, v5, v6, v7);
            RotT::fwht256_scaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);

            const float a = metal::simd_max(quant_b256_detail::max_abs8(v0, v1, v2, v3, v4, v5, v6, v7));
            // QuantB256FastCore symmetric scale
            const float sv = metal::max(metal::precise::divide(a, 127.0f), FLOOR_S);
            const float inv = metal::precise::divide(1.0f, sv);
            StoreT::store_q8(b, row_off, col_off, inv, v0, v1, v2, v3, v4, v5, v6, v7);
            if (lane == r) sv_lanes = sv;
        }
        const qs_u32 n_valid = metal::min(RPT, m_rows - m_base);
        if (lane < n_valid) {
            StoreT::store_scale(b, seg, m_base + lane, m_rows, n_blocks, sv_lanes);
        }
#else
        (void)b; (void)p;
#endif
    }
};

/// 1-SG-per-(block, row) small-M H=256 quantizer with row-major scales (`tnx_quant_smallm_b256f_bf16`, L191).
struct QuantSmallMB256Core {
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
        typedef typename qs_quant_b256_unwrap_in<typename Binding::in_t>::loader_t InT;
        typedef typename qs_quant_b256_unwrap_in<typename Binding::in_t>::rot_t RotT;
        typedef typename Binding::store_t StoreT;

        constexpr float FLOOR_S = 1e-20f;
        const qs_u32 lane = QS_HW_LANE_ID();
        const qs_u32 m_rows = p.qs__op_m_rows;
        const qs_u32 k_dim = p.qs__op_k_dim;
        const qs_u32 n_blocks = k_dim >> 8u;
        const qs_u32 seg = QS_BLOCK_IDX_X();
        const qs_u32 m = QS_BLOCK_IDX_Y();
        if (seg >= n_blocks || m >= m_rows) return;

        const size_t row_off = (size_t)m * (size_t)k_dim;
        const size_t col_off = (size_t)(seg * 256u + lane * 8u);

        float v0, v1, v2, v3, v4, v5, v6, v7;
        InT::load8(b, row_off, col_off, v0, v1, v2, v3, v4, v5, v6, v7);
        const uint mask8 = RotT::sign_mask8_for(col_off, k_dim);
        RotT::apply_sign_mask8(mask8, v0, v1, v2, v3, v4, v5, v6, v7);
        RotT::fwht256_scaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);

        const float a = metal::simd_max(quant_b256_detail::max_abs8(v0, v1, v2, v3, v4, v5, v6, v7));
        // QuantSmallMB256Core symmetric scale
        const float sv = metal::max(metal::precise::divide(a, 127.0f), FLOOR_S);
        const float inv = metal::precise::divide(1.0f, sv);
        StoreT::store_q8(b, row_off, col_off, inv, v0, v1, v2, v3, v4, v5, v6, v7);
        if (lane == 0u) {
            StoreT::store_scale(b, seg, m, m_rows, n_blocks, sv);
        }
#else
        (void)b; (void)p;
#endif
    }
};

/// 64-row-per-TG (8 SGs x 8 rows/SG) MoE H=256 quantizer (`hint8_moe_rot_quant256_fast2`, L149).
/// Preserves exact v1 unscaled-FWHT + `0.0625f` fold (`a = simd_max(t) * 0.0625f`,
/// `inv = precise::divide(0.0625f, sv)`) for 0-ULP equivalence across all finite inputs.
struct QuantMoeRot256Fast2Core {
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
        typedef typename qs_quant_b256_unwrap_in<typename Binding::in_t>::loader_t InT;
        typedef typename qs_quant_b256_unwrap_in<typename Binding::in_t>::rot_t RotT;
        typedef typename Binding::store_t StoreT;

        constexpr qs_u32 RQ_RPS = 8u;
        constexpr float FLOOR_S = 1e-20f;
        const qs_u32 sgi = QS_HW_WARP_ID();
        const qs_u32 lane = QS_HW_LANE_ID();
        const qs_u32 m_rows = p.qs__op_m_rows;
        const qs_u32 k_dim = p.qs__op_k_dim;
        const qs_u32 n_blocks = k_dim >> 8u;
        const qs_u32 seg = QS_BLOCK_IDX_Y();
        const qs_u32 row0 = (QS_BLOCK_IDX_X() * 8u + sgi) * RQ_RPS;
        if (row0 >= m_rows || seg >= n_blocks) return;

        const size_t col_off = (size_t)(seg * 256u + lane * 8u);
        const uint mask8 = RotT::sign_mask8_for(col_off, k_dim);
        uint4 cur4 = InT::load_raw(b, (size_t)row0 * (size_t)k_dim, col_off);

        for (qs_u32 r = 0u; r < RQ_RPS; ++r) {
            const qs_u32 row = row0 + r;
            if (row >= m_rows) break;
            float v0, v1, v2, v3, v4, v5, v6, v7;
            InT::unpack_raw(cur4, v0, v1, v2, v3, v4, v5, v6, v7);
            RotT::apply_sign_mask8(mask8, v0, v1, v2, v3, v4, v5, v6, v7);
            uint4 nxt4 = uint4(0);
            if (r + 1u < RQ_RPS && (row + 1u) < m_rows) {
                nxt4 = InT::load_raw(b, (size_t)(row + 1u) * (size_t)k_dim, col_off);
            }
            RotT::fwht256_unscaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);
            cur4 = nxt4;

            const float a = metal::simd_max(quant_b256_detail::max_abs8(v0, v1, v2, v3, v4, v5, v6, v7)) * 0.0625f;
            const float sv = metal::max(metal::precise::divide(a, 127.0f), FLOOR_S);
            const float inv = metal::precise::divide(0.0625f, sv);
            StoreT::store_q8(b, (size_t)row * (size_t)k_dim, col_off, inv, v0, v1, v2, v3, v4, v5, v6, v7);
            if (lane == 0u) {
                StoreT::store_scale(b, seg, row, m_rows, n_blocks, sv);
            }
        }
#else
        (void)b; (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QUANT_B256_CORE_QKH_HPP
