// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 H=256 Block-256 Symmetric Int8 Quantization Cores.
//
// Compile-time `K` via `RotT::kDim` (`512`, `1024`, `2048`):
//   - Zero 64-bit runtime stride multiplies (row offsets are compile-time shifts)
//   - Zero 64-bit SplitMix64 fallback codegen (constant LUT only)
//   - Folded `0.0625f` scale (`fwht256_unscaled` + `a * 0.0625f` + `precise::divide(0.0625f, sv)`),
//     0-ULP bit-exact with `w8a8_quant.metal` and `w8a8_block_f64`
//   - Zero threadgroup memory (`smem_bytes() == 0`), zero barriers, zero stack allocas.

#ifndef QS_QUANT_B256_CORE_QKH_HPP
#define QS_QUANT_B256_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_cores {

template <typename T>
struct qs_quant_b256_unwrap_in {
    typedef T loader_t;
    typedef ::qs_hooks::QuantFwht256K2048Hook rot_t;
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

/// 1-row-per-TG H=256 block-256 symmetric int8 quantizer (`turbonax_quant_bf16`, L127 K=2048 & L782 K=1024).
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

        constexpr qs_u32 K_DIM = RotT::kDim;
        constexpr qs_u32 N_BLOCKS = RotT::kNumBlocks;
        constexpr float FLOOR_S = 1e-20f;
        const qs_u32 sgi = QS_HW_WARP_ID();
        const qs_u32 lane = QS_HW_LANE_ID();
        const qs_u32 m = QS_BLOCK_IDX_X();
        const qs_u32 seg = QS_BLOCK_IDX_Y() * 8u + sgi;
        if (seg >= N_BLOCKS) return;
        const qs_u32 m_rows = p.qs__op_m_rows;
        if (m >= m_rows) return;

        const size_t row_off = (size_t)m * (size_t)K_DIM;
        const uint col_off = seg * 256u + lane * 8u;

        float v0, v1, v2, v3, v4, v5, v6, v7;
        InT::load8(b, row_off, (size_t)col_off, v0, v1, v2, v3, v4, v5, v6, v7);
        const uint mask8 = RotT::sign_mask8_for(col_off);
        RotT::apply_sign_mask8(mask8, v0, v1, v2, v3, v4, v5, v6, v7);
        RotT::fwht256_unscaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);

        const float a = metal::simd_max(quant_b256_detail::max_abs8(v0, v1, v2, v3, v4, v5, v6, v7)) * 0.0625f;
        // QuantB256R1Core symmetric scale
        const float sv = metal::max(metal::precise::divide(a, 127.0f), FLOOR_S);
        const float inv = metal::precise::divide(0.0625f, sv);
        StoreT::store_q8(b, row_off, (size_t)col_off, inv, v0, v1, v2, v3, v4, v5, v6, v7);
        if (lane == 0u) {
            StoreT::store_scale(b, seg, m, m_rows, N_BLOCKS, sv);
        }
#else
        (void)b; (void)p;
#endif
    }
};

/// 8-row-per-TG pipelined H=256 block-256 symmetric int8 quantizer (`turbonax_quant_fast_bf16`, L128 K=2048).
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

        constexpr qs_u32 K_DIM = RotT::kDim;
        constexpr qs_u32 N_BLOCKS = RotT::kNumBlocks;
        constexpr qs_u32 RPT = 8u;
        constexpr float FLOOR_S = 1e-20f;
        const qs_u32 sgi = QS_HW_WARP_ID();
        const qs_u32 lane = QS_HW_LANE_ID();
        const qs_u32 seg = QS_BLOCK_IDX_Y() * 8u + sgi;
        if (seg >= N_BLOCKS) return;
        const qs_u32 m_rows = p.qs__op_m_rows;
        const qs_u32 m_base = QS_BLOCK_IDX_X() * RPT;
        if (m_base >= m_rows) return;

        const uint col_off = seg * 256u + lane * 8u;
        const uint mask8 = RotT::sign_mask8_for(col_off);
        size_t row_off = (size_t)m_base * (size_t)K_DIM;
        uint4 next_raw = InT::load_raw(b, row_off, (size_t)col_off);
        float sv_lanes = 0.0f;

        #pragma clang loop unroll(full)
        for (qs_u32 r = 0u; r < RPT; ++r) {
            const qs_u32 m = m_base + r;
            if (m >= m_rows) break;
            const uint4 cur_raw = next_raw;
            const size_t next_row_off = row_off + (size_t)K_DIM;
            if (r + 1u < RPT && m + 1u < m_rows) {
                next_raw = InT::load_raw(b, next_row_off, (size_t)col_off);
            }
            float v0, v1, v2, v3, v4, v5, v6, v7;
            InT::unpack_raw(cur_raw, v0, v1, v2, v3, v4, v5, v6, v7);
            RotT::apply_sign_mask8(mask8, v0, v1, v2, v3, v4, v5, v6, v7);
            RotT::fwht256_unscaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);

            const float a = metal::simd_max(quant_b256_detail::max_abs8(v0, v1, v2, v3, v4, v5, v6, v7)) * 0.0625f;
            // QuantB256FastCore symmetric scale
            const float sv = metal::max(metal::precise::divide(a, 127.0f), FLOOR_S);
            const float inv = metal::precise::divide(0.0625f, sv);
            StoreT::store_q8(b, row_off, (size_t)col_off, inv, v0, v1, v2, v3, v4, v5, v6, v7);
            if (lane == r) sv_lanes = sv;
            row_off = next_row_off;
        }
        const qs_u32 n_valid = metal::min(RPT, m_rows - m_base);
        if (lane < n_valid) {
            StoreT::store_scale(b, seg, m_base + lane, m_rows, N_BLOCKS, sv_lanes);
        }
#else
        (void)b; (void)p;
#endif
    }
};

/// 1-SG-per-(block, row) small-M H=256 quantizer with row-major scales (`tnx_quant_smallm_b256f_bf16`, L191 K=2048).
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

        constexpr qs_u32 K_DIM = RotT::kDim;
        constexpr qs_u32 N_BLOCKS = RotT::kNumBlocks;
        constexpr float FLOOR_S = 1e-20f;
        const qs_u32 lane = QS_HW_LANE_ID();
        const qs_u32 seg = QS_BLOCK_IDX_X();
        const qs_u32 m = QS_BLOCK_IDX_Y();
        const qs_u32 m_rows = p.qs__op_m_rows;
        if (seg >= N_BLOCKS || m >= m_rows) return;

        const size_t row_off = (size_t)m * (size_t)K_DIM;
        const uint col_off = seg * 256u + lane * 8u;

        float v0, v1, v2, v3, v4, v5, v6, v7;
        InT::load8(b, row_off, (size_t)col_off, v0, v1, v2, v3, v4, v5, v6, v7);
        const uint mask8 = RotT::sign_mask8_for(col_off);
        RotT::apply_sign_mask8(mask8, v0, v1, v2, v3, v4, v5, v6, v7);
        RotT::fwht256_unscaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);

        const float a = metal::simd_max(quant_b256_detail::max_abs8(v0, v1, v2, v3, v4, v5, v6, v7)) * 0.0625f;
        // QuantSmallMB256Core symmetric scale
        const float sv = metal::max(metal::precise::divide(a, 127.0f), FLOOR_S);
        const float inv = metal::precise::divide(0.0625f, sv);
        StoreT::store_q8(b, row_off, (size_t)col_off, inv, v0, v1, v2, v3, v4, v5, v6, v7);
        if (lane == 0u) {
            StoreT::store_scale(b, seg, m, m_rows, N_BLOCKS, sv);
        }
#else
        (void)b; (void)p;
#endif
    }
};

/// 64-row-per-TG (8 SGs x 8 rows/SG) MoE H=256 quantizer (`hint8_moe_rot_quant256_fast2`, L149 K=512).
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

        constexpr qs_u32 K_DIM = RotT::kDim;
        constexpr qs_u32 N_BLOCKS = RotT::kNumBlocks;
        constexpr qs_u32 RQ_RPS = 8u;
        constexpr float FLOOR_S = 1e-20f;
        const qs_u32 sgi = QS_HW_WARP_ID();
        const qs_u32 lane = QS_HW_LANE_ID();
        const qs_u32 seg = QS_BLOCK_IDX_Y();
        if (seg >= N_BLOCKS) return;
        const qs_u32 m_rows = p.qs__op_m_rows;
        const qs_u32 row0 = (QS_BLOCK_IDX_X() * 8u + sgi) * RQ_RPS;
        if (row0 >= m_rows) return;

        const uint col_off = seg * 256u + lane * 8u;
        const uint mask8 = RotT::sign_mask8_for(col_off);
        size_t row_off = (size_t)row0 * (size_t)K_DIM;
        uint4 cur4 = InT::load_raw(b, row_off, (size_t)col_off);

        for (qs_u32 r = 0u; r < RQ_RPS; ++r) {
            const qs_u32 row = row0 + r;
            if (row >= m_rows) break;
            float v0, v1, v2, v3, v4, v5, v6, v7;
            InT::unpack_raw(cur4, v0, v1, v2, v3, v4, v5, v6, v7);
            RotT::apply_sign_mask8(mask8, v0, v1, v2, v3, v4, v5, v6, v7);
            uint4 nxt4 = uint4(0);
            const size_t next_row_off = row_off + (size_t)K_DIM;
            if (r + 1u < RQ_RPS && (row + 1u) < m_rows) {
                nxt4 = InT::load_raw(b, next_row_off, (size_t)col_off);
            }
            RotT::fwht256_unscaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);
            cur4 = nxt4;

            const float a = metal::simd_max(quant_b256_detail::max_abs8(v0, v1, v2, v3, v4, v5, v6, v7)) * 0.0625f;
            const float sv = metal::max(metal::precise::divide(a, 127.0f), FLOOR_S);
            const float inv = metal::precise::divide(0.0625f, sv);
            StoreT::store_q8(b, row_off, (size_t)col_off, inv, v0, v1, v2, v3, v4, v5, v6, v7);
            if (lane == 0u) {
                StoreT::store_scale(b, seg, row, m_rows, N_BLOCKS, sv);
            }
            row_off = next_row_off;
        }
#else
        (void)b; (void)p;
#endif
    }
};

/// Runtime-K H=256 block-256 symmetric int8 quantizer (4 SGs/TG, 1 `(blk, row)` per SG,
/// arbitrary `K >= 256` with `K % 256 == 0`, configurable `floor_s`, zero stack allocas).
struct QuantB256GenericCore {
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

        const qs_u32 m_rows = p.qs__op_m_rows;
        const qs_u32 k_dim = p.qs__op_k_dim;
        const qs_u32 n_blocks = k_dim >> 8u;
        const qs_u32 sgi = QS_HW_WARP_ID();
        const qs_u32 lane = QS_HW_LANE_ID();
        const qs_u32 seg = QS_BLOCK_IDX_X();
        const qs_u32 m = QS_BLOCK_IDX_Y() * 4u + sgi;
        if (seg >= n_blocks || m >= m_rows) return;

        const size_t row_off = (size_t)m * (size_t)k_dim;
        const uint col_off = seg * 256u + lane * 8u;

        float v0, v1, v2, v3, v4, v5, v6, v7;
        InT::load8(b, row_off, (size_t)col_off, v0, v1, v2, v3, v4, v5, v6, v7);
        const uint mask8 = RotT::sign_mask8_for(col_off);
        RotT::apply_sign_mask8(mask8, v0, v1, v2, v3, v4, v5, v6, v7);
        RotT::fwht256_unscaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);
        v0 *= 0.0625f;
        v1 *= 0.0625f;
        v2 *= 0.0625f;
        v3 *= 0.0625f;
        v4 *= 0.0625f;
        v5 *= 0.0625f;
        v6 *= 0.0625f;
        v7 *= 0.0625f;

        const float a = metal::simd_max(quant_b256_detail::max_abs8(v0, v1, v2, v3, v4, v5, v6, v7));
        const float sv = metal::max(metal::precise::divide(a, 127.0f), p.qs__op_floor_s);
        const float inv = metal::precise::divide(1.0f, sv);
        StoreT::store_q8(b, row_off, (size_t)col_off, inv, v0, v1, v2, v3, v4, v5, v6, v7);
        if (lane == 0u) {
            StoreT::store_scale(b, seg, m, m_rows, n_blocks, sv);
        }
#else
        (void)b; (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QUANT_B256_CORE_QKH_HPP
