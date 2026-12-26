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

        constexpr float FLOOR_S = 1e-20f;
        const qs_u32 lane = QS_HW_LANE_ID();
        const qs_u32 seg = QS_BLOCK_IDX_X();
        const qs_u32 m = QS_BLOCK_IDX_Y();
        const qs_u32 m_rows = p.qs__op_m_rows;
        if constexpr (RotT::kDim != 0u) {
            constexpr qs_u32 K_DIM = RotT::kDim;
            constexpr qs_u32 N_BLOCKS = RotT::kNumBlocks;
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
        } else {
            const qs_u32 k_dim = p.qs__op_k_dim;
            const qs_u32 n_blocks = k_dim >> 8u;
            if (seg >= n_blocks || m >= m_rows) return;

            const size_t row_off = (size_t)m * (size_t)k_dim;
            const uint col_off = seg * 256u + lane * 8u;

            float v0, v1, v2, v3, v4, v5, v6, v7;
            InT::load8(b, row_off, (size_t)col_off, v0, v1, v2, v3, v4, v5, v6, v7);
            const uint mask8 = RotT::sign_mask8_for(col_off);
            RotT::apply_sign_mask8(mask8, v0, v1, v2, v3, v4, v5, v6, v7);
            RotT::fwht256_scaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);

            float t = 0.0f;
            t = metal::max(t, metal::abs(v0)); t = metal::max(t, metal::abs(v1));
            t = metal::max(t, metal::abs(v2)); t = metal::max(t, metal::abs(v3));
            t = metal::max(t, metal::abs(v4)); t = metal::max(t, metal::abs(v5));
            t = metal::max(t, metal::abs(v6)); t = metal::max(t, metal::abs(v7));
            const float a = metal::simd_max(t);
            const float sv = metal::max(metal::precise::divide(a, 127.0f), FLOOR_S);
            const float inv = metal::precise::divide(1.0f, sv);
            StoreT::store_q8(b, row_off, (size_t)col_off, inv, v0, v1, v2, v3, v4, v5, v6, v7);
            if (lane == 0u) {
                StoreT::store_scale(b, seg, m, m_rows, n_blocks, sv);
            }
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

// ── Package E: Small-M RF Quantizer (`rq.metal` & `hint8_nax_narrow.metal` NARROW_OP 2 IS_BLOCK 0) ──

struct QuantSmallMRfCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 64u; // 16 * sizeof(float) for up to 16 SGs
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename qs_quant_b256_unwrap_in<typename Binding::in_t>::loader_t InT;
        typedef ::qs_hooks::QuantFwht256FixedKHook<256u> Fwht256;
        typedef ::qs_hooks::QuantBlockMajorStore QStore;

        constexpr float FLOOR_S = 1e-20f;
        const int k_dim = tnx_fc_q_k;
        const uint nsg = uint(tnx_fc_q_nsg);
        const int nb = k_dim >> 8;
        const uint m = QS_BLOCK_IDX_X();
        if (m >= p.qs__op_m_rows) return;

        const uint sg = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const size_t row_off = (size_t)m * (size_t)k_dim;
        threadgroup float* tg_max = reinterpret_cast<threadgroup float*>(smem_raw);

        if (nb <= int(nsg)) {
            // Fast 1-pass path (K <= 4096): matches `rq.metal` (`msv_rq_rotate` + `msv_rq_row_amax` + `msv_rq_scale` + `msv_rq_store`).
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f, v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
            float am = 0.0f;
            const uint col_off = sg * 256u + lane * 8u;
            if (int(sg) < nb) {
                InT::load8(b, row_off, (size_t)col_off, v0, v1, v2, v3, v4, v5, v6, v7);
                const uint mask8 = tnx_sign_mask8((size_t)col_off);
                Fwht256::apply_sign_mask8(mask8, v0, v1, v2, v3, v4, v5, v6, v7);
                Fwht256::fwht256_scaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);
                // Sequential max from 0.0f matching `rq.metal:16`
                am = metal::max(am, metal::abs(v0)); am = metal::max(am, metal::abs(v1));
                am = metal::max(am, metal::abs(v2)); am = metal::max(am, metal::abs(v3));
                am = metal::max(am, metal::abs(v4)); am = metal::max(am, metal::abs(v5));
                am = metal::max(am, metal::abs(v6)); am = metal::max(am, metal::abs(v7));
                am = metal::simd_max(am);
            }
            if (lane == 0u) tg_max[sg] = am;
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            float amax = tg_max[0];
            for (uint g = 1u; g < nsg; ++g) amax = metal::max(amax, tg_max[g]);
            const float sc = metal::max(metal::precise::divide(amax, 127.0f), FLOOR_S);
            const float inv = metal::precise::divide(1.0f, sc);
            if (int(sg) < nb) {
                QStore::store_q8(b, row_off, (size_t)col_off, inv, v0, v1, v2, v3, v4, v5, v6, v7);
            }
            if (sg == 0u && lane == 0u) b.qs__op_s[m] = sc;
        } else {
            // 2-pass path (K > 4096): zero stack allocas.
            float am = 0.0f;
            for (int blk = int(sg); blk < nb; blk += int(nsg)) {
                const uint col_off = uint(blk) * 256u + lane * 8u;
                float v0, v1, v2, v3, v4, v5, v6, v7;
                InT::load8(b, row_off, (size_t)col_off, v0, v1, v2, v3, v4, v5, v6, v7);
                const uint mask8 = tnx_sign_mask8((size_t)col_off);
                Fwht256::apply_sign_mask8(mask8, v0, v1, v2, v3, v4, v5, v6, v7);
                Fwht256::fwht256_scaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);
                float t = 0.0f;
                t = metal::max(t, metal::abs(v0)); t = metal::max(t, metal::abs(v1));
                t = metal::max(t, metal::abs(v2)); t = metal::max(t, metal::abs(v3));
                t = metal::max(t, metal::abs(v4)); t = metal::max(t, metal::abs(v5));
                t = metal::max(t, metal::abs(v6)); t = metal::max(t, metal::abs(v7));
                am = metal::max(am, metal::simd_max(t));
            }
            if (lane == 0u) tg_max[sg] = am;
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            float amax = tg_max[0];
            for (uint g = 1u; g < nsg; ++g) amax = metal::max(amax, tg_max[g]);
            const float sc = metal::max(metal::precise::divide(amax, 127.0f), FLOOR_S);
            const float inv = metal::precise::divide(1.0f, sc);
            for (int blk = int(sg); blk < nb; blk += int(nsg)) {
                const uint col_off = uint(blk) * 256u + lane * 8u;
                float v0, v1, v2, v3, v4, v5, v6, v7;
                InT::load8(b, row_off, (size_t)col_off, v0, v1, v2, v3, v4, v5, v6, v7);
                const uint mask8 = tnx_sign_mask8((size_t)col_off);
                Fwht256::apply_sign_mask8(mask8, v0, v1, v2, v3, v4, v5, v6, v7);
                Fwht256::fwht256_scaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);
                QStore::store_q8(b, row_off, (size_t)col_off, inv, v0, v1, v2, v3, v4, v5, v6, v7);
            }
            if (sg == 0u && lane == 0u) b.qs__op_s[m] = sc;
        }
#else
        (void)b; (void)p; (void)smem_raw;
#endif
    }
};

// ── Package E: General `w8a8_quant.metal` Core (`H in {0,32,64,128,256}`, `B in {0,32,64,128,256}`,
//    `x in {bf16,f32}`, `EMIT_ROT in {none,bf16,f32}`, `QUANT_FAST in {0,1,2}`) ──

struct QuantGeneralCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 32u; // red[8] floats for per-row B == 0
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <bool kInF32, int RR, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_rot_seg(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        int k0,
        int h_val,
        float invb,
        qs_u32 lane,
        thread float& v0, thread float& v1, thread float& v2, thread float& v3,
        thread float& v4, thread float& v5, thread float& v6, thread float& v7
    ) {
        if constexpr (RR == 8) {
            float4 xf0, xf1;
            if constexpr (kInF32) {
                const device float* x = reinterpret_cast<const device float*>(b.qs__op_x) + row_off + size_t(k0);
                xf0 = *reinterpret_cast<const device float4*>(x);
                xf1 = *reinterpret_cast<const device float4*>(x + 4u);
            } else {
                const device bfloat* x = reinterpret_cast<const device bfloat*>(b.qs__op_x) + row_off + size_t(k0);
                const uint4 raw = *reinterpret_cast<const device uint4*>(x);
                xf0 = float4(as_type<metal::vec<bfloat, 4>>(raw.xy));
                xf1 = float4(as_type<metal::vec<bfloat, 4>>(raw.zw));
            }
            if (h_val > 0) {
                xf0 *= *reinterpret_cast<const device float4*>(b.qs__op_sgn + k0);
                xf1 *= *reinterpret_cast<const device float4*>(b.qs__op_sgn + k0 + 4);
            }
            v0 = xf0[0]; v1 = xf0[1]; v2 = xf0[2]; v3 = xf0[3];
            v4 = xf1[0]; v5 = xf1[1]; v6 = xf1[2]; v7 = xf1[3];
        } else {
            auto load1 = [&](int r) __attribute__((always_inline)) -> float {
                float xv = 0.0f;
                if constexpr (kInF32) xv = reinterpret_cast<const device float*>(b.qs__op_x)[row_off + size_t(k0 + r)];
                else xv = float(reinterpret_cast<const device bfloat*>(b.qs__op_x)[row_off + size_t(k0 + r)]);
                return (h_val > 0) ? (xv * b.qs__op_sgn[k0 + r]) : xv;
            };
            v0 = load1(0);
            if constexpr (RR >= 2) v1 = load1(1);
            if constexpr (RR >= 4) { v2 = load1(2); v3 = load1(3); }
        }
        if (h_val == 256 && RR == 8) {
            // Reuse single-owner FWHT-256 butterfly
            ::qs_hooks::QuantFwht256FixedKHook<256u>::fwht256_unscaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);
            v0 *= invb; v1 *= invb; v2 *= invb; v3 *= invb;
            v4 *= invb; v5 *= invb; v6 *= invb; v7 *= invb;
        } else if (h_val > 0) {
            // General H in {32, 64, 128} (or H < SG)
            // Local stages bit < RR
            if constexpr (RR >= 2) {
                if (1 < h_val) {
                    const float t0 = v0 + v1; const float t1 = v0 - v1; v0 = t0; v1 = t1;
                    if constexpr (RR >= 4) { const float t2 = v2 + v3; const float t3 = v2 - v3; v2 = t2; v3 = t3; }
                    if constexpr (RR == 8) {
                        const float t4 = v4 + v5; const float t5 = v4 - v5; v4 = t4; v5 = t5;
                        const float t6 = v6 + v7; const float t7 = v6 - v7; v6 = t6; v7 = t7;
                    }
                }
            }
            if constexpr (RR >= 4) {
                if (2 < h_val) {
                    const float t0 = v0 + v2; const float t2 = v0 - v2; v0 = t0; v2 = t2;
                    const float t1 = v1 + v3; const float t3 = v1 - v3; v1 = t1; v3 = t3;
                    if constexpr (RR == 8) {
                        const float t4 = v4 + v6; const float t6 = v4 - v6; v4 = t4; v6 = t6;
                        const float t5 = v5 + v7; const float t7 = v5 - v7; v5 = t5; v7 = t7;
                    }
                }
            }
            if constexpr (RR == 8) {
                if (4 < h_val) {
                    const float t0 = v0 + v4; const float t4 = v0 - v4; v0 = t0; v4 = t4;
                    const float t1 = v1 + v5; const float t5 = v1 - v5; v1 = t1; v5 = t5;
                    const float t2 = v2 + v6; const float t6 = v2 - v6; v2 = t2; v6 = t6;
                    const float t3 = v3 + v7; const float t7 = v3 - v7; v3 = t3; v7 = t7;
                }
            }
            // Shuffle stages bit >= RR up to h_val
            auto shuf_n = [&](ushort lb) __attribute__((always_inline)) {
                const bool hi = (lane & qs_u32(lb)) != 0u;
                { const float o = metal::simd_shuffle_xor(v0, lb); v0 = hi ? (o - v0) : (v0 + o); }
                if constexpr (RR >= 2) { const float o = metal::simd_shuffle_xor(v1, lb); v1 = hi ? (o - v1) : (v1 + o); }
                if constexpr (RR >= 4) {
                    { const float o = metal::simd_shuffle_xor(v2, lb); v2 = hi ? (o - v2) : (v2 + o); }
                    { const float o = metal::simd_shuffle_xor(v3, lb); v3 = hi ? (o - v3) : (v3 + o); }
                }
                if constexpr (RR == 8) {
                    { const float o = metal::simd_shuffle_xor(v4, lb); v4 = hi ? (o - v4) : (v4 + o); }
                    { const float o = metal::simd_shuffle_xor(v5, lb); v5 = hi ? (o - v5) : (v5 + o); }
                    { const float o = metal::simd_shuffle_xor(v6, lb); v6 = hi ? (o - v6) : (v6 + o); }
                    { const float o = metal::simd_shuffle_xor(v7, lb); v7 = hi ? (o - v7) : (v7 + o); }
                }
            };
            if (RR * 1 < h_val) shuf_n(1u);
            if (RR * 2 < h_val) shuf_n(2u);
            if (RR * 4 < h_val) shuf_n(4u);
            if (RR * 8 < h_val) shuf_n(8u);
            if (RR * 16 < h_val) shuf_n(16u);
            v0 *= invb;
            if constexpr (RR >= 2) v1 *= invb;
            if constexpr (RR >= 4) { v2 *= invb; v3 *= invb; }
            if constexpr (RR == 8) { v4 *= invb; v5 *= invb; v6 *= invb; v7 *= invb; }
        }
    }

    template <int RR>
    static QS_DEVICE QS_FORCEINLINE float max_abs_seq(
        float v0, float v1, float v2, float v3,
        float v4, float v5, float v6, float v7
    ) {
        float t = 0.0f;
        t = metal::max(t, metal::abs(v0));
        if constexpr (RR >= 2) t = metal::max(t, metal::abs(v1));
        if constexpr (RR >= 4) { t = metal::max(t, metal::abs(v2)); t = metal::max(t, metal::abs(v3)); }
        if constexpr (RR == 8) {
            t = metal::max(t, metal::abs(v4)); t = metal::max(t, metal::abs(v5));
            t = metal::max(t, metal::abs(v6)); t = metal::max(t, metal::abs(v7));
        }
        return t;
    }

    template <int RR, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_q_n(
        QS_CONST_REF(Bindings) b, size_t row_off, int k0, float inv,
        float v0, float v1, float v2, float v3,
        float v4, float v5, float v6, float v7
    ) {
        if constexpr (RR == 8) {
            ::qs_hooks::QuantBlockMajorStore::store_q8(b, row_off, size_t(k0), inv, v0, v1, v2, v3, v4, v5, v6, v7);
        } else {
            device int8_t* q = reinterpret_cast<device int8_t*>(b.qs__op_q) + row_off + size_t(k0);
            q[0] = char(metal::clamp(metal::rint(v0 * inv), -127.0f, 127.0f));
            if constexpr (RR >= 2) q[1] = char(metal::clamp(metal::rint(v1 * inv), -127.0f, 127.0f));
            if constexpr (RR >= 4) {
                q[2] = char(metal::clamp(metal::rint(v2 * inv), -127.0f, 127.0f));
                q[3] = char(metal::clamp(metal::rint(v3 * inv), -127.0f, 127.0f));
            }
        }
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t::Impl Loader;
        typedef typename Binding::store_t::Impl Store;
        constexpr bool IN_F32 = Loader::in_f32;
        constexpr int RR = Loader::kRR;
        constexpr int SG = Loader::kSG;
        constexpr int NSG = 8;
        constexpr float FLOOR_S = 1e-20f;

        const int K = tnx_fc_q_k;
        const int H = tnx_fc_q_h;
        const int B = tnx_fc_q_b;
        const float invb = as_type<float>(tnx_fc_q_invb);
        const int fast_mode = tnx_fc_q_fast;
        const int NSEG = K / SG;
        const int M = int(p.qs__op_m_rows);
        const qs_u32 sgi = QS_HW_WARP_ID();
        const qs_u32 lane = QS_HW_LANE_ID();

        if (fast_mode != 0 && RR == 8 && B == 256 && H == 256) {
            const int RPT = (fast_mode == 2) ? 4 : 8;
            const int seg = int(QS_BLOCK_IDX_Y()) * NSG + int(sgi);
            if (seg >= NSEG) return;
            const int m_base = int(QS_BLOCK_IDX_X()) * RPT;
            if (m_base >= M) return;
            const int k0 = seg * SG + int(lane) * 8;
            float sv_lanes = 0.0f;
            for (int r = 0; r < RPT; ++r) {
                const int m = m_base + r;
                if (m >= M) break;
                const size_t row_off = size_t(m) * size_t(K);
                float v0 = 0, v1 = 0, v2 = 0, v3 = 0, v4 = 0, v5 = 0, v6 = 0, v7 = 0;
                load_rot_seg<IN_F32, 8>(b, row_off, k0, 256, invb, lane, v0, v1, v2, v3, v4, v5, v6, v7);
                Store::template store_rot<8>(b, row_off, size_t(k0), v0, v1, v2, v3, v4, v5, v6, v7);
                const float a = metal::simd_max(max_abs_seq<8>(v0, v1, v2, v3, v4, v5, v6, v7));
                const float sv = metal::max(metal::precise::divide(a, 127.0f), FLOOR_S);
                const float inv = metal::precise::divide(1.0f, sv);
                store_q_n<8>(b, row_off, k0, inv, v0, v1, v2, v3, v4, v5, v6, v7);
                if (lane == qs_u32(r)) sv_lanes = sv;
            }
            const int n_valid = metal::min(RPT, M - m_base);
            if (int(lane) < n_valid) {
                b.qs__op_s[size_t(seg) * size_t(M) + size_t(m_base + int(lane))] = sv_lanes;
            }
            return;
        }

        const int m = int(QS_BLOCK_IDX_X());
        if (m >= M) return;
        const size_t row_off = size_t(m) * size_t(K);

        if (B > 0) {
            const int seg = int(QS_BLOCK_IDX_Y()) * NSG + int(sgi);
            if (seg >= NSEG) return;
            const int k0 = seg * SG + int(lane) * RR;
            float v0 = 0, v1 = 0, v2 = 0, v3 = 0, v4 = 0, v5 = 0, v6 = 0, v7 = 0;
            load_rot_seg<IN_F32, RR>(b, row_off, k0, H, invb, lane, v0, v1, v2, v3, v4, v5, v6, v7);
            Store::template store_rot<RR>(b, row_off, size_t(k0), v0, v1, v2, v3, v4, v5, v6, v7);
            float t = max_abs_seq<RR>(v0, v1, v2, v3, v4, v5, v6, v7);
            const int LG = (32 * B) / SG;
            float a = 0.0f;
            if (LG == 32) {
                a = metal::simd_max(t);
            } else {
                if (1 < LG) t = metal::max(t, metal::simd_shuffle_xor(t, 1u));
                if (2 < LG) t = metal::max(t, metal::simd_shuffle_xor(t, 2u));
                if (4 < LG) t = metal::max(t, metal::simd_shuffle_xor(t, 4u));
                if (8 < LG) t = metal::max(t, metal::simd_shuffle_xor(t, 8u));
                if (16 < LG) t = metal::max(t, metal::simd_shuffle_xor(t, 16u));
                a = t;
            }
            const float sv = metal::max(metal::precise::divide(a, 127.0f), FLOOR_S);
            const float inv = metal::precise::divide(1.0f, sv);
            store_q_n<RR>(b, row_off, k0, inv, v0, v1, v2, v3, v4, v5, v6, v7);
            if ((int(lane) % LG) == 0) {
                const int g = k0 / B;
                b.qs__op_s[size_t(g) * size_t(M) + size_t(m)] = sv;
            }
        } else {
            // B == 0: per-row scale across all segments of row m.
            const int SPG = (NSEG + NSG - 1) / NSG;
            threadgroup float* red = reinterpret_cast<threadgroup float*>(smem_raw);
            if (SPG == 1) {
                const int seg = int(sgi);
                const bool live = seg < NSEG;
                const int k0 = seg * SG + int(lane) * RR;
                float v0 = 0, v1 = 0, v2 = 0, v3 = 0, v4 = 0, v5 = 0, v6 = 0, v7 = 0;
                float t = 0.0f;
                if (live) {
                    load_rot_seg<IN_F32, RR>(b, row_off, k0, H, invb, lane, v0, v1, v2, v3, v4, v5, v6, v7);
                    t = max_abs_seq<RR>(v0, v1, v2, v3, v4, v5, v6, v7);
                }
                t = metal::simd_max(t);
                if (lane == 0u) red[sgi] = t;
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                float a_row = 0.0f;
#pragma clang loop unroll(full)
                for (int i = 0; i < NSG; ++i) a_row = metal::max(a_row, red[i]);
                const float s_row = metal::max(metal::precise::divide(a_row, 127.0f), FLOOR_S);
                const float inv_row = metal::precise::divide(1.0f, s_row);
                if (live) {
                    Store::template store_rot<RR>(b, row_off, size_t(k0), v0, v1, v2, v3, v4, v5, v6, v7);
                    store_q_n<RR>(b, row_off, k0, inv_row, v0, v1, v2, v3, v4, v5, v6, v7);
                }
                if (sgi == 0u && lane == 0u) b.qs__op_s[m] = s_row;
            } else {
                float t = 0.0f;
                for (int j = 0; j < SPG; ++j) {
                    const int seg = int(sgi) + j * NSG;
                    if (seg < NSEG) {
                        const int k0 = seg * SG + int(lane) * RR;
                        float v0 = 0, v1 = 0, v2 = 0, v3 = 0, v4 = 0, v5 = 0, v6 = 0, v7 = 0;
                        load_rot_seg<IN_F32, RR>(b, row_off, k0, H, invb, lane, v0, v1, v2, v3, v4, v5, v6, v7);
                        t = metal::max(t, max_abs_seq<RR>(v0, v1, v2, v3, v4, v5, v6, v7));
                    }
                }
                t = metal::simd_max(t);
                if (lane == 0u) red[sgi] = t;
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                float a_row = 0.0f;
#pragma clang loop unroll(full)
                for (int i = 0; i < NSG; ++i) a_row = metal::max(a_row, red[i]);
                const float s_row = metal::max(metal::precise::divide(a_row, 127.0f), FLOOR_S);
                const float inv_row = metal::precise::divide(1.0f, s_row);
                for (int j = 0; j < SPG; ++j) {
                    const int seg = int(sgi) + j * NSG;
                    if (seg >= NSEG) continue;
                    const int k0 = seg * SG + int(lane) * RR;
                    float v0 = 0, v1 = 0, v2 = 0, v3 = 0, v4 = 0, v5 = 0, v6 = 0, v7 = 0;
                    load_rot_seg<IN_F32, RR>(b, row_off, k0, H, invb, lane, v0, v1, v2, v3, v4, v5, v6, v7);
                    Store::template store_rot<RR>(b, row_off, size_t(k0), v0, v1, v2, v3, v4, v5, v6, v7);
                    store_q_n<RR>(b, row_off, k0, inv_row, v0, v1, v2, v3, v4, v5, v6, v7);
                }
                if (sgi == 0u && lane == 0u) b.qs__op_s[m] = s_row;
            }
        }
#else
        (void)b; (void)p; (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QUANT_B256_CORE_QKH_HPP
