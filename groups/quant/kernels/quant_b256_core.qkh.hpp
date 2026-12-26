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
            float sv = 0.0f;
            const uint2 packed = ::qs_fwht::rot_quant_b256_u2(mask8, lane, v0, v1, v2, v3, v4, v5, v6, v7, sv);
            *reinterpret_cast<device uint2*>(reinterpret_cast<device int8_t*>(b.qs__op_q) + row_off + (size_t)col_off) = packed;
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

// ── Package E: Single-Body General & Small-M RF Quantizer (`w8a8_quant.metal` + `rq.metal` +
//    `hint8_nax_narrow.metal` NARROW_OP 2 IS_BLOCK 0):
//    - Sign source via loader option (`kSignLut`: SplitMix64 LUT vs `sgn` buffer)
//    - Fixed row-256 RF mode (`kRow256`: H=256, B=0, dynamic `tnx_fc_q_nsg`, 64 B SMEM) vs general
//      `H/B in {0,32,64,128,256}`, `EMIT_ROT in {none,bf16,f32}`, `QUANT_FAST in {0,1,2}` (32 B SMEM).
//    - Single shared radix-2 FWHT butterfly via `qs_fwht::butterfly_unscaled`. ──

struct QuantGeneralCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return Binding::in_t::Impl::kRow256 ? 64u : 32u; // up to 16 SGs for RF, 8 SGs for general
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Loader, typename Bindings>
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
        constexpr bool kInF32 = Loader::in_f32;
        constexpr int RR = Loader::kRR;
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
            v0 = xf0[0]; v1 = xf0[1]; v2 = xf0[2]; v3 = xf0[3];
            v4 = xf1[0]; v5 = xf1[1]; v6 = xf1[2]; v7 = xf1[3];
            if constexpr (Loader::kSignLut) {
                const uint mask8 = tnx_sign_mask8(size_t(k0));
                ::qs_hooks::QuantFwht256FixedKHook<256u>::apply_sign_mask8(mask8, v0, v1, v2, v3, v4, v5, v6, v7);
            } else if (h_val > 0) {
                const float4 s0 = *reinterpret_cast<const device float4*>(b.qs__op_sgn + k0);
                const float4 s1 = *reinterpret_cast<const device float4*>(b.qs__op_sgn + k0 + 4);
                v0 *= s0[0]; v1 *= s0[1]; v2 *= s0[2]; v3 *= s0[3];
                v4 *= s1[0]; v5 *= s1[1]; v6 *= s1[2]; v7 *= s1[3];
            }
        } else {
            auto load1 = [&](int r) __attribute__((always_inline)) -> float {
                float xv = 0.0f;
                if constexpr (kInF32) xv = reinterpret_cast<const device float*>(b.qs__op_x)[row_off + size_t(k0 + r)];
                else xv = float(reinterpret_cast<const device bfloat*>(b.qs__op_x)[row_off + size_t(k0 + r)]);
                if constexpr (!Loader::kSignLut) {
                    return (h_val > 0) ? (xv * b.qs__op_sgn[k0 + r]) : xv;
                } else {
                    return xv;
                }
            };
            v0 = load1(0);
            if constexpr (RR >= 2) v1 = load1(1);
            if constexpr (RR >= 4) { v2 = load1(2); v3 = load1(3); }
        }
        if constexpr (Loader::kRow256) {
            ::qs_fwht::butterfly_unscaled<8, 256>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
            v0 *= invb; v1 *= invb; v2 *= invb; v3 *= invb;
            v4 *= invb; v5 *= invb; v6 *= invb; v7 *= invb;
        } else if (h_val > 0) {
            ::qs_fwht::butterfly_unscaled<RR, 0>(v0, v1, v2, v3, v4, v5, v6, v7, lane, h_val);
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
        constexpr int RR = Loader::kRR;
        constexpr int SG = Loader::kSG;
        constexpr float FLOOR_S = 1e-20f;

        const int K = tnx_fc_q_k;
        const int NSG = Loader::kRow256 ? tnx_fc_q_nsg : 8;
        const int H = Loader::kRow256 ? 256 : tnx_fc_q_h;
        const int B = Loader::kRow256 ? 0 : tnx_fc_q_b;
        const float invb = Loader::kRow256 ? as_type<float>(0x3D800000u) : as_type<float>(tnx_fc_q_invb);
        const int NSEG = K / SG;
        const int M = int(p.qs__op_m_rows);
        const qs_u32 sgi = QS_HW_WARP_ID();
        const qs_u32 lane = QS_HW_LANE_ID();

        if constexpr (RR == 8 && !Loader::kRow256) {
            const int fast_mode = tnx_fc_q_fast;
            if (fast_mode != 0 && B == 256 && H == 256) {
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
                    load_rot_seg<Loader>(b, row_off, k0, 256, invb, lane, v0, v1, v2, v3, v4, v5, v6, v7);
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
        }

        const int m = int(QS_BLOCK_IDX_X());
        if (m >= M) return;
        const size_t row_off = size_t(m) * size_t(K);

        if (!Loader::kRow256 && B > 0) {
            const int seg = int(QS_BLOCK_IDX_Y()) * NSG + int(sgi);
            if (seg >= NSEG) return;
            const int k0 = seg * SG + int(lane) * RR;
            float v0 = 0, v1 = 0, v2 = 0, v3 = 0, v4 = 0, v5 = 0, v6 = 0, v7 = 0;
            load_rot_seg<Loader>(b, row_off, k0, H, invb, lane, v0, v1, v2, v3, v4, v5, v6, v7);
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
            // Single unified B == 0 per-row scale body (shared by general w8a8_quant B==0 and Small-M RF).
            threadgroup float* red = reinterpret_cast<threadgroup float*>(smem_raw);
            if (NSEG <= NSG) {
                const int seg = int(sgi);
                const bool live = seg < NSEG;
                const int k0 = seg * SG + int(lane) * RR;
                float v0 = 0, v1 = 0, v2 = 0, v3 = 0, v4 = 0, v5 = 0, v6 = 0, v7 = 0;
                float t = 0.0f;
                if (live) {
                    load_rot_seg<Loader>(b, row_off, k0, H, invb, lane, v0, v1, v2, v3, v4, v5, v6, v7);
                    t = max_abs_seq<RR>(v0, v1, v2, v3, v4, v5, v6, v7);
                }
                t = metal::simd_max(t);
                if (lane == 0u) red[sgi] = t;
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                float a_row = 0.0f;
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
                for (int seg = int(sgi); seg < NSEG; seg += NSG) {
                    const int k0 = seg * SG + int(lane) * RR;
                    float v0 = 0, v1 = 0, v2 = 0, v3 = 0, v4 = 0, v5 = 0, v6 = 0, v7 = 0;
                    load_rot_seg<Loader>(b, row_off, k0, H, invb, lane, v0, v1, v2, v3, v4, v5, v6, v7);
                    t = metal::max(t, max_abs_seq<RR>(v0, v1, v2, v3, v4, v5, v6, v7));
                }
                t = metal::simd_max(t);
                if (lane == 0u) red[sgi] = t;
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                float a_row = 0.0f;
                for (int i = 0; i < NSG; ++i) a_row = metal::max(a_row, red[i]);
                const float s_row = metal::max(metal::precise::divide(a_row, 127.0f), FLOOR_S);
                const float inv_row = metal::precise::divide(1.0f, s_row);
                for (int seg = int(sgi); seg < NSEG; seg += NSG) {
                    const int k0 = seg * SG + int(lane) * RR;
                    float v0 = 0, v1 = 0, v2 = 0, v3 = 0, v4 = 0, v5 = 0, v6 = 0, v7 = 0;
                    load_rot_seg<Loader>(b, row_off, k0, H, invb, lane, v0, v1, v2, v3, v4, v5, v6, v7);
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
