// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Block-256 & Single-Pass Row-Scaled Symmetric Int8 Quantization Cores.
//
// Single-body-per-computation design:
//   - `quant_b256_detail::transform_and_quant_b256`: single owner of sign + FWHT-256 + optional
//     `x_rot` store + symmetric scale + int8 pack (`kFoldScale = true` folds `1/sqrt(H)` for
//     `R1`/`Fast`/`SmallM`; `kFoldScale = false` multiplies first for `QuantB256GenericCore` so
//     extreme runtime `floor_s` stays exact and served generic AIR has 0 body instruction diffs).
//   - `quant_b256_detail::quant_b256_block`: single block-256 body shared by `QuantB256R1Core`,
//     `QuantSmallMB256Core`, and `QuantB256GenericCore` (zero duplicated arithmetic; compile-time
//     `K` preserved via `RotT::kDim != 0u` for byte-identical served AIR).
//   - `QuantB256FastCore`: 8-row-per-TG pipelined block-256 core supporting both compile-time `K`
//     (served L128) and runtime-K (`fn_const_params` `k_dim`) + optional `x_rot` store.
//   - `QuantMoeRot256Fast2Core`: 64-row-per-TG MoE H=256 core (served L149).
//   - `QuantRowRfCore`: single-pass register-buffered (`static_for`, 0 stack allocas even at
//     `K = 16384`) row-scaled (`B = 0`) core serving both `w8a8_quant` (`H in {0, 64, 256}`,
//     `NSG = 8`, optional `x_rot`) and `SmallMRf` (`H = 256`, `NSG = min(K / 256, 16)`).

#ifndef QS_QUANT_B256_CORE_QKH_HPP
#define QS_QUANT_B256_CORE_QKH_HPP

#include "quant/fwht_butterfly.qkh.hpp"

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
template <qs_u32 I, qs_u32 N, typename Fn>
QS_DEVICE QS_FORCEINLINE void static_for(Fn fn) {
    if constexpr (I < N) {
        fn(I);
        static_for<I + 1u, N>(fn);
    }
}

/// Single-owner sign + FWHT-256 + optional `x_rot` store + symmetric scale + int8 store.
/// `kFoldScale`: when `true` (default), folds `1/sqrt(H)` into `a` and `inv` (served `R1`/`Fast`/`SmallM`
/// AIR match); when `false` (`QuantB256GenericCore` with runtime `floor_s`), multiplies by `1/sqrt(H)`
/// before `absmax8_bits` so extreme runtime `floor_s` values stay exact and served generic AIR stays identical.
template <typename RotT, typename StoreT, bool kFoldScale = true, bool kRecipMul = false, typename Bindings>
QS_DEVICE QS_FORCEINLINE float transform_and_quant_b256(
    QS_CONST_REF(Bindings) b,
    size_t row_off,
    uint col_off,
    uint mask8,
    float floor_s,
    qs_u32 lane,
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7
) {
    if constexpr (RotT::kHasRot != 0u) {
        RotT::apply_sign_mask8(mask8, v0, v1, v2, v3, v4, v5, v6, v7);
        RotT::fwht256_unscaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);
    }
    constexpr bool kScaleEarly = (StoreT::kEmitRot || !kFoldScale) && (RotT::kHasRot != 0u);
    if constexpr (kScaleEarly) {
        ::qs_fwht::scale_vec8(v0, v1, v2, v3, v4, v5, v6, v7, RotT::kInvSqrtH);
    }
    if constexpr (StoreT::kEmitRot) {
        StoreT::store_rot8(b, row_off, (size_t)col_off, v0, v1, v2, v3, v4, v5, v6, v7);
    }
    constexpr float kPostScale = (kScaleEarly || RotT::kHasRot == 0u) ? 1.0f : RotT::kInvSqrtH;
    const float block_max = qs_simd_absmax_f32(::qs_fwht::absmax8_bits<RotT::kHasRot != 0u>(v0, v1, v2, v3, v4, v5, v6, v7));
    const float a = (kPostScale == 1.0f) ? block_max : (block_max * kPostScale);
    // QuantB256 symmetric scale
    const ::qs_fwht::ScaleInv sc = ::qs_fwht::compute_quant_scale<kRecipMul>(a, floor_s, kPostScale);
    StoreT::store_q8(b, row_off, (size_t)col_off, sc.inv, v0, v1, v2, v3, v4, v5, v6, v7);
    return sc.sv;
}

/// Single-owner block-256 quantize body called by `QuantB256R1Core`, `QuantSmallMB256Core`,
/// and `QuantB256GenericCore`.
template <typename InT, typename RotT, typename StoreT, bool kFoldScale = true, typename Bindings>
QS_DEVICE QS_FORCEINLINE void quant_b256_block(
    QS_CONST_REF(Bindings) b,
    size_t row_off,
    uint col_off,
    uint seg,
    uint m,
    uint m_rows,
    uint n_blocks,
    float floor_s,
    qs_u32 lane
) {
    float v0, v1, v2, v3, v4, v5, v6, v7;
    InT::load8(b, row_off, (size_t)col_off, v0, v1, v2, v3, v4, v5, v6, v7);
    const uint mask8 = (RotT::kHasRot != 0u) ? RotT::sign_mask8_for(col_off) : 0u;
    const float sv = transform_and_quant_b256<RotT, StoreT, kFoldScale>(
        b, row_off, col_off, mask8, floor_s, lane,
        v0, v1, v2, v3, v4, v5, v6, v7
    );
    if (lane == 0u) {
        StoreT::store_scale(b, seg, m, m_rows, n_blocks, sv);
    }
}

/// Register-resident per-segment slot for single-pass `QuantRowRfCore` (0 stack allocas).
template <qs_u32 RR>
struct RfRegSlot;

template <>
struct RfRegSlot<8u> {
    float4 lo;
    float4 hi;

    template <typename InT, typename RotT, bool kScaleNow, typename Bindings>
    QS_DEVICE QS_FORCEINLINE uint load_transform(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        uint col_off,
        qs_u32 lane
    ) {
        float v0, v1, v2, v3, v4, v5, v6, v7;
        InT::load8(b, row_off, (size_t)col_off, v0, v1, v2, v3, v4, v5, v6, v7);
        if constexpr (RotT::kHasRot != 0u) {
            const uint mask8 = RotT::sign_mask8_for(col_off);
            RotT::apply_sign_mask8(mask8, v0, v1, v2, v3, v4, v5, v6, v7);
            RotT::fwht256_unscaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);
            if constexpr (kScaleNow) {
                ::qs_fwht::scale_vec8(v0, v1, v2, v3, v4, v5, v6, v7, RotT::kInvSqrtH);
            }
        }
        lo = float4(v0, v1, v2, v3);
        hi = float4(v4, v5, v6, v7);
        return ::qs_fwht::absmax8_bits<RotT::kHasRot != 0u>(v0, v1, v2, v3, v4, v5, v6, v7);
    }

    template <typename StoreT, typename Bindings>
    QS_DEVICE QS_FORCEINLINE void store(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        uint col_off,
        float inv
    ) const {
        if constexpr (StoreT::kEmitRot) {
            StoreT::store_rot8(b, row_off, (size_t)col_off, lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w);
        }
        StoreT::store_q8(b, row_off, (size_t)col_off, inv, lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w);
    }
};

template <>
struct RfRegSlot<2u> {
    float2 v;

    template <typename InT, typename RotT, bool kScaleNow, typename Bindings>
    QS_DEVICE QS_FORCEINLINE uint load_transform(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        uint col_off,
        qs_u32 lane
    ) {
        float v0, v1;
        InT::load2(b, row_off, (size_t)col_off, v0, v1);
        if constexpr (RotT::kHasRot != 0u) {
            const uint mask2 = RotT::sign_mask2_for(col_off);
            RotT::apply_sign_mask2(mask2, v0, v1);
            RotT::fwht64_unscaled(v0, v1, lane);
            if constexpr (kScaleNow) {
                ::qs_fwht::scale_vec2(v0, v1, RotT::kInvSqrtH);
            }
        }
        v = float2(v0, v1);
        if constexpr (RotT::kHasRot != 0u) return as_type<uint>(metal::max(metal::abs(v0), metal::abs(v1)));
        return qs_absmax_bits_f32(qs_abs_bits_f32(v0), v1);
    }

    template <typename StoreT, typename Bindings>
    QS_DEVICE QS_FORCEINLINE void store(
        QS_CONST_REF(Bindings) b,
        size_t row_off,
        uint col_off,
        float inv
    ) const {
        if constexpr (StoreT::kEmitRot) {
            StoreT::store_rot2(b, row_off, (size_t)col_off, v.x, v.y);
        }
        StoreT::store_q2(b, row_off, (size_t)col_off, inv, v.x, v.y);
    }
};
#endif
} // namespace quant_b256_detail

/// 1-row-per-TG block-256 symmetric int8 quantizer (`turbonax_quant_*`, L127 K=2048, L782 K=1024,
/// and runtime-K `H in {0, 256}`, `EMIT_ROT in {0, 1}`).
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

        const qs_u32 k_dim = [&]() __attribute__((always_inline)) {
            if constexpr (RotT::kDim != 0u) return RotT::kDim; else return p.qs__op_k_dim;
        }();
        const qs_u32 n_blocks = [&]() __attribute__((always_inline)) {
            if constexpr (RotT::kDim != 0u) return RotT::kNumBlocks; else return k_dim >> 8u;
        }();
        const qs_u32 sgi = QS_HW_WARP_ID();
        const qs_u32 lane = QS_HW_LANE_ID();
        const qs_u32 m = QS_BLOCK_IDX_X();
        const qs_u32 seg = QS_BLOCK_IDX_Y() * 8u + sgi;
        if (seg >= n_blocks) return;
        const qs_u32 m_rows = p.qs__op_m_rows;
        if (m >= m_rows) return;

        quant_b256_detail::quant_b256_block<InT, RotT, StoreT>(
            b, (size_t)m * (size_t)k_dim, seg * 256u + lane * 8u,
            seg, m, m_rows, n_blocks, 1e-20f, lane
        );
#else
        (void)b; (void)p;
#endif
    }
};

/// 8-row-per-TG pipelined H=256 block-256 symmetric int8 quantizer (`turbonax_quant_fast_*`,
/// served L128 K=2048 and runtime-K `fn_const_params` `k_dim`, `EMIT_ROT in {0, 1}`).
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

        const qs_u32 k_dim = [&]() __attribute__((always_inline)) {
            if constexpr (RotT::kDim != 0u) return RotT::kDim; else return p.qs__op_k_dim;
        }();
        const qs_u32 n_blocks = [&]() __attribute__((always_inline)) {
            if constexpr (RotT::kDim != 0u) return RotT::kNumBlocks; else return k_dim >> 8u;
        }();
        constexpr qs_u32 RPT = 8u;
        const qs_u32 sgi = QS_HW_WARP_ID();
        const qs_u32 lane = QS_HW_LANE_ID();
        const qs_u32 seg = QS_BLOCK_IDX_Y() * 8u + sgi;
        if (seg >= n_blocks) return;
        const qs_u32 m_rows = p.qs__op_m_rows;
        const qs_u32 m_base = QS_BLOCK_IDX_X() * RPT;
        if (m_base >= m_rows) return;

        const uint col_off = seg * 256u + lane * 8u;
        const uint mask8 = RotT::sign_mask8_for(col_off);
        size_t row_off = (size_t)m_base * (size_t)k_dim;
        typename InT::RawT next_raw = InT::load_raw(b, row_off, (size_t)col_off);
        float sv_lanes = 0.0f;

        if constexpr (RotT::kDim != 0u) {
            // Preserve served fixed-K=2048 (`quant_b256_fast_bf16`, L128) byte-identical AIR.
            #pragma clang loop unroll(full)
            for (qs_u32 r = 0u; r < RPT; ++r) {
                const qs_u32 m = m_base + r;
                if (m >= m_rows) break;
                const typename InT::RawT cur_raw = next_raw;
                const size_t next_row_off = row_off + (size_t)k_dim;
                if (r + 1u < RPT && m + 1u < m_rows) {
                    next_raw = InT::load_raw(b, next_row_off, (size_t)col_off);
                }
                float v0, v1, v2, v3, v4, v5, v6, v7;
                InT::unpack_raw(cur_raw, v0, v1, v2, v3, v4, v5, v6, v7);
                const float sv = quant_b256_detail::transform_and_quant_b256<RotT, StoreT>(
                    b, row_off, col_off, mask8, 1e-20f, lane,
                    v0, v1, v2, v3, v4, v5, v6, v7
                );
                if (lane == r) sv_lanes = sv;
                row_off = next_row_off;
            }
        } else {
            // Runtime-K F3 fast path: unpack `next_raw` before prefetching row `r+1` (eliminates
            // live-range overlap of `cur_raw` + `next_raw` and the per-row `m >= m_rows` break)
            // and use `kRecipMul = true` (`precise::divide(1, sv) * 0.0625f`, 0-ULP identical).
            const qs_u32 rem_rows = m_rows - m_base;
            const qs_u32 n_iter = (rem_rows < RPT) ? rem_rows : RPT;
            for (qs_u32 r = 0u; r < n_iter; ++r) {
                float v0, v1, v2, v3, v4, v5, v6, v7;
                InT::unpack_raw(next_raw, v0, v1, v2, v3, v4, v5, v6, v7);
                const size_t next_row_off = row_off + (size_t)k_dim;
                if (r + 1u < n_iter) {
                    next_raw = InT::load_raw(b, next_row_off, (size_t)col_off);
                }
                const float sv = quant_b256_detail::transform_and_quant_b256<RotT, StoreT, true, true>(
                    b, row_off, col_off, mask8, 1e-20f, lane,
                    v0, v1, v2, v3, v4, v5, v6, v7
                );
                if (lane == r) sv_lanes = sv;
                row_off = next_row_off;
            }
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

/// 1-SG-per-(block, row) small-M H=256 quantizer with row-major scales (`tnx_quant_smallm_b256f_bf16`,
/// served L191 K=2048 and runtime-K `fn_const_params` `k_dim`).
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

        const qs_u32 k_dim = [&]() __attribute__((always_inline)) {
            if constexpr (RotT::kDim != 0u) return RotT::kDim; else return p.qs__op_k_dim;
        }();
        const qs_u32 n_blocks = [&]() __attribute__((always_inline)) {
            if constexpr (RotT::kDim != 0u) return RotT::kNumBlocks; else return k_dim >> 8u;
        }();
        const qs_u32 lane = QS_HW_LANE_ID();
        const qs_u32 seg = QS_BLOCK_IDX_X();
        const qs_u32 m = QS_BLOCK_IDX_Y();
        const qs_u32 m_rows = p.qs__op_m_rows;
        if (seg >= n_blocks || m >= m_rows) return;

        quant_b256_detail::quant_b256_block<InT, RotT, StoreT>(
            b, (size_t)m * (size_t)k_dim, seg * 256u + lane * 8u,
            seg, m, m_rows, n_blocks, 1e-20f, lane
        );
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

            const float a = qs_simd_absmax_f32(::qs_fwht::absmax8_bits<true>(v0, v1, v2, v3, v4, v5, v6, v7)) * 0.0625f;
            const ::qs_fwht::ScaleInv sc = ::qs_fwht::compute_quant_scale(a, FLOOR_S, 0.0625f);
            StoreT::store_q8(b, row_off, (size_t)col_off, sc.inv, v0, v1, v2, v3, v4, v5, v6, v7);
            if (lane == 0u) {
                StoreT::store_scale(b, seg, row, m_rows, N_BLOCKS, sc.sv);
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

        quant_b256_detail::quant_b256_block<InT, RotT, StoreT, false>(
            b, (size_t)m * (size_t)k_dim, seg * 256u + lane * 8u,
            seg, m, m_rows, n_blocks, p.qs__op_floor_s, lane
        );
#else
        (void)b; (void)p;
#endif
    }
};

/// Single-pass register-buffered row-scaled (`B = 0`) symmetric int8 quantizer (`QuantRowRfCore`).
/// Serves both `w8a8_quant.metal` `B == 0` (`NSG = 8`, `H in {0, 64, 256}`, `EMIT_ROT in {0, 1}`)
/// and `hint8_nax_narrow.metal` `SmallMRf` (`NSG = min(K / 256, 16)`, `H = 256`, `bf16`) in one body.
/// Uses `static_for` over `RfRegSlot<RR>` so every segment stays in SSA registers (0 stack allocas
/// up to `K = 16384`), and `k_dim` function-constant specialization dead-code-eliminates all unused
/// segments (`j * nsg >= nseg`).
struct QuantRowRfCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return Binding::store_t::kMaxNsg * 4u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) tg_smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename qs_quant_b256_unwrap_in<typename Binding::in_t>::loader_t InT;
        typedef typename qs_quant_b256_unwrap_in<typename Binding::in_t>::rot_t RotT;
        typedef typename Binding::store_t StoreT;

        constexpr qs_u32 kMaxNsg = StoreT::kMaxNsg;
        constexpr bool kDynNsg = StoreT::kDynamicNsg;
        constexpr qs_u32 RR = RotT::kRr;
        static_assert(!(StoreT::kEmitRot && RR != 8u), "QuantRowRfCore rotation emission requires RR == 8");
        constexpr qs_u32 SG = RR * 32u;
        constexpr qs_u32 kMaxSpg = (kMaxNsg == 16u) ? 4u : (64u / RR);
        constexpr float FLOOR_S = 1e-20f;

        const qs_u32 m_rows = p.qs__op_m_rows;
        const qs_u32 k_dim = p.qs__op_k_dim;
        const qs_u32 m = QS_BLOCK_IDX_X();
        if (m >= m_rows) return;

        const qs_u32 sgi = QS_HW_WARP_ID();
        const qs_u32 lane = QS_HW_LANE_ID();
        const qs_u32 nseg = (RR == 8u) ? (k_dim >> 8u) : (k_dim >> 6u);
        const qs_u32 nsg = kDynNsg ? ((nseg < kMaxNsg) ? nseg : kMaxNsg) : kMaxNsg;
        const size_t row_off = (size_t)m * (size_t)k_dim;

        quant_b256_detail::RfRegSlot<RR> slots[kMaxSpg];
        uint t = 0u; // bits of max |v|
        quant_b256_detail::static_for<0u, kMaxSpg>([&](qs_u32 j) __attribute__((always_inline)) {
            const qs_u32 seg = sgi + j * nsg;
            if (j * nsg < nseg && seg < nseg) {
                const uint col_off = seg * SG + lane * RR;
                t = metal::max(
                    t,
                    slots[j].template load_transform<InT, RotT, StoreT::kEmitRot>(b, row_off, col_off, lane)
                );
            }
        });

        constexpr float kPostScale = (StoreT::kEmitRot || RotT::kHasRot == 0u) ? 1.0f : RotT::kInvSqrtH;
        const qs_u32 active_nsg = (nseg < nsg) ? nseg : nsg;
        threadgroup float* red = reinterpret_cast<threadgroup float*>(tg_smem);
        if (sgi < active_nsg) {
            const float sg_abs = qs_simd_absmax_f32(t);
            const float sg_max = (kPostScale == 1.0f) ? sg_abs : (sg_abs * kPostScale);
            if (lane == 0u) red[sgi] = sg_max;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (sgi >= active_nsg) return;

        uint row_bits = 0u;
        quant_b256_detail::static_for<0u, kMaxNsg>([&](qs_u32 i) __attribute__((always_inline)) {
            if (i < active_nsg) row_bits = qs_absmax_bits_f32(row_bits, red[i]);
        });
        const float a_row = as_type<float>(row_bits);
        // QuantRowRfCore symmetric scale
        const ::qs_fwht::ScaleInv sc_row = ::qs_fwht::compute_quant_scale(a_row, FLOOR_S, kPostScale);
        const float s_row = sc_row.sv;
        const float inv_row = sc_row.inv;

        quant_b256_detail::static_for<0u, kMaxSpg>([&](qs_u32 j) __attribute__((always_inline)) {
            const qs_u32 seg = sgi + j * nsg;
            if (j * nsg < nseg && seg < nseg) {
                const uint col_off = seg * SG + lane * RR;
                slots[j].template store<StoreT>(b, row_off, col_off, inv_row);
            }
        });
        if (sgi == 0u && lane == 0u) {
            StoreT::store_row_scale(b, m, s_row);
        }
#else
        (void)b; (void)p; (void)tg_smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QUANT_B256_CORE_QKH_HPP
