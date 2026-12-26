// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 H=256 FWHT Rotation Core (`Hint8RotCore`).
//
// Exact 0-ULP equivalence with verbatim `src/w8a8/hint8_gemv.metal` (`HINT8_STEP == 1`,
// `tnx_hint8_rot_bf16`, `H_BLK=256`, `INVB=0x3D800000`, `OT=bfloat16|float16|float32`):
//   - Covers recorded served rows L5 (45,625 calls, bf16), L90 (908 calls, f16), L194 (80 calls, f32).
//   - Compile-time `K` via `RotT::kDim` (zero 64-bit runtime multiplies, zero SplitMix64 fallback).
//   - Zero threadgroup memory (`smem_bytes() == 0`), zero barriers, zero stack allocas.

#ifndef QS_HINT8_ROT_CORE_QKH_HPP
#define QS_HINT8_ROT_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_cores {

template <typename T>
struct qs_hint8_rot_unwrap_in {
    typedef T loader_t;
    typedef ::qs_hooks::QuantFwht256K2048Hook rot_t;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_hint8_rot_unwrap_in<::QsChain<Pro, Mid, Epi>> {
    typedef Mid loader_t;
    typedef Epi rot_t;
};

struct Hint8RotCore {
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
        typedef typename qs_hint8_rot_unwrap_in<typename Binding::in_t>::loader_t InT;
        typedef typename qs_hint8_rot_unwrap_in<typename Binding::in_t>::rot_t RotT;
        typedef typename Binding::store_t StoreT;

        if constexpr (RotT::kHBlk == 256u) {
            if constexpr (RotT::kDim != 0u) {
                constexpr qs_u32 K_DIM = RotT::kDim;
                constexpr qs_u32 N_BLOCKS = RotT::kNumBlocks;
                const qs_u32 sgi = QS_HW_WARP_ID();
                const qs_u32 lane = QS_HW_LANE_ID();
                const qs_u32 seg = QS_BLOCK_IDX_X() * 4u + sgi;
                const qs_u32 m = QS_BLOCK_IDX_Y();
                if (seg >= N_BLOCKS || m >= p.qs__op_m_rows) return;

                const size_t row_off = (size_t)m * (size_t)K_DIM;
                const uint col_off = seg * 256u + lane * 8u;

                float v0, v1, v2, v3, v4, v5, v6, v7;
                InT::load8(b, row_off, (size_t)col_off, v0, v1, v2, v3, v4, v5, v6, v7);
                const uint mask8 = RotT::sign_mask8_for(col_off);
                RotT::apply_sign_mask8(mask8, v0, v1, v2, v3, v4, v5, v6, v7);
                RotT::fwht256_scaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);
                StoreT::store8(b, row_off, (size_t)col_off, v0, v1, v2, v3, v4, v5, v6, v7);
            } else {
                const qs_u32 k_dim = p.qs__op_k_dim;
                const qs_u32 n_blocks = k_dim >> 8u;
                const qs_u32 sgi = QS_HW_WARP_ID();
                const qs_u32 lane = QS_HW_LANE_ID();
                const qs_u32 seg = QS_BLOCK_IDX_X() * 4u + sgi;
                const qs_u32 m = QS_BLOCK_IDX_Y();
                if (seg >= n_blocks || m >= p.qs__op_m_rows) return;

                const size_t row_off = (size_t)m * (size_t)k_dim;
                const uint col_off = seg * 256u + lane * 8u;

                float v0, v1, v2, v3, v4, v5, v6, v7;
                InT::load8(b, row_off, (size_t)col_off, v0, v1, v2, v3, v4, v5, v6, v7);
                const uint mask8 = RotT::sign_mask8_for(col_off);
                RotT::apply_sign_mask8(mask8, v0, v1, v2, v3, v4, v5, v6, v7);
                RotT::fwht256_scaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);
                StoreT::store8(b, row_off, (size_t)col_off, v0, v1, v2, v3, v4, v5, v6, v7);
            }
        } else {
            // H_BLK in {64, 128} (`RR = 2` or `4`): exact 0-ULP match to `src/w8a8/hint8_gemv.metal` STEP 1
            typedef typename RotT::Impl RotImpl;
            constexpr qs_u32 H_BLK = RotImpl::kHBlk;
            constexpr qs_u32 RR = RotImpl::kRR;
            const qs_u32 k_dim = p.qs__op_k_dim;
            const qs_u32 nb = k_dim / H_BLK;
            const qs_u32 sgi = QS_HW_WARP_ID();
            const qs_u32 lane = QS_HW_LANE_ID();
            const qs_u32 seg = QS_BLOCK_IDX_X() * 4u + sgi;
            const qs_u32 m = QS_BLOCK_IDX_Y();
            if (seg >= nb || m >= p.qs__op_m_rows) return;

            const size_t row_off = (size_t)m * (size_t)k_dim;
            const uint col_off = seg * H_BLK + lane * RR;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            InT::loadN(b, row_off, (size_t)col_off, RR, v0, v1, v2, v3);
            RotImpl::apply_sign_n(col_off, v0, v1, v2, v3);
            RotImpl::fwht_scaled_n(v0, v1, v2, v3, lane);
            StoreT::storeN(b, row_off, (size_t)col_off, RR, v0, v1, v2, v3);
        }
#else
        (void)b; (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_HINT8_ROT_CORE_QKH_HPP
