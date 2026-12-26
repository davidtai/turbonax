// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 FWHT Rotation Core (`Hint8RotCore`, H=256 and H=64).
//
// Exact 0-ULP equivalence with verbatim `src/w8a8/hint8_gemv.metal` (`HINT8_STEP == 1`,
// `tnx_hint8_rot_bf16`, `H_BLK in {64, 256}`, `OT = bfloat16 | float16 | float32`):
//   - Covers served rows L5 (bf16), L90 (f16), L194 (f32) with compile-time `K=2048`
//     (zero 64-bit runtime multiplies, byte-identical AIR), generic runtime-K `H=256`,
//     and Inkling 2 `H=64` in one parameterized body over `RR = RotT::kRr`.
//   - Zero threadgroup memory (`smem_bytes() == 0`), zero barriers, zero stack allocas.

#ifndef QS_HINT8_ROT_CORE_QKH_HPP
#define QS_HINT8_ROT_CORE_QKH_HPP

#include "quant/fwht_butterfly.qkh.hpp"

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

        constexpr qs_u32 RR = RotT::kRr;
        constexpr qs_u32 H_BLK = RotT::kH;
        const qs_u32 k_dim = [&]() __attribute__((always_inline)) {
            if constexpr (RotT::kDim != 0u) return RotT::kDim; else return p.qs__op_k_dim;
        }();
        const qs_u32 n_blocks = [&]() __attribute__((always_inline)) {
            if constexpr (RotT::kDim != 0u) return RotT::kNumBlocks;
            else if constexpr (H_BLK == 256u) return k_dim >> 8u;
            else return k_dim >> 6u;
        }();

        const qs_u32 sgi = QS_HW_WARP_ID();
        const qs_u32 lane = QS_HW_LANE_ID();
        const qs_u32 seg = QS_BLOCK_IDX_X() * 4u + sgi;
        const qs_u32 m = QS_BLOCK_IDX_Y();
        if (seg >= n_blocks || m >= p.qs__op_m_rows) return;

        const size_t row_off = (size_t)m * (size_t)k_dim;
        const uint col_off = seg * H_BLK + lane * RR;

        if constexpr (RR == 8u) {
            float v0, v1, v2, v3, v4, v5, v6, v7;
            InT::load8(b, row_off, (size_t)col_off, v0, v1, v2, v3, v4, v5, v6, v7);
            const uint mask8 = RotT::sign_mask8_for(col_off);
            RotT::apply_sign_mask8(mask8, v0, v1, v2, v3, v4, v5, v6, v7);
            RotT::fwht256_scaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);
            StoreT::store8(b, row_off, (size_t)col_off, v0, v1, v2, v3, v4, v5, v6, v7);
        } else {
            float v0, v1;
            InT::load2(b, row_off, (size_t)col_off, v0, v1);
            const uint mask2 = RotT::sign_mask2_for(col_off);
            RotT::apply_sign_mask2(mask2, v0, v1);
            RotT::fwht64_scaled(v0, v1, lane);
            StoreT::store2(b, row_off, (size_t)col_off, v0, v1);
        }
#else
        (void)b; (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_HINT8_ROT_CORE_QKH_HPP
