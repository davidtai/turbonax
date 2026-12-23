// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 H=256 FWHT Rotation Core (`Hint8RotCore`).
//
// Exact 0-ULP equivalence with verbatim `src/w8a8/hint8_gemv.metal` (`HINT8_STEP == 1`,
// `tnx_hint8_rot_bf16`, `H_BLK=256`, `INVB=0x3D800000`, `OT=bfloat16|float16|float32`):
//   - Covers recorded served rows L5 (45,625 calls, bf16), L90 (908 calls, f16), L194 (80 calls, f32).
//   - Zero threadgroup memory (`smem_bytes() == 0`), zero barriers, zero stack allocas.
//   - Grid: `(ceil((K / 256) / 4), M, 1)` threadgroups, Threadgroup: `(128, 1, 1)` (4 simdgroups).
//   - Swappable KGDAG slots (zero direct buffer accesses in core):
//       `Binding::in_t` mid      (`QuantBf16Vec8Loader`)
//       `Binding::in_t` epilogue (`QuantFwht256Hook`)
//       `Binding::store_t`       (`RotOutBf16Store` | `RotOutF16Store` | `RotOutF32Store`)

#ifndef QS_HINT8_ROT_CORE_QKH_HPP
#define QS_HINT8_ROT_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_cores {

template <typename T>
struct qs_hint8_rot_unwrap_in {
    typedef T loader_t;
    typedef ::qs_hooks::QuantFwht256Hook rot_t;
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

        const qs_u32 sgi = QS_HW_WARP_ID();
        const qs_u32 lane = QS_HW_LANE_ID();
        const qs_u32 m_rows = p.qs__op_m_rows;
        const qs_u32 k_dim = p.qs__op_k_dim;
        const qs_u32 nb = k_dim >> 8u;
        const qs_u32 seg = QS_BLOCK_IDX_X() * 4u + sgi;
        const qs_u32 m = QS_BLOCK_IDX_Y();
        if (seg >= nb || m >= m_rows) return;

        const size_t row_off = (size_t)m * (size_t)k_dim;
        const size_t col_off = (size_t)(seg * 256u + lane * 8u);

        float v0, v1, v2, v3, v4, v5, v6, v7;
        InT::load8(b, row_off, col_off, v0, v1, v2, v3, v4, v5, v6, v7);
        const uint mask8 = RotT::sign_mask8_for(col_off, k_dim);
        RotT::apply_sign_mask8(mask8, v0, v1, v2, v3, v4, v5, v6, v7);
        RotT::fwht256_scaled(v0, v1, v2, v3, v4, v5, v6, v7, lane);
        StoreT::store8(b, row_off, col_off, v0, v1, v2, v3, v4, v5, v6, v7);
#else
        (void)b; (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_HINT8_ROT_CORE_QKH_HPP
