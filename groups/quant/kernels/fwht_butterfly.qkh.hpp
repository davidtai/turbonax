// SPDX-License-Identifier: Apache-2.0
// Single-owner Apple Metal 4.0 Radix-2 FWHT Butterfly & Symmetric Int8 Quant Helpers.
//
// Sole owner of radix-2 FWHT butterfly stages across `turbonax_quant` (and future groups):
//   - `qs_fwht::butterfly_unscaled<RR, kFixedH>`: 3 local stages + 5 simdgroup shuffle stages,
//     parameterized by elements-per-lane `RR in {1, 2, 4, 8}` and compile-time `kFixedH`
//     (0 = runtime `h_val`; `64` or `256` folds every stage guard at compile time).
//   - `qs_fwht::apply_sign_mask8` / `apply_sign_mask2`: branchless IEEE-754 sign-bit XOR.
//   - `qs_fwht::pack_q8_u2`: symmetric `[-127, 127]` `rint` + `clamp` packing into `uint2`.
//   - `qs_fwht::rot_quant_b256_u2`: single-owner fused sign + FWHT-256 + symmetric int8 pack.
//
// Zero threadgroup memory, zero barriers, zero stack allocas.

#ifndef QS_QUANT_FWHT_BUTTERFLY_QKH_HPP
#define QS_QUANT_FWHT_BUTTERFLY_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>

namespace qs_fwht {

QS_DEVICE QS_FORCEINLINE void apply_sign_mask2(
    uint mask2,
    thread float& v0,
    thread float& v1
) {
    v0 = as_type<float>(as_type<uint>(v0) ^ ((mask2 & 1u) << 31u));
    v1 = as_type<float>(as_type<uint>(v1) ^ (((mask2 >> 1u) & 1u) << 31u));
}

QS_DEVICE QS_FORCEINLINE void apply_sign_mask8(
    uint mask8,
    thread float& v0,
    thread float& v1,
    thread float& v2,
    thread float& v3,
    thread float& v4,
    thread float& v5,
    thread float& v6,
    thread float& v7
) {
    v0 = as_type<float>(as_type<uint>(v0) ^ ((mask8 & 1u) << 31u));
    v1 = as_type<float>(as_type<uint>(v1) ^ (((mask8 >> 1u) & 1u) << 31u));
    v2 = as_type<float>(as_type<uint>(v2) ^ (((mask8 >> 2u) & 1u) << 31u));
    v3 = as_type<float>(as_type<uint>(v3) ^ (((mask8 >> 3u) & 1u) << 31u));
    v4 = as_type<float>(as_type<uint>(v4) ^ (((mask8 >> 4u) & 1u) << 31u));
    v5 = as_type<float>(as_type<uint>(v5) ^ (((mask8 >> 5u) & 1u) << 31u));
    v6 = as_type<float>(as_type<uint>(v6) ^ (((mask8 >> 6u) & 1u) << 31u));
    v7 = as_type<float>(as_type<uint>(v7) ^ (((mask8 >> 7u) & 1u) << 31u));
}

template <int RR, int kFixedH = 0>
QS_DEVICE QS_FORCEINLINE void butterfly_unscaled(
    thread float& v0,
    thread float& v1,
    thread float& v2,
    thread float& v3,
    thread float& v4,
    thread float& v5,
    thread float& v6,
    thread float& v7,
    qs_u32 lane,
    int h_val = kFixedH
) {
    static_assert(RR == 1 || RR == 2 || RR == 4 || RR == 8, "RR must be 1, 2, 4, or 8");
    const int H = (kFixedH > 0) ? kFixedH : h_val;

    // Local butterfly stages (bit = 1, 2, 4)
    if constexpr (RR >= 2) {
        if ((kFixedH >= 2) || (1 < H)) {
            const float t0 = v0 + v1; const float t1 = v0 - v1;
            v0 = t0; v1 = t1;
            if constexpr (RR >= 4) {
                const float t2 = v2 + v3; const float t3 = v2 - v3;
                v2 = t2; v3 = t3;
            }
            if constexpr (RR == 8) {
                const float t4 = v4 + v5; const float t5 = v4 - v5;
                const float t6 = v6 + v7; const float t7 = v6 - v7;
                v4 = t4; v5 = t5; v6 = t6; v7 = t7;
            }
        }
    }
    if constexpr (RR >= 4) {
        if ((kFixedH >= 4) || (2 < H)) {
            const float t0 = v0 + v2; const float t2 = v0 - v2;
            const float t1 = v1 + v3; const float t3 = v1 - v3;
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
            if constexpr (RR == 8) {
                const float t4 = v4 + v6; const float t6 = v4 - v6;
                const float t5 = v5 + v7; const float t7 = v5 - v7;
                v4 = t4; v5 = t5; v6 = t6; v7 = t7;
            }
        }
    }
    if constexpr (RR == 8) {
        if ((kFixedH >= 8) || (4 < H)) {
            const float t0 = v0 + v4; const float t4 = v0 - v4;
            const float t1 = v1 + v5; const float t5 = v1 - v5;
            const float t2 = v2 + v6; const float t6 = v2 - v6;
            const float t3 = v3 + v7; const float t7 = v3 - v7;
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
            v4 = t4; v5 = t5; v6 = t6; v7 = t7;
        }
    }

    // 5 simdgroup shuffle stages (lb = 1, 2, 4, 8, 16; stride = RR * lb)
    auto shuf_stage = [&](ushort lb) __attribute__((always_inline)) {
        const bool hi = (lane & (qs_u32)lb) != 0u;
        { const float o0 = metal::simd_shuffle_xor(v0, lb); v0 = hi ? (o0 - v0) : (v0 + o0); }
        if constexpr (RR >= 2) {
            const float o1 = metal::simd_shuffle_xor(v1, lb); v1 = hi ? (o1 - v1) : (v1 + o1);
        }
        if constexpr (RR >= 4) {
            { const float o2 = metal::simd_shuffle_xor(v2, lb); v2 = hi ? (o2 - v2) : (v2 + o2); }
            { const float o3 = metal::simd_shuffle_xor(v3, lb); v3 = hi ? (o3 - v3) : (v3 + o3); }
        }
        if constexpr (RR == 8) {
            { const float o4 = metal::simd_shuffle_xor(v4, lb); v4 = hi ? (o4 - v4) : (v4 + o4); }
            { const float o5 = metal::simd_shuffle_xor(v5, lb); v5 = hi ? (o5 - v5) : (v5 + o5); }
            { const float o6 = metal::simd_shuffle_xor(v6, lb); v6 = hi ? (o6 - v6) : (v6 + o6); }
            { const float o7 = metal::simd_shuffle_xor(v7, lb); v7 = hi ? (o7 - v7) : (v7 + o7); }
        }
    };
    if ((kFixedH >= RR * 2)  || (RR * 1  < H)) shuf_stage(1u);
    if ((kFixedH >= RR * 4)  || (RR * 2  < H)) shuf_stage(2u);
    if ((kFixedH >= RR * 8)  || (RR * 4  < H)) shuf_stage(4u);
    if ((kFixedH >= RR * 16) || (RR * 8  < H)) shuf_stage(8u);
    if ((kFixedH >= RR * 32) || (RR * 16 < H)) shuf_stage(16u);
}

template <int kFixedH>
QS_DEVICE QS_FORCEINLINE void butterfly_unscaled_r2(
    thread float& v0,
    thread float& v1,
    qs_u32 lane
) {
    float d = 0.0f;
    butterfly_unscaled<2, kFixedH>(v0, v1, d, d, d, d, d, d, lane);
}

QS_DEVICE QS_FORCEINLINE float max_abs8(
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

/// Pack 8 floats quantized by `inv` into `uint2` (`char4, char4`, symmetric `[-127, 127]`).
QS_DEVICE QS_FORCEINLINE uint2 pack_q8_u2(
    float inv,
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7
) {
    const char4 q0(
        char(metal::clamp(metal::rint(v0 * inv), -127.0f, 127.0f)),
        char(metal::clamp(metal::rint(v1 * inv), -127.0f, 127.0f)),
        char(metal::clamp(metal::rint(v2 * inv), -127.0f, 127.0f)),
        char(metal::clamp(metal::rint(v3 * inv), -127.0f, 127.0f))
    );
    const char4 q1(
        char(metal::clamp(metal::rint(v4 * inv), -127.0f, 127.0f)),
        char(metal::clamp(metal::rint(v5 * inv), -127.0f, 127.0f)),
        char(metal::clamp(metal::rint(v6 * inv), -127.0f, 127.0f)),
        char(metal::clamp(metal::rint(v7 * inv), -127.0f, 127.0f))
    );
    return uint2(as_type<uint>(q0), as_type<uint>(q1));
}

/// Single-owner B256F sign-flip + unscaled FWHT-256 + folded-0.0625f scale + symmetric int8 pack.
QS_DEVICE QS_FORCEINLINE uint2 rot_quant_b256_u2(
    uint mask8,
    qs_u32 lane,
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7,
    thread float& sv_out,
    float floor_s = 1e-20f
) {
    apply_sign_mask8(mask8, v0, v1, v2, v3, v4, v5, v6, v7);
    butterfly_unscaled<8, 256>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
    const float a = metal::simd_max(max_abs8(v0, v1, v2, v3, v4, v5, v6, v7)) * 0.0625f;
    const float sv = metal::max(metal::precise::divide(a, 127.0f), floor_s);
    sv_out = sv;
    return pack_q8_u2(metal::precise::divide(0.0625f, sv), v0, v1, v2, v3, v4, v5, v6, v7);
}

} // namespace qs_fwht

#endif // defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#endif // QS_QUANT_FWHT_BUTTERFLY_QKH_HPP
