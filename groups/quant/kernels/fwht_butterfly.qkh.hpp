// SPDX-License-Identifier: Apache-2.0
// Single-owner Apple Metal 4.0 Radix-2 FWHT Butterfly (`qs_fwht::butterfly_unscaled`).
//
// Shared by all FWHT kernels across `turbonax_quant`, `turbonax_nax_int8`, and `turbonax_dense_int8`
// (H in {32, 64, 128, 256}, RR in {1, 2, 4, 8} elements per lane, zero stack allocas, zero SMEM).
// When `kFixedH > 0`, every stage condition folds to a compile-time constant.

#ifndef QS_QUANT_FWHT_BUTTERFLY_QKH_HPP
#define QS_QUANT_FWHT_BUTTERFLY_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>

namespace qs_fwht {

template <int RR, int kFixedH = 0>
static QS_DEVICE QS_FORCEINLINE void butterfly_unscaled(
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
    auto shuf = [&](ushort lb) __attribute__((always_inline)) {
        const bool hi = (lane & (qs_u32)lb) != 0u;
        { const float o0 = metal::simd_shuffle_xor(v0, lb); v0 = hi ? (o0 - v0) : (v0 + o0); }
        if constexpr (RR >= 2) { const float o1 = metal::simd_shuffle_xor(v1, lb); v1 = hi ? (o1 - v1) : (v1 + o1); }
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
    if ((kFixedH >= RR * 2)  || (RR * 1  < H)) shuf(1u);
    if ((kFixedH >= RR * 4)  || (RR * 2  < H)) shuf(2u);
    if ((kFixedH >= RR * 8)  || (RR * 4  < H)) shuf(4u);
    if ((kFixedH >= RR * 16) || (RR * 8  < H)) shuf(8u);
    if ((kFixedH >= RR * 32) || (RR * 16 < H)) shuf(16u);
}

/// Pack 8 floats quantized by `inv` into `uint2` (`char4, char4`, symmetric [-127, 127]).
static QS_DEVICE QS_FORCEINLINE uint2 pack_q8_u2(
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

/// Single-owner B256F sign-flip + scaled FWHT-256 + symmetric int8 quantizer (`QuantSmallMB256Core`
/// and `DenseInt8NarrowCore` fused path). Returns packed 8x int8 (`uint2`) and block scale `sv_out`.
static QS_DEVICE QS_FORCEINLINE uint2 rot_quant_b256_u2(
    uint mask8,
    qs_u32 lane,
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7,
    thread float& sv_out
) {
    v0 = as_type<float>(as_type<uint>(v0) ^ ((mask8 & 1u) << 31u));
    v1 = as_type<float>(as_type<uint>(v1) ^ (((mask8 >> 1u) & 1u) << 31u));
    v2 = as_type<float>(as_type<uint>(v2) ^ (((mask8 >> 2u) & 1u) << 31u));
    v3 = as_type<float>(as_type<uint>(v3) ^ (((mask8 >> 3u) & 1u) << 31u));
    v4 = as_type<float>(as_type<uint>(v4) ^ (((mask8 >> 4u) & 1u) << 31u));
    v5 = as_type<float>(as_type<uint>(v5) ^ (((mask8 >> 5u) & 1u) << 31u));
    v6 = as_type<float>(as_type<uint>(v6) ^ (((mask8 >> 6u) & 1u) << 31u));
    v7 = as_type<float>(as_type<uint>(v7) ^ (((mask8 >> 7u) & 1u) << 31u));
    butterfly_unscaled<8, 256>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
    const float inv_s256 = as_type<float>(0x3D800000u);
    v0 *= inv_s256; v1 *= inv_s256; v2 *= inv_s256; v3 *= inv_s256;
    v4 *= inv_s256; v5 *= inv_s256; v6 *= inv_s256; v7 *= inv_s256;
    float t = 0.0f;
    t = metal::max(t, metal::abs(v0)); t = metal::max(t, metal::abs(v1));
    t = metal::max(t, metal::abs(v2)); t = metal::max(t, metal::abs(v3));
    t = metal::max(t, metal::abs(v4)); t = metal::max(t, metal::abs(v5));
    t = metal::max(t, metal::abs(v6)); t = metal::max(t, metal::abs(v7));
    const float a = metal::simd_max(t);
    const float sv = metal::max(metal::precise::divide(a, 127.0f), 1e-20f);
    sv_out = sv;
    return pack_q8_u2(metal::precise::divide(1.0f, sv), v0, v1, v2, v3, v4, v5, v6, v7);
}

} // namespace qs_fwht

#endif // defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#endif // QS_QUANT_FWHT_BUTTERFLY_QKH_HPP
