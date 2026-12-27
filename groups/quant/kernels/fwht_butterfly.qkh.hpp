// SPDX-License-Identifier: Apache-2.0
// Single-owner radix-2 FWHT butterfly primitive (`qs_fwht::butterfly_unscaled`) shared across
// `groups/nax_int8/` (`Fwht256RowCore`, `Hint8FusedRotGemvCore`) and `groups/quant/`.
// Supports `H in {32, 64, 128, 256}` with `RR = H / 32` scalar SSA registers (zero allocas).

#ifndef QS_QUANT_FWHT_BUTTERFLY_QKH_HPP
#define QS_QUANT_FWHT_BUTTERFLY_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>

namespace qs_fwht {

/// Single-owner radix-2 FWHT butterfly (`H in {32, 64, 128, 256}`, `RR = H / 32`, zero allocas).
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

} // namespace qs_fwht
#endif

#endif // QS_QUANT_FWHT_BUTTERFLY_QKH_HPP
