// SPDX-License-Identifier: Apache-2.0
// Single-owner Apple Metal 4.0 Radix-2 FWHT Butterfly & Symmetric Int8 Quant Helpers.
//
// Shared across `groups/nax_int8/` (`Fwht256RowCore`, `Hint8FusedRotGemvCore`) and `groups/quant/`.
// Supports `H in {32, 64, 128, 256}` with `RR = H / 32` scalar SSA registers (zero stack allocas):
//   - `qs_fwht::butterfly_unscaled<RR, kFixedH>`: 3 local + 5 shuffle stages.
//   - `qs_fwht::apply_sign_mask8` / `apply_sign_mask8_neg` / `apply_sign_mask2`: sign-bit flips.
//   - `qs_fwht::scale_vec8` / `scale_vec2`: 1/sqrt(H) scaling loop (single owner).
//   - `qs_fwht::absmax8_bits`: lane max-abs reduction on the bits, keeps NaN and Inf (single owner).
//   - `qs_fwht::compute_quant_scale`: symmetric `sv = max(a/127, floor)` + `inv`.
//   - `qs_fwht::pack_q8_elem` / `pack_q8_u2`: symmetric `[-127, 127]` `rint` + `clamp`.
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

/// Predicated IEEE-754 sign-bit flip (`fneg`) for F3 runtime-K LUT kernels: bit-identical to
/// `apply_sign_mask8` on all finite, +/-0, Inf, and NaN inputs without 23 scalar shift/and/xor ops.
QS_DEVICE QS_FORCEINLINE void apply_sign_mask8_neg(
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
    if (mask8 & 1u) v0 = -v0;
    if (mask8 & 2u) v1 = -v1;
    if (mask8 & 4u) v2 = -v2;
    if (mask8 & 8u) v3 = -v3;
    if (mask8 & 16u) v4 = -v4;
    if (mask8 & 32u) v5 = -v5;
    if (mask8 & 64u) v6 = -v6;
    if (mask8 & 128u) v7 = -v7;
}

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

template <int kFixedH>
QS_DEVICE QS_FORCEINLINE void butterfly_unscaled_r2(
    thread float& v0,
    thread float& v1,
    qs_u32 lane
) {
    float d = 0.0f;
    butterfly_unscaled<2, kFixedH>(v0, v1, d, d, d, d, d, d, lane);
}

QS_DEVICE QS_FORCEINLINE void scale_vec2(
    thread float& v0,
    thread float& v1,
    float s
) {
    v0 *= s;
    v1 *= s;
}

QS_DEVICE QS_FORCEINLINE void scale_vec8(
    thread float& v0,
    thread float& v1,
    thread float& v2,
    thread float& v3,
    thread float& v4,
    thread float& v5,
    thread float& v6,
    thread float& v7,
    float s
) {
    v0 *= s;
    v1 *= s;
    v2 *= s;
    v3 *= s;
    v4 *= s;
    v5 *= s;
    v6 *= s;
    v7 *= s;
}

/// Bits of `max |v|` over the lane's 8 values (`qs_nonfinite.h`): a NaN or an Inf in any of them wins.
/// `kRotated`: the values come out of the Hadamard rotation, which adds and subtracts every value of the block. One
/// NaN there makes all of them NaN, so the float max has nothing finite to prefer; it must not start at 0. An Inf
/// leaves only Inf and NaN. The float max takes `|v|` for free, the uint max needs a mask for each value.
template <bool kRotated>
QS_DEVICE QS_FORCEINLINE uint absmax8_bits(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7
) {
    if constexpr (kRotated) {
        float f = metal::max(metal::abs(v0), metal::abs(v1));
        f = metal::max(f, metal::abs(v2));
        f = metal::max(f, metal::abs(v3));
        f = metal::max(f, metal::abs(v4));
        f = metal::max(f, metal::abs(v5));
        f = metal::max(f, metal::abs(v6));
        f = metal::max(f, metal::abs(v7));
        return as_type<uint>(f);
    }
    uint t = qs_abs_bits_f32(v0);
    t = qs_absmax_bits_f32(t, v1);
    t = qs_absmax_bits_f32(t, v2);
    t = qs_absmax_bits_f32(t, v3);
    t = qs_absmax_bits_f32(t, v4);
    t = qs_absmax_bits_f32(t, v5);
    t = qs_absmax_bits_f32(t, v6);
    t = qs_absmax_bits_f32(t, v7);
    return t;
}

struct ScaleInv {
    float sv;
    float inv;
};

/// Single-owner symmetric int8 scale + inverse (`sv = max(a / 127, floor_s)`, `inv = num / sv`).
/// A NaN or Inf in `a` stays in `sv`; the floor must be a positive normal number.
/// When `kRecipMul == true` and `num` is an exact power of 2 (e.g. `1/sqrt(256) = 0.0625f`),
/// computes `precise::divide(1.0f, sv) * num` (bit-identical for all `sv >= 1e-20f`, avoiding a
/// general software FP division in favor of reciprocal + power-of-2 exponent adjust).
template <bool kRecipMul = false>
QS_DEVICE QS_FORCEINLINE ScaleInv compute_quant_scale(float a, float floor_s, float num) {
    ScaleInv out;
    out.sv = qs_floor_scale_f32(metal::precise::divide(a, 127.0f), floor_s);
    if constexpr (kRecipMul) {
        const float r = metal::precise::divide(1.0f, out.sv);
        out.inv = (num == 1.0f) ? r : (r * num);
    } else {
        out.inv = metal::precise::divide(num, out.sv);
    }
    return out;
}

/// Single-owner scalar symmetric `[-127, 127]` `rint` + `clamp` to `int8_t`.
QS_DEVICE QS_FORCEINLINE char pack_q8_elem(float v, float inv) {
    return char(metal::clamp(metal::rint(v * inv), -127.0f, 127.0f));
}

/// Pack 8 floats quantized by `inv` into `uint2` (`char4, char4`, symmetric `[-127, 127]`).
QS_DEVICE QS_FORCEINLINE uint2 pack_q8_u2(
    float inv,
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7
) {
    const char4 q0(
        pack_q8_elem(v0, inv),
        pack_q8_elem(v1, inv),
        pack_q8_elem(v2, inv),
        pack_q8_elem(v3, inv)
    );
    const char4 q1(
        pack_q8_elem(v4, inv),
        pack_q8_elem(v5, inv),
        pack_q8_elem(v6, inv),
        pack_q8_elem(v7, inv)
    );
    return uint2(as_type<uint>(q0), as_type<uint>(q1));
}

} // namespace qs_fwht

#endif // defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#endif // QS_QUANT_FWHT_BUTTERFLY_QKH_HPP
