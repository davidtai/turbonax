// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Retrofit HINT8 Weight Converters (`groups/quant/`).
//
// Single-pass GPU converters from packed 4-bit / 8-bit weight formats to HINT8
// (`I8-H<H>-B<H>F` block-scaled or `I8-H<H>-RF` full-row-scaled, `H in {64, 128, 256}`),
// 0-ULP bit-exact with `src/pack/retrofit.zig` + `w8a8_block_f64.quantize` and verbatim v1
// `src/w8a8/hint8_convert_bank.metal` & `src/w8a8/hint8_convert_linear.metal`:
//   - Swappable `.in` dequant loaders (all scalar-SSA, 0 stack allocas):
//       1. `ConvertNvfp4H{64,128,256}Loader`       (NVFP4 e2m1 nibbles + u8 e4m3 scales/16)
//       2. `ConvertMxfp8H{64,128,256}Loader`       (MXFP8 e4m3 bytes + u8 ue8m0 scales/32)
//       3. `ConvertAffine8Bf16H{64,128,256}Loader` (u8 codes + bf16 scales/biases per G)
//       4. `ConvertAffine8F16H{64,128,256}Loader`  (u8 codes + f16 scales/biases per G)
//   - Swappable `.store` hooks:
//       1. `ConvertBlockStore` (`Q [rows, K] i8`, `S [K/H, rows] f32` block-major)
//       2. `ConvertRowStore`   (`Q [rows, K] i8`, `S [rows] f32` per-row)
//   - Two composable KGDAG map cores:
//       1. `Hint8ConvertBlockCore` (0 SMEM, 0 barriers, 8 SGs/TG, 1 SG per `(row, seg)`)
//       2. `Hint8ConvertRowCore`   (16,416 B SMEM, 8 SGs/TG, adaptive 8/4/2/1 rows/TG for
//          `K <= 4096` and 2-pass for `4096 < K <= 65536`)

#ifndef QS_HINT8_CONVERT_CORE_QKH_HPP
#define QS_HINT8_CONVERT_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

/// Shared scalar-SSA SplitMix64 sign, radix-2 FWHT(`H in {64, 128, 256}`), and coalesced i8 store
/// helpers for `Hint8ConvertBlockCore` and `Hint8ConvertRowCore`. Kept inside a struct so unused
/// specializations never trigger `-Wunneeded-internal-declaration`.
struct Hint8ConvertMath {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE float splitmix64_sign(qs_u64 k_val) {
        ulong z = ulong(k_val) + 0x9E3779B97F4A7C15ul;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
        z = z ^ (z >> 31);
        return ((z & 1ul) == 0ul) ? 1.0f : -1.0f;
    }

    static QS_DEVICE QS_FORCEINLINE float e4m3_to_f32(uint b) {
        const uint ev = b & 127u;
        const ushort eu = ushort((ev << 7) | (((ev + 1u) >> 7) << 14) | (((b >> 7) & 1u) << 15));
        return float(half(as_type<half>(eu) * 256.0h));
    }

    static QS_DEVICE QS_FORCEINLINE float nvfp4_scale_e4m3(uint sb) {
        const uint sv = sb & 127u;
        const ushort su = ushort((sv << 7) | (((sv + 1u) >> 7) << 14) | (((sb >> 7) & 1u) << 15));
        return float(as_type<half>(su)) * 256.0f;
    }

    static QS_DEVICE QS_FORCEINLINE float e2m1_decode(uint c) {
        const uint mag = c & 7u;
        float v = 0.0f;
        switch (mag) {
            case 0u: v = 0.0f; break;
            case 1u: v = 0.5f; break;
            case 2u: v = 1.0f; break;
            case 3u: v = 1.5f; break;
            case 4u: v = 2.0f; break;
            case 5u: v = 3.0f; break;
            case 6u: v = 4.0f; break;
            default: v = 6.0f; break;
        }
        return ((c & 8u) != 0u) ? -v : v;
    }

    static QS_DEVICE QS_FORCEINLINE float ue8m0_to_f32(uint eb) {
        return as_type<float>((eb == 0u) ? 0x400000u : (eb << 23));
    }

    static QS_DEVICE QS_FORCEINLINE void butterfly_pair(thread float& a, thread float& b) {
        const float p = a;
        const float q = b;
        a = p + q;
        b = p - q;
    }

    static QS_DEVICE QS_FORCEINLINE void shuf_step(thread float& x, uint lane, ushort lb) {
        const float o = metal::simd_shuffle_xor(x, lb);
        x = ((lane & uint(lb)) != 0u) ? (o - x) : (x + o);
    }

    template <int RR>
    static QS_DEVICE QS_FORCEINLINE void fwht_scaled(
        thread float& v0, thread float& v1, thread float& v2, thread float& v3,
        thread float& v4, thread float& v5, thread float& v6, thread float& v7,
        uint lane
    ) {
        // Intra-lane butterflies
        butterfly_pair(v0, v1);
        if constexpr (RR >= 4) {
            butterfly_pair(v2, v3);
        }
        if constexpr (RR == 8) {
            butterfly_pair(v4, v5);
            butterfly_pair(v6, v7);
        }

        if constexpr (RR >= 4) {
            butterfly_pair(v0, v2);
            butterfly_pair(v1, v3);
        }
        if constexpr (RR == 8) {
            butterfly_pair(v4, v6);
            butterfly_pair(v5, v7);
            butterfly_pair(v0, v4);
            butterfly_pair(v1, v5);
            butterfly_pair(v2, v6);
            butterfly_pair(v3, v7);
        }

        // Cross-lane butterflies (5 stages for 32-lane simdgroup: lb = 1, 2, 4, 8, 16)
        #pragma clang loop unroll(full)
        for (ushort lb = 1u; lb < 32u; lb <<= 1) {
            shuf_step(v0, lane, lb);
            shuf_step(v1, lane, lb);
            if constexpr (RR >= 4) {
                shuf_step(v2, lane, lb);
                shuf_step(v3, lane, lb);
            }
            if constexpr (RR == 8) {
                shuf_step(v4, lane, lb);
                shuf_step(v5, lane, lb);
                shuf_step(v6, lane, lb);
                shuf_step(v7, lane, lb);
            }
        }

        // Exact 1 / sqrt(H) bit pattern matching `w8a8_block_f64.invSqrt(H)`
        constexpr uint INVB_BITS = (RR == 8) ? 0x3D800000u : ((RR == 4) ? 0x3DB504F3u : 0x3E000000u);
        const float invb = as_type<float>(INVB_BITS);
        v0 *= invb;
        v1 *= invb;
        if constexpr (RR >= 4) {
            v2 *= invb;
            v3 *= invb;
        }
        if constexpr (RR == 8) {
            v4 *= invb;
            v5 *= invb;
            v6 *= invb;
            v7 *= invb;
        }
    }

    template <int RR>
    static QS_DEVICE QS_FORCEINLINE float lane_absmax(
        float v0, float v1, float v2, float v3,
        float v4, float v5, float v6, float v7
    ) {
        float m = metal::max(metal::abs(v0), metal::abs(v1));
        if constexpr (RR >= 4) {
            m = metal::max(m, metal::abs(v2));
            m = metal::max(m, metal::abs(v3));
        }
        if constexpr (RR == 8) {
            m = metal::max(m, metal::abs(v4));
            m = metal::max(m, metal::abs(v5));
            m = metal::max(m, metal::abs(v6));
            m = metal::max(m, metal::abs(v7));
        }
        return m;
    }

    template <int RR>
    static QS_DEVICE QS_FORCEINLINE void store_q_seg(
        device qs_i8* q_out,
        size_t q_off,
        float inv,
        float v0, float v1, float v2, float v3,
        float v4, float v5, float v6, float v7
    ) {
        if constexpr (RR == 8) {
            const char4 c0 = char4(
                char(int(metal::clamp(metal::rint(v0 * inv), -127.0f, 127.0f))),
                char(int(metal::clamp(metal::rint(v1 * inv), -127.0f, 127.0f))),
                char(int(metal::clamp(metal::rint(v2 * inv), -127.0f, 127.0f))),
                char(int(metal::clamp(metal::rint(v3 * inv), -127.0f, 127.0f)))
            );
            const char4 c1 = char4(
                char(int(metal::clamp(metal::rint(v4 * inv), -127.0f, 127.0f))),
                char(int(metal::clamp(metal::rint(v5 * inv), -127.0f, 127.0f))),
                char(int(metal::clamp(metal::rint(v6 * inv), -127.0f, 127.0f))),
                char(int(metal::clamp(metal::rint(v7 * inv), -127.0f, 127.0f)))
            );
            *reinterpret_cast<device uint2*>(q_out + q_off) = uint2(as_type<uint>(c0), as_type<uint>(c1));
        } else if constexpr (RR == 4) {
            const char4 c0 = char4(
                char(int(metal::clamp(metal::rint(v0 * inv), -127.0f, 127.0f))),
                char(int(metal::clamp(metal::rint(v1 * inv), -127.0f, 127.0f))),
                char(int(metal::clamp(metal::rint(v2 * inv), -127.0f, 127.0f))),
                char(int(metal::clamp(metal::rint(v3 * inv), -127.0f, 127.0f)))
            );
            *reinterpret_cast<device uint*>(q_out + q_off) = as_type<uint>(c0);
        } else {
            const char2 c0 = char2(
                char(int(metal::clamp(metal::rint(v0 * inv), -127.0f, 127.0f))),
                char(int(metal::clamp(metal::rint(v1 * inv), -127.0f, 127.0f)))
            );
            *reinterpret_cast<device ushort*>(q_out + q_off) = as_type<ushort>(c0);
        }
    }
#endif
};

// ── 1. NVFP4 Dequant Loader (`w [rows, K/8] u32`, `sc [rows, K/16] u8` e4m3) ──

template <int H_VAL>
struct ConvertNvfp4LoaderImpl {
    QS_STATIC_CONSTEXPR int kH = H_VAL;
    QS_STATIC_CONSTEXPR int kRR = H_VAL / 32;
    static_assert(kRR == 2 || kRR == 4 || kRR == 8, "ConvertNvfp4Loader requires H in {64, 128, 256}");

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void dequant_and_sign(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        size_t row,
        uint k0,
        thread float& v0, thread float& v1, thread float& v2, thread float& v3,
        thread float& v4, thread float& v5, thread float& v6, thread float& v7
    ) {
        const size_t k_dim = size_t(p.qs__op_k_dim);
        const uint ww = b.qs__op_w[row * (k_dim >> 3) + size_t(k0 >> 3)];
        const uint sb = uint(b.qs__op_sc[row * (k_dim >> 4) + size_t(k0 >> 4)]);
        const float sc = Hint8ConvertMath::nvfp4_scale_e4m3(sb);
        const uint nib0 = k0 & 7u;
        v0 = (sc * Hint8ConvertMath::e2m1_decode(ww >> (4u * (nib0 + 0u)))) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 0u));
        v1 = (sc * Hint8ConvertMath::e2m1_decode(ww >> (4u * (nib0 + 1u)))) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 1u));
        if constexpr (kRR >= 4) {
            v2 = (sc * Hint8ConvertMath::e2m1_decode(ww >> (4u * (nib0 + 2u)))) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 2u));
            v3 = (sc * Hint8ConvertMath::e2m1_decode(ww >> (4u * (nib0 + 3u)))) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 3u));
        } else {
            v2 = 0.0f;
            v3 = 0.0f;
        }
        if constexpr (kRR == 8) {
            v4 = (sc * Hint8ConvertMath::e2m1_decode(ww >> (4u * (nib0 + 4u)))) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 4u));
            v5 = (sc * Hint8ConvertMath::e2m1_decode(ww >> (4u * (nib0 + 5u)))) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 5u));
            v6 = (sc * Hint8ConvertMath::e2m1_decode(ww >> (4u * (nib0 + 6u)))) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 6u));
            v7 = (sc * Hint8ConvertMath::e2m1_decode(ww >> (4u * (nib0 + 7u)))) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 7u));
        } else {
            v4 = 0.0f;
            v5 = 0.0f;
            v6 = 0.0f;
            v7 = 0.0f;
        }
    }
#endif
};

// ── 2. MXFP8 Dequant Loader (`w [rows, K/4] u32`, `sc [rows, K/32] u8` ue8m0) ──

template <int H_VAL>
struct ConvertMxfp8LoaderImpl {
    QS_STATIC_CONSTEXPR int kH = H_VAL;
    QS_STATIC_CONSTEXPR int kRR = H_VAL / 32;
    static_assert(kRR == 2 || kRR == 4 || kRR == 8, "ConvertMxfp8Loader requires H in {64, 128, 256}");

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void dequant_and_sign(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        size_t row,
        uint k0,
        thread float& v0, thread float& v1, thread float& v2, thread float& v3,
        thread float& v4, thread float& v5, thread float& v6, thread float& v7
    ) {
        const size_t k_dim = size_t(p.qs__op_k_dim);
        const uint eb = uint(b.qs__op_sc[row * (k_dim >> 5) + size_t(k0 >> 5)]);
        const float sm = Hint8ConvertMath::ue8m0_to_f32(eb);
        const size_t wb = row * (k_dim >> 2) + size_t(k0 >> 2);
        if constexpr (kRR == 8) {
            const uint2 ww = *reinterpret_cast<const device uint2*>(b.qs__op_w + wb);
            v0 = (sm * Hint8ConvertMath::e4m3_to_f32((ww.x >> 0u) & 0xffu)) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 0u));
            v1 = (sm * Hint8ConvertMath::e4m3_to_f32((ww.x >> 8u) & 0xffu)) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 1u));
            v2 = (sm * Hint8ConvertMath::e4m3_to_f32((ww.x >> 16u) & 0xffu)) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 2u));
            v3 = (sm * Hint8ConvertMath::e4m3_to_f32((ww.x >> 24u) & 0xffu)) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 3u));
            v4 = (sm * Hint8ConvertMath::e4m3_to_f32((ww.y >> 0u) & 0xffu)) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 4u));
            v5 = (sm * Hint8ConvertMath::e4m3_to_f32((ww.y >> 8u) & 0xffu)) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 5u));
            v6 = (sm * Hint8ConvertMath::e4m3_to_f32((ww.y >> 16u) & 0xffu)) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 6u));
            v7 = (sm * Hint8ConvertMath::e4m3_to_f32((ww.y >> 24u) & 0xffu)) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 7u));
        } else if constexpr (kRR == 4) {
            const uint ww = b.qs__op_w[wb];
            v0 = (sm * Hint8ConvertMath::e4m3_to_f32((ww >> 0u) & 0xffu)) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 0u));
            v1 = (sm * Hint8ConvertMath::e4m3_to_f32((ww >> 8u) & 0xffu)) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 1u));
            v2 = (sm * Hint8ConvertMath::e4m3_to_f32((ww >> 16u) & 0xffu)) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 2u));
            v3 = (sm * Hint8ConvertMath::e4m3_to_f32((ww >> 24u) & 0xffu)) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 3u));
            v4 = 0.0f;
            v5 = 0.0f;
            v6 = 0.0f;
            v7 = 0.0f;
        } else {
            const uint ww = b.qs__op_w[wb];
            const uint byte0 = k0 & 3u;
            v0 = (sm * Hint8ConvertMath::e4m3_to_f32((ww >> (8u * (byte0 + 0u))) & 0xffu)) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 0u));
            v1 = (sm * Hint8ConvertMath::e4m3_to_f32((ww >> (8u * (byte0 + 1u))) & 0xffu)) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 1u));
            v2 = 0.0f;
            v3 = 0.0f;
            v4 = 0.0f;
            v5 = 0.0f;
            v6 = 0.0f;
            v7 = 0.0f;
        }
    }
#endif
};

// ── 3. Affine-8 Dequant Loader (`w [rows, K/4] u32`, `sc`/`bi [rows, K/G]` bf16 or f16) ──

template <int H_VAL, bool IS_BF16>
struct ConvertAffine8LoaderImpl {
    QS_STATIC_CONSTEXPR int kH = H_VAL;
    QS_STATIC_CONSTEXPR int kRR = H_VAL / 32;
    static_assert(kRR == 2 || kRR == 4 || kRR == 8, "ConvertAffine8Loader requires H in {64, 128, 256}");

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void dequant_and_sign(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        size_t row,
        uint k0,
        thread float& v0, thread float& v1, thread float& v2, thread float& v3,
        thread float& v4, thread float& v5, thread float& v6, thread float& v7
    ) {
        const size_t k_dim = size_t(p.qs__op_k_dim);
        const size_t sb = row * size_t(p.qs__op_n_groups) + size_t(k0 / p.qs__op_g_dim);
        float sa;
        float ba;
        if constexpr (IS_BF16) {
            const device bfloat* sc_p = reinterpret_cast<const device bfloat*>(b.qs__op_sc);
            const device bfloat* bi_p = reinterpret_cast<const device bfloat*>(b.qs__op_bi);
            sa = float(sc_p[sb]);
            ba = (p.qs__op_has_bias != 0u) ? float(bi_p[sb]) : 0.0f;
        } else {
            const device half* sc_p = reinterpret_cast<const device half*>(b.qs__op_sc);
            const device half* bi_p = reinterpret_cast<const device half*>(b.qs__op_bi);
            sa = float(sc_p[sb]);
            ba = (p.qs__op_has_bias != 0u) ? float(bi_p[sb]) : 0.0f;
        }
        const size_t wb = row * (k_dim >> 2) + size_t(k0 >> 2);
        if constexpr (kRR == 8) {
            const uint2 ww = *reinterpret_cast<const device uint2*>(b.qs__op_w + wb);
            v0 = (float((ww.x >> 0u) & 0xffu) * sa + ba) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 0u));
            v1 = (float((ww.x >> 8u) & 0xffu) * sa + ba) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 1u));
            v2 = (float((ww.x >> 16u) & 0xffu) * sa + ba) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 2u));
            v3 = (float((ww.x >> 24u) & 0xffu) * sa + ba) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 3u));
            v4 = (float((ww.y >> 0u) & 0xffu) * sa + ba) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 4u));
            v5 = (float((ww.y >> 8u) & 0xffu) * sa + ba) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 5u));
            v6 = (float((ww.y >> 16u) & 0xffu) * sa + ba) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 6u));
            v7 = (float((ww.y >> 24u) & 0xffu) * sa + ba) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 7u));
        } else if constexpr (kRR == 4) {
            const uint ww = b.qs__op_w[wb];
            v0 = (float((ww >> 0u) & 0xffu) * sa + ba) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 0u));
            v1 = (float((ww >> 8u) & 0xffu) * sa + ba) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 1u));
            v2 = (float((ww >> 16u) & 0xffu) * sa + ba) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 2u));
            v3 = (float((ww >> 24u) & 0xffu) * sa + ba) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 3u));
            v4 = 0.0f;
            v5 = 0.0f;
            v6 = 0.0f;
            v7 = 0.0f;
        } else {
            const uint ww = b.qs__op_w[wb];
            const uint byte0 = k0 & 3u;
            v0 = (float((ww >> (8u * (byte0 + 0u))) & 0xffu) * sa + ba) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 0u));
            v1 = (float((ww >> (8u * (byte0 + 1u))) & 0xffu) * sa + ba) * Hint8ConvertMath::splitmix64_sign(qs_u64(k0 + 1u));
            v2 = 0.0f;
            v3 = 0.0f;
            v4 = 0.0f;
            v5 = 0.0f;
            v6 = 0.0f;
            v7 = 0.0f;
        }
    }
#endif
};

#define QS_DEFINE_CONVERT_LOADER(NAME, ...) \
struct NAME { \
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true; \
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false; \
    typedef __VA_ARGS__ Impl; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { \
        return float(ctx.qs__op_w[0]); \
    } \
};

QS_DEFINE_CONVERT_LOADER(ConvertNvfp4H64Loader,       ConvertNvfp4LoaderImpl<64>)
QS_DEFINE_CONVERT_LOADER(ConvertNvfp4H128Loader,      ConvertNvfp4LoaderImpl<128>)
QS_DEFINE_CONVERT_LOADER(ConvertNvfp4H256Loader,      ConvertNvfp4LoaderImpl<256>)
QS_DEFINE_CONVERT_LOADER(ConvertMxfp8H64Loader,       ConvertMxfp8LoaderImpl<64>)
QS_DEFINE_CONVERT_LOADER(ConvertMxfp8H128Loader,      ConvertMxfp8LoaderImpl<128>)
QS_DEFINE_CONVERT_LOADER(ConvertMxfp8H256Loader,      ConvertMxfp8LoaderImpl<256>)
QS_DEFINE_CONVERT_LOADER(ConvertAffine8Bf16H64Loader,  ConvertAffine8LoaderImpl<64, true>)
QS_DEFINE_CONVERT_LOADER(ConvertAffine8Bf16H128Loader, ConvertAffine8LoaderImpl<128, true>)
QS_DEFINE_CONVERT_LOADER(ConvertAffine8Bf16H256Loader, ConvertAffine8LoaderImpl<256, true>)
QS_DEFINE_CONVERT_LOADER(ConvertAffine8F16H64Loader,   ConvertAffine8LoaderImpl<64, false>)
QS_DEFINE_CONVERT_LOADER(ConvertAffine8F16H128Loader,  ConvertAffine8LoaderImpl<128, false>)
QS_DEFINE_CONVERT_LOADER(ConvertAffine8F16H256Loader,  ConvertAffine8LoaderImpl<256, false>)
#undef QS_DEFINE_CONVERT_LOADER

// ── 4. Swappable Store Hooks (`ConvertBlockStore` vs `ConvertRowStore`) ──

struct ConvertBlockStore {
    QS_STATIC_CONSTEXPR bool is_row_scale = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_s[0] = v;
        ctx.qs__op_q[0] = qs_i8(0);
        return qs_i8(0);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_scale(
        QS_CONST_REF(Bindings) b,
        size_t row,
        size_t n_rows,
        uint seg,
        float sv
    ) {
        b.qs__op_s[size_t(seg) * n_rows + row] = sv;
    }
#endif
};

struct ConvertRowStore {
    QS_STATIC_CONSTEXPR bool is_row_scale = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_s[0] = v;
        ctx.qs__op_q[0] = qs_i8(0);
        return qs_i8(0);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_scale(
        QS_CONST_REF(Bindings) b,
        size_t row,
        size_t /*n_rows*/,
        uint /*seg*/,
        float sv
    ) {
        b.qs__op_s[row] = sv;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

/// Block-scaled HINT8 converter core (`I8-H<H>-B<H>F` and single-segment `K == H` `I8-H<H>-RF`).
/// 8 SGs/TG (256 threads), 1 SG per `(row, seg)` segment, 0 barriers, 0 SMEM, 0 stack allocas.
struct Hint8ConvertBlockCore {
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
        typedef typename Binding::in_t::Impl Loader;
        typedef typename Binding::store_t Store;
        constexpr int H = Loader::kH;
        constexpr int RR = Loader::kRR;

        const size_t n_rows = size_t(p.qs__op_n_rows);
        const uint k_dim = p.qs__op_k_dim;
        const uint nseg = k_dim / uint(H);
        const size_t sg_global = size_t(QS_BLOCK_IDX_X()) * 8u + size_t(QS_HW_WARP_ID());
        const size_t total_slices = n_rows * size_t(nseg);
        if (sg_global >= total_slices) return;

        const uint lane = uint(QS_HW_LANE_ID());
        const size_t row = sg_global / size_t(nseg);
        const uint seg = uint(sg_global % size_t(nseg));
        const uint k0 = seg * uint(H) + lane * uint(RR);

        float v0, v1, v2, v3, v4, v5, v6, v7;
        Loader::dequant_and_sign(b, p, row, k0, v0, v1, v2, v3, v4, v5, v6, v7);
        ::qs_hooks::Hint8ConvertMath::fwht_scaled<RR>(v0, v1, v2, v3, v4, v5, v6, v7, lane);

        const float tmax = ::qs_hooks::Hint8ConvertMath::lane_absmax<RR>(v0, v1, v2, v3, v4, v5, v6, v7);
        const float amax = metal::simd_max(tmax);
        const float sv = metal::max(metal::precise::divide(amax, 127.0f), 1e-20f);
        const float inv = metal::precise::divide(1.0f, sv);

        const size_t q_off = row * size_t(k_dim) + size_t(k0);
        ::qs_hooks::Hint8ConvertMath::store_q_seg<RR>(b.qs__op_q, q_off, inv, v0, v1, v2, v3, v4, v5, v6, v7);
        if (lane == 0u) {
            Store::store_scale(b, row, n_rows, seg, sv);
        }
#else
        (void)b; (void)p;
#endif
    }
};

/// Full-row-scaled HINT8 converter core (`I8-H<H>-RF` for `K > H`, both `[E, N, K]` banks and
/// `[N, K]` linears). 8 SGs/TG (256 threads), 16,416 B SMEM (`sg_max[8]` + `rot[4096]`), 0 stack allocas:
///   - `K <= 512`:         8 rows/TG (1 SG/row, 0 barriers, rotates cached in TG SRAM)
///   - `512 < K <= 1024`:  4 rows/TG (2 SGs/row, 1 barrier, rotates cached in TG SRAM)
///   - `1024 < K <= 2048`: 2 rows/TG (4 SGs/row, 1 barrier, rotates cached in TG SRAM)
///   - `2048 < K <= 4096`: 1 row/TG  (8 SGs/row, 1 barrier, rotates cached in TG SRAM)
///   - `4096 < K <= 65536`: 1 row/TG (8 SGs/row, 1 barrier, 2-pass re-dequant without SMEM overflow)
struct Hint8ConvertRowCore {
    QS_STATIC_CONSTEXPR qs_u32 kSmemBytes = 32u + 4096u * 4u; // 16,416 B

    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return kSmemBytes;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t::Impl Loader;
        typedef typename Binding::store_t Store;
        constexpr int H = Loader::kH;
        constexpr int RR = Loader::kRR;

        const size_t n_rows = size_t(p.qs__op_n_rows);
        const uint k_dim = p.qs__op_k_dim;
        const uint nseg = k_dim / uint(H);
        const uint sgid = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());

        threadgroup float* sg_max = reinterpret_cast<threadgroup float*>(smem_raw);
        threadgroup float* rot = reinterpret_cast<threadgroup float*>(smem_raw + 32u);

        const uint rows_per_tg = (k_dim <= 512u) ? 8u : ((k_dim <= 1024u) ? 4u : ((k_dim <= 2048u) ? 2u : 1u));
        const uint sgs_per_row = 8u / rows_per_tg;
        const uint row_in_tg = sgid / sgs_per_row;
        const uint sub_sg = sgid % sgs_per_row;
        const size_t row = size_t(QS_BLOCK_IDX_X()) * size_t(rows_per_tg) + size_t(row_in_tg);
        const bool live = (row < n_rows);
        const bool use_smem = (k_dim <= 4096u);
        const size_t rot_row_off = size_t(row_in_tg) * size_t(k_dim);

        float local_max = 0.0f;
        if (live) {
            for (uint seg = sub_sg; seg < nseg; seg += sgs_per_row) {
                const uint k0 = seg * uint(H) + lane * uint(RR);
                float v0, v1, v2, v3, v4, v5, v6, v7;
                Loader::dequant_and_sign(b, p, row, k0, v0, v1, v2, v3, v4, v5, v6, v7);
                ::qs_hooks::Hint8ConvertMath::fwht_scaled<RR>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
                const float tmax = ::qs_hooks::Hint8ConvertMath::lane_absmax<RR>(v0, v1, v2, v3, v4, v5, v6, v7);
                local_max = metal::max(local_max, tmax);
                if (use_smem) {
                    const size_t dst = rot_row_off + size_t(k0);
                    rot[dst + 0u] = v0;
                    rot[dst + 1u] = v1;
                    if constexpr (RR >= 4) {
                        rot[dst + 2u] = v2;
                        rot[dst + 3u] = v3;
                    }
                    if constexpr (RR == 8) {
                        rot[dst + 4u] = v4;
                        rot[dst + 5u] = v5;
                        rot[dst + 6u] = v6;
                        rot[dst + 7u] = v7;
                    }
                }
            }
        }

        const float smax = metal::simd_max(local_max);
        float row_amax = smax;
        if (sgs_per_row > 1u) {
            if (lane == 0u) sg_max[sgid] = smax;
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (live) {
                const uint sg_base = row_in_tg * sgs_per_row;
                row_amax = 0.0f;
                for (uint i = 0u; i < sgs_per_row; ++i) {
                    row_amax = metal::max(row_amax, sg_max[sg_base + i]);
                }
            }
        }

        if (!live) return;

        const float sv = metal::max(metal::precise::divide(row_amax, 127.0f), 1e-20f);
        const float inv = metal::precise::divide(1.0f, sv);

        for (uint seg = sub_sg; seg < nseg; seg += sgs_per_row) {
            const uint k0 = seg * uint(H) + lane * uint(RR);
            float v0, v1, v2, v3, v4, v5, v6, v7;
            if (use_smem) {
                const size_t src = rot_row_off + size_t(k0);
                v0 = rot[src + 0u];
                v1 = rot[src + 1u];
                if constexpr (RR >= 4) {
                    v2 = rot[src + 2u];
                    v3 = rot[src + 3u];
                } else {
                    v2 = 0.0f;
                    v3 = 0.0f;
                }
                if constexpr (RR == 8) {
                    v4 = rot[src + 4u];
                    v5 = rot[src + 5u];
                    v6 = rot[src + 6u];
                    v7 = rot[src + 7u];
                } else {
                    v4 = 0.0f;
                    v5 = 0.0f;
                    v6 = 0.0f;
                    v7 = 0.0f;
                }
            } else {
                Loader::dequant_and_sign(b, p, row, k0, v0, v1, v2, v3, v4, v5, v6, v7);
                ::qs_hooks::Hint8ConvertMath::fwht_scaled<RR>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
            }
            const size_t q_off = row * size_t(k_dim) + size_t(k0);
            ::qs_hooks::Hint8ConvertMath::store_q_seg<RR>(b.qs__op_q, q_off, inv, v0, v1, v2, v3, v4, v5, v6, v7);
        }

        if (sub_sg == 0u && lane == 0u) {
            Store::store_scale(b, row, n_rows, 0u, sv);
        }
#else
        (void)b; (void)p; (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // QS_HINT8_CONVERT_CORE_QKH_HPP
