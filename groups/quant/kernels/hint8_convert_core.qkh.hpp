// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Retrofit HINT8 Weight Converters (`groups/quant/`).
// Requires `qs_kernel.h` and `SIGN_LUT_HEADER` (`tnx_sign_mask8`) prepended at build time.
//
// Single-pass GPU converters from packed 4-bit / 8-bit weight formats to HINT8
// (`I8-H<H>-B<H>F` block-scaled or `I8-H<H>-RF` full-row-scaled, `H in {64, 128, 256}`),
// 0-ULP bit-exact with `src/pack/retrofit.zig` + `w8a8_block_f64.quantize` and verbatim v1
// `src/w8a8/hint8_convert_bank.metal` & `src/w8a8/hint8_convert_linear.metal`:
//   - Swappable `.in` dequant loaders (all scalar-SSA, 0 stack allocas, constant-LUT signs):
//       1. `ConvertNvfp4H{64,128,256}Loader`       (NVFP4 e2m1 constant LUT + u8 e4m3 scales/16)
//       2. `ConvertMxfp8H{64,128,256}Loader`       (MXFP8 e4m3 bytes + u8 ue8m0 scales/32)
//       3. `ConvertAffine8Bf16H{64,128,256}Loader` (u8 codes + bf16 scales/biases, branchless mulhi)
//       4. `ConvertAffine8F16H{64,128,256}Loader`  (u8 codes + f16 scales/biases, branchless mulhi)
//   - Swappable `.store` hooks:
//       1. `ConvertBlockStore` (`Q [rows, K] i8`, `S [K/H, rows] f32` block-major)
//       2. `ConvertRowStore`   (`Q [rows, K] i8`, `S [rows] f32` per-row)
//   - Two composable KGDAG map cores:
//       1. `Hint8ConvertBlockCore` (0 B SMEM, 0 barriers, 0 divisions, 2D grid `(nseg, ceil(rows/8))`)
//       2. `Hint8ConvertRowCore`   (32 B SMEM `sg_max[8]` only, 8 SGs/TG, 16-float register-cached
//          single pass for `K <= 4096` with adaptive `8/4/2/1` rows/TG and 2-pass for `K > 4096`)

#ifndef QS_HINT8_CONVERT_CORE_QKH_HPP
#define QS_HINT8_CONVERT_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
constant float TNX_CONVERT_E2M1_LUT[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};
#endif

/// Shared scalar-SSA sign-LUT, radix-2 FWHT(`H in {64, 128, 256}`), and coalesced i8 store
/// helpers for `Hint8ConvertBlockCore` and `Hint8ConvertRowCore`. Kept inside a struct so unused
/// specializations never trigger `-Wunneeded-internal-declaration`.
struct Hint8ConvertMath {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE uint sign_mask_for(uint k0) {
        if (k0 < 16384u) {
            return tnx_sign_mask8_lut(size_t(k0));
        }
        return tnx_sign_mask8(size_t(k0));
    }

    static QS_DEVICE QS_FORCEINLINE float apply_sign(float x, uint smask, uint r) {
        return (((smask >> r) & 1u) != 0u) ? -x : x;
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

    /// Bits of `max |v|` over the lane's values of ONE rotated block. The rotation spreads a NaN over the whole block,
    /// so the float max has nothing finite to prefer here. Between blocks only a uint max of these bits keeps a NaN.
    template <int RR>
    static QS_DEVICE QS_FORCEINLINE uint lane_absmax_bits(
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
        return as_type<uint>(m);
    }

    /// `max(amax / 127, 1e-20)`; a NaN or an Inf in `amax` stays.
    static QS_DEVICE QS_FORCEINLINE float scale_from_amax(float amax) {
        return qs_floor_scale_f32(metal::precise::divide(amax, 127.0f), 1e-20f);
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
            const float4 f0 = float4(v0, v1, v2, v3) * inv;
            const float4 f1 = float4(v4, v5, v6, v7) * inv;
            const uint p0 = as_type<uint>(char4(int4(metal::clamp(metal::rint(f0), -127.0f, 127.0f))));
            const uint p1 = as_type<uint>(char4(int4(metal::clamp(metal::rint(f1), -127.0f, 127.0f))));
            *reinterpret_cast<device uint2*>(q_out + q_off) = uint2(p0, p1);
        } else if constexpr (RR == 4) {
            const float4 f0 = float4(v0, v1, v2, v3) * inv;
            *reinterpret_cast<device uint*>(q_out + q_off) = as_type<uint>(char4(int4(metal::clamp(metal::rint(f0), -127.0f, 127.0f))));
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
    QS_STATIC_CONSTEXPR int kHShift = (H_VAL == 256) ? 8 : ((H_VAL == 128) ? 7 : 6);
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
        const uint smask = Hint8ConvertMath::sign_mask_for(k0);
        if constexpr (kRR == 8) {
            v0 = Hint8ConvertMath::apply_sign(sc * TNX_CONVERT_E2M1_LUT[(ww >> 0u) & 15u], smask, 0u);
            v1 = Hint8ConvertMath::apply_sign(sc * TNX_CONVERT_E2M1_LUT[(ww >> 4u) & 15u], smask, 1u);
            v2 = Hint8ConvertMath::apply_sign(sc * TNX_CONVERT_E2M1_LUT[(ww >> 8u) & 15u], smask, 2u);
            v3 = Hint8ConvertMath::apply_sign(sc * TNX_CONVERT_E2M1_LUT[(ww >> 12u) & 15u], smask, 3u);
            v4 = Hint8ConvertMath::apply_sign(sc * TNX_CONVERT_E2M1_LUT[(ww >> 16u) & 15u], smask, 4u);
            v5 = Hint8ConvertMath::apply_sign(sc * TNX_CONVERT_E2M1_LUT[(ww >> 20u) & 15u], smask, 5u);
            v6 = Hint8ConvertMath::apply_sign(sc * TNX_CONVERT_E2M1_LUT[(ww >> 24u) & 15u], smask, 6u);
            v7 = Hint8ConvertMath::apply_sign(sc * TNX_CONVERT_E2M1_LUT[(ww >> 28u) & 15u], smask, 7u);
        } else if constexpr (kRR == 4) {
            const uint w16 = ww >> ((k0 & 4u) << 2);
            v0 = Hint8ConvertMath::apply_sign(sc * TNX_CONVERT_E2M1_LUT[(w16 >> 0u) & 15u], smask, 0u);
            v1 = Hint8ConvertMath::apply_sign(sc * TNX_CONVERT_E2M1_LUT[(w16 >> 4u) & 15u], smask, 1u);
            v2 = Hint8ConvertMath::apply_sign(sc * TNX_CONVERT_E2M1_LUT[(w16 >> 8u) & 15u], smask, 2u);
            v3 = Hint8ConvertMath::apply_sign(sc * TNX_CONVERT_E2M1_LUT[(w16 >> 12u) & 15u], smask, 3u);
            v4 = 0.0f;
            v5 = 0.0f;
            v6 = 0.0f;
            v7 = 0.0f;
        } else {
            const uint w8 = ww >> ((k0 & 7u) << 2);
            v0 = Hint8ConvertMath::apply_sign(sc * TNX_CONVERT_E2M1_LUT[(w8 >> 0u) & 15u], smask, 0u);
            v1 = Hint8ConvertMath::apply_sign(sc * TNX_CONVERT_E2M1_LUT[(w8 >> 4u) & 15u], smask, 1u);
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

// ── 2. MXFP8 Dequant Loader (`w [rows, K/4] u32`, `sc [rows, K/32] u8` ue8m0) ──

template <int H_VAL>
struct ConvertMxfp8LoaderImpl {
    QS_STATIC_CONSTEXPR int kH = H_VAL;
    QS_STATIC_CONSTEXPR int kHShift = (H_VAL == 256) ? 8 : ((H_VAL == 128) ? 7 : 6);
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
        const uint smask = Hint8ConvertMath::sign_mask_for(k0);
        if constexpr (kRR == 8) {
            const uint2 ww = *reinterpret_cast<const device uint2*>(b.qs__op_w + wb);
            v0 = Hint8ConvertMath::apply_sign(sm * Hint8ConvertMath::e4m3_to_f32((ww.x >> 0u) & 0xffu), smask, 0u);
            v1 = Hint8ConvertMath::apply_sign(sm * Hint8ConvertMath::e4m3_to_f32((ww.x >> 8u) & 0xffu), smask, 1u);
            v2 = Hint8ConvertMath::apply_sign(sm * Hint8ConvertMath::e4m3_to_f32((ww.x >> 16u) & 0xffu), smask, 2u);
            v3 = Hint8ConvertMath::apply_sign(sm * Hint8ConvertMath::e4m3_to_f32((ww.x >> 24u) & 0xffu), smask, 3u);
            v4 = Hint8ConvertMath::apply_sign(sm * Hint8ConvertMath::e4m3_to_f32((ww.y >> 0u) & 0xffu), smask, 4u);
            v5 = Hint8ConvertMath::apply_sign(sm * Hint8ConvertMath::e4m3_to_f32((ww.y >> 8u) & 0xffu), smask, 5u);
            v6 = Hint8ConvertMath::apply_sign(sm * Hint8ConvertMath::e4m3_to_f32((ww.y >> 16u) & 0xffu), smask, 6u);
            v7 = Hint8ConvertMath::apply_sign(sm * Hint8ConvertMath::e4m3_to_f32((ww.y >> 24u) & 0xffu), smask, 7u);
        } else if constexpr (kRR == 4) {
            const uint ww = b.qs__op_w[wb];
            v0 = Hint8ConvertMath::apply_sign(sm * Hint8ConvertMath::e4m3_to_f32((ww >> 0u) & 0xffu), smask, 0u);
            v1 = Hint8ConvertMath::apply_sign(sm * Hint8ConvertMath::e4m3_to_f32((ww >> 8u) & 0xffu), smask, 1u);
            v2 = Hint8ConvertMath::apply_sign(sm * Hint8ConvertMath::e4m3_to_f32((ww >> 16u) & 0xffu), smask, 2u);
            v3 = Hint8ConvertMath::apply_sign(sm * Hint8ConvertMath::e4m3_to_f32((ww >> 24u) & 0xffu), smask, 3u);
            v4 = 0.0f;
            v5 = 0.0f;
            v6 = 0.0f;
            v7 = 0.0f;
        } else {
            const uint ww = b.qs__op_w[wb] >> ((k0 & 3u) << 3);
            v0 = Hint8ConvertMath::apply_sign(sm * Hint8ConvertMath::e4m3_to_f32((ww >> 0u) & 0xffu), smask, 0u);
            v1 = Hint8ConvertMath::apply_sign(sm * Hint8ConvertMath::e4m3_to_f32((ww >> 8u) & 0xffu), smask, 1u);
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
    QS_STATIC_CONSTEXPR int kHShift = (H_VAL == 256) ? 8 : ((H_VAL == 128) ? 7 : 6);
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
        const uint gi = metal::mulhi(k0, p.qs__op_g_mul);
        const size_t sb = row * size_t(p.qs__op_n_groups) + size_t(gi);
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
        const uint smask = Hint8ConvertMath::sign_mask_for(k0);
        if constexpr (kRR == 8) {
            const uint2 ww = *reinterpret_cast<const device uint2*>(b.qs__op_w + wb);
            v0 = Hint8ConvertMath::apply_sign(float((ww.x >> 0u) & 0xffu) * sa + ba, smask, 0u);
            v1 = Hint8ConvertMath::apply_sign(float((ww.x >> 8u) & 0xffu) * sa + ba, smask, 1u);
            v2 = Hint8ConvertMath::apply_sign(float((ww.x >> 16u) & 0xffu) * sa + ba, smask, 2u);
            v3 = Hint8ConvertMath::apply_sign(float((ww.x >> 24u) & 0xffu) * sa + ba, smask, 3u);
            v4 = Hint8ConvertMath::apply_sign(float((ww.y >> 0u) & 0xffu) * sa + ba, smask, 4u);
            v5 = Hint8ConvertMath::apply_sign(float((ww.y >> 8u) & 0xffu) * sa + ba, smask, 5u);
            v6 = Hint8ConvertMath::apply_sign(float((ww.y >> 16u) & 0xffu) * sa + ba, smask, 6u);
            v7 = Hint8ConvertMath::apply_sign(float((ww.y >> 24u) & 0xffu) * sa + ba, smask, 7u);
        } else if constexpr (kRR == 4) {
            const uint ww = b.qs__op_w[wb];
            v0 = Hint8ConvertMath::apply_sign(float((ww >> 0u) & 0xffu) * sa + ba, smask, 0u);
            v1 = Hint8ConvertMath::apply_sign(float((ww >> 8u) & 0xffu) * sa + ba, smask, 1u);
            v2 = Hint8ConvertMath::apply_sign(float((ww >> 16u) & 0xffu) * sa + ba, smask, 2u);
            v3 = Hint8ConvertMath::apply_sign(float((ww >> 24u) & 0xffu) * sa + ba, smask, 3u);
            v4 = 0.0f;
            v5 = 0.0f;
            v6 = 0.0f;
            v7 = 0.0f;
        } else {
            const uint ww = b.qs__op_w[wb] >> ((k0 & 3u) << 3);
            v0 = Hint8ConvertMath::apply_sign(float((ww >> 0u) & 0xffu) * sa + ba, smask, 0u);
            v1 = Hint8ConvertMath::apply_sign(float((ww >> 8u) & 0xffu) * sa + ba, smask, 1u);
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
/// 2D grid `(nseg, ceil(n_rows / 8))`, 8 SGs/TG (256 threads), 1 SG per `(row, seg)` segment,
/// 0 divisions, 0 barriers, 0 B SMEM, 0 stack allocas, coalesced `S[seg * n_rows + row]` writes.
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
        const uint seg = uint(QS_BLOCK_IDX_X());
        const size_t row = size_t(QS_BLOCK_IDX_Y()) * 8u + size_t(QS_HW_WARP_ID());
        if (row >= n_rows) return;

        const uint lane = uint(QS_HW_LANE_ID());
        const uint k0 = seg * uint(H) + lane * uint(RR);

        float v0, v1, v2, v3, v4, v5, v6, v7;
        Loader::dequant_and_sign(b, p, row, k0, v0, v1, v2, v3, v4, v5, v6, v7);
        ::qs_hooks::Hint8ConvertMath::fwht_scaled<RR>(v0, v1, v2, v3, v4, v5, v6, v7, lane);

        const float amax = qs_simd_absmax_f32(::qs_hooks::Hint8ConvertMath::lane_absmax_bits<RR>(v0, v1, v2, v3, v4, v5, v6, v7));
        const float sv = ::qs_hooks::Hint8ConvertMath::scale_from_amax(amax);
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
/// `[N, K]` linears). 8 SGs/TG (256 threads), 32 B SMEM (`sg_max[8]` only), 0 stack allocas:
///   - `K <= 512`:         8 rows/TG (1 SG/row, 0 barriers, <= 16 floats/lane in registers)
///   - `512 < K <= 1024`:  4 rows/TG (2 SGs/row, 1 barrier, <= 16 floats/lane in registers)
///   - `1024 < K <= 2048`: 2 rows/TG (4 SGs/row, 1 barrier, <= 16 floats/lane in registers)
///   - `2048 < K <= 4096`: 1 row/TG  (8 SGs/row, 1 barrier, <= 16 floats/lane in registers)
///   - `4096 < K <= 65536`: 1 row/TG (8 SGs/row, 1 barrier, 2-pass streaming without SMEM bloat)
struct Hint8ConvertRowCore {
    QS_STATIC_CONSTEXPR qs_u32 kSmemBytes = 32u; // sg_max[8] only

    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return kSmemBytes;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    /// Max over the blocks of a row, on the bits of |v|: a NaN block must win over the finite ones.
    static QS_DEVICE QS_FORCEINLINE float reduce_row_amax(
        threadgroup uint* sg_max,
        uint local_max,
        uint sgid,
        uint lane,
        uint row_in_tg,
        uint sgs_per_row,
        bool live
    ) {
        const uint smax = metal::simd_max(local_max);
        if (sgs_per_row == 1u) return as_type<float>(smax);
        if (lane == 0u) sg_max[sgid] = smax;
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (!live) return 0.0f;
        const uint sg_base = row_in_tg * sgs_per_row;
        uint row_amax = 0u;
        for (uint i = 0u; i < sgs_per_row; ++i) {
            row_amax = metal::max(row_amax, sg_max[sg_base + i]);
        }
        return as_type<float>(row_amax);
    }

    template <typename Loader, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void eval_seg_rr8(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        size_t row,
        uint seg,
        uint lane,
        thread float& v0, thread float& v1, thread float& v2, thread float& v3,
        thread float& v4, thread float& v5, thread float& v6, thread float& v7,
        thread uint& local_max
    ) {
        const uint k0 = seg * uint(Loader::kH) + lane * 8u;
        Loader::dequant_and_sign(b, p, row, k0, v0, v1, v2, v3, v4, v5, v6, v7);
        ::qs_hooks::Hint8ConvertMath::fwht_scaled<8>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
        local_max = metal::max(local_max, ::qs_hooks::Hint8ConvertMath::lane_absmax_bits<8>(v0, v1, v2, v3, v4, v5, v6, v7));
    }

    template <typename Loader, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void eval_seg_rr4(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        size_t row,
        uint seg,
        uint lane,
        thread float& v0, thread float& v1, thread float& v2, thread float& v3,
        thread uint& local_max
    ) {
        const uint k0 = seg * uint(Loader::kH) + lane * 4u;
        float z4, z5, z6, z7;
        Loader::dequant_and_sign(b, p, row, k0, v0, v1, v2, v3, z4, z5, z6, z7);
        ::qs_hooks::Hint8ConvertMath::fwht_scaled<4>(v0, v1, v2, v3, z4, z5, z6, z7, lane);
        local_max = metal::max(local_max, ::qs_hooks::Hint8ConvertMath::lane_absmax_bits<4>(v0, v1, v2, v3, 0.0f, 0.0f, 0.0f, 0.0f));
    }

    template <typename Loader, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void eval_seg_rr2(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        size_t row,
        uint seg,
        uint lane,
        thread float& v0, thread float& v1,
        thread uint& local_max
    ) {
        const uint k0 = seg * uint(Loader::kH) + lane * 2u;
        float z2, z3, z4, z5, z6, z7;
        Loader::dequant_and_sign(b, p, row, k0, v0, v1, z2, z3, z4, z5, z6, z7);
        ::qs_hooks::Hint8ConvertMath::fwht_scaled<2>(v0, v1, z2, z3, z4, z5, z6, z7, lane);
        local_max = metal::max(local_max, ::qs_hooks::Hint8ConvertMath::lane_absmax_bits<2>(v0, v1, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f));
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
        typedef typename Binding::store_t Store;
        constexpr int H = Loader::kH;
        constexpr int H_SHIFT = Loader::kHShift;
        constexpr int RR = Loader::kRR;

        const size_t n_rows = size_t(p.qs__op_n_rows);
        const uint k_dim = p.qs__op_k_dim;
        const uint nseg = k_dim >> uint(H_SHIFT);
        const uint sgid = uint(QS_HW_WARP_ID());
        const uint lane = uint(QS_HW_LANE_ID());

        threadgroup uint* sg_max = reinterpret_cast<threadgroup uint*>(smem_raw);

        const uint spr_shift = (k_dim <= 512u) ? 0u : ((k_dim <= 1024u) ? 1u : ((k_dim <= 2048u) ? 2u : 3u));
        const uint sgs_per_row = 1u << spr_shift;
        const uint rows_per_tg = 8u >> spr_shift;
        const uint row_in_tg = sgid >> spr_shift;
        const uint sub_sg = sgid & (sgs_per_row - 1u);
        const size_t row = size_t(QS_BLOCK_IDX_X()) * size_t(rows_per_tg) + size_t(row_in_tg);
        const bool live = (row < n_rows);

        if (k_dim <= 4096u) {
            uint local_max = 0u;
            if constexpr (RR == 8) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
                const uint s0 = sub_sg;
                const uint s1 = sub_sg + sgs_per_row;
                if (live) {
                    if (s0 < nseg) eval_seg_rr8<Loader>(b, p, row, s0, lane, a0, a1, a2, a3, a4, a5, a6, a7, local_max);
                    if (s1 < nseg) eval_seg_rr8<Loader>(b, p, row, s1, lane, b0, b1, b2, b3, b4, b5, b6, b7, local_max);
                }
                const float row_amax = reduce_row_amax(sg_max, local_max, sgid, lane, row_in_tg, sgs_per_row, live);
                if (!live) return;
                const float sv = ::qs_hooks::Hint8ConvertMath::scale_from_amax(row_amax);
                const float inv = metal::precise::divide(1.0f, sv);
                const size_t row_base = row * size_t(k_dim);
                if (s0 < nseg) {
                    ::qs_hooks::Hint8ConvertMath::store_q_seg<8>(b.qs__op_q, row_base + size_t(s0 * uint(H) + lane * 8u), inv, a0, a1, a2, a3, a4, a5, a6, a7);
                }
                if (s1 < nseg) {
                    ::qs_hooks::Hint8ConvertMath::store_q_seg<8>(b.qs__op_q, row_base + size_t(s1 * uint(H) + lane * 8u), inv, b0, b1, b2, b3, b4, b5, b6, b7);
                }
                if (sub_sg == 0u && lane == 0u) Store::store_scale(b, row, n_rows, 0u, sv);
            } else if constexpr (RR == 4) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                const uint s0 = sub_sg;
                const uint s1 = sub_sg + sgs_per_row;
                const uint s2 = sub_sg + sgs_per_row * 2u;
                const uint s3 = sub_sg + sgs_per_row * 3u;
                if (live) {
                    if (s0 < nseg) eval_seg_rr4<Loader>(b, p, row, s0, lane, a0, a1, a2, a3, local_max);
                    if (s1 < nseg) eval_seg_rr4<Loader>(b, p, row, s1, lane, b0, b1, b2, b3, local_max);
                    if (s2 < nseg) eval_seg_rr4<Loader>(b, p, row, s2, lane, c0, c1, c2, c3, local_max);
                    if (s3 < nseg) eval_seg_rr4<Loader>(b, p, row, s3, lane, d0, d1, d2, d3, local_max);
                }
                const float row_amax = reduce_row_amax(sg_max, local_max, sgid, lane, row_in_tg, sgs_per_row, live);
                if (!live) return;
                const float sv = ::qs_hooks::Hint8ConvertMath::scale_from_amax(row_amax);
                const float inv = metal::precise::divide(1.0f, sv);
                const size_t row_base = row * size_t(k_dim);
                if (s0 < nseg) ::qs_hooks::Hint8ConvertMath::store_q_seg<4>(b.qs__op_q, row_base + size_t(s0 * uint(H) + lane * 4u), inv, a0, a1, a2, a3, 0.0f, 0.0f, 0.0f, 0.0f);
                if (s1 < nseg) ::qs_hooks::Hint8ConvertMath::store_q_seg<4>(b.qs__op_q, row_base + size_t(s1 * uint(H) + lane * 4u), inv, b0, b1, b2, b3, 0.0f, 0.0f, 0.0f, 0.0f);
                if (s2 < nseg) ::qs_hooks::Hint8ConvertMath::store_q_seg<4>(b.qs__op_q, row_base + size_t(s2 * uint(H) + lane * 4u), inv, c0, c1, c2, c3, 0.0f, 0.0f, 0.0f, 0.0f);
                if (s3 < nseg) ::qs_hooks::Hint8ConvertMath::store_q_seg<4>(b.qs__op_q, row_base + size_t(s3 * uint(H) + lane * 4u), inv, d0, d1, d2, d3, 0.0f, 0.0f, 0.0f, 0.0f);
                if (sub_sg == 0u && lane == 0u) Store::store_scale(b, row, n_rows, 0u, sv);
            } else {
                float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
                float c0 = 0.0f, c1 = 0.0f, d0 = 0.0f, d1 = 0.0f;
                float e0 = 0.0f, e1 = 0.0f, f0 = 0.0f, f1 = 0.0f;
                float g0 = 0.0f, g1 = 0.0f, h0 = 0.0f, h1 = 0.0f;
                const uint s0 = sub_sg;
                const uint s1 = sub_sg + sgs_per_row;
                const uint s2 = sub_sg + sgs_per_row * 2u;
                const uint s3 = sub_sg + sgs_per_row * 3u;
                const uint s4 = sub_sg + sgs_per_row * 4u;
                const uint s5 = sub_sg + sgs_per_row * 5u;
                const uint s6 = sub_sg + sgs_per_row * 6u;
                const uint s7 = sub_sg + sgs_per_row * 7u;
                if (live) {
                    if (s0 < nseg) eval_seg_rr2<Loader>(b, p, row, s0, lane, a0, a1, local_max);
                    if (s1 < nseg) eval_seg_rr2<Loader>(b, p, row, s1, lane, b0, b1, local_max);
                    if (s2 < nseg) eval_seg_rr2<Loader>(b, p, row, s2, lane, c0, c1, local_max);
                    if (s3 < nseg) eval_seg_rr2<Loader>(b, p, row, s3, lane, d0, d1, local_max);
                    if (s4 < nseg) eval_seg_rr2<Loader>(b, p, row, s4, lane, e0, e1, local_max);
                    if (s5 < nseg) eval_seg_rr2<Loader>(b, p, row, s5, lane, f0, f1, local_max);
                    if (s6 < nseg) eval_seg_rr2<Loader>(b, p, row, s6, lane, g0, g1, local_max);
                    if (s7 < nseg) eval_seg_rr2<Loader>(b, p, row, s7, lane, h0, h1, local_max);
                }
                const float row_amax = reduce_row_amax(sg_max, local_max, sgid, lane, row_in_tg, sgs_per_row, live);
                if (!live) return;
                const float sv = ::qs_hooks::Hint8ConvertMath::scale_from_amax(row_amax);
                const float inv = metal::precise::divide(1.0f, sv);
                const size_t row_base = row * size_t(k_dim);
                if (s0 < nseg) ::qs_hooks::Hint8ConvertMath::store_q_seg<2>(b.qs__op_q, row_base + size_t(s0 * uint(H) + lane * 2u), inv, a0, a1, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
                if (s1 < nseg) ::qs_hooks::Hint8ConvertMath::store_q_seg<2>(b.qs__op_q, row_base + size_t(s1 * uint(H) + lane * 2u), inv, b0, b1, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
                if (s2 < nseg) ::qs_hooks::Hint8ConvertMath::store_q_seg<2>(b.qs__op_q, row_base + size_t(s2 * uint(H) + lane * 2u), inv, c0, c1, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
                if (s3 < nseg) ::qs_hooks::Hint8ConvertMath::store_q_seg<2>(b.qs__op_q, row_base + size_t(s3 * uint(H) + lane * 2u), inv, d0, d1, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
                if (s4 < nseg) ::qs_hooks::Hint8ConvertMath::store_q_seg<2>(b.qs__op_q, row_base + size_t(s4 * uint(H) + lane * 2u), inv, e0, e1, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
                if (s5 < nseg) ::qs_hooks::Hint8ConvertMath::store_q_seg<2>(b.qs__op_q, row_base + size_t(s5 * uint(H) + lane * 2u), inv, f0, f1, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
                if (s6 < nseg) ::qs_hooks::Hint8ConvertMath::store_q_seg<2>(b.qs__op_q, row_base + size_t(s6 * uint(H) + lane * 2u), inv, g0, g1, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
                if (s7 < nseg) ::qs_hooks::Hint8ConvertMath::store_q_seg<2>(b.qs__op_q, row_base + size_t(s7 * uint(H) + lane * 2u), inv, h0, h1, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
                if (sub_sg == 0u && lane == 0u) Store::store_scale(b, row, n_rows, 0u, sv);
            }
            return;
        }

        // K > 4096: 2-pass streaming without SMEM bloat (1 row/TG, 8 SGs/row).
        uint local_max = 0u;
        if (live) {
            for (uint seg = sub_sg; seg < nseg; seg += sgs_per_row) {
                const uint k0 = seg * uint(H) + lane * uint(RR);
                float v0, v1, v2, v3, v4, v5, v6, v7;
                Loader::dequant_and_sign(b, p, row, k0, v0, v1, v2, v3, v4, v5, v6, v7);
                ::qs_hooks::Hint8ConvertMath::fwht_scaled<RR>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
                local_max = metal::max(local_max, ::qs_hooks::Hint8ConvertMath::lane_absmax_bits<RR>(v0, v1, v2, v3, v4, v5, v6, v7));
            }
        }
        const float row_amax = reduce_row_amax(sg_max, local_max, sgid, lane, row_in_tg, sgs_per_row, live);
        if (!live) return;

        const float sv = ::qs_hooks::Hint8ConvertMath::scale_from_amax(row_amax);
        const float inv = metal::precise::divide(1.0f, sv);
        const size_t row_base = row * size_t(k_dim);
        for (uint seg = sub_sg; seg < nseg; seg += sgs_per_row) {
            const uint k0 = seg * uint(H) + lane * uint(RR);
            float v0, v1, v2, v3, v4, v5, v6, v7;
            Loader::dequant_and_sign(b, p, row, k0, v0, v1, v2, v3, v4, v5, v6, v7);
            ::qs_hooks::Hint8ConvertMath::fwht_scaled<RR>(v0, v1, v2, v3, v4, v5, v6, v7, lane);
            ::qs_hooks::Hint8ConvertMath::store_q_seg<RR>(b.qs__op_q, row_base + size_t(k0), inv, v0, v1, v2, v3, v4, v5, v6, v7);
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
