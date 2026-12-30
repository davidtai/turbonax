// SPDX-License-Identifier: Apache-2.0
// In-register 16-lane 256-point FWHT activation loader (`Bf16InlineFwht256ActLoader`) for
// `NaxInt8GemvCore` (`BM == 1`, `FG == 256`, `LPR == 16`, `K % 256 == 0`, `K <= 4096`).
//
// Computes the exact same SplitMix64 sign flip + 256-pt radix-2 FWHT + `* 0.0625f` + BF16
// round-to-nearest-even (`float(bfloat(...))`) as `GdnRotAndAbCore` / `Hint8RotCore`
// (`TNX_FWHT256`) entirely in registers with 0 SMEM and 0 barriers, eliminating the standalone
// rotation dispatch and its inter-dispatch barrier.
//
// Each 16-lane half-warp (`lk = (k_offset >> 4) & 15`, `lane in 0..15` or `16..31`) holds all
// 256 elements of block `blk` (16 elements per lane). Stages 1..4 (strides 1, 2, 4, 8) run
// locally in registers; stages 5..8 (strides 16, 32, 64, 128) run via `simd_shuffle_xor` with
// masks `1, 2, 4, 8` (never crossing the 16-lane half-warp boundary).
//
// Requires `qs_kernel.h` and `SIGN_LUT_HEADER` (`tnx_sign_mask8_lut`, covering K <= 16384)
// prepended at build time by `turbonax-fusion-gen`.

#ifndef QS_NAX_INT8_INLINE_FWHT_ACT_QKH_HPP
#define QS_NAX_INT8_INLINE_FWHT_ACT_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct Bf16InlineFwht256ActLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool requires_bm1 = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_in[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_x_block16(
        QS_CONST_REF(Bindings) b,
        int m,
        int k_offset,
        int K,
        thread float4& x0_f,
        thread float4& x1_f,
        thread float4& x2_f,
        thread float4& x3_f
    ) {
        const device bfloat* ptr =
            reinterpret_cast<const device bfloat*>(b.qs__op_x_in) + (size_t)m * (size_t)K + (size_t)k_offset;
        const device uint4* xu = reinterpret_cast<const device uint4*>(ptr);
        const uint4 u0 = xu[0];
        const uint4 u1 = xu[1];
        const float4 r0 = float4(as_type<metal::vec<bfloat, 4>>(u0.xy));
        const float4 r1 = float4(as_type<metal::vec<bfloat, 4>>(u0.zw));
        const float4 r2 = float4(as_type<metal::vec<bfloat, 4>>(u1.xy));
        const float4 r3 = float4(as_type<metal::vec<bfloat, 4>>(u1.zw));

        // Contract enforces K <= 4096 <= 16384 (`TNX_SIGN_BITS[512]`) and `k_offset % 16 == 0`.
        const uint m0 = tnx_sign_mask8_lut(size_t(k_offset));
        const uint m1 = tnx_sign_mask8_lut(size_t(k_offset) + 8u);
        float v0  = (((m0 >> 0u) & 1u) != 0u) ? -r0[0] : r0[0];
        float v1  = (((m0 >> 1u) & 1u) != 0u) ? -r0[1] : r0[1];
        float v2  = (((m0 >> 2u) & 1u) != 0u) ? -r0[2] : r0[2];
        float v3  = (((m0 >> 3u) & 1u) != 0u) ? -r0[3] : r0[3];
        float v4  = (((m0 >> 4u) & 1u) != 0u) ? -r1[0] : r1[0];
        float v5  = (((m0 >> 5u) & 1u) != 0u) ? -r1[1] : r1[1];
        float v6  = (((m0 >> 6u) & 1u) != 0u) ? -r1[2] : r1[2];
        float v7  = (((m0 >> 7u) & 1u) != 0u) ? -r1[3] : r1[3];
        float v8  = (((m1 >> 0u) & 1u) != 0u) ? -r2[0] : r2[0];
        float v9  = (((m1 >> 1u) & 1u) != 0u) ? -r2[1] : r2[1];
        float v10 = (((m1 >> 2u) & 1u) != 0u) ? -r2[2] : r2[2];
        float v11 = (((m1 >> 3u) & 1u) != 0u) ? -r2[3] : r2[3];
        float v12 = (((m1 >> 4u) & 1u) != 0u) ? -r3[0] : r3[0];
        float v13 = (((m1 >> 5u) & 1u) != 0u) ? -r3[1] : r3[1];
        float v14 = (((m1 >> 6u) & 1u) != 0u) ? -r3[2] : r3[2];
        float v15 = (((m1 >> 7u) & 1u) != 0u) ? -r3[3] : r3[3];

        // Exact TNX_FWHT256 stages 1..4 (local strides 1, 2, 4, 8).
        {
            const float t0 = v0 + v1;   const float t1 = v0 - v1;
            const float t2 = v2 + v3;   const float t3 = v2 - v3;
            const float t4 = v4 + v5;   const float t5 = v4 - v5;
            const float t6 = v6 + v7;   const float t7 = v6 - v7;
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
            v4 = t4; v5 = t5; v6 = t6; v7 = t7;
        }
        {
            const float t0 = v8 + v9;   const float t1 = v8 - v9;
            const float t2 = v10 + v11; const float t3 = v10 - v11;
            const float t4 = v12 + v13; const float t5 = v12 - v13;
            const float t6 = v14 + v15; const float t7 = v14 - v15;
            v8 = t0; v9 = t1; v10 = t2; v11 = t3;
            v12 = t4; v13 = t5; v14 = t6; v15 = t7;
        }
        {
            const float t0 = v0 + v2;   const float t2 = v0 - v2;
            const float t1 = v1 + v3;   const float t3 = v1 - v3;
            const float t4 = v4 + v6;   const float t6 = v4 - v6;
            const float t5 = v5 + v7;   const float t7 = v5 - v7;
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
            v4 = t4; v5 = t5; v6 = t6; v7 = t7;
        }
        {
            const float t0 = v8 + v10;  const float t2 = v8 - v10;
            const float t1 = v9 + v11;  const float t3 = v9 - v11;
            const float t4 = v12 + v14; const float t6 = v12 - v14;
            const float t5 = v13 + v15; const float t7 = v13 - v15;
            v8 = t0; v9 = t1; v10 = t2; v11 = t3;
            v12 = t4; v13 = t5; v14 = t6; v15 = t7;
        }
        {
            const float t0 = v0 + v4;   const float t4 = v0 - v4;
            const float t1 = v1 + v5;   const float t5 = v1 - v5;
            const float t2 = v2 + v6;   const float t6 = v2 - v6;
            const float t3 = v3 + v7;   const float t7 = v3 - v7;
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
            v4 = t4; v5 = t5; v6 = t6; v7 = t7;
        }
        {
            const float t0 = v8 + v12;  const float t4 = v8 - v12;
            const float t1 = v9 + v13;  const float t5 = v9 - v13;
            const float t2 = v10 + v14; const float t6 = v10 - v14;
            const float t3 = v11 + v15; const float t7 = v11 - v15;
            v8 = t0; v9 = t1; v10 = t2; v11 = t3;
            v12 = t4; v13 = t5; v14 = t6; v15 = t7;
        }
        {
            const float t0 = v0 + v8;   const float t8 = v0 - v8;
            const float t1 = v1 + v9;   const float t9 = v1 - v9;
            const float t2 = v2 + v10;  const float t10 = v2 - v10;
            const float t3 = v3 + v11;  const float t11 = v3 - v11;
            const float t4 = v4 + v12;  const float t12 = v4 - v12;
            const float t5 = v5 + v13;  const float t13 = v5 - v13;
            const float t6 = v6 + v14;  const float t14 = v6 - v14;
            const float t7 = v7 + v15;  const float t15 = v7 - v15;
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
            v4 = t4; v5 = t5; v6 = t6; v7 = t7;
            v8 = t8; v9 = t9; v10 = t10; v11 = t11;
            v12 = t12; v13 = t13; v14 = t14; v15 = t15;
        }

        // Exact TNX_FWHT256 stages 5..8 (16-lane half-warp shuffle strides 16, 32, 64, 128).
        const uint lk = uint((k_offset >> 4) & 15);
        auto sh16 = [&](ushort lb) __attribute__((always_inline)) {
            const bool hi = (lk & uint(lb)) != 0u;
            float o;
            o = metal::simd_shuffle_xor(v0,  lb); v0  = hi ? (o - v0)  : (v0  + o);
            o = metal::simd_shuffle_xor(v1,  lb); v1  = hi ? (o - v1)  : (v1  + o);
            o = metal::simd_shuffle_xor(v2,  lb); v2  = hi ? (o - v2)  : (v2  + o);
            o = metal::simd_shuffle_xor(v3,  lb); v3  = hi ? (o - v3)  : (v3  + o);
            o = metal::simd_shuffle_xor(v4,  lb); v4  = hi ? (o - v4)  : (v4  + o);
            o = metal::simd_shuffle_xor(v5,  lb); v5  = hi ? (o - v5)  : (v5  + o);
            o = metal::simd_shuffle_xor(v6,  lb); v6  = hi ? (o - v6)  : (v6  + o);
            o = metal::simd_shuffle_xor(v7,  lb); v7  = hi ? (o - v7)  : (v7  + o);
            o = metal::simd_shuffle_xor(v8,  lb); v8  = hi ? (o - v8)  : (v8  + o);
            o = metal::simd_shuffle_xor(v9,  lb); v9  = hi ? (o - v9)  : (v9  + o);
            o = metal::simd_shuffle_xor(v10, lb); v10 = hi ? (o - v10) : (v10 + o);
            o = metal::simd_shuffle_xor(v11, lb); v11 = hi ? (o - v11) : (v11 + o);
            o = metal::simd_shuffle_xor(v12, lb); v12 = hi ? (o - v12) : (v12 + o);
            o = metal::simd_shuffle_xor(v13, lb); v13 = hi ? (o - v13) : (v13 + o);
            o = metal::simd_shuffle_xor(v14, lb); v14 = hi ? (o - v14) : (v14 + o);
            o = metal::simd_shuffle_xor(v15, lb); v15 = hi ? (o - v15) : (v15 + o);
        };
        // Not unrolled: consecutive launches of a layer share the GPU's instruction cache.
#pragma clang loop unroll(disable)
        for (ushort lb = 1u; lb <= 8u; lb <<= 1u) sh16(lb);

        // Preserve exact BF16 rounding point (`x_rot` intermediate buffer in `GdnRotAndAbCore`).
        x0_f = float4(float(bfloat(v0 * 0.0625f)),  float(bfloat(v1 * 0.0625f)),  float(bfloat(v2 * 0.0625f)),  float(bfloat(v3 * 0.0625f)));
        x1_f = float4(float(bfloat(v4 * 0.0625f)),  float(bfloat(v5 * 0.0625f)),  float(bfloat(v6 * 0.0625f)),  float(bfloat(v7 * 0.0625f)));
        x2_f = float4(float(bfloat(v8 * 0.0625f)),  float(bfloat(v9 * 0.0625f)),  float(bfloat(v10 * 0.0625f)), float(bfloat(v11 * 0.0625f)));
        x3_f = float4(float(bfloat(v12 * 0.0625f)), float(bfloat(v13 * 0.0625f)), float(bfloat(v14 * 0.0625f)), float(bfloat(v15 * 0.0625f)));
    }
#endif
};

} // namespace qs_hooks

#endif // QS_NAX_INT8_INLINE_FWHT_ACT_QKH_HPP
