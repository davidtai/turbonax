// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 FWHT-256 Row Transform Core (`Fwht256RowCore`) and swappable hooks.
//
// Zero threadgroup memory (`smem_bytes() == 0`), zero barriers, zero stack allocas (8 scalar SSA
// accumulators `v0..v7`). Exact 0-ULP equivalence with verbatim `src/w8a8/hint8_moe_fused.metal`
// (`FUSED_MOE_MODE == 6`, `hint8_moe_swiglu_rot`).
//
// Swappable KGDAG slots (zero direct buffer accesses in core):
//   - `Binding::in_t`    (`SwigluBf16PairLoader`): loads `gate[0..7]` and `up[0..7]` from `[M, 2*INTER]`
//                         and computes exact `.mlx_safe` `silu(gate) * up` into `v0..v7`
//   - `Binding::store_t` (`Bf16Vec4PairStore`): stores two `vec<bfloat, 4>` to `act_rot[m, k0..k0+8]`
//
// Grid: `(INTER / 256, M, 1)`, Threadgroup: `(32, 1, 1)` (1 simdgroup per `(row m, 256-col block g)`).
// Requires `qs_kernel.h` and `SIGN_LUT_HEADER` (`tnx_splitmix_sign`) to be prepended at build time.

#ifndef QS_FWHT256_ROW_CORE_QKH_HPP
#define QS_FWHT256_ROW_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#ifndef TNX_SUPPORTED_INTER
#error "TNX_SUPPORTED_INTER must be defined by turbonax-fusion-gen from graphs.SUPPORTED_INTER"
#endif

namespace qs_hooks {

struct SwigluBf16PairLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kInter = TNX_SUPPORTED_INTER;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const size_t base = (size_t)ctx.row_idx * (size_t)(2 * kInter);
        const float gv = qs_bf16_to_f32(ctx.qs__op_y1[base + (size_t)ctx.col_idx]);
        const float uv = qs_bf16_to_f32(ctx.qs__op_y1[base + (size_t)kInter + (size_t)ctx.col_idx]);
        return qs_silu_f32(gv) * uv;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load8(
        QS_CONST_REF(Bindings) b,
        int m,
        int k0,
        int inter,
        thread float& v0,
        thread float& v1,
        thread float& v2,
        thread float& v3,
        thread float& v4,
        thread float& v5,
        thread float& v6,
        thread float& v7
    ) {
        const device bfloat* y1 = reinterpret_cast<const device bfloat*>(b.qs__op_y1);
        const size_t in_base = (size_t)m * (size_t)(2 * inter);
        const metal::vec<bfloat, 4> g0 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(y1 + in_base + (size_t)k0);
        const metal::vec<bfloat, 4> g1 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(y1 + in_base + (size_t)k0 + 4u);
        const metal::vec<bfloat, 4> u0 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(y1 + in_base + (size_t)inter + (size_t)k0);
        const metal::vec<bfloat, 4> u1 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(y1 + in_base + (size_t)inter + (size_t)k0 + 4u);

        auto sw = [](bfloat g_bf, bfloat u_bf) __attribute__((always_inline)) -> float {
            const float gv = float(g_bf);
            return (gv / (1.0f + metal::exp(-gv))) * float(u_bf);
        };
        v0 = sw(g0[0], u0[0]);
        v1 = sw(g0[1], u0[1]);
        v2 = sw(g0[2], u0[2]);
        v3 = sw(g0[3], u0[3]);
        v4 = sw(g1[0], u1[0]);
        v5 = sw(g1[1], u1[1]);
        v6 = sw(g1[2], u1[2]);
        v7 = sw(g1[3], u1[3]);
    }
#endif
};

struct Bf16Vec4PairStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_act_rot[(size_t)ctx.row_idx * (size_t)TNX_SUPPORTED_INTER + (size_t)ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store8(
        QS_CONST_REF(Bindings) b,
        int m,
        int k0,
        int inter,
        float v0,
        float v1,
        float v2,
        float v3,
        float v4,
        float v5,
        float v6,
        float v7
    ) {
        device bfloat* act_rot = reinterpret_cast<device bfloat*>(b.qs__op_act_rot);
        const size_t out_off = (size_t)m * (size_t)inter + (size_t)k0;
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(act_rot + out_off) =
            metal::vec<bfloat, 4>(bfloat(v0), bfloat(v1), bfloat(v2), bfloat(v3));
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(act_rot + out_off + 4u) =
            metal::vec<bfloat, 4>(bfloat(v4), bfloat(v5), bfloat(v6), bfloat(v7));
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename StoreT>
struct qs_fwht256_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_fwht256_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

struct Fwht256RowCore {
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
        typedef typename Binding::in_t InLoader;
        typedef typename qs_fwht256_unwrap_store<typename Binding::store_t>::type Store;

        const int g = (int)QS_BLOCK_IDX_X();
        const int m = (int)QS_BLOCK_IDX_Y();
        const qs_u32 lane = QS_HW_LANE_ID();
        (void)p;
        constexpr int inter = InLoader::kInter;
        const int k0 = g * 256 + (int)lane * 8;

        // 8 scalar SSA lanes (strictly zero private stack allocas in Metal 4.0 AIR).
        float v0, v1, v2, v3, v4, v5, v6, v7;
        InLoader::load8(b, m, k0, inter, v0, v1, v2, v3, v4, v5, v6, v7);

        // Exact SplitMix64 sign flip (matches `TNX_SPLITMIX_SIGN` / `sign_lut.zig` bit-for-bit).
        v0 *= tnx_splitmix_sign((size_t)(k0 + 0));
        v1 *= tnx_splitmix_sign((size_t)(k0 + 1));
        v2 *= tnx_splitmix_sign((size_t)(k0 + 2));
        v3 *= tnx_splitmix_sign((size_t)(k0 + 3));
        v4 *= tnx_splitmix_sign((size_t)(k0 + 4));
        v5 *= tnx_splitmix_sign((size_t)(k0 + 5));
        v6 *= tnx_splitmix_sign((size_t)(k0 + 6));
        v7 *= tnx_splitmix_sign((size_t)(k0 + 7));

        // Radix-2 FWHT-256: 3 local stages (bit = 1, 2, 4)
        {
            const float t0 = v0 + v1; const float t1 = v0 - v1;
            const float t2 = v2 + v3; const float t3 = v2 - v3;
            const float t4 = v4 + v5; const float t5 = v4 - v5;
            const float t6 = v6 + v7; const float t7 = v6 - v7;
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
            v4 = t4; v5 = t5; v6 = t6; v7 = t7;
        }
        {
            const float t0 = v0 + v2; const float t2 = v0 - v2;
            const float t1 = v1 + v3; const float t3 = v1 - v3;
            const float t4 = v4 + v6; const float t6 = v4 - v6;
            const float t5 = v5 + v7; const float t7 = v5 - v7;
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
            v4 = t4; v5 = t5; v6 = t6; v7 = t7;
        }
        {
            const float t0 = v0 + v4; const float t4 = v0 - v4;
            const float t1 = v1 + v5; const float t5 = v1 - v5;
            const float t2 = v2 + v6; const float t6 = v2 - v6;
            const float t3 = v3 + v7; const float t7 = v3 - v7;
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
            v4 = t4; v5 = t5; v6 = t6; v7 = t7;
        }

        // 5 simdgroup shuffle stages (lb = 1, 2, 4, 8, 16)
        auto shuf_stage = [&](ushort lb) __attribute__((always_inline)) {
            const bool hi = (lane & (qs_u32)lb) != 0u;
            const float o0 = metal::simd_shuffle_xor(v0, lb); v0 = hi ? (o0 - v0) : (v0 + o0);
            const float o1 = metal::simd_shuffle_xor(v1, lb); v1 = hi ? (o1 - v1) : (v1 + o1);
            const float o2 = metal::simd_shuffle_xor(v2, lb); v2 = hi ? (o2 - v2) : (v2 + o2);
            const float o3 = metal::simd_shuffle_xor(v3, lb); v3 = hi ? (o3 - v3) : (v3 + o3);
            const float o4 = metal::simd_shuffle_xor(v4, lb); v4 = hi ? (o4 - v4) : (v4 + o4);
            const float o5 = metal::simd_shuffle_xor(v5, lb); v5 = hi ? (o5 - v5) : (v5 + o5);
            const float o6 = metal::simd_shuffle_xor(v6, lb); v6 = hi ? (o6 - v6) : (v6 + o6);
            const float o7 = metal::simd_shuffle_xor(v7, lb); v7 = hi ? (o7 - v7) : (v7 + o7);
        };
        shuf_stage(1u);
        shuf_stage(2u);
        shuf_stage(4u);
        shuf_stage(8u);
        shuf_stage(16u);

        // Exact 1 / sqrt(256) = 0.0625f (`0x3D800000u`)
        const float inv_s256 = as_type<float>(0x3D800000u);
        v0 *= inv_s256;
        v1 *= inv_s256;
        v2 *= inv_s256;
        v3 *= inv_s256;
        v4 *= inv_s256;
        v5 *= inv_s256;
        v6 *= inv_s256;
        v7 *= inv_s256;

        Store::store8(b, m, k0, inter, v0, v1, v2, v3, v4, v5, v6, v7);
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_FWHT256_ROW_CORE_QKH_HPP
