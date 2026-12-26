// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 FWHT-256 Row Transform Core (`Fwht256RowCore`) and reusable hooks.
//
// Zero threadgroup memory (`smem_bytes() == 0`), zero barriers, zero stack allocas (8 scalar SSA
// accumulators `v0..v7`), zero runtime branches for `INTER <= 16384` (single 32-bit `TNX_SIGN_BITS`
// word load), and 16-byte `uint4` loads/stores. Exact 0-ULP equivalence with verbatim
// `src/w8a8/hint8_moe_fused.metal` (`FUSED_MOE_MODE == 6`, `hint8_moe_swiglu_rot`).
//
// Reusable KGDAG hook exported for other cores (e.g. `MoeRotRouterGateCore` via `.in.epilogue`):
//   - `qs_hooks::Fwht256TransformHook`: single owner of the 256-point FWHT butterfly and
//     SplitMix64 sign-mask flip (zero duplication across cores).
//
// Swappable KGDAG slots (zero direct buffer accesses in core):
//   - `Binding::in_t`    (`SwigluBf16PairLoader`): loads `gate[0..7]` and `up[0..7]` from `[M, 2*INTER]`
//                         via 16-byte `uint4` loads and computes exact `.mlx_safe` `silu(gate) * up`
//   - `Binding::store_t` (`Bf16Vec4PairStore`): stores 8 BF16 outputs via a single 16-byte `uint4` store
//
// Grid: `(INTER / 256, M, 1)`, Threadgroup: `(32, 1, 1)` (1 simdgroup per `(row m, 256-col block g)`).
// Requires `qs_kernel.h` and `SIGN_LUT_HEADER` (`TNX_SIGN_BITS`, `tnx_splitmix_sign`) at build time.

#ifndef QS_FWHT256_ROW_CORE_QKH_HPP
#define QS_FWHT256_ROW_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#ifndef TNX_SUPPORTED_INTER
#error "TNX_SUPPORTED_INTER must be defined by turbonax-fusion-gen from graphs.SUPPORTED_INTER"
#endif

namespace qs_hooks {

/// Reusable KGDAG transform hook owning both the 8-element SplitMix64 sign flip and the
/// 256-point scaled FWHT butterfly (`1 / sqrt(256) = 0.0625f`). Shared across `Fwht256RowCore`
/// and `MoeRotRouterGateCore` (attached via `.in.epilogue` `QsChain`) with zero butterfly duplication.
struct Fwht256TransformHook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        return v * tnx_splitmix_sign((size_t)ctx.col_idx);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <int kMaxK>
    static QS_DEVICE QS_FORCEINLINE void apply_sign_mask8(
        int k0,
        thread float& v0,
        thread float& v1,
        thread float& v2,
        thread float& v3,
        thread float& v4,
        thread float& v5,
        thread float& v6,
        thread float& v7
    ) {
        if constexpr (kMaxK <= 16384) {
            // Single 32-bit constant-LUT word load via shared `tnx_sign_mask8_lut`: zero runtime
            // branches, zero 64-bit SplitMix64 fallback blocks, 0-ULP identical to `tnx_splitmix_sign`.
            const uint mask8 = tnx_sign_mask8_lut((size_t)(uint)k0);
            v0 = ((mask8 & 1u) != 0u) ? -v0 : v0;
            v1 = (((mask8 >> 1u) & 1u) != 0u) ? -v1 : v1;
            v2 = (((mask8 >> 2u) & 1u) != 0u) ? -v2 : v2;
            v3 = (((mask8 >> 3u) & 1u) != 0u) ? -v3 : v3;
            v4 = (((mask8 >> 4u) & 1u) != 0u) ? -v4 : v4;
            v5 = (((mask8 >> 5u) & 1u) != 0u) ? -v5 : v5;
            v6 = (((mask8 >> 6u) & 1u) != 0u) ? -v6 : v6;
            v7 = (((mask8 >> 7u) & 1u) != 0u) ? -v7 : v7;
        } else {
            v0 *= tnx_splitmix_sign((size_t)(k0 + 0));
            v1 *= tnx_splitmix_sign((size_t)(k0 + 1));
            v2 *= tnx_splitmix_sign((size_t)(k0 + 2));
            v3 *= tnx_splitmix_sign((size_t)(k0 + 3));
            v4 *= tnx_splitmix_sign((size_t)(k0 + 4));
            v5 *= tnx_splitmix_sign((size_t)(k0 + 5));
            v6 *= tnx_splitmix_sign((size_t)(k0 + 6));
            v7 *= tnx_splitmix_sign((size_t)(k0 + 7));
        }
    }

    static QS_DEVICE QS_FORCEINLINE void fwht256_scaled(
        thread float& v0,
        thread float& v1,
        thread float& v2,
        thread float& v3,
        thread float& v4,
        thread float& v5,
        thread float& v6,
        thread float& v7,
        qs_u32 lane
    ) {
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
    }

    static QS_DEVICE QS_FORCEINLINE void fwht128_scaled(
        thread float& v0,
        thread float& v1,
        thread float& v2,
        thread float& v3,
        qs_u32 lane,
        float inv_s
    ) {
        {
            const float t0 = v0 + v1; const float t1 = v0 - v1;
            const float t2 = v2 + v3; const float t3 = v2 - v3;
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
        }
        {
            const float t0 = v0 + v2; const float t2 = v0 - v2;
            const float t1 = v1 + v3; const float t3 = v1 - v3;
            v0 = t0; v1 = t1; v2 = t2; v3 = t3;
        }
        auto shuf4 = [&](ushort lb) __attribute__((always_inline)) {
            const bool hi = (lane & (qs_u32)lb) != 0u;
            const float o0 = metal::simd_shuffle_xor(v0, lb); v0 = hi ? (o0 - v0) : (v0 + o0);
            const float o1 = metal::simd_shuffle_xor(v1, lb); v1 = hi ? (o1 - v1) : (v1 + o1);
            const float o2 = metal::simd_shuffle_xor(v2, lb); v2 = hi ? (o2 - v2) : (v2 + o2);
            const float o3 = metal::simd_shuffle_xor(v3, lb); v3 = hi ? (o3 - v3) : (v3 + o3);
        };
        shuf4(1u);
        shuf4(2u);
        shuf4(4u);
        shuf4(8u);
        shuf4(16u);
        v0 *= inv_s; v1 *= inv_s; v2 *= inv_s; v3 *= inv_s;
    }

    static QS_DEVICE QS_FORCEINLINE void fwht64_scaled(
        thread float& v0,
        thread float& v1,
        qs_u32 lane,
        float inv_s
    ) {
        {
            const float t0 = v0 + v1; const float t1 = v0 - v1;
            v0 = t0; v1 = t1;
        }
        auto shuf2 = [&](ushort lb) __attribute__((always_inline)) {
            const bool hi = (lane & (qs_u32)lb) != 0u;
            const float o0 = metal::simd_shuffle_xor(v0, lb); v0 = hi ? (o0 - v0) : (v0 + o0);
            const float o1 = metal::simd_shuffle_xor(v1, lb); v1 = hi ? (o1 - v1) : (v1 + o1);
        };
        shuf2(1u);
        shuf2(2u);
        shuf2(4u);
        shuf2(8u);
        shuf2(16u);
        v0 *= inv_s; v1 *= inv_s;
    }
#endif
};

struct SwigluBf16PairLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kInter = TNX_SUPPORTED_INTER;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const size_t base = (size_t)ctx.row_idx * (size_t)(2 * kInter);
        const float gv = qs_bf16_to_f32(ctx.qs__op_y1[base + (size_t)ctx.col_idx]);
        const float uv = qs_bf16_to_f32(ctx.qs__op_y1[base + (size_t)kInter + (size_t)ctx.col_idx]);
        return qs_silu_precise_f32(gv) * uv;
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
        // 16-byte aligned uint4 loads (inter is multiple of 256, k0 is multiple of 8 bf16 = 16 B).
        const uint4 gv_raw = *reinterpret_cast<const device uint4*>(y1 + in_base + (size_t)k0);
        const uint4 uv_raw = *reinterpret_cast<const device uint4*>(y1 + in_base + (size_t)inter + (size_t)k0);
        const metal::vec<bfloat, 4> g0 = as_type<metal::vec<bfloat, 4>>(gv_raw.xy);
        const metal::vec<bfloat, 4> g1 = as_type<metal::vec<bfloat, 4>>(gv_raw.zw);
        const metal::vec<bfloat, 4> u0 = as_type<metal::vec<bfloat, 4>>(uv_raw.xy);
        const metal::vec<bfloat, 4> u1 = as_type<metal::vec<bfloat, 4>>(uv_raw.zw);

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
        const metal::vec<bfloat, 4> o0 = metal::vec<bfloat, 4>(bfloat(v0), bfloat(v1), bfloat(v2), bfloat(v3));
        const metal::vec<bfloat, 4> o1 = metal::vec<bfloat, 4>(bfloat(v4), bfloat(v5), bfloat(v6), bfloat(v7));
        *reinterpret_cast<device uint4*>(act_rot + out_off) = uint4(as_type<uint2>(o0), as_type<uint2>(o1));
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

        ::qs_hooks::Fwht256TransformHook::template apply_sign_mask8<inter>(
            k0, v0, v1, v2, v3, v4, v5, v6, v7);
        ::qs_hooks::Fwht256TransformHook::fwht256_scaled(
            v0, v1, v2, v3, v4, v5, v6, v7, lane);

        Store::store8(b, m, k0, inter, v0, v1, v2, v3, v4, v5, v6, v7);
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_FWHT256_ROW_CORE_QKH_HPP
