// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Hardware NAX W8A16 GEMV Core (`NaxW8A16Core`, `groups/nax_int8/`).
//
// Exact 0-ULP equivalence with verbatim:
//   1. `src/w8a8/hint8_w8a16_b256.metal` (I8-H256-B256F, `ws [K/256, N]`):
//      - Pre-rotated single `x_rot [M, K]` bf16 (`M = 1..32`, `BM in {16, 8}`, `(BN, KS) in {(64,2), (32,4), (32,2)}`),
//        covering served TSV row `L248` (`tnx_hint8_w8a16_b256_bn32_ks4`).
//      - Pre-rotated `MULTI3` (`x0, x1, x2` with runtime `n_split0, n_split1` multiples of 32).
//      - Single-launch inline `ROT_X` (`x [M, K]` in `bf16`/`f16`/`f32`, `M = 1..8`, `MAX_M in {4, 8}`,
//        SplitMix64 sign LUT + FWHT256 staged in `tg_sram` with stride 264 bf16, reused for cross-SG reduction).
//   2. `src/w8a8/hint8_w8a16_hw.metal` (I8-H256-RF row-scale, `ws [N]`):
//      - Pre-rotated single or `MULTI3` (`M = 1..16`, `BM = 16`, `(BN, KS) in {(64,2), (32,4)}`, `0` stack allocas).
//
// Composable KGDAG slots (zero direct buffer accesses in core):
//   - `.in`    (`W8A16B256Single*Loader`, `W8A16B256Multi3*Loader`, `W8A16B256RotX*Loader`,
//              `W8A16HwSingle*Loader`, `W8A16HwMulti3*Loader`): owns tile constants, scale mode,
//              input selection / inline FWHT256 staging, and scale loads.
//   - `.store` (`W8A16Bf16Store`, `W8A16F16Store`, `W8A16F32Store`): owns output conversion and bounds-checked writes.
//
// Math mode: `.mlx_safe` (matches served TSV L248).

#ifndef QS_NAX_W8A16_CORE_QKH_HPP
#define QS_NAX_W8A16_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

namespace qs_hooks {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
template <int CAP, typename C>
static QS_DEVICE QS_FORCEINLINE ulong qs_w8a16_held_mask(thread C& c, thread bool& over) {
    static_assert(CAP <= 64, "one bit an element");
    over = over || short(c.get_capacity()) > CAP;
    ulong m = 0;
#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; ++i) {
        m |= (i < short(c.get_capacity()) && c.is_valid_element(i)) ? (1ul << i) : 0ul;
    }
    return m;
}
#endif

QS_DEVICE QS_FORCEINLINE qs_f16 qs_w8a16_f32_to_f16(float v) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    qs_f16 out;
    out.bits = as_type<ushort>(half(v));
    return out;
#else
    (void)v;
    qs_f16 out = {};
    return out;
#endif
}

/// Loader policy for `hint8_w8a16_b256` pre-rotated (`MULTI3 == 0` or `1`).
template <int BM_V, int CB_V, int KS_V, bool MULTI3_V>
struct W8A16B256PreRotLoaderImpl {
    QS_STATIC_CONSTEXPR bool kIsB256 = true;
    QS_STATIC_CONSTEXPR bool kIsRotX = false;
    QS_STATIC_CONSTEXPR bool kIsMulti3 = MULTI3_V;
    QS_STATIC_CONSTEXPR int kBm = BM_V;
    QS_STATIC_CONSTEXPR int kCb = CB_V;
    QS_STATIC_CONSTEXPR int kKs = KS_V;
    QS_STATIC_CONSTEXPR int kNsg = CB_V * KS_V;
    QS_STATIC_CONSTEXPR int kMaxM = BM_V;
    QS_STATIC_CONSTEXPR int kFg = 256;
    QS_STATIC_CONSTEXPR int kCap = 16;
    QS_STATIC_CONSTEXPR int kRedStride = kCap * 32;
    QS_STATIC_CONSTEXPR qs_u32 kSmemBytes = qs_u32((KS_V > 1) ? (CB_V * (KS_V - 1) * kRedStride * 4) : 0);

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* x_ptr_for_col(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        int col0
    ) {
        if constexpr (MULTI3_V) {
            if (col0 < int(p.qs__op_n_split0)) return reinterpret_cast<const device bfloat*>(b.qs__op_x0);
            if (col0 < int(p.qs__op_n_split1)) return reinterpret_cast<const device bfloat*>(b.qs__op_x1);
            return reinterpret_cast<const device bfloat*>(b.qs__op_x2);
        } else {
            (void)p;
            (void)col0;
            return reinterpret_cast<const device bfloat*>(b.qs__op_x_rot);
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int8_t* wq_ptr(QS_CONST_REF(Bindings) b) {
        return const_cast<device int8_t*>(reinterpret_cast<const device int8_t*>(b.qs__op_wq));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_ws_b256(
        QS_CONST_REF(Bindings) b,
        int g,
        int col,
        int n_cols
    ) {
        return (col < n_cols) ? float(b.qs__op_ws[size_t(g) * size_t(n_cols) + size_t(col)]) : 0.0f;
    }
#endif
};

/// Loader policy for `hint8_w8a16_b256` single-launch inline `W8A16_ROT_X` (`M = 1..MAX_M`, `XT_KIND`: 0=bf16, 1=f16, 2=f32).
template <int BM_V, int CB_V, int KS_V, int MAX_M_V, int XT_KIND>
struct W8A16B256RotXLoaderImpl {
    QS_STATIC_CONSTEXPR bool kIsB256 = true;
    QS_STATIC_CONSTEXPR bool kIsRotX = true;
    QS_STATIC_CONSTEXPR bool kIsMulti3 = false;
    QS_STATIC_CONSTEXPR int kBm = BM_V;
    QS_STATIC_CONSTEXPR int kCb = CB_V;
    QS_STATIC_CONSTEXPR int kKs = KS_V;
    QS_STATIC_CONSTEXPR int kNsg = CB_V * KS_V;
    QS_STATIC_CONSTEXPR int kMaxM = MAX_M_V;
    QS_STATIC_CONSTEXPR int kFg = 256;
    QS_STATIC_CONSTEXPR int kCap = 16;
    QS_STATIC_CONSTEXPR int kRedStride = kCap * 32;
    QS_STATIC_CONSTEXPR int kSgXStride = 264;
    QS_STATIC_CONSTEXPR int kTgXBytes = kNsg * MAX_M_V * kSgXStride * 2;
    QS_STATIC_CONSTEXPR int kTgRedBytes = (KS_V > 1) ? (CB_V * (KS_V - 1) * kRedStride * 4) : 0;
    QS_STATIC_CONSTEXPR qs_u32 kSmemBytes = qs_u32(((kTgXBytes > kTgRedBytes ? kTgXBytes : kTgRedBytes) + 15) & ~15);

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE uint sign_mask8(size_t k_aligned8) {
        if (k_aligned8 + 8u <= 16384u) {
            return (TNX_SIGN_BITS[k_aligned8 >> 5] >> uint(k_aligned8 & 31u)) & 0xFFu;
        }
        uint mask = 0u;
#pragma clang loop unroll(full)
        for (uint r = 0u; r < 8u; ++r) {
            ulong z = ulong(k_aligned8 + size_t(r)) + 0x9E3779B97F4A7C15ul;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
            z = z ^ (z >> 31);
            if ((z & 1ul) != 0ul) mask |= (1u << r);
        }
        return mask;
    }

    static QS_DEVICE QS_FORCEINLINE void fwht256_scalar(
        thread float& v0,
        thread float& v1,
        thread float& v2,
        thread float& v3,
        thread float& v4,
        thread float& v5,
        thread float& v6,
        thread float& v7,
        uint lane
    ) {
        // bit = 1
        { const float a0 = v0 + v1, b0 = v0 - v1; v0 = a0; v1 = b0; }
        { const float a1 = v2 + v3, b1 = v2 - v3; v2 = a1; v3 = b1; }
        { const float a2 = v4 + v5, b2 = v4 - v5; v4 = a2; v5 = b2; }
        { const float a3 = v6 + v7, b3 = v6 - v7; v6 = a3; v7 = b3; }
        // bit = 2
        { const float a0 = v0 + v2, b0 = v0 - v2; v0 = a0; v2 = b0; }
        { const float a1 = v1 + v3, b1 = v1 - v3; v1 = a1; v3 = b1; }
        { const float a2 = v4 + v6, b2 = v4 - v6; v4 = a2; v6 = b2; }
        { const float a3 = v5 + v7, b3 = v5 - v7; v5 = a3; v7 = b3; }
        // bit = 4
        { const float a0 = v0 + v4, b0 = v0 - v4; v0 = a0; v4 = b0; }
        { const float a1 = v1 + v5, b1 = v1 - v5; v1 = a1; v5 = b1; }
        { const float a2 = v2 + v6, b2 = v2 - v6; v2 = a2; v6 = b2; }
        { const float a3 = v3 + v7, b3 = v3 - v7; v3 = a3; v7 = b3; }
        // bit = 8, 16, 32, 64, 128 -> lane xor 1, 2, 4, 8, 16
#pragma clang loop unroll(full)
        for (ushort lb_ = 1u; lb_ <= 16u; lb_ <<= 1) {
            const bool hi = (lane & lb_) != 0u;
            const float o0 = metal::simd_shuffle_xor(v0, lb_); v0 = hi ? (o0 - v0) : (v0 + o0);
            const float o1 = metal::simd_shuffle_xor(v1, lb_); v1 = hi ? (o1 - v1) : (v1 + o1);
            const float o2 = metal::simd_shuffle_xor(v2, lb_); v2 = hi ? (o2 - v2) : (v2 + o2);
            const float o3 = metal::simd_shuffle_xor(v3, lb_); v3 = hi ? (o3 - v3) : (v3 + o3);
            const float o4 = metal::simd_shuffle_xor(v4, lb_); v4 = hi ? (o4 - v4) : (v4 + o4);
            const float o5 = metal::simd_shuffle_xor(v5, lb_); v5 = hi ? (o5 - v5) : (v5 + o5);
            const float o6 = metal::simd_shuffle_xor(v6, lb_); v6 = hi ? (o6 - v6) : (v6 + o6);
            const float o7 = metal::simd_shuffle_xor(v7, lb_); v7 = hi ? (o7 - v7) : (v7 + o7);
        }
        const float inv_s256_ = as_type<float>(0x3D800000u);
        v0 *= inv_s256_; v1 *= inv_s256_; v2 *= inv_s256_; v3 *= inv_s256_;
        v4 *= inv_s256_; v5 *= inv_s256_; v6 *= inv_s256_; v7 *= inv_s256_;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void stage_rot_x_block(
        QS_CONST_REF(Bindings) b,
        threadgroup bfloat* sg_x_ptr,
        int m_rows,
        int k_dim,
        int k_begin,
        uint lane
    ) {
        const int k0 = k_begin + int(lane) * 8;
        const uint mask = sign_mask8(size_t(k0));
        for (int m = 0; m < m_rows; ++m) {
            const size_t base = size_t(m) * size_t(k_dim) + size_t(k0);
            float v0, v1, v2, v3, v4, v5, v6, v7;
            if constexpr (XT_KIND == 0) {
                const uint4 xu = *reinterpret_cast<const device uint4*>(reinterpret_cast<const device bfloat*>(b.qs__op_x) + base);
                const vec<bfloat, 4> x0_v = as_type<vec<bfloat, 4>>(xu.xy);
                const vec<bfloat, 4> x1_v = as_type<vec<bfloat, 4>>(xu.zw);
                v0 = float(x0_v[0]) * (((mask >> 0) & 1u) ? -1.0f : 1.0f);
                v1 = float(x0_v[1]) * (((mask >> 1) & 1u) ? -1.0f : 1.0f);
                v2 = float(x0_v[2]) * (((mask >> 2) & 1u) ? -1.0f : 1.0f);
                v3 = float(x0_v[3]) * (((mask >> 3) & 1u) ? -1.0f : 1.0f);
                v4 = float(x1_v[0]) * (((mask >> 4) & 1u) ? -1.0f : 1.0f);
                v5 = float(x1_v[1]) * (((mask >> 5) & 1u) ? -1.0f : 1.0f);
                v6 = float(x1_v[2]) * (((mask >> 6) & 1u) ? -1.0f : 1.0f);
                v7 = float(x1_v[3]) * (((mask >> 7) & 1u) ? -1.0f : 1.0f);
            } else if constexpr (XT_KIND == 1) {
                const uint4 xu = *reinterpret_cast<const device uint4*>(reinterpret_cast<const device half*>(b.qs__op_x) + base);
                const vec<half, 4> x0_v = as_type<vec<half, 4>>(xu.xy);
                const vec<half, 4> x1_v = as_type<vec<half, 4>>(xu.zw);
                v0 = float(x0_v[0]) * (((mask >> 0) & 1u) ? -1.0f : 1.0f);
                v1 = float(x0_v[1]) * (((mask >> 1) & 1u) ? -1.0f : 1.0f);
                v2 = float(x0_v[2]) * (((mask >> 2) & 1u) ? -1.0f : 1.0f);
                v3 = float(x0_v[3]) * (((mask >> 3) & 1u) ? -1.0f : 1.0f);
                v4 = float(x1_v[0]) * (((mask >> 4) & 1u) ? -1.0f : 1.0f);
                v5 = float(x1_v[1]) * (((mask >> 5) & 1u) ? -1.0f : 1.0f);
                v6 = float(x1_v[2]) * (((mask >> 6) & 1u) ? -1.0f : 1.0f);
                v7 = float(x1_v[3]) * (((mask >> 7) & 1u) ? -1.0f : 1.0f);
            } else {
                const device float* xf = b.qs__op_x;
                const float4 x0_v = *reinterpret_cast<const device float4*>(xf + base);
                const float4 x1_v = *reinterpret_cast<const device float4*>(xf + base + 4);
                v0 = x0_v[0] * (((mask >> 0) & 1u) ? -1.0f : 1.0f);
                v1 = x0_v[1] * (((mask >> 1) & 1u) ? -1.0f : 1.0f);
                v2 = x0_v[2] * (((mask >> 2) & 1u) ? -1.0f : 1.0f);
                v3 = x0_v[3] * (((mask >> 3) & 1u) ? -1.0f : 1.0f);
                v4 = x1_v[0] * (((mask >> 4) & 1u) ? -1.0f : 1.0f);
                v5 = x1_v[1] * (((mask >> 5) & 1u) ? -1.0f : 1.0f);
                v6 = x1_v[2] * (((mask >> 6) & 1u) ? -1.0f : 1.0f);
                v7 = x1_v[3] * (((mask >> 7) & 1u) ? -1.0f : 1.0f);
            }
            fwht256_scalar(v0, v1, v2, v3, v4, v5, v6, v7, lane);
            *reinterpret_cast<threadgroup vec<bfloat, 8>*>(sg_x_ptr + size_t(m) * size_t(kSgXStride) + size_t(lane) * 8) =
                vec<bfloat, 8>(
                    bfloat(v0), bfloat(v1), bfloat(v2), bfloat(v3),
                    bfloat(v4), bfloat(v5), bfloat(v6), bfloat(v7));
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int8_t* wq_ptr(QS_CONST_REF(Bindings) b) {
        return const_cast<device int8_t*>(reinterpret_cast<const device int8_t*>(b.qs__op_wq));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_ws_b256(
        QS_CONST_REF(Bindings) b,
        int g,
        int col,
        int n_cols
    ) {
        return (col < n_cols) ? float(b.qs__op_ws[size_t(g) * size_t(n_cols) + size_t(col)]) : 0.0f;
    }
#endif
};

/// Loader policy for `hint8_w8a16_hw` RF row-scale (`M = 1..16`, `ws [N]`, `MULTI3 == 0` or `1`).
template <int CB_V, int KS_V, bool MULTI3_V>
struct W8A16HwRfLoaderImpl {
    QS_STATIC_CONSTEXPR bool kIsB256 = false;
    QS_STATIC_CONSTEXPR bool kIsRotX = false;
    QS_STATIC_CONSTEXPR bool kIsMulti3 = MULTI3_V;
    QS_STATIC_CONSTEXPR int kBm = 16;
    QS_STATIC_CONSTEXPR int kCb = CB_V;
    QS_STATIC_CONSTEXPR int kKs = KS_V;
    QS_STATIC_CONSTEXPR int kNsg = CB_V * KS_V;
    QS_STATIC_CONSTEXPR int kMaxM = 16;
    QS_STATIC_CONSTEXPR int kFg = 64;
    QS_STATIC_CONSTEXPR int kCap = 16;
    QS_STATIC_CONSTEXPR int kRedStride = kCap * 32;
    QS_STATIC_CONSTEXPR qs_u32 kSmemBytes = qs_u32((KS_V > 1) ? (CB_V * (KS_V - 1) * kRedStride * 4) : 0);

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* x_ptr_for_col(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        int col0
    ) {
        if constexpr (MULTI3_V) {
            if (col0 < int(p.qs__op_n_split0)) return reinterpret_cast<const device bfloat*>(b.qs__op_x0);
            if (col0 < int(p.qs__op_n_split1)) return reinterpret_cast<const device bfloat*>(b.qs__op_x1);
            return reinterpret_cast<const device bfloat*>(b.qs__op_x2);
        } else {
            (void)p;
            (void)col0;
            return reinterpret_cast<const device bfloat*>(b.qs__op_x_rot);
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE device int8_t* wq_ptr(QS_CONST_REF(Bindings) b) {
        return const_cast<device int8_t*>(reinterpret_cast<const device int8_t*>(b.qs__op_wq));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_ws_rf(QS_CONST_REF(Bindings) b, int col) {
        return float(b.qs__op_ws[size_t(col)]);
    }
#endif
};

#define QS_DEFINE_W8A16_B256_SINGLE_LOADER(NAME, BM_V, CB_V, KS_V) \
struct NAME { \
    typedef W8A16B256PreRotLoaderImpl<BM_V, CB_V, KS_V, false> Impl; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { \
        return qs_bf16_to_f32(ctx.qs__op_x_rot[0]); \
    } \
};

#define QS_DEFINE_W8A16_B256_MULTI3_LOADER(NAME, BM_V, CB_V, KS_V) \
struct NAME { \
    typedef W8A16B256PreRotLoaderImpl<BM_V, CB_V, KS_V, true> Impl; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { \
        return qs_bf16_to_f32(ctx.qs__op_x0[0]); \
    } \
};

#define QS_DEFINE_W8A16_B256_ROTX_LOADER(NAME, BM_V, CB_V, KS_V, MAX_M_V, XT_KIND, TO_F32) \
struct NAME { \
    typedef W8A16B256RotXLoaderImpl<BM_V, CB_V, KS_V, MAX_M_V, XT_KIND> Impl; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { \
        return TO_F32(ctx.qs__op_x[0]); \
    } \
};

#define QS_DEFINE_W8A16_HW_SINGLE_LOADER(NAME, CB_V, KS_V) \
struct NAME { \
    typedef W8A16HwRfLoaderImpl<CB_V, KS_V, false> Impl; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { \
        return qs_bf16_to_f32(ctx.qs__op_x_rot[0]); \
    } \
};

#define QS_DEFINE_W8A16_HW_MULTI3_LOADER(NAME, CB_V, KS_V) \
struct NAME { \
    typedef W8A16HwRfLoaderImpl<CB_V, KS_V, true> Impl; \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { \
        return qs_bf16_to_f32(ctx.qs__op_x0[0]); \
    } \
};

// B256F pre-rotated single (BM=16 and BM=8)
QS_DEFINE_W8A16_B256_SINGLE_LOADER(W8A16B256Bm16Bn64Ks2Loader, 16, 2, 2)
QS_DEFINE_W8A16_B256_SINGLE_LOADER(W8A16B256Bm16Bn32Ks4Loader, 16, 1, 4)
QS_DEFINE_W8A16_B256_SINGLE_LOADER(W8A16B256Bm16Bn32Ks2Loader, 16, 1, 2)
QS_DEFINE_W8A16_B256_SINGLE_LOADER(W8A16B256Bm8Bn64Ks2Loader,   8, 2, 2)
QS_DEFINE_W8A16_B256_SINGLE_LOADER(W8A16B256Bm8Bn32Ks4Loader,   8, 1, 4)
QS_DEFINE_W8A16_B256_SINGLE_LOADER(W8A16B256Bm8Bn32Ks2Loader,   8, 1, 2)

// B256F pre-rotated MULTI3 (BM=16 and BM=8)
QS_DEFINE_W8A16_B256_MULTI3_LOADER(W8A16B256M3Bm16Bn64Ks2Loader, 16, 2, 2)
QS_DEFINE_W8A16_B256_MULTI3_LOADER(W8A16B256M3Bm16Bn32Ks4Loader, 16, 1, 4)
QS_DEFINE_W8A16_B256_MULTI3_LOADER(W8A16B256M3Bm16Bn32Ks2Loader, 16, 1, 2)
QS_DEFINE_W8A16_B256_MULTI3_LOADER(W8A16B256M3Bm8Bn64Ks2Loader,   8, 2, 2)
QS_DEFINE_W8A16_B256_MULTI3_LOADER(W8A16B256M3Bm8Bn32Ks4Loader,   8, 1, 4)
QS_DEFINE_W8A16_B256_MULTI3_LOADER(W8A16B256M3Bm8Bn32Ks2Loader,   8, 1, 2)

// B256F inline ROT_X (bf16 MAX_M in {4, 8} x BM in {16, 8}; f16/f32 MAX_M=8 x BM=16)
QS_DEFINE_W8A16_B256_ROTX_LOADER(W8A16B256RotBf16M4Bm16Bn64Ks2Loader, 16, 2, 2, 4, 0, qs_bf16_to_f32)
QS_DEFINE_W8A16_B256_ROTX_LOADER(W8A16B256RotBf16M4Bm16Bn32Ks4Loader, 16, 1, 4, 4, 0, qs_bf16_to_f32)
QS_DEFINE_W8A16_B256_ROTX_LOADER(W8A16B256RotBf16M4Bm16Bn32Ks2Loader, 16, 1, 2, 4, 0, qs_bf16_to_f32)
QS_DEFINE_W8A16_B256_ROTX_LOADER(W8A16B256RotBf16M8Bm16Bn64Ks2Loader, 16, 2, 2, 8, 0, qs_bf16_to_f32)
QS_DEFINE_W8A16_B256_ROTX_LOADER(W8A16B256RotBf16M8Bm16Bn32Ks4Loader, 16, 1, 4, 8, 0, qs_bf16_to_f32)
QS_DEFINE_W8A16_B256_ROTX_LOADER(W8A16B256RotBf16M8Bm16Bn32Ks2Loader, 16, 1, 2, 8, 0, qs_bf16_to_f32)
QS_DEFINE_W8A16_B256_ROTX_LOADER(W8A16B256RotBf16M4Bm8Bn64Ks2Loader,   8, 2, 2, 4, 0, qs_bf16_to_f32)
QS_DEFINE_W8A16_B256_ROTX_LOADER(W8A16B256RotBf16M4Bm8Bn32Ks4Loader,   8, 1, 4, 4, 0, qs_bf16_to_f32)
QS_DEFINE_W8A16_B256_ROTX_LOADER(W8A16B256RotBf16M4Bm8Bn32Ks2Loader,   8, 1, 2, 4, 0, qs_bf16_to_f32)
QS_DEFINE_W8A16_B256_ROTX_LOADER(W8A16B256RotBf16M8Bm8Bn64Ks2Loader,   8, 2, 2, 8, 0, qs_bf16_to_f32)
QS_DEFINE_W8A16_B256_ROTX_LOADER(W8A16B256RotBf16M8Bm8Bn32Ks4Loader,   8, 1, 4, 8, 0, qs_bf16_to_f32)
QS_DEFINE_W8A16_B256_ROTX_LOADER(W8A16B256RotBf16M8Bm8Bn32Ks2Loader,   8, 1, 2, 8, 0, qs_bf16_to_f32)
QS_DEFINE_W8A16_B256_ROTX_LOADER(W8A16B256RotF16M8Bm16Bn64Ks2Loader,  16, 2, 2, 8, 1, qs_f16_to_f32)
QS_DEFINE_W8A16_B256_ROTX_LOADER(W8A16B256RotF16M8Bm16Bn32Ks4Loader,  16, 1, 4, 8, 1, qs_f16_to_f32)
QS_DEFINE_W8A16_B256_ROTX_LOADER(W8A16B256RotF32M8Bm16Bn64Ks2Loader,  16, 2, 2, 8, 2, float)
QS_DEFINE_W8A16_B256_ROTX_LOADER(W8A16B256RotF32M8Bm16Bn32Ks4Loader,  16, 1, 4, 8, 2, float)

// HW RF row-scale (single and MULTI3)
QS_DEFINE_W8A16_HW_SINGLE_LOADER(W8A16HwBn64Ks2Loader,   2, 2)
QS_DEFINE_W8A16_HW_SINGLE_LOADER(W8A16HwBn32Ks4Loader,   1, 4)
QS_DEFINE_W8A16_HW_MULTI3_LOADER(W8A16HwM3Bn64Ks2Loader, 2, 2)
QS_DEFINE_W8A16_HW_MULTI3_LOADER(W8A16HwM3Bn32Ks4Loader, 1, 4)

#undef QS_DEFINE_W8A16_B256_SINGLE_LOADER
#undef QS_DEFINE_W8A16_B256_MULTI3_LOADER
#undef QS_DEFINE_W8A16_B256_ROTX_LOADER
#undef QS_DEFINE_W8A16_HW_SINGLE_LOADER
#undef QS_DEFINE_W8A16_HW_MULTI3_LOADER

#define QS_DEFINE_W8A16_STORE(NAME, OUT_HOST_T, OUT_MTL_T, HOST_CONV) \
struct NAME { \
    template <typename CtxT> \
    static QS_DEVICE QS_FORCEINLINE OUT_HOST_T apply(float v, QS_CONST_REF(CtxT) ctx) { \
        const OUT_HOST_T out = HOST_CONV(v); \
        ctx.qs__op_y[0] = out; \
        return out; \
    } \
    template <int CAP, typename C0, typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE void store_b256( \
        QS_CONST_REF(Bindings) b, \
        thread C0& ct_c, \
        const thread float (&acc)[CAP], \
        ulong hm, \
        bool over, \
        int m0, \
        int m_tile, \
        int col0, \
        int n_cols \
    ) { \
        device OUT_MTL_T* y = reinterpret_cast<device OUT_MTL_T*>(b.qs__op_y); \
        if (over) { \
            TNX_FOR_HELD(ct_c, idx_, row_, col_) { \
                if (row_ < m_tile && col0 + col_ < n_cols) { \
                    y[size_t(m0 + row_) * size_t(n_cols) + size_t(col0 + col_)] = OUT_MTL_T(TNX_NAN); \
                } \
            } \
        } else { \
            _Pragma("clang loop unroll(full)") \
            TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) { \
                if (row_ < m_tile && col0 + col_ < n_cols) { \
                    y[size_t(m0 + row_) * size_t(n_cols) + size_t(col0 + col_)] = OUT_MTL_T(acc[idx_]); \
                } \
            } \
        } \
    } \
    template <int CAP, typename Loader, typename C0, typename Bindings> \
    static QS_DEVICE QS_FORCEINLINE void store_hw_rf( \
        QS_CONST_REF(Bindings) b, \
        thread C0& ct_c, \
        ulong hm, \
        bool over, \
        int m_rows, \
        int col0, \
        int n_cols \
    ) { \
        device OUT_MTL_T* y = reinterpret_cast<device OUT_MTL_T*>(b.qs__op_y); \
        if (over) { \
            TNX_FOR_HELD(ct_c, idx_, row_, col_) { \
                if (row_ < m_rows && col0 + col_ < n_cols) { \
                    y[size_t(row_) * size_t(n_cols) + size_t(col0 + col_)] = OUT_MTL_T(TNX_NAN); \
                } \
            } \
        } else { \
            _Pragma("clang loop unroll(full)") \
            TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) { \
                if (row_ < m_rows && col0 + col_ < n_cols) { \
                    y[size_t(row_) * size_t(n_cols) + size_t(col0 + col_)] = \
                        OUT_MTL_T(ct_c[idx_] * Loader::load_ws_rf(b, col0 + col_)); \
                } \
            } \
        } \
    } \
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
QS_DEFINE_W8A16_STORE(W8A16Bf16Store, qs_bf16, bfloat, qs_f32_to_bf16_rne)
QS_DEFINE_W8A16_STORE(W8A16F16Store,  qs_f16,  half,   qs_w8a16_f32_to_f16)
QS_DEFINE_W8A16_STORE(W8A16F32Store,  float,   float,  float)
#else
QS_DEFINE_W8A16_STORE(W8A16Bf16Store, qs_bf16, qs_bf16, qs_f32_to_bf16_rne)
QS_DEFINE_W8A16_STORE(W8A16F16Store,  qs_f16,  qs_f16,  qs_w8a16_f32_to_f16)
QS_DEFINE_W8A16_STORE(W8A16F32Store,  float,   float,   float)
#endif
#undef QS_DEFINE_W8A16_STORE

} // namespace qs_hooks

namespace qs_cores {

struct NaxW8A16Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return Binding::in_t::Impl::kSmemBytes;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace mpp::tensor_ops;
        typedef typename Binding::in_t::Impl Loader;
        typedef typename Binding::store_t Store;

        constexpr int BM_TILE = Loader::kBm;
        constexpr int CB_PER_TG = Loader::kCb;
        constexpr int KS_PER_TG = Loader::kKs;
        constexpr int CAP = Loader::kCap;
        constexpr int RED_STRIDE = Loader::kRedStride;
        static_assert(BM_TILE == 8 || BM_TILE == 16, "NaxW8A16Core BM_TILE");
        static_assert(CB_PER_TG == 1 || CB_PER_TG == 2, "NaxW8A16Core CB_PER_TG");
        static_assert(KS_PER_TG == 2 || KS_PER_TG == 4, "NaxW8A16Core KS_PER_TG");
        static_assert(Loader::kSmemBytes <= 32768u, "NaxW8A16Core SMEM > 32 KiB");

        const int m_rows = int(p.qs__op_m_rows);
        const int n_cols = int(p.qs__op_n_cols);
        const int k_dim = int(p.qs__op_k_dim);

        const int tg_x = int(QS_BLOCK_IDX_X());
        const int tg_col0 = tg_x * (32 * CB_PER_TG);
        if (tg_col0 >= n_cols) return;

        const uint sg = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const int cb = int(sg) / KS_PER_TG;
        const int ks = int(sg) % KS_PER_TG;
        const int col0 = tg_col0 + cb * 32;
        const int n_live = metal::max(0, metal::min(32, n_cols - col0));
        const int safe_col0 = (n_live > 0) ? col0 : 0;
        const int safe_n = (n_live > 0) ? n_live : 1;

        if constexpr (Loader::kIsB256) {
            constexpr int FG = Loader::kFg; // 256
            int m0 = 0;
            int m_tile = 0;
            if constexpr (Loader::kIsRotX) {
                if (m_rows <= 0 || m_rows > Loader::kMaxM) return;
                m0 = 0;
                m_tile = m_rows;
            } else {
                m0 = int(QS_BLOCK_IDX_Y()) * BM_TILE;
                m_tile = metal::min(BM_TILE, m_rows - m0);
                if (m_tile <= 0) return;
            }

            constexpr auto desc = matmul2d_descriptor(
                BM_TILE, 32, FG, false, true, false,
                matmul2d_descriptor::mode::multiply);
            matmul2d<desc, metal::execution_simdgroup> gemm_op;

            tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB0(
                Loader::wq_ptr(b) + size_t(safe_col0) * size_t(k_dim),
                dextents<int32_t, 2>(FG, safe_n),
                array<int32_t, 2>({1, k_dim}));

            if constexpr (Loader::kIsRotX) {
                threadgroup bfloat* sg_x_ptr =
                    reinterpret_cast<threadgroup bfloat*>(smem_raw) +
                    size_t(sg) * size_t(Loader::kMaxM) * size_t(Loader::kSgXStride);
                tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tA0(
                    sg_x_ptr,
                    dextents<int32_t, 2>(FG, m_rows),
                    array<int32_t, 2>({1, Loader::kSgXStride}));
                auto ct_c = gemm_op.template get_destination_cooperative_tensor<
                    decltype(tA0), decltype(tB0), float>();

                bool over = false;
                const ulong hm = ::qs_hooks::qs_w8a16_held_mask<CAP>(ct_c, over);

                float acc[CAP];
#pragma clang loop unroll(full)
                for (short idx_ = 0; idx_ < CAP; ++idx_) acc[idx_] = 0.0f;

                const int nb = k_dim / FG;
                const int per_g = (nb + KS_PER_TG - 1) / KS_PER_TG;
                const int g0 = ks * per_g;
                const int g1 = metal::min(nb, g0 + per_g);

                if (n_live > 0) {
                    for (int g = g0; g < g1; ++g) {
                        const int k_begin = g * FG;
                        Loader::stage_rot_x_block(b, sg_x_ptr, m_rows, k_dim, k_begin, lane);
                        simdgroup_barrier(mem_flags::mem_threadgroup);
                        tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tA(
                            sg_x_ptr,
                            dextents<int32_t, 2>(FG, m_rows),
                            array<int32_t, 2>({1, Loader::kSgXStride}));
                        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
                            Loader::wq_ptr(b) + size_t(safe_col0) * size_t(k_dim) + size_t(k_begin),
                            dextents<int32_t, 2>(FG, safe_n),
                            array<int32_t, 2>({1, k_dim}));
                        gemm_op.run(tA, tB, ct_c);
                        simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
                        TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
                            (void)row_;
                            const float wsv = Loader::load_ws_b256(b, g, safe_col0 + col_, n_cols);
                            acc[idx_] = metal::fma(ct_c[idx_], wsv, acc[idx_]);
                        }
                    }
                }

                // Wait for every simdgroup's tA reads from smem_raw before reusing as reduction buffer.
                threadgroup_barrier(mem_flags::mem_threadgroup);
                threadgroup float* red = reinterpret_cast<threadgroup float*>(smem_raw);
                if (n_live > 0 && ks > 0) {
                    const int base = (cb * (KS_PER_TG - 1) + (ks - 1)) * RED_STRIDE;
#pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN_V(hm, CAP, idx_) {
                        red[base + int(idx_) * 32 + int(lane)] = acc[idx_];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (ks != 0 || n_live == 0) return;
#pragma clang loop unroll(full)
                for (int s = 1; s < KS_PER_TG; ++s) {
                    const int base = (cb * (KS_PER_TG - 1) + (s - 1)) * RED_STRIDE;
#pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN_V(hm, CAP, idx_) {
                        acc[idx_] += red[base + int(idx_) * 32 + int(lane)];
                    }
                }
                Store::template store_b256<CAP>(b, ct_c, acc, hm, over, m0, m_tile, col0, n_cols);
            } else {
                const device bfloat* x_ptr = Loader::x_ptr_for_col(b, p, col0);
                tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA0(
                    const_cast<device bfloat*>(x_ptr) + size_t(m0) * size_t(k_dim),
                    dextents<int32_t, 2>(FG, m_tile),
                    array<int32_t, 2>({1, k_dim}));
                auto ct_c = gemm_op.template get_destination_cooperative_tensor<
                    decltype(tA0), decltype(tB0), float>();

                bool over = false;
                const ulong hm = ::qs_hooks::qs_w8a16_held_mask<CAP>(ct_c, over);

                float acc[CAP];
#pragma clang loop unroll(full)
                for (short idx_ = 0; idx_ < CAP; ++idx_) acc[idx_] = 0.0f;

                const int nb = k_dim / FG;
                const int per_g = (nb + KS_PER_TG - 1) / KS_PER_TG;
                const int g0 = ks * per_g;
                const int g1 = metal::min(nb, g0 + per_g);

                if (n_live > 0) {
                    for (int g = g0; g < g1; ++g) {
                        const int k_begin = g * FG;
                        tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
                            const_cast<device bfloat*>(x_ptr) + size_t(m0) * size_t(k_dim) + size_t(k_begin),
                            dextents<int32_t, 2>(FG, m_tile),
                            array<int32_t, 2>({1, k_dim}));
                        tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
                            Loader::wq_ptr(b) + size_t(safe_col0) * size_t(k_dim) + size_t(k_begin),
                            dextents<int32_t, 2>(FG, safe_n),
                            array<int32_t, 2>({1, k_dim}));
                        gemm_op.run(tA, tB, ct_c);
#pragma clang loop unroll(full)
                        TNX_FOR_HELD_IN(hm, CAP, ct_c, idx_, row_, col_) {
                            (void)row_;
                            const float wsv = Loader::load_ws_b256(b, g, safe_col0 + col_, n_cols);
                            acc[idx_] = metal::fma(ct_c[idx_], wsv, acc[idx_]);
                        }
                    }
                }

                threadgroup float* red = reinterpret_cast<threadgroup float*>(smem_raw);
                if (n_live > 0 && ks > 0) {
                    const int base = (cb * (KS_PER_TG - 1) + (ks - 1)) * RED_STRIDE;
#pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN_V(hm, CAP, idx_) {
                        red[base + int(idx_) * 32 + int(lane)] = acc[idx_];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (ks != 0 || n_live == 0) return;
#pragma clang loop unroll(full)
                for (int s = 1; s < KS_PER_TG; ++s) {
                    const int base = (cb * (KS_PER_TG - 1) + (s - 1)) * RED_STRIDE;
#pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN_V(hm, CAP, idx_) {
                        acc[idx_] += red[base + int(idx_) * 32 + int(lane)];
                    }
                }
                Store::template store_b256<CAP>(b, ct_c, acc, hm, over, m0, m_tile, col0, n_cols);
            }
        } else {
            // Hardware NAX W8A16 RF row-scale (`hint8_w8a16_hw.metal`, 0 stack allocas).
            const device bfloat* x_ptr = Loader::x_ptr_for_col(b, p, col0);
            const int per_k = k_dim / KS_PER_TG;
            const int k_begin = ks * per_k;
            const int k_len = metal::min(per_k, k_dim - k_begin);

            constexpr auto desc = matmul2d_descriptor(
                16, 32, static_cast<int>(dynamic_extent), false, true, false,
                matmul2d_descriptor::mode::multiply);
            matmul2d<desc, metal::execution_simdgroup> gemm_op;

            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
                const_cast<device bfloat*>(x_ptr) + size_t(k_begin),
                dextents<int32_t, 2>(k_len, m_rows),
                array<int32_t, 2>({1, k_dim}));
            tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
                Loader::wq_ptr(b) + size_t(safe_col0) * size_t(k_dim) + size_t(k_begin),
                dextents<int32_t, 2>(k_len, safe_n),
                array<int32_t, 2>({1, k_dim}));
            auto ct_c = gemm_op.template get_destination_cooperative_tensor<
                decltype(tA), decltype(tB), float>();

            bool over = false;
            const ulong hm = ::qs_hooks::qs_w8a16_held_mask<CAP>(ct_c, over);

            if (n_live > 0) {
                gemm_op.run(tA, tB, ct_c);
            }

            threadgroup float* red = reinterpret_cast<threadgroup float*>(smem_raw);
            if (n_live > 0 && ks > 0) {
                const int base = (cb * (KS_PER_TG - 1) + (ks - 1)) * RED_STRIDE;
#pragma clang loop unroll(full)
                TNX_FOR_HELD_IN_V(hm, CAP, idx_) {
                    red[base + int(idx_) * 32 + int(lane)] = ct_c[idx_];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ks != 0 || n_live == 0) return;
#pragma clang loop unroll(full)
            for (int s = 1; s < KS_PER_TG; ++s) {
                const int base = (cb * (KS_PER_TG - 1) + (s - 1)) * RED_STRIDE;
#pragma clang loop unroll(full)
                TNX_FOR_HELD_IN_V(hm, CAP, idx_) {
                    ct_c[idx_] += red[base + int(idx_) * 32 + int(lane)];
                }
            }
            Store::template store_hw_rf<CAP, Loader>(b, ct_c, hm, over, m_rows, col0, n_cols);
        }
#else
        (void)b; (void)p; (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // QS_NAX_W8A16_CORE_QKH_HPP
