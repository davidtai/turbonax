// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 GDN Decode Norm-Gate-Rot Core (`GdnNormGateRotCore`) and hooks.
//
// Fused decode GDN epilogue (`tnx_gdn_norm_gate_rot`, `EPI_MODE == 1`):
//   per-head RMSNorm(128) * norm_w * sigmoid(z) -> SplitMix64 -> FWHT-256 -> x_rot [M, HV*128] bf16.
//
// Exact 0-ULP equivalence with verbatim `src/qwen4/epilogue.metal` (`EPI_MODE == 1`,
// `YT=ZT=NT=ROT_T=bfloat16`). Zero threadgroup memory (`smem_bytes() == 0`), zero barriers,
// strictly zero private stack allocas (8 scalar SSA lanes `yf0..yf7` + `v0..v7`).
//
// Swappable KGDAG slots (zero direct buffer accesses in core):
//   - `Binding::in_t`    (`GdnNormGateRotBf16Loader`): loads `y`, `z_buf`, `norm_w`
//   - `Binding::store_t` (`GdnNormGateRotBf16Store`):  writes `x_rot` (`vec<bfloat, 4>`)
//
// Grid: `(HV / 2, M_ROWS, 1)` threadgroups, Threadgroup: `(32, 1, 1)`.
// Requires `qs_kernel.h` and `SIGN_LUT_HEADER` (`tnx_sign_mask8`) prepended at build time.

#ifndef QS_GDN_NORM_GATE_ROT_CORE_QKH_HPP
#define QS_GDN_NORM_GATE_ROT_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#if !defined(TNX_GDN_DV) || !defined(TNX_GDN_FWHT_BLOCK)
#error "TNX_GDN_{DV,FWHT_BLOCK} must be defined by turbonax-fusion-gen from groups/gdn/src/graphs.zig"
#endif

static_assert(TNX_GDN_DV == 128 && TNX_GDN_FWHT_BLOCK == 256, "GdnNormGateRotCore requires DV == 128 and FWHT_BLOCK == 256");

namespace qs_hooks {

struct GdnNormGateRotBf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_y[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadInputs(
        QS_CONST_REF(Bindings) b,
        int m,
        int hv,
        int h,
        uint z_off_base,
        uint z_stride,
        uint d_base,
        thread metal::vec<bfloat, 4>& y0,
        thread metal::vec<bfloat, 4>& y1,
        thread metal::vec<bfloat, 4>& z0,
        thread metal::vec<bfloat, 4>& z1,
        thread metal::vec<bfloat, 4>& nw0,
        thread metal::vec<bfloat, 4>& nw1
    ) {
        const device bfloat* y = reinterpret_cast<const device bfloat*>(b.qs__op_y);
        const device bfloat* z_buf = reinterpret_cast<const device bfloat*>(b.qs__op_z_buf);
        const device bfloat* norm_w = reinterpret_cast<const device bfloat*>(b.qs__op_norm_w);
        const size_t y_off = (size_t(m) * size_t(hv) + size_t(h)) * 128u + size_t(d_base);
        const size_t z_off = size_t(m) * size_t(z_stride) + size_t(z_off_base) + size_t(h) * 128u + size_t(d_base);
        y0 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(y + y_off);
        y1 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(y + y_off + 4u);
        z0 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(z_buf + z_off);
        z1 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(z_buf + z_off + 4u);
        nw0 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(norm_w + d_base);
        nw1 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(norm_w + d_base + 4u);
    }
#endif
};

struct GdnNormGateRotBf16Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_x_rot[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeRow8(
        QS_CONST_REF(Bindings) b,
        int m,
        int hv,
        size_t k_blk,
        float v0,
        float v1,
        float v2,
        float v3,
        float v4,
        float v5,
        float v6,
        float v7
    ) {
        device bfloat* x_rot = reinterpret_cast<device bfloat*>(b.qs__op_x_rot);
        const size_t out_off = size_t(m) * size_t(hv * 128) + k_blk;
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(x_rot + out_off) =
            metal::vec<bfloat, 4>(bfloat(v0), bfloat(v1), bfloat(v2), bfloat(v3));
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(x_rot + out_off + 4u) =
            metal::vec<bfloat, 4>(bfloat(v4), bfloat(v5), bfloat(v6), bfloat(v7));
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename StoreT>
struct qs_gdn_ngr_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_gdn_ngr_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

struct GdnNormGateRotCore {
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
        typedef typename qs_gdn_ngr_unwrap_store<typename Binding::store_t>::type Store;

        const int blk = (int)QS_BLOCK_IDX_X();
        const int m = (int)QS_BLOCK_IDX_Y();
        const uint lane = QS_HW_LANE_ID();

        const int hv = (int)p.qs__op_hv;
        const uint half_sg = lane >> 4;
        const uint sub = lane & 15u;
        const int h = blk * 2 + int(half_sg);
        const uint d_base = sub * 8u;

        metal::vec<bfloat, 4> y0, y1, z0, z1, nw0, nw1;
        InLoader::loadInputs(b, m, hv, h, p.qs__op_z_off, p.qs__op_z_stride, d_base, y0, y1, z0, z1, nw0, nw1);

        const float yf0 = float(y0[0]); const float yf4 = float(y1[0]);
        const float yf1 = float(y0[1]); const float yf5 = float(y1[1]);
        const float yf2 = float(y0[2]); const float yf6 = float(y1[2]);
        const float yf3 = float(y0[3]); const float yf7 = float(y1[3]);

        float sum_sq = 0.0f;
        sum_sq = metal::fma(yf0, yf0, sum_sq);
        sum_sq = metal::fma(yf4, yf4, sum_sq);
        sum_sq = metal::fma(yf1, yf1, sum_sq);
        sum_sq = metal::fma(yf5, yf5, sum_sq);
        sum_sq = metal::fma(yf2, yf2, sum_sq);
        sum_sq = metal::fma(yf6, yf6, sum_sq);
        sum_sq = metal::fma(yf3, yf3, sum_sq);
        sum_sq = metal::fma(yf7, yf7, sum_sq);

        sum_sq += metal::simd_shuffle_xor(sum_sq, ushort(1));
        sum_sq += metal::simd_shuffle_xor(sum_sq, ushort(2));
        sum_sq += metal::simd_shuffle_xor(sum_sq, ushort(4));
        sum_sq += metal::simd_shuffle_xor(sum_sq, ushort(8));

        const float eps = as_type<float>(p.qs__op_eps_bits);
        const float inv_rms = metal::rsqrt(sum_sq / 128.0f + eps);

        const size_t k_blk = size_t(blk) * 256u + size_t(lane) * 8u;
        const uint smask = tnx_sign_mask8(k_blk);

        auto lane_val = [&](float yv, bfloat nwv, bfloat zv, uint bit) __attribute__((always_inline)) -> float {
            const float n = float(bfloat(yv * inv_rms)) * float(nwv);
            const float g = 1.0f / (1.0f + metal::exp(-float(zv)));
            const float prod = float(bfloat(n * g));
            return (((smask >> bit) & 1u) != 0u) ? -prod : prod;
        };

        float v0 = lane_val(yf0, nw0[0], z0[0], 0u);
        float v4 = lane_val(yf4, nw1[0], z1[0], 4u);
        float v1 = lane_val(yf1, nw0[1], z0[1], 1u);
        float v5 = lane_val(yf5, nw1[1], z1[1], 5u);
        float v2 = lane_val(yf2, nw0[2], z0[2], 2u);
        float v6 = lane_val(yf6, nw1[2], z1[2], 6u);
        float v3 = lane_val(yf3, nw0[3], z0[3], 3u);
        float v7 = lane_val(yf7, nw1[3], z1[3], 7u);

        // Exact TNX_FWHT256: 3 local butterfly stages + 5 shuffle stages + * 0.0625f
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
        auto shuf_stage = [&](ushort lb) __attribute__((always_inline)) {
            const bool hi = (lane & uint(lb)) != 0u;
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

        const float inv_s256 = as_type<float>(0x3D800000u);
        v0 *= inv_s256; v1 *= inv_s256; v2 *= inv_s256; v3 *= inv_s256;
        v4 *= inv_s256; v5 *= inv_s256; v6 *= inv_s256; v7 *= inv_s256;

        Store::storeRow8(b, m, hv, k_blk, v0, v1, v2, v3, v4, v5, v6, v7);
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_GDN_NORM_GATE_ROT_CORE_QKH_HPP
