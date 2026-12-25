// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Runtime-Shape GDN Norm-Gate-Quant Core (`GdnNormGateQuantGenericCore`).
//
// Fused per-head RMSNorm(128) * norm_w * sigmoid(z) -> SplitMix64 -> FWHT-256 -> B256F INT8 quant
// for arbitrary even `hv >= 2`, `m_rows >= 1`, `z_off`, `z_stride >= z_off + hv * 128`, `eps`, and
// `floor_s`. Exact 0-ULP match with `GdnNormGateQuantCore` (when `hv=32, z_off=8192, z_stride=12288,
// eps=1e-6, floor_s=1e-20`) and with `qwen4` generic standalone-z prefill/small-model paths.
//
// Zero threadgroup memory (`smem_bytes() == 0`), zero barriers, zero private stack allocas.
// Grid: `(hv / 2, ceilDiv(m_rows, 4), 1)` threadgroups, Threadgroup: `(128, 1, 1)` (4 SGs).

#ifndef QS_GDN_NORM_GATE_QUANT_GENERIC_CORE_QKH_HPP
#define QS_GDN_NORM_GATE_QUANT_GENERIC_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct GdnNormGateQuantGenericBf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_y_in[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void loadInputs(
        QS_CONST_REF(Bindings) b,
        uint m,
        uint hv,
        uint h,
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
        const device bfloat* y = reinterpret_cast<const device bfloat*>(b.qs__op_y_in);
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

struct GdnNormGateQuantGenericI8Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const float r = (v >= 0.0f) ? (float)(int)(v + 0.5f) : (float)(int)(v - 0.5f);
        const float c = (r < -127.0f) ? -127.0f : ((r > 127.0f) ? 127.0f : r);
        const qs_i8 q = (qs_i8)(int)c;
        ctx.qs__op_q_out[(size_t)ctx.row_idx * 128u + (size_t)ctx.col_idx] = q;
        return q;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeRow8(
        QS_CONST_REF(Bindings) b,
        uint m,
        uint m_rows,
        uint blk,
        uint hv,
        size_t k_blk,
        uint lane,
        char4 q0,
        char4 q1,
        float sv
    ) {
        device char* q_out = reinterpret_cast<device char*>(b.qs__op_q_out);
        device float* s_out = reinterpret_cast<device float*>(b.qs__op_s_out);
        const size_t out_off = size_t(m) * size_t(hv) * 128u + k_blk;
        *reinterpret_cast<device uint2*>(q_out + out_off) = uint2(as_type<uint>(q0), as_type<uint>(q1));
        if (lane == 0u) {
            s_out[size_t(blk) * size_t(m_rows) + size_t(m)] = sv;
        }
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct GdnNormGateQuantGenericCore {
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
        typedef typename Binding::store_t Store;

        const uint hv = p.qs__op_hv;
        const uint m_rows = p.qs__op_m_rows;
        const uint n_blk = hv >> 1u;
        const uint blk = QS_BLOCK_IDX_X();
        const uint sg = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint m = QS_BLOCK_IDX_Y() * 4u + sg;
        if (blk >= n_blk || m >= m_rows) return;

        const uint half_sg = lane >> 4u;
        const uint sub = lane & 15u;
        const uint h = blk * 2u + half_sg;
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
        const float inv_rms = metal::fast::rsqrt(metal::fma(sum_sq, 0.0078125f, eps));

        const size_t k_blk = size_t(blk) * 256u + size_t(lane) * 8u;
        const uint smask = tnx_sign_mask8(k_blk);

        auto lane_val = [&](float yv, bfloat nwv, bfloat zv, uint bit) __attribute__((always_inline)) -> float {
            const float n = float(bfloat(yv * inv_rms)) * float(nwv);
            const float g = metal::fast::divide(1.0f, 1.0f + metal::fast::exp(-float(zv)));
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

        // Exact TNX_FWHT256: 3 local stages + 5 shuffle stages + * 0.0625f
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

        v0 *= 0.0625f; v1 *= 0.0625f; v2 *= 0.0625f; v3 *= 0.0625f;
        v4 *= 0.0625f; v5 *= 0.0625f; v6 *= 0.0625f; v7 *= 0.0625f;

        float amax = 0.0f;
        amax = metal::fast::max(amax, metal::fast::abs(v0));
        amax = metal::fast::max(amax, metal::fast::abs(v1));
        amax = metal::fast::max(amax, metal::fast::abs(v2));
        amax = metal::fast::max(amax, metal::fast::abs(v3));
        amax = metal::fast::max(amax, metal::fast::abs(v4));
        amax = metal::fast::max(amax, metal::fast::abs(v5));
        amax = metal::fast::max(amax, metal::fast::abs(v6));
        amax = metal::fast::max(amax, metal::fast::abs(v7));
        amax = metal::simd_max(amax);

        const float sv = metal::fast::max(metal::precise::divide(amax, 127.0f), p.qs__op_floor_s);
        const float inv = metal::precise::divide(1.0f, sv);
        const char4 q0 = char4(
            char(metal::fast::clamp(metal::fast::rint(v0 * inv), -127.0f, 127.0f)),
            char(metal::fast::clamp(metal::fast::rint(v1 * inv), -127.0f, 127.0f)),
            char(metal::fast::clamp(metal::fast::rint(v2 * inv), -127.0f, 127.0f)),
            char(metal::fast::clamp(metal::fast::rint(v3 * inv), -127.0f, 127.0f))
        );
        const char4 q1 = char4(
            char(metal::fast::clamp(metal::fast::rint(v4 * inv), -127.0f, 127.0f)),
            char(metal::fast::clamp(metal::fast::rint(v5 * inv), -127.0f, 127.0f)),
            char(metal::fast::clamp(metal::fast::rint(v6 * inv), -127.0f, 127.0f)),
            char(metal::fast::clamp(metal::fast::rint(v7 * inv), -127.0f, 127.0f))
        );
        Store::storeRow8(b, m, m_rows, blk, hv, k_blk, lane, q0, q1, sv);
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_GDN_NORM_GATE_QUANT_GENERIC_CORE_QKH_HPP
