// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 BF16 GDN Per-Head RMSNorm + Sigmoid Gate Core (`GdnBf16NormGateCore`).
//
// Computes:
//   inv_rms[m, h] = precise::rsqrt(mean_d(float(y_in[m, h, d])^2) + eps)
//   y_out[m, h, d] = bf16((float(y_in[m, h, d]) * inv_rms * float(norm_w[d])) * sigmoid(float(z[m, h, d])))
//
// Loader hooks:
//   - `GdnBf16NormGateLoader`: contiguous `z_in [M, HV, D]`, Grid `(hv, m_rows, 1)`, TG `(32, 1, 1)`.
//   - `GdnBf16NormGateStridedZLoader`: strided `z_buf` (`z_stride`, `z_off`, e.g. joined `qkvz` with
//     `z_stride=12288, z_off=8192`), Grid `(hv, m_rows, 1)`, TG `(32, 1, 1)` (1 head/TG, matching
//     `GdnBf16NormGateLoader` so small `M` does not starve GPU cores). When `head_dim == 128` and
//     `z_stride`/`z_off` are 4-element aligned, register-caches `y_in` in `float4` (single read)
//     with coalesced `vec<bfloat, 4>` loads/stores and shuffles `yv4` into the exact strided
//     `{lane, lane+32, lane+64, lane+96}` FMA reduction partition (0-ULP parity with scalar/contiguous);
//     falls back to a generic scalar loop for arbitrary `head_dim` or unaligned `z_stride`/`z_off`.
//
// Zero threadgroup memory (`smem_bytes() == 0`), zero barriers, zero private stack allocas.

#ifndef QS_GDN_BF16_NORM_GATE_CORE_QKH_HPP
#define QS_GDN_BF16_NORM_GATE_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct GdnBf16NormGateLoader {
    QS_STATIC_CONSTEXPR bool is_strided_z = false;
    QS_STATIC_CONSTEXPR qs_u32 heads_per_tg = 1u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_y_in[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadY(QS_CONST_REF(Bindings) b, size_t off) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_y_in)[off]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadZ(QS_CONST_REF(Bindings) b, size_t off) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_z_in)[off]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadNormW(QS_CONST_REF(Bindings) b, uint d) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_norm_w)[d]);
    }
#endif
};

struct GdnBf16NormGateStridedZLoader {
    QS_STATIC_CONSTEXPR bool is_strided_z = true;
    QS_STATIC_CONSTEXPR qs_u32 heads_per_tg = 1u;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_y_in[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Params>
    static QS_DEVICE QS_FORCEINLINE uint zStride(QS_PARAM_REF(Params) p) {
        return p.qs__op_z_stride;
    }

    template <typename Params>
    static QS_DEVICE QS_FORCEINLINE uint zOff(QS_PARAM_REF(Params) p) {
        return p.qs__op_z_off;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadY(QS_CONST_REF(Bindings) b, size_t off) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_y_in)[off]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadZStrided(QS_CONST_REF(Bindings) b, size_t z_base, uint d) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_z_buf)[z_base + size_t(d)]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadNormW(QS_CONST_REF(Bindings) b, uint d) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_norm_w)[d]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float4 loadY4(QS_CONST_REF(Bindings) b, size_t off) {
        const metal::vec<bfloat, 4> y4 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(
            reinterpret_cast<const device bfloat*>(b.qs__op_y_in) + off);
        return float4(float(y4[0]), float(y4[1]), float(y4[2]), float(y4[3]));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float4 loadZ4Strided(QS_CONST_REF(Bindings) b, size_t z_base, uint d) {
        const metal::vec<bfloat, 4> z4 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(
            reinterpret_cast<const device bfloat*>(b.qs__op_z_buf) + z_base + size_t(d));
        return float4(float(z4[0]), float(z4[1]), float(z4[2]), float(z4[3]));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float4 loadNormW4(QS_CONST_REF(Bindings) b, uint d) {
        const metal::vec<bfloat, 4> w4 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(
            reinterpret_cast<const device bfloat*>(b.qs__op_norm_w) + size_t(d));
        return float4(float(w4[0]), float(w4[1]), float(w4[2]), float(w4[3]));
    }
#endif
};

struct GdnBf16NormGateStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_bf16_from_f32_hw(v);
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeY(QS_CONST_REF(Bindings) b, size_t off, float v) {
        reinterpret_cast<device bfloat*>(b.qs__op_y_out)[off] = bfloat(v);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeY4(QS_CONST_REF(Bindings) b, size_t off, float4 v) {
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(
            reinterpret_cast<device bfloat*>(b.qs__op_y_out) + off) =
            metal::vec<bfloat, 4>(bfloat(v.x), bfloat(v.y), bfloat(v.z), bfloat(v.w));
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct GdnBf16NormGateCore {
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
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        if constexpr (!Loader::is_strided_z) {
            const uint h = QS_BLOCK_IDX_X();
            const uint m = QS_BLOCK_IDX_Y();
            const uint lane = QS_HW_LANE_ID();

            const uint m_rows = p.qs__op_m_rows;
            const uint hv = p.qs__op_hv;
            const uint head_dim = p.qs__op_head_dim;
            const float eps = p.qs__op_eps;
            if (m >= m_rows || h >= hv || head_dim == 0u) return;

            const size_t off = (size_t(m) * size_t(hv) + size_t(h)) * size_t(head_dim);
            float sum_sq = 0.0f;
            for (uint d = lane; d < head_dim; d += 32u) {
                const float yv = Loader::loadY(b, off + size_t(d));
                sum_sq = metal::fma(yv, yv, sum_sq);
            }
            sum_sq = metal::simd_sum(sum_sq);
            const float inv_rms = metal::precise::rsqrt(sum_sq / float(head_dim) + eps);

            for (uint d = lane; d < head_dim; d += 32u) {
                const float yv = Loader::loadY(b, off + size_t(d));
                const float zv = Loader::loadZ(b, off + size_t(d));
                const float nw = Loader::loadNormW(b, d);
                const float sig = 1.0f / (1.0f + metal::precise::exp(-zv));
                Store::storeY(b, off + size_t(d), (yv * inv_rms * nw) * sig);
            }
        } else {
            const uint h = QS_BLOCK_IDX_X();
            const uint m = QS_BLOCK_IDX_Y();
            const uint lane = QS_HW_LANE_ID();

            const uint m_rows = p.qs__op_m_rows;
            const uint hv = p.qs__op_hv;
            const uint head_dim = p.qs__op_head_dim;
            const float eps = p.qs__op_eps;
            if (m >= m_rows || h >= hv || head_dim == 0u) return;

            const uint z_stride = Loader::zStride(p);
            const uint z_off = Loader::zOff(p);

            if (head_dim == 128u && ((z_stride | z_off) & 3u) == 0u) {
                const uint d_base = lane << 2;
                const size_t y_off = (size_t(m) * size_t(hv) + size_t(h)) * 128u + size_t(d_base);
                const size_t z_row = size_t(m) * size_t(z_stride) + size_t(z_off) + size_t(h) * 128u;

                // Issue all loads before simd_sum / rsqrt to hide memory latency (S9).
                const float4 yv4 = Loader::loadY4(b, y_off);
                const float4 zv4 = Loader::loadZ4Strided(b, z_row, d_base);
                const float4 nw4 = Loader::loadNormW4(b, d_base);

                // Match the exact strided `{lane, lane+32, lane+64, lane+96}` FMA partition of the
                // contiguous/fallback path via warp shuffle for 0-ULP reduction parity (O1).
                const ushort src_q = static_cast<ushort>(lane >> 2);
                const uint src_c = lane & 3u;
                const float4 s0 = metal::simd_shuffle(yv4, src_q);
                const float4 s1 = metal::simd_shuffle(yv4, static_cast<ushort>(src_q + 8u));
                const float4 s2 = metal::simd_shuffle(yv4, static_cast<ushort>(src_q + 16u));
                const float4 s3 = metal::simd_shuffle(yv4, static_cast<ushort>(src_q + 24u));
                const float y0 = (src_c == 0u) ? s0.x : ((src_c == 1u) ? s0.y : ((src_c == 2u) ? s0.z : s0.w));
                const float y1 = (src_c == 0u) ? s1.x : ((src_c == 1u) ? s1.y : ((src_c == 2u) ? s1.z : s1.w));
                const float y2 = (src_c == 0u) ? s2.x : ((src_c == 1u) ? s2.y : ((src_c == 2u) ? s2.z : s2.w));
                const float y3 = (src_c == 0u) ? s3.x : ((src_c == 1u) ? s3.y : ((src_c == 2u) ? s3.z : s3.w));

                float sum_sq = 0.0f;
                sum_sq = metal::fma(y0, y0, sum_sq);
                sum_sq = metal::fma(y1, y1, sum_sq);
                sum_sq = metal::fma(y2, y2, sum_sq);
                sum_sq = metal::fma(y3, y3, sum_sq);
                sum_sq = metal::simd_sum(sum_sq);
                const float inv_rms = metal::precise::rsqrt(sum_sq / 128.0f + eps);

                const float4 sig4 = float4(
                    1.0f / (1.0f + metal::precise::exp(-zv4.x)),
                    1.0f / (1.0f + metal::precise::exp(-zv4.y)),
                    1.0f / (1.0f + metal::precise::exp(-zv4.z)),
                    1.0f / (1.0f + metal::precise::exp(-zv4.w))
                );
                Store::storeY4(b, y_off, ((yv4 * inv_rms) * nw4) * sig4);
            } else {
                const size_t y_base = (size_t(m) * size_t(hv) + size_t(h)) * size_t(head_dim);
                const size_t z_base = size_t(m) * size_t(z_stride) + size_t(z_off) + size_t(h) * size_t(head_dim);
                float sum_sq = 0.0f;
                for (uint d = lane; d < head_dim; d += 32u) {
                    const float y_val = Loader::loadY(b, y_base + size_t(d));
                    sum_sq = metal::fma(y_val, y_val, sum_sq);
                }
                sum_sq = metal::simd_sum(sum_sq);
                const float inv_rms = metal::precise::rsqrt(sum_sq / float(head_dim) + eps);

                for (uint d = lane; d < head_dim; d += 32u) {
                    const float y_val = Loader::loadY(b, y_base + size_t(d));
                    const float z_val = Loader::loadZStrided(b, z_base, d);
                    const float nw = Loader::loadNormW(b, d);
                    const float sig = 1.0f / (1.0f + metal::precise::exp(-z_val));
                    Store::storeY(b, y_base + size_t(d), (y_val * inv_rms * nw) * sig);
                }
            }
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_GDN_BF16_NORM_GATE_CORE_QKH_HPP
