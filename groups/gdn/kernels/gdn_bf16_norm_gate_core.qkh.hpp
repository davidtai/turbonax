// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 BF16 GDN Per-Head RMSNorm + Sigmoid Gate Core (`GdnBf16NormGateCore`).
//
// Computes:
//   inv_rms[m, h] = precise::rsqrt(mean_d(float(y_in[m, h, d])^2) + eps)
//   y_out[m, h, d] = bf16((float(y_in[m, h, d]) * inv_rms * float(norm_w[d])) * sigmoid(float(z_in[m, h, d])))
//
// Zero threadgroup memory (`smem_bytes() == 0`), zero barriers, zero private stack allocas.
// Grid: `(hv, m_rows, 1)` threadgroups, Threadgroup: `(32, 1, 1)` — 1 simdgroup per `(token, head)`.

#ifndef QS_GDN_BF16_NORM_GATE_CORE_QKH_HPP
#define QS_GDN_BF16_NORM_GATE_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct GdnBf16NormGateLoader {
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
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_GDN_BF16_NORM_GATE_CORE_QKH_HPP
