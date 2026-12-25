// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Generic Multi-Stream Hyper-Connection Mix / Residual Core (`HcMixCore`).
//
// Supports `hc` in `1..8`, arbitrary `hidden >= 1`, `m_rows >= 1`.
// Pass 1: residual inject `h_next[m, s, d] = bf16(fma(branch_out[m, d], inj_w[m, s], h_in[m, s, d]))`
//         and per-stream `inv_rms[s] = precise::rsqrt(mean_d(h_next[m, s, d]^2) + eps)`.
// Pass 2: weighted collapse `mixed_out[m, d] = bf16(sum_s(mix_w[m, s] * h_next[m, s, d] * inv_rms[s] * norm_w[s, d]))`.
//
// Threadgroup SMEM: 64 bytes (`8 * float` SG reduction + `8 * float` `inv_rms_s`), zero stack allocas.
// Grid: `(m_rows, 1, 1)`, Threadgroup: `(256, 1, 1)` — 8 simdgroups per token row.

#ifndef QS_HC_MIX_CORE_QKH_HPP
#define QS_HC_MIX_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct HcMixLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_h_in[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadHIn(QS_CONST_REF(Bindings) b, size_t off) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_h_in)[off]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadBranch(QS_CONST_REF(Bindings) b, size_t off) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_branch_out)[off]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadInjW(QS_CONST_REF(Bindings) b, size_t off) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_inj_w)[off]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadMixW(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device float*>(b.qs__op_mix_w)[off];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadNormW(QS_CONST_REF(Bindings) b, size_t off) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_norm_w)[off]);
    }
#endif
};

struct HcMixStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_bf16_from_f32_hw(v);
        ctx.qs__op_h_next[ctx.col_idx] = out;
        ctx.qs__op_mixed_out[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeHNext(QS_CONST_REF(Bindings) b, size_t off, bfloat v) {
        reinterpret_cast<device bfloat*>(b.qs__op_h_next)[off] = v;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadHNext(QS_CONST_REF(Bindings) b, size_t off) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_h_next)[off]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeMixed(QS_CONST_REF(Bindings) b, size_t off, float v) {
        reinterpret_cast<device bfloat*>(b.qs__op_mixed_out)[off] = bfloat(v);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct HcMixCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 64u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;
        constexpr uint NSG = 8u;
        constexpr uint TGN = NSG * 32u;

        const uint m = QS_BLOCK_IDX_X();
        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        const uint tid = sg * 32u + lane;

        const uint m_rows = p.qs__op_m_rows;
        const uint hc = p.qs__op_hc;
        const uint hidden = p.qs__op_hidden;
        const float eps = p.qs__op_eps;
        if (m >= m_rows || hc == 0u || hc > 8u || hidden == 0u) return;

        threadgroup float* sg_red = reinterpret_cast<threadgroup float*>(smem);
        threadgroup float* inv_rms_s = reinterpret_cast<threadgroup float*>(smem + 32u);

        const size_t branch_off = size_t(m) * size_t(hidden);
        const float inv_hidden = 1.0f / float(hidden);

        // Pass 1: residual inject into each stream + per-stream RMSNorm scale.
        for (uint s = 0u; s < hc; ++s) {
            const size_t stream_off = (size_t(m) * size_t(hc) + size_t(s)) * size_t(hidden);
            const float inj_s = Loader::loadInjW(b, size_t(m) * size_t(hc) + size_t(s));
            float sum_sq = 0.0f;
            for (uint d = tid; d < hidden; d += TGN) {
                const float hv = Loader::loadHIn(b, stream_off + size_t(d));
                const float bv = Loader::loadBranch(b, branch_off + size_t(d));
                const bfloat upd = bfloat(metal::fma(bv, inj_s, hv));
                Store::storeHNext(b, stream_off + size_t(d), upd);
                const float uf = float(upd);
                sum_sq = metal::fma(uf, uf, sum_sq);
            }
            sum_sq = metal::simd_sum(sum_sq);
            if (lane == 0u) sg_red[sg] = sum_sq;
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float tot = 0.0f;
                for (uint i = 0u; i < NSG; ++i) tot += sg_red[i];
                inv_rms_s[s] = metal::precise::rsqrt(tot * inv_hidden + eps);
            }
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }

        // Pass 2: weighted collapse across streams into `mixed_out`.
        for (uint d = tid; d < hidden; d += TGN) {
            float acc = 0.0f;
            for (uint s = 0u; s < hc; ++s) {
                const size_t stream_off = (size_t(m) * size_t(hc) + size_t(s)) * size_t(hidden);
                const float uf = Store::loadHNext(b, stream_off + size_t(d));
                const float nw = Loader::loadNormW(b, size_t(s) * size_t(hidden) + size_t(d));
                const float mw = Loader::loadMixW(b, size_t(m) * size_t(hc) + size_t(s));
                const float normed = uf * inv_rms_s[s] * nw;
                acc = metal::fma(mw, normed, acc);
            }
            Store::storeMixed(b, branch_off + size_t(d), acc);
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_HC_MIX_CORE_QKH_HPP
