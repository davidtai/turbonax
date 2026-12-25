// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 GDN In-Place Chunkwise Recurrent State Update Core (`GdnChunkInplaceCore`).
//
// Supports GQA (`hv % hk == 0`), `dk` multiple of 32 up to 256 (`d_per_lane` in `1..8`), arbitrary `dv >= 1`.
// Scalar SSA specialization over `D_PER_LANE` in `{1..8}` keeps all `s`, `k`, `q` values in scalar
// registers with strictly zero private stack allocas (`alloca` count == 0 in LLVM AIR).
//
// Zero threadgroup memory (`smem_bytes() == 0`), zero barriers.
// Grid: `(ceilDiv(dv, 4), hv, b_cnt)`, Threadgroup: `(128, 1, 1)` — 4 simdgroups, 1 `dv` col per SG.

#ifndef QS_GDN_CHUNK_INPLACE_CORE_QKH_HPP
#define QS_GDN_CHUNK_INPLACE_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

struct GdnChunkInplaceLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_q_in[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadQ(QS_CONST_REF(Bindings) b, size_t off) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_q_in)[off]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadK(QS_CONST_REF(Bindings) b, size_t off) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_k_in)[off]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadV(QS_CONST_REF(Bindings) b, size_t off) {
        return float(reinterpret_cast<const device bfloat*>(b.qs__op_v_in)[off]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadG(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device float*>(b.qs__op_g_in)[off];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadBeta(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device float*>(b.qs__op_beta_in)[off];
    }
#endif
};

struct GdnChunkInplaceStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_state_io[ctx.col_idx] = v;
        const qs_bf16 out = qs_bf16_from_f32_hw(v);
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float loadState(QS_CONST_REF(Bindings) b, size_t off) {
        return reinterpret_cast<const device float*>(b.qs__op_state_io)[off];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeState(QS_CONST_REF(Bindings) b, size_t off, float v) {
        reinterpret_cast<device float*>(b.qs__op_state_io)[off] = v;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeY(QS_CONST_REF(Bindings) b, size_t off, float v) {
        reinterpret_cast<device bfloat*>(b.qs__op_y_out)[off] = bfloat(v);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct GdnChunkInplaceCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 0u;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <uint D_PER_LANE, typename Loader, typename Store, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void runScalar(
        QS_CONST_REF(Bindings) b,
        uint batch,
        uint hv_idx,
        uint hk_idx,
        uint j,
        uint lane,
        uint seq_len,
        uint hk,
        uint hv,
        uint dv
    ) {
        constexpr uint DK = D_PER_LANE * 32u;
        const size_t state_row_base = ((size_t(batch) * size_t(hv) + size_t(hv_idx)) * size_t(dv) + size_t(j)) * size_t(DK)
            + size_t(lane) * size_t(D_PER_LANE);

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        if constexpr (D_PER_LANE > 0u) s0 = Store::loadState(b, state_row_base + 0u);
        if constexpr (D_PER_LANE > 1u) s1 = Store::loadState(b, state_row_base + 1u);
        if constexpr (D_PER_LANE > 2u) s2 = Store::loadState(b, state_row_base + 2u);
        if constexpr (D_PER_LANE > 3u) s3 = Store::loadState(b, state_row_base + 3u);
        if constexpr (D_PER_LANE > 4u) s4 = Store::loadState(b, state_row_base + 4u);
        if constexpr (D_PER_LANE > 5u) s5 = Store::loadState(b, state_row_base + 5u);
        if constexpr (D_PER_LANE > 6u) s6 = Store::loadState(b, state_row_base + 6u);
        if constexpr (D_PER_LANE > 7u) s7 = Store::loadState(b, state_row_base + 7u);

        const size_t qk_batch_base = size_t(batch) * size_t(seq_len) * size_t(hk) * size_t(DK);
        const size_t v_batch_base = size_t(batch) * size_t(seq_len) * size_t(hv) * size_t(dv);
        const size_t gb_batch_base = size_t(batch) * size_t(seq_len) * size_t(hv);

        for (uint t = 0u; t < seq_len; ++t) {
            const size_t gb_off = gb_batch_base + size_t(t) * size_t(hv) + size_t(hv_idx);
            const float decay = metal::precise::exp(Loader::loadG(b, gb_off));
            const float beta = Loader::loadBeta(b, gb_off);

            const size_t qk_off = qk_batch_base + (size_t(t) * size_t(hk) + size_t(hk_idx)) * size_t(DK)
                + size_t(lane) * size_t(D_PER_LANE);
            const size_t v_off = v_batch_base + (size_t(t) * size_t(hv) + size_t(hv_idx)) * size_t(dv) + size_t(j);

            float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
            float k4 = 0.0f, k5 = 0.0f, k6 = 0.0f, k7 = 0.0f;
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
            float q4 = 0.0f, q5 = 0.0f, q6 = 0.0f, q7 = 0.0f;
            float v_pred = 0.0f;

            if constexpr (D_PER_LANE > 0u) { s0 *= decay; k0 = Loader::loadK(b, qk_off + 0u); q0 = Loader::loadQ(b, qk_off + 0u); v_pred = metal::fma(k0, s0, v_pred); }
            if constexpr (D_PER_LANE > 1u) { s1 *= decay; k1 = Loader::loadK(b, qk_off + 1u); q1 = Loader::loadQ(b, qk_off + 1u); v_pred = metal::fma(k1, s1, v_pred); }
            if constexpr (D_PER_LANE > 2u) { s2 *= decay; k2 = Loader::loadK(b, qk_off + 2u); q2 = Loader::loadQ(b, qk_off + 2u); v_pred = metal::fma(k2, s2, v_pred); }
            if constexpr (D_PER_LANE > 3u) { s3 *= decay; k3 = Loader::loadK(b, qk_off + 3u); q3 = Loader::loadQ(b, qk_off + 3u); v_pred = metal::fma(k3, s3, v_pred); }
            if constexpr (D_PER_LANE > 4u) { s4 *= decay; k4 = Loader::loadK(b, qk_off + 4u); q4 = Loader::loadQ(b, qk_off + 4u); v_pred = metal::fma(k4, s4, v_pred); }
            if constexpr (D_PER_LANE > 5u) { s5 *= decay; k5 = Loader::loadK(b, qk_off + 5u); q5 = Loader::loadQ(b, qk_off + 5u); v_pred = metal::fma(k5, s5, v_pred); }
            if constexpr (D_PER_LANE > 6u) { s6 *= decay; k6 = Loader::loadK(b, qk_off + 6u); q6 = Loader::loadQ(b, qk_off + 6u); v_pred = metal::fma(k6, s6, v_pred); }
            if constexpr (D_PER_LANE > 7u) { s7 *= decay; k7 = Loader::loadK(b, qk_off + 7u); q7 = Loader::loadQ(b, qk_off + 7u); v_pred = metal::fma(k7, s7, v_pred); }
            v_pred = metal::simd_sum(v_pred);

            const float v_cur = Loader::loadV(b, v_off);
            const float delta = beta * (v_cur - v_pred);

            float y_acc = 0.0f;
            if constexpr (D_PER_LANE > 0u) { s0 = metal::fma(k0, delta, s0); y_acc = metal::fma(q0, s0, y_acc); }
            if constexpr (D_PER_LANE > 1u) { s1 = metal::fma(k1, delta, s1); y_acc = metal::fma(q1, s1, y_acc); }
            if constexpr (D_PER_LANE > 2u) { s2 = metal::fma(k2, delta, s2); y_acc = metal::fma(q2, s2, y_acc); }
            if constexpr (D_PER_LANE > 3u) { s3 = metal::fma(k3, delta, s3); y_acc = metal::fma(q3, s3, y_acc); }
            if constexpr (D_PER_LANE > 4u) { s4 = metal::fma(k4, delta, s4); y_acc = metal::fma(q4, s4, y_acc); }
            if constexpr (D_PER_LANE > 5u) { s5 = metal::fma(k5, delta, s5); y_acc = metal::fma(q5, s5, y_acc); }
            if constexpr (D_PER_LANE > 6u) { s6 = metal::fma(k6, delta, s6); y_acc = metal::fma(q6, s6, y_acc); }
            if constexpr (D_PER_LANE > 7u) { s7 = metal::fma(k7, delta, s7); y_acc = metal::fma(q7, s7, y_acc); }
            y_acc = metal::simd_sum(y_acc);
            if (lane == 0u) {
                Store::storeY(b, v_off, y_acc);
            }
        }

        if constexpr (D_PER_LANE > 0u) Store::storeState(b, state_row_base + 0u, s0);
        if constexpr (D_PER_LANE > 1u) Store::storeState(b, state_row_base + 1u, s1);
        if constexpr (D_PER_LANE > 2u) Store::storeState(b, state_row_base + 2u, s2);
        if constexpr (D_PER_LANE > 3u) Store::storeState(b, state_row_base + 3u, s3);
        if constexpr (D_PER_LANE > 4u) Store::storeState(b, state_row_base + 4u, s4);
        if constexpr (D_PER_LANE > 5u) Store::storeState(b, state_row_base + 5u, s5);
        if constexpr (D_PER_LANE > 6u) Store::storeState(b, state_row_base + 6u, s6);
        if constexpr (D_PER_LANE > 7u) Store::storeState(b, state_row_base + 7u, s7);
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        const uint j = QS_BLOCK_IDX_X() * 4u + sg;
        const uint hv_idx = QS_BLOCK_IDX_Y();
        const uint batch = QS_BLOCK_IDX_Z();

        const uint b_cnt = p.qs__op_b_cnt;
        const uint seq_len = p.qs__op_seq_len;
        const uint hk = p.qs__op_hk;
        const uint hv = p.qs__op_hv;
        const uint dk = p.qs__op_dk;
        const uint dv = p.qs__op_dv;
        if (batch >= b_cnt || hv_idx >= hv || j >= dv) return;

        const uint gqa = hv / hk;
        const uint hk_idx = hv_idx / gqa;
        const uint d_per_lane = dk >> 5u;

        switch (d_per_lane) {
            case 1u: runScalar<1u, Loader, Store>(b, batch, hv_idx, hk_idx, j, lane, seq_len, hk, hv, dv); break;
            case 2u: runScalar<2u, Loader, Store>(b, batch, hv_idx, hk_idx, j, lane, seq_len, hk, hv, dv); break;
            case 3u: runScalar<3u, Loader, Store>(b, batch, hv_idx, hk_idx, j, lane, seq_len, hk, hv, dv); break;
            case 4u: runScalar<4u, Loader, Store>(b, batch, hv_idx, hk_idx, j, lane, seq_len, hk, hv, dv); break;
            case 5u: runScalar<5u, Loader, Store>(b, batch, hv_idx, hk_idx, j, lane, seq_len, hk, hv, dv); break;
            case 6u: runScalar<6u, Loader, Store>(b, batch, hv_idx, hk_idx, j, lane, seq_len, hk, hv, dv); break;
            case 7u: runScalar<7u, Loader, Store>(b, batch, hv_idx, hk_idx, j, lane, seq_len, hk, hv, dv); break;
            case 8u: runScalar<8u, Loader, Store>(b, batch, hv_idx, hk_idx, j, lane, seq_len, hk, hv, dv); break;
            default: break;
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_GDN_CHUNK_INPLACE_CORE_QKH_HPP
