// SPDX-License-Identifier: Apache-2.0
// Composable Row-Invariant Affine Q4-G64 SIMT GEMV Core (`Q4G64RowInvariantGemvCore`).
//
// Strict 0-ULP Row Invariance (required for DFlash2 / speculative decode verification):
//   Each threadgroup owns ONE logical row `m = qs_tgid3.x` and `BN = 8` output columns
//   `n = qs_tgid3.y * 8 + sgi * 4 + (lane >> 3)`.
//   The kernel has ZERO dependence on `M`: every row `m` executes the exact same lane-to-K
//   assignment, ascending K-group order, `#pragma clang fp reassociate(off)` FP32 FMA
//   sequence, and deterministic `simd_shuffle_xor(1, 2, 4)` butterfly regardless of `M`.
//
// Swappable hooks via `Binding::in_t` and `Binding::store_t`:
//   - `Q4RowInvActBf16Loader` / `Q4RowInvActF16Loader` / `Q4RowInvActF32Loader`
//   - `Q4RowInvStoreBf16`     / `Q4RowInvStoreF16`     / `Q4RowInvStoreF32`
//
// Grid: (M, ceil(N / 8), 1), Threadgroup: (64, 1, 1) (2 simdgroups, 8 lanes/row).

#ifndef QS_NAX_BF16_Q4_ROW_INVARIANT_CORE_QKH_HPP
#define QS_NAX_BF16_Q4_ROW_INVARIANT_CORE_QKH_HPP

namespace qs_hooks {

struct Q4RowInvActBf16Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_in[ctx.col_idx];
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bool is_x_aligned16(QS_CONST_REF(Bindings) b) {
        return (reinterpret_cast<ulong>(b.qs__op_x_in) & 15ul) == 0ul;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_x8(
        QS_CONST_REF(Bindings) b,
        size_t row_base,
        size_t k_idx,
        bool aligned16,
        thread metal::float4& x0,
        thread metal::float4& x1
    ) {
        const device bfloat* xp = reinterpret_cast<const device bfloat*>(b.qs__op_x_in) + row_base + k_idx;
        if (aligned16) {
            const uint4 xu = *(const device uint4*)xp;
            x0 = metal::float4(as_type<metal::vec<bfloat, 4>>(xu.xy));
            x1 = metal::float4(as_type<metal::vec<bfloat, 4>>(xu.zw));
        } else {
            x0 = metal::float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3]));
            x1 = metal::float4(float(xp[4]), float(xp[5]), float(xp[6]), float(xp[7]));
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_sb(
        QS_CONST_REF(Bindings) b,
        size_t idx,
        thread float& ws,
        thread float& wb
    ) {
        const device bfloat* sp = reinterpret_cast<const device bfloat*>(b.qs__op_scales);
        const device bfloat* bp = reinterpret_cast<const device bfloat*>(b.qs__op_biases);
        ws = float(sp[idx]);
        wb = float(bp[idx]);
    }
#endif
};

struct Q4RowInvActF16Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_in[ctx.col_idx];
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bool is_x_aligned16(QS_CONST_REF(Bindings) b) {
        return (reinterpret_cast<ulong>(b.qs__op_x_in) & 15ul) == 0ul;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_x8(
        QS_CONST_REF(Bindings) b,
        size_t row_base,
        size_t k_idx,
        bool aligned16,
        thread metal::float4& x0,
        thread metal::float4& x1
    ) {
        const device half* xp = reinterpret_cast<const device half*>(b.qs__op_x_in) + row_base + k_idx;
        if (aligned16) {
            const uint4 xu = *(const device uint4*)xp;
            x0 = metal::float4(as_type<metal::vec<half, 4>>(xu.xy));
            x1 = metal::float4(as_type<metal::vec<half, 4>>(xu.zw));
        } else {
            x0 = metal::float4(float(xp[0]), float(xp[1]), float(xp[2]), float(xp[3]));
            x1 = metal::float4(float(xp[4]), float(xp[5]), float(xp[6]), float(xp[7]));
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_sb(
        QS_CONST_REF(Bindings) b,
        size_t idx,
        thread float& ws,
        thread float& wb
    ) {
        const device half* sp = reinterpret_cast<const device half*>(b.qs__op_scales);
        const device half* bp = reinterpret_cast<const device half*>(b.qs__op_biases);
        ws = float(sp[idx]);
        wb = float(bp[idx]);
    }
#endif
};

struct Q4RowInvActF32Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_in[ctx.col_idx];
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bool is_x_aligned16(QS_CONST_REF(Bindings) b) {
        return (reinterpret_cast<ulong>(b.qs__op_x_in) & 15ul) == 0ul;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_x8(
        QS_CONST_REF(Bindings) b,
        size_t row_base,
        size_t k_idx,
        bool aligned16,
        thread metal::float4& x0,
        thread metal::float4& x1
    ) {
        const device float* xp = reinterpret_cast<const device float*>(b.qs__op_x_in) + row_base + k_idx;
        if (aligned16) {
            const device metal::float4* vp = reinterpret_cast<const device metal::float4*>(xp);
            x0 = vp[0];
            x1 = vp[1];
        } else {
            x0 = metal::float4(xp[0], xp[1], xp[2], xp[3]);
            x1 = metal::float4(xp[4], xp[5], xp[6], xp[7]);
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_sb(
        QS_CONST_REF(Bindings) b,
        size_t idx,
        thread float& ws,
        thread float& wb
    ) {
        const device float* sp = reinterpret_cast<const device float*>(b.qs__op_scales);
        const device float* bp = reinterpret_cast<const device float*>(b.qs__op_biases);
        ws = sp[idx];
        wb = bp[idx];
    }
#endif
};

struct Q4RowInvStoreBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store(QS_CONST_REF(Bindings) b, size_t idx, float v) {
        reinterpret_cast<device bfloat*>(b.qs__op_y_out)[idx] = bfloat(v);
    }
#endif
};

struct Q4RowInvStoreF16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_f16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        qs_f16 out;
#if defined(__METAL_VERSION__)
        out.bits = as_type<qs_u16>(half(v));
#else
        out.bits = 0u;
        (void)v;
#endif
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store(QS_CONST_REF(Bindings) b, size_t idx, float v) {
        reinterpret_cast<device half*>(b.qs__op_y_out)[idx] = half(v);
    }
#endif
};

struct Q4RowInvStoreF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y_out[ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store(QS_CONST_REF(Bindings) b, size_t idx, float v) {
        reinterpret_cast<device float*>(b.qs__op_y_out)[idx] = v;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

#if defined(__METAL_VERSION__)
static QS_DEVICE QS_FORCEINLINE uint4 qs_q4ri_load_w4(const device uint* wp, bool w_aligned16) {
    return w_aligned16 ? *(const device uint4*)wp : uint4(wp[0], wp[1], wp[2], wp[3]);
}

template <typename ActLoader, typename Bindings>
static QS_DEVICE QS_FORCEINLINE void qs_q4ri_word8(
    QS_CONST_REF(Bindings) b,
    size_t x_row_base,
    size_t k_idx,
    bool x_aligned16,
    uint uv,
    ushort4 q4_mask_h,
    half4 q4_bias_h,
    thread metal::float4& dp,
    thread metal::float4& xs
) {
    const ushort4 nl = ushort4(uv, uv >> 4, uv >> 8, uv >> 12) & ushort4(0xFu);
    const ushort4 nh = ushort4(uv >> 16, uv >> 20, uv >> 24, uv >> 28) & ushort4(0xFu);
    const metal::float4 w0 = metal::float4(as_type<half4>(nl | q4_mask_h) - q4_bias_h);
    const metal::float4 w1 = metal::float4(as_type<half4>(nh | q4_mask_h) - q4_bias_h);
    metal::float4 x0, x1;
    ActLoader::load_x8(b, x_row_base, k_idx, x_aligned16, x0, x1);
    dp = metal::fma(x0, w0, dp);
    dp = metal::fma(x1, w1, dp);
    xs += x0;
    xs += x1;
}

template <typename ActLoader, typename Bindings>
static QS_DEVICE QS_FORCEINLINE void qs_q4ri_accum32(
    QS_CONST_REF(Bindings) b,
    size_t x_row_base,
    bool x_aligned16,
    uint4 pw,
    float ws,
    float wb,
    size_t k_off,
    ushort4 q4_mask_h,
    half4 q4_bias_h,
    thread float& acc
) {
    metal::float4 dp = metal::float4(0.0f);
    metal::float4 xs = metal::float4(0.0f);
    qs_q4ri_word8<ActLoader>(b, x_row_base, k_off + 0u, x_aligned16, pw.x, q4_mask_h, q4_bias_h, dp, xs);
    qs_q4ri_word8<ActLoader>(b, x_row_base, k_off + 8u, x_aligned16, pw.y, q4_mask_h, q4_bias_h, dp, xs);
    qs_q4ri_word8<ActLoader>(b, x_row_base, k_off + 16u, x_aligned16, pw.z, q4_mask_h, q4_bias_h, dp, xs);
    qs_q4ri_word8<ActLoader>(b, x_row_base, k_off + 24u, x_aligned16, pw.w, q4_mask_h, q4_bias_h, dp, xs);
    const float d = (dp.x + dp.y) + (dp.z + dp.w);
    const float sx = (xs.x + xs.y) + (xs.z + xs.w);
    acc = metal::fma(d, ws, metal::fma(sx, wb, acc));
}
#endif

struct Q4G64RowInvariantGemvCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t ActLoader;
        typedef typename Binding::store_t OutStore;

        constexpr int NSG = 2;
        constexpr int LPR = 8;
        constexpr int ROWS_SG = 32 / LPR;
        constexpr int BN = NSG * ROWS_SG;

        const uint M = p.qs__op_m_dim;
        const uint N = p.qs__op_n_dim;
        const uint K = p.qs__op_k_dim;
        const uint m = qs_tgid3.x;
        const uint n_blk = qs_tgid3.y;
        if (m >= M || K < 64u || (K & 63u) != 0u) return;

        const uint sgi = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint row_in_sg = lane >> 3u;
        const uint lk = lane & 7u;
        const uint n = n_blk * uint(BN) + sgi * uint(ROWS_SG) + row_in_sg;
        const bool live_n = n < N;
        const uint n_safe = metal::min(n, N - 1u);

        const uint ng64 = K >> 6u;
        const uint nb = K >> 8u;
        const uint tail_g = ng64 - (nb << 2u);

        const size_t x_row_base = size_t(m) * size_t(K);
        const device uint* w_base = reinterpret_cast<const device uint*>(b.qs__op_w_q);
        const device uint* w_row = w_base + size_t(n_safe) * size_t(K >> 3u);
        const size_t sb_base = size_t(n_safe) * size_t(ng64);
        const bool x_aligned16 = ActLoader::is_x_aligned16(b);
        const bool w_aligned16 = (reinterpret_cast<ulong>(w_base) & 15ul) == 0ul;

        const ushort4 q4_mask_h = ushort4(0x6400u);
        const half4 q4_bias_h = half4(1024.0h);

        float acc = 0.0f;
        {
            #pragma clang fp reassociate(off)
            if (nb > 0u) {
                uint4 pw_cur = qs_q4ri_load_w4(w_row + size_t(lk) * 4u, w_aligned16);
                float ws_cur = 0.0f;
                float wb_cur = 0.0f;
                ActLoader::load_sb(b, sb_base + size_t(lk >> 1u), ws_cur, wb_cur);
                for (uint bi = 0u; bi < nb; ++bi) {
                    uint4 pw_nxt = uint4(0u);
                    float ws_nxt = 0.0f;
                    float wb_nxt = 0.0f;
                    if (bi + 1u < nb) {
                        pw_nxt = qs_q4ri_load_w4(w_row + size_t(bi + 1u) * 32u + size_t(lk) * 4u, w_aligned16);
                        const size_t g_nxt = size_t(bi + 1u) * 4u + size_t(lk >> 1u);
                        ActLoader::load_sb(b, sb_base + g_nxt, ws_nxt, wb_nxt);
                    }
                    const size_t k_off = size_t(bi) * 256u + size_t(lk) * 32u;
                    qs_q4ri_accum32<ActLoader>(b, x_row_base, x_aligned16, pw_cur, ws_cur, wb_cur, k_off, q4_mask_h, q4_bias_h, acc);
                    pw_cur = pw_nxt;
                    ws_cur = ws_nxt;
                    wb_cur = wb_nxt;
                }
            }
            if (tail_g > 0u && lk < tail_g * 2u) {
                const uint4 pw_t = qs_q4ri_load_w4(w_row + size_t(nb) * 32u + size_t(lk) * 4u, w_aligned16);
                const size_t g_t = size_t(nb) * 4u + size_t(lk >> 1u);
                float ws_t = 0.0f;
                float wb_t = 0.0f;
                ActLoader::load_sb(b, sb_base + g_t, ws_t, wb_t);
                const size_t k_t = size_t(nb) * 256u + size_t(lk) * 32u;
                qs_q4ri_accum32<ActLoader>(b, x_row_base, x_aligned16, pw_t, ws_t, wb_t, k_t, q4_mask_h, q4_bias_h, acc);
            }
        }

        acc += metal::simd_shuffle_xor(acc, ushort(1));
        acc += metal::simd_shuffle_xor(acc, ushort(2));
        acc += metal::simd_shuffle_xor(acc, ushort(4));

        if (lk == 0u && live_n) {
            OutStore::store(b, size_t(m) * size_t(N) + size_t(n), acc);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_NAX_BF16_Q4_ROW_INVARIANT_CORE_QKH_HPP
