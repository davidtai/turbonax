// SPDX-License-Identifier: Apache-2.0
// BF16 DeepSeek-V4.1 MLA KV-compress/absorb and 2D 128x128 OCP FP8-E4M3FN dequant helper hooks & cores:
//   - `Ds41Bf16MlaKvAbsorbCore`: per-head absorbed query-to-latent contraction
//     `q_absorb[l, h, c] = bf16(sum_{d=0..d_nope-1} float(q_nope[l, h, d]) * float(w_uk[h, d, c]))`.
//   - `Ds41Fp8Block128DequantCore` + `Ds41Fp8Block128Loader`: exact 2D 128x128 FP8-E4M3FN -> BF16 dequantizer.

#ifndef QS_DS41_BF16_MLA_QKH_HPP
#define QS_DS41_BF16_MLA_QKH_HPP

QS_FUNC QS_FORCEINLINE float qs_ds41_fp8_e4m3_to_f32(qs_u8 bits) {
    const qs_u32 sign = ((qs_u32)(bits & 0x80u)) << 24u;
    const qs_u32 exp = (qs_u32)((bits >> 3u) & 0x0Fu);
    const qs_u32 mant = (qs_u32)(bits & 0x07u);
    if (exp == 0x0Fu && mant == 0x07u) {
        return qs_bits_to_f32(0x7fc00000u);
    }
    if (exp == 0u) {
        const qs_u32 mag_bits = qs_f32_to_bits((float)mant * 0.001953125f);
        return qs_bits_to_f32(sign | mag_bits);
    }
    return qs_bits_to_f32(sign | ((exp + 120u) << 23u) | (mant << 20u));
}

namespace qs_hooks {

struct Ds41Bf16MlaLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_q_nope[ctx.col_idx];
    }
};

struct Ds41Bf16MlaStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_q_absorb[ctx.col_idx] = out;
        return out;
    }
};

struct Ds41Fp8Block128Loader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        const float v = qs_ds41_fp8_e4m3_to_f32(ctx.qs__op_w_fp8[ctx.col_idx]) * ctx.qs__op_w_scales[ctx.group_idx];
        return qs_f32_to_bf16_rne(v);
    }
};

struct Ds41Fp8Block128Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_w_bf16[ctx.col_idx] = v;
        return v;
    }
};

} // namespace qs_hooks

namespace qs_cores {

// BF16 MLA KV-absorb contraction:
//   q_absorb[l, h, c] = bf16(sum_{d=0..d_nope-1} float(q_nope[l, h, d]) * float(w_uk[h, d, c]))
// Inputs: `q_nope [l_rows, h_cnt, d_nope]` (bf16), `w_uk [h_cnt, d_nope, d_lat]` (bf16).
// Output: `q_absorb [l_rows, h_cnt, d_lat]` (bf16).
// Grid: (ceil(d_lat / 4), h_cnt, l_rows), TG: (128, 1, 1) — 4 simdgroups, 1 latent dim per SG.
struct Ds41Bf16MlaKvAbsorbCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        const uint c = qs_tgid3.x * 4u + sg;
        const uint h = qs_tgid3.y;
        const uint l = qs_tgid3.z;

        const uint l_rows = p.qs__op_l_rows;
        const uint h_cnt = p.qs__op_h_cnt;
        const uint d_nope = p.qs__op_d_nope;
        const uint d_lat = p.qs__op_d_lat;
        if (l >= l_rows || h >= h_cnt || c >= d_lat) return;

        const device bfloat* q_nope = reinterpret_cast<const device bfloat*>(b.qs__op_q_nope);
        const device bfloat* w_uk = reinterpret_cast<const device bfloat*>(b.qs__op_w_uk);
        device bfloat* q_absorb = reinterpret_cast<device bfloat*>(b.qs__op_q_absorb);

        const size_t q_row = (size_t(l) * size_t(h_cnt) + size_t(h)) * size_t(d_nope);
        const size_t w_head = size_t(h) * size_t(d_nope) * size_t(d_lat);

        float acc = 0.0f;
        for (uint d = lane; d < d_nope; d += 32u) {
            const float qv = float(q_nope[q_row + d]);
            const float wv = float(w_uk[w_head + size_t(d) * size_t(d_lat) + size_t(c)]);
            acc = metal::fma(qv, wv, acc);
        }
        acc = metal::simd_sum(acc);
        if (lane == 0u) {
            q_absorb[(size_t(l) * size_t(h_cnt) + size_t(h)) * size_t(d_lat) + size_t(c)] = bfloat(acc);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

// BF16 2D 128x128 block-scale OCP FP8-E4M3FN weight dequantizer:
//   w_bf16[n, k] = bf16(e4m3fn_to_f32(w_fp8[n, k]) * w_scales[(n / 128) * ceil(k_dim / 128) + (k / 128)])
// Inputs: `w_fp8 [n_dim, k_dim]` (u8), `w_scales [ceil(n_dim/128), ceil(k_dim/128)]` (f32).
// Output: `w_bf16 [n_dim, k_dim]` (bf16).
// Grid: (ceil(k_dim / 128), n_dim, 1), TG: (128, 1, 1).
struct Ds41Fp8Block128DequantCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        const uint tid = sg * 32u + lane;
        const uint bk = qs_tgid3.x;
        const uint n = qs_tgid3.y;

        const uint n_dim = p.qs__op_n_dim;
        const uint k_dim = p.qs__op_k_dim;
        const uint k = bk * 128u + tid;
        if (n >= n_dim || k >= k_dim) return;

        const device qs_u8* w_fp8 = reinterpret_cast<const device qs_u8*>(b.qs__op_w_fp8);
        const device float* w_scales = reinterpret_cast<const device float*>(b.qs__op_w_scales);
        device bfloat* w_bf16 = reinterpret_cast<device bfloat*>(b.qs__op_w_bf16);

        const uint nb_k = (k_dim + 127u) >> 7u;
        const float sc = w_scales[size_t(n >> 7u) * size_t(nb_k) + size_t(bk)];
        const size_t off = size_t(n) * size_t(k_dim) + size_t(k);
        w_bf16[off] = bfloat(qs_ds41_fp8_e4m3_to_f32(w_fp8[off]) * sc);
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_DS41_BF16_MLA_QKH_HPP
