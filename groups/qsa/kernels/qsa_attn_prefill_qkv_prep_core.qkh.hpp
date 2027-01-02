// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Prefill Attention Q/K/V Prep + Q INT8 Quant Core (`QsaAttnPrefillQkvPrepQuantCore`).
//
// Exact 0-ULP equivalence with verbatim `src/attention/qsa.metal` (`QSA_KERNEL == 31`, `K31_FAST == 0`,
// `tnx_attn_prefill_qkv_prep_quant_fast`, `L267`, `T=bfloat16, QT=bfloat16, KT=bfloat16, HD=256, RD=64, HQ=16, HK=2`):
//   - Q TGs (`(HQ / 8) * S = 2 * S` TGs): 8 SGs = 8 Q heads of token `t`, shared `cs_s[0][32]`/`sn_s[0][32]`
//     RoPE trig in SMEM, `simd_shuffle_xor(4u)` partial RoPE(`RD=64`), per-head RMSNorm (f32 product -> bf16),
//     per-head INT8 row quantization -> `q_q [1, 16, S, 256] int8`, `q_s [16 * S] float`.
//   - KV TGs (`ceilDiv(S, 2)` TGs): 2 tokens x (2 K SGs + 2 V SGs), shared `cs_s[2][32]`/`sn_s[2][32]`,
//     K per-head RMSNorm (exact MLX `bf16(bf16(w) * bf16(x * inv))` rounding) + partial RoPE(`RD=64`),
//     V coalesced 16-byte copy -> `ok`, `ov` at `[hk_idx * kv_cap + kv_write_off + tok_abs, 256]` bf16.
//
// Composable 3-stage KGDAG slots (zero direct buffer accesses in core, 0 AIR stack allocas via `float4` SSA):
//   1. `Binding::in_t` mid      (`AttnQkvStridedLoader`): loads 8 floats (`float4 lo, hi`) / 8 bf16s from strided `q_proj`/`k_proj`/`v_proj`
//   2. `Binding::in_t` epilogue (`AttnRmsNormRope64Hook`): Q/K RMSNorm + shared-trig shuffle RoPE(64) + Q INT8 quant
//   3. `Binding::store_t`       (`AttnQkvPrepStore`): stores `q_q`, `q_s`, `ok`, `ov`
//
// Grid: `((HQ / 8) * S + ceilDiv(S, 2), 1, 1)` threadgroups, Threadgroup: `(256, 1, 1)`.
// SMEM: `512 B` (`cs_s[2][32]` + `sn_s[2][32]` f32), zero stack allocas, `.mlx_safe`.

#ifndef QS_QSA_ATTN_PREFILL_QKV_PREP_CORE_QKH_HPP
#define QS_QSA_ATTN_PREFILL_QKV_PREP_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#include "quant/fwht_butterfly.qkh.hpp"

#ifndef TNX_QSA_HEAD_DIM
#error "TNX_QSA_HEAD_DIM must be defined by turbonax-fusion-gen from groups/qsa/src/graphs.zig"
#endif

static_assert(TNX_QSA_HEAD_DIM == 256, "QsaAttnPrefillQkvPrepQuantCore requires HEAD_DIM == 256");

namespace qs_hooks {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
static QS_DEVICE QS_FORCEINLINE float qsa_k31_sum_sq4(float4 a, float4 b) {
    float acc = 0.0f;
    acc = metal::fma(a.x, a.x, acc);
    acc = metal::fma(a.y, a.y, acc);
    acc = metal::fma(a.z, a.z, acc);
    acc = metal::fma(a.w, a.w, acc);
    acc = metal::fma(b.x, b.x, acc);
    acc = metal::fma(b.y, b.y, acc);
    acc = metal::fma(b.z, b.z, acc);
    acc = metal::fma(b.w, b.w, acc);
    return acc;
}
#endif

struct AttnQkvStridedLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR qs_u32 kHeadDim = TNX_QSA_HEAD_DIM;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_q_proj[(size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    // Contract enforces 16B base alignment, elem_stride == 1, s1 % 8 == 0, col_off % 8 == 0,
    // and base = (lane & 31) * 8, so (src + base) is always 16B-aligned and uses uint4 directly
    // (bit-exact with v1's uint4 load & sum-of-squares accumulation order).
    static QS_DEVICE QS_FORCEINLINE float load_bf16_8_ss(
        const device bfloat* src,
        uint base,
        thread float4& lo,
        thread float4& hi
    ) {
        const uint4 xu = *(const device uint4*)(src + base);
        lo = float4(as_type<bfloat4>(xu.xy));
        hi = float4(as_type<bfloat4>(xu.zw));
        return qsa_k31_sum_sq4(lo, hi);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_q8_ss(
        QS_CONST_REF(Bindings) b,
        uint t,
        uint head,
        uint base,
        uint q_s1,
        uint q_s2,
        thread float4& lo,
        thread float4& hi
    ) {
        (void)q_s2;
        const device bfloat* q_proj = reinterpret_cast<const device bfloat*>(b.qs__op_q_proj);
        const device bfloat* src = q_proj + (size_t)t * (size_t)q_s1 + (size_t)head * 512ul;
        return load_bf16_8_ss(src, base, lo, hi);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_k8_ss(
        QS_CONST_REF(Bindings) b,
        uint tok_abs,
        uint hk_idx,
        uint base,
        uint k_s1,
        uint k_s2,
        uint k_col_off,
        thread float4& lo,
        thread float4& hi
    ) {
        (void)k_s2;
        const device bfloat* k_proj = reinterpret_cast<const device bfloat*>(b.qs__op_k_proj);
        const device bfloat* src =
            k_proj + (size_t)tok_abs * (size_t)k_s1 + ((size_t)k_col_off + (size_t)hk_idx * 256ul);
        return load_bf16_8_ss(src, base, lo, hi);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_v8_u4(
        QS_CONST_REF(Bindings) b,
        uint tok_abs,
        uint hk_idx,
        uint base,
        uint v_s1,
        uint v_s2,
        uint v_col_off
    ) {
        (void)v_s2;
        const device bfloat* v_proj = reinterpret_cast<const device bfloat*>(b.qs__op_v_proj);
        const device bfloat* src =
            v_proj + (size_t)tok_abs * (size_t)v_s1 + ((size_t)v_col_off + (size_t)hk_idx * 256ul);
        return *(const device uint4*)(src + base);
    }
#endif
};

struct AttnRmsNormRope64Hook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        return v * qs_bf16_to_f32(ctx.qs__op_q_norm[(size_t)ctx.col_idx & 255u]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    struct EarlyTrig {
        int offset;
        uint rd;
        float rope_theta;
    };

    struct TrigCtx {
        int offset;
        float inv_half_dim;
        float log2_theta;
    };

    template <typename Params>
    static QS_DEVICE QS_FORCEINLINE EarlyTrig read_early_trig(QS_PARAM_REF(Params) p) {
        return { p.qs__op_offset, p.qs__op_rope_dims, p.qs__op_rope_theta };
    }

    static QS_DEVICE QS_FORCEINLINE TrigCtx finish_trig(EarlyTrig e) {
        const uint half_rd = e.rd >> 1;
        return {
            e.offset,
            (e.rd > 0u) ? (1.0f / float(half_rd)) : 0.0f,
            (e.rd > 0u) ? metal::precise::log2(e.rope_theta) : 0.0f,
        };
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_trig_q(
        QS_CONST_REF(Bindings) b,
        TrigCtx tc,
        uint t,
        uint tid,
        threadgroup float* cs_s,
        threadgroup float* sn_s
    ) {
        (void)b;
        if (tid < 32u) {
            const float pos = float(tc.offset + int(t));
            const float inv_freq = metal::precise::exp2(-float(tid) * tc.inv_half_dim * tc.log2_theta);
            const float ang = pos * inv_freq;
            cs_s[tid] = metal::precise::cos(ang);
            sn_s[tid] = metal::precise::sin(ang);
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_trig_kv(
        QS_CONST_REF(Bindings) b,
        TrigCtx tc,
        uint t0,
        uint S,
        uint tid,
        threadgroup float* cs_s,
        threadgroup float* sn_s
    ) {
        (void)b;
        if (tid < 64u) {
            const uint tok_local = tid >> 5;
            const uint d = tid & 31u;
            const uint tok_abs = t0 + tok_local;
            if (tok_abs < S) {
                const float pos = float(tc.offset + int(tok_abs));
                const float inv_freq = metal::precise::exp2(-float(d) * tc.inv_half_dim * tc.log2_theta);
                const float ang = pos * inv_freq;
                cs_s[tok_local * 32u + d] = metal::precise::cos(ang);
                sn_s[tok_local * 32u + d] = metal::precise::sin(ang);
            }
        }
    }

    static QS_DEVICE QS_FORCEINLINE float4 shuffle_xor_f4(float4 v, ushort mask) {
        return float4(
            metal::simd_shuffle_xor(v.x, mask),
            metal::simd_shuffle_xor(v.y, mask),
            metal::simd_shuffle_xor(v.z, mask),
            metal::simd_shuffle_xor(v.w, mask));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void norm_rope_quant_q(
        QS_CONST_REF(Bindings) b,
        float4 xlo,
        float4 xhi,
        float acc,
        float eps,
        uint lane,
        uint base,
        const threadgroup float* cs_row,
        const threadgroup float* sn_row,
        thread uint2& out_q8,
        thread float& out_qsc
    ) {
        const float inv = metal::precise::rsqrt(metal::simd_sum(acc) / 256.0f + eps);
        const device bfloat* qw = reinterpret_cast<const device bfloat*>(b.qs__op_q_norm);
        const uint4 wu = *(const device uint4*)(qw + base);
        const float4 w0 = float4(as_type<bfloat4>(wu.xy));
        const float4 w1 = float4(as_type<bfloat4>(wu.zw));

        // Match v1 exact f32 product -> bfloat cast -> f32
        const float4 nlo(
            float(bfloat((xlo.x * inv) * w0.x)),
            float(bfloat((xlo.y * inv) * w0.y)),
            float(bfloat((xlo.z * inv) * w0.z)),
            float(bfloat((xlo.w * inv) * w0.w)));
        const float4 nhi(
            float(bfloat((xhi.x * inv) * w1.x)),
            float(bfloat((xhi.y * inv) * w1.y)),
            float(bfloat((xhi.z * inv) * w1.z)),
            float(bfloat((xhi.w * inv) * w1.w)));

        const float4 plo = shuffle_xor_f4(nlo, 4u);
        const float4 phi = shuffle_xor_f4(nhi, 4u);

        float4 rlo, rhi;
        if (lane < 4u) {
            const float4 c0(cs_row[base + 0u], cs_row[base + 1u], cs_row[base + 2u], cs_row[base + 3u]);
            const float4 s0(sn_row[base + 0u], sn_row[base + 1u], sn_row[base + 2u], sn_row[base + 3u]);
            const float4 c1(cs_row[base + 4u], cs_row[base + 5u], cs_row[base + 6u], cs_row[base + 7u]);
            const float4 s1(sn_row[base + 4u], sn_row[base + 5u], sn_row[base + 6u], sn_row[base + 7u]);
            rlo = float4(
                float(bfloat(nlo.x * c0.x - plo.x * s0.x)),
                float(bfloat(nlo.y * c0.y - plo.y * s0.y)),
                float(bfloat(nlo.z * c0.z - plo.z * s0.z)),
                float(bfloat(nlo.w * c0.w - plo.w * s0.w)));
            rhi = float4(
                float(bfloat(nhi.x * c1.x - phi.x * s1.x)),
                float(bfloat(nhi.y * c1.y - phi.y * s1.y)),
                float(bfloat(nhi.z * c1.z - phi.z * s1.z)),
                float(bfloat(nhi.w * c1.w - phi.w * s1.w)));
        } else if (lane < 8u) {
            const uint b0 = base - 32u;
            const float4 c0(cs_row[b0 + 0u], cs_row[b0 + 1u], cs_row[b0 + 2u], cs_row[b0 + 3u]);
            const float4 s0(sn_row[b0 + 0u], sn_row[b0 + 1u], sn_row[b0 + 2u], sn_row[b0 + 3u]);
            const float4 c1(cs_row[b0 + 4u], cs_row[b0 + 5u], cs_row[b0 + 6u], cs_row[b0 + 7u]);
            const float4 s1(sn_row[b0 + 4u], sn_row[b0 + 5u], sn_row[b0 + 6u], sn_row[b0 + 7u]);
            rlo = float4(
                float(bfloat(plo.x * s0.x + nlo.x * c0.x)),
                float(bfloat(plo.y * s0.y + nlo.y * c0.y)),
                float(bfloat(plo.z * s0.z + nlo.z * c0.z)),
                float(bfloat(plo.w * s0.w + nlo.w * c0.w)));
            rhi = float4(
                float(bfloat(phi.x * s1.x + nhi.x * c1.x)),
                float(bfloat(phi.y * s1.y + nhi.y * c1.y)),
                float(bfloat(phi.z * s1.z + nhi.z * c1.z)),
                float(bfloat(phi.w * s1.w + nhi.w * c1.w)));
        } else {
            rlo = nlo;
            rhi = nhi;
        }

        const float amax = qs_simd_absmax_f32(::qs_fwht::absmax8_bits<false>(
            rlo.x, rlo.y, rlo.z, rlo.w, rhi.x, rhi.y, rhi.z, rhi.w));
        const float qsc = qs_floor_scale_f32(amax, 1e-20f) / 127.0f;
        const char4 q0 = char4(metal::clamp(int4(metal::rint(rlo / qsc)), int4(-127), int4(127)));
        const char4 q1 = char4(metal::clamp(int4(metal::rint(rhi / qsc)), int4(-127), int4(127)));
        out_q8 = uint2(as_type<uint>(q0), as_type<uint>(q1));
        out_qsc = qsc;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 norm_rope_q_bf16(
        QS_CONST_REF(Bindings) b,
        float4 xlo,
        float4 xhi,
        float acc,
        float eps,
        uint lane,
        uint base,
        const threadgroup float* cs_row,
        const threadgroup float* sn_row
    ) {
        const float inv = metal::precise::rsqrt(metal::simd_sum(acc) / 256.0f + eps);
        const device bfloat* qw = reinterpret_cast<const device bfloat*>(b.qs__op_q_norm);
        const uint4 wu = *(const device uint4*)(qw + base);
        const float4 w0 = float4(as_type<bfloat4>(wu.xy));
        const float4 w1 = float4(as_type<bfloat4>(wu.zw));

        // Exact f32 product -> bfloat cast -> f32 (matches norm_rope_quant_q and rmsNorm .fast_lossless)
        const float4 nlo(
            float(bfloat((xlo.x * inv) * w0.x)),
            float(bfloat((xlo.y * inv) * w0.y)),
            float(bfloat((xlo.z * inv) * w0.z)),
            float(bfloat((xlo.w * inv) * w0.w)));
        const float4 nhi(
            float(bfloat((xhi.x * inv) * w1.x)),
            float(bfloat((xhi.y * inv) * w1.y)),
            float(bfloat((xhi.z * inv) * w1.z)),
            float(bfloat((xhi.w * inv) * w1.w)));

        const float4 plo = shuffle_xor_f4(nlo, 4u);
        const float4 phi = shuffle_xor_f4(nhi, 4u);

        bfloat4 q0_bf, q1_bf;
        if (lane < 4u) {
            const float4 c0(cs_row[base + 0u], cs_row[base + 1u], cs_row[base + 2u], cs_row[base + 3u]);
            const float4 s0(sn_row[base + 0u], sn_row[base + 1u], sn_row[base + 2u], sn_row[base + 3u]);
            const float4 c1(cs_row[base + 4u], cs_row[base + 5u], cs_row[base + 6u], cs_row[base + 7u]);
            const float4 s1(sn_row[base + 4u], sn_row[base + 5u], sn_row[base + 6u], sn_row[base + 7u]);
            q0_bf = bfloat4(
                bfloat(nlo.x * c0.x - plo.x * s0.x),
                bfloat(nlo.y * c0.y - plo.y * s0.y),
                bfloat(nlo.z * c0.z - plo.z * s0.z),
                bfloat(nlo.w * c0.w - plo.w * s0.w));
            q1_bf = bfloat4(
                bfloat(nhi.x * c1.x - phi.x * s1.x),
                bfloat(nhi.y * c1.y - phi.y * s1.y),
                bfloat(nhi.z * c1.z - phi.z * s1.z),
                bfloat(nhi.w * c1.w - phi.w * s1.w));
        } else if (lane < 8u) {
            const uint b0 = base - 32u;
            const float4 c0(cs_row[b0 + 0u], cs_row[b0 + 1u], cs_row[b0 + 2u], cs_row[b0 + 3u]);
            const float4 s0(sn_row[b0 + 0u], sn_row[b0 + 1u], sn_row[b0 + 2u], sn_row[b0 + 3u]);
            const float4 c1(cs_row[b0 + 4u], cs_row[b0 + 5u], cs_row[b0 + 6u], cs_row[b0 + 7u]);
            const float4 s1(sn_row[b0 + 4u], sn_row[b0 + 5u], sn_row[b0 + 6u], sn_row[b0 + 7u]);
            q0_bf = bfloat4(
                bfloat(plo.x * s0.x + nlo.x * c0.x),
                bfloat(plo.y * s0.y + nlo.y * c0.y),
                bfloat(plo.z * s0.z + nlo.z * c0.z),
                bfloat(plo.w * s0.w + nlo.w * c0.w));
            q1_bf = bfloat4(
                bfloat(phi.x * s1.x + nhi.x * c1.x),
                bfloat(phi.y * s1.y + nhi.y * c1.y),
                bfloat(phi.z * s1.z + nhi.z * c1.z),
                bfloat(phi.w * s1.w + nhi.w * c1.w));
        } else {
            q0_bf = bfloat4(bfloat(nlo.x), bfloat(nlo.y), bfloat(nlo.z), bfloat(nlo.w));
            q1_bf = bfloat4(bfloat(nhi.x), bfloat(nhi.y), bfloat(nhi.z), bfloat(nhi.w));
        }
        return uint4(as_type<uint2>(q0_bf), as_type<uint2>(q1_bf));
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 norm_rope_k(
        QS_CONST_REF(Bindings) b,
        float4 xlo,
        float4 xhi,
        float acc,
        float eps,
        uint lane,
        uint base,
        const threadgroup float* cs_row,
        const threadgroup float* sn_row
    ) {
        const float inv = metal::precise::rsqrt(metal::simd_sum(acc) / 256.0f + eps);
        const device bfloat* kw = reinterpret_cast<const device bfloat*>(b.qs__op_k_norm);
        const uint4 wu = *(const device uint4*)(kw + base);
        const bfloat4 wv0 = as_type<bfloat4>(wu.xy);
        const bfloat4 wv1 = as_type<bfloat4>(wu.zw);

        // Match v1 exact MLX `bfloat(bfloat(w) * bfloat(x * inv))` rounding for K norm
        const float4 nlo(
            float(bfloat(wv0[0] * bfloat(xlo.x * inv))),
            float(bfloat(wv0[1] * bfloat(xlo.y * inv))),
            float(bfloat(wv0[2] * bfloat(xlo.z * inv))),
            float(bfloat(wv0[3] * bfloat(xlo.w * inv))));
        const float4 nhi(
            float(bfloat(wv1[0] * bfloat(xhi.x * inv))),
            float(bfloat(wv1[1] * bfloat(xhi.y * inv))),
            float(bfloat(wv1[2] * bfloat(xhi.z * inv))),
            float(bfloat(wv1[3] * bfloat(xhi.w * inv))));

        const float4 plo = shuffle_xor_f4(nlo, 4u);
        const float4 phi = shuffle_xor_f4(nhi, 4u);

        bfloat4 o0, o1;
        if (lane < 4u) {
            const float4 c0(cs_row[base + 0u], cs_row[base + 1u], cs_row[base + 2u], cs_row[base + 3u]);
            const float4 s0(sn_row[base + 0u], sn_row[base + 1u], sn_row[base + 2u], sn_row[base + 3u]);
            const float4 c1(cs_row[base + 4u], cs_row[base + 5u], cs_row[base + 6u], cs_row[base + 7u]);
            const float4 s1(sn_row[base + 4u], sn_row[base + 5u], sn_row[base + 6u], sn_row[base + 7u]);
            o0 = bfloat4(
                bfloat(nlo.x * c0.x - plo.x * s0.x),
                bfloat(nlo.y * c0.y - plo.y * s0.y),
                bfloat(nlo.z * c0.z - plo.z * s0.z),
                bfloat(nlo.w * c0.w - plo.w * s0.w));
            o1 = bfloat4(
                bfloat(nhi.x * c1.x - phi.x * s1.x),
                bfloat(nhi.y * c1.y - phi.y * s1.y),
                bfloat(nhi.z * c1.z - phi.z * s1.z),
                bfloat(nhi.w * c1.w - phi.w * s1.w));
        } else if (lane < 8u) {
            const uint b0 = base - 32u;
            const float4 c0(cs_row[b0 + 0u], cs_row[b0 + 1u], cs_row[b0 + 2u], cs_row[b0 + 3u]);
            const float4 s0(sn_row[b0 + 0u], sn_row[b0 + 1u], sn_row[b0 + 2u], sn_row[b0 + 3u]);
            const float4 c1(cs_row[b0 + 4u], cs_row[b0 + 5u], cs_row[b0 + 6u], cs_row[b0 + 7u]);
            const float4 s1(sn_row[b0 + 4u], sn_row[b0 + 5u], sn_row[b0 + 6u], sn_row[b0 + 7u]);
            o0 = bfloat4(
                bfloat(plo.x * s0.x + nlo.x * c0.x),
                bfloat(plo.y * s0.y + nlo.y * c0.y),
                bfloat(plo.z * s0.z + nlo.z * c0.z),
                bfloat(plo.w * s0.w + nlo.w * c0.w));
            o1 = bfloat4(
                bfloat(phi.x * s1.x + nhi.x * c1.x),
                bfloat(phi.y * s1.y + nhi.y * c1.y),
                bfloat(phi.z * s1.z + nhi.z * c1.z),
                bfloat(phi.w * s1.w + nhi.w * c1.w));
        } else {
            o0 = bfloat4(bfloat(nlo.x), bfloat(nlo.y), bfloat(nlo.z), bfloat(nlo.w));
            o1 = bfloat4(bfloat(nhi.x), bfloat(nhi.y), bfloat(nhi.z), bfloat(nhi.w));
        }
        return uint4(as_type<uint2>(o0), as_type<uint2>(o1));
    }
#endif
};

struct AttnRmsNormRope64AnglesHook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        return AttnRmsNormRope64Hook::apply(v, ctx);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    struct EarlyTrig {};
    struct TrigCtx {};

    template <typename Params>
    static QS_DEVICE QS_FORCEINLINE EarlyTrig read_early_trig(QS_PARAM_REF(Params) p) {
        (void)p;
        return {};
    }

    static QS_DEVICE QS_FORCEINLINE TrigCtx finish_trig(EarlyTrig e) {
        (void)e;
        return {};
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_trig_q(
        QS_CONST_REF(Bindings) b,
        TrigCtx tc,
        uint t,
        uint tid,
        threadgroup float* cs_s,
        threadgroup float* sn_s
    ) {
        (void)tc;
        if (tid < 32u) {
            const device float* arow = b.qs__op_angles + (size_t)t * 64ul;
            cs_s[tid] = arow[tid];
            sn_s[tid] = arow[32u + tid];
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load_trig_kv(
        QS_CONST_REF(Bindings) b,
        TrigCtx tc,
        uint t0,
        uint S,
        uint tid,
        threadgroup float* cs_s,
        threadgroup float* sn_s
    ) {
        (void)tc;
        if (tid < 64u) {
            const uint tok_local = tid >> 5;
            const uint d = tid & 31u;
            const uint tok_abs = t0 + tok_local;
            if (tok_abs < S) {
                const device float* arow = b.qs__op_angles + (size_t)tok_abs * 64ul;
                cs_s[tok_local * 32u + d] = arow[d];
                sn_s[tok_local * 32u + d] = arow[32u + d];
            }
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void norm_rope_quant_q(
        QS_CONST_REF(Bindings) b,
        float4 xlo,
        float4 xhi,
        float acc,
        float eps,
        uint lane,
        uint base,
        const threadgroup float* cs_row,
        const threadgroup float* sn_row,
        thread uint2& out_q8,
        thread float& out_qsc
    ) {
        AttnRmsNormRope64Hook::norm_rope_quant_q(b, xlo, xhi, acc, eps, lane, base, cs_row, sn_row, out_q8, out_qsc);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 norm_rope_q_bf16(
        QS_CONST_REF(Bindings) b,
        float4 xlo,
        float4 xhi,
        float acc,
        float eps,
        uint lane,
        uint base,
        const threadgroup float* cs_row,
        const threadgroup float* sn_row
    ) {
        return AttnRmsNormRope64Hook::norm_rope_q_bf16(b, xlo, xhi, acc, eps, lane, base, cs_row, sn_row);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 norm_rope_k(
        QS_CONST_REF(Bindings) b,
        float4 xlo,
        float4 xhi,
        float acc,
        float eps,
        uint lane,
        uint base,
        const threadgroup float* cs_row,
        const threadgroup float* sn_row
    ) {
        return AttnRmsNormRope64Hook::norm_rope_k(b, xlo, xhi, acc, eps, lane, base, cs_row, sn_row);
    }
#endif
};

struct AttnQkvPrepStore {
    QS_STATIC_CONSTEXPR bool quantize_q = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(qs_i8 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_q_q[(size_t)ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_q(
        QS_CONST_REF(Bindings) b,
        uint local_row,
        uint base,
        uint lane,
        uint2 q8,
        float qsc
    ) {
        device int8_t* q_dst = b.qs__op_q_q + (size_t)local_row * 256ul + (size_t)base;
        *(device uint2*)q_dst = q8;
        if (lane == 0u) b.qs__op_q_s[local_row] = qsc;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_k(
        QS_CONST_REF(Bindings) b,
        uint hk_idx,
        uint tok_abs,
        uint kv_cap,
        uint kv_write_off,
        uint base,
        uint4 k8
    ) {
        const size_t dst_row = (size_t)hk_idx * (size_t)kv_cap + (size_t)(kv_write_off + tok_abs);
        device bfloat* dst = reinterpret_cast<device bfloat*>(b.qs__op_ok) + dst_row * 256ul;
        *(device uint4*)(dst + base) = k8;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_v(
        QS_CONST_REF(Bindings) b,
        uint hk_idx,
        uint tok_abs,
        uint kv_cap,
        uint kv_write_off,
        uint base,
        uint4 v8
    ) {
        const size_t dst_row = (size_t)hk_idx * (size_t)kv_cap + (size_t)(kv_write_off + tok_abs);
        device bfloat* dst = reinterpret_cast<device bfloat*>(b.qs__op_ov) + dst_row * 256ul;
        *(device uint4*)(dst + base) = v8;
    }
#endif
};

struct AttnQkvPrepBf16Store {
    QS_STATIC_CONSTEXPR bool quantize_q = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_oq[(size_t)ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_q(
        QS_CONST_REF(Bindings) b,
        uint local_row,
        uint base,
        uint lane,
        uint4 q8_bf
    ) {
        (void)lane;
        device bfloat* q_bf_dst = reinterpret_cast<device bfloat*>(b.qs__op_oq) + (size_t)local_row * 256ul;
        *(device uint4*)(q_bf_dst + base) = q8_bf;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_k(
        QS_CONST_REF(Bindings) b,
        uint hk_idx,
        uint tok_abs,
        uint kv_cap,
        uint kv_write_off,
        uint base,
        uint4 k8
    ) {
        const size_t dst_row = (size_t)hk_idx * (size_t)kv_cap + (size_t)(kv_write_off + tok_abs);
        device bfloat* dst = reinterpret_cast<device bfloat*>(b.qs__op_ok) + dst_row * 256ul;
        *(device uint4*)(dst + base) = k8;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_v(
        QS_CONST_REF(Bindings) b,
        uint hk_idx,
        uint tok_abs,
        uint kv_cap,
        uint kv_write_off,
        uint base,
        uint4 v8
    ) {
        const size_t dst_row = (size_t)hk_idx * (size_t)kv_cap + (size_t)(kv_write_off + tok_abs);
        device bfloat* dst = reinterpret_cast<device bfloat*>(b.qs__op_ov) + dst_row * 256ul;
        *(device uint4*)(dst + base) = v8;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename T>
struct qs_k31_unwrap_in {
    typedef T loader_t;
    typedef ::qs_hooks::AttnRmsNormRope64Hook hook_t;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_k31_unwrap_in<::QsChain<Pro, Mid, Epi>> {
    typedef Mid loader_t;
    typedef Epi hook_t;
};

struct QsaAttnPrefillQkvPrepQuantCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 512u; // cs_s[2][32] + sn_s[2][32] f32
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename qs_k31_unwrap_in<typename Binding::in_t>::loader_t Loader;
        typedef typename qs_k31_unwrap_in<typename Binding::in_t>::hook_t Hook;
        typedef typename Binding::store_t Store;

        const uint S = p.qs__op_seq_len;
        const typename Hook::EarlyTrig early_trig = Hook::read_early_trig(p);
        const float eps = p.qs__op_eps;
        const uint HQ = p.qs__op_hq;
        const uint HK = p.qs__op_hk;

        const uint sg = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = sg * 32u + lane;
        const uint base = lane * 8u;
        const uint tg_id = qs_tgid3.x;
        const uint n_hg = HQ >> 3;
        const uint q_tg_count = n_hg * S;
        const uint kv_tg_count = (S + 1u) >> 1;
        if (tg_id >= q_tg_count + kv_tg_count) return;

        threadgroup float* cs_s = reinterpret_cast<threadgroup float*>(smem);
        threadgroup float* sn_s = cs_s + 64u;

        const typename Hook::TrigCtx trig_ctx = Hook::finish_trig(early_trig);

        if (tg_id < q_tg_count) {
            const uint t = tg_id / n_hg;
            const uint head_group = tg_id % n_hg;
            const uint head = head_group * 8u + sg;
            const uint local_row = head * S + t;

            Hook::load_trig_q(b, trig_ctx, t, tid, cs_s, sn_s);
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            float4 xlo, xhi;
            const float acc = Loader::load_q8_ss(b, t, head, base, p.qs__op_q_s1, p.qs__op_q_s2, xlo, xhi);
            if constexpr (Store::quantize_q) {
                uint2 q8;
                float qsc;
                Hook::norm_rope_quant_q(b, xlo, xhi, acc, eps, lane, base, cs_s, sn_s, q8, qsc);
                Store::store_q(b, local_row, base, lane, q8, qsc);
            } else {
                const uint4 q8_bf = Hook::norm_rope_q_bf16(b, xlo, xhi, acc, eps, lane, base, cs_s, sn_s);
                Store::store_q(b, local_row, base, lane, q8_bf);
            }
        } else {
            const uint kv_tg = tg_id - q_tg_count;
            const uint t0 = kv_tg * 2u;

            Hook::load_trig_kv(b, trig_ctx, t0, S, tid, cs_s, sn_s);
            threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            if (sg < 4u) {
                const uint tok_local = sg >> 1;
                const uint hk_idx = sg & 1u;
                const uint tok_abs = t0 + tok_local;
                if (tok_abs < S && hk_idx < HK) {
                    float4 xlo, xhi;
                    const float acc = Loader::load_k8_ss(
                        b, tok_abs, hk_idx, base, p.qs__op_k_s1, p.qs__op_k_s2, p.qs__op_k_col_off, xlo, xhi);
                    const uint4 k8 = Hook::norm_rope_k(
                        b, xlo, xhi, acc, eps, lane, base, cs_s + tok_local * 32u, sn_s + tok_local * 32u);
                    Store::store_k(b, hk_idx, tok_abs, p.qs__op_kv_cap, p.qs__op_kv_write_off, base, k8);
                }
            } else {
                const uint v_sg = sg - 4u;
                const uint tok_local = v_sg >> 1;
                const uint hk_idx = v_sg & 1u;
                const uint tok_abs = t0 + tok_local;
                if (tok_abs < S && hk_idx < HK) {
                    const uint4 v8 = Loader::load_v8_u4(
                        b, tok_abs, hk_idx, base, p.qs__op_v_s1, p.qs__op_v_s2, p.qs__op_v_col_off);
                    Store::store_v(b, hk_idx, tok_abs, p.qs__op_kv_cap, p.qs__op_kv_write_off, base, v8);
                }
            }
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QSA_ATTN_PREFILL_QKV_PREP_CORE_QKH_HPP
