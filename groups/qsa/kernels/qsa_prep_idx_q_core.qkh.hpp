// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 QSA Indexer Query Prep Core (`QsaPrepIdxQCore`) and hooks.
//
// Exact 0-ULP equivalence with verbatim `src/attention/qsa.metal` (`QSA_KERNEL == 19`,
// `tnx_qsa_prep_idx_q`, `QNORM_T = bfloat16`, `IDX_HEADS = 4`, `IDX_DIM = 128`):
//   Fused slice `[0..512]` of `qk [1, n_q, C] bf16` (arbitrary `qk_s1`, `qk_s2`) +
//   per-head RMSNorm(`q_norm [128] bf16`, `eps`) + optional partial RoPE(`rope_dims == 64`,
//   `rope_theta`, `offset + r` or `pos[r * pos_s0]`) + transpose to `[1, 4, n_q, 128] bf16`.
//
// Decomposed 3-stage KGDAG slots (zero direct buffer accesses in core):
//   1. `Binding::in_t` mid      (`QsaIdxQSliceLoader`): loads 4 floats `(v0..v3)` from strided `qk`
//   2. `Binding::in_t` epilogue (`QsaRmsNormRope64Hook`): RMSNorm(128) + precise RoPE(64)
//   3. `Binding::store_t`       (`QsaIdxQTransposeStore`): stores `[1, 4, n_q, 128]` bf16
//
// Grid: `(n_q, 1, 1)` threadgroups, Threadgroup: `(128, 1, 1)` (4 simdgroups = 4 idx heads).
// Zero threadgroup memory, zero stack allocas, `.mlx_safe`.

#ifndef QS_QSA_PREP_IDX_Q_CORE_QKH_HPP
#define QS_QSA_PREP_IDX_Q_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

#ifndef TNX_QSA_IDX_HEADS
#error "TNX_QSA_IDX_HEADS must be defined by turbonax-fusion-gen from groups/qsa/src/graphs.zig"
#endif
#ifndef TNX_QSA_IDX_DIM
#error "TNX_QSA_IDX_DIM must be defined by turbonax-fusion-gen from groups/qsa/src/graphs.zig"
#endif

static_assert(TNX_QSA_IDX_HEADS == 4, "QsaPrepIdxQCore requires IDX_HEADS == 4 (4 simdgroups)");
static_assert(TNX_QSA_IDX_DIM == 128, "QsaPrepIdxQCore requires IDX_DIM == 128 (4 elems/lane)");

namespace qs_hooks {

struct QsaIdxQSliceLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR qs_u32 kIdxHeads = TNX_QSA_IDX_HEADS;
    QS_STATIC_CONSTEXPR qs_u32 kIdxDim = TNX_QSA_IDX_DIM;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_qk[(size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void load4(
        QS_CONST_REF(Bindings) b,
        uint r,
        uint h,
        uint lane,
        uint qk_s1,
        uint qk_s2,
        thread float& v0,
        thread float& v1,
        thread float& v2,
        thread float& v3
    ) {
        const device bfloat* qk = reinterpret_cast<const device bfloat*>(b.qs__op_qk);
        const size_t s2 = (size_t)qk_s2;
        const size_t q_base = (size_t)r * (size_t)qk_s1 + (size_t)h * (size_t)kIdxDim * s2;
        v0 = float(qk[q_base + (size_t)lane * s2]);
        v1 = float(qk[q_base + (size_t)(lane + 32u) * s2]);
        v2 = float(qk[q_base + (size_t)(lane + 64u) * s2]);
        v3 = float(qk[q_base + (size_t)(lane + 96u) * s2]);
    }
#endif
};

/// `.in.epilogue` hook performing exact v1 per-head RMSNorm (`QNORM_T = bfloat16`, bf16 round)
/// and optional partial RoPE (`rope_dims == 64`, `metal::precise::{rsqrt,exp2,log2,cos,sin}`).
struct QsaRmsNormRope64Hook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        return v * qs_bf16_to_f32(ctx.qs__op_q_norm[(size_t)ctx.col_idx & 127u]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void transform4(
        QS_CONST_REF(Bindings) b,
        uint r,
        uint lane,
        uint rope_dims,
        float rope_theta,
        float eps,
        uint use_offset,
        int offset,
        uint pos_s0,
        thread float& v0,
        thread float& v1,
        thread float& v2,
        thread float& v3
    ) {
        const device bfloat* qnorm = reinterpret_cast<const device bfloat*>(b.qs__op_q_norm);
        const float ss = metal::simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
        const float inv_rms = metal::precise::rsqrt(ss * (1.0f / 128.0f) + eps);
        v0 = float(bfloat((v0 * inv_rms) * float(qnorm[lane])));
        v1 = float(bfloat((v1 * inv_rms) * float(qnorm[lane + 32u])));
        v2 = float(bfloat((v2 * inv_rms) * float(qnorm[lane + 64u])));
        v3 = float(bfloat((v3 * inv_rms) * float(qnorm[lane + 96u])));

        if (rope_dims == 64u) {
            const device int* pos_buf = reinterpret_cast<const device int*>(b.qs__op_pos);
            const float pos = (use_offset != 0u)
                ? float(offset + int(r))
                : float(pos_buf[(size_t)r * (size_t)pos_s0]);
            const float inv_freq = metal::precise::exp2(
                (-float(2u * lane) / 64.0f) * metal::precise::log2(rope_theta));
            const float ang = pos * inv_freq;
            const float cs = metal::precise::cos(ang);
            const float sn = metal::precise::sin(ang);
            const float r0 = v0 * cs - v1 * sn;
            const float r1 = v0 * sn + v1 * cs;
            v0 = r0;
            v1 = r1;
        }
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void transform4_params(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        uint r,
        uint lane,
        thread float& v0,
        thread float& v1,
        thread float& v2,
        thread float& v3
    ) {
        transform4(
            b, r, lane, p.qs__op_rope_dims, p.qs__op_rope_theta, p.qs__op_eps,
            p.qs__op_use_offset, p.qs__op_offset, p.qs__op_pos_s0, v0, v1, v2, v3);
    }
#endif
};

/// `.in.epilogue` hook performing exact per-head RMSNorm (`QNORM_T = bfloat16`, bf16 round)
/// and partial RoPE(64) from a precomputed `[n_q, 64]` f32 `[cos(32), sin(32)]` angle table.
struct QsaRmsNormRope64AnglesHook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        return v * qs_bf16_to_f32(ctx.qs__op_q_norm[(size_t)ctx.col_idx & 127u]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void transform4_params(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        uint r,
        uint lane,
        thread float& v0,
        thread float& v1,
        thread float& v2,
        thread float& v3
    ) {
        const device bfloat* qnorm = reinterpret_cast<const device bfloat*>(b.qs__op_q_norm);
        const float ss = metal::simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
        const float inv_rms = metal::precise::rsqrt(ss * (1.0f / 128.0f) + p.qs__op_eps);
        v0 = float(bfloat((v0 * inv_rms) * float(qnorm[lane])));
        v1 = float(bfloat((v1 * inv_rms) * float(qnorm[lane + 32u])));
        v2 = float(bfloat((v2 * inv_rms) * float(qnorm[lane + 64u])));
        v3 = float(bfloat((v3 * inv_rms) * float(qnorm[lane + 96u])));

        const device float* arow = b.qs__op_angles + (size_t)r * 64ul;
        const float cs = arow[lane];
        const float sn = arow[32u + lane];
        const float r0 = v0 * cs - v1 * sn;
        const float r1 = v0 * sn + v1 * cs;
        v0 = r0;
        v1 = r1;
    }
#endif
};

struct QsaIdxQTransposeStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_out[(size_t)ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store4(
        QS_CONST_REF(Bindings) b,
        uint r,
        uint h,
        uint n_q,
        uint lane,
        float v0,
        float v1,
        float v2,
        float v3
    ) {
        device bfloat* out = reinterpret_cast<device bfloat*>(b.qs__op_out);
        const size_t out_base = ((size_t)h * (size_t)n_q + (size_t)r) * 128u;
        out[out_base + lane] = bfloat(v0);
        out[out_base + lane + 32u] = bfloat(v1);
        out[out_base + lane + 64u] = bfloat(v2);
        out[out_base + lane + 96u] = bfloat(v3);
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename T>
struct qs_qsa_prep_idx_q_unwrap_in {
    typedef T loader_t;
    typedef ::qs_hooks::QsaRmsNormRope64Hook norm_rope_t;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_qsa_prep_idx_q_unwrap_in<::QsChain<Pro, Mid, Epi>> {
    typedef Mid loader_t;
    typedef Epi norm_rope_t;
};

struct QsaPrepIdxQCore {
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
        typedef typename qs_qsa_prep_idx_q_unwrap_in<typename Binding::in_t>::loader_t Loader;
        typedef typename qs_qsa_prep_idx_q_unwrap_in<typename Binding::in_t>::norm_rope_t NormRope;
        typedef typename Binding::store_t Store;

        const uint r = QS_BLOCK_IDX_X();
        const uint h = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint n_q = p.qs__op_n_q;
        if (r >= n_q) return;

        float v0, v1, v2, v3;
        Loader::load4(b, r, h, lane, p.qs__op_qk_s1, p.qs__op_qk_s2, v0, v1, v2, v3);
        NormRope::transform4_params(b, p, r, lane, v0, v1, v2, v3);
        Store::store4(b, r, h, n_q, lane, v0, v1, v2, v3);
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QSA_PREP_IDX_Q_CORE_QKH_HPP
