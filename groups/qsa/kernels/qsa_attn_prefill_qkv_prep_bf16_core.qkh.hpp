// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Prefill Attention BF16 Q/K/V Prep Core (`QsaAttnPrefillQkvPrepBf16Core`, `L222`).
//
// Exact 0-ULP port of `src/attention/qsa.metal` (`QSA_KERNEL == 26`, `K26_QUANT_Q == 0`,
// `tnx_attn_prefill_qkv_prep`, `T=bfloat16, QT=bfloat16, KT=bfloat16, HD=256`):
//   - Q rows `[0, HQ*S)`: per-head RMSNorm(256) + partial RoPE (`traditional=false, offset+t`) -> `oq [1, HQ, S, 256]` bf16
//   - K rows `[HQ*S, (HQ+HK)*S)`: per-head RMSNorm(256) + partial RoPE -> `ok [1, HK, S, 256]` bf16
//   - V rows `[(HQ+HK)*S, (HQ+2*HK)*S)`: coalesced/strided transpose -> `ov [1, HK, S, 256]` bf16
//
// Grid: `((HQ + 2 * HK) * S, 1, 1)` threadgroups, Threadgroup: `(32, 1, 1)`.
// SMEM: `512 B` (`bfloat nrm[256]`), zero stack allocas, `.mlx_safe`.

#ifndef QS_QSA_ATTN_PREFILL_QKV_PREP_BF16_CORE_QKH_HPP
#define QS_QSA_ATTN_PREFILL_QKV_PREP_BF16_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

#ifndef TNX_QSA_HEAD_DIM
#error "TNX_QSA_HEAD_DIM must be defined by turbonax-fusion-gen from groups/qsa/src/graphs.zig"
#endif

static_assert(TNX_QSA_HEAD_DIM == 256, "QsaAttnPrefillQkvPrepBf16Core requires HEAD_DIM == 256");

namespace qs_hooks {

struct QsaAttnPrefillQkvPrepBf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR qs_u32 kHeadDim = TNX_QSA_HEAD_DIM;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_q_proj[(size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* q_src(
        QS_CONST_REF(Bindings) b, uint t, uint head, size_t s1, size_t s2
    ) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_q_proj) +
            (size_t)t * s1 + (size_t)head * 512ul * s2;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* k_src(
        QS_CONST_REF(Bindings) b, uint t, uint head, size_t s1, size_t s2
    ) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_k_proj) +
            (size_t)t * s1 + (size_t)head * 256ul * s2;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* v_src(
        QS_CONST_REF(Bindings) b, uint t, uint head, size_t s1, size_t s2
    ) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_v_proj) +
            (size_t)t * s1 + (size_t)head * 256ul * s2;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* qw_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_qw);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE const device bfloat* kw_ptr(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_kw);
    }
#endif
};

struct QsaAttnPrefillQkvPrepBf16Store {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_oq[(size_t)ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_o_vec8(
        QS_CONST_REF(Bindings) b,
        bool is_q,
        uint local_row,
        uint base,
        metal::vec<bfloat, 4> v0,
        metal::vec<bfloat, 4> v1
    ) {
        device bfloat* dst = reinterpret_cast<device bfloat*>(is_q ? b.qs__op_oq : b.qs__op_ok) +
            (size_t)local_row * 256ul;
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(dst + base) = v0;
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(dst + base + 4u) = v1;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_v_vec8(
        QS_CONST_REF(Bindings) b,
        uint local_row,
        uint base,
        metal::vec<bfloat, 4> v0,
        metal::vec<bfloat, 4> v1
    ) {
        device bfloat* dst = reinterpret_cast<device bfloat*>(b.qs__op_ov) +
            (size_t)local_row * 256ul;
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(dst + base) = v0;
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(dst + base + 4u) = v1;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct QsaAttnPrefillQkvPrepBf16Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 512u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t LoaderT;
        typedef typename Binding::store_t StoreT;

        constexpr uint HD = 256u;
        const uint S = p.qs__op_seq_len;
        const int offset = p.qs__op_offset;
        const int RD = int(p.qs__op_rope_dim);
        const float rope_theta = p.qs__op_rope_theta;
        const float eps = p.qs__op_eps;
        const uint HQ = p.qs__op_hq;
        const uint HK = p.qs__op_hk;

        const uint row = QS_BLOCK_IDX_X();
        const uint lane = QS_HW_LANE_ID();
        const uint base = lane * 8u;
        const uint q_rows = HQ * S;
        const uint k_rows = HK * S;
        const uint v_rows = HK * S;
        if (row >= q_rows + k_rows + v_rows) return;

        if (row >= q_rows + k_rows) {
            const uint local_row = row - q_rows - k_rows;
            const uint head = local_row / S;
            const uint t = local_row % S;
            const size_t v_s1 = (size_t)p.qs__op_v_s1;
            const size_t v_s2 = (size_t)p.qs__op_v_s2;
            const device bfloat* src = LoaderT::v_src(b, t, head, v_s1, v_s2);
            metal::vec<bfloat, 4> vv0, vv1;
            if (v_s2 == 1ul && ((reinterpret_cast<ulong>(src + base)) & 7ul) == 0ul) {
                vv0 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(src + base);
                vv1 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(src + base + 4u);
            } else {
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 4u; ++i) {
                    vv0[i] = src[(size_t)(base + i) * v_s2];
                    vv1[i] = src[(size_t)(base + 4u + i) * v_s2];
                }
            }
            StoreT::store_v_vec8(b, local_row, base, vv0, vv1);
            return;
        }

        const bool is_q = row < q_rows;
        const uint local_row = is_q ? row : (row - q_rows);
        const uint head = local_row / S;
        const uint t = local_row % S;
        const size_t s1 = is_q ? (size_t)p.qs__op_q_s1 : (size_t)p.qs__op_k_s1;
        const size_t s2 = is_q ? (size_t)p.qs__op_q_s2 : (size_t)p.qs__op_k_s2;
        const device bfloat* src = is_q
            ? LoaderT::q_src(b, t, head, s1, s2)
            : LoaderT::k_src(b, t, head, s1, s2);

        float4 xf0, xf1;
        float acc = 0.0f;
        if (s2 == 1ul && ((reinterpret_cast<ulong>(src + base)) & 7ul) == 0ul) {
            const metal::vec<bfloat, 4> xv0 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(src + base);
            const metal::vec<bfloat, 4> xv1 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(src + base + 4u);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                const float v0 = float(xv0[i]);
                const float v1 = float(xv1[i]);
                xf0[i] = v0;
                xf1[i] = v1;
                acc += v0 * v0 + v1 * v1;
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                const float v = float(src[(size_t)(base + i) * s2]);
                xf0[i] = v;
                acc += v * v;
            }
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                const float v = float(src[(size_t)(base + 4u + i) * s2]);
                xf1[i] = v;
                acc += v * v;
            }
        }
        acc = metal::simd_sum(acc);
        const float inv = metal::precise::rsqrt(acc / float(HD) + eps);

        threadgroup bfloat* nrm = reinterpret_cast<threadgroup bfloat*>(smem_raw);
        const device bfloat* w_ptr = is_q ? LoaderT::qw_ptr(b) : LoaderT::kw_ptr(b);
        const size_t w_s0 = is_q ? (size_t)p.qs__op_qw_s0 : (size_t)p.qs__op_kw_s0;
        if (w_s0 == 1ul && ((reinterpret_cast<ulong>(w_ptr + base)) & 15ul) == 0ul) {
            const metal::vec<bfloat, 4> wv0 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(w_ptr + base);
            const metal::vec<bfloat, 4> wv1 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(w_ptr + base + 4u);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                nrm[base + i] = bfloat((xf0[i] * inv) * float(wv0[i]));
                nrm[base + 4u + i] = bfloat((xf1[i] * inv) * float(wv1[i]));
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                nrm[base + i] = bfloat((xf0[i] * inv) * float(w_ptr[(size_t)(base + i) * w_s0]));
            }
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                nrm[base + 4u + i] = bfloat((xf1[i] * inv) * float(w_ptr[(size_t)(base + 4u + i) * w_s0]));
            }
        }
        metal::simdgroup_barrier(metal::mem_flags::mem_threadgroup);

        const uint half_rd = uint(RD) >> 1;
        const float inv_half_dim = (RD > 0) ? (1.0f / float(half_rd)) : 0.0f;
        const float log2_theta = (RD > 0) ? metal::precise::log2(rope_theta) : 0.0f;
        const float pos = float(offset + int(t));

        metal::vec<bfloat, 4> out_v0, out_v1;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            const uint j = base + i;
            bfloat r;
            if (RD <= 0 || j >= uint(RD)) {
                r = nrm[j];
            } else {
                const uint d = (j < half_rd) ? j : (j - half_rd);
                const float inv_freq = metal::precise::exp2(-float(d) * inv_half_dim * log2_theta);
                const float ang = pos * inv_freq;
                const float cs = metal::precise::cos(ang);
                const float sn = metal::precise::sin(ang);
                if (j < half_rd) {
                    r = bfloat(float(nrm[j]) * cs - float(nrm[j + half_rd]) * sn);
                } else {
                    r = bfloat(float(nrm[j - half_rd]) * sn + float(nrm[j]) * cs);
                }
            }
            if (i < 4u) out_v0[i] = r;
            else out_v1[i - 4u] = r;
        }
        StoreT::store_o_vec8(b, is_q, local_row, base, out_v0, out_v1);
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QSA_ATTN_PREFILL_QKV_PREP_BF16_CORE_QKH_HPP
