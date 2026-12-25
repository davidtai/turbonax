// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Deterministic MoE Gather-Reduce + Shared-Expert Tail Core
// (`NaxBf16MoeGatherReduceCore`) and stateless KGDAG hooks.
//
// Eliminates `DET_I32=2` atomic scatter, 290 MiB/layer zero-fills, `FinalizePlain`, and
// 3 unfused shared-expert tail ops (`sigmoid`, `mul`, `add`) in ONE vectorized launch:
//   - Each thread processes 4 contiguous hidden BF16 elements (`vec<bfloat, 4>`), amortizing
//     `inv_order[row * topk + e]` and `scores[row * topk + e]` loads 4x.
//   - Accumulates `total += bfloat(down_out[inv * H + col] * score)` in exact BF16 order
//     `e = 0 .. topk - 1` (0-ULP bit-identical to sequential BF16 top-k reduction).
//   - Optional `WithShared=true` epilogue adds `bfloat(sigtab[gate_logit[row]] * shared_down[row, col])`
//     in the exact BF16 rounding order of `sigmoid + mul + add`.
//
// Grid: `(ceilDiv(m_tokens * (h_dim / 4), 256), 1, 1)`, TG: `(256, 1, 1)`, SMEM: `0 B`.
// 0 LLVM AIR stack allocas.

#ifndef QS_NAX_BF16_MOE_GATHER_REDUCE_CORE_QKH_HPP
#define QS_NAX_BF16_MOE_GATHER_REDUCE_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

template <bool WithShared>
struct NaxBf16MoeGatherReduceLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kWithShared = WithShared;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_down_out[ctx.row_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint32_t loadInv(QS_CONST_REF(Bindings) b, uint64_t at) {
        return reinterpret_cast<const device uint32_t*>(b.qs__op_inv_order)[at];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadScore(QS_CONST_REF(Bindings) b, uint64_t at) {
        return reinterpret_cast<const device bfloat*>(b.qs__op_scores)[at];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> loadDown4(
        QS_CONST_REF(Bindings) b,
        uint64_t sorted_row,
        uint64_t h_dim,
        uint64_t col4
    ) {
        const device bfloat* p = reinterpret_cast<const device bfloat*>(b.qs__op_down_out);
        return *reinterpret_cast<const device metal::vec<bfloat, 4>*>(p + sorted_row * h_dim + col4);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> addShared4(
        QS_CONST_REF(Bindings) b,
        uint64_t row,
        uint64_t h_dim,
        uint64_t col4,
        metal::vec<bfloat, 4> acc
    ) {
        if constexpr (WithShared) {
            const device bfloat* gl = reinterpret_cast<const device bfloat*>(b.qs__op_gate_logit);
            const device bfloat* st = reinterpret_cast<const device bfloat*>(b.qs__op_sigtab);
            const device bfloat* sd = reinterpret_cast<const device bfloat*>(b.qs__op_shared_down);
            const bfloat g = st[as_type<ushort>(gl[row])];
            const metal::vec<bfloat, 4> s4 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(sd + row * h_dim + col4);
            return metal::vec<bfloat, 4>(
                bfloat(acc[0] + bfloat(g * s4[0])),
                bfloat(acc[1] + bfloat(g * s4[1])),
                bfloat(acc[2] + bfloat(g * s4[2])),
                bfloat(acc[3] + bfloat(g * s4[3]))
            );
        } else {
            (void)b;
            (void)row;
            (void)h_dim;
            (void)col4;
            return acc;
        }
    }
#endif
};

struct NaxBf16MoeGatherReduceStore {
    typedef NaxBf16MoeGatherReduceStore Impl;
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE void store(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y_out[ctx.row_idx] = qs_f32_to_bf16(v);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeOut4(
        QS_CONST_REF(Bindings) b,
        uint64_t row,
        uint64_t h_dim,
        uint64_t col4,
        metal::vec<bfloat, 4> val
    ) {
        device bfloat* y = reinterpret_cast<device bfloat*>(b.qs__op_y_out);
        *reinterpret_cast<device metal::vec<bfloat, 4>*>(y + row * h_dim + col4) = val;
    }
#endif
};

struct NaxBf16MoeGatherReducePlainLoader {
    typedef NaxBf16MoeGatherReduceLoader<false> Impl;
    template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); }
};
struct NaxBf16MoeGatherReduceSharedLoader {
    typedef NaxBf16MoeGatherReduceLoader<true> Impl;
    template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); }
};

} // namespace qs_hooks

namespace qs_cores {

template <typename StoreT>
struct qs_nax_bf16_gather_reduce_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_nax_bf16_gather_reduce_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

struct NaxBf16MoeGatherReduceCore {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) params
        QS_METAL_MIN_TIDX_ATTRS
    ) {
        typedef typename Binding::in_t::Impl Loader;
        typedef typename qs_nax_bf16_gather_reduce_unwrap_store<typename Binding::store_t>::type::Impl Store;

        const uint64_t m_tokens = uint64_t(params.qs__op_m_tokens);
        const uint64_t h_dim = uint64_t(params.qs__op_h_dim);
        const uint32_t topk = params.qs__op_topk;
        const uint64_t h_vec4 = h_dim >> 2;
        const uint64_t p4 = uint64_t(QS_BLOCK_IDX_X()) * 256u + uint64_t(QS_THREAD_IDX_FLAT());
        if (p4 >= m_tokens * h_vec4) return;

        const uint64_t row = p4 / h_vec4;
        const uint64_t col4 = (p4 % h_vec4) << 2;
        const uint64_t base_at = row * uint64_t(topk);

        bfloat a0 = bfloat(0.0f);
        bfloat a1 = bfloat(0.0f);
        bfloat a2 = bfloat(0.0f);
        bfloat a3 = bfloat(0.0f);

        for (uint32_t e = 0u; e < topk; ++e) {
            const uint64_t at = base_at + uint64_t(e);
            const uint64_t sorted_row = uint64_t(Loader::loadInv(b, at));
            const bfloat sc = Loader::loadScore(b, at);
            const metal::vec<bfloat, 4> d4 = Loader::loadDown4(b, sorted_row, h_dim, col4);
            const bfloat p0 = bfloat(d4[0] * sc);
            const bfloat p1 = bfloat(d4[1] * sc);
            const bfloat p2 = bfloat(d4[2] * sc);
            const bfloat p3 = bfloat(d4[3] * sc);
            a0 = bfloat(a0 + p0);
            a1 = bfloat(a1 + p1);
            a2 = bfloat(a2 + p2);
            a3 = bfloat(a3 + p3);
        }

        const metal::vec<bfloat, 4> out4 = Loader::addShared4(b, row, h_dim, col4, metal::vec<bfloat, 4>(a0, a1, a2, a3));
        Store::storeOut4(b, row, h_dim, col4, out4);
    }
#endif
};

} // namespace qs_cores

#endif // QS_NAX_BF16_MOE_GATHER_REDUCE_CORE_QKH_HPP
