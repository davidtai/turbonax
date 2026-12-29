// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Deterministic MoE Gather-Reduce + Shared-Expert Tail Core
// (`NaxBf16MoeGatherReduceCore`) and stateless KGDAG hooks.
//
// Eliminates `DET_I32=2` atomic scatter, 290 MiB/layer zero-fills, `FinalizePlain`, and
// 3 unfused shared-expert tail ops (`sigmoid`, `mul`, `add`) in ONE vectorized launch:
//   - Each thread processes 8 contiguous hidden BF16 elements (`uint4`, 16-byte loads/stores),
//     halving `inv_order`, `scores`, `gate_logit`, and `sigtab` traffic per row.
//   - 2D grid `(ceilDiv(h_dim / 8, 128), m_tokens, 1)` eliminates 64-bit `udiv`/`urem` and
//     keeps `row = blockIdx.y` uniform across the entire threadgroup.
//   - Accumulates `total += bfloat(down_out[inv * H + col] * score)` in exact BF16 order
//     `e = 0 .. topk - 1` (0-ULP bit-identical to sequential BF16 top-k reduction).
//   - Optional `WithShared=true` epilogue adds `bfloat(sigtab[gate_logit[row]] * shared_down[row, col])`
//     in the exact BF16 rounding order of `sigmoid + mul + add`.
//
// Grid: `(ceilDiv(h_dim / 8, 128), m_tokens, 1)`, TG: `(128, 1, 1)`, SMEM: `0 B`.
// 0 LLVM AIR stack allocas.

#ifndef QS_NAX_BF16_MOE_GATHER_REDUCE_CORE_QKH_HPP
#define QS_NAX_BF16_MOE_GATHER_REDUCE_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

namespace qs_hooks {

template <bool WithShared, uint32_t TgThreads = 128u>
struct NaxBf16MoeGatherReduceLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR bool kWithShared = WithShared;
    QS_STATIC_CONSTEXPR uint32_t kTgThreads = TgThreads;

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
    static QS_DEVICE QS_FORCEINLINE const device uint4* downVec8Base(
        QS_CONST_REF(Bindings) b,
        uint32_t col_vec8
    ) {
        return reinterpret_cast<const device uint4*>(b.qs__op_down_out) + col_vec8;
    }

    static QS_DEVICE QS_FORCEINLINE uint4 loadDown8(
        const device uint4* down_base,
        uint32_t sorted_row,
        uint64_t h_vec8
    ) {
        return down_base[uint64_t(sorted_row) * h_vec8];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE bfloat loadGateVal(QS_CONST_REF(Bindings) b, uint32_t row) {
        if constexpr (WithShared) {
            const device bfloat* gl = reinterpret_cast<const device bfloat*>(b.qs__op_gate_logit);
            const device bfloat* st = reinterpret_cast<const device bfloat*>(b.qs__op_sigtab);
            return st[as_type<ushort>(gl[row])];
        } else {
            (void)b;
            (void)row;
            return bfloat(0.0f);
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 loadShared8(
        QS_CONST_REF(Bindings) b,
        uint32_t row,
        uint64_t h_vec8,
        uint32_t col_vec8
    ) {
        if constexpr (WithShared) {
            const device uint4* sd = reinterpret_cast<const device uint4*>(b.qs__op_shared_down);
            return sd[uint64_t(row) * h_vec8 + uint64_t(col_vec8)];
        } else {
            (void)b;
            (void)row;
            (void)h_vec8;
            (void)col_vec8;
            return uint4(0u);
        }
    }

    static QS_DEVICE QS_FORCEINLINE metal::vec<bfloat, 4> addSharedHalf(
        bfloat g,
        metal::vec<bfloat, 4> s4,
        metal::vec<bfloat, 4> acc
    ) {
        return metal::vec<bfloat, 4>(
            bfloat(acc[0] + bfloat(g * s4[0])),
            bfloat(acc[1] + bfloat(g * s4[1])),
            bfloat(acc[2] + bfloat(g * s4[2])),
            bfloat(acc[3] + bfloat(g * s4[3]))
        );
    }

    static QS_DEVICE QS_FORCEINLINE uint4 applyShared8(
        bfloat g,
        uint4 s_raw,
        metal::vec<bfloat, 4> lo,
        metal::vec<bfloat, 4> hi
    ) {
        if constexpr (WithShared) {
            const metal::vec<bfloat, 4> o_lo = addSharedHalf(g, as_type<metal::vec<bfloat, 4>>(s_raw.xy), lo);
            const metal::vec<bfloat, 4> o_hi = addSharedHalf(g, as_type<metal::vec<bfloat, 4>>(s_raw.zw), hi);
            return uint4(as_type<uint2>(o_lo), as_type<uint2>(o_hi));
        } else {
            (void)g;
            (void)s_raw;
            return uint4(as_type<uint2>(lo), as_type<uint2>(hi));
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
    static QS_DEVICE QS_FORCEINLINE void storeOut8(
        QS_CONST_REF(Bindings) b,
        uint32_t row,
        uint64_t h_vec8,
        uint32_t col_vec8,
        uint4 val
    ) {
        device uint4* y = reinterpret_cast<device uint4*>(b.qs__op_y_out);
        y[uint64_t(row) * h_vec8 + uint64_t(col_vec8)] = val;
    }
#endif
};

struct NaxBf16MoeGatherReducePlainLoader {
    typedef NaxBf16MoeGatherReduceLoader<false, 128u> Impl;
    template <typename C> static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(C) ctx) { return Impl::apply(ctx); }
};
struct NaxBf16MoeGatherReduceSharedLoader {
    typedef NaxBf16MoeGatherReduceLoader<true, 128u> Impl;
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
    static QS_DEVICE QS_FORCEINLINE void accum8(
        uint4 raw,
        bfloat sc,
        thread bfloat& a0, thread bfloat& a1, thread bfloat& a2, thread bfloat& a3,
        thread bfloat& a4, thread bfloat& a5, thread bfloat& a6, thread bfloat& a7
    ) {
        const metal::vec<bfloat, 4> lo = as_type<metal::vec<bfloat, 4>>(raw.xy);
        const metal::vec<bfloat, 4> hi = as_type<metal::vec<bfloat, 4>>(raw.zw);
        const bfloat p0 = bfloat(lo[0] * sc);
        const bfloat p1 = bfloat(lo[1] * sc);
        const bfloat p2 = bfloat(lo[2] * sc);
        const bfloat p3 = bfloat(lo[3] * sc);
        const bfloat p4 = bfloat(hi[0] * sc);
        const bfloat p5 = bfloat(hi[1] * sc);
        const bfloat p6 = bfloat(hi[2] * sc);
        const bfloat p7 = bfloat(hi[3] * sc);
        a0 = bfloat(a0 + p0);
        a1 = bfloat(a1 + p1);
        a2 = bfloat(a2 + p2);
        a3 = bfloat(a3 + p3);
        a4 = bfloat(a4 + p4);
        a5 = bfloat(a5 + p5);
        a6 = bfloat(a6 + p6);
        a7 = bfloat(a7 + p7);
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) params
        QS_METAL_MIN_TIDX_ATTRS
    ) {
        typedef typename Binding::in_t::Impl Loader;
        typedef typename qs_nax_bf16_gather_reduce_unwrap_store<typename Binding::store_t>::type::Impl Store;

        const uint32_t row = QS_BLOCK_IDX_Y();
        const uint32_t h_vec8 = params.qs__op_h_dim >> 3u;
        const uint32_t col_vec8 = QS_BLOCK_IDX_X() * Loader::kTgThreads + QS_THREAD_IDX_FLAT();
        if (row >= params.qs__op_m_tokens || col_vec8 >= h_vec8) return;

        const uint32_t topk = params.qs__op_topk;
        const uint64_t h_vec8_u64 = uint64_t(h_vec8);
        const uint64_t base_at = uint64_t(row) * uint64_t(topk);
        const device uint4* down_base = Loader::downVec8Base(b, col_vec8);

        bfloat a0 = bfloat(0.0f);
        bfloat a1 = bfloat(0.0f);
        bfloat a2 = bfloat(0.0f);
        bfloat a3 = bfloat(0.0f);
        bfloat a4 = bfloat(0.0f);
        bfloat a5 = bfloat(0.0f);
        bfloat a6 = bfloat(0.0f);
        bfloat a7 = bfloat(0.0f);

        bfloat g_val = bfloat(0.0f);
        uint4 s_raw = uint4(0u);

        if (topk == 8u) {
            const uint32_t r0 = Loader::loadInv(b, base_at + 0u);
            const uint32_t r1 = Loader::loadInv(b, base_at + 1u);
            const uint32_t r2 = Loader::loadInv(b, base_at + 2u);
            const uint32_t r3 = Loader::loadInv(b, base_at + 3u);
            const uint32_t r4 = Loader::loadInv(b, base_at + 4u);
            const uint32_t r5 = Loader::loadInv(b, base_at + 5u);
            const uint32_t r6 = Loader::loadInv(b, base_at + 6u);
            const uint32_t r7 = Loader::loadInv(b, base_at + 7u);
            const bfloat s0 = Loader::loadScore(b, base_at + 0u);
            const bfloat s1 = Loader::loadScore(b, base_at + 1u);
            const bfloat s2 = Loader::loadScore(b, base_at + 2u);
            const bfloat s3 = Loader::loadScore(b, base_at + 3u);
            const bfloat s4 = Loader::loadScore(b, base_at + 4u);
            const bfloat s5 = Loader::loadScore(b, base_at + 5u);
            const bfloat s6 = Loader::loadScore(b, base_at + 6u);
            const bfloat s7 = Loader::loadScore(b, base_at + 7u);

            uint4 cur = Loader::loadDown8(down_base, r0, h_vec8_u64);
            uint4 nxt = Loader::loadDown8(down_base, r1, h_vec8_u64);
            accum8(cur, s0, a0, a1, a2, a3, a4, a5, a6, a7);
            cur = Loader::loadDown8(down_base, r2, h_vec8_u64);
            accum8(nxt, s1, a0, a1, a2, a3, a4, a5, a6, a7);
            nxt = Loader::loadDown8(down_base, r3, h_vec8_u64);
            accum8(cur, s2, a0, a1, a2, a3, a4, a5, a6, a7);
            cur = Loader::loadDown8(down_base, r4, h_vec8_u64);
            accum8(nxt, s3, a0, a1, a2, a3, a4, a5, a6, a7);
            nxt = Loader::loadDown8(down_base, r5, h_vec8_u64);
            accum8(cur, s4, a0, a1, a2, a3, a4, a5, a6, a7);
            cur = Loader::loadDown8(down_base, r6, h_vec8_u64);
            accum8(nxt, s5, a0, a1, a2, a3, a4, a5, a6, a7);
            nxt = Loader::loadDown8(down_base, r7, h_vec8_u64);
            accum8(cur, s6, a0, a1, a2, a3, a4, a5, a6, a7);
            g_val = Loader::loadGateVal(b, row);
            s_raw = Loader::loadShared8(b, row, h_vec8_u64, col_vec8);
            accum8(nxt, s7, a0, a1, a2, a3, a4, a5, a6, a7);
        } else {
            for (uint32_t e = 0u; e < topk; ++e) {
                const uint64_t at = base_at + uint64_t(e);
                const uint32_t sorted_row = Loader::loadInv(b, at);
                const bfloat sc = Loader::loadScore(b, at);
                const uint4 raw = Loader::loadDown8(down_base, sorted_row, h_vec8_u64);
                accum8(raw, sc, a0, a1, a2, a3, a4, a5, a6, a7);
            }
            g_val = Loader::loadGateVal(b, row);
            s_raw = Loader::loadShared8(b, row, h_vec8_u64, col_vec8);
        }

        const uint4 out8 = Loader::applyShared8(
            g_val,
            s_raw,
            metal::vec<bfloat, 4>(a0, a1, a2, a3),
            metal::vec<bfloat, 4>(a4, a5, a6, a7)
        );
        Store::storeOut8(b, row, h_vec8_u64, col_vec8, out8);
    }
#endif
};

} // namespace qs_cores

#endif // QS_NAX_BF16_MOE_GATHER_REDUCE_CORE_QKH_HPP
