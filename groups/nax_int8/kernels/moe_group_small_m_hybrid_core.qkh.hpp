// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Small-M Hybrid MoE Expert-Grouping Core (`MoeGroupSmallMHybridCore`).
//
// Matches verbatim `src/hint4l/moe.metal` (`HINT4_MOE_MODE == 23`, `EMIT_INV = 1`, `EMIT_HOT = 1`,
// `E = TNX_SUPPORTED_EXPERTS` [256], `T_HOT = TNX_ROUTE_HYBRID_T_HOT` [4], `hint4l_moe_group_small_m_hybrid`):
//   - Single 256-thread TG (`(256, 1, 1)`), `total_pairs <= TNX_ROUTE_HYBRID_MAX_PAIRS` (8192)
//   - Exact 16,384 B SMEM union (hist 3,200 B aliased with 512-pair chunk bitmasks `masks[16][256]`)
//   - Deterministic bitonic sort descending by token count (ascending expert-ID tie-break)
//   - Exact 2-level SIMD prefix scan for active experts, pair offsets, hot experts (`c >= T_HOT`),
//     and 64-pair hot tiles (`((device uint4*)hot_tiles)[dst_t]`, 16B alignment enforced by host contract)
//   - Exact 512-pair chunked bitmask scatter emitting ascending-pair `sorted_pair` and `inv_pair`
//     (zero scatter atomics; OOB expert IDs `>= E` write `inv_pair[p] = 0u`)
//   - Zero stack allocas (`allocas = 0`), zero outlined helpers, `.mlx_safe`.
//
// Decomposed KGDAG slots (zero direct buffer accesses in core):
//   1. `Binding::in_t`    (`RouteIndsU32Loader`): loads `inds[p]`
//   2. `Binding::store_t` (`RouteHybridStore`): writes `active_exp`, `exp_off`, `num_active`,
//                         `sorted_pair`, `inv_pair`, `hot_tiles`, `hot_meta`

#ifndef QS_MOE_GROUP_SMALL_M_HYBRID_CORE_QKH_HPP
#define QS_MOE_GROUP_SMALL_M_HYBRID_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_atomic>
#endif

#ifndef TNX_SUPPORTED_EXPERTS
#error "TNX_SUPPORTED_EXPERTS must be defined by turbonax-fusion-gen from graphs.SUPPORTED_EXPERTS"
#endif
#ifndef TNX_ROUTE_HYBRID_MAX_PAIRS
#error "TNX_ROUTE_HYBRID_MAX_PAIRS must be defined by turbonax-fusion-gen from graphs.ROUTE_HYBRID_MAX_PAIRS"
#endif
#ifndef TNX_ROUTE_HYBRID_T_HOT
#error "TNX_ROUTE_HYBRID_T_HOT must be defined by turbonax-fusion-gen from graphs.ROUTE_HYBRID_T_HOT"
#endif
#ifndef TNX_ROUTE_HYBRID_SMEM_BYTES
#error "TNX_ROUTE_HYBRID_SMEM_BYTES must be defined by turbonax-fusion-gen from graphs.ROUTE_HYBRID_SMEM_BYTES"
#endif

static_assert(TNX_SUPPORTED_EXPERTS >= 1 && TNX_SUPPORTED_EXPERTS <= 256, "invalid small_m_hybrid E");
static_assert(TNX_ROUTE_HYBRID_T_HOT >= 1 && TNX_ROUTE_HYBRID_T_HOT <= 64, "invalid T_HOT");
static_assert(TNX_ROUTE_HYBRID_MAX_PAIRS >= 1 && TNX_ROUTE_HYBRID_MAX_PAIRS <= 8192, "invalid ROUTE_HYBRID_MAX_PAIRS");
static_assert(TNX_ROUTE_HYBRID_SMEM_BYTES == 16384u, "HINT4_MOE_MODE 23 SMEM must be 16384 B");

namespace qs_hooks {

struct RouteIndsU32Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR qs_u32 kExperts = TNX_SUPPORTED_EXPERTS;
    QS_STATIC_CONSTEXPR qs_u32 kMaxPairs = TNX_ROUTE_HYBRID_MAX_PAIRS;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_inds[(size_t)ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint load_ind(QS_CONST_REF(Bindings) b, uint p) {
        return b.qs__op_inds[p];
    }
#endif
};

struct RouteHybridStore {
    QS_STATIC_CONSTEXPR qs_u32 kTHot = TNX_ROUTE_HYBRID_T_HOT;
    QS_STATIC_CONSTEXPR qs_u32 kMaxPairs = TNX_ROUTE_HYBRID_MAX_PAIRS;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(qs_u32 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_sorted_pair[(size_t)ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void emit_active(
        QS_CONST_REF(Bindings) b,
        uint u_idx,
        uint ex_id,
        uint p_base
    ) {
        b.qs__op_active_exp[u_idx] = ex_id;
        b.qs__op_exp_off[u_idx] = p_base;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void emit_hot_tile(
        QS_CONST_REF(Bindings) b,
        uint dst_t,
        uint ex_id,
        uint p_t,
        uint cnt_t
    ) {
        reinterpret_cast<device uint4*>(b.qs__op_hot_tiles)[dst_t] = uint4(ex_id, p_t, cnt_t, 0u);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void emit_totals(
        QS_CONST_REF(Bindings) b,
        uint tot_u,
        uint max_u,
        uint tot_p,
        uint tot_hot,
        uint tot_htiles
    ) {
        b.qs__op_num_active[0] = tot_u;
        b.qs__op_exp_off[metal::min(tot_u, max_u)] = tot_p;
        b.qs__op_hot_meta[0] = tot_hot;
        b.qs__op_hot_meta[1] = tot_htiles;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void emit_inv_zero(QS_CONST_REF(Bindings) b, uint p) {
        b.qs__op_inv_pair[p] = 0u;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void emit_pair_and_inv(QS_CONST_REF(Bindings) b, uint wp, uint p) {
        b.qs__op_inv_pair[p] = wp;
        b.qs__op_sorted_pair[wp] = p;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

struct MoeGroupSmallMHybridCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return (qs_u32)TNX_ROUTE_HYBRID_SMEM_BYTES;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem_raw
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        constexpr uint E = Loader::kExperts;
        constexpr uint T_HOT = Store::kTHot;
        constexpr uint MAX_PAIRS = Store::kMaxPairs;
        const uint total_pairs = p.qs__op_total_pairs;
        if (total_pairs == 0u || total_pairs > MAX_PAIRS) return;
        const uint max_u = metal::min(E, total_pairs);

        const uint sg = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = sg * 32u + lane;

        union HybridSmem {
            struct {
                metal::atomic_uint cnt[256];     // 1,024 B
                uint sort_cnt[256];              // 1,024 B
                uint sort_ex[256];               // 1,024 B
                uint w_act[8];                   //    32 B
                uint w_cnt[8];                   //    32 B
                uint w_hot[8];                   //    32 B
                uint w_htile[8];                 //    32 B
            } hist;                              // 3,200 B
            metal::atomic_uint masks[16][256];   // 16,384 B (512 pairs/chunk)
        };
        static_assert(sizeof(HybridSmem) == 16384u, "HINT4_MOE_MODE 23 SMEM must be 16384 B");

        threadgroup HybridSmem& smem = *reinterpret_cast<threadgroup HybridSmem*>(smem_raw);

        metal::atomic_store_explicit(&smem.hist.cnt[tid], 0u, metal::memory_order_relaxed);
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (uint pi = tid; pi < total_pairs; pi += 256u) {
            const uint ex = Loader::load_ind(b, pi);
            if (ex < E) {
                metal::atomic_fetch_add_explicit(&smem.hist.cnt[ex], 1u, metal::memory_order_relaxed);
            } else {
                Store::emit_inv_zero(b, pi);
            }
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        uint c = (tid < E) ? metal::atomic_load_explicit(&smem.hist.cnt[tid], metal::memory_order_relaxed) : 0u;
        uint ex_id = tid;
        smem.hist.sort_cnt[tid] = c;
        smem.hist.sort_ex[tid] = ex_id;
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (uint k_step = 2u; k_step <= 256u; k_step <<= 1) {
            for (uint j_step = k_step >> 1; j_step > 0u; j_step >>= 1) {
                const uint ixj = tid ^ j_step;
                if (ixj > tid) {
                    const uint ca = smem.hist.sort_cnt[tid];
                    const uint ea = smem.hist.sort_ex[tid];
                    const uint cb = smem.hist.sort_cnt[ixj];
                    const uint eb = smem.hist.sort_ex[ixj];
                    const bool asc = ((tid & k_step) == 0u);
                    const bool a_before_b = (ca > cb) || (ca == cb && ea < eb);
                    const bool swap_it = asc ? !a_before_b : a_before_b;
                    if (swap_it) {
                        smem.hist.sort_cnt[tid] = cb;
                        smem.hist.sort_ex[tid] = eb;
                        smem.hist.sort_cnt[ixj] = ca;
                        smem.hist.sort_ex[ixj] = ea;
                    }
                }
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            }
        }
        c = smem.hist.sort_cnt[tid];
        ex_id = smem.hist.sort_ex[tid];

        const uint is_a = (c > 0u) ? 1u : 0u;
        const uint pu = metal::simd_prefix_exclusive_sum(is_a);
        const uint pp = metal::simd_prefix_exclusive_sum(c);
        const uint is_hot = (c >= T_HOT) ? 1u : 0u;
        const uint n_htiles = (is_hot != 0u) ? ((c + 63u) >> 6) : 0u;
        const uint ph = metal::simd_prefix_exclusive_sum(is_hot);
        const uint pht = metal::simd_prefix_exclusive_sum(n_htiles);
        if (lane == 31u) {
            smem.hist.w_act[sg] = pu + is_a;
            smem.hist.w_cnt[sg] = pp + c;
            smem.hist.w_hot[sg] = ph + is_hot;
            smem.hist.w_htile[sg] = pht + n_htiles;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        uint u_off = 0u;
        uint p_off = 0u;
        uint h_off = 0u;
        uint ht_off = 0u;
        for (uint s_idx = 0u; s_idx < sg; ++s_idx) {
            u_off += smem.hist.w_act[s_idx];
            p_off += smem.hist.w_cnt[s_idx];
            h_off += smem.hist.w_hot[s_idx];
            ht_off += smem.hist.w_htile[s_idx];
        }
        const uint u_idx = u_off + pu;
        const uint p_base = p_off + pp;
        if (is_a != 0u && u_idx < max_u) {
            Store::emit_active(b, u_idx, ex_id, p_base);
        }
        const uint h_idx = h_off + ph;
        const uint ht_base = ht_off + pht;
        const uint max_ht = metal::max(1u, metal::min(E, total_pairs / T_HOT) + (total_pairs >> 6));
        if (is_hot != 0u) {
            for (uint t = 0u; t < n_htiles; ++t) {
                const uint dst_t = ht_base + t;
                if (dst_t < max_ht) {
                    const uint p_t = p_base + t * 64u;
                    const uint cnt_t = metal::min(64u, c - t * 64u);
                    Store::emit_hot_tile(b, dst_t, ex_id, p_t, cnt_t);
                }
            }
        }
        if (tid == 255u) {
            Store::emit_totals(b, u_idx + is_a, max_u, p_base + c, h_idx + is_hot, ht_base + n_htiles);
        }
        // Barrier before repurposing union smem from hist -> masks.
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        uint wp = p_base;
        for (uint chunk_base = 0u; chunk_base < total_pairs; chunk_base += 512u) {
            if (chunk_base > 0u) metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            const uint chunk_len = metal::min(512u, total_pairs - chunk_base);
            const uint groups = (chunk_len + 31u) >> 5;
            for (uint j = 0u; j < groups; ++j) {
                metal::atomic_store_explicit(&smem.masks[j][tid], 0u, metal::memory_order_relaxed);
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (uint off = tid; off < chunk_len; off += 256u) {
                const uint ex = Loader::load_ind(b, chunk_base + off);
                if (ex < E) {
                    metal::atomic_fetch_or_explicit(&smem.masks[off >> 5][ex], 1u << (off & 31u), metal::memory_order_relaxed);
                }
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            if (is_a != 0u) {
                for (uint j = 0u; j < groups; ++j) {
                    uint m_bits = metal::atomic_load_explicit(&smem.masks[j][ex_id], metal::memory_order_relaxed);
                    while (m_bits != 0u) {
                        const uint bit = metal::ctz(m_bits);
                        const uint pi = chunk_base + ((j << 5) | bit);
                        Store::emit_pair_and_inv(b, wp++, pi);
                        m_bits &= (m_bits - 1u);
                    }
                }
            }
        }
#else
        (void)b;
        (void)p;
        (void)smem_raw;
#endif
    }
};

} // namespace qs_cores

#endif // QS_MOE_GROUP_SMALL_M_HYBRID_CORE_QKH_HPP
