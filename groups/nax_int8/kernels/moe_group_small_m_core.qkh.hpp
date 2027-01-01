// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Small-M MoE Expert-Grouping Core (`MoeGroupSmallMCore`) and hooks.
//
// Matches verbatim `src/w8a8/hint8_moe_fused.metal` (`FUSED_MOE_MODE == 11`, `SORT_DESC = 1`,
// `EMIT_INV = 0`, `hint8_moe_group_small_m_desc`) bit-for-bit (0-ULP):
//   - Single 256-thread TG (`(256, 1, 1)`), `TNX_ROUTE_SMALL_M_MAX_PAIRS` (1024) pair capacity,
//     `E = TNX_SUPPORTED_EXPERTS` (256)
//   - Exact counting histogram in `threadgroup atomic_uint cnt[E]` + `s_inds[MAX_PAIRS]` cache
//   - Swappable ordering policy hook (`DescCountSortPolicyHook` via `.in.epilogue` `QsChain`):
//     exact bitonic descending count sort (`oc > c || (oc == c && oe < ex_id)`)
//   - Exact 2-level SIMD prefix scan (`w_act[8]`, `w_cnt[8]`)
//   - Exact deterministic ascending-pair `sorted_pair` emission (zero scatter atomics!)
//   - Zero stack allocas (`allocas = 0`), zero outlined helpers, `.mlx_safe`.
//
// Decomposed 3-stage KGDAG slots (zero direct buffer accesses in core):
//   1. `Binding::in_t` mid      (`RouteIndsU32Loader`): loads `inds[p]`
//   2. `Binding::in_t` epilogue (`DescCountSortPolicyHook`): swappable ordering policy (`SORT_DESC`)
//   3. `Binding::store_t`       (`RouteGroupedStore`): emits `active_exp`, `exp_off`, `num_active`, `sorted_pair`
//
// Requires `qs_kernel.h` and `#include <metal_atomic>` to be prepended at build time.

#ifndef QS_MOE_GROUP_SMALL_M_CORE_QKH_HPP
#define QS_MOE_GROUP_SMALL_M_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_atomic>
#endif

#ifndef TNX_SUPPORTED_EXPERTS
#error "TNX_SUPPORTED_EXPERTS must be defined by turbonax-fusion-gen from graphs.SUPPORTED_EXPERTS"
#endif
#ifndef TNX_ROUTE_SMALL_M_MAX_PAIRS
#error "TNX_ROUTE_SMALL_M_MAX_PAIRS must be defined by turbonax-fusion-gen from graphs.ROUTE_SMALL_M_MAX_PAIRS"
#endif

static_assert(TNX_SUPPORTED_EXPERTS == 256, "MoeGroupSmallMCore requires E == 256 == TG threads");
static_assert(TNX_ROUTE_SMALL_M_MAX_PAIRS >= 1 && TNX_ROUTE_SMALL_M_MAX_PAIRS <= 4096, "TNX_ROUTE_SMALL_M_MAX_PAIRS out of range");

namespace qs_hooks {

struct RouteIndsU32Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR qs_u32 kExperts = TNX_SUPPORTED_EXPERTS;
    QS_STATIC_CONSTEXPR qs_u32 kMaxPairs = TNX_ROUTE_SMALL_M_MAX_PAIRS;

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

/// Swappable ordering policy hook (`.in.epilogue` via `QsChain`) sorting active experts by
/// descending pair count with ascending expert-ID tie-break (`oc > c || (oc == c && oe < ex)`).
struct DescCountSortPolicyHook {
    QS_STATIC_CONSTEXPR bool SORT_DESC = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(qs_u32 v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE void sort_experts(
        uint tid,
        thread uint& cnt,
        thread uint& ex,
        threadgroup uint* s_cnt,
        threadgroup uint* s_ex
    ) {
        for (uint k = 2u; k <= (uint)TNX_SUPPORTED_EXPERTS; k <<= 1) {
            for (uint j = k >> 1; j >= 32u; j >>= 1) {
                if (tid < (uint)TNX_SUPPORTED_EXPERTS) {
                    s_cnt[tid] = cnt;
                    s_ex[tid] = ex;
                }
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                if (tid < (uint)TNX_SUPPORTED_EXPERTS) {
                    const uint ixj = tid ^ j;
                    const uint oc = s_cnt[ixj];
                    const uint oe = s_ex[ixj];
                    const bool wb = ((tid & k) == 0u) != (tid > ixj);
                    const bool ob = (oc > cnt) || (oc == cnt && oe < ex);
                    if (wb == ob) {
                        cnt = oc;
                        ex = oe;
                    }
                }
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            }
            if (tid < (uint)TNX_SUPPORTED_EXPERTS) {
                for (uint j = (k >> 1) < 16u ? (k >> 1) : 16u; j >= 1u; j >>= 1) {
                    const uint oc = metal::simd_shuffle_xor(cnt, ushort(j));
                    const uint oe = metal::simd_shuffle_xor(ex, ushort(j));
                    const uint ixj = tid ^ j;
                    const bool wb = ((tid & k) == 0u) != (tid > ixj);
                    const bool ob = (oc > cnt) || (oc == cnt && oe < ex);
                    if (wb == ob) {
                        cnt = oc;
                        ex = oe;
                    }
                }
            }
        }
    }
#endif
};

struct RouteGroupedStore {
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
    static QS_DEVICE QS_FORCEINLINE void emit_totals(
        QS_CONST_REF(Bindings) b,
        uint tot_u,
        uint max_u,
        uint tot_p
    ) {
        b.qs__op_num_active[0] = tot_u;
        b.qs__op_exp_off[(tot_u < max_u) ? tot_u : max_u] = tot_p;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void emit_pair(
        QS_CONST_REF(Bindings) b,
        uint wp,
        uint p
    ) {
        b.qs__op_sorted_pair[wp] = p;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename T>
struct qs_gsm_unwrap_in {
    typedef T loader_t;
    typedef ::qs_hooks::DescCountSortPolicyHook policy_t;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_gsm_unwrap_in<::QsChain<Pro, Mid, Epi>> {
    typedef Mid loader_t;
    typedef Epi policy_t;
};

struct MoeGroupSmallMCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        // cnt[E] + w_act[8] + w_cnt[8] + sort_cnt[E] + sort_ex[E] + s_inds[MAX_PAIRS] (all uint32 = 4 B)
        return ((qs_u32)TNX_SUPPORTED_EXPERTS * 3u + 16u + (qs_u32)TNX_ROUTE_SMALL_M_MAX_PAIRS) * 4u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename qs_gsm_unwrap_in<typename Binding::in_t>::loader_t Loader;
        typedef typename qs_gsm_unwrap_in<typename Binding::in_t>::policy_t Policy;
        typedef typename Binding::store_t Store;

        constexpr uint E = Loader::kExperts;
        constexpr uint MAX_PAIRS = Loader::kMaxPairs;
        const uint total_pairs = p.qs__op_total_pairs;
        if (total_pairs == 0u || total_pairs > MAX_PAIRS) return;
        const uint max_u = (E < total_pairs) ? E : total_pairs;

        const uint sg = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = sg * 32u + lane;

        threadgroup metal::atomic_uint* cnt = reinterpret_cast<threadgroup metal::atomic_uint*>(smem);
        threadgroup uint* ubase = reinterpret_cast<threadgroup uint*>(smem + E * 4u);
        threadgroup uint* w_act = ubase;
        threadgroup uint* w_cnt = ubase + 8u;
        threadgroup uint* sort_cnt = ubase + 16u;
        threadgroup uint* sort_ex = ubase + 16u + E;
        threadgroup uint* s_inds = ubase + 16u + 2u * E;

        metal::atomic_store_explicit(&cnt[tid], 0u, metal::memory_order_relaxed);
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (uint pi = tid; pi < total_pairs; pi += 256u) {
            const uint ex = Loader::load_ind(b, pi);
            static_assert(Policy::SORT_DESC, "MoeGroupSmallMCore requires SORT_DESC=true (unsorted scatter not implemented)");
        if constexpr (Policy::SORT_DESC) {
                if (pi < MAX_PAIRS) s_inds[pi] = ex;
            }
            if (ex < E) {
                metal::atomic_fetch_add_explicit(&cnt[ex], 1u, metal::memory_order_relaxed);
            }
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        uint c = metal::atomic_load_explicit(&cnt[tid], metal::memory_order_relaxed);
        uint ex_id = tid;
        static_assert(Policy::SORT_DESC, "MoeGroupSmallMCore requires SORT_DESC=true (unsorted scatter not implemented)");
        if constexpr (Policy::SORT_DESC) {
            Policy::sort_experts(tid, c, ex_id, sort_cnt, sort_ex);
        }

        const uint is_a = (c > 0u) ? 1u : 0u;
        const uint pu = metal::simd_prefix_exclusive_sum(is_a);
        const uint pp = metal::simd_prefix_exclusive_sum(c);
        if (lane == 31u) {
            w_act[sg] = pu + is_a;
            w_cnt[sg] = pp + c;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint wa = (lane < 8u) ? w_act[lane] : 0u;
            const uint wc = (lane < 8u) ? w_cnt[lane] : 0u;
            const uint pa = metal::simd_prefix_exclusive_sum(wa);
            const uint pc = metal::simd_prefix_exclusive_sum(wc);
            if (lane < 8u) {
                w_act[lane] = pa;
                w_cnt[lane] = pc;
            }
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const uint u_idx = pu + w_act[sg];
        const uint p_base = pp + w_cnt[sg];
        if (is_a != 0u) {
            if (u_idx < max_u) {
                Store::emit_active(b, u_idx, ex_id, p_base);
            }
        }
        if (tid == 255u) {
            const uint tot_u = u_idx + is_a;
            const uint tot_p = p_base + c;
            Store::emit_totals(b, tot_u, max_u, tot_p);
        }
        static_assert(Policy::SORT_DESC, "MoeGroupSmallMCore requires SORT_DESC=true (unsorted scatter not implemented)");
        if constexpr (Policy::SORT_DESC) {
            if (is_a != 0u && total_pairs <= MAX_PAIRS) {
                uint wp = p_base;
                for (uint pi = 0u; pi < total_pairs; ++pi) {
                    if (s_inds[pi] == ex_id) {
                        Store::emit_pair(b, wp++, pi);
                    }
                }
            }
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_MOE_GROUP_SMALL_M_CORE_QKH_HPP
