
// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 MoE Prefill Route-Pack & Compact Tile-Scan Cores
// (`NaxBf16MoePrefillRouteHistCore`, `NaxBf16MoePrefillRouteScanTilesCore`,
// `NaxBf16MoePrefillRouteScatterCore`) and stateless KGDAG hooks.
//
// Deterministic 3-launch GPU counting sort + active-tile builder (BM=64, 1 <= E <= 256, any TA >= 1):
//   1. `HistCore`:      per-256-assignment histogram `counts[nb, E]` (TG=256, SMEM=1024 B)
//   2. `ScanTilesCore`: exclusive prefix sums `offsets[nb, E]` + compact active tile list
//                       `tiles[tile_count]` (`uint4(row_start, expert, tile_rows, 0)`) + `tile_count[1]`
//                       in ONE 256-thread TG (SMEM=2048 B)
//   3. `ScatterCore`:   deterministic in-block rank scatter -> `row_map[pos] = i / topk` and
//                       `inv_order[i] = pos` (TG=256, SMEM=1024 B) — zero token-row copy!
//
// All thread-local intermediates live in scalar SSA registers (0 LLVM AIR stack allocas).

#ifndef QS_NAX_BF16_MOE_PREFILL_ROUTE_CORE_QKH_HPP
#define QS_NAX_BF16_MOE_PREFILL_ROUTE_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_atomic>
#endif

namespace qs_hooks {

struct NaxBf16MoeRouteHistLoader {
    typedef NaxBf16MoeRouteHistLoader Impl;
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_r_inds[ctx.row_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint32_t loadInd(QS_CONST_REF(Bindings) b, uint i) {
        return reinterpret_cast<const device uint32_t*>(b.qs__op_r_inds)[i];
    }
#endif
};

struct NaxBf16MoeRouteHistStore {
    typedef NaxBf16MoeRouteHistStore Impl;
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE void store(qs_u32 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_counts[ctx.row_idx] = v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeCount(QS_CONST_REF(Bindings) b, uint idx, uint32_t v) {
        reinterpret_cast<device uint32_t*>(b.qs__op_counts)[idx] = v;
    }
#endif
};

struct NaxBf16MoeRouteScanTilesLoader {
    typedef NaxBf16MoeRouteScanTilesLoader Impl;
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_counts[ctx.row_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint32_t loadCount(QS_CONST_REF(Bindings) b, uint idx) {
        return reinterpret_cast<const device uint32_t*>(b.qs__op_counts)[idx];
    }
#endif
};

struct NaxBf16MoeRouteScanTilesStore {
    typedef NaxBf16MoeRouteScanTilesStore Impl;
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE void store(qs_u32 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_offsets[ctx.row_idx] = v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeOffset(QS_CONST_REF(Bindings) b, uint idx, uint32_t v) {
        reinterpret_cast<device uint32_t*>(b.qs__op_offsets)[idx] = v;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeTile(
        QS_CONST_REF(Bindings) b,
        uint tile_idx,
        uint32_t row_start,
        uint32_t expert,
        uint32_t tile_rows
    ) {
        device uint4* dst = reinterpret_cast<device uint4*>(b.qs__op_tiles);
        dst[tile_idx] = uint4(row_start, expert, tile_rows, 0u);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storeTileCount(QS_CONST_REF(Bindings) b, uint32_t total) {
        reinterpret_cast<device uint32_t*>(b.qs__op_tile_count)[0] = total;
    }
#endif
};

struct NaxBf16MoeRouteScatterLoader {
    typedef NaxBf16MoeRouteScatterLoader Impl;
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_r_inds[ctx.row_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint32_t loadInd(QS_CONST_REF(Bindings) b, uint i) {
        return reinterpret_cast<const device uint32_t*>(b.qs__op_r_inds)[i];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint32_t loadOffset(QS_CONST_REF(Bindings) b, uint idx) {
        return reinterpret_cast<const device uint32_t*>(b.qs__op_offsets)[idx];
    }
#endif
};

struct NaxBf16MoeRouteScatterStore {
    typedef NaxBf16MoeRouteScatterStore Impl;
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE void store(qs_u32 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_row_map[ctx.row_idx] = v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void storePair(
        QS_CONST_REF(Bindings) b,
        uint src_idx,
        uint32_t pos,
        uint32_t tok_id
    ) {
        reinterpret_cast<device uint32_t*>(b.qs__op_inv_order)[src_idx] = pos;
        reinterpret_cast<device uint32_t*>(b.qs__op_row_map)[pos] = tok_id;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename StoreT>
struct qs_nax_bf16_route_unwrap_store {
    typedef StoreT type;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_nax_bf16_route_unwrap_store<::QsChain<Pro, Mid, Epi>> {
    typedef Epi type;
};

struct NaxBf16MoePrefillRouteHistCore {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) params,
        QS_SHARED_PTR(qs_atomic_u32) hist
        QS_METAL_MIN_TIDX_ATTRS
    ) {
        typedef typename Binding::in_t::Impl Loader;
        typedef typename qs_nax_bf16_route_unwrap_store<typename Binding::store_t>::type::Impl Store;

        const uint lane = QS_THREAD_IDX_FLAT();
        const uint block = QS_BLOCK_IDX_X();
        const uint ta = params.qs__op_ta;
        const uint E = params.qs__op_num_experts;

        if (lane < E) {
            metal::atomic_store_explicit(&hist[lane], 0u, metal::memory_order_relaxed);
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const uint i = block * 256u + lane;
        if (i < ta) {
            const uint32_t e = Loader::loadInd(b, i);
            if (e < E) {
                metal::atomic_fetch_add_explicit(&hist[e], 1u, metal::memory_order_relaxed);
            }
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (lane < E) {
            const uint32_t c = metal::atomic_load_explicit(&hist[lane], metal::memory_order_relaxed);
            Store::storeCount(b, block * E + lane, c);
        }
    }
#endif
};

struct NaxBf16MoePrefillRouteScanTilesCore {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) params,
        QS_SHARED_PTR(qs_u32) totals,
        QS_SHARED_PTR(qs_u32) ntiles
        QS_METAL_MIN_TIDX_ATTRS
    ) {
        typedef typename Binding::in_t::Impl Loader;
        typedef typename qs_nax_bf16_route_unwrap_store<typename Binding::store_t>::type::Impl Store;

        const uint lane = QS_THREAD_IDX_FLAT();
        const uint nb = params.qs__op_num_blocks;
        const uint E = params.qs__op_num_experts;

        uint32_t my_total = 0u;
        if (lane < E) {
            for (uint blk = 0u; blk < nb; ++blk) {
                my_total += Loader::loadCount(b, blk * E + lane);
            }
            totals[lane] = my_total;
            ntiles[lane] = (my_total + 63u) >> 6u;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (lane < E) {
            uint32_t row_base = 0u;
            uint32_t tile_base = 0u;
            for (uint j = 0u; j < lane; ++j) {
                row_base += totals[j];
                tile_base += ntiles[j];
            }
            uint32_t run = row_base;
            for (uint blk = 0u; blk < nb; ++blk) {
                const uint idx = blk * E + lane;
                Store::storeOffset(b, idx, run);
                run += Loader::loadCount(b, idx);
            }
            const uint32_t nt = ntiles[lane];
            for (uint32_t t = 0u; t < nt; ++t) {
                const uint32_t off = t * 64u;
                const uint32_t rem = my_total - off;
                const uint32_t tr = rem < 64u ? rem : 64u;
                Store::storeTile(b, tile_base + t, row_base + off, lane, tr);
            }
        }
        if (lane == 0u) {
            uint32_t total_tiles = 0u;
            for (uint j = 0u; j < E; ++j) {
                total_tiles += ntiles[j];
            }
            Store::storeTileCount(b, total_tiles);
        }
    }
#endif
};

struct NaxBf16MoePrefillRouteScatterCore {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) params,
        QS_SHARED_PTR(qs_u32) keys
        QS_METAL_MIN_TIDX_ATTRS
    ) {
        typedef typename Binding::in_t::Impl Loader;
        typedef typename qs_nax_bf16_route_unwrap_store<typename Binding::store_t>::type::Impl Store;

        const uint lane = QS_THREAD_IDX_FLAT();
        const uint block = QS_BLOCK_IDX_X();
        const uint ta = params.qs__op_ta;
        const uint E = params.qs__op_num_experts;
        const uint topk = params.qs__op_topk;

        const uint i = block * 256u + lane;
        const bool live = i < ta;
        const uint32_t key = live ? Loader::loadInd(b, i) : 0xffffffffu;
        keys[lane] = key;
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (!live || key >= E) return;
        uint32_t rank = 0u;
        for (uint j = 0u; j < lane; ++j) {
            rank += uint32_t(keys[j] == key);
        }
        const uint32_t pos = Loader::loadOffset(b, block * E + key) + rank;
        Store::storePair(b, i, pos, i / topk);
    }
#endif
};

} // namespace qs_cores

#endif // QS_NAX_BF16_MOE_PREFILL_ROUTE_CORE_QKH_HPP


// SPDX-License-Identifier: Apache-2.0
// AUTO-GENERATED by quickgroup-fusion from Zig comptime KernelNode graph `nax_bf16_moe_prefill_route_scatter` (backend=metal).
// MathOrder selector: .fast_lossless (no precision or bit-exact claim).

namespace qs_hooks {
struct NaxBf16MoeRouteScatterLoader;
#ifndef QS_NODE_CTX__NaxBf16MoeRouteScatterLoader__DEFINED
#define QS_NODE_CTX__NaxBf16MoeRouteScatterLoader__DEFINED
struct NaxBf16MoeRouteScatterLoader__Ctx {
    qs_u32 row_idx;
    qs_u32 col_idx;
    QS_GLOBAL_CONST_PTR(qs_u32) qs__op_r_inds;
    QS_GLOBAL_CONST_PTR(qs_u32) qs__op_offsets;
};
#endif
} // namespace qs_hooks
namespace qs_hooks {
struct NaxBf16MoeRouteScatterStore;
#ifndef QS_NODE_CTX__NaxBf16MoeRouteScatterStore__DEFINED
#define QS_NODE_CTX__NaxBf16MoeRouteScatterStore__DEFINED
struct NaxBf16MoeRouteScatterStore__Ctx {
    qs_u32 row_idx;
    qs_u32 col_idx;
    QS_GLOBAL_PTR(qs_u32) qs__op_inv_order;
    QS_GLOBAL_PTR(qs_u32) qs__op_row_map;
};
#endif
} // namespace qs_hooks

namespace qs_gen__nax_bf16_moe_prefill_route_scatter__metal {

struct Params {
    qs_u32 qs__op_ta;
    qs_u32 qs__op_num_experts;
    qs_u32 qs__op_topk;
};
QS_STATIC_ASSERT(sizeof(Params) == 12u, "Params size mismatch vs Zig HostParams");
QS_STATIC_ASSERT(alignof(Params) == 4u, "Params align mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_ta) == 0u, "Params.ta offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_num_experts) == 4u, "Params.num_experts offset mismatch vs Zig HostParams");
QS_STATIC_ASSERT(QS_OFFSETOF(Params, qs__op_topk) == 8u, "Params.topk offset mismatch vs Zig HostParams");

struct BindingSlots {
    QS_STATIC_CONSTEXPR qs_u32 slot__r_inds = 0u;
    QS_STATIC_CONSTEXPR qs_u32 slot__offsets = 1u;
    QS_STATIC_CONSTEXPR qs_u32 slot__inv_order = 2u;
    QS_STATIC_CONSTEXPR qs_u32 slot__row_map = 3u;
    QS_STATIC_CONSTEXPR qs_u32 slot_params = 4u;
    QS_STATIC_CONSTEXPR qs_u32 buffer_count = 4u;
};

struct Bindings {
    QS_GLOBAL_CONST_PTR(qs_u32) qs__op_r_inds;
    QS_GLOBAL_CONST_PTR(qs_u32) qs__op_offsets;
    QS_GLOBAL_PTR(qs_u32) qs__op_inv_order;
    QS_GLOBAL_PTR(qs_u32) qs__op_row_map;
};

struct Coord {
    qs_u32 row_idx;
    qs_u32 col_idx;
    qs_u32 k_idx;
    qs_u32 batch_idx;
    qs_u32 group_idx;
    qs_u32 lane_idx;
    qs_u32 warp_idx;
    qs_u32 row_len;
    qs_u32 head_idx;
};

#ifdef QS_HOST_ABI_CHECK
// Node: nax_bf16_moe_route_scatter_loader (granularity=.row_segment)
template <typename Qs__HookT>
struct NaxBf16MoeRouteScatterLoader__CheckSig {
    typedef qs_u32 (*qs__expected_fn_t)(const ::qs_hooks::NaxBf16MoeRouteScatterLoader__Ctx&);
    template <typename Qs__H>
    static char qs__match_apply(decltype(static_cast<qs__expected_fn_t>(&Qs__H::apply))*);
    template <typename Qs__H>
    static int qs__match_apply(...);
    QS_STATIC_CONSTEXPR bool qs__sig_ok = (sizeof(qs__match_apply<Qs__HookT>(0)) == sizeof(char));
    struct Qs__ApplyFallback { int apply; };
    template <typename Qs__H> struct Qs__ApplyProbe : Qs__H, Qs__ApplyFallback {};
    template <typename Qs__H>
    static char qs__no_apply_member(decltype(&Qs__ApplyProbe<Qs__H>::apply)*);
    template <typename Qs__H>
    static int qs__no_apply_member(...);
    QS_STATIC_CONSTEXPR bool qs__has_apply = (sizeof(qs__no_apply_member<Qs__HookT>(0)) != sizeof(char));
    QS_STATIC_CONSTEXPR bool qs__complete = (sizeof(Qs__HookT) > 0u);
    QS_STATIC_ASSERT(qs__complete, "nax_bf16_moe_route_scatter_loader: non-element HookT must be a complete type");
    QS_STATIC_ASSERT(!qs__has_apply || qs__sig_ok, "nax_bf16_moe_route_scatter_loader: non-element HookT::apply signature mismatch vs matched TypePair");
    QS_STATIC_CONSTEXPR bool ok = qs__complete && (!qs__has_apply || qs__sig_ok);
};

// Node: nax_bf16_moe_route_scatter_store (granularity=.row_segment)
template <typename Qs__HookT>
struct NaxBf16MoeRouteScatterStore__CheckSig {
    typedef qs_u32 (*qs__expected_fn_t)(qs_u32, const ::qs_hooks::NaxBf16MoeRouteScatterStore__Ctx&);
    template <typename Qs__H>
    static char qs__match_apply(decltype(static_cast<qs__expected_fn_t>(&Qs__H::apply))*);
    template <typename Qs__H>
    static int qs__match_apply(...);
    QS_STATIC_CONSTEXPR bool qs__sig_ok = (sizeof(qs__match_apply<Qs__HookT>(0)) == sizeof(char));
    struct Qs__ApplyFallback { int apply; };
    template <typename Qs__H> struct Qs__ApplyProbe : Qs__H, Qs__ApplyFallback {};
    template <typename Qs__H>
    static char qs__no_apply_member(decltype(&Qs__ApplyProbe<Qs__H>::apply)*);
    template <typename Qs__H>
    static int qs__no_apply_member(...);
    QS_STATIC_CONSTEXPR bool qs__has_apply = (sizeof(qs__no_apply_member<Qs__HookT>(0)) != sizeof(char));
    QS_STATIC_CONSTEXPR bool qs__complete = (sizeof(Qs__HookT) > 0u);
    QS_STATIC_ASSERT(qs__complete, "nax_bf16_moe_route_scatter_store: non-element HookT must be a complete type");
    QS_STATIC_ASSERT(!qs__has_apply || qs__sig_ok, "nax_bf16_moe_route_scatter_store: non-element HookT::apply signature mismatch vs matched TypePair");
    QS_STATIC_CONSTEXPR bool ok = qs__complete && (!qs__has_apply || qs__sig_ok);
};

#endif // QS_HOST_ABI_CHECK

template <typename Slot__src_index, typename Slot__dst_index, typename Slot__in, typename Slot__store>
struct Inst {
    typedef Slot__src_index src_index_t;
    typedef Slot__dst_index dst_index_t;
    typedef Slot__in in_t;
    typedef Slot__store store_t;
};

typedef Inst<
    ::QsIdentityHook,
    ::QsIdentityHook,
    ::qs_hooks::NaxBf16MoeRouteScatterLoader,
    ::qs_hooks::NaxBf16MoeRouteScatterStore
> InstBinding;

struct Binding {
    typedef ::qs_gen__nax_bf16_moe_prefill_route_scatter__metal::Coord Coord;
    typedef ::qs_gen__nax_bf16_moe_prefill_route_scatter__metal::Bindings Bindings;
    typedef ::qs_gen__nax_bf16_moe_prefill_route_scatter__metal::Params Params;
    typedef InstBinding::src_index_t src_index_t;
    typedef InstBinding::dst_index_t dst_index_t;
    typedef InstBinding::in_t in_t;
    typedef InstBinding::store_t store_t;
    template <typename Qs__T, typename> struct qs__defer { typedef Qs__T type; };
#ifdef QS_HOST_ABI_CHECK
    template <typename Qs__Dummy = void>
    struct VerifyHooks {
        QS_STATIC_CONSTEXPR bool ok =
            NaxBf16MoeRouteScatterLoader__CheckSig<typename qs__defer<::qs_hooks::NaxBf16MoeRouteScatterLoader, Qs__Dummy>::type>::ok &&
            NaxBf16MoeRouteScatterStore__CheckSig<typename qs__defer<::qs_hooks::NaxBf16MoeRouteScatterStore, Qs__Dummy>::type>::ok;
    };
#endif // QS_HOST_ABI_CHECK
    template <typename Qs__V, typename Qs__Params = Params>
    static QS_DEVICE QS_FORCEINLINE Qs__V eval_src_index(Qs__V qs__v, QS_CONST_REF(Bindings), QS_PARAM_REF(Qs__Params), QS_CONST_REF(Coord)) {
        return qs__v;
    }
    template <typename Qs__V, typename Qs__Params = Params>
    static QS_DEVICE QS_FORCEINLINE Qs__V eval_dst_index(Qs__V qs__v, QS_CONST_REF(Bindings), QS_PARAM_REF(Qs__Params), QS_CONST_REF(Coord)) {
        return qs__v;
    }
    template <typename Qs__Params = Params>
    static QS_DEVICE QS_FORCEINLINE qs_u32 eval_in(QS_CONST_REF(Bindings) qs__b, QS_PARAM_REF(Qs__Params) qs__p, QS_CONST_REF(Coord) qs__c) {
        (void)qs__b;
        (void)qs__p;
        (void)qs__c;
        ::qs_hooks::NaxBf16MoeRouteScatterLoader__Ctx qs__ctx_0;
        qs__ctx_0.row_idx = qs__c.row_idx;
        qs__ctx_0.col_idx = qs__c.col_idx;
        qs__ctx_0.qs__op_r_inds = qs__b.qs__op_r_inds;
        qs__ctx_0.qs__op_offsets = qs__b.qs__op_offsets;
        const qs_u32 qs__v_0 = qs__defer<::qs_hooks::NaxBf16MoeRouteScatterLoader, Qs__Params>::type::apply(qs__ctx_0);
        return qs__v_0;
    }
    template <typename Qs__Params = Params>
    static QS_DEVICE QS_FORCEINLINE qs_u32 eval_store(qs_u32 qs__in, QS_CONST_REF(Bindings) qs__b, QS_PARAM_REF(Qs__Params) qs__p, QS_CONST_REF(Coord) qs__c) {
        (void)qs__b;
        (void)qs__p;
        (void)qs__c;
        ::qs_hooks::NaxBf16MoeRouteScatterStore__Ctx qs__ctx_0;
        qs__ctx_0.row_idx = qs__c.row_idx;
        qs__ctx_0.col_idx = qs__c.col_idx;
        qs__ctx_0.qs__op_inv_order = qs__b.qs__op_inv_order;
        qs__ctx_0.qs__op_row_map = qs__b.qs__op_row_map;
        const qs_u32 qs__v_0 = qs__defer<::qs_hooks::NaxBf16MoeRouteScatterStore, Qs__Params>::type::apply(qs__in, qs__ctx_0);
        return qs__v_0;
    }
    template <typename Qs__Params = Params, typename... Qs__Args>
    static QS_DEVICE QS_FORCEINLINE void call_store(QS_CONST_REF(Bindings) qs__b, QS_PARAM_REF(Qs__Params) qs__p, QS_CONST_REF(Coord) qs__c, Qs__Args... qs__args) {
        (void)qs__b;
        (void)qs__p;
        (void)qs__c;
        ::qs_hooks::NaxBf16MoeRouteScatterStore__Ctx qs__ctx;
        qs__ctx.row_idx = qs__c.row_idx;
        qs__ctx.col_idx = qs__c.col_idx;
        qs__ctx.qs__op_inv_order = qs__b.qs__op_inv_order;
        qs__ctx.qs__op_row_map = qs__b.qs__op_row_map;
        qs__defer<::qs_hooks::NaxBf16MoeRouteScatterStore, Qs__Params>::type::apply(qs__args..., qs__ctx);
    }
};

} // namespace qs_gen__nax_bf16_moe_prefill_route_scatter__metal

#define QS_ARGS__nax_bf16_moe_prefill_route_scatter__metal \
    QS_BUF_IN(qs_u32, qs__op_r_inds, 0), \
    QS_BUF_IN(qs_u32, qs__op_offsets, 1), \
    QS_BUF_OUT(qs_u32, qs__op_inv_order, 2), \
    QS_BUF_OUT(qs_u32, qs__op_row_map, 3), \
    QS_PARAM(::qs_gen__nax_bf16_moe_prefill_route_scatter__metal::Params, qs__params, 4)

#ifdef QS_HOST_ABI_CHECK
namespace qs_gen__nax_bf16_moe_prefill_route_scatter__metal {
static inline void verify_row_abi(QS_ARGS__nax_bf16_moe_prefill_route_scatter__metal) {
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__nax_bf16_moe_prefill_route_scatter__metal::Params::qs__op_ta), qs_u32>::value), "ta: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__nax_bf16_moe_prefill_route_scatter__metal::Params::qs__op_num_experts), qs_u32>::value), "num_experts: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__nax_bf16_moe_prefill_route_scatter__metal::Params::qs__op_topk), qs_u32>::value), "topk: scalar_u32 must be qs_u32");
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_r_inds), const qs_u32*>::value), "r_inds: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_bf16_moe_prefill_route_scatter__metal::BindingSlots::slot__r_inds == 0u, "r_inds: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_r_inds;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_offsets), const qs_u32*>::value), "offsets: buffer_ro must be const");
    QS_STATIC_ASSERT(::qs_gen__nax_bf16_moe_prefill_route_scatter__metal::BindingSlots::slot__offsets == 1u, "offsets: buffer_ro slot must be dense 0..N-1");
    (void)qs__op_offsets;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_inv_order), qs_u32*>::value), "inv_order: buffer_wo must be writable");
    QS_STATIC_ASSERT(::qs_gen__nax_bf16_moe_prefill_route_scatter__metal::BindingSlots::slot__inv_order == 2u, "inv_order: buffer_wo slot must be dense 0..N-1");
    (void)qs__op_inv_order;
    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_row_map), qs_u32*>::value), "row_map: buffer_wo must be writable");
    QS_STATIC_ASSERT(::qs_gen__nax_bf16_moe_prefill_route_scatter__metal::BindingSlots::slot__row_map == 3u, "row_map: buffer_wo slot must be dense 0..N-1");
    (void)qs__op_row_map;
    QS_STATIC_ASSERT(::qs_gen__nax_bf16_moe_prefill_route_scatter__metal::BindingSlots::slot_params == 4u, "Params slot must equal buffer_count");
    (void)qs__params;
}
} // namespace qs_gen__nax_bf16_moe_prefill_route_scatter__metal
#endif // QS_HOST_ABI_CHECK

// SPDX-License-Identifier: Apache-2.0
// AUTO-GENERATED portable device kernel for `nax_bf16_moe_prefill_route_scatter` (backend=metal, order=.fast_lossless).

QS_KERNEL qs_fus__nax_bf16_moe_prefill_route_scatter(
    QS_ARGS__nax_bf16_moe_prefill_route_scatter__metal
    QS_METAL_MIN_TIDX_ATTRS
) {
    ::qs_gen__nax_bf16_moe_prefill_route_scatter__metal::Bindings qs__b = { qs__op_r_inds, qs__op_offsets, qs__op_inv_order, qs__op_row_map };
    QS_SHARED(qs_u32, qs__tg_keys, 256u) __attribute__((aligned(16)));
    ::qs_cores::NaxBf16MoePrefillRouteScatterCore::template run<::qs_gen__nax_bf16_moe_prefill_route_scatter__metal::Binding>(qs__b, qs__params, qs__tg_keys QS_METAL_MIN_TIDX_PASS_ATTRS);
}

