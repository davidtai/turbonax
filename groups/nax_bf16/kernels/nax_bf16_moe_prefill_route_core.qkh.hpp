// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 MoE Prefill Route-Pack & Compact Tile-Scan Cores
// (`NaxBf16MoePrefillRouteHistCore`, `NaxBf16MoePrefillRouteScanTilesCore`,
// `NaxBf16MoePrefillRouteScatterCore`) and stateless KGDAG hooks.
//
// Deterministic 3-launch GPU counting sort + active-tile builder (BM=128, 1 <= E <= 256, any TA >= 1):
//   1. `HistCore`:      per-256-assignment histogram `counts[nb, E]` (TG=256, SMEM=1024 B)
//   2. `ScanTilesCore`: exclusive prefix sums `offsets[nb, E]` + compact active tile list
//                       `tiles[tile_count]` (`uint4(row_start, expert, tile_rows, 0)`) + `tile_count[1]`
//                       in ONE 256-thread TG (SMEM=2048 B); when `bm64_tiles_base != 0` (`M > border`),
//                       also emits dense `BM=64` tiles at `tiles[bm64_tiles_base..]` and `tile_count_64`
//                       at `tiles[bm64_tiles_base - 1].x` (0 extra SMEM, 0 extra barriers).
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

        constexpr uint32_t kCompactBm = 128u;
        constexpr uint32_t kCompactBmShift = 7u;
        constexpr uint32_t kCompactBm64 = 64u;
        constexpr uint32_t kCompactBm64Shift = 6u;
        static_assert((1u << kCompactBmShift) == kCompactBm, "kCompactBm must equal 1 << kCompactBmShift");
        static_assert((1u << kCompactBm64Shift) == kCompactBm64, "kCompactBm64 must equal 1 << kCompactBm64Shift");

        const uint lane = QS_THREAD_IDX_FLAT();
        const uint nb = params.qs__op_num_blocks;
        const uint E = params.qs__op_num_experts;
        const uint32_t bm64_base = params.qs__op_bm64_tiles_base;

        uint32_t my_total = 0u;
        if (lane < E) {
            for (uint blk = 0u; blk < nb; ++blk) {
                my_total += Loader::loadCount(b, blk * E + lane);
            }
            totals[lane] = my_total;
            ntiles[lane] = (my_total + (kCompactBm - 1u)) >> kCompactBmShift;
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
                const uint32_t off = t * kCompactBm;
                const uint32_t rem = my_total - off;
                const uint32_t tr = rem < kCompactBm ? rem : kCompactBm;
                Store::storeTile(b, tile_base + t, row_base + off, lane, tr);
            }
            if (bm64_base != 0u) {
                uint32_t tile_base_64 = 0u;
                for (uint j = 0u; j < lane; ++j) {
                    tile_base_64 += (totals[j] + (kCompactBm64 - 1u)) >> kCompactBm64Shift;
                }
                const uint32_t nt64 = (my_total + (kCompactBm64 - 1u)) >> kCompactBm64Shift;
                for (uint32_t t = 0u; t < nt64; ++t) {
                    const uint32_t off = t * kCompactBm64;
                    const uint32_t rem = my_total - off;
                    const uint32_t tr = rem < kCompactBm64 ? rem : kCompactBm64;
                    Store::storeTile(b, bm64_base + tile_base_64 + t, row_base + off, lane, tr);
                }
            }
        }
        if (lane == 0u) {
            uint32_t total_tiles = 0u;
            for (uint j = 0u; j < E; ++j) {
                total_tiles += ntiles[j];
            }
            Store::storeTileCount(b, total_tiles);
            if (bm64_base != 0u) {
                uint32_t total_tiles_64 = 0u;
                for (uint j = 0u; j < E; ++j) {
                    total_tiles_64 += (totals[j] + (kCompactBm64 - 1u)) >> kCompactBm64Shift;
                }
                Store::storeTile(b, bm64_base - 1u, total_tiles_64, 0u, 0u);
            }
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
