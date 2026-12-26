// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 HINT4L Deterministic Parallel Route Cores (`E=256, TILE_BM=32, TOPK=8, HOT_MIN_M=17`).
//
// Exact 0-ULP equivalence with v1 `src/hint4l/moe.metal`:
//   - `L313` (`HINT4_MOE_MODE == 38`): `hint4l_moe_route_par_pass1`
//     (Multi-TG Pass 1: B=ceil(P/256) TGs, 8,192 B SG-private bitmask -> LOCAL_RANK[P] u8 + BLOCK_HIST[B, 256] u32)
//   - `L303` (`HINT4_MOE_MODE == 39, PAR_SINGLE_PASS=1, EMIT_INV_PAIR=1`): `hint4l_moe_route_par_fast_inv`
//     (1-TG P<=512 parallel scatter via `RouteParSinglePassHook`; 17,536 B SMEM)
//   - `L314` (`HINT4_MOE_MODE == 39, PAR_SINGLE_PASS=0, EMIT_INV_PAIR=1`): `hint4l_moe_route_par_pass2_inv`
//     (B-TG 512<P<=8192 parallel scatter via `RouteParTwoPassHook`; 1,152 B SMEM)

#ifndef QS_MOE_ROUTE_PAR_CORE_QKH_HPP
#define QS_MOE_ROUTE_PAR_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_atomic>
#include <metal_simdgroup>
#endif

#ifndef TNX_SUPPORTED_EXPERTS
#error "TNX_SUPPORTED_EXPERTS must be defined by turbonax-fusion-gen from graphs.SUPPORTED_EXPERTS"
#endif
#ifndef TNX_PREFILL_ROUTER_TOPK
#error "TNX_PREFILL_ROUTER_TOPK must be defined by turbonax-fusion-gen from graphs.PREFILL_ROUTER_TOPK"
#endif
#ifndef TNX_ROUTE_PAR_TILE_BM
#error "TNX_ROUTE_PAR_TILE_BM must be defined by turbonax-fusion-gen from graphs.ROUTE_PAR_TILE_BM"
#endif
#ifndef TNX_ROUTE_PAR_HOT_MIN_M
#error "TNX_ROUTE_PAR_HOT_MIN_M must be defined by turbonax-fusion-gen from graphs.ROUTE_PAR_HOT_MIN_M"
#endif

static_assert(TNX_SUPPORTED_EXPERTS >= 1 && TNX_SUPPORTED_EXPERTS <= 256, "HINT4_MOE_MODE 38/39 requires 1 <= E <= 256");
static_assert(TNX_ROUTE_PAR_TILE_BM == 16 || TNX_ROUTE_PAR_TILE_BM == 32, "HINT4_MOE_MODE 39 requires TILE_BM == 16 or 32");
static_assert(TNX_PREFILL_ROUTER_TOPK >= 1, "HINT4_MOE_MODE 39 requires TOPK >= 1");
static_assert(TNX_ROUTE_PAR_HOT_MIN_M >= 1 && TNX_ROUTE_PAR_HOT_MIN_M <= 32, "HINT4_MOE_MODE 39 requires 1 <= HOT_MIN_M <= 32");

namespace qs_hooks {

struct RouteParSinglePassHook {
    QS_STATIC_CONSTEXPR bool kSinglePass = true;
};

struct RouteParTwoPassHook {
    QS_STATIC_CONSTEXPR bool kSinglePass = false;
};

struct RouteParIndsLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR uint kE = TNX_SUPPORTED_EXPERTS;
    QS_STATIC_CONSTEXPR uint kTileBm = TNX_ROUTE_PAR_TILE_BM;
    QS_STATIC_CONSTEXPR uint kTopK = TNX_PREFILL_ROUTER_TOPK;
    QS_STATIC_CONSTEXPR uint kHotMinM = TNX_ROUTE_PAR_HOT_MIN_M;
};

struct RouteParPass2Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR uint kE = TNX_SUPPORTED_EXPERTS;
    QS_STATIC_CONSTEXPR uint kTileBm = TNX_ROUTE_PAR_TILE_BM;
    QS_STATIC_CONSTEXPR uint kTopK = TNX_PREFILL_ROUTER_TOPK;
    QS_STATIC_CONSTEXPR uint kHotMinM = TNX_ROUTE_PAR_HOT_MIN_M;
};

struct RouteParPass1Store {};
struct RouteParInvStore {};

} // namespace qs_hooks

namespace qs_cores {

template <typename T>
struct qs_rpar_unwrap_in {
    typedef T loader_t;
    typedef ::qs_hooks::RouteParSinglePassHook mode_t;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_rpar_unwrap_in<::QsChain<Pro, Mid, Epi>> {
    typedef Mid loader_t;
    typedef Epi mode_t;
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400

/// Exact 2-bucket `HOT_MIN_M` tile split helper shared between `L303` (`PAR_SINGLE_PASS=1`)
/// and `L314` (`PAR_SINGLE_PASS=0`). Compile-time template params preserve LLVM range proofs.
template <uint tile_bm, uint hot_min_m>
static QS_DEVICE QS_FORCEINLINE void qs_rpar_compute_tile_counts(
    uint count,
    thread uint& nt_big,
    thread uint& nt_sml
) {
    nt_big = 0u;
    nt_sml = 0u;
    if (count > 0u) {
        if constexpr (tile_bm == 32u) {
            const uint q32 = count >> 5;
            const uint r32 = count & 31u;
            if (r32 >= hot_min_m) {
                nt_big = q32 + 1u;
                nt_sml = 0u;
            } else {
                nt_big = q32;
                nt_sml = (r32 + 15u) >> 4;
            }
        } else {
            const bool is_big = (count > 16u);
            nt_big = is_big ? ((count + 15u) >> 4) : 0u;
            nt_sml = (!is_big) ? 1u : 0u;
        }
    }
}

/// Exact tile + `TILE_META[4]` emitter shared between `L303` and `L314`.
template <uint tile_bm, uint hot_min_m>
static QS_DEVICE QS_FORCEINLINE void qs_rpar_emit_tiles_and_meta(
    uint tid,
    uint count,
    uint max_tiles,
    uint p_base,
    uint nt_big,
    uint nt_sml,
    uint tb_base,
    uint ts_base,
    uint tot_big,
    uint act_off,
    uint act_pre,
    uint is_a,
    device uint* tiles_ptr,
    device uint* tile_meta_ptr
) {
    for (uint j = 0u; j < nt_big; ++j) {
        const uint dst_t = tb_base + j;
        if (dst_t < max_tiles) {
            ((device uint4*)tiles_ptr)[dst_t] =
                uint4(tid, p_base + j * tile_bm, metal::min(tile_bm, count - j * tile_bm), 0u);
        }
    }
    if constexpr (tile_bm == 32u && hot_min_m <= 17u) {
        // r32 < hot_min_m <= 17 implies nt_sml is at most 1 (matches v1 straight-line store).
        if (nt_sml != 0u && ts_base < max_tiles) {
            const uint p_sml0 = p_base + nt_big * tile_bm;
            const uint c_rem = count - nt_big * tile_bm;
            ((device uint4*)tiles_ptr)[ts_base] =
                uint4(tid, p_sml0, metal::min(16u, c_rem), 0u);
        }
    } else {
        if (nt_sml != 0u) {
            const uint p_sml0 = p_base + nt_big * tile_bm;
            const uint c_rem = count - nt_big * tile_bm;
            for (uint j = 0u; j < nt_sml; ++j) {
                const uint dst_t = ts_base + j;
                if (dst_t < max_tiles) {
                    ((device uint4*)tiles_ptr)[dst_t] =
                        uint4(tid, p_sml0 + j * 16u, metal::min(16u, c_rem - j * 16u), 0u);
                }
            }
        }
    }
    if (tid == 255u) {
        const uint tot_tiles = ts_base + nt_sml;
        tile_meta_ptr[0] = act_off + act_pre + is_a;
        tile_meta_ptr[1] = tot_tiles;
        tile_meta_ptr[2] = tot_big;
        tile_meta_ptr[3] = tot_tiles - tot_big;
    }
}

#endif // __METAL_VERSION__ >= 400

/// `L313` (`HINT4_MOE_MODE == 38`): Multi-TG Parallel Route Pass 1 (`B = ceil(P/256)` TGs, 8,192 B SMEM).
struct MoeRouteParPass1Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 8192u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;
        constexpr uint E = Loader::kE;
        static_assert(E >= 1u && E <= 256u, "HINT4_MOE_MODE 38 requires 1 <= E <= 256");

        const uint blk = qs_tgid3.x;
        const uint sg = qs_sgi;
        const uint lane = qs_lane;
        const uint tid = sg * 32u + lane;
        const uint total_pairs = p.qs__op_total_pairs;
        const uint pair = blk * 256u + tid;

        threadgroup metal::atomic_uint* sg_mask = reinterpret_cast<threadgroup metal::atomic_uint*>(smem);
        #pragma clang loop unroll(full)
        for (uint s_i = 0u; s_i < 8u; ++s_i) {
            metal::atomic_store_explicit(&sg_mask[s_i * 256u + tid], 0u, metal::memory_order_relaxed);
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const uint ex = (pair < total_pairs) ? uint(b.qs__op_inds[pair]) : E;
        if (ex < E) {
            metal::atomic_fetch_or_explicit(&sg_mask[sg * 256u + ex], 1u << lane, metal::memory_order_relaxed);
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (pair < total_pairs) {
            uint rank = 0u;
            if (ex < E) {
                rank = metal::popcount(metal::atomic_load_explicit(&sg_mask[sg * 256u + ex], metal::memory_order_relaxed) & ((1u << lane) - 1u));
                for (uint s_i = 0u; s_i < sg; ++s_i) {
                    rank += metal::popcount(metal::atomic_load_explicit(&sg_mask[s_i * 256u + ex], metal::memory_order_relaxed));
                }
            }
            b.qs__op_local_rank[pair] = uchar(rank);
        }

        uint cnt = 0u;
        if (tid < E) {
            #pragma clang loop unroll(full)
            for (uint s_i = 0u; s_i < 8u; ++s_i) {
                cnt += metal::popcount(metal::atomic_load_explicit(&sg_mask[s_i * 256u + tid], metal::memory_order_relaxed));
            }
        }
        b.qs__op_block_hist[size_t(blk) * 256u + size_t(tid)] = cnt;
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

/// `L303` (`RouteParSinglePassHook`, typed SMEM 17,536 B, `.minimal_tidx`):
/// Single-TG Deterministic Parallel Route (`HINT4_MOE_MODE == 39, PAR_SINGLE_PASS=1, EMIT_INV_PAIR=1`).
struct MoeRouteParFastCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_atomic_u32) masks,
        QS_SHARED_PTR(qs_u32) exp_off,
        QS_SHARED_PTR(qs_u32) w_pair,
        QS_SHARED_PTR(qs_u32) w_tbig,
        QS_SHARED_PTR(qs_u32) w_tsml,
        QS_SHARED_PTR(qs_u32) w_act
        QS_METAL_MIN_TIDX_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename qs_rpar_unwrap_in<typename Binding::in_t>::loader_t Loader;
        constexpr uint E = Loader::kE;
        constexpr uint TILE_BM = Loader::kTileBm;
        constexpr uint TOPK = Loader::kTopK;
        constexpr uint HOT_MIN_M = Loader::kHotMinM;
        static_assert(E >= 1u && E <= 256u && (TILE_BM == 16u || TILE_BM == 32u) && TOPK >= 1u && HOT_MIN_M >= 1u && HOT_MIN_M <= 32u, "invalid MODE 39 args");

        const uint tid = QS_THREAD_IDX_FLAT();
        const uint sg = qs_sgi;
        const uint lane = qs_lane;
        const uint total_pairs = p.qs__op_total_pairs;
        const uint max_tiles = (TILE_BM == 32u && HOT_MIN_M <= 17u)
            ? metal::max(1u, metal::min(E, total_pairs) + total_pairs / 32u)
            : metal::max(1u, metal::min(E, total_pairs) + total_pairs / 16u);

        const uint groups = (total_pairs + 31u) >> 5;
        for (uint j = 0u; j < groups; ++j) {
            metal::atomic_store_explicit(&masks[j * 256u + tid], 0u, metal::memory_order_relaxed);
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const uint ex0 = (tid < total_pairs) ? uint(b.qs__op_inds[tid]) : E;
        const uint ex1 = (tid + 256u < total_pairs) ? uint(b.qs__op_inds[tid + 256u]) : E;
        if (ex0 < E) {
            metal::atomic_fetch_or_explicit(&masks[sg * 256u + ex0], 1u << lane, metal::memory_order_relaxed);
        }
        if (ex1 < E) {
            metal::atomic_fetch_or_explicit(&masks[(sg + 8u) * 256u + ex1], 1u << lane, metal::memory_order_relaxed);
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        uint count = 0u;
        if (tid < E) {
            for (uint j = 0u; j < groups; ++j) {
                count += metal::popcount(metal::atomic_load_explicit(&masks[j * 256u + tid], metal::memory_order_relaxed));
            }
        }

        uint nt_big = 0u;
        uint nt_sml = 0u;
        qs_rpar_compute_tile_counts<TILE_BM, HOT_MIN_M>(count, nt_big, nt_sml);
        const uint is_a = (count > 0u) ? 1u : 0u;

        const uint p_pre = metal::simd_prefix_exclusive_sum(count);
        const uint tb_pre = metal::simd_prefix_exclusive_sum(nt_big);
        const uint ts_pre = metal::simd_prefix_exclusive_sum(nt_sml);
        const uint act_pre = metal::simd_prefix_exclusive_sum(is_a);
        if (lane == 31u) {
            w_pair[sg] = p_pre + count;
            w_tbig[sg] = tb_pre + nt_big;
            w_tsml[sg] = ts_pre + nt_sml;
            w_act[sg] = act_pre + is_a;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        uint wp_l = 0u, wtb_l = 0u, wts_l = 0u, wa_l = 0u;
        if (lane < 8u) {
            wp_l = w_pair[lane];
            wtb_l = w_tbig[lane];
            wts_l = w_tsml[lane];
            wa_l = w_act[lane];
        }
        const uint p_off = metal::simd_broadcast(metal::simd_prefix_exclusive_sum(wp_l), ushort(sg));
        const uint tb_scan = metal::simd_prefix_exclusive_sum(wtb_l);
        const uint tb_off = metal::simd_broadcast(tb_scan, ushort(sg));
        const uint tot_big = metal::simd_broadcast(tb_scan + wtb_l, ushort(7));
        const uint ts_off = metal::simd_broadcast(metal::simd_prefix_exclusive_sum(wts_l), ushort(sg));
        const uint act_off = metal::simd_broadcast(metal::simd_prefix_exclusive_sum(wa_l), ushort(sg));
        const uint p_base = p_off + p_pre;
        const uint tb_base = tb_off + tb_pre;
        const uint ts_base = tot_big + ts_off + ts_pre;

        exp_off[tid] = p_base;
        qs_rpar_emit_tiles_and_meta<TILE_BM, HOT_MIN_M>(
            tid, count, max_tiles, p_base, nt_big, nt_sml, tb_base, ts_base, tot_big,
            act_off, act_pre, is_a, b.qs__op_tiles, b.qs__op_tile_meta
        );
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const uint lane_mask = (1u << lane) - 1u;
        if (ex0 < E) {
            uint r0 = metal::popcount(metal::atomic_load_explicit(&masks[sg * 256u + ex0], metal::memory_order_relaxed) & lane_mask);
            for (uint g = 0u; g < sg; ++g) {
                r0 += metal::popcount(metal::atomic_load_explicit(&masks[g * 256u + ex0], metal::memory_order_relaxed));
            }
            const uint wp0 = exp_off[ex0] + r0;
            b.qs__op_sorted_pair[wp0] = tid;
            b.qs__op_rmap[wp0] = tid / TOPK;
            b.qs__op_inv_pair[tid] = wp0;
        }
        if (ex1 < E) {
            const uint sg1 = sg + 8u;
            uint r1 = metal::popcount(metal::atomic_load_explicit(&masks[sg1 * 256u + ex1], metal::memory_order_relaxed) & lane_mask);
            for (uint g = 0u; g < sg1; ++g) {
                r1 += metal::popcount(metal::atomic_load_explicit(&masks[g * 256u + ex1], metal::memory_order_relaxed));
            }
            const uint p1 = tid + 256u;
            const uint wp1 = exp_off[ex1] + r1;
            b.qs__op_sorted_pair[wp1] = p1;
            b.qs__op_rmap[wp1] = p1 / TOPK;
            b.qs__op_inv_pair[p1] = wp1;
        }
#else
        (void)b;
        (void)p;
        (void)masks;
        (void)exp_off;
        (void)w_pair;
        (void)w_tbig;
        (void)w_tsml;
        (void)w_act;
#endif
    }
};

/// `L314` (`RouteParTwoPassHook`, 1,152 B SMEM):
/// Multi-TG Deterministic Parallel Route Pass 2 (`HINT4_MOE_MODE == 39, PAR_SINGLE_PASS=0, EMIT_INV_PAIR=1`).
struct MoeRouteParCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 1152u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename qs_rpar_unwrap_in<typename Binding::in_t>::loader_t Loader;
        typedef typename qs_rpar_unwrap_in<typename Binding::in_t>::mode_t ModeHook;
        static_assert(!ModeHook::kSinglePass, "Single-pass L303 uses MoeRouteParFastCore");

        constexpr uint E = Loader::kE;
        constexpr uint TILE_BM = Loader::kTileBm;
        constexpr uint TOPK = Loader::kTopK;
        constexpr uint HOT_MIN_M = Loader::kHotMinM;
        static_assert(E >= 1u && E <= 256u && (TILE_BM == 16u || TILE_BM == 32u) && TOPK >= 1u && HOT_MIN_M >= 1u && HOT_MIN_M <= 32u, "invalid MODE 39 args");

        const uint sg = qs_sgi;
        const uint lane = qs_lane;
        const uint tid = sg * 32u + lane;
        const uint total_pairs = p.qs__op_total_pairs;
        const uint max_tiles = (TILE_BM == 32u && HOT_MIN_M <= 17u)
            ? metal::max(1u, metal::min(E, total_pairs) + total_pairs / 32u)
            : metal::max(1u, metal::min(E, total_pairs) + total_pairs / 16u);

        {
            const uint blk = qs_tgid3.x;
            const uint num_blocks = (total_pairs + 255u) >> 8;

            threadgroup uint* exp_off = reinterpret_cast<threadgroup uint*>(smem);
            threadgroup uint* w_pair = exp_off + 256;
            threadgroup uint* w_tbig = w_pair + 8;
            threadgroup uint* w_tsml = w_tbig + 8;
            threadgroup uint* w_act = w_tsml + 8;

            uint prev_b = 0u;
            uint count = 0u;
            if (tid < E) {
                for (uint k = 0u; k < num_blocks; ++k) {
                    const uint c_k = b.qs__op_block_hist[size_t(k) * 256u + size_t(tid)];
                    if (k < blk) prev_b += c_k;
                    count += c_k;
                }
            }

            const uint p_pre = metal::simd_prefix_exclusive_sum(count);
            if (lane == 31u) {
                w_pair[sg] = p_pre + count;
            }

            uint nt_big = 0u;
            uint nt_sml = 0u;
            uint is_a = 0u;
            uint tb_pre = 0u;
            uint ts_pre = 0u;
            uint act_pre = 0u;
            if (blk == 0u) {
                qs_rpar_compute_tile_counts<TILE_BM, HOT_MIN_M>(count, nt_big, nt_sml);
                is_a = (count > 0u) ? 1u : 0u;
                tb_pre = metal::simd_prefix_exclusive_sum(nt_big);
                ts_pre = metal::simd_prefix_exclusive_sum(nt_sml);
                act_pre = metal::simd_prefix_exclusive_sum(is_a);
                if (lane == 31u) {
                    w_tbig[sg] = tb_pre + nt_big;
                    w_tsml[sg] = ts_pre + nt_sml;
                    w_act[sg] = act_pre + is_a;
                }
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            uint p_off = 0u;
            #pragma clang loop unroll(full)
            for (uint s_idx = 0u; s_idx < 8u; ++s_idx) {
                if (s_idx < sg) p_off += w_pair[s_idx];
            }
            const uint p_base = p_off + p_pre;
            exp_off[tid] = p_base + prev_b;

            if (blk == 0u) {
                uint tb_off = 0u, ts_off = 0u, act_off = 0u, tot_big = 0u;
                #pragma clang loop unroll(full)
                for (uint s_idx = 0u; s_idx < 8u; ++s_idx) {
                    const uint wtb_s = w_tbig[s_idx];
                    const uint wts_s = w_tsml[s_idx];
                    const uint wa_s = w_act[s_idx];
                    tot_big += wtb_s;
                    if (s_idx < sg) {
                        tb_off += wtb_s;
                        ts_off += wts_s;
                        act_off += wa_s;
                    }
                }
                const uint tb_base = tb_off + tb_pre;
                const uint ts_base = tot_big + ts_off + ts_pre;
                qs_rpar_emit_tiles_and_meta<TILE_BM, HOT_MIN_M>(
                    tid, count, max_tiles, p_base, nt_big, nt_sml, tb_base, ts_base, tot_big,
                    act_off, act_pre, is_a, b.qs__op_tiles, b.qs__op_tile_meta
                );
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            const uint pair = blk * 256u + tid;
            if (pair < total_pairs) {
                const uint ex = uint(b.qs__op_inds[pair]);
                if (ex < E) {
                    const uint wp = exp_off[ex] + uint(b.qs__op_local_rank[pair]);
                    b.qs__op_sorted_pair[wp] = pair;
                    b.qs__op_rmap[wp] = pair / TOPK;
                    b.qs__op_inv_pair[pair] = wp;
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

#endif // QS_MOE_ROUTE_PAR_CORE_QKH_HPP
