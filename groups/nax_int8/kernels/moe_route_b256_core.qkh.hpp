// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 HINT8 Prefill Counting/Tile Route Cores (`E=256, TOPK=8, BM=64, NTG=16`).
//
// Exact 0-ULP equivalence with v1 `src/w8a8/hint8_moe_fused.metal`:
//   - `L369` (`MODE 7`):  `hint8_moe_route_tiles_b256`   (1-TG counting sort + desc sort + BM=64 tiles + scatter)
//   - `L159` (`MODE 8`):  `hint8_moe_route_hist_b256`    (16-TG parallel counting histogram -> TG_CNT, SG_OFF)
//   - `L160` (`MODE 9`):  `hint8_moe_route_scan_b256`    (1-TG desc sort + prefix sum + BM=64 tiles -> TILES, TCOUNT, TG_BASE; zero params)
//   - `L161` (`MODE 10`): `hint8_moe_route_scatter_b256` (16-TG parallel scatter -> RMAP, ORDER)

#ifndef QS_MOE_ROUTE_B256_CORE_QKH_HPP
#define QS_MOE_ROUTE_B256_CORE_QKH_HPP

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
#ifndef TNX_ROUTE_B256_BM
#error "TNX_ROUTE_B256_BM must be defined by turbonax-fusion-gen from graphs.ROUTE_B256_BM"
#endif
#ifndef TNX_ROUTE_B256_NTG
#error "TNX_ROUTE_B256_NTG must be defined by turbonax-fusion-gen from graphs.ROUTE_B256_NTG"
#endif

static_assert(TNX_SUPPORTED_EXPERTS >= 1 && TNX_SUPPORTED_EXPERTS <= 256, "E must be 1..256");
static_assert(
    (TNX_ROUTE_B256_BM == 32 || TNX_ROUTE_B256_BM == 64 || TNX_ROUTE_B256_BM == 128) && TNX_PREFILL_ROUTER_TOPK >= 1,
    "invalid routing args"
);
static_assert(TNX_ROUTE_B256_NTG >= 1, "NTG must be >= 1");

namespace qs_hooks {

struct RouteB256IndsLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kE = TNX_SUPPORTED_EXPERTS;
    QS_STATIC_CONSTEXPR int kTopK = TNX_PREFILL_ROUTER_TOPK;
    QS_STATIC_CONSTEXPR int kBM = TNX_ROUTE_B256_BM;
    QS_STATIC_CONSTEXPR int kNTG = TNX_ROUTE_B256_NTG;
};

struct RouteB256TgCntLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kE = TNX_SUPPORTED_EXPERTS;
    QS_STATIC_CONSTEXPR int kBM = TNX_ROUTE_B256_BM;
    QS_STATIC_CONSTEXPR int kNTG = TNX_ROUTE_B256_NTG;
};

struct RouteB256ScatterLoader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kE = TNX_SUPPORTED_EXPERTS;
    QS_STATIC_CONSTEXPR int kTopK = TNX_PREFILL_ROUTER_TOPK;
    QS_STATIC_CONSTEXPR int kNTG = TNX_ROUTE_B256_NTG;
};

struct RouteTilesB256Store {};
struct RouteHistB256Store {};
struct RouteScanB256Store {};
struct RouteScatterB256Store {};

} // namespace qs_hooks

namespace qs_cores {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400

/// Exact bitonic descending-count (ascending expert-ID tie-break) sort shared by `L369` & `L160`.
static QS_DEVICE QS_FORCEINLINE void qs_b256_sort_experts_desc(
    uint tid,
    thread uint& cnt,
    thread uint& ex,
    threadgroup uint* s_cnt,
    threadgroup uint* s_ex
) {
    for (uint k = 2u; k <= 256u; k <<= 1) {
        for (uint j = k >> 1; j >= 32u; j >>= 1) {
            if (tid < 256u) {
                s_cnt[tid] = cnt;
                s_ex[tid] = ex;
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (tid < 256u) {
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
        if (tid < 256u) {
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

/// Exact 2-level simd prefix sum over 256 experts (`my_cnt`, `my_nt`) shared by `L369` & `L160`.
/// Uses a single threadgroup barrier: after warp totals land in `warp_e[0..7]` / `warp_t[0..7]`,
/// every active warp (`sg < 8`) scans the 8 totals in registers via `simd_prefix_exclusive_sum`
/// + `simd_broadcast`, avoiding a second barrier and SMEM round-trip.
static QS_DEVICE QS_FORCEINLINE void qs_b256_prefix_counts_and_tiles(
    uint tid,
    uint sg,
    uint lane,
    int E,
    uint BM,
    uint my_cnt,
    threadgroup uint* warp_e,
    threadgroup uint* warp_t,
    thread uint& out_my_nt,
    thread uint& out_base_e,
    thread uint& out_base_t
) {
    uint my_nt = 0u;
    uint pe = 0u;
    uint pt = 0u;
    if (tid < 256u) {
        if (int(tid) < E) {
            my_nt = (my_cnt + BM - 1u) / BM;
        }
        pe = metal::simd_prefix_exclusive_sum(my_cnt);
        pt = metal::simd_prefix_exclusive_sum(my_nt);
        if (lane == 31u) {
            warp_e[sg] = pe + my_cnt;
            warp_t[sg] = pt + my_nt;
        }
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    uint base_e = 0u;
    uint base_t = 0u;
    if (tid < 256u) {
        uint we = 0u;
        uint wt = 0u;
        if (lane < 8u) {
            we = warp_e[lane];
            wt = warp_t[lane];
        }
        const uint off_e = metal::simd_broadcast(metal::simd_prefix_exclusive_sum(we), ushort(sg));
        const uint off_t = metal::simd_broadcast(metal::simd_prefix_exclusive_sum(wt), ushort(sg));
        base_e = pe + off_e;
        base_t = pt + off_t;
    }
    out_my_nt = my_nt;
    out_base_e = base_e;
    out_base_t = base_t;
}

#endif // __METAL_VERSION__ >= 400

/// `L369` (`FUSED_MOE_MODE == 7`, `EMIT_EXPERT_OFF == 0`): 1-TG counting sort + BM=64 tile scan.
struct MoeRouteTilesB256Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_atomic_u32) sg_cnt,
        QS_SHARED_PTR(qs_u32) sort_cnt,
        QS_SHARED_PTR(qs_u32) sort_ex,
        QS_SHARED_PTR(qs_u32) warp_e,
        QS_SHARED_PTR(qs_u32) warp_t
        QS_METAL_MIN_TIDX_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;
        constexpr int E = Loader::kE;
        constexpr int TOPK = Loader::kTopK;
        constexpr int BM = Loader::kBM;
        constexpr int NSG = 16;
        static_assert(E >= 1 && E <= 256 && (BM == 32 || BM == 64 || BM == 128) && TOPK >= 1, "invalid MODE 7 args");

        const uint total_pairs = p.qs__op_total_pairs;
        const uint tid = QS_THREAD_IDX_FLAT();
        const uint sg = qs_sgi;
        const uint lane = qs_lane;

        for (uint i = tid; i < uint(NSG) * 256u; i += 512u) {
            metal::atomic_store_explicit(&sg_cnt[i], 0u, metal::memory_order_relaxed);
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const uint per_sg = (total_pairs + uint(NSG) - 1u) / uint(NSG);
        const uint s_lo = sg * per_sg;
        const uint s_hi = metal::min(total_pairs, s_lo + per_sg);

        for (uint i = s_lo + lane; i < s_hi; i += 32u) {
            const uint ex = uint(b.qs__op_inds[i]);
            if (ex < uint(E)) {
                metal::atomic_fetch_add_explicit(&sg_cnt[sg * 256u + ex], 1u, metal::memory_order_relaxed);
            }
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        uint my_cnt = 0u;
        uint my_ex = tid;
        if (tid < 256u && int(tid) < E) {
            uint s_tot = 0u;
            for (int k = 0; k < NSG; ++k) {
                s_tot += metal::atomic_load_explicit(&sg_cnt[k * 256 + int(tid)], metal::memory_order_relaxed);
            }
            my_cnt = s_tot;
        }
        qs_b256_sort_experts_desc(tid, my_cnt, my_ex, sort_cnt, sort_ex);

        uint my_nt = 0u;
        uint base_e = 0u;
        uint base_t = 0u;
        qs_b256_prefix_counts_and_tiles(tid, sg, lane, E, uint(BM), my_cnt, warp_e, warp_t, my_nt, base_e, base_t);

        if (int(tid) < E) {
            uint cur = base_e;
            for (int k = 0; k < NSG; ++k) {
                const uint c = metal::atomic_load_explicit(&sg_cnt[k * 256 + int(my_ex)], metal::memory_order_relaxed);
                metal::atomic_store_explicit(&sg_cnt[k * 256 + int(my_ex)], cur, metal::memory_order_relaxed);
                cur += c;
            }
            for (uint t = 0u; t < my_nt; ++t) {
                const uint row0 = base_e + t * uint(BM);
                const uint rows_t = metal::min(uint(BM), my_cnt - t * uint(BM));
                const uint tile_idx = base_t + t;
                ((device uint4*)b.qs__op_tiles)[tile_idx] = uint4(row0, my_ex, rows_t, 0u);
            }
            if (int(tid) == E - 1) b.qs__op_tcount[0] = base_t + my_nt;
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        for (uint i = s_lo + lane; i < s_hi; i += 32u) {
            const uint ex = uint(b.qs__op_inds[i]);
            if (ex < uint(E)) {
                const uint pos = metal::atomic_fetch_add_explicit(&sg_cnt[sg * 256u + ex], 1u, metal::memory_order_relaxed);
                b.qs__op_rmap[pos] = i / uint(TOPK);
                b.qs__op_order[pos] = uint(i);
            }
        }
#else
        (void)b;
        (void)p;
        (void)sg_cnt;
        (void)sort_cnt;
        (void)sort_ex;
        (void)warp_e;
        (void)warp_t;
#endif
    }
};

/// `L159` (`FUSED_MOE_MODE == 8`): Stage 1/3 parallel GPU counting histogram across `NTG=16` TGs.
struct MoeRouteHistB256Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_atomic_u32) sg_cnt
        QS_METAL_MIN_TIDX_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;
        constexpr int E = Loader::kE;
        constexpr int NTG = Loader::kNTG;
        constexpr int NSG = 16;
        static_assert(E >= 1 && E <= 256 && NTG >= 1, "invalid hist args");

        const int total_pairs = int(p.qs__op_total_pairs);
        const uint tg = qs_tgid3.x;
        const uint tid = QS_THREAD_IDX_FLAT();
        const uint sg = qs_sgi;
        const uint lane = qs_lane;

        for (int i = int(tid); i < NSG * 256; i += 512) {
            metal::atomic_store_explicit(&sg_cnt[i], 0u, metal::memory_order_relaxed);
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const int per_tg = (total_pairs + NTG - 1) / NTG;
        const int tg_lo = int(tg) * per_tg;
        const int tg_hi = metal::min(total_pairs, tg_lo + per_tg);
        const int tg_n = metal::max(0, tg_hi - tg_lo);
        const int per_sg = (tg_n + NSG - 1) / NSG;
        const int s_lo = tg_lo + int(sg) * per_sg;
        const int s_hi = metal::min(tg_hi, s_lo + per_sg);

        for (int i = s_lo + int(lane); i < s_hi; i += 32) {
            const uint ex = uint(b.qs__op_inds[i]);
            if (ex < uint(E)) {
                metal::atomic_fetch_add_explicit(&sg_cnt[int(sg) * 256 + int(ex)], 1u, metal::memory_order_relaxed);
            }
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (int(tid) < E) {
            uint cur = 0u;
            for (int k = 0; k < NSG; ++k) {
                const uint c = metal::atomic_load_explicit(&sg_cnt[k * 256 + int(tid)], metal::memory_order_relaxed);
                b.qs__op_sg_off[(int(tg) * NSG + k) * E + int(tid)] = cur;
                cur += c;
            }
            b.qs__op_tg_cnt[int(tg) * E + int(tid)] = cur;
        }
#else
        (void)b;
        (void)p;
        (void)sg_cnt;
#endif
    }
};

/// `L160` (`FUSED_MOE_MODE == 9`, `EMIT_EXPERT_OFF == 0`): Stage 2/3 expert prefix sum + BM=64 tile emission.
/// Zero scalar params (4 buffer bindings matching v1).
struct MoeRouteScanB256Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u32) sort_cnt,
        QS_SHARED_PTR(qs_u32) sort_ex,
        QS_SHARED_PTR(qs_u32) warp_e,
        QS_SHARED_PTR(qs_u32) warp_t
        QS_METAL_MIN_TIDX_ATTRS
    ) {
        (void)p;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;
        constexpr int E = Loader::kE;
        constexpr int BM = Loader::kBM;
        constexpr int NTG = Loader::kNTG;
        static_assert(E >= 1 && E <= 256 && (BM == 32 || BM == 64 || BM == 128) && NTG >= 1, "invalid scan args");

        const uint tid = QS_THREAD_IDX_FLAT();
        const uint sg = qs_sgi;
        const uint lane = qs_lane;

        uint my_cnt = 0u;
        uint my_ex = tid;
        if (tid < 256u && int(tid) < E) {
            uint s_tot = 0u;
            for (int t = 0; t < NTG; ++t) {
                s_tot += b.qs__op_tg_cnt[t * E + int(tid)];
            }
            my_cnt = s_tot;
        }
        qs_b256_sort_experts_desc(tid, my_cnt, my_ex, sort_cnt, sort_ex);

        uint my_nt = 0u;
        uint base_e = 0u;
        uint base_t = 0u;
        qs_b256_prefix_counts_and_tiles(tid, sg, lane, E, uint(BM), my_cnt, warp_e, warp_t, my_nt, base_e, base_t);

        if (int(tid) < E) {
            uint cur = base_e;
            for (int t = 0; t < NTG; ++t) {
                b.qs__op_tg_base[t * E + int(my_ex)] = cur;
                cur += b.qs__op_tg_cnt[t * E + int(my_ex)];
            }
            for (uint t = 0u; t < my_nt; ++t) {
                const uint row0 = base_e + t * uint(BM);
                const uint rows_t = metal::min(uint(BM), my_cnt - t * uint(BM));
                const uint tile_idx = base_t + t;
                ((device uint4*)b.qs__op_tiles)[tile_idx] = uint4(row0, my_ex, rows_t, 0u);
            }
            if (int(tid) == E - 1) b.qs__op_tcount[0] = base_t + my_nt;
        }
#else
        (void)b;
        (void)sort_cnt;
        (void)sort_ex;
        (void)warp_e;
        (void)warp_t;
#endif
    }
};

/// `L161` (`FUSED_MOE_MODE == 10`): Stage 3/3 parallel scatter into RMAP & ORDER across `NTG=16` TGs.
struct MoeRouteScatterB256Core {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_atomic_u32) sg_cnt
        QS_METAL_MIN_TIDX_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Loader;
        constexpr int E = Loader::kE;
        constexpr int TOPK = Loader::kTopK;
        constexpr int NTG = Loader::kNTG;
        constexpr int NSG = 16;
        static_assert(E >= 1 && E <= 256 && TOPK >= 1 && NTG >= 1, "invalid scatter args");

        const int total_pairs = int(p.qs__op_total_pairs);
        const uint tg = qs_tgid3.x;
        const uint tid = QS_THREAD_IDX_FLAT();
        const uint sg = qs_sgi;
        const uint lane = qs_lane;

        for (int idx = int(tid); idx < NSG * E; idx += 512) {
            const int k = idx / E;
            const int ex = idx - k * E;
            const uint pos0 = b.qs__op_tg_base[int(tg) * E + ex] + b.qs__op_sg_off[(int(tg) * NSG + k) * E + ex];
            metal::atomic_store_explicit(&sg_cnt[k * 256 + ex], pos0, metal::memory_order_relaxed);
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        const int per_tg = (total_pairs + NTG - 1) / NTG;
        const int tg_lo = int(tg) * per_tg;
        const int tg_hi = metal::min(total_pairs, tg_lo + per_tg);
        const int tg_n = metal::max(0, tg_hi - tg_lo);
        const int per_sg = (tg_n + NSG - 1) / NSG;
        const int s_lo = tg_lo + int(sg) * per_sg;
        const int s_hi = metal::min(tg_hi, s_lo + per_sg);

        for (int i = s_lo + int(lane); i < s_hi; i += 32) {
            const uint ex = uint(b.qs__op_inds[i]);
            if (ex < uint(E)) {
                const uint pos = metal::atomic_fetch_add_explicit(&sg_cnt[int(sg) * 256 + int(ex)], 1u, metal::memory_order_relaxed);
                b.qs__op_rmap[pos] = uint(i / TOPK);
                b.qs__op_order[pos] = uint(i);
            }
        }
#else
        (void)b;
        (void)p;
        (void)sg_cnt;
#endif
    }
};

} // namespace qs_cores

#endif // QS_MOE_ROUTE_B256_CORE_QKH_HPP
