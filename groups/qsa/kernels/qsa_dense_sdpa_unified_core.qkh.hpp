// SPDX-License-Identifier: Apache-2.0
// Unified Apple Metal 4.0 Split-K Dense SDPA + Epilogue Combine KGDAG Cores & Hooks
// (`groups/qsa`, Epic `qwen4#208` — replaces starved 2..4-TG `AttnDenseVerifyCoopCore`):
//
//   1. `AttnDenseSdpaUnifiedChainsCore` (swappable `Plan1`/`Plan2` x `Linear`/`TreeMask` x `Contig`/`SepCand` hooks):
//      Lifted verbatim from `AttnOq4eDenseSdpaChainsCore` (0 B SMEM, 0 barriers, 4-key register
//      software prefetch, 100% pack-agnostic BF16 Q/K/V -> split-K partials):
//        - Plan 1 (`n_keys < 1024`):
//          Grid = `(32, 2, M)` = `64 * M` TGs, TG = `(128, 1, 1)` (4 SGs, `HPT = 2`, `stride = 32`).
//          Writes coalesced `float4` partials `outs [M * HQ, 32, 256]`, `maxs`, `sums`.
//        - Plan 2 (`1024 <= n_keys < 16384`):
//          Grid = `(2, M, 128)` = `256 * M` TGs, TG = `(256, 1, 1)` (8 SGs, `HPT = 1`, `stride = 128`).
//          Writes coalesced `vec<bfloat, 4>` partials `partials [M * HQ, 128, 256]`, `maxs`, `sums`.
//        - Optional DFlash2 tree causal mask (`kHasTreeMask == true`) and optional separate candidate
//          KV buffers (`kHasSepCand == true`, `k_cand`/`v_cand` for HINT8/HINT4L live-history +
//          capture verify): because `cand_len <= 8 < kStride` (`32` or `128`), at most ONE candidate
//          key falls on any split-K chain `first`, always as the final element of that chain.
//          Zero extra branches inside the 4-key prefetched history loop, and 0-ULP identical to
//          contiguous KV cache!
//
//   2. `AttnDenseSdpaUnifiedCombineCore` (swappable `Plan1`/`Plan2` x 2 Slice-1 `OutEpilogue` stores):
//        - `AttnOutBf16Store` (`!kNeedsWarp0Fwht`, oQ4e):
//          Verbatim 4-way D-split swizzled combine (`Grid = (16, 4, M)` = `64 * M` TGs,
//          `TG = 256`, `8,192 B` zero-bank-conflict SMEM, 1 barrier) + configurable gate
//          (`gate_mode in {0..2}`), 0-ULP bit-exact vs `AttnOq4eDenseSdpaP{1,2}CombineCore`.
//        - `AttnOutFwht256RotStore` (`kNeedsWarp0Fwht`, HINT8/HINT4L):
//          Full-head D=256 combine (`Grid = (16, 1, M)` = `16 * M` TGs, `TG = 256`, `8,704 B` SMEM:
//          `8,192 B` zero-bank-conflict swizzled transpose + `512 B` BF16 stage) executing the
//          EXACT same 4-slice `metal::simd_sum` reduction tree & coalesced `float4`/`bfloat2` loads
//          as `AttnOq4eDenseSdpaCombineCore` (0-ULP match!) + BF16 boundary rounding + Warp-0 gate
//          + SplitMix64 sign flip + FWHT-256.
//
// Zero C arrays, zero LLVM AIR private stack allocas, zero runtime `sdiv`/`udiv`, Rule O4 NaN propagation.

#ifndef QS_QSA_DENSE_SDPA_UNIFIED_CORE_QKH_HPP
#define QS_QSA_DENSE_SDPA_UNIFIED_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#endif

// Requires SIGN_LUT_HEADER (tnx_sign_mask8_lut) via qsa/qsa_merge_gate_unified_core.qkh.hpp.
#include "qsa/qsa_merge_gate_unified_core.qkh.hpp"
#include "common/split_attn_nonfinite.qkh.hpp"

namespace qs_hooks {

// ── Stage 1: Unified Dense SDPA Chains Hooks (Plan 1 / Plan 2 x Linear / TreeMask) ──

template <int kPlanVal, bool kHasTreeMaskVal, bool kHasSepCandVal>
struct AttnDenseSdpaUnifiedChainsHookImpl {
    static_assert(kPlanVal == 1 || kPlanVal == 2, "AttnDenseSdpaUnifiedChainsCore supports Plan 1 or Plan 2");

    QS_STATIC_CONSTEXPR int kPlan = kPlanVal;
    QS_STATIC_CONSTEXPR bool kHasTreeMask = kHasTreeMaskVal;
    QS_STATIC_CONSTEXPR bool kHasSepCand = kHasSepCandVal;
    QS_STATIC_CONSTEXPR int kD = 256;
    QS_STATIC_CONSTEXPR int kGqa = 8;
    QS_STATIC_CONSTEXPR int kHpt = (kPlanVal == 1) ? 2 : 1;
    QS_STATIC_CONSTEXPR int kSg = (kPlanVal == 1) ? 4 : 8;
    QS_STATIC_CONSTEXPR int kStride = (kPlanVal == 1) ? 32 : 128;
    QS_STATIC_CONSTEXPR qs_u32 kStrideShift = (kPlanVal == 1) ? 5u : 7u;
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    // Rule 1 as code: M=1 and M=2..8 execute identical per-chain online-softmax reduction order.
    QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrder = QsReductionOrder::kQsaDenseVerifyCoopAsc;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_queries[(size_t)ctx.col_idx];
    }
};

#define QS_ATTN_DENSE_SDPA_CHAINS_HOOK_DECL(Name_, Plan_, Tree_, Sep_) \
    struct Name_ { \
        typedef AttnDenseSdpaUnifiedChainsHookImpl<Plan_, Tree_, Sep_> Impl; \
        QS_STATIC_CONSTEXPR int kPlan = Impl::kPlan; \
        QS_STATIC_CONSTEXPR bool kHasTreeMask = Impl::kHasTreeMask; \
        QS_STATIC_CONSTEXPR bool kHasSepCand = Impl::kHasSepCand; \
        QS_STATIC_CONSTEXPR int kD = Impl::kD; \
        QS_STATIC_CONSTEXPR int kGqa = Impl::kGqa; \
        QS_STATIC_CONSTEXPR int kHpt = Impl::kHpt; \
        QS_STATIC_CONSTEXPR int kSg = Impl::kSg; \
        QS_STATIC_CONSTEXPR int kStride = Impl::kStride; \
        QS_STATIC_CONSTEXPR qs_u32 kStrideShift = Impl::kStrideShift; \
        QS_STATIC_CONSTEXPR bool is_direct_tensor = Impl::is_direct_tensor; \
        QS_STATIC_CONSTEXPR bool uses_tgp_staging = Impl::uses_tgp_staging; \
        QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrder = Impl::kReductionOrder; \
        template <typename CtxT> \
        static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } \
    }

QS_ATTN_DENSE_SDPA_CHAINS_HOOK_DECL(AttnDenseSdpaUnifiedP1ChainsHook,        1, false, false);
QS_ATTN_DENSE_SDPA_CHAINS_HOOK_DECL(AttnDenseSdpaUnifiedP2ChainsHook,        2, false, false);
QS_ATTN_DENSE_SDPA_CHAINS_HOOK_DECL(AttnDenseSdpaUnifiedP1SepChainsHook,     1, false, true);
QS_ATTN_DENSE_SDPA_CHAINS_HOOK_DECL(AttnDenseSdpaUnifiedP1SepTreeChainsHook, 1, true,  true);
#undef QS_ATTN_DENSE_SDPA_CHAINS_HOOK_DECL

static_assert(
    QsAssertRowInvariantOrder<
        AttnDenseSdpaUnifiedP1ChainsHook::kReductionOrder,
        AttnDenseSdpaUnifiedP2ChainsHook::kReductionOrder>::value &&
        QsAssertRowInvariantOrder<
            AttnDenseSdpaUnifiedP1SepChainsHook::kReductionOrder,
            AttnDenseSdpaUnifiedP1SepTreeChainsHook::kReductionOrder>::value &&
        QsAssertRowInvariantOrder<
            AttnDenseSdpaUnifiedP1ChainsHook::kReductionOrder,
            AttnDenseSdpaUnifiedP1SepChainsHook::kReductionOrder>::value,
    "Rule 1: linear, tree, and separate-cand dense SDPA chain hooks must share identical QsReductionOrder");

struct AttnDenseSdpaUnifiedP1ChainsStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }
};

struct AttnDenseSdpaUnifiedP2ChainsStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return qs_f32_to_bf16(v);
    }
};

// ── Stage 2: Unified Dense SDPA Combine Hooks (Plan 1 / Plan 2) ─────────────

template <int kPlanVal>
struct AttnDenseSdpaUnifiedCombineHookImpl {
    static_assert(kPlanVal == 1 || kPlanVal == 2, "AttnDenseSdpaUnifiedCombineCore supports Plan 1 or Plan 2");

    QS_STATIC_CONSTEXPR int kPlan = kPlanVal;
    QS_STATIC_CONSTEXPR int kD = 256;
    QS_STATIC_CONSTEXPR int kDSplits = 4;
    QS_STATIC_CONSTEXPR int kDSlice = kD / kDSplits; // 64
    QS_STATIC_CONSTEXPR int kSg = 8;
    QS_STATIC_CONSTEXPR int kBlocks = (kPlanVal == 1) ? 32 : 128;
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrder = QsReductionOrder::kQsaDenseVerifyCoopAsc;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_maxs[(size_t)ctx.col_idx];
    }
};

#define QS_ATTN_DENSE_SDPA_COMBINE_HOOK_DECL(Name_, Plan_) \
    struct Name_ { \
        typedef AttnDenseSdpaUnifiedCombineHookImpl<Plan_> Impl; \
        QS_STATIC_CONSTEXPR int kPlan = Impl::kPlan; \
        QS_STATIC_CONSTEXPR int kD = Impl::kD; \
        QS_STATIC_CONSTEXPR int kDSplits = Impl::kDSplits; \
        QS_STATIC_CONSTEXPR int kDSlice = Impl::kDSlice; \
        QS_STATIC_CONSTEXPR int kSg = Impl::kSg; \
        QS_STATIC_CONSTEXPR int kBlocks = Impl::kBlocks; \
        QS_STATIC_CONSTEXPR bool is_direct_tensor = Impl::is_direct_tensor; \
        QS_STATIC_CONSTEXPR bool uses_tgp_staging = Impl::uses_tgp_staging; \
        QS_STATIC_CONSTEXPR QsReductionOrder kReductionOrder = Impl::kReductionOrder; \
        template <typename CtxT> \
        static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) { return Impl::apply(ctx); } \
    }

QS_ATTN_DENSE_SDPA_COMBINE_HOOK_DECL(AttnDenseSdpaUnifiedP1CombineHook, 1);
QS_ATTN_DENSE_SDPA_COMBINE_HOOK_DECL(AttnDenseSdpaUnifiedP2CombineHook, 2);
#undef QS_ATTN_DENSE_SDPA_COMBINE_HOOK_DECL

} // namespace qs_hooks

namespace qs_cores {

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
struct QsUnifiedSdpaF8 {
    float4 lo, hi;
};

struct QsUnifiedSdpaBf8 {
    bfloat4 lo, hi;
};
#endif

// ── Core 1: Unified Split-K Dense SDPA Chains (0 B SMEM, 0 barriers, 4-key prefetch) ──
struct AttnDenseSdpaUnifiedChainsCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 0u;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE QsUnifiedSdpaBf8 load_bf8(const device bfloat* p) {
        // 16-byte aligned coalesced `uint4` load (8 x bfloat16), validated in `op_contract`.
        const uint4 raw = *reinterpret_cast<const device uint4*>(p);
        QsUnifiedSdpaBf8 r;
        r.lo = as_type<bfloat4>(raw.xy);
        r.hi = as_type<bfloat4>(raw.zw);
        return r;
    }

    static QS_DEVICE QS_FORCEINLINE QsUnifiedSdpaF8 load_q8(const device bfloat* qp, float sc) {
        const uint4 raw = *reinterpret_cast<const device uint4*>(qp);
        const bfloat4 qlo = as_type<bfloat4>(raw.xy);
        const bfloat4 qhi = as_type<bfloat4>(raw.zw);
        QsUnifiedSdpaF8 r;
        r.lo = float4(sc * float(qlo.x), sc * float(qlo.y), sc * float(qlo.z), sc * float(qlo.w));
        r.hi = float4(sc * float(qhi.x), sc * float(qhi.y), sc * float(qhi.z), sc * float(qhi.w));
        return r;
    }

    static QS_DEVICE QS_FORCEINLINE QsUnifiedSdpaF8 zero_f8() {
        QsUnifiedSdpaF8 r;
        r.lo = float4(0.0f);
        r.hi = float4(0.0f);
        return r;
    }

    template <qs_u32 kStrideShift>
    static QS_DEVICE QS_FORCEINLINE void load_kv_slot(
        const device bfloat* kp,
        const device bfloat* vp,
        int first,
        int idx,
        int n_keys,
        size_t kv_step,
        thread QsUnifiedSdpaBf8& ks,
        thread QsUnifiedSdpaBf8& vs
    ) {
        if (idx < n_keys) {
            const size_t step = size_t(uint(idx - first) >> kStrideShift) * kv_step;
            ks = load_bf8(kp + step);
            vs = load_bf8(vp + step);
        }
    }

    template <qs_u32 kStrideShift>
    static QS_DEVICE QS_FORCEINLINE void load_k_slot(
        const device bfloat* kp,
        int first,
        int idx,
        int n_keys,
        size_t kv_step,
        thread QsUnifiedSdpaBf8& ks
    ) {
        if (idx < n_keys) {
            ks = load_bf8(kp + size_t(uint(idx - first) >> kStrideShift) * kv_step);
        }
    }

    template <qs_u32 kStrideShift>
    static QS_DEVICE QS_FORCEINLINE void load_v_slot(
        const device bfloat* vp,
        int first,
        int idx,
        int n_keys,
        size_t kv_step,
        thread QsUnifiedSdpaBf8& vs
    ) {
        if (idx < n_keys) {
            vs = load_bf8(vp + size_t(uint(idx - first) >> kStrideShift) * kv_step);
        }
    }

    static QS_DEVICE QS_FORCEINLINE float dot_q_k(QsUnifiedSdpaF8 q, QsUnifiedSdpaBf8 k) {
        float sc = 0.0f;
        sc += q.lo.x * float(k.lo.x);
        sc += q.lo.y * float(k.lo.y);
        sc += q.lo.z * float(k.lo.z);
        sc += q.lo.w * float(k.lo.w);
        sc += q.hi.x * float(k.hi.x);
        sc += q.hi.y * float(k.hi.y);
        sc += q.hi.z * float(k.hi.z);
        sc += q.hi.w * float(k.hi.w);
        return metal::simd_sum(sc);
    }

    static QS_DEVICE QS_FORCEINLINE void update_one(
        float score,
        QsUnifiedSdpaBf8 vs,
        thread float& max_s,
        thread float& sum_e,
        thread QsUnifiedSdpaF8& o
    ) {
        // Online softmax max (as main): a NaN score still propagates into `sum_e` and `o` via `exp_score`.
        const float new_max = metal::max(max_s, score);
        const float factor = metal::fast::exp(max_s - new_max);
        const float exp_score = metal::fast::exp(score - new_max);
        max_s = new_max;
        sum_e = sum_e * factor + exp_score;
        o.lo.x = o.lo.x * factor + exp_score * float(vs.lo.x);
        o.lo.y = o.lo.y * factor + exp_score * float(vs.lo.y);
        o.lo.z = o.lo.z * factor + exp_score * float(vs.lo.z);
        o.lo.w = o.lo.w * factor + exp_score * float(vs.lo.w);
        o.hi.x = o.hi.x * factor + exp_score * float(vs.hi.x);
        o.hi.y = o.hi.y * factor + exp_score * float(vs.hi.y);
        o.hi.z = o.hi.z * factor + exp_score * float(vs.hi.z);
        o.hi.w = o.hi.w * factor + exp_score * float(vs.hi.w);
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Plan;
        constexpr int kPlan = Plan::kPlan;
        constexpr bool kHasTreeMask = Plan::kHasTreeMask;
        constexpr bool kHasSepCand = Plan::kHasSepCand;
        constexpr int kD = Plan::kD;
        constexpr int kGqa = Plan::kGqa;
        constexpr int kHpt = Plan::kHpt;
        constexpr int kStride = Plan::kStride;
        constexpr qs_u32 kStrideShift = Plan::kStrideShift;
        constexpr int kPt = kD / 32; // 8

        const uint lane = QS_HW_LANE_ID();
        const uint sg = QS_HW_WARP_ID();
        const int rows = int(p.qs__op_rows);
        const int n_keys_total = int(p.qs__op_n_keys);
        const int kv_max_seq = int(p.qs__op_kv_max_seq);
        const int h_total = int(p.qs__op_h_total);
        const float sc = p.qs__op_scale;

        int kv = 0;
        int row = 0;
        int first = 0;
        int head0 = 0;
        if constexpr (kPlan == 1) {
            // Grid = (32, 2, rows) = 64 * M TGs, TG = (128, 1, 1) (4 SGs x 32 lanes).
            const uint f = (QS_BLOCK_IDX_X() << 2u) + sg;
            first = int(f & uint(kStride - 1));
            const int hg = int(f >> kStrideShift);
            kv = int(QS_BLOCK_IDX_Y());
            row = int(QS_BLOCK_IDX_Z());
            head0 = kv * kGqa + hg * kHpt;
        } else {
            // Grid = (2, 128, rows) = 256 * M TGs, TG = (256, 1, 1) (8 SGs x 32 lanes).
            kv = int(QS_BLOCK_IDX_X());
            first = int(QS_BLOCK_IDX_Y());
            row = int(QS_BLOCK_IDX_Z());
            head0 = kv * kGqa + int(sg);
        }

        const int q_row = int(p.qs__op_q_row_off) + row;
        const int q_total_rows = int(p.qs__op_q_total_rows);

        int n_vis = 0;
        uint cand_idx = 0u;
        bool cand_vis = false;
        if constexpr (kHasTreeMask) {
            // DFlash2 tree causal mask (both contiguous KV and separate `k_cand`/`v_cand`):
            // History loop runs purely on `[0..kv_pos)` with zero branches. On a branching path,
            // plain sequential decode compacts ancestor candidate keys `c` with `((mask >> c) & 1u)`
            // into logical positions `kv_pos + rank` where `rank = popcount(mask & ((1u << c) - 1u))`.
            // Because `cand_len <= 8 < kStride` (`32` or `128`), at most ONE ancestor key lands on
            // chain `first`, uniquely determined by `target_rank = (first - kv_pos) & (kStride - 1)`.
            // When the mask is linear (`(1u << (q_row + 1u)) - 1u`), `cand_idx == target_rank`.
            const int kv_pos = int(p.qs__op_kv_pos);
            const uint cand_len = uint(n_keys_total - kv_pos);
            const device uint* tree_mask = reinterpret_cast<const device uint*>(b.qs__op_tree_mask);
            const uint raw_mask = tree_mask[q_row];
            const uint anc_mask = (raw_mask != 0u) ? raw_mask : ((1u << (uint(q_row) + 1u)) - 1u);
            const uint valid_mask = anc_mask & ((1u << cand_len) - 1u);
            const uint target_rank = (uint(first) - (uint(kv_pos) & uint(kStride - 1))) & uint(kStride - 1);
            if (target_rank < uint(metal::popcount(valid_mask))) {
                uint m = valid_mask;
                for (uint r = 0u; r < target_rank; ++r) {
                    m &= (m - 1u);
                }
                cand_idx = uint(metal::ctz(m));
                cand_vis = true;
            }
            n_vis = kv_pos;
        } else if constexpr (kHasSepCand) {
            // Linear separate history (`keys/values[0..kv_pos)`) + candidate (`k_cand/v_cand[0..cand_len)`):
            // rank == cand_idx, at most ONE candidate key falls on chain `first` (`cand_len <= 8 < kStride`).
            const int kv_pos = int(p.qs__op_kv_pos);
            const uint cand_len = uint(n_keys_total - kv_pos);
            const uint anc_mask = (1u << (uint(q_row) + 1u)) - 1u;
            cand_idx = (uint(first) - (uint(kv_pos) & uint(kStride - 1))) & uint(kStride - 1);
            cand_vis = (cand_idx < cand_len) && (((anc_mask >> cand_idx) & 1u) != 0u);
            n_vis = kv_pos;
        } else {
            (void)cand_idx;
            (void)cand_vis;
            n_vis = n_keys_total - rows + row + 1;
        }

        const device bfloat* queries = reinterpret_cast<const device bfloat*>(b.qs__op_queries);
        const device bfloat* keys = reinterpret_cast<const device bfloat*>(b.qs__op_keys);
        const device bfloat* values = reinterpret_cast<const device bfloat*>(b.qs__op_values);

        const QsUnifiedSdpaF8 q0 = load_q8(
            queries + (size_t(head0) * size_t(q_total_rows) + size_t(q_row)) * size_t(kD) + size_t(lane) * size_t(kPt), sc);
        QsUnifiedSdpaF8 q1 = zero_f8();
        if constexpr (kHpt == 2) {
            q1 = load_q8(
                queries + (size_t(head0 + 1) * size_t(q_total_rows) + size_t(q_row)) * size_t(kD) + size_t(lane) * size_t(kPt), sc);
        }
        QsUnifiedSdpaF8 o0 = zero_f8();
        QsUnifiedSdpaF8 o1 = zero_f8();
        float max0 = -metal::numeric_limits<float>::max();
        float max1 = -metal::numeric_limits<float>::max();
        float sum0 = 0.0f;
        float sum1 = 0.0f;

        const size_t kv_head_stride = size_t(kv_max_seq) * size_t(kD);
        const size_t kv_step = size_t(kStride) * size_t(kD);
        const device bfloat* kp = keys + size_t(kv) * kv_head_stride + size_t(first) * size_t(kD) + size_t(lane) * size_t(kPt);
        const device bfloat* vp = values + size_t(kv) * kv_head_stride + size_t(first) * size_t(kD) + size_t(lane) * size_t(kPt);

        QsUnifiedSdpaBf8 ks0, vs0, ks1, vs1, ks2, vs2, ks3, vs3;
        load_kv_slot<kStrideShift>(kp, vp, first, first + 0 * kStride, n_vis, kv_step, ks0, vs0);
        load_kv_slot<kStrideShift>(kp, vp, first, first + 1 * kStride, n_vis, kv_step, ks1, vs1);
        load_kv_slot<kStrideShift>(kp, vp, first, first + 2 * kStride, n_vis, kv_step, ks2, vs2);
        load_kv_slot<kStrideShift>(kp, vp, first, first + 3 * kStride, n_vis, kv_step, ks3, vs3);

        for (int i = first; i < n_vis; i += 4 * kStride) {
            const float sc0_0 = dot_q_k(q0, ks0);
            float sc0_1 = 0.0f;
            if constexpr (kHpt == 2) sc0_1 = dot_q_k(q1, ks0);

            float sc1_0 = 0.0f, sc1_1 = 0.0f;
            if (i + 1 * kStride < n_vis) {
                sc1_0 = dot_q_k(q0, ks1);
                if constexpr (kHpt == 2) sc1_1 = dot_q_k(q1, ks1);
            }
            float sc2_0 = 0.0f, sc2_1 = 0.0f;
            if (i + 2 * kStride < n_vis) {
                sc2_0 = dot_q_k(q0, ks2);
                if constexpr (kHpt == 2) sc2_1 = dot_q_k(q1, ks2);
            }
            float sc3_0 = 0.0f, sc3_1 = 0.0f;
            if (i + 3 * kStride < n_vis) {
                sc3_0 = dot_q_k(q0, ks3);
                if constexpr (kHpt == 2) sc3_1 = dot_q_k(q1, ks3);
            }

            load_k_slot<kStrideShift>(kp, first, i + 4 * kStride, n_vis, kv_step, ks0);
            load_k_slot<kStrideShift>(kp, first, i + 5 * kStride, n_vis, kv_step, ks1);
            load_k_slot<kStrideShift>(kp, first, i + 6 * kStride, n_vis, kv_step, ks2);
            load_k_slot<kStrideShift>(kp, first, i + 7 * kStride, n_vis, kv_step, ks3);

            update_one(sc0_0, vs0, max0, sum0, o0);
            if constexpr (kHpt == 2) update_one(sc0_1, vs0, max1, sum1, o1);
            load_v_slot<kStrideShift>(vp, first, i + 4 * kStride, n_vis, kv_step, vs0);
            if (i + 1 * kStride >= n_vis) break;

            update_one(sc1_0, vs1, max0, sum0, o0);
            if constexpr (kHpt == 2) update_one(sc1_1, vs1, max1, sum1, o1);
            load_v_slot<kStrideShift>(vp, first, i + 5 * kStride, n_vis, kv_step, vs1);
            if (i + 2 * kStride >= n_vis) break;

            update_one(sc2_0, vs2, max0, sum0, o0);
            if constexpr (kHpt == 2) update_one(sc2_1, vs2, max1, sum1, o1);
            load_v_slot<kStrideShift>(vp, first, i + 6 * kStride, n_vis, kv_step, vs2);
            if (i + 3 * kStride >= n_vis) break;

            update_one(sc3_0, vs3, max0, sum0, o0);
            if constexpr (kHpt == 2) update_one(sc3_1, vs3, max1, sum1, o1);
            load_v_slot<kStrideShift>(vp, first, i + 7 * kStride, n_vis, kv_step, vs3);
        }

        if constexpr (kHasSepCand || kHasTreeMask) {
            if (cand_vis) {
                QsUnifiedSdpaBf8 kc, vc;
                if constexpr (kHasSepCand) {
                    const size_t cand_head_stride = size_t(p.qs__op_cand_kv_cap) * size_t(kD);
                    const size_t c_off = size_t(kv) * cand_head_stride + size_t(cand_idx) * size_t(kD) + size_t(lane) * size_t(kPt);
                    kc = load_bf8(reinterpret_cast<const device bfloat*>(b.qs__op_k_cand) + c_off);
                    vc = load_bf8(reinterpret_cast<const device bfloat*>(b.qs__op_v_cand) + c_off);
                } else {
                    const int kv_pos = int(p.qs__op_kv_pos);
                    const size_t c_off = size_t(kv) * kv_head_stride + size_t(kv_pos + int(cand_idx)) * size_t(kD) + size_t(lane) * size_t(kPt);
                    kc = load_bf8(keys + c_off);
                    vc = load_bf8(values + c_off);
                }
                update_one(dot_q_k(q0, kc), vc, max0, sum0, o0);
                if constexpr (kHpt == 2) {
                    update_one(dot_q_k(q1, kc), vc, max1, sum1, o1);
                }
            }
        }

        const bool any_visible = (first < n_vis) || ((kHasSepCand || kHasTreeMask) && cand_vis);
        sum0 = ::qs_hooks::QsSplitAttnRule::poison_zero_sum_simd(
            sum0, any_visible, [&]() __attribute__((always_inline)) {
                return ::qs_hooks::QsSplitAttnRule::q_nonfinite_f32x8(q0.lo, q0.hi);
            });
        if constexpr (kHpt == 2) {
            sum1 = ::qs_hooks::QsSplitAttnRule::poison_zero_sum_simd(
                sum1, any_visible, [&]() __attribute__((always_inline)) {
                    return ::qs_hooks::QsSplitAttnRule::q_nonfinite_f32x8(q1.lo, q1.hi);
                });
        }

        device float* maxs = reinterpret_cast<device float*>(b.qs__op_maxs);
        device float* sums = reinterpret_cast<device float*>(b.qs__op_sums);
        if constexpr (kPlan == 1) {
            device float* outs = reinterpret_cast<device float*>(b.qs__op_outs);
            const size_t c0 = size_t(row * h_total + head0) * size_t(kStride) + size_t(first);
            if (lane == 0u) { maxs[c0] = max0; sums[c0] = sum0; }
            const uint l2 = lane << 1;
            device float4* outs4_0 = reinterpret_cast<device float4*>(outs + c0 * size_t(kD));
            outs4_0[l2 + 0u] = o0.lo;
            outs4_0[l2 + 1u] = o0.hi;
            if constexpr (kHpt == 2) {
                const size_t c1 = size_t(row * h_total + head0 + 1) * size_t(kStride) + size_t(first);
                if (lane == 0u) { maxs[c1] = max1; sums[c1] = sum1; }
                device float4* outs4_1 = reinterpret_cast<device float4*>(outs + c1 * size_t(kD));
                outs4_1[l2 + 0u] = o1.lo;
                outs4_1[l2 + 1u] = o1.hi;
            }
        } else {
            device bfloat* partials = reinterpret_cast<device bfloat*>(b.qs__op_partials);
            const size_t c = size_t(row * h_total + head0) * size_t(kStride) + size_t(first);
            if (lane == 0u) {
                sums[c] = sum0;
                maxs[c] = max0;
            }
            const size_t pb = c * size_t(kD) + size_t(lane) * size_t(kPt);
            // 8-byte aligned coalesced `vec<bfloat, 4>` stores (validated in `op_contract`).
            *reinterpret_cast<device metal::vec<bfloat, 4>*>(partials + pb) = metal::vec<bfloat, 4>(
                bfloat(o0.lo.x), bfloat(o0.lo.y), bfloat(o0.lo.z), bfloat(o0.lo.w));
            *reinterpret_cast<device metal::vec<bfloat, 4>*>(partials + pb + 4u) = metal::vec<bfloat, 4>(
                bfloat(o0.hi.x), bfloat(o0.hi.y), bfloat(o0.hi.z), bfloat(o0.hi.w));
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

// ── Core 2: Unified Split-K Dense SDPA Combine + Gate + Swappable Epilogue ──
struct AttnDenseSdpaUnifiedCombineCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        // Bf16Identity (`!kNeedsWarp0Fwht`): 4-way D-split (64 x 32 x 4 = 8,192 B), 64*M TGs.
        // FWHT-256 (`kNeedsWarp0Fwht`): 4-slice swizzled transpose (8,192 B) + stage[256] bf16 (512 B) = 8,704 B, 16*M TGs.
        return Binding::store_t::kNeedsWarp0Fwht
            ? qs_u32(Binding::in_t::kDSlice * 32 * 4 + 512)
            : qs_u32(Binding::in_t::kDSlice * 32 * 4);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE uint p1_swz_bank(uint d_local, uint ch) {
        return ch ^ (d_local & 31u) ^ ((d_local >> 5) << 1);
    }

    static QS_DEVICE QS_FORCEINLINE uint p2_swz_bank(uint d_local, uint b0) {
        return b0 ^ (d_local & 31u) ^ (d_local >> 5);
    }

    static QS_DEVICE QS_FORCEINLINE float combine_p1_smem(
        const threadgroup float* smem,
        uint d_local,
        uint simd_lid,
        float factor,
        float denom
    ) {
        const float v = metal::simd_sum(smem[d_local * 32u + p1_swz_bank(d_local, simd_lid)] * factor);
        return ::qs_hooks::QsSplitAttnRule::finish(v, denom);
    }

    static QS_DEVICE QS_FORCEINLINE float combine_p2_smem(
        const threadgroup float* smem,
        uint d_local,
        uint simd_lid,
        float denom
    ) {
        const float v = metal::simd_sum(smem[d_local * 32u + p2_swz_bank(d_local, simd_lid)]);
        return ::qs_hooks::QsSplitAttnRule::finish(v, denom);
    }
#endif

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) qs_smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename Binding::in_t Plan;
        typedef typename Binding::store_t Store;
        constexpr int kPlan = Plan::kPlan;
        constexpr int kD = Plan::kD;
        constexpr int kDSplits = Plan::kDSplits;
        constexpr int kDSlice = Plan::kDSlice;
        constexpr int kSg = Plan::kSg;
        constexpr int kPt = kDSlice / kSg; // 8
        constexpr int BN = 32;
        static_assert(kD == kDSplits * kDSlice, "kD must be divisible by kDSplits");
        static_assert(kDSlice == 64 && kSg == 8 && kPt == 8, "combine expects DSlice=64, Sg=8, Pt=8");

        const uint simd_gid = QS_HW_WARP_ID();
        const uint simd_lid = QS_HW_LANE_ID();
        const int head = int(QS_BLOCK_IDX_X());
        const int row = int(QS_BLOCK_IDX_Z());
        const int h_total = int(p.qs__op_h_total);
        const uint out_row = p.qs__op_out_row_off + uint(row);
        const uint out_total_rows = p.qs__op_out_total_rows;
        const uint q_stride = uint(tnx_fc_qsa_q_stride);
        const int gate_mode = tnx_fc_qsa_gate_mode;

        const device float* maxs = reinterpret_cast<const device float*>(b.qs__op_maxs);
        const device float* sums = reinterpret_cast<const device float*>(b.qs__op_sums);
        const size_t q_offset = size_t(row * h_total + head);

        if constexpr (!Store::kNeedsWarp0Fwht) {
            // ── oQ4e / Bf16Identity path: verbatim 4-way D-split (64 * M TGs, 8,192 B SMEM, 1 barrier) ──
            const int d_slice = int(QS_BLOCK_IDX_Y());
            const int d_base = d_slice * kDSlice;
            threadgroup float* smem = reinterpret_cast<threadgroup float*>(qs_smem);

            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

            if constexpr (kPlan == 1) {
                const device float* outs = reinterpret_cast<const device float*>(b.qs__op_outs);
                const size_t c0 = q_offset * size_t(BN);

                const uint lane_hi = simd_lid >> 4;
                const uint d4 = simd_lid & 15u;
                const uint ch0 = simd_gid * 2u + lane_hi;
                const uint ch1 = 16u + simd_gid * 2u + lane_hi;
                const device float4* outs4 = reinterpret_cast<const device float4*>(
                    outs + q_offset * size_t(BN * kD) + size_t(d_base));
                const float4 v0 = outs4[ch0 * uint(kD / 4) + d4];
                const float4 v1 = outs4[ch1 * uint(kD / 4) + d4];

                const float max_score = maxs[c0 + simd_lid];
                const float sum_lane = sums[c0 + simd_lid];
                const float new_max = qs_simd_max_nan_f32(max_score);
                const float factor = metal::fast::exp(max_score - new_max);
                // `sum_exp` is bounded by `n_keys <= 16384` (never overflows); `0` returns `0` and `NaN` propagates via `finish`.
                const float sum_exp = metal::simd_sum(sum_lane * factor);

                const uint dl0 = d4 * 4u;
                smem[(dl0 + 0u) * 32u + p1_swz_bank(dl0 + 0u, ch0)] = v0.x;
                smem[(dl0 + 1u) * 32u + p1_swz_bank(dl0 + 1u, ch0)] = v0.y;
                smem[(dl0 + 2u) * 32u + p1_swz_bank(dl0 + 2u, ch0)] = v0.z;
                smem[(dl0 + 3u) * 32u + p1_swz_bank(dl0 + 3u, ch0)] = v0.w;
                smem[(dl0 + 0u) * 32u + p1_swz_bank(dl0 + 0u, ch1)] = v1.x;
                smem[(dl0 + 1u) * 32u + p1_swz_bank(dl0 + 1u, ch1)] = v1.y;
                smem[(dl0 + 2u) * 32u + p1_swz_bank(dl0 + 2u, ch1)] = v1.z;
                smem[(dl0 + 3u) * 32u + p1_swz_bank(dl0 + 3u, ch1)] = v1.w;
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                const uint d_sg = simd_gid * uint(kPt);
                o0 = combine_p1_smem(smem, d_sg + 0u, simd_lid, factor, sum_exp);
                o1 = combine_p1_smem(smem, d_sg + 1u, simd_lid, factor, sum_exp);
                o2 = combine_p1_smem(smem, d_sg + 2u, simd_lid, factor, sum_exp);
                o3 = combine_p1_smem(smem, d_sg + 3u, simd_lid, factor, sum_exp);
                o4 = combine_p1_smem(smem, d_sg + 4u, simd_lid, factor, sum_exp);
                o5 = combine_p1_smem(smem, d_sg + 5u, simd_lid, factor, sum_exp);
                o6 = combine_p1_smem(smem, d_sg + 6u, simd_lid, factor, sum_exp);
                o7 = combine_p1_smem(smem, d_sg + 7u, simd_lid, factor, sum_exp);
            } else {
                constexpr int kBlocks = Plan::kBlocks;
                static_assert(kBlocks == 4 * BN, "Plan 2 combine expects kBlocks == 128");
                const device bfloat* partials = reinterpret_cast<const device bfloat*>(b.qs__op_partials);
                const device bfloat* partials_base = partials + q_offset * size_t(kBlocks * kD) + size_t(d_base);
                const device float* sp = sums + q_offset * size_t(kBlocks);
                const device float* mp = maxs + q_offset * size_t(kBlocks);

                float max_score = -metal::numeric_limits<float>::max();
                #pragma clang loop unroll(full)
                for (int bi = 0; bi < kBlocks / BN; ++bi) {
                    max_score = qs_max_nan_f32(max_score, mp[simd_lid + uint(BN * bi)]);
                }
                max_score = qs_simd_max_nan_f32(max_score);

                const float f0 = metal::fast::exp(mp[simd_lid + 0u * uint(BN)] - max_score);
                const float f1 = metal::fast::exp(mp[simd_lid + 1u * uint(BN)] - max_score);
                const float f2 = metal::fast::exp(mp[simd_lid + 2u * uint(BN)] - max_score);
                const float f3 = metal::fast::exp(mp[simd_lid + 3u * uint(BN)] - max_score);
                float sum_exp = 0.0f;
                sum_exp += f0 * sp[simd_lid + 0u * uint(BN)];
                sum_exp += f1 * sp[simd_lid + 1u * uint(BN)];
                sum_exp += f2 * sp[simd_lid + 2u * uint(BN)];
                sum_exp += f3 * sp[simd_lid + 3u * uint(BN)];
                sum_exp = metal::simd_sum(sum_exp);

                const uint d0 = simd_lid * 2u;
                const uint d1 = d0 + 1u;
                #pragma clang loop unroll(full)
                for (uint u = 0u; u < 4u; ++u) {
                    const uint b0 = simd_gid + 8u * u;
                    const ushort b0_u16 = ushort(b0);
                    const float fu0 = metal::simd_shuffle(f0, b0_u16);
                    const float fu1 = metal::simd_shuffle(f1, b0_u16);
                    const float fu2 = metal::simd_shuffle(f2, b0_u16);
                    const float fu3 = metal::simd_shuffle(f3, b0_u16);
                    const device bfloat* pp = partials_base + (b0 * uint(kD) + d0);
                    const bfloat2 v0 = *reinterpret_cast<const device bfloat2*>(pp + uint(0 * BN * kD));
                    const bfloat2 v1 = *reinterpret_cast<const device bfloat2*>(pp + uint(1 * BN * kD));
                    const bfloat2 v2 = *reinterpret_cast<const device bfloat2*>(pp + uint(2 * BN * kD));
                    const bfloat2 v3 = *reinterpret_cast<const device bfloat2*>(pp + uint(3 * BN * kD));
                    float a0 = 0.0f;
                    float a1 = 0.0f;
                    a0 += fu0 * float(v0.x);
                    a1 += fu0 * float(v0.y);
                    a0 += fu1 * float(v1.x);
                    a1 += fu1 * float(v1.y);
                    a0 += fu2 * float(v2.x);
                    a1 += fu2 * float(v2.y);
                    a0 += fu3 * float(v3.x);
                    a1 += fu3 * float(v3.y);
                    smem[d0 * 32u + p2_swz_bank(d0, b0)] = a0;
                    smem[d1 * 32u + p2_swz_bank(d1, b0)] = a1;
                }
                metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                const uint d_sg = simd_gid * uint(kPt);
                o0 = combine_p2_smem(smem, d_sg + 0u, simd_lid, sum_exp);
                o1 = combine_p2_smem(smem, d_sg + 1u, simd_lid, sum_exp);
                o2 = combine_p2_smem(smem, d_sg + 2u, simd_lid, sum_exp);
                o3 = combine_p2_smem(smem, d_sg + 3u, simd_lid, sum_exp);
                o4 = combine_p2_smem(smem, d_sg + 4u, simd_lid, sum_exp);
                o5 = combine_p2_smem(smem, d_sg + 5u, simd_lid, sum_exp);
                o6 = combine_p2_smem(smem, d_sg + 6u, simd_lid, sum_exp);
                o7 = combine_p2_smem(smem, d_sg + 7u, simd_lid, sum_exp);
            }

            if (simd_lid == 0u) {
                (void)out_total_rows;
                const uint d_col = uint(d_base) + simd_gid * uint(kPt);
                const size_t g_base = ::qs_hooks::QsaUnifiedGateHelper::gate_base_offset(
                    uint(head), out_row, q_stride, gate_mode) + size_t(d_col);
                const size_t o_base = (size_t(out_row) * size_t(h_total) + size_t(head)) * size_t(kD) + size_t(d_col);
                const device bfloat* gate = reinterpret_cast<const device bfloat*>(b.qs__op_gate_in);
                device bfloat* out = reinterpret_cast<device bfloat*>(b.qs__op_out);
                const metal::vec<bfloat, 4> g0 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(gate + g_base);
                const metal::vec<bfloat, 4> g1 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(gate + g_base + 4u);
                *reinterpret_cast<device metal::vec<bfloat, 4>*>(out + o_base) = metal::vec<bfloat, 4>(
                    ::qs_hooks::QsaUnifiedGateHelper::apply_gate_bf16(bfloat(o0), g0[0], gate_mode),
                    ::qs_hooks::QsaUnifiedGateHelper::apply_gate_bf16(bfloat(o1), g0[1], gate_mode),
                    ::qs_hooks::QsaUnifiedGateHelper::apply_gate_bf16(bfloat(o2), g0[2], gate_mode),
                    ::qs_hooks::QsaUnifiedGateHelper::apply_gate_bf16(bfloat(o3), g0[3], gate_mode));
                *reinterpret_cast<device metal::vec<bfloat, 4>*>(out + o_base + 4u) = metal::vec<bfloat, 4>(
                    ::qs_hooks::QsaUnifiedGateHelper::apply_gate_bf16(bfloat(o4), g1[0], gate_mode),
                    ::qs_hooks::QsaUnifiedGateHelper::apply_gate_bf16(bfloat(o5), g1[1], gate_mode),
                    ::qs_hooks::QsaUnifiedGateHelper::apply_gate_bf16(bfloat(o6), g1[2], gate_mode),
                    ::qs_hooks::QsaUnifiedGateHelper::apply_gate_bf16(bfloat(o7), g1[3], gate_mode));
            }
        } else {
            // ── HINT8 / HINT4L path: full-head D=256 combine (16 * M TGs, 8,704 B SMEM) + Warp-0 FWHT256 ──
            // Uses the EXACT same 4-slice swizzled `metal::simd_sum` reduction order and coalesced
            // `float4`/`bfloat2` loads as `AttnOq4eDenseSdpaCombineCore` (Rule O1: 0-ULP match vs
            // `encodeOq4eDenseSdpaGate` + `encodeAttnGateMulRot`/`encodeAttnGateMulQuantPrefill`!).
            threadgroup float* smem = reinterpret_cast<threadgroup float*>(qs_smem);
            threadgroup bfloat* stage = reinterpret_cast<threadgroup bfloat*>(qs_smem + uint(kDSlice * 32 * 4));
            const uint d_sg = simd_gid * uint(kPt);

            if constexpr (kPlan == 1) {
                const device float* outs = reinterpret_cast<const device float*>(b.qs__op_outs);
                const size_t c0 = q_offset * size_t(BN);
                const float max_score = maxs[c0 + simd_lid];
                const float sum_lane = sums[c0 + simd_lid];
                const float new_max = qs_simd_max_nan_f32(max_score);
                const float factor = metal::fast::exp(max_score - new_max);
                // `sum_exp` is bounded by `n_keys <= 16384` (never overflows); `0` returns `0` and `NaN` propagates via `finish`.
                const float sum_exp = metal::simd_sum(sum_lane * factor);

                const uint lane_hi = simd_lid >> 4;
                const uint d4 = simd_lid & 15u;
                const uint ch0 = simd_gid * 2u + lane_hi;
                const uint ch1 = 16u + simd_gid * 2u + lane_hi;
                const uint dl0 = d4 * 4u;
                const device float* outs_q = outs + q_offset * size_t(BN * kD);

                for (uint d_slice = 0u; d_slice < uint(kDSplits); ++d_slice) {
                    const uint d_base = d_slice * uint(kDSlice);
                    const device float4* outs4 = reinterpret_cast<const device float4*>(outs_q + size_t(d_base));
                    const float4 v0 = outs4[ch0 * uint(kD / 4) + d4];
                    const float4 v1 = outs4[ch1 * uint(kD / 4) + d4];

                    smem[(dl0 + 0u) * 32u + p1_swz_bank(dl0 + 0u, ch0)] = v0.x;
                    smem[(dl0 + 1u) * 32u + p1_swz_bank(dl0 + 1u, ch0)] = v0.y;
                    smem[(dl0 + 2u) * 32u + p1_swz_bank(dl0 + 2u, ch0)] = v0.z;
                    smem[(dl0 + 3u) * 32u + p1_swz_bank(dl0 + 3u, ch0)] = v0.w;
                    smem[(dl0 + 0u) * 32u + p1_swz_bank(dl0 + 0u, ch1)] = v1.x;
                    smem[(dl0 + 1u) * 32u + p1_swz_bank(dl0 + 1u, ch1)] = v1.y;
                    smem[(dl0 + 2u) * 32u + p1_swz_bank(dl0 + 2u, ch1)] = v1.z;
                    smem[(dl0 + 3u) * 32u + p1_swz_bank(dl0 + 3u, ch1)] = v1.w;
                    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                    const float o0 = combine_p1_smem(smem, d_sg + 0u, simd_lid, factor, sum_exp);
                    const float o1 = combine_p1_smem(smem, d_sg + 1u, simd_lid, factor, sum_exp);
                    const float o2 = combine_p1_smem(smem, d_sg + 2u, simd_lid, factor, sum_exp);
                    const float o3 = combine_p1_smem(smem, d_sg + 3u, simd_lid, factor, sum_exp);
                    const float o4 = combine_p1_smem(smem, d_sg + 4u, simd_lid, factor, sum_exp);
                    const float o5 = combine_p1_smem(smem, d_sg + 5u, simd_lid, factor, sum_exp);
                    const float o6 = combine_p1_smem(smem, d_sg + 6u, simd_lid, factor, sum_exp);
                    const float o7 = combine_p1_smem(smem, d_sg + 7u, simd_lid, factor, sum_exp);
                    if (simd_lid == 0u) {
                        const uint d_col = d_base + d_sg;
                        *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(stage + d_col) =
                            metal::vec<bfloat, 4>(bfloat(o0), bfloat(o1), bfloat(o2), bfloat(o3));
                        *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(stage + d_col + 4u) =
                            metal::vec<bfloat, 4>(bfloat(o4), bfloat(o5), bfloat(o6), bfloat(o7));
                    }
                    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            } else {
                constexpr int kBlocks = Plan::kBlocks;
                static_assert(kBlocks == 4 * BN, "Plan 2 combine expects kBlocks == 128");
                const device bfloat* partials = reinterpret_cast<const device bfloat*>(b.qs__op_partials);
                const device bfloat* partials_q = partials + q_offset * size_t(kBlocks * kD);
                const device float* sp = sums + q_offset * size_t(kBlocks);
                const device float* mp = maxs + q_offset * size_t(kBlocks);

                float max_score = -metal::numeric_limits<float>::max();
                #pragma clang loop unroll(full)
                for (int bi = 0; bi < kBlocks / BN; ++bi) {
                    max_score = qs_max_nan_f32(max_score, mp[simd_lid + uint(BN * bi)]);
                }
                max_score = qs_simd_max_nan_f32(max_score);

                const float f0 = metal::fast::exp(mp[simd_lid + 0u * uint(BN)] - max_score);
                const float f1 = metal::fast::exp(mp[simd_lid + 1u * uint(BN)] - max_score);
                const float f2 = metal::fast::exp(mp[simd_lid + 2u * uint(BN)] - max_score);
                const float f3 = metal::fast::exp(mp[simd_lid + 3u * uint(BN)] - max_score);
                float sum_exp = 0.0f;
                sum_exp += f0 * sp[simd_lid + 0u * uint(BN)];
                sum_exp += f1 * sp[simd_lid + 1u * uint(BN)];
                sum_exp += f2 * sp[simd_lid + 2u * uint(BN)];
                sum_exp += f3 * sp[simd_lid + 3u * uint(BN)];
                sum_exp = metal::simd_sum(sum_exp);

                const uint d0 = simd_lid * 2u;
                const uint d1 = d0 + 1u;

                for (uint d_slice = 0u; d_slice < uint(kDSplits); ++d_slice) {
                    const uint d_base = d_slice * uint(kDSlice);
                    const device bfloat* partials_base = partials_q + size_t(d_base);
                    #pragma clang loop unroll(full)
                    for (uint u = 0u; u < 4u; ++u) {
                        const uint b0 = simd_gid + 8u * u;
                        const ushort b0_u16 = ushort(b0);
                        const float fu0 = metal::simd_shuffle(f0, b0_u16);
                        const float fu1 = metal::simd_shuffle(f1, b0_u16);
                        const float fu2 = metal::simd_shuffle(f2, b0_u16);
                        const float fu3 = metal::simd_shuffle(f3, b0_u16);
                        const device bfloat* pp = partials_base + (b0 * uint(kD) + d0);
                        const bfloat2 v0 = *reinterpret_cast<const device bfloat2*>(pp + uint(0 * BN * kD));
                        const bfloat2 v1 = *reinterpret_cast<const device bfloat2*>(pp + uint(1 * BN * kD));
                        const bfloat2 v2 = *reinterpret_cast<const device bfloat2*>(pp + uint(2 * BN * kD));
                        const bfloat2 v3 = *reinterpret_cast<const device bfloat2*>(pp + uint(3 * BN * kD));
                        float a0 = 0.0f;
                        float a1 = 0.0f;
                        a0 += fu0 * float(v0.x);
                        a1 += fu0 * float(v0.y);
                        a0 += fu1 * float(v1.x);
                        a1 += fu1 * float(v1.y);
                        a0 += fu2 * float(v2.x);
                        a1 += fu2 * float(v2.y);
                        a0 += fu3 * float(v3.x);
                        a1 += fu3 * float(v3.y);
                        smem[d0 * 32u + p2_swz_bank(d0, b0)] = a0;
                        smem[d1 * 32u + p2_swz_bank(d1, b0)] = a1;
                    }
                    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

                    const float o0 = combine_p2_smem(smem, d_sg + 0u, simd_lid, sum_exp);
                    const float o1 = combine_p2_smem(smem, d_sg + 1u, simd_lid, sum_exp);
                    const float o2 = combine_p2_smem(smem, d_sg + 2u, simd_lid, sum_exp);
                    const float o3 = combine_p2_smem(smem, d_sg + 3u, simd_lid, sum_exp);
                    const float o4 = combine_p2_smem(smem, d_sg + 4u, simd_lid, sum_exp);
                    const float o5 = combine_p2_smem(smem, d_sg + 5u, simd_lid, sum_exp);
                    const float o6 = combine_p2_smem(smem, d_sg + 6u, simd_lid, sum_exp);
                    const float o7 = combine_p2_smem(smem, d_sg + 7u, simd_lid, sum_exp);
                    if (simd_lid == 0u) {
                        const uint d_col = d_base + d_sg;
                        *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(stage + d_col) =
                            metal::vec<bfloat, 4>(bfloat(o0), bfloat(o1), bfloat(o2), bfloat(o3));
                        *reinterpret_cast<threadgroup metal::vec<bfloat, 4>*>(stage + d_col + 4u) =
                            metal::vec<bfloat, 4>(bfloat(o4), bfloat(o5), bfloat(o6), bfloat(o7));
                    }
                    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
                }
            }

            if (simd_gid == 0u) {
                const uint k_local = simd_lid * 8u;
                const metal::vec<bfloat, 4> av0 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(stage + k_local);
                const metal::vec<bfloat, 4> av1 = *reinterpret_cast<const threadgroup metal::vec<bfloat, 4>*>(stage + k_local + 4u);
                Store::apply_sg8(b, uint(head), out_row, out_total_rows, simd_lid, q_stride, gate_mode, av0, av1);
            }
        }
#else
        (void)b;
        (void)p;
        (void)qs_smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_QSA_DENSE_SDPA_UNIFIED_CORE_QKH_HPP
