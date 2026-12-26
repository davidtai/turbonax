// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 MoE Softmax Router Core (`MoeRouterSoftmaxCore`) and swappable hooks.
//
// Exact 0-ULP equivalence with `mlxserve_moe_router_softmax` (`L29`: `TOUT=bfloat16, NE=256, NK=8,
// TG=256, NORM=1`) and `mlxserve_moe_router_softmax_gate` (`L12`: adds `GK=2048` shared-expert
// gate dot product on simdgroups 1..7 in parallel with simdgroup 0's softmax + top-K selection):
//   - Single 256-thread TG per row: Grid `(1, M, 1)`, TG `(256, 1, 1)`
//   - Exact MLX `softmax_single_row` reduction tree (`VT = (NE+3)/4 = 64`, `SIMDS = 2`) with
//     `metal::fast::exp` matching stock MLX softmax.h
//   - Exact K=8 rounds of register max-then-mask where equal BF16-rounded probabilities go to the
//     highest index as in stock MLX (packed uint key `((bf16_bits + 1) << 8) | idx`, clamped to
//     `NE - 1` for all-NaN / all--inf safety) using scalar SSA lanes (`0` allocas!)
//   - Exact per-expert `bfloat` probability rounding before ascending `bfloat`-rounded top-K sum
//     and `bfloat`-rounded denominator division
//   - Zero scalar params (buffer layout matches v1 3-buffer / 6-buffer signatures exactly)
//   - Zero stack allocas (`allocas = 0`), zero outlined helpers, `.mlx_safe`.
//
// Decomposed KGDAG slots (zero direct buffer accesses in core):
//   1. `Binding::in_t` mid      (`RouterLogitsBf16Loader` or `RouterLogitsAndGateBf16Loader`)
//   2. `Binding::in_t` epilogue (`NoSharedGateHook` or `SharedGateDotHook` via `QsChain`)
//   3. `Binding::store_t`       (`RouterTopkStore` or `RouterTopkGateStore`)

#ifndef QS_MOE_ROUTER_SOFTMAX_CORE_QKH_HPP
#define QS_MOE_ROUTER_SOFTMAX_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

#ifndef TNX_SUPPORTED_EXPERTS
#error "TNX_SUPPORTED_EXPERTS must be defined by turbonax-fusion-gen from graphs.SUPPORTED_EXPERTS"
#endif
#ifndef TNX_SUPPORTED_TOPK
#error "TNX_SUPPORTED_TOPK must be defined by turbonax-fusion-gen from graphs.SUPPORTED_TOPK"
#endif
#ifndef TNX_SUPPORTED_K_OUT
#error "TNX_SUPPORTED_K_OUT must be defined by turbonax-fusion-gen from graphs.SUPPORTED_K_OUT"
#endif

static_assert(TNX_SUPPORTED_EXPERTS == 256, "MoeRouterSoftmaxCore requires NE == 256 (TG == 256, EPL == 8)");
static_assert(TNX_SUPPORTED_TOPK == 8, "MoeRouterSoftmaxCore requires NK == 8 (<= 32)");
static_assert(TNX_SUPPORTED_K_OUT >= 1 && TNX_SUPPORTED_K_OUT <= 65536, "MoeRouterSoftmaxCore requires GK in 1..65536");

namespace qs_hooks {

struct RouterLogitsBf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR qs_u32 kExperts = TNX_SUPPORTED_EXPERTS;
    QS_STATIC_CONSTEXPR qs_u32 kTopK = TNX_SUPPORTED_TOPK;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_logits[(size_t)ctx.row_idx * (size_t)kExperts + (size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_logit(QS_CONST_REF(Bindings) b, size_t rbase, uint e) {
        const constant bfloat* logits = reinterpret_cast<const constant bfloat*>(b.qs__op_logits);
        return float(logits[rbase + e]);
    }
#endif
};

struct RouterLogitsAndGateBf16Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR qs_u32 kExperts = TNX_SUPPORTED_EXPERTS;
    QS_STATIC_CONSTEXPR qs_u32 kTopK = TNX_SUPPORTED_TOPK;
    QS_STATIC_CONSTEXPR qs_u32 kGateK = TNX_SUPPORTED_K_OUT;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        return qs_bf16_to_f32(ctx.qs__op_logits[(size_t)ctx.row_idx * (size_t)kExperts + (size_t)ctx.col_idx]);
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_logit(QS_CONST_REF(Bindings) b, size_t rbase, uint e) {
        const constant bfloat* logits = reinterpret_cast<const constant bfloat*>(b.qs__op_logits);
        return float(logits[rbase + e]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_gx(QS_CONST_REF(Bindings) b, size_t xbase, uint k) {
        const device bfloat* gx = reinterpret_cast<const device bfloat*>(b.qs__op_gx);
        return float(gx[xbase + k]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_gw(QS_CONST_REF(Bindings) b, uint k) {
        const constant bfloat* gw = reinterpret_cast<const constant bfloat*>(b.qs__op_gw);
        return float(gw[k]);
    }
#endif
};

/// Swappable gate policy hook (`.in.epilogue` via `QsChain`): plain softmax router (`L29`).
struct NoSharedGateHook {
    QS_STATIC_CONSTEXPR bool HAS_GATE = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Loader, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void compute_gate_partial(
        QS_CONST_REF(Bindings) b,
        uint row,
        uint tid,
        uint sg,
        uint lane,
        threadgroup float* gp
    ) {
        (void)b;
        (void)row;
        (void)tid;
        (void)sg;
        (void)lane;
        (void)gp;
    }

    template <typename Store, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void finalize_gate(
        QS_CONST_REF(Bindings) b,
        uint row,
        uint tid,
        threadgroup float* gp
    ) {
        (void)b;
        (void)row;
        (void)tid;
        (void)gp;
    }
#endif
};

/// Swappable gate policy hook (`.in.epilogue` via `QsChain`): fused shared-expert gate dot (`L12`).
/// Simdgroups 1..7 (`tid >= 32`) compute the dot product in parallel with simdgroup 0's selection.
struct SharedGateDotHook {
    QS_STATIC_CONSTEXPR bool HAS_GATE = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Loader, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void compute_gate_partial(
        QS_CONST_REF(Bindings) b,
        uint row,
        uint tid,
        uint sg,
        uint lane,
        threadgroup float* gp
    ) {
        constexpr uint GK = Loader::kGateK;
        constexpr uint TG = 256u;
        static_assert(TG >= 64u, "SharedGateDotHook requires TG >= 64 (at least 1 spare simdgroup)");
        if (tid >= 32u) {
            const size_t xbase = (size_t)row * (size_t)GK;
            float ga = 0.0f;
            for (uint k = tid - 32u; k < GK; k += (TG - 32u)) {
                ga += Loader::load_gx(b, xbase, k) * Loader::load_gw(b, k);
            }
            ga = metal::simd_sum(ga);
            if (lane == 0u) gp[sg] = ga;
        }
    }

    template <typename Store, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void finalize_gate(
        QS_CONST_REF(Bindings) b,
        uint row,
        uint tid,
        threadgroup float* gp
    ) {
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (tid == 0u) {
            // Exact ascending gp[1..7] fold matching v1 router_gate_store.metal.
            float gt = 0.0f;
            gt += gp[1];
            gt += gp[2];
            gt += gp[3];
            gt += gp[4];
            gt += gp[5];
            gt += gp[6];
            gt += gp[7];
            Store::store_gate(b, row, static_cast<bfloat>(gt));
        }
    }
#endif
};

struct RouterTopkStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_scores[(size_t)ctx.row_idx * (size_t)TNX_SUPPORTED_TOPK + (size_t)ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_topk(
        QS_CONST_REF(Bindings) b,
        uint row,
        uint lane,
        uint myidx,
        bfloat w_bf
    ) {
        device bfloat* scores = reinterpret_cast<device bfloat*>(b.qs__op_scores);
        const size_t obase = (size_t)row * (size_t)TNX_SUPPORTED_TOPK + (size_t)lane;
        b.qs__op_inds[obase] = myidx;
        scores[obase] = w_bf;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_gate(QS_CONST_REF(Bindings) b, uint row, bfloat g_bf) {
        (void)b;
        (void)row;
        (void)g_bf;
    }
#endif
};

struct RouterTopkGateStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_scores[(size_t)ctx.row_idx * (size_t)TNX_SUPPORTED_TOPK + (size_t)ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_topk(
        QS_CONST_REF(Bindings) b,
        uint row,
        uint lane,
        uint myidx,
        bfloat w_bf
    ) {
        device bfloat* scores = reinterpret_cast<device bfloat*>(b.qs__op_scores);
        const size_t obase = (size_t)row * (size_t)TNX_SUPPORTED_TOPK + (size_t)lane;
        b.qs__op_inds[obase] = myidx;
        scores[obase] = w_bf;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_gate(QS_CONST_REF(Bindings) b, uint row, bfloat g_bf) {
        device bfloat* glogit = reinterpret_cast<device bfloat*>(b.qs__op_glogit);
        glogit[row] = g_bf;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename T>
struct qs_mrs_unwrap_in {
    typedef T loader_t;
    typedef ::qs_hooks::NoSharedGateHook gate_t;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_mrs_unwrap_in<::QsChain<Pro, Mid, Epi>> {
    typedef Mid loader_t;
    typedef Epi gate_t;
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
static QS_DEVICE QS_FORCEINLINE uint qs_router_bf16_prob_key(float prob, uint idx) {
    const ushort bits = as_type<ushort>(static_cast<bfloat>(prob));
    return ((uint(bits) + 1u) << 8u) | idx;
}
#endif

struct MoeRouterSoftmaxCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        // rk[256] (1024 B) + optional gp[8] (32 B) = 1024 B (plain) / 1056 B (gate).
        // Top-K selection indices stay in lane registers (no sel[8] smem or simdgroup_barrier).
        return qs_mrs_unwrap_in<typename Binding::in_t>::gate_t::HAS_GATE ? 1056u : 1024u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename qs_mrs_unwrap_in<typename Binding::in_t>::loader_t Loader;
        typedef typename qs_mrs_unwrap_in<typename Binding::in_t>::gate_t GateHook;
        typedef typename Binding::store_t Store;
        (void)p;

        constexpr uint NE = Loader::kExperts;
        constexpr uint NK = Loader::kTopK;
        constexpr uint TG = 256u;
        constexpr int VT = (int(NE) + 3) / 4;
        constexpr int SIMDS = (VT + 31) / 32;
        static_assert(NE == 256u && NK == 8u && TG == 256u, "MoeRouterSoftmaxCore requires NE=256, NK=8, TG=256");
        static_assert(SIMDS == 2, "softmax virtual simdgroup count must equal 2 for NE=256");
        static_assert(smem_bytes<Binding>() <= 16384u, "MoeRouterSoftmaxCore SMEM exceeds 16 KiB");

        const uint row = QS_BLOCK_IDX_Y();
        const uint sg = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID() & 31u;
        const uint tid = sg * 32u + lane;

        threadgroup float* rk = reinterpret_cast<threadgroup float*>(smem);
        threadgroup float* gp = reinterpret_cast<threadgroup float*>(smem + NE * 4u);

        const size_t rbase = (size_t)row * (size_t)NE;
        if (tid < NE) {
            rk[tid] = Loader::load_logit(b, rbase, tid);
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        GateHook::template compute_gate_partial<Loader>(b, row, tid, sg, lane, gp);

        if (tid < 32u) {
            // Load the 256 logits ONCE into two float4 registers per lane (8 experts/lane).
            // Preserves exact MLX softmax_single_row reduction tree (VT=64, SIMDS=2, 4 consecutive
            // experts per virtual thread) AND reuses the same register values for K=8 top-K selection.
            const threadgroup float4* rk4 = reinterpret_cast<const threadgroup float4*>(rk);
            float4 v0 = rk4[lane];
            float4 v1 = rk4[32u + lane];

            float m0g = -INFINITY;
            m0g = metal::max(m0g, v0.x);
            m0g = metal::max(m0g, v0.y);
            m0g = metal::max(m0g, v0.z);
            m0g = metal::max(m0g, v0.w);
            const float mg0 = metal::simd_max(m0g);

            float m1g = -INFINITY;
            m1g = metal::max(m1g, v1.x);
            m1g = metal::max(m1g, v1.y);
            m1g = metal::max(m1g, v1.z);
            m1g = metal::max(m1g, v1.w);
            const float mg1 = metal::simd_max(m1g);

            const float lane_max = (lane == 0u) ? mg0 : ((lane == 1u) ? mg1 : -INFINITY);
            const float smax = metal::simd_max(lane_max);

            const float4 e0 = float4(
                metal::fast::exp(v0.x - smax),
                metal::fast::exp(v0.y - smax),
                metal::fast::exp(v0.z - smax),
                metal::fast::exp(v0.w - smax));
            float acc0 = 0.0f;
            acc0 += e0.x;
            acc0 += e0.y;
            acc0 += e0.z;
            acc0 += e0.w;
            const float pg0 = metal::simd_sum(acc0);

            const float4 e1 = float4(
                metal::fast::exp(v1.x - smax),
                metal::fast::exp(v1.y - smax),
                metal::fast::exp(v1.z - smax),
                metal::fast::exp(v1.w - smax));
            float acc1 = 0.0f;
            acc1 += e1.x;
            acc1 += e1.y;
            acc1 += e1.z;
            acc1 += e1.w;
            const float pg1 = metal::simd_sum(acc1);

            const float lane_sum = (lane == 0u) ? pg0 : ((lane == 1u) ? pg1 : 0.0f);
            const float snorm = 1.0f / metal::simd_sum(lane_sum);
            const bool fin_norm = metal::isfinite(snorm);

            // Exact K=8 top-K on BF16-rounded probabilities with highest-index tie-break matching
            // stock MLX 0.33.0 (`quicksilver-ai/qwen4#31`): packed key `((bf16_bits + 1) << 8) | idx`
            // performs 1 `simd_max(uint)` per round (0 allocas, 0 second exp, 0 SMEM reload).
            const uint base0 = lane * 4u;
            const uint base1 = 128u + base0;
            uint4 k0 = uint4(
                qs_router_bf16_prob_key(e0.x * snorm, base0 + 0u),
                qs_router_bf16_prob_key(e0.y * snorm, base0 + 1u),
                qs_router_bf16_prob_key(e0.z * snorm, base0 + 2u),
                qs_router_bf16_prob_key(e0.w * snorm, base0 + 3u));
            uint4 k1 = uint4(
                qs_router_bf16_prob_key(e1.x * snorm, base1 + 0u),
                qs_router_bf16_prob_key(e1.y * snorm, base1 + 1u),
                qs_router_bf16_prob_key(e1.z * snorm, base1 + 2u),
                qs_router_bf16_prob_key(e1.w * snorm, base1 + 3u));

            uint mykey = 0u;
            for (uint r = 0u; r < NK; ++r) {
                const uint4 m = metal::max(k0, k1);
                const uint best = metal::simd_max(metal::max(metal::max(m.x, m.y), metal::max(m.z, m.w)));
                k0 = metal::select(k0, uint4(0u), k0 == best);
                k1 = metal::select(k1, uint4(0u), k1 == best);
                if (lane == r) mykey = best;
            }

            const uint myidx = fin_norm ? (mykey & 255u) : (NE - 1u);
            float w = 0.0f;
            if (lane < NK) {
                w = fin_norm
                    ? float(as_type<bfloat>(ushort((mykey >> 8u) - 1u)))
                    : float(static_cast<bfloat>(metal::fast::exp(rk[myidx] - smax) * snorm));
            }
            // Ascending bf16-rounded sum matching MLX row_reduce_small + divide by bf16(tot).
            float tot = 0.0f;
            for (uint j = 0u; j < NK; ++j) {
                tot = float(static_cast<bfloat>(metal::simd_shuffle(w, ushort(j)) + tot));
            }
            w = w / float(static_cast<bfloat>(tot));

            if (lane < NK) {
                Store::store_topk(b, row, lane, myidx, static_cast<bfloat>(w));
            }
        }

        GateHook::template finalize_gate<Store>(b, row, tid, gp);
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_MOE_ROUTER_SOFTMAX_CORE_QKH_HPP
