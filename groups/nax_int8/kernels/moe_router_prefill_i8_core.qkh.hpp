// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 Prefill INT8 MoE Router Cores and swappable Split-K policy hooks.
//
// Exact 0-ULP equivalence with v1 `src/w8a8/hint8_moe_fused.metal`:
//   - `L132` (`MODE 35`): `tnx_moe_router_topk_gate_prefill_i8`
//     (`TOUT=bfloat16, K=2048, E=256, NK=8, BM_T=32, NSG_T=8`, NAX matmul2d + rotated shared gate dot
//     + chunked 16-row SMEM FP32 softmax + top-8 + FP32 renorm; 16,384 B SMEM; 0 allocas).
//   - `L300` / `L751` (`MODE 51`): `tnx_moe_router_splitn_gemm_i8`
//     (`K=2048, E=256, BM_T=32, BN_T=32, NSG_T=4, SPLIT_K in {1, 4}`, NAX matmul2d -> L2-resident
//     FP32 LOGITS `[M, E]` or `[SPLIT_K, M, E]`; 2,048 B / 512 B SMEM; 0 allocas).
//   - `L301` / `L752` (`MODE 52`): `tnx_moe_router_splitn_softmax_i8`
//     (`TOUT=bfloat16, K=2048, E=256, NK=8, SPLIT_K in {1, 4}`, 1-SG/token TG=32, shared gate dot +
//     fixed-order SPLIT_K fold + exact same FP32 softmax/top-8/renorm helper as L132; 0 B SMEM; 0 allocas).

#ifndef QS_MOE_ROUTER_PREFILL_I8_CORE_QKH_HPP
#define QS_MOE_ROUTER_PREFILL_I8_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>
#endif

#ifndef TNX_SUPPORTED_K_OUT
#error "TNX_SUPPORTED_K_OUT must be defined by turbonax-fusion-gen from graphs.SUPPORTED_K_OUT"
#endif
#ifndef TNX_SUPPORTED_EXPERTS
#error "TNX_SUPPORTED_EXPERTS must be defined by turbonax-fusion-gen from graphs.SUPPORTED_EXPERTS"
#endif
#ifndef TNX_PREFILL_ROUTER_TOPK
#error "TNX_PREFILL_ROUTER_TOPK must be defined by turbonax-fusion-gen from graphs.PREFILL_ROUTER_TOPK"
#endif
#ifndef TNX_PREFILL_ROUTER_FG
#error "TNX_PREFILL_ROUTER_FG must be defined by turbonax-fusion-gen from graphs.PREFILL_ROUTER_FG"
#endif

static_assert(TNX_PREFILL_ROUTER_FG == 256, "Prefill router i8 requires FG == 256");
static_assert(
    TNX_SUPPORTED_K_OUT >= TNX_PREFILL_ROUTER_FG && (TNX_SUPPORTED_K_OUT % TNX_PREFILL_ROUTER_FG) == 0,
    "Prefill router i8 requires K >= 256 and K % 256 == 0"
);
static_assert(
    TNX_SUPPORTED_EXPERTS >= TNX_PREFILL_ROUTER_TOPK && TNX_SUPPORTED_EXPERTS <= 256,
    "Prefill router i8 requires NK <= E <= 256"
);
static_assert(
    TNX_PREFILL_ROUTER_TOPK >= 1 && TNX_PREFILL_ROUTER_TOPK <= 16,
    "Prefill router i8 requires NK in 1..16"
);

namespace qs_hooks {

/// Swappable Split-K policy hooks (`.in` epilogue via `QsChain`) shared across MODE 51 and MODE 52.
struct SplitK1PolicyHook {
    QS_STATIC_CONSTEXPR int kSplitK = 1;
};

struct SplitK4PolicyHook {
    QS_STATIC_CONSTEXPR int kSplitK = 4;
};

/// `L132` (`MODE 35`) input loader: `xq [M, K] i8`, `xs [K/256, M] f32`, `wr_q [E, K] i8`,
/// `wr_s [K/256, E] f32`, `wsg_rot [K] f32`.
struct RouterPrefillI8Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kK = TNX_SUPPORTED_K_OUT;
    QS_STATIC_CONSTEXPR int kE = TNX_SUPPORTED_EXPERTS;
    QS_STATIC_CONSTEXPR int kNK = TNX_PREFILL_ROUTER_TOPK;
    QS_STATIC_CONSTEXPR int kFG = TNX_PREFILL_ROUTER_FG;
};

/// `L300` / `L751` (`MODE 51`) input loader: `xq [M, K] i8`, `xs [K/256, M] f32`, `wr_q [E, K] i8`,
/// `wr_s [K/256, E] f32`.
struct RouterSplitNGemmI8Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kK = TNX_SUPPORTED_K_OUT;
    QS_STATIC_CONSTEXPR int kE = TNX_SUPPORTED_EXPERTS;
    QS_STATIC_CONSTEXPR int kFG = TNX_PREFILL_ROUTER_FG;
};

/// `L301` / `L752` (`MODE 52`) input loader: `logits [(SPLIT_K,) M, E] f32`, `xq [M, K] i8`,
/// `xs [K/256, M] f32`, `wsg_rot [K] f32`.
struct RouterSplitNSoftmaxI8Loader {
    QS_STATIC_CONSTEXPR bool is_direct_tensor = true;
    QS_STATIC_CONSTEXPR bool uses_tgp_staging = false;
    QS_STATIC_CONSTEXPR int kK = TNX_SUPPORTED_K_OUT;
    QS_STATIC_CONSTEXPR int kE = TNX_SUPPORTED_EXPERTS;
    QS_STATIC_CONSTEXPR int kNK = TNX_PREFILL_ROUTER_TOPK;
    QS_STATIC_CONSTEXPR int kFG = TNX_PREFILL_ROUTER_FG;
};

/// `L300` / `L751` (`MODE 51`) output store: `logits [(SPLIT_K,) M, E] f32`.
struct RouterLogitsF32Store {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_logit(QS_CONST_REF(Bindings) b, size_t off, float v) {
        b.qs__op_logits[off] = v;
    }
#endif
};

/// Shared `L132` (`MODE 35`) & `L301`/`L752` (`MODE 52`) output store:
/// `inds [M * NK] u32`, `scores [M, NK] bf16`, `sg_logit [M] bf16`.
struct RouterPrefillTopkGateStore {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_topk(
        QS_CONST_REF(Bindings) b,
        size_t out_off,
        uint idx,
        bfloat score_bf
    ) {
        device bfloat* scores = reinterpret_cast<device bfloat*>(b.qs__op_scores);
        b.qs__op_inds[out_off] = idx;
        scores[out_off] = score_bf;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_sg_logit(QS_CONST_REF(Bindings) b, int row, bfloat v_bf) {
        device bfloat* sg_logit = reinterpret_cast<device bfloat*>(b.qs__op_sg_logit);
        sg_logit[row] = v_bf;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

template <typename T>
struct qs_rpi8_unwrap_in {
    typedef T loader_t;
    typedef ::qs_hooks::SplitK1PolicyHook splitk_t;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_rpi8_unwrap_in<::QsChain<Pro, Mid, Epi>> {
    typedef Mid loader_t;
    typedef Epi splitk_t;
};

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400

// Always-inline held-mask helper (mirrors src/mpp.metal::tnx_held_mask without modifying src/;
// Metal 4.0 AIR lint rejects unintended outlines when mpp.metal's non-always_inline wrapper outlines).
template <int CAP, typename C>
static QS_DEVICE QS_FORCEINLINE ulong qs_prefill_router_held_mask(thread C& c, thread bool& over) {
    static_assert(CAP <= 64, "one bit an element");
    over = over || short(c.get_capacity()) > CAP;
    ulong m = 0;
#pragma clang loop unroll(full)
    for (short i = 0; i < CAP; i++) m |= tnx_held(c, i) ? (1ul << i) : 0ul;
    return m;
}

static QS_DEVICE QS_FORCEINLINE uint qs_prefill_router_bf16_prob_key(float prob, uint idx) {
    const ushort bits = as_type<ushort>(static_cast<bfloat>(prob));
    return ((uint(bits) + 1u) << 8u) | idx;
}

/// Single-owner 1-simdgroup exact FP32 softmax + top-8 + FP32 renorm over `E == 256` logits
/// held in 8 scalar SSA lanes (`m0..m7`, zero stack allocas!). Shared between `L132` (`MODE 35`)
/// and `L301`/`L752` (`MODE 52`).
template <bool kFromReg, typename RkPtr, typename Store, typename Bindings>
static QS_DEVICE QS_FORCEINLINE void qs_prefill_router_topk8_softmax_sg(
    QS_CONST_REF(Bindings) b,
    int row_global,
    uint lane,
    RkPtr rk,
    float m0, float m1, float m2, float m3,
    float m4, float m5, float m6, float m7
) {
    constexpr int E = TNX_SUPPORTED_EXPERTS;
    constexpr int NK = TNX_PREFILL_ROUTER_TOPK;
    static_assert(E == 256 && NK == 8, "qs_prefill_router_topk8_softmax_sg requires E=256, NK=8");

    float mx = -INFINITY;
    mx = metal::max(mx, m0);
    mx = metal::max(mx, m1);
    mx = metal::max(mx, m2);
    mx = metal::max(mx, m3);
    mx = metal::max(mx, m4);
    mx = metal::max(mx, m5);
    mx = metal::max(mx, m6);
    mx = metal::max(mx, m7);
    const float smax = metal::simd_max(mx);

    const float e0 = metal::fast::exp(m0 - smax);
    const float e1 = metal::fast::exp(m1 - smax);
    const float e2 = metal::fast::exp(m2 - smax);
    const float e3 = metal::fast::exp(m3 - smax);
    const float e4 = metal::fast::exp(m4 - smax);
    const float e5 = metal::fast::exp(m5 - smax);
    const float e6 = metal::fast::exp(m6 - smax);
    const float e7 = metal::fast::exp(m7 - smax);
    float acc_s = 0.0f;
    acc_s += e0;
    acc_s += e1;
    acc_s += e2;
    acc_s += e3;
    acc_s += e4;
    acc_s += e5;
    acc_s += e6;
    acc_s += e7;
    const float snorm = 1.0f / metal::simd_sum(acc_s);
    const bool fin_norm = metal::isfinite(snorm);

    // Select top-8 on BF16-rounded probabilities with highest-index tie-break (`qwen4#31`).
    uint k0 = qs_prefill_router_bf16_prob_key(e0 * snorm, lane + 0u);
    uint k1 = qs_prefill_router_bf16_prob_key(e1 * snorm, lane + 32u);
    uint k2 = qs_prefill_router_bf16_prob_key(e2 * snorm, lane + 64u);
    uint k3 = qs_prefill_router_bf16_prob_key(e3 * snorm, lane + 96u);
    uint k4 = qs_prefill_router_bf16_prob_key(e4 * snorm, lane + 128u);
    uint k5 = qs_prefill_router_bf16_prob_key(e5 * snorm, lane + 160u);
    uint k6 = qs_prefill_router_bf16_prob_key(e6 * snorm, lane + 192u);
    uint k7 = qs_prefill_router_bf16_prob_key(e7 * snorm, lane + 224u);

    uint my_sel_idx = 0u;
    float my_sel_val = 0.0f;
    for (int k_r = 0; k_r < NK; ++k_r) {
        const uint b01 = metal::max(metal::max(k0, k1), metal::max(k2, k3));
        const uint b23 = metal::max(metal::max(k4, k5), metal::max(k6, k7));
        const uint best = metal::simd_max(metal::max(b01, b23));
        const uint gidx = fin_norm ? (best & 255u) : uint(E - 1);

        float sel_val = 0.0f;
        if constexpr (kFromReg) {
            float owner_val = 0.0f;
            if ((gidx & 31u) == lane) {
                const uint sl = gidx >> 5;
                if      (sl == 0u) owner_val = m0;
                else if (sl == 1u) owner_val = m1;
                else if (sl == 2u) owner_val = m2;
                else if (sl == 3u) owner_val = m3;
                else if (sl == 4u) owner_val = m4;
                else if (sl == 5u) owner_val = m5;
                else if (sl == 6u) owner_val = m6;
                else               owner_val = m7;
            }
            sel_val = metal::simd_shuffle(owner_val, ushort(gidx & 31u));
        }

        if (k0 == best) k0 = 0u;
        if (k1 == best) k1 = 0u;
        if (k2 == best) k2 = 0u;
        if (k3 == best) k3 = 0u;
        if (k4 == best) k4 = 0u;
        if (k5 == best) k5 = 0u;
        if (k6 == best) k6 = 0u;
        if (k7 == best) k7 = 0u;

        if (int(lane) == k_r) {
            my_sel_idx = gidx;
            if constexpr (kFromReg) {
                my_sel_val = sel_val;
            } else {
                my_sel_val = rk[gidx];
            }
        }
    }

    float w = 0.0f;
    if (int(lane) < NK) {
        w = metal::exp(my_sel_val - smax) * snorm;
    }
    float tot = 0.0f;
    for (int j = 0; j < NK; ++j) tot += metal::simd_shuffle(w, ushort(j));
    w = w / tot;
    if (int(lane) < NK) {
        const size_t out_off = size_t(row_global) * size_t(NK) + size_t(lane);
        Store::store_topk(b, out_off, my_sel_idx, static_cast<bfloat>(w));
    }
}

#endif // __METAL_VERSION__ >= 400

/// `L132` (`FUSED_MOE_MODE == 35`): Fused NAX INT8 prefill router + rotated shared-expert gate +
/// chunked 16-row SMEM softmax/top-8/renorm (`BM=32, BN=256, FG=256, NSG=8, SMEM=16384 B`).
struct MoeRouterTopkGatePrefillI8Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 16384u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace mpp::tensor_ops;
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        constexpr int K = Loader::kK;
        constexpr int E = Loader::kE;
        constexpr int NK = Loader::kNK;
        constexpr int FG = Loader::kFG;
        constexpr int BM = 32;
        constexpr int BN = 256;
        constexpr int NSG = 8;
        constexpr int NT = 32 * NSG;
        constexpr int KG = K / FG;
        constexpr int CAP = (BM * BN) / NT;
        constexpr int SG_B = KG < 8 ? KG : 8;
        constexpr int OT_ROWS = 16;
        constexpr int SC_BYTES = SG_B * (BM + BN) * 4;
        constexpr int OT_BYTES = OT_ROWS * E * 4;
        constexpr int SMEM = SC_BYTES > OT_BYTES ? SC_BYTES : OT_BYTES;

        static_assert(K >= FG && (K % FG) == 0 && E >= NK && E <= 256 && NK >= 1 && NK <= 16, "invalid MODE 35 dims");
        static_assert(BM == 32 && NSG == 8, "MODE 35 served config requires BM=32, NSG=8");
        static_assert(SMEM <= 16384, "MODE 35 SMEM exceeds 16384B");

        const uint sgid = qs_sgi;
        const uint lane = qs_lane;
        const uint tid = sgid * 32u + lane;

        const int M = int(p.qs__op_m_rows);
        const int tm = int(qs_tgid3.x);
        const int m0 = tm * BM;
        const int rows = metal::min(BM, M - m0);
        if (m0 >= M || rows <= 0) return;

        const device int8_t* XQ = b.qs__op_xq;
        const device float* XS = b.qs__op_xs;
        const device int8_t* WR_Q = b.qs__op_wr_q;
        const device float* WR_S = b.qs__op_wr_s;
        const device float* WSG_ROT = b.qs__op_wsg_rot;

        using mat_i8_t = metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline>;
        mat_i8_t tX(
            (device int8_t*)XQ + size_t(m0) * size_t(K),
            metal::dextents<int32_t, 2>(K, rows),
            metal::array<int32_t, 2>({1, K}));
        mat_i8_t tW(
            (device int8_t*)WR_Q,
            metal::dextents<int32_t, 2>(K, E),
            metal::array<int32_t, 2>({1, K}));

        constexpr auto desc_m = matmul2d_descriptor(BM, BN, FG, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
        auto a0 = tX.template slice<FG, BM>(0, 0);
        auto b0 = tW.template slice<FG, BN>(0, 0);
        auto c0 = op_m.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int>();

        bool hover = false;
        const ulong hm = qs_prefill_router_held_mask<CAP>(c0, hover);
        const bool all_held = (hm == TNX_FULL_MASK(CAP));

        constexpr int TPR = NT / BM;
        constexpr int KPT = FG / TPR;
        const int r_sg = int(tid / uint(TPR));
        const int k_sg = int((tid % uint(TPR)) * uint(KPT));
        const bool sg_row_valid = (r_sg < rows);
        const size_t x_sg_base = sg_row_valid ? (size_t(m0 + r_sg) * size_t(K) + size_t(k_sg)) : 0u;
        float sg_acc = 0.0f;

        threadgroup float* sx = reinterpret_cast<threadgroup float*>(smem);
        threadgroup float* sw = sx + SG_B * BM;
        float acc[CAP];

        for (int g0 = 0; g0 < KG; g0 += SG_B) {
            if (g0 > 0) metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            const int cnt = metal::min(SG_B, KG - g0);
            for (uint idx = tid; idx < uint(cnt * BM); idx += uint(NT)) {
                const int bk = int(idx / uint(BM));
                const int rk_i = int(idx % uint(BM));
                sx[bk * BM + rk_i] = float(XS[size_t(g0 + bk) * size_t(M) + size_t(metal::min(m0 + rk_i, M - 1))]);
            }
            if constexpr (E == BN) {
                for (uint idx = tid; idx < uint(cnt * 64); idx += uint(NT)) {
                    const int bk = int(idx >> 6);
                    const int c4 = int((idx & 63u) << 2);
                    *(threadgroup float4*)(sw + bk * BN + c4) =
                        *(const device float4*)(WR_S + size_t(g0 + bk) * size_t(E) + size_t(c4));
                }
            }
            auto sa0 = tX.template slice<FG, BM>(g0 * FG, 0);
            auto sb0 = tW.template slice<FG, BN>(g0 * FG, 0);
            op_m.run(sa0, sb0, c0);
            float sg_dot0 = 0.0f;
            if (sg_row_valid) {
                const size_t k_off = size_t(g0) * size_t(FG);
                const device uint4* xp = (const device uint4*)(XQ + x_sg_base + k_off);
                const device float4* wp = (const device float4*)(WSG_ROT + k_off + size_t(k_sg));
                #pragma clang loop unroll(full)
                for (int j = 0; j < KPT / 16; ++j) {
                    const uint4 xv = xp[j];
                    #pragma clang loop unroll(full)
                    for (int cc = 0; cc < 4; ++cc) {
                        const char4 q4 = as_type<char4>(xv[cc]);
                        const float4 w4 = wp[j * 4 + cc];
                        sg_dot0 = metal::fma(float(q4.x), w4.x, sg_dot0);
                        sg_dot0 = metal::fma(float(q4.y), w4.y, sg_dot0);
                        sg_dot0 = metal::fma(float(q4.z), w4.z, sg_dot0);
                        sg_dot0 = metal::fma(float(q4.w), w4.w, sg_dot0);
                    }
                }
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (sg_row_valid) sg_acc = metal::fma(sg_dot0, sx[r_sg], sg_acc);
            if (g0 == 0) {
                if (all_held) {
                    #pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
                        if (r_c < rows && n_c < E) acc[i] = float(c0[i]) * (sx[r_c] * sw[n_c]);
                    }
                } else {
                    #pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
                        if (r_c < rows && n_c < E) acc[i] = float(c0[i]) * (sx[r_c] * sw[n_c]);
                    }
                }
            } else {
                if (all_held) {
                    #pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
                        if (r_c < rows && n_c < E) acc[i] = metal::fma(float(c0[i]), sx[r_c] * sw[n_c], acc[i]);
                    }
                } else {
                    #pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
                        if (r_c < rows && n_c < E) acc[i] = metal::fma(float(c0[i]), sx[r_c] * sw[n_c], acc[i]);
                    }
                }
            }
            for (int bk = 1; bk < cnt; ++bk) {
                const int g = g0 + bk;
                auto sa = tX.template slice<FG, BM>(g * FG, 0);
                auto sb = tW.template slice<FG, BN>(g * FG, 0);
                op_m.run(sa, sb, c0);
                float sg_dot_b = 0.0f;
                if (sg_row_valid) {
                    const size_t k_off = size_t(g) * size_t(FG);
                    const device uint4* xp = (const device uint4*)(XQ + x_sg_base + k_off);
                    const device float4* wp = (const device float4*)(WSG_ROT + k_off + size_t(k_sg));
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < KPT / 16; ++j) {
                        const uint4 xv = xp[j];
                        #pragma clang loop unroll(full)
                        for (int cc = 0; cc < 4; ++cc) {
                            const char4 q4 = as_type<char4>(xv[cc]);
                            const float4 w4 = wp[j * 4 + cc];
                            sg_dot_b = metal::fma(float(q4.x), w4.x, sg_dot_b);
                            sg_dot_b = metal::fma(float(q4.y), w4.y, sg_dot_b);
                            sg_dot_b = metal::fma(float(q4.z), w4.z, sg_dot_b);
                            sg_dot_b = metal::fma(float(q4.w), w4.w, sg_dot_b);
                        }
                    }
                }
                if (sg_row_valid) sg_acc = metal::fma(sg_dot_b, sx[bk * BM + r_sg], sg_acc);
                threadgroup float* sxb = sx + bk * BM;
                threadgroup float* swb = sw + bk * BN;
                if (all_held) {
                    #pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
                        if (r_c < rows && n_c < E) acc[i] = metal::fma(float(c0[i]), sxb[r_c] * swb[n_c], acc[i]);
                    }
                } else {
                    #pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
                        if (r_c < rows && n_c < E) acc[i] = metal::fma(float(c0[i]), sxb[r_c] * swb[n_c], acc[i]);
                    }
                }
            }
        }

        #pragma clang loop unroll(full)
        for (ushort sh = 1; sh < ushort(TPR); sh <<= 1) {
            sg_acc += metal::simd_shuffle_xor(sg_acc, sh);
        }
        if ((int(tid) & (TPR - 1)) == 0 && sg_row_valid) {
            Store::store_sg_logit(b, m0 + r_sg, hover ? static_cast<bfloat>(TNX_NAN) : static_cast<bfloat>(sg_acc));
        }

        // BM == 32, OT_ROWS == 16 -> N_CH == 2 (keep in 2 scalar SSA masks -> 0 allocas).
        ulong ot_mask0 = 0ul;
        ulong ot_mask1 = 0ul;
        if (all_held) {
            #pragma clang loop unroll(full)
            TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
                if (r_c < rows && n_c < E) {
                    if (r_c < OT_ROWS) ot_mask0 |= (1ul << i);
                    else               ot_mask1 |= (1ul << i);
                }
            }
        } else {
            #pragma clang loop unroll(full)
            TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
                if (r_c < rows && n_c < E) {
                    if (r_c < OT_ROWS) ot_mask0 |= (1ul << i);
                    else               ot_mask1 |= (1ul << i);
                }
            }
        }

        threadgroup float* s_logits = reinterpret_cast<threadgroup float*>(smem);

        for (int h = 0; h < 2; ++h) {
            const int rb = h * OT_ROWS;
            if (rb >= rows) break;
            const int ch_rows = metal::min(OT_ROWS, rows - rb);
            const ulong cur_mask = (h == 0) ? ot_mask0 : ot_mask1;
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            TNX_FOR_HELD_IN(cur_mask, CAP, c0, i, r_c, n_c) {
                s_logits[(r_c - rb) * E + n_c] = hover ? TNX_NAN : acc[i];
            }
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            for (int lr = int(sgid); lr < ch_rows; lr += NSG) {
                const int m_g = m0 + rb + lr;
                const threadgroup float* rk = s_logits + lr * E;
                const float m0v = rk[lane +   0u];
                const float m1v = rk[lane +  32u];
                const float m2v = rk[lane +  64u];
                const float m3v = rk[lane +  96u];
                const float m4v = rk[lane + 128u];
                const float m5v = rk[lane + 160u];
                const float m6v = rk[lane + 192u];
                const float m7v = rk[lane + 224u];
                qs_prefill_router_topk8_softmax_sg<false, const threadgroup float*, Store>(
                    b, m_g, lane, rk, m0v, m1v, m2v, m3v, m4v, m5v, m6v, m7v
                );
            }
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

/// `L300` (`SPLIT_K=4`) & `L751` (`SPLIT_K=1`) (`FUSED_MOE_MODE == 51`):
/// NAX INT8 Split-N / Split-K Router GEMM (`BM=32, BN=32, FG=256, NSG=4`, SMEM=2048 B / 512 B).
struct MoeRouterSplitNGemmI8Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        constexpr int KG = TNX_SUPPORTED_K_OUT / TNX_PREFILL_ROUTER_FG;
        constexpr int SK = qs_rpi8_unwrap_in<typename Binding::in_t>::splitk_t::kSplitK;
        constexpr int KG_PER_SK = KG / SK;
        constexpr int SG_B = KG_PER_SK < 8 ? KG_PER_SK : 8;
        return qs_u32(SG_B * (32 + 32) * 4);
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        using namespace mpp::tensor_ops;
        typedef typename qs_rpi8_unwrap_in<typename Binding::in_t>::loader_t Loader;
        typedef typename qs_rpi8_unwrap_in<typename Binding::in_t>::splitk_t SplitKHook;
        typedef typename Binding::store_t Store;

        constexpr int K = Loader::kK;
        constexpr int E = Loader::kE;
        constexpr int FG = Loader::kFG;
        constexpr int SPLIT_K = SplitKHook::kSplitK;
        constexpr int BM = 32;
        constexpr int BN = 32;
        constexpr int NSG = 4;
        constexpr int NT = 32 * NSG;
        constexpr int KG = K / FG;
        constexpr int CAP = (BM * BN) / NT;
        constexpr int KG_PER_SK = KG / SPLIT_K;
        constexpr int SG_B = KG_PER_SK < 8 ? KG_PER_SK : 8;
        constexpr int SMEM = SG_B * (BM + BN) * 4;

        static_assert(K >= FG && (K % FG) == 0 && E >= 1 && E <= 256, "invalid MODE 51 dims");
        static_assert(SPLIT_K >= 1 && SPLIT_K <= KG && (KG % SPLIT_K) == 0, "MODE 51 SPLIT_K must divide KG");
        static_assert(BM == 32 && BN == 32 && NSG == 4, "MODE 51 served config requires BM=32, BN=32, NSG=4");
        static_assert(SMEM <= 16384, "MODE 51 SMEM exceeds 16384B");

        const uint sgid = qs_sgi;
        const uint lane = qs_lane;
        const uint tid = sgid * 32u + lane;

        const int M = int(p.qs__op_m_rows);
        const int tn = int(qs_tgid3.x);
        const int tm = int(qs_tgid3.y);
        const int sk = (SPLIT_K > 1) ? int(qs_tgid3.z) : 0;
        const int n0 = tn * BN;
        const int m0 = tm * BM;
        const int rows = metal::min(BM, M - m0);
        const int cols = metal::min(BN, E - n0);
        if (m0 >= M || n0 >= E || rows <= 0 || cols <= 0 || sk >= SPLIT_K) return;

        const device int8_t* XQ = b.qs__op_xq;
        const device float* XS = b.qs__op_xs;
        const device int8_t* WR_Q = b.qs__op_wr_q;
        const device float* WR_S = b.qs__op_wr_s;

        using mat_i8_t = metal::tensor<device int8_t, metal::dextents<int32_t, 2>, metal::tensor_inline>;
        mat_i8_t tX(
            (device int8_t*)XQ + size_t(m0) * size_t(K),
            metal::dextents<int32_t, 2>(K, rows),
            metal::array<int32_t, 2>({1, K}));
        mat_i8_t tW(
            (device int8_t*)WR_Q + size_t(n0) * size_t(K),
            metal::dextents<int32_t, 2>(K, cols),
            metal::array<int32_t, 2>({1, K}));

        constexpr auto desc_m = matmul2d_descriptor(BM, BN, FG, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
        auto a0 = tX.template slice<FG, BM>(0, 0);
        auto b0 = tW.template slice<FG, BN>(0, 0);
        auto c0 = op_m.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int>();

        bool hover = false;
        const ulong hm = qs_prefill_router_held_mask<CAP>(c0, hover);
        const bool all_held = (hm == TNX_FULL_MASK(CAP));

        threadgroup float* sx = reinterpret_cast<threadgroup float*>(smem);
        threadgroup float* sw = sx + SG_B * BM;
        float acc[CAP];

        const int g_begin = (SPLIT_K > 1) ? (sk * KG_PER_SK) : 0;
        const int g_end = g_begin + KG_PER_SK;

        for (int g0 = g_begin; g0 < g_end; g0 += SG_B) {
            if (g0 > g_begin) metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            const int cnt = metal::min(SG_B, g_end - g0);
            for (uint idx = tid; idx < uint(cnt * BM); idx += uint(NT)) {
                const int bk = int(idx / uint(BM));
                const int rk_i = int(idx % uint(BM));
                sx[bk * BM + rk_i] = float(XS[size_t(g0 + bk) * size_t(M) + size_t(metal::min(m0 + rk_i, M - 1))]);
            }
            constexpr int BN4 = BN / 4;
            for (uint idx = tid; idx < uint(cnt * BN4); idx += uint(NT)) {
                const int bk = int(idx / uint(BN4));
                const int c4 = int((idx % uint(BN4)) << 2);
                if (n0 + c4 + 4 <= E) {
                    *(threadgroup float4*)(sw + bk * BN + c4) =
                        *(const device float4*)(WR_S + size_t(g0 + bk) * size_t(E) + size_t(n0 + c4));
                } else {
                    for (int u = 0; u < 4; ++u) {
                        const int gc = n0 + c4 + u;
                        sw[bk * BN + c4 + u] = (gc < E) ? float(WR_S[size_t(g0 + bk) * size_t(E) + size_t(gc)]) : 0.0f;
                    }
                }
            }
            auto sa0 = tX.template slice<FG, BM>(g0 * FG, 0);
            auto sb0 = tW.template slice<FG, BN>(g0 * FG, 0);
            op_m.run(sa0, sb0, c0);
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
            if (g0 == g_begin) {
                if (all_held) {
                    #pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
                        if (r_c < rows && n_c < cols) acc[i] = float(c0[i]) * (sx[r_c] * sw[n_c]);
                    }
                } else {
                    #pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
                        if (r_c < rows && n_c < cols) acc[i] = float(c0[i]) * (sx[r_c] * sw[n_c]);
                    }
                }
            } else {
                if (all_held) {
                    #pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
                        if (r_c < rows && n_c < cols) acc[i] = metal::fma(float(c0[i]), sx[r_c] * sw[n_c], acc[i]);
                    }
                } else {
                    #pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
                        if (r_c < rows && n_c < cols) acc[i] = metal::fma(float(c0[i]), sx[r_c] * sw[n_c], acc[i]);
                    }
                }
            }
            for (int bk = 1; bk < cnt; ++bk) {
                const int g = g0 + bk;
                auto sa = tX.template slice<FG, BM>(g * FG, 0);
                auto sb = tW.template slice<FG, BN>(g * FG, 0);
                op_m.run(sa, sb, c0);
                threadgroup float* sxb = sx + bk * BM;
                threadgroup float* swb = sw + bk * BN;
                if (all_held) {
                    #pragma clang loop unroll(full)
                    TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
                        if (r_c < rows && n_c < cols) acc[i] = metal::fma(float(c0[i]), sxb[r_c] * swb[n_c], acc[i]);
                    }
                } else {
                    #pragma clang loop unroll(full)
                    TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
                        if (r_c < rows && n_c < cols) acc[i] = metal::fma(float(c0[i]), sxb[r_c] * swb[n_c], acc[i]);
                    }
                }
            }
        }

        const size_t sk_row_base = (SPLIT_K > 1) ? (size_t(sk) * size_t(M)) : size_t(0);
        if (hover) {
            TNX_FOR_HELD(c0, i, r_c, n_c) {
                if (r_c < rows && n_c < cols) {
                    Store::store_logit(b, (sk_row_base + size_t(m0 + r_c)) * size_t(E) + size_t(n0 + n_c), TNX_NAN);
                }
            }
        } else if (all_held) {
            #pragma clang loop unroll(full)
            TNX_FOR_ALL_IN(CAP, c0, i, r_c, n_c) {
                if (r_c < rows && n_c < cols) {
                    Store::store_logit(b, (sk_row_base + size_t(m0 + r_c)) * size_t(E) + size_t(n0 + n_c), acc[i]);
                }
            }
        } else {
            #pragma clang loop unroll(full)
            TNX_FOR_HELD_IN(hm, CAP, c0, i, r_c, n_c) {
                if (r_c < rows && n_c < cols) {
                    Store::store_logit(b, (sk_row_base + size_t(m0 + r_c)) * size_t(E) + size_t(n0 + n_c), acc[i]);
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

/// `L301` (`SPLIT_K=4`) & `L752` (`SPLIT_K=1`) (`FUSED_MOE_MODE == 52`):
/// 1-SG/token (`TG=32`, 0 B SMEM, 0 allocas) shared-expert gate dot + optional fixed-order SPLIT_K fold
/// + exact FP32 softmax/top-8/renorm.
struct MoeRouterSplitNSoftmaxI8Core {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 0u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename qs_rpi8_unwrap_in<typename Binding::in_t>::loader_t Loader;
        typedef typename qs_rpi8_unwrap_in<typename Binding::in_t>::splitk_t SplitKHook;
        typedef typename Binding::store_t Store;

        constexpr int K = Loader::kK;
        constexpr int E = Loader::kE;
        constexpr int NK = Loader::kNK;
        constexpr int FG = Loader::kFG;
        constexpr int KG = K / FG;
        constexpr int SPLIT_K = SplitKHook::kSplitK;

        static_assert(K >= FG && (K % FG) == 0 && E == 256 && NK == 8, "invalid MODE 52 dims");
        static_assert(SPLIT_K >= 1 && SPLIT_K <= KG && (KG % SPLIT_K) == 0, "MODE 52 SPLIT_K must divide KG");

        const int M = int(p.qs__op_m_rows);
        const int tok = int(qs_tgid3.x);
        if (tok >= M) return;

        const uint lane = qs_lane;
        const device float* LOGITS = b.qs__op_logits;
        const device int8_t* XQ = b.qs__op_xq;
        const device float* XS = b.qs__op_xs;
        const device float* WSG_ROT = b.qs__op_wsg_rot;

        // 1. Shared-expert gate logit: SG_LOGIT[tok] = sum_g XS[g, tok] * dot(XQ[tok, g*256..], WSG_ROT[g*256..])
        {
            const device int8_t* xq_tok = XQ + size_t(tok) * size_t(K);
            float sg_acc = 0.0f;
            for (int g = 0; g < KG; ++g) {
                const int k_off = g * FG + int(lane) * 8;
                const uint2 xv = *(const device uint2*)(xq_tok + k_off);
                const char4 q0 = as_type<char4>(xv.x);
                const char4 q1 = as_type<char4>(xv.y);
                const float4 w0 = *(const device float4*)(WSG_ROT + k_off);
                const float4 w1 = *(const device float4*)(WSG_ROT + k_off + 4);
                float d = metal::dot(float4(q0), w0) + metal::dot(float4(q1), w1);
                d = metal::simd_sum(d);
                if (lane == 0u) {
                    sg_acc = metal::fma(d, float(XS[size_t(g) * size_t(M) + size_t(tok)]), sg_acc);
                }
            }
            if (lane == 0u) {
                Store::store_sg_logit(b, tok, static_cast<bfloat>(sg_acc));
            }
        }

        // 2. Fixed-order SPLIT_K fold into 8 scalar SSA lanes + exact FP32 softmax/top-8/renorm
        const device float* rk = LOGITS + size_t(tok) * size_t(E);
        const size_t stride_sk = size_t(M) * size_t(E);

        float m0 = rk[lane +   0u];
        float m1 = rk[lane +  32u];
        float m2 = rk[lane +  64u];
        float m3 = rk[lane +  96u];
        float m4 = rk[lane + 128u];
        float m5 = rk[lane + 160u];
        float m6 = rk[lane + 192u];
        float m7 = rk[lane + 224u];
        if constexpr (SPLIT_K > 1) {
            #pragma clang loop unroll(full)
            for (int sk = 1; sk < SPLIT_K; ++sk) {
                const size_t sk_off = size_t(sk) * stride_sk;
                m0 += rk[sk_off + size_t(lane +   0u)];
                m1 += rk[sk_off + size_t(lane +  32u)];
                m2 += rk[sk_off + size_t(lane +  64u)];
                m3 += rk[sk_off + size_t(lane +  96u)];
                m4 += rk[sk_off + size_t(lane + 128u)];
                m5 += rk[sk_off + size_t(lane + 160u)];
                m6 += rk[sk_off + size_t(lane + 192u)];
                m7 += rk[sk_off + size_t(lane + 224u)];
            }
        }

        qs_prefill_router_topk8_softmax_sg<(SPLIT_K > 1), const device float*, Store>(
            b, tok, lane, rk, m0, m1, m2, m3, m4, m5, m6, m7
        );
#else
        (void)b;
        (void)p;
#endif
    }
};

} // namespace qs_cores

#endif // QS_MOE_ROUTER_PREFILL_I8_CORE_QKH_HPP
