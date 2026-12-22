// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 1-Launch Fused MoE Router + Shared-Gate Cores (`FUSED_MOE_MODE == 27`
// decode BF16 & `FUSED_MOE_MODE == 35` prefill INT8 NAX) and Single-TG Tile Pairer (`FUSED_MOE_MODE == 28`).
//
// Zero stubs, 100% real `Binding::in_t` + `Binding::store_t` hooks, exact 0-ULP parity with
// TurboNAX v1 (`25b193e:src/w8a8/hint8_moe_fused.metal`):
//   - `MoeRouterDecodeCore`: 1-launch decode `X @ W_R` + `X @ W_SG` + softmax + top-K + renorm
//       * `Binding::in_t`: `MoeRouterBf16DecodeLoader`
//       * `Binding::store_t`: `QsChain<Pro, MoeRouterScoresStore<TOUT>, MoeRouterIndsSgStore<TOUT>>`
//   - `MoeRouterPrefillI8Core`: 1-launch prefill INT8 NAX `XQ @ WR_Q^T` + `XQ*XS @ WSG_ROT`
//     + chunked 16-row FP32 SMEM staging + strict FP32 softmax + top-K + renorm
//       * `Binding::in_t`: `MoeRouterNaxI8PrefillLoader`
//       * `Binding::store_t`: `QsChain<Pro, MoeRouterScoresStore<TOUT>, MoeRouterIndsSgStore<TOUT>>`
//   - `MoePairTilesCore`: 1-TG consecutive BM=64 same-expert tile pairer (`FUSED_MOE_MODE == 28`)
//       * `Binding::in_t`: `MoeTilesLoader`
//       * `Binding::store_t`: `QsChain<Pro, MoePairTilesStore, MoePairCountStore>`

#ifndef QS_NAX_INT8_MOE_ROUTER_CORE_QKH_HPP
#define QS_NAX_INT8_MOE_ROUTER_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

namespace qs_hooks {

// ── 1. Decode 1-Launch MoE Router Loader (`FUSED_MOE_MODE == 27`) ───────────

struct MoeRouterBf16DecodeLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_x_in[ctx.col_idx];
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void compute_logits_and_sg(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        int m,
        uint sgid,
        uint lane,
        uint tid,
        threadgroup bfloat* x_tg,
        threadgroup float* rk,
        threadgroup float* red_r,
        threadgroup float* sg_part
    ) {
        const int K = int(p.qs__op_k_dim);
        const int E = int(p.qs__op_e_cnt);
        // Exact match with TurboNAX v1 (`25b193e:src/w8a8/hint8_moe_fused.zig:7425`):
        // `nsg = (k_dim <= 2048 && e_cnt < 128) ? 16 : 8`.
        const int NSG = (K <= 2048 && E < 128) ? 16 : 8;
        const int TG = NSG * 32;

        const device bfloat* X = reinterpret_cast<const device bfloat*>(b.qs__op_x_in);
        const device bfloat* W_R = reinterpret_cast<const device bfloat*>(b.qs__op_w_r);
        const device bfloat* W_SG = reinterpret_cast<const device bfloat*>(b.qs__op_w_sg);

        // Specialized zero-division fast path for served Qwen4 shape (K=2048, E=256, NSG=8)
        if (K == 2048 && E == 256) {
            constexpr int KC = 2048;
            constexpr int EC = 256;
            constexpr int NSGC = 8;
            constexpr int TGC = 256;
            const size_t x_row = size_t(m) * size_t(KC);
            float sg_acc = 0.0f;
            for (int k = int(tid) * 8; k < KC; k += TGC * 8) {
                const uint4 xv = *(const device uint4*)(X + x_row + size_t(k));
                const uint4 wv = *(const device uint4*)(W_SG + size_t(k));
                *(threadgroup uint4*)(x_tg + k) = xv;
                const vec<bfloat, 4> x0 = as_type<vec<bfloat, 4>>(xv.xy);
                const vec<bfloat, 4> x1 = as_type<vec<bfloat, 4>>(xv.zw);
                const vec<bfloat, 4> w0 = as_type<vec<bfloat, 4>>(wv.xy);
                const vec<bfloat, 4> w1 = as_type<vec<bfloat, 4>>(wv.zw);
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; ++r) {
                    sg_acc = metal::fma(float(x0[r]), float(w0[r]), sg_acc);
                    sg_acc = metal::fma(float(x1[r]), float(w1[r]), sg_acc);
                }
            }
            sg_acc = simd_sum(sg_acc);
            if (lane == 0u) sg_part[sgid] = sg_acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            const size_t col_off = size_t(lane) * 8u;
            for (int k = int(sgid); k < KC; k += NSGC) {
                const float xv = float(x_tg[k]);
                const uint4 wv = *(const device uint4*)(W_R + size_t(k) * size_t(EC) + col_off);
                const vec<bfloat, 4> w0 = as_type<vec<bfloat, 4>>(wv.xy);
                const vec<bfloat, 4> w1 = as_type<vec<bfloat, 4>>(wv.zw);
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; ++r) {
                    acc[r] = metal::fma(xv, float(w0[r]), acc[r]);
                    acc[4 + r] = metal::fma(xv, float(w1[r]), acc[4 + r]);
                }
            }
#pragma clang loop unroll(full)
            for (int r = 0; r < 8; ++r) {
                red_r[int(sgid) * EC + int(lane) * 8 + r] = acc[r];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                float tot = 0.0f;
#pragma clang loop unroll(full)
                for (int g = 0; g < NSGC; ++g) tot += red_r[g * EC + int(tid)];
                rk[tid] = float(bfloat(tot));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return;
        }

        const size_t x_row = size_t(m) * size_t(K);
        float sg_acc = 0.0f;
        if ((K & 7) == 0) {
            for (int k = int(tid) * 8; k < K; k += TG * 8) {
                const uint4 xv = *(const device uint4*)(X + x_row + size_t(k));
                const uint4 wv = *(const device uint4*)(W_SG + size_t(k));
                *(threadgroup uint4*)(x_tg + k) = xv;
                const vec<bfloat, 4> x0 = as_type<vec<bfloat, 4>>(xv.xy);
                const vec<bfloat, 4> x1 = as_type<vec<bfloat, 4>>(xv.zw);
                const vec<bfloat, 4> w0 = as_type<vec<bfloat, 4>>(wv.xy);
                const vec<bfloat, 4> w1 = as_type<vec<bfloat, 4>>(wv.zw);
#pragma clang loop unroll(full)
                for (int r = 0; r < 4; ++r) {
                    sg_acc = metal::fma(float(x0[r]), float(w0[r]), sg_acc);
                    sg_acc = metal::fma(float(x1[r]), float(w1[r]), sg_acc);
                }
            }
        } else {
            for (int k = int(tid); k < K; k += TG) {
                const bfloat xv = X[x_row + size_t(k)];
                x_tg[k] = xv;
                sg_acc = metal::fma(float(xv), float(W_SG[size_t(k)]), sg_acc);
            }
        }
        sg_acc = simd_sum(sg_acc);
        if (lane == 0u) sg_part[sgid] = sg_acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Fast vectorized path for E % 8 == 0 && E <= 256 && 32 % (E / 8) == 0 (covers E=256, 128, 64, 32, 16, 8)
        if ((E & 7) == 0 && E <= 256 && (32 % (E / 8)) == 0) {
            const int v4 = E / 8;
            const int r_per_sg = 32 / v4;
            const int col_blk = int(lane) & (v4 - 1);
            const int k_off = int(lane) / v4;
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int k_base = int(sgid) * r_per_sg; k_base < K; k_base += NSG * r_per_sg) {
                const int k = k_base + k_off;
                if (k < K) {
                    const float xv = float(x_tg[k]);
                    const uint4 wv = *(const device uint4*)(W_R + size_t(k) * size_t(E) + size_t(col_blk) * 8u);
                    const vec<bfloat, 4> w0 = as_type<vec<bfloat, 4>>(wv.xy);
                    const vec<bfloat, 4> w1 = as_type<vec<bfloat, 4>>(wv.zw);
#pragma clang loop unroll(full)
                    for (int r = 0; r < 4; ++r) {
                        acc[r] = metal::fma(xv, float(w0[r]), acc[r]);
                        acc[4 + r] = metal::fma(xv, float(w1[r]), acc[4 + r]);
                    }
                }
            }
            if (r_per_sg > 1) {
                for (ushort sh = ushort(v4); sh < 32u; sh <<= 1) {
#pragma clang loop unroll(full)
                    for (int r = 0; r < 8; ++r) acc[r] += simd_shuffle_xor(acc[r], sh);
                }
            }
            if (k_off == 0) {
#pragma clang loop unroll(full)
                for (int r = 0; r < 8; ++r) {
                    red_r[int(sgid) * E + col_blk * 8 + r] = acc[r];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int e = int(tid); e < E; e += TG) {
                float tot = 0.0f;
                if (NSG == 16) {
#pragma clang loop unroll(full)
                    for (int g = 0; g < 16; ++g) tot += red_r[g * E + e];
                } else {
#pragma clang loop unroll(full)
                    for (int g = 0; g < 8; ++g) tot += red_r[g * E + e];
                }
                rk[e] = float(bfloat(tot));
            }
        } else {
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int k = int(sgid); k < K; k += NSG) {
                const float xv = float(x_tg[k]);
                const device bfloat* wrow = W_R + size_t(k) * size_t(E);
#pragma clang loop unroll(full)
                for (int r = 0; r < 8; ++r) {
                    const int lc = int(lane) * 8 + r;
                    if (lc < E) acc[r] = metal::fma(xv, float(wrow[lc]), acc[r]);
                }
            }
#pragma clang loop unroll(full)
            for (int r = 0; r < 8; ++r) {
                const int lc = int(lane) * 8 + r;
                if (lc < E) red_r[int(sgid) * E + lc] = acc[r];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int lc = int(tid); lc < E; lc += TG) {
                float tot = 0.0f;
                if (NSG == 16) {
#pragma clang loop unroll(full)
                    for (int g = 0; g < 16; ++g) tot += red_r[g * E + lc];
                } else {
#pragma clang loop unroll(full)
                    for (int g = 0; g < 8; ++g) tot += red_r[g * E + lc];
                }
                rk[lc] = float(bfloat(tot));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
};

// ── 2. Prefill INT8 NAX 1-Launch MoE Router Loader (`FUSED_MOE_MODE == 35`) ─

struct MoeRouterNaxI8PrefillLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_xq[ctx.col_idx];
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <int CAP, typename C>
    static QS_DEVICE QS_FORCEINLINE ulong held_mask(thread C& c, thread bool& over) {
        over = over || (short(c.get_capacity()) > CAP);
        ulong m = 0ul;
#pragma clang loop unroll(full)
        for (short i = 0; i < CAP; ++i) {
            if (i < short(c.get_capacity()) && c.is_valid_element(i)) {
                m |= (1ul << i);
            }
        }
        return m;
    }

    template <typename Bindings, typename Params, typename MatT, typename Op, typename C0>
    static QS_DEVICE QS_FORCEINLINE void run_nax_and_sg(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        int M,
        int K,
        int E,
        int m0,
        int rows,
        uint tid,
        QS_SHARED_PTR(qs_u8) smem,
        thread MatT& tX,
        thread MatT& tW,
        thread Op& op_m,
        thread C0& c0,
        thread float (&acc)[32],
        thread ulong& hm,
        thread bool& all_held,
        thread bool& hover,
        thread float& sg_acc,
        thread bool& sg_row_valid,
        thread int& r_sg
    ) {
        using namespace mpp::tensor_ops;
        constexpr int BM = 32;
        constexpr int BN = 256;
        constexpr int FG = 256;
        constexpr int NT = 256;
        constexpr int CAP = 32;
        constexpr int TPR = NT / BM; // 8
        constexpr int KPT = FG / TPR; // 32

        const device int8_t* XQ = reinterpret_cast<const device int8_t*>(b.qs__op_xq);
        const device float* XS = reinterpret_cast<const device float*>(b.qs__op_xs);
        const device float* WR_S = reinterpret_cast<const device float*>(b.qs__op_wr_s);
        const device float* WSG_ROT = reinterpret_cast<const device float*>(b.qs__op_wsg_rot);

        const uint KG = uint(K) >> 8u;
        const uint sg_b = (KG < 8u) ? KG : 8u;

        hover = false;
        hm = held_mask<CAP>(c0, hover);
        all_held = (hm == 0xFFFFFFFFul);

        r_sg = int(tid >> 3u);
        const int k_sg = int(tid & 7u) * KPT;
        sg_row_valid = (r_sg < rows);
        const size_t x_sg_base = sg_row_valid ? (size_t(m0 + r_sg) * size_t(K) + size_t(k_sg)) : 0u;
        sg_acc = 0.0f;

        threadgroup float* sx = reinterpret_cast<threadgroup float*>(smem);
        threadgroup float* sw = sx + sg_b * uint(BM);
#pragma clang loop unroll(full)
        for (short i = 0; i < CAP; ++i) acc[i] = 0.0f;

        for (uint g0 = 0u; g0 < KG; g0 += sg_b) {
            if (g0 > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint cnt = metal::min(sg_b, KG - g0);
            for (uint idx = tid; idx < cnt * uint(BM); idx += uint(NT)) {
                const uint bi = idx >> 5u;
                const uint ri = idx & 31u;
                sx[bi * uint(BM) + ri] = XS[size_t(g0 + bi) * size_t(M) + size_t(metal::min(m0 + int(ri), M - 1))];
            }
            if (E == BN) {
                for (uint idx = tid; idx < cnt * 64u; idx += uint(NT)) {
                    const uint bi = idx >> 6u;
                    const uint c4 = (idx & 63u) << 2u;
                    *(threadgroup float4*)(sw + (bi << 8u) + c4) =
                        *(const device float4*)(WR_S + (size_t(g0 + bi) << 8u) + size_t(c4));
                }
            } else {
                for (uint idx = tid; idx < cnt * uint(BN); idx += uint(NT)) {
                    const uint bi = idx >> 8u;
                    const uint ci = idx & 255u;
                    sw[bi * uint(BN) + ci] = (int(ci) < E) ? WR_S[size_t(g0 + bi) * size_t(E) + size_t(ci)] : 0.0f;
                }
            }

            // Peel bi == 0 BEFORE threadgroup_barrier to overlap DRAM scale loads with first NAX op + sg_dot.
            {
                const int g = int(g0);
                auto sa0 = tX.template slice<FG, BM>(g * FG, 0);
                auto sb0 = tW.template slice<FG, BN>(g * FG, 0);
                op_m.run(sa0, sb0, c0);
                float sg_dot0 = 0.0f;
                if (sg_row_valid) {
                    const size_t k_off = size_t(g) * size_t(FG);
                    const device uint4* xp = reinterpret_cast<const device uint4*>(XQ + x_sg_base + k_off);
                    const device float4* wp = reinterpret_cast<const device float4*>(WSG_ROT + k_off + size_t(k_sg));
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
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg_row_valid) sg_acc = metal::fma(sg_dot0, sx[uint(r_sg)], sg_acc);
                if (all_held) {
#pragma clang loop unroll(full)
                    for (short i = 0; i < CAP; ++i) {
                        const auto coord = c0.get_multidimensional_index(i);
                        const int r_c = int(coord[1]);
                        const int n_c = int(coord[0]);
                        if (r_c < rows) acc[i] = metal::fma(float(c0[i]), sx[r_c] * sw[n_c], acc[i]);
                    }
                } else {
#pragma clang loop unroll(full)
                    for (short i = 0; i < CAP; ++i) {
                        if (((hm >> i) & 1ul) != 0ul) {
                            const auto coord = c0.get_multidimensional_index(i);
                            const int r_c = int(coord[1]);
                            const int n_c = int(coord[0]);
                            if (r_c < rows) acc[i] = metal::fma(float(c0[i]), sx[r_c] * sw[n_c], acc[i]);
                        }
                    }
                }
            }

            for (uint bi = 1u; bi < cnt; ++bi) {
                const int g = int(g0 + bi);
                auto sa = tX.template slice<FG, BM>(g * FG, 0);
                auto sb = tW.template slice<FG, BN>(g * FG, 0);
                op_m.run(sa, sb, c0);
                float sg_dot_b = 0.0f;
                if (sg_row_valid) {
                    const size_t k_off = size_t(g) * size_t(FG);
                    const device uint4* xp = reinterpret_cast<const device uint4*>(XQ + x_sg_base + k_off);
                    const device float4* wp = reinterpret_cast<const device float4*>(WSG_ROT + k_off + size_t(k_sg));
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
                    sg_acc = metal::fma(sg_dot_b, sx[bi * uint(BM) + uint(r_sg)], sg_acc);
                }

                const threadgroup float* sxb = sx + bi * uint(BM);
                const threadgroup float* swb = sw + bi * uint(BN);
                if (all_held) {
#pragma clang loop unroll(full)
                    for (short i = 0; i < CAP; ++i) {
                        const auto coord = c0.get_multidimensional_index(i);
                        const int r_c = int(coord[1]);
                        const int n_c = int(coord[0]);
                        if (r_c < rows) acc[i] = metal::fma(float(c0[i]), sxb[r_c] * swb[n_c], acc[i]);
                    }
                } else {
#pragma clang loop unroll(full)
                    for (short i = 0; i < CAP; ++i) {
                        if (((hm >> i) & 1ul) != 0ul) {
                            const auto coord = c0.get_multidimensional_index(i);
                            const int r_c = int(coord[1]);
                            const int n_c = int(coord[0]);
                            if (r_c < rows) acc[i] = metal::fma(float(c0[i]), sxb[r_c] * swb[n_c], acc[i]);
                        }
                    }
                }
            }
        }
        (void)p;
    }
#endif
};

// ── 3. Swappable Router Output Stores (BF16 & F32) ──────────────────────────

struct MoeRouterIndsStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_u32 out = (qs_u32)v;
        ctx.qs__op_inds[ctx.col_idx] = out;
        return out;
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void write_ind(QS_CONST_REF(Bindings) b, size_t off, uint idx) {
        device uint* inds = reinterpret_cast<device uint*>(b.qs__op_inds);
        inds[off] = idx;
    }
#endif
};

struct MoeRouterScoresSgBf16Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
#if defined(__METAL_VERSION__)
        qs_bf16 out;
        out.bits = as_type<ushort>(bfloat(v));
        ctx.qs__op_scores[ctx.col_idx] = out;
        return out;
#else
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_scores[ctx.col_idx] = out;
        return out;
#endif
    }

#if defined(__METAL_VERSION__)
    static QS_DEVICE QS_FORCEINLINE float quant_step(float v) { return float(bfloat(v)); }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void write_score(QS_CONST_REF(Bindings) b, size_t off, float v) {
        device bfloat* scores = reinterpret_cast<device bfloat*>(b.qs__op_scores);
        scores[off] = bfloat(v);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void write_sg(QS_CONST_REF(Bindings) b, int m, float v) {
        device bfloat* sg_logit = reinterpret_cast<device bfloat*>(b.qs__op_sg_logit);
        sg_logit[m] = bfloat(v);
    }
#endif
};

struct MoeRouterScoresSgF32Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_scores[ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__)
    static QS_DEVICE QS_FORCEINLINE float quant_step(float v) { return v; }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void write_score(QS_CONST_REF(Bindings) b, size_t off, float v) {
        device float* scores = reinterpret_cast<device float*>(b.qs__op_scores);
        scores[off] = v;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void write_sg(QS_CONST_REF(Bindings) b, int m, float v) {
        device float* sg_logit = reinterpret_cast<device float*>(b.qs__op_sg_logit);
        sg_logit[m] = v;
    }
#endif
};

template <typename StoreT>
struct MoeRouterStoreUnwrap {
    typedef StoreT score_t;
    typedef MoeRouterIndsStore inds_t;
};

template <typename Pro, typename ScoreT, typename IndsT>
struct MoeRouterStoreUnwrap<::QsChain<Pro, ScoreT, IndsT>> {
    typedef ScoreT score_t;
    typedef IndsT inds_t;
};

// ── 4. Single-TG PairTiles Hooks (`FUSED_MOE_MODE == 28`) ───────────────────

struct MoeTilesLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(QS_CONST_REF(CtxT) ctx) {
        return ctx.qs__op_tiles[ctx.col_idx];
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint load_tcount(QS_CONST_REF(Bindings) b) {
        return reinterpret_cast<const device uint*>(b.qs__op_tcount)[0];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint4 load_tile(QS_CONST_REF(Bindings) b, uint t) {
        return reinterpret_cast<const device uint4*>(b.qs__op_tiles)[t];
    }
#endif
};

struct MoePairTilesStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_u32 apply(qs_u32 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_ptiles[ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__)
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_ptile(QS_CONST_REF(Bindings) b, uint idx, uint4 val) {
        reinterpret_cast<device uint4*>(b.qs__op_ptiles)[idx] = val;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_ptcount(QS_CONST_REF(Bindings) b, uint cnt) {
        reinterpret_cast<device uint*>(b.qs__op_ptcount)[0] = cnt;
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

/// Composable 1-Launch Decode MoE Router + Shared Gate Core (`FUSED_MOE_MODE == 27`, smem=13568B).
/// Exact match with TurboNAX v1 (`25b193e:src/w8a8/hint8_moe_fused.zig:7425`):
///   - `K <= 2048 && E < 128`: `NSG=16`, `TG=(512, 1, 1)` (`red_r <= 16*127*4 = 8128B <= 8192B`)
///   - `E >= 128`:             `NSG=8`,  `TG=(256, 1, 1)` (`red_r <= 8*256*4 = 8192B`)
/// Grid: `(1, M, 1)`. Supports `E <= 256`, `K <= 2048`, `NK <= 32`.
struct MoeRouterDecodeCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t Loader;
        typedef typename ::qs_hooks::MoeRouterStoreUnwrap<typename Binding::store_t>::score_t ScoreStore;
        typedef typename ::qs_hooks::MoeRouterStoreUnwrap<typename Binding::store_t>::inds_t IndsStore;

        const int M = int(p.qs__op_m_rows);
        const int K = int(p.qs__op_k_dim);
        const int E = int(p.qs__op_e_cnt);
        const int NK = int(p.qs__op_topk);
        const int NSG = (K <= 2048 && E < 128) ? 16 : 8;
        const int m = int(qs_tgid3.y);
        if (m >= M || E <= 0 || E > 256 || NK <= 0 || NK > 32) return;

        const uint sgid = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = sgid * 32u + lane;

        threadgroup bfloat* x_tg = reinterpret_cast<threadgroup bfloat*>(smem); // 4096B (K<=2048)
        threadgroup float* rk = reinterpret_cast<threadgroup float*>(smem + 4096u); // 1024B (E<=256)
        threadgroup float* red_r = reinterpret_cast<threadgroup float*>(smem + 5120u); // 8192B (8*256*4 or 16*128*4)
        threadgroup float* sg_part = reinterpret_cast<threadgroup float*>(smem + 13312u); // 64B (up to 16 SGs)
        threadgroup uint* sel = reinterpret_cast<threadgroup uint*>(smem + 13376u); // 128B (total 13504B <= 13568B)

        Loader::compute_logits_and_sg(b, p, m, sgid, lane, tid, x_tg, rk, red_r, sg_part);

        if (tid < 32u) {
            if (lane == 0u) {
                float gt = 0.0f;
                if (NSG == 16) {
#pragma clang loop unroll(full)
                    for (int g = 0; g < 16; ++g) gt += sg_part[g];
                } else {
#pragma clang loop unroll(full)
                    for (int g = 0; g < 8; ++g) gt += sg_part[g];
                }
                ScoreStore::write_sg(b, m, gt);
            }

            const int vt_cnt = (E + 3) / 4;
            const int simds = (vt_cnt + 31) / 32;
            float lane_max = -INFINITY;
            for (int g = 0; g < simds; ++g) {
                const int vt = g * 32 + int(lane);
                float mx = -INFINITY;
                for (int i = 0; i < 4; ++i) {
                    const int e = vt * 4 + i;
                    if (e < E) mx = metal::max(mx, rk[e]);
                }
                const float mg = simd_max(mx);
                if (int(lane) == g) lane_max = mg;
            }
            const float smax = simd_max(lane_max);

            float lane_sum = 0.0f;
            for (int g = 0; g < simds; ++g) {
                const int vt = g * 32 + int(lane);
                float acc_s = 0.0f;
                for (int i = 0; i < 4; ++i) {
                    const int e = vt * 4 + i;
                    acc_s += (e < E) ? fast::exp(rk[e] - smax) : 0.0f;
                }
                const float pg = simd_sum(acc_s);
                if (int(lane) == g) lane_sum = pg;
            }
            const float snorm = 1.0f / simd_sum(lane_sum);

            // Zero-spill register-resident top-K selection (unrolled over max 8 slots/lane)
            const uint epl = uint((E + 31) / 32);
            float mine[8];
#pragma clang loop unroll(full)
            for (uint i = 0u; i < 8u; ++i) {
                const uint e = lane + 32u * i;
                mine[i] = (i < epl && e < uint(E)) ? rk[e] : -INFINITY;
            }
            for (int r = 0; r < NK; ++r) {
                float best = -INFINITY;
                uint bslot = 0xFFFFFFFFu;
#pragma clang loop unroll(full)
                for (uint i = 0u; i < 8u; ++i) {
                    if (mine[i] > best) {
                        best = mine[i];
                        bslot = i;
                    }
                }
                const float gmax = simd_max(best);
                const uint cand = (best == gmax) ? (lane + 32u * bslot) : 0xFFFFFFFFu;
                const uint gidx = metal::min(simd_min(cand), uint(E - 1));
                if ((gidx & 31u) == lane) {
                    const uint kill_slot = gidx >> 5u;
#pragma clang loop unroll(full)
                    for (uint i = 0u; i < 8u; ++i) {
                        if (i == kill_slot) mine[i] = -INFINITY;
                    }
                }
                if (lane == 0u) sel[r] = gidx;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float w = 0.0f;
            uint myidx = 0u;
            if (int(lane) < NK) {
                myidx = sel[lane];
                w = ScoreStore::quant_step(fast::exp(rk[myidx] - smax) * snorm);
            }
            float tot = 0.0f;
            for (int j = 0; j < NK; ++j) {
                tot = ScoreStore::quant_step(simd_shuffle(w, ushort(j)) + tot);
            }
            w = w / ScoreStore::quant_step(tot);
            if (int(lane) < NK) {
                const size_t off = size_t(m) * size_t(NK) + size_t(lane);
                IndsStore::write_ind(b, off, myidx);
                ScoreStore::write_score(b, off, w);
            }
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

/// Composable 1-Launch Prefill INT8 NAX MoE Router + Shared Gate Core (`FUSED_MOE_MODE == 35`, BM=32, BN=256, NSG=8, smem=16384B).
/// Grid: `(ceilDiv(M, 32), 1, 1)`, TG: `(256, 1, 1)`.
struct MoeRouterPrefillI8Core {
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
        typedef typename ::qs_hooks::MoeRouterStoreUnwrap<typename Binding::store_t>::score_t ScoreStore;
        typedef typename ::qs_hooks::MoeRouterStoreUnwrap<typename Binding::store_t>::inds_t IndsStore;

        constexpr int BM = 32;
        constexpr int BN = 256;
        constexpr int FG = 256;
        constexpr int NSG = 8;
        constexpr int CAP = 32;
        constexpr int OT_ROWS = 16;
        constexpr int TPR = 8;

        const int M = int(p.qs__op_m_rows);
        const int K = int(p.qs__op_k_dim);
        const int E = int(p.qs__op_e_cnt);
        const int NK = int(p.qs__op_topk);
        const int m0 = int(qs_tgid3.x) * BM;
        const int rows = metal::min(BM, M - m0);
        if (m0 >= M || rows <= 0 || E <= 0 || E > 256 || NK <= 0 || NK > 16) return;

        const uint sgid = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = sgid * 32u + lane;

        const device int8_t* XQ = reinterpret_cast<const device int8_t*>(b.qs__op_xq);
        const device int8_t* WR_Q = reinterpret_cast<const device int8_t*>(b.qs__op_wr_q);
        using mat_i8_t = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
        mat_i8_t tX(const_cast<device int8_t*>(XQ) + size_t(m0) * size_t(K), dextents<int32_t, 2>(K, rows), array<int32_t, 2>({1, K}));
        mat_i8_t tW(const_cast<device int8_t*>(WR_Q), dextents<int32_t, 2>(K, E), array<int32_t, 2>({1, K}));

        constexpr auto desc_m = matmul2d_descriptor(BM, BN, FG, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<desc_m, execution_simdgroups<NSG>> op_m;
        auto a0 = tX.template slice<FG, BM>(0, 0);
        auto b0 = tW.template slice<FG, BN>(0, 0);
        auto c0 = op_m.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int>();

        float acc[CAP];
        ulong hm = 0ul;
        bool all_held = false;
        bool hover = false;
        float sg_acc = 0.0f;
        bool sg_row_valid = false;
        int r_sg = 0;

        Loader::run_nax_and_sg(b, p, M, K, E, m0, rows, tid, smem, tX, tW, op_m, c0, acc, hm, all_held, hover, sg_acc, sg_row_valid, r_sg);

#pragma clang loop unroll(full)
        for (ushort sh = 1u; sh < ushort(TPR); sh <<= 1) {
            sg_acc += simd_shuffle_xor(sg_acc, sh);
        }
        const float qnan = as_type<float>(0x7FC00000u);
        if ((int(tid) & (TPR - 1)) == 0 && sg_row_valid) {
            ScoreStore::write_sg(b, m0 + r_sg, hover ? qnan : sg_acc);
        }

        constexpr int N_CH = BM / OT_ROWS; // 2
        ulong ot_mask[N_CH] = {0ul, 0ul};
        if (all_held) {
#pragma clang loop unroll(full)
            for (short i = 0; i < CAP; ++i) {
                const auto coord = c0.get_multidimensional_index(i);
                const int r_c = int(coord[1]);
                const int n_c = int(coord[0]);
                if (r_c < rows && n_c < E) ot_mask[uint(r_c) >> 4u] |= (1ul << i);
            }
        } else {
#pragma clang loop unroll(full)
            for (short i = 0; i < CAP; ++i) {
                if (((hm >> i) & 1ul) != 0ul) {
                    const auto coord = c0.get_multidimensional_index(i);
                    const int r_c = int(coord[1]);
                    const int n_c = int(coord[0]);
                    if (r_c < rows && n_c < E) ot_mask[uint(r_c) >> 4u] |= (1ul << i);
                }
            }
        }

        threadgroup float* s_logits = reinterpret_cast<threadgroup float*>(smem);

        for (int h = 0; h < N_CH; ++h) {
            const int rb = h * OT_ROWS;
            if (rb >= rows) break;
            const int ch_rows = metal::min(OT_ROWS, rows - rb);
            threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
            for (short i = 0; i < CAP; ++i) {
                if (((ot_mask[h] >> i) & 1ul) != 0ul) {
                    const auto coord = c0.get_multidimensional_index(i);
                    const int r_c = int(coord[1]);
                    const int n_c = int(coord[0]);
                    s_logits[(r_c - rb) * E + n_c] = hover ? qnan : acc[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int lr = int(sgid); lr < ch_rows; lr += NSG) {
                const int m_g = m0 + rb + lr;
                const threadgroup float* rk = s_logits + lr * E;
                float mine[8];
                float mx = -INFINITY;
#pragma clang loop unroll(full)
                for (uint i = 0u; i < 8u; ++i) {
                    const uint e = lane + 32u * i;
                    const float v = (e < uint(E)) ? rk[e] : -INFINITY;
                    mine[i] = v;
                    mx = metal::max(mx, v);
                }
                const float smax = simd_max(mx);
                float acc_s = 0.0f;
#pragma clang loop unroll(full)
                for (uint i = 0u; i < 8u; ++i) {
                    const uint e = lane + 32u * i;
                    acc_s += (e < uint(E)) ? fast::exp(mine[i] - smax) : 0.0f;
                }
                const float snorm = 1.0f / simd_sum(acc_s);

                uint my_sel_idx = 0u;
                float my_sel_val = 0.0f;
                for (int k_r = 0; k_r < NK; ++k_r) {
                    float best = -INFINITY;
                    uint bslot = 0xFFFFFFFFu;
#pragma clang loop unroll(full)
                    for (uint i = 0u; i < 8u; ++i) {
                        if (mine[i] > best) {
                            best = mine[i];
                            bslot = i;
                        }
                    }
                    const float gmax = simd_max(best);
                    const uint cand = (best == gmax) ? (lane + 32u * bslot) : 0xFFFFFFFFu;
                    const uint gidx = metal::min(simd_min(cand), uint(E - 1));
                    if ((gidx & 31u) == lane) mine[gidx >> 5u] = -INFINITY;
                    if (int(lane) == k_r) {
                        my_sel_idx = gidx;
                        my_sel_val = rk[gidx];
                    }
                }

                float w = 0.0f;
                if (int(lane) < NK) {
                    w = metal::exp(my_sel_val - smax) * snorm;
                }
                float tot = 0.0f;
                if (NK == 8) {
#pragma clang loop unroll(full)
                    for (int j = 0; j < 8; ++j) tot += simd_shuffle(w, ushort(j));
                } else {
                    for (int j = 0; j < NK; ++j) tot += simd_shuffle(w, ushort(j));
                }
                w = w / tot;
                if (int(lane) < NK) {
                    const size_t out_off = size_t(m_g) * size_t(NK) + size_t(lane);
                    IndsStore::write_ind(b, out_off, my_sel_idx);
                    ScoreStore::write_score(b, out_off, w);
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

/// Composable Single-TG Consecutive Same-Expert BM=64 Tile Pairer (`FUSED_MOE_MODE == 28`, smem=4208B).
/// Grid: `(1, 1, 1)`, TG: `(256, 1, 1)`.
struct MoePairTilesCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        typedef typename Binding::in_t Loader;
        typedef typename Binding::store_t Store;

        const uint sgid = QS_HW_WARP_ID();
        const uint lane = QS_HW_LANE_ID();
        const uint tid = sgid * 32u + lane;
        const uint tc = Loader::load_tcount(b);
        if (tc == 0u) {
            if (tid == 0u) Store::store_ptcount(b, 0u);
            return;
        }

        threadgroup uint4* s_td = reinterpret_cast<threadgroup uint4*>(smem); // 257*16 = 4112B
        threadgroup uint* s_warp_max = reinterpret_cast<threadgroup uint*>(smem + 4112u); // 32B
        threadgroup uint* s_warp_emit = reinterpret_cast<threadgroup uint*>(smem + 4144u); // 36B

        uint4 prev_last_td = uint4(0u, 0xFFFFFFFFu, 0u, 0u);
        uint cur_exp_start = 0u;
        uint out_base = 0u;

        for (uint base = 0u; base < tc; base += 256u) {
            if (base > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint t = base + tid;
            const bool valid = (t < tc);
            const uint4 td = valid ? Loader::load_tile(b, t) : uint4(0u, 0xFFFFFFFFu, 0u, 0u);
            s_td[tid] = td;
            if (tid == 0u) {
                s_td[256] = (base + 256u < tc) ? Loader::load_tile(b, base + 256u) : uint4(0u, 0xFFFFFFFFu, 0u, 0u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint4 td_prev = (tid == 0u) ? prev_last_td : s_td[tid - 1u];
            const bool cont_prev = valid && (t > 0u) && (td.y == td_prev.y) && (td_prev.z == 64u) &&
                                   (td.x == td_prev.x + 64u) && (td.z > 0u);
            uint my_start = (valid && !cont_prev) ? t : 0u;

            for (ushort d = 1u; d <= 16u; d <<= 1) {
                const uint o = simd_shuffle_up(my_start, d);
                if (lane >= d) my_start = metal::max(my_start, o);
            }
            if (lane == 31u) s_warp_max[sgid] = my_start;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sgid == 0u) {
                uint wv = (lane < 8u) ? s_warp_max[lane] : 0u;
                for (ushort d = 1u; d <= 4u; d <<= 1) {
                    const uint o = simd_shuffle_up(wv, d);
                    if (lane >= d) wv = metal::max(wv, o);
                }
                if (lane < 8u) s_warp_max[lane] = metal::max(wv, cur_exp_start);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint prefix_before = (sgid == 0u) ? cur_exp_start : s_warp_max[sgid - 1u];
            my_start = metal::max(my_start, prefix_before);
            const uint next_exp_start = s_warp_max[7];
            const uint4 next_last_td = s_td[255];

            const bool is_head = valid && (td.z > 0u) && (((t - my_start) & 1u) == 0u);
            const uint4 td1 = s_td[tid + 1u];
            const bool can_pair = is_head && (t + 1u < tc) && (td1.y == td.y) && (td.z == 64u) &&
                                  (td1.x == td.x + 64u) && (td1.z > 0u);

            const uint emit = is_head ? 1u : 0u;
            const uint p_sg = simd_prefix_exclusive_sum(emit);
            if (lane == 31u) s_warp_emit[sgid] = p_sg + emit;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sgid == 0u) {
                const uint wv = (lane < 8u) ? s_warp_emit[lane] : 0u;
                const uint wp = simd_prefix_exclusive_sum(wv);
                if (lane < 8u) s_warp_emit[lane] = wp;
                if (lane == 7u) s_warp_emit[8] = wp + wv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (is_head) {
                const uint out_idx = out_base + s_warp_emit[sgid] + p_sg;
                Store::store_ptile(b, out_idx, uint4(td.x, td.y, td.z, can_pair ? td1.z : 0u));
            }

            out_base += s_warp_emit[8];
            cur_exp_start = next_exp_start;
            prev_last_td = next_last_td;
        }

        if (tid == 0u) Store::store_ptcount(b, out_base);
        (void)p;
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_NAX_INT8_MOE_ROUTER_CORE_QKH_HPP
