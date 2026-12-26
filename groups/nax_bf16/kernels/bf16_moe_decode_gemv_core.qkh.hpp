// SPDX-License-Identifier: Apache-2.0
// Composable Apple Metal 4.0 BF16 3D MoE Decode GEMV Cores (`groups/nax_bf16/`):
//   1. `Bf16MoeDecodeS1SwigluCore` (`src/w8a8/bf16_moe.metal` `BF16_MOE_MODE == 1`):
//      Stage-1 gather-GEMV + SwiGLU `[M, K] x [E, 2*INTER, K] -> [total_pairs, INTER]` bf16.
//      Grid: `(ceilDiv(INTER, 8), total_pairs, 1)`, TG: `(256, 1, 1)` (8 SGs), SMEM: `0 B`.
//   2. `Bf16MoeDecodeS2WsumCore` (`src/w8a8/bf16_moe.metal` `BF16_MOE_MODE == 2`):
//      Stage-2 gather-GEMV across `topk` + weighted sum (+ optional `WITH_SHARED` gated add)
//      `[total_pairs, INTER] x [E, K_OUT, INTER] -> [M, K_OUT]` bf16.
//      Grid: `(ceilDiv(K_OUT, 8), M, 1)`, TG: `(256, 1, 1)` (8 SGs), SMEM: `128 B`.
//
// Zero-overhead fail-closed `[[function_constant]]` specialization for model-fixed shapes
// (`K, INTER, K_TOP` for S1; `K_OUT, INTER, TOPK` for S2), matching v1 0-ULP bit-for-bit.
// Requires `qs_kernel.h` prepended at build time.

#ifndef QS_BF16_MOE_DECODE_GEMV_CORE_QKH_HPP
#define QS_BF16_MOE_DECODE_GEMV_CORE_QKH_HPP

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <metal_stdlib>
#include <metal_simdgroup>

// Fail-closed model-fixed shape function constants (disjoint indices for S1 vs S2).
constant int tnx_fc_bf16_moe_s1_k     [[function_constant(0)]];
constant int tnx_fc_bf16_moe_s1_inter [[function_constant(1)]];
constant int tnx_fc_bf16_moe_s1_ktop  [[function_constant(2)]];

constant int tnx_fc_bf16_moe_s2_kout  [[function_constant(3)]];
constant int tnx_fc_bf16_moe_s2_inter [[function_constant(4)]];
constant int tnx_fc_bf16_moe_s2_topk  [[function_constant(5)]];
#endif

namespace qs_hooks {

// ── Unwrap helpers for MapCore `.in` / `.store` ──────────────────────────────

template <typename T>
struct qs_bf16_moe_unwrap_in {
    typedef typename T::Impl loader_t;
};
template <typename Pro, typename Mid, typename Epi>
struct qs_bf16_moe_unwrap_in<::QsChain<Pro, Mid, Epi>> {
    typedef typename Pro::Impl loader_t;
};

// ── Index & Score Loader Hooks ───────────────────────────────────────────────

template <bool kIndSigned>
struct Bf16MoeS1LoaderImpl {
    QS_STATIC_CONSTEXPR bool ind_signed = kIndSigned;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint load_ind(QS_CONST_REF(Bindings) b, uint pair) {
        if constexpr (kIndSigned) {
            return uint(b.qs__op_inds[pair]);
        } else {
            return b.qs__op_inds[pair];
        }
    }
#endif
};

struct Bf16MoeS1IndU32Loader { typedef Bf16MoeS1LoaderImpl<false> Impl; };
struct Bf16MoeS1IndI32Loader { typedef Bf16MoeS1LoaderImpl<true> Impl; };
// ScKind: 0 = float32, 1 = bfloat16, 2 = float16
template <bool kIndSigned, int kScKind>
struct Bf16MoeS2LoaderImpl {
    QS_STATIC_CONSTEXPR bool ind_signed = kIndSigned;
    QS_STATIC_CONSTEXPR int sc_kind = kScKind;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE uint load_ind(QS_CONST_REF(Bindings) b, uint idx) {
        if constexpr (kIndSigned) {
            return uint(b.qs__op_inds[idx]);
        } else {
            return b.qs__op_inds[idx];
        }
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_score(QS_CONST_REF(Bindings) b, uint idx) {
        if constexpr (kScKind == 1) {
            return float(((const device bfloat*)(b.qs__op_scores))[idx]);
        } else if constexpr (kScKind == 2) {
            return float(((const device half*)(b.qs__op_scores))[idx]);
        } else {
            return float(b.qs__op_scores[idx]);
        }
    }
#endif
};

struct Bf16MoeS2U32F32Loader { typedef Bf16MoeS2LoaderImpl<false, 0> Impl; };
struct Bf16MoeS2U32Bf16Loader { typedef Bf16MoeS2LoaderImpl<false, 1> Impl; };
struct Bf16MoeS2U32F16Loader { typedef Bf16MoeS2LoaderImpl<false, 2> Impl; };
struct Bf16MoeS2I32F32Loader { typedef Bf16MoeS2LoaderImpl<true, 0> Impl; };
struct Bf16MoeS2I32Bf16Loader { typedef Bf16MoeS2LoaderImpl<true, 1> Impl; };
struct Bf16MoeS2I32F16Loader { typedef Bf16MoeS2LoaderImpl<true, 2> Impl; };
// ── Store Hooks ──────────────────────────────────────────────────────────────

struct Bf16MoeS1SwigluStore {
    typedef Bf16MoeS1SwigluStore Impl;
    QS_STATIC_CONSTEXPR bool is_s1 = true;
};

struct Bf16MoeS2PlainStore {
    typedef Bf16MoeS2PlainStore Impl;
    QS_STATIC_CONSTEXPR bool with_shared = false;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void write_out(
        QS_CONST_REF(Bindings) b, int tok, int n, int k_out, float total
    ) {
        ((device bfloat*)(b.qs__op_out))[size_t(tok) * size_t(k_out) + size_t(n)] = bfloat(total);
    }
#endif
};

template <int kGateKind>
struct Bf16MoeS2SharedStoreImpl {
    QS_STATIC_CONSTEXPR bool with_shared = true;
    QS_STATIC_CONSTEXPR int gate_kind = kGateKind;

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void write_out(
        QS_CONST_REF(Bindings) b, int tok, int n, int k_out, float total
    ) {
        float g_val = 0.0f;
        if constexpr (kGateKind == 1) {
            g_val = float(((const device bfloat*)(b.qs__op_gate))[tok]);
        } else if constexpr (kGateKind == 2) {
            g_val = float(((const device half*)(b.qs__op_gate))[tok]);
        } else {
            g_val = float(b.qs__op_gate[tok]);
        }
        const float s_val = float(((const device bfloat*)(b.qs__op_shared))[size_t(tok) * size_t(k_out) + size_t(n)]);
        const float sig = 1.0f / (1.0f + metal::exp(-g_val));
        ((device bfloat*)(b.qs__op_out))[size_t(tok) * size_t(k_out) + size_t(n)] = bfloat(total + s_val * sig);
    }
#endif
};

struct Bf16MoeS2SharedF32Store { typedef Bf16MoeS2SharedStoreImpl<0> Impl; };
struct Bf16MoeS2SharedBf16Store { typedef Bf16MoeS2SharedStoreImpl<1> Impl; };
struct Bf16MoeS2SharedF16Store { typedef Bf16MoeS2SharedStoreImpl<2> Impl; };
// ── Core 1: BF16 MoE Decode Stage-1 + SwiGLU ─────────────────────────────────

} // namespace qs_hooks

namespace qs_cores {

struct Bf16MoeDecodeS1SwigluCore {
    template <typename Binding>
    static constexpr uint32_t smem_bytes() { return 0u; }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        const uint32_t tid_x = qs_sgi * 32u + qs_lane;
        const uint32_t tgid_x = qs_tgid3.x;
        const uint32_t tgid_y = qs_tgid3.y;
        const uint32_t tgid_z = qs_tgid3.z;
#else
        const uint32_t tid_x = 0u;
        const uint32_t tgid_x = 0u;
        const uint32_t tgid_y = 0u;
        const uint32_t tgid_z = 0u;
#endif
        (void)tid_x; (void)tgid_x; (void)tgid_y; (void)tgid_z;

        (void)p;
        (void)tgid_z;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename ::qs_hooks::qs_bf16_moe_unwrap_in<typename Binding::in_t>::loader_t Loader;
        const int K = tnx_fc_bf16_moe_s1_k;
        const int INTER = tnx_fc_bf16_moe_s1_inter;
        const int K_TOP = tnx_fc_bf16_moe_s1_ktop;

        const uint sgid = tid_x >> 5u;
        const uint lane = tid_x & 31u;
        const int i = int(tgid_x) * 8 + int(sgid);
        if (i >= INTER) return;

        const uint pair = tgid_y;
        const uint ex = Loader::load_ind(b, pair);
        const uint tok = pair / uint(K_TOP);

        const device bfloat* x_ptr = (const device bfloat*)(b.qs__op_x) + size_t(tok) * size_t(K);
        const device bfloat* wg_ptr = (const device bfloat*)(b.qs__op_w) + (size_t(ex) * size_t(2 * INTER) + size_t(i)) * size_t(K);
        const device bfloat* wu_ptr = wg_ptr + size_t(INTER) * size_t(K);

        float acc_g = 0.0f;
        float acc_u = 0.0f;
        int k0 = int(lane) * 8;
        if (k0 < K) {
            metal::vec<bfloat, 4> wg0_cur = *(const device metal::vec<bfloat, 4>*)(wg_ptr + k0);
            metal::vec<bfloat, 4> wg1_cur = *(const device metal::vec<bfloat, 4>*)(wg_ptr + k0 + 4);
            metal::vec<bfloat, 4> wu0_cur = *(const device metal::vec<bfloat, 4>*)(wu_ptr + k0);
            metal::vec<bfloat, 4> wu1_cur = *(const device metal::vec<bfloat, 4>*)(wu_ptr + k0 + 4);
            for (; k0 < K; k0 += 256) {
                metal::vec<bfloat, 4> wg0_nxt = metal::vec<bfloat, 4>(0);
                metal::vec<bfloat, 4> wg1_nxt = metal::vec<bfloat, 4>(0);
                metal::vec<bfloat, 4> wu0_nxt = metal::vec<bfloat, 4>(0);
                metal::vec<bfloat, 4> wu1_nxt = metal::vec<bfloat, 4>(0);
                if (k0 + 256 < K) {
                    const int kn = k0 + 256;
                    wg0_nxt = *(const device metal::vec<bfloat, 4>*)(wg_ptr + kn);
                    wg1_nxt = *(const device metal::vec<bfloat, 4>*)(wg_ptr + kn + 4);
                    wu0_nxt = *(const device metal::vec<bfloat, 4>*)(wu_ptr + kn);
                    wu1_nxt = *(const device metal::vec<bfloat, 4>*)(wu_ptr + kn + 4);
                }
                const float4 x0 = float4(*(const device metal::vec<bfloat, 4>*)(x_ptr + k0));
                const float4 x1 = float4(*(const device metal::vec<bfloat, 4>*)(x_ptr + k0 + 4));
                acc_g += metal::dot(x0, float4(wg0_cur)) + metal::dot(x1, float4(wg1_cur));
                acc_u += metal::dot(x0, float4(wu0_cur)) + metal::dot(x1, float4(wu1_cur));
                wg0_cur = wg0_nxt;
                wg1_cur = wg1_nxt;
                wu0_cur = wu0_nxt;
                wu1_cur = wu1_nxt;
            }
        }

        const float g = metal::simd_sum(acc_g);
        const float u = metal::simd_sum(acc_u);
        if (lane == 0u) {
            ((device bfloat*)(b.qs__op_act))[size_t(pair) * size_t(INTER) + size_t(i)] = bfloat((g / (1.0f + metal::exp(-g))) * u);
        }
#else
        (void)b;
        (void)tid_x;
        (void)tgid_x;
        (void)tgid_y;
#endif
    }
};

} // namespace qs_cores

namespace qs_hooks {

// ── Core 2: BF16 MoE Decode Stage-2 + Weighted Sum (+ Optional Shared Gate) ──

} // namespace qs_hooks

namespace qs_cores {

struct Bf16MoeDecodeS2WsumCore {
    // 16 * sizeof(uint) + 16 * sizeof(float) = 128 B
    template <typename Binding>
    static constexpr uint32_t smem_bytes() { return 128u; }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        const uint32_t tid_x = qs_sgi * 32u + qs_lane;
        const uint32_t tgid_x = qs_tgid3.x;
        const uint32_t tgid_y = qs_tgid3.y;
        const uint32_t tgid_z = qs_tgid3.z;
#else
        const uint32_t tid_x = 0u;
        const uint32_t tgid_x = 0u;
        const uint32_t tgid_y = 0u;
        const uint32_t tgid_z = 0u;
#endif
        (void)tid_x; (void)tgid_x; (void)tgid_y; (void)tgid_z;

        (void)p;
        (void)tgid_z;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename ::qs_hooks::qs_bf16_moe_unwrap_in<typename Binding::in_t>::loader_t Loader;
        typedef typename Binding::store_t::Impl Store;

        const int K_OUT = tnx_fc_bf16_moe_s2_kout;
        const int INTER = tnx_fc_bf16_moe_s2_inter;
        const int TOPK = tnx_fc_bf16_moe_s2_topk;

        const uint sgid = tid_x >> 5u;
        const uint lane = tid_x & 31u;
        const uint tid = tid_x;
        const int n = int(tgid_x) * 8 + int(sgid);
        const int tok = int(tgid_y);

        threadgroup uint* ex_tg = reinterpret_cast<threadgroup uint*>(smem);
        threadgroup float* sc_tg = reinterpret_cast<threadgroup float*>(smem + 64u);
        if (TOPK <= 16 && tid < uint(TOPK)) {
            const uint pair_idx = uint(tok * TOPK) + tid;
            ex_tg[tid] = Loader::load_ind(b, pair_idx);
            sc_tg[tid] = Loader::load_score(b, pair_idx);
        }
        if (TOPK <= 16) {
            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        }
        if (n >= K_OUT) return;

        float tok_acc = 0.0f;
        if (INTER == 512 && TOPK >= 1 && TOPK <= 16) {
            const int k0_lo = int(lane) * 8;
            const int k0_hi = k0_lo + 256;
            const device bfloat* w_cur = (const device bfloat*)(b.qs__op_w_dn) + (size_t(ex_tg[0]) * size_t(K_OUT) + size_t(n)) * 512u;
            metal::vec<bfloat, 4> w0_cur = *(const device metal::vec<bfloat, 4>*)(w_cur + k0_lo);
            metal::vec<bfloat, 4> w1_cur = *(const device metal::vec<bfloat, 4>*)(w_cur + k0_lo + 4);
            for (int t = 0; t < TOPK; ++t) {
                const int pair = tok * TOPK + t;
                const device bfloat* x_ptr = (const device bfloat*)(b.qs__op_act) + size_t(pair) * 512u;
                const metal::vec<bfloat, 4> w2 = *(const device metal::vec<bfloat, 4>*)(w_cur + k0_hi);
                const metal::vec<bfloat, 4> w3 = *(const device metal::vec<bfloat, 4>*)(w_cur + k0_hi + 4);
                const float4 x0 = float4(*(const device metal::vec<bfloat, 4>*)(x_ptr + k0_lo));
                const float4 x1 = float4(*(const device metal::vec<bfloat, 4>*)(x_ptr + k0_lo + 4));
                const float4 x2 = float4(*(const device metal::vec<bfloat, 4>*)(x_ptr + k0_hi));
                const float4 x3 = float4(*(const device metal::vec<bfloat, 4>*)(x_ptr + k0_hi + 4));

                const device bfloat* w_nxt = w_cur;
                metal::vec<bfloat, 4> w0_nxt = metal::vec<bfloat, 4>(0);
                metal::vec<bfloat, 4> w1_nxt = metal::vec<bfloat, 4>(0);
                if (t + 1 < TOPK) {
                    w_nxt = (const device bfloat*)(b.qs__op_w_dn) + (size_t(ex_tg[t + 1]) * size_t(K_OUT) + size_t(n)) * 512u;
                    w0_nxt = *(const device metal::vec<bfloat, 4>*)(w_nxt + k0_lo);
                    w1_nxt = *(const device metal::vec<bfloat, 4>*)(w_nxt + k0_lo + 4);
                }

                float expert_acc = metal::dot(x0, float4(w0_cur)) + metal::dot(x1, float4(w1_cur));
                expert_acc += metal::dot(x2, float4(w2)) + metal::dot(x3, float4(w3));
                const float expert_total = metal::simd_sum(expert_acc);
                tok_acc = metal::fma(expert_total, sc_tg[t], tok_acc);
                w_cur = w_nxt;
                w0_cur = w0_nxt;
                w1_cur = w1_nxt;
            }
        } else {
            for (int t = 0; t < TOPK; ++t) {
                const uint pair = uint(tok * TOPK + t);
                const uint ex = (TOPK <= 16) ? ex_tg[t] : Loader::load_ind(b, pair);
                const float w_score = (TOPK <= 16) ? sc_tg[t] : Loader::load_score(b, pair);
                const device bfloat* x_ptr = (const device bfloat*)(b.qs__op_act) + size_t(pair) * size_t(INTER);
                const device bfloat* w_ptr = (const device bfloat*)(b.qs__op_w_dn) + (size_t(ex) * size_t(K_OUT) + size_t(n)) * size_t(INTER);

                float expert_acc = 0.0f;
                int k0 = int(lane) * 8;
                if (k0 < INTER) {
                    metal::vec<bfloat, 4> w0_cur = *(const device metal::vec<bfloat, 4>*)(w_ptr + k0);
                    metal::vec<bfloat, 4> w1_cur = *(const device metal::vec<bfloat, 4>*)(w_ptr + k0 + 4);
                    for (; k0 < INTER; k0 += 256) {
                        metal::vec<bfloat, 4> w0_nxt = metal::vec<bfloat, 4>(0);
                        metal::vec<bfloat, 4> w1_nxt = metal::vec<bfloat, 4>(0);
                        if (k0 + 256 < INTER) {
                            const int kn = k0 + 256;
                            w0_nxt = *(const device metal::vec<bfloat, 4>*)(w_ptr + kn);
                            w1_nxt = *(const device metal::vec<bfloat, 4>*)(w_ptr + kn + 4);
                        }
                        const float4 x0 = float4(*(const device metal::vec<bfloat, 4>*)(x_ptr + k0));
                        const float4 x1 = float4(*(const device metal::vec<bfloat, 4>*)(x_ptr + k0 + 4));
                        expert_acc += metal::dot(x0, float4(w0_cur)) + metal::dot(x1, float4(w1_cur));
                        w0_cur = w0_nxt;
                        w1_cur = w1_nxt;
                    }
                }
                const float expert_total = metal::simd_sum(expert_acc);
                tok_acc = metal::fma(expert_total, w_score, tok_acc);
            }
        }

        if (lane == 0u) {
            Store::write_out(b, tok, n, K_OUT, tok_acc);
        }
#else
        (void)b;
        (void)smem;
        (void)tid_x;
        (void)tgid_x;
        (void)tgid_y;
#endif
    }
};

} // namespace qs_cores

namespace qs_hooks {

} // namespace qs_hooks

#endif // QS_BF16_MOE_DECODE_GEMV_CORE_QKH_HPP
