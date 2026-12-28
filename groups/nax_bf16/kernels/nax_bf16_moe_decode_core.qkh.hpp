// SPDX-License-Identifier: Apache-2.0 AND MIT
// Portions adapted from Apple MLX quantized.h (qmv_fast / qmv) and reduce/col_reduce_small,
// Copyright © 2023-2026 Apple Inc. (MIT License, see LICENSE-MIT).
// Composable Apple Metal 4.0 MLX-Exact Two-Launch MoE Decode Cores (`turbonax_nax_bf16`):
//   1. `MlxAffineMoeDecodeGateUpCore`:
//      Launch 1 — Routed experts gate+up + SwiGLU (`Q4-G64`), optionally folded shared expert
//      gate+up + SwiGLU (`Q8-G128`) and shared-expert gate (`Q8-G64` or BF16 split-8 `gemv_t`).
//      Grid: `(1, total_blocks * M, 1)`, TG: `(32, 2, 1)`, SMEM: `0 B`.
//   2. `MlxAffineMoeDecodeDownCombineCore`:
//      Launch 2 — Routed experts down (`Q4-G64`, `qmv_fast` or `qmv`), optionally folded shared
//      expert down (`Q8-G128`), and exact MLX `col_reduce_small` weighted combine +
//      `sigmoid(gate) * shared`.
//      Grid: `(1, (N / RPS) * M, 1)`, TG: `(32, NPART, 1)`, SMEM: `NPART * RPS * 2 B` (<= 80 B).
//
// Arithmetic contract (0-ULP bit-identical to Apple MLX 0.33.0 normal path & oMLX):
//   - Delegates quantized dot products to `MlxAffineLoaderImpl<BITS, GROUP_SIZE>::qmv_rows`
//     (exact MLX `quantized.h` `load_vector`, `qdot`, lane partition, and `simd_sum` order).
//   - Rounds gate and up outputs to `bfloat` before `swiglu(g, u) = bf16(bf16(g * sigmoid(g)) * u)`
//     using MLX's step-by-step `Sigmoid<bfloat>` rounding in `.mlx_safe` mode.
//   - Rounds every expert's down projection to `bfloat` before `col_reduce_small` combine.
//   - Supports 1..16 rows with strict 0-ULP row invariance (`M = 1` vs `M = 2..16`) and
//     adjacent-row weight block scheduling (`tgid.y = block * M + window_row`).

#ifndef QS_NAX_BF16_MOE_DECODE_CORE_QKH_HPP
#define QS_NAX_BF16_MOE_DECODE_CORE_QKH_HPP

#include "nax_bf16/nax_bf16_mlx_affine_loaders.qkh.hpp"

namespace qs_moe_dec_detail {

struct MlxMath {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    // Exact MLX 0.33.0 `Sigmoid<bfloat>` step-by-step rounding (under `.mlx_safe`).
    static QS_DEVICE QS_FORCEINLINE bfloat sigmoid_bf16(bfloat x_bf) {
        const float g = float(x_bf);
        const bfloat e = bfloat(1.0f + float(bfloat(metal::precise::exp(metal::abs(g)))));
        const bfloat sy = bfloat(metal::precise::divide(1.0f, float(e)));
        return (g < 0.0f) ? sy : bfloat(1.0f - float(sy));
    }

    // Exact compiled `swiglu(gate, up)` in `bfloat`: round both inputs, then `g * sigmoid(g) * u`.
    static QS_DEVICE QS_FORCEINLINE bfloat swiglu_bf16(float gate_f32, float up_f32) {
        const bfloat g = static_cast<bfloat>(gate_f32);
        const bfloat u = static_cast<bfloat>(up_f32);
        const bfloat t = bfloat(float(g) * float(sigmoid_bf16(g)));
        return bfloat(float(t) * float(u));
    }
#endif
};

} // namespace qs_moe_dec_detail

namespace qs_hooks {

// ── Launch 1: Shared Expert Gate+Up Loader Hooks ──

struct MlxAffineQ8G128SharedGateUpLoader {
    QS_STATIC_CONSTEXPR bool fold_shared = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <int RPS, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float4 run_rows(
        QS_CONST_REF(Bindings) b,
        int out_row,
        const device bfloat* x_row,
        int K,
        uint simd_lid
    ) {
        return ::qs_hooks::MlxAffineQ8G128WeightLoader::template qmv_rows<true, RPS, RPS, true>(
            reinterpret_cast<const device uint8_t*>(b.qs__op_sg_w_q),
            reinterpret_cast<const device bfloat*>(b.qs__op_sg_w_scales),
            reinterpret_cast<const device bfloat*>(b.qs__op_sg_w_biases),
            static_cast<size_t>(out_row),
            reinterpret_cast<const device uint8_t*>(b.qs__op_su_w_q),
            reinterpret_cast<const device bfloat*>(b.qs__op_su_w_scales),
            reinterpret_cast<const device bfloat*>(b.qs__op_su_w_biases),
            static_cast<size_t>(out_row),
            x_row,
            K,
            simd_lid
        );
    }

    template <int RPS, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void run_rows_m4(
        QS_CONST_REF(Bindings) b,
        int out_row,
        const device bfloat* x0,
        const device bfloat* x1,
        const device bfloat* x2,
        const device bfloat* x3,
        int K,
        uint simd_lid,
        thread float4& out0,
        thread float4& out1,
        thread float4& out2,
        thread float4& out3
    ) {
        ::qs_hooks::MlxAffineQ8G128WeightLoader::template qmv_rows_m4<true, RPS, RPS>(
            reinterpret_cast<const device uint8_t*>(b.qs__op_sg_w_q),
            reinterpret_cast<const device bfloat*>(b.qs__op_sg_w_scales),
            reinterpret_cast<const device bfloat*>(b.qs__op_sg_w_biases),
            static_cast<size_t>(out_row),
            reinterpret_cast<const device uint8_t*>(b.qs__op_su_w_q),
            reinterpret_cast<const device bfloat*>(b.qs__op_su_w_scales),
            reinterpret_cast<const device bfloat*>(b.qs__op_su_w_biases),
            static_cast<size_t>(out_row),
            x0, x1, x2, x3, K, simd_lid, out0, out1, out2, out3
        );
    }
#endif
};

struct NoSharedGateUpLoader {
    QS_STATIC_CONSTEXPR bool fold_shared = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <int RPS, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float4 run_rows(
        QS_CONST_REF(Bindings),
        int,
        const device bfloat*,
        int,
        uint
    ) {
        return float4(0.0f);
    }

    template <int RPS, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void run_rows_m4(
        QS_CONST_REF(Bindings),
        int,
        const device bfloat*,
        const device bfloat*,
        const device bfloat*,
        const device bfloat*,
        int,
        uint,
        thread float4& out0,
        thread float4& out1,
        thread float4& out2,
        thread float4& out3
    ) {
        out0 = float4(0.0f); out1 = float4(0.0f); out2 = float4(0.0f); out3 = float4(0.0f);
    }
#endif
};

// ── Launch 1: Shared-Expert Gate Loader Hooks ──

struct MlxAffineQ8G64GateLoader {
    QS_STATIC_CONSTEXPR bool fold_gate = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float run_gate(
        QS_CONST_REF(Bindings) b,
        const device bfloat* x_row,
        int K,
        uint simd_lid
    ) {
        const device uint8_t* gw = reinterpret_cast<const device uint8_t*>(b.qs__op_g_w_q);
        const device bfloat* gs = reinterpret_cast<const device bfloat*>(b.qs__op_g_w_scales);
        const device bfloat* gb = reinterpret_cast<const device bfloat*>(b.qs__op_g_w_biases);
        return ::qs_hooks::MlxAffineQ8G64WeightLoader::template qmv_rows<true, 1, 0, true>(
            gw, gs, gb, 0u,
            gw, gs, gb, 0u,
            x_row, K, simd_lid
        ).x;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float4 run_gate_m4(
        QS_CONST_REF(Bindings) b,
        const device bfloat* x0,
        const device bfloat* x1,
        const device bfloat* x2,
        const device bfloat* x3,
        int K,
        uint simd_lid
    ) {
        const device uint8_t* gw = reinterpret_cast<const device uint8_t*>(b.qs__op_g_w_q);
        const device bfloat* gs = reinterpret_cast<const device bfloat*>(b.qs__op_g_w_scales);
        const device bfloat* gb = reinterpret_cast<const device bfloat*>(b.qs__op_g_w_biases);
        float4 o0, o1, o2, o3;
        ::qs_hooks::MlxAffineQ8G64WeightLoader::template qmv_rows_m4<true, 1, 0>(
            gw, gs, gb, 0u, gw, gs, gb, 0u,
            x0, x1, x2, x3, K, simd_lid, o0, o1, o2, o3
        );
        return float4(o0.x, o1.x, o2.x, o3.x);
    }
#endif
};

/// Dense BF16 1-row `gemv_t` split-K (`BN=8, SN=32, TN=4`, `K >= 16` and `K % 1024 == 0`),
/// matching MLX 0.33.0's one-row BF16 `shared_expert_gate` (`1 x K`) bit-for-bit.
struct Bf16Split8GateLoader {
    QS_STATIC_CONSTEXPR bool fold_gate = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    static QS_DEVICE QS_FORCEINLINE void accum_chunk4(
        const device bfloat* x_row,
        const device bfloat* wl,
        int bn,
        thread float& acc
    ) {
        const metal::vec<bfloat, 4> xv = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(x_row + bn);
        const metal::vec<bfloat, 4> wv = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(wl + bn);
        acc += wv[0] * static_cast<float>(xv[0]);
        acc += wv[1] * static_cast<float>(xv[1]);
        acc += wv[2] * static_cast<float>(xv[2]);
        acc += wv[3] * static_cast<float>(xv[3]);
    }

    static QS_DEVICE QS_FORCEINLINE float reduce_sg(float a) {
        a += metal::simd_shuffle_down(a, static_cast<ushort>(16));
        a += metal::simd_shuffle_down(a, static_cast<ushort>(8));
        a += metal::simd_shuffle_down(a, static_cast<ushort>(4));
        a += metal::simd_shuffle_down(a, static_cast<ushort>(2));
        a += metal::simd_shuffle_down(a, static_cast<ushort>(1));
        return a;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float run_gate(
        QS_CONST_REF(Bindings) b,
        const device bfloat* x_row,
        int K,
        uint simd_lid
    ) {
        const device bfloat* wl = reinterpret_cast<const device bfloat*>(b.qs__op_g_w);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        const int blocks = int(uint(K) >> 10u);
        const int lane4 = static_cast<int>(simd_lid) * 4;
        for (int i = 0; i < blocks; ++i) {
            const int base = i * 1024 + lane4;
            accum_chunk4(x_row, wl, base + 0 * 128, a0);
            accum_chunk4(x_row, wl, base + 1 * 128, a1);
            accum_chunk4(x_row, wl, base + 2 * 128, a2);
            accum_chunk4(x_row, wl, base + 3 * 128, a3);
            accum_chunk4(x_row, wl, base + 4 * 128, a4);
            accum_chunk4(x_row, wl, base + 5 * 128, a5);
            accum_chunk4(x_row, wl, base + 6 * 128, a6);
            accum_chunk4(x_row, wl, base + 7 * 128, a7);
        }
        a0 = reduce_sg(a0);
        a1 = reduce_sg(a1);
        a2 = reduce_sg(a2);
        a3 = reduce_sg(a3);
        a4 = reduce_sg(a4);
        a5 = reduce_sg(a5);
        a6 = reduce_sg(a6);
        a7 = reduce_sg(a7);
        float total = a0;
        total += a1;
        total += a2;
        total += a3;
        total += a4;
        total += a5;
        total += a6;
        total += a7;
        return total;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float4 run_gate_m4(
        QS_CONST_REF(Bindings) b,
        const device bfloat* x0,
        const device bfloat* x1,
        const device bfloat* x2,
        const device bfloat* x3,
        int K,
        uint simd_lid
    ) {
        const device bfloat* wl = reinterpret_cast<const device bfloat*>(b.qs__op_g_w);
        const int blocks = int(uint(K) >> 10u);
        const int lane4 = static_cast<int>(simd_lid) * 4;
        float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
#pragma clang loop unroll(disable)
        for (int c = 0; c < 8; ++c) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            const int c_off = lane4 + c * 128;
            for (int i = 0; i < blocks; ++i) {
                const int bn = i * 1024 + c_off;
                const metal::vec<bfloat, 4> wv = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(wl + bn);
                const metal::vec<bfloat, 4> xv0 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(x0 + bn);
                const metal::vec<bfloat, 4> xv1 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(x1 + bn);
                const metal::vec<bfloat, 4> xv2 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(x2 + bn);
                const metal::vec<bfloat, 4> xv3 = *reinterpret_cast<const device metal::vec<bfloat, 4>*>(x3 + bn);
                a0 += wv[0] * static_cast<float>(xv0[0]); a0 += wv[1] * static_cast<float>(xv0[1]);
                a0 += wv[2] * static_cast<float>(xv0[2]); a0 += wv[3] * static_cast<float>(xv0[3]);
                a1 += wv[0] * static_cast<float>(xv1[0]); a1 += wv[1] * static_cast<float>(xv1[1]);
                a1 += wv[2] * static_cast<float>(xv1[2]); a1 += wv[3] * static_cast<float>(xv1[3]);
                a2 += wv[0] * static_cast<float>(xv2[0]); a2 += wv[1] * static_cast<float>(xv2[1]);
                a2 += wv[2] * static_cast<float>(xv2[2]); a2 += wv[3] * static_cast<float>(xv2[3]);
                a3 += wv[0] * static_cast<float>(xv3[0]); a3 += wv[1] * static_cast<float>(xv3[1]);
                a3 += wv[2] * static_cast<float>(xv3[2]); a3 += wv[3] * static_cast<float>(xv3[3]);
            }
            a0 = reduce_sg(a0);
            a1 = reduce_sg(a1);
            a2 = reduce_sg(a2);
            a3 = reduce_sg(a3);
            tot0 = (c == 0) ? a0 : (tot0 + a0);
            tot1 = (c == 0) ? a1 : (tot1 + a1);
            tot2 = (c == 0) ? a2 : (tot2 + a2);
            tot3 = (c == 0) ? a3 : (tot3 + a3);
        }
        return float4(tot0, tot1, tot2, tot3);
    }
#endif
};

struct NoGateLoader {
    QS_STATIC_CONSTEXPR bool fold_gate = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float run_gate(
        QS_CONST_REF(Bindings),
        const device bfloat*,
        int,
        uint
    ) {
        return 0.0f;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float4 run_gate_m4(
        QS_CONST_REF(Bindings),
        const device bfloat*,
        const device bfloat*,
        const device bfloat*,
        const device bfloat*,
        int,
        uint
    ) {
        return float4(0.0f);
    }
#endif
};

// ── Launch 1: SwiGLU BF16 Store Hook ──

struct MlxMoeDecodeSwigluStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y_out[ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <int RPS>
    static QS_DEVICE QS_FORCEINLINE void store_swiglu(
        float4 result,
        device bfloat* yp,
        uint simd_lid
    ) {
        QS_STATIC_ASSERT(RPS == 2, "MlxMoeDecodeSwigluStore expects RPS == 2");
        if (simd_lid == 0u) {
            yp[0] = ::qs_moe_dec_detail::MlxMath::swiglu_bf16(result.x, result.z);
            yp[1] = ::qs_moe_dec_detail::MlxMath::swiglu_bf16(result.y, result.w);
        }
    }

    static QS_DEVICE QS_FORCEINLINE void store_scalar(
        float val,
        device bfloat* yp,
        uint simd_lid
    ) {
        if (simd_lid == 0u) {
            yp[0] = static_cast<bfloat>(val);
        }
    }
#endif
};

// ── Launch 2: Shared Expert Down Loader Hooks ──

struct MlxAffineQ8G128SharedDownLoader {
    QS_STATIC_CONSTEXPR bool fold_shared = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <bool FAST, int RPS, bool X_AL16 = false, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float4 run_down(
        QS_CONST_REF(Bindings) b,
        int out_row,
        const device bfloat* x_row,
        int KS,
        uint simd_lid
    ) {
        const device uint8_t* sw = reinterpret_cast<const device uint8_t*>(b.qs__op_sd_w_q);
        const device bfloat* ss = reinterpret_cast<const device bfloat*>(b.qs__op_sd_w_scales);
        const device bfloat* sb = reinterpret_cast<const device bfloat*>(b.qs__op_sd_w_biases);
        return ::qs_hooks::MlxAffineQ8G128WeightLoader::template qmv_rows<FAST, RPS, 0, X_AL16>(
            sw, ss, sb, static_cast<size_t>(out_row),
            sw, ss, sb, static_cast<size_t>(out_row),
            x_row, KS, simd_lid
        );
    }
#endif
};

struct NoSharedDownLoader {
    QS_STATIC_CONSTEXPR bool fold_shared = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <bool FAST, int RPS, bool X_AL16 = false, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float4 run_down(
        QS_CONST_REF(Bindings),
        int,
        const device bfloat*,
        int,
        uint
    ) {
        return float4(0.0f);
    }
#endif
};

// ── Launch 2: Policy Hooks (RPS x TOPK x FAST) ──

struct MoeDecodeDownFastRps2Topk8Policy {
    QS_STATIC_CONSTEXPR int kRps = 2;
    QS_STATIC_CONSTEXPR int kTopk = 8;
    QS_STATIC_CONSTEXPR bool kRoutedFast = true;
    QS_STATIC_CONSTEXPR bool kSharedFast = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }
};

struct MoeDecodeDownFastRps4Topk8Policy {
    QS_STATIC_CONSTEXPR int kRps = 4;
    QS_STATIC_CONSTEXPR int kTopk = 8;
    QS_STATIC_CONSTEXPR bool kRoutedFast = true;
    QS_STATIC_CONSTEXPR bool kSharedFast = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }
};

struct MoeDecodeDownGenRps2Topk8Policy {
    QS_STATIC_CONSTEXPR int kRps = 2;
    QS_STATIC_CONSTEXPR int kTopk = 8;
    QS_STATIC_CONSTEXPR bool kRoutedFast = false;
    QS_STATIC_CONSTEXPR bool kSharedFast = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }
};

struct MoeDecodeDownGenRps4Topk8Policy {
    QS_STATIC_CONSTEXPR int kRps = 4;
    QS_STATIC_CONSTEXPR int kTopk = 8;
    QS_STATIC_CONSTEXPR bool kRoutedFast = false;
    QS_STATIC_CONSTEXPR bool kSharedFast = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }
};

// ── Launch 2: Combine Store Hooks ──

struct MlxMoeCombineInlineGateStore {
    QS_STATIC_CONSTEXPR bool inline_gate = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y_out[ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <int TOPK, int RPS>
    static QS_DEVICE QS_FORCEINLINE bfloat col_reduce_topk8(
        const threadgroup bfloat* part,
        const device bfloat* scores_row,
        int lid
    ) {
        QS_STATIC_ASSERT(TOPK == 8, "col_reduce_topk8 requires TOPK == 8");
        const bfloat z = bfloat(0.0f);
        const bfloat l0 = bfloat(float(bfloat(float(part[0 * RPS + lid]) * float(scores_row[0]))) + float(z));
        const bfloat l1 = bfloat(float(bfloat(float(part[1 * RPS + lid]) * float(scores_row[1]))) + float(z));
        const bfloat l2 = bfloat(float(bfloat(float(part[2 * RPS + lid]) * float(scores_row[2]))) + float(z));
        const bfloat l3 = bfloat(float(bfloat(float(part[3 * RPS + lid]) * float(scores_row[3]))) + float(z));
        const bfloat l4 = bfloat(float(bfloat(float(part[4 * RPS + lid]) * float(scores_row[4]))) + float(z));
        const bfloat l5 = bfloat(float(bfloat(float(part[5 * RPS + lid]) * float(scores_row[5]))) + float(z));
        const bfloat l6 = bfloat(float(bfloat(float(part[6 * RPS + lid]) * float(scores_row[6]))) + float(z));
        const bfloat l7 = bfloat(float(bfloat(float(part[7 * RPS + lid]) * float(scores_row[7]))) + float(z));
        bfloat acc = l0;
        acc = bfloat(float(l1) + float(acc));
        acc = bfloat(float(l2) + float(acc));
        acc = bfloat(float(l3) + float(acc));
        acc = bfloat(float(l4) + float(acc));
        acc = bfloat(float(l5) + float(acc));
        acc = bfloat(float(l6) + float(acc));
        acc = bfloat(float(l7) + float(acc));
        return acc;
    }

    template <int TOPK, int RPS, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void combine_and_store(
        QS_CONST_REF(Bindings) b,
        const threadgroup bfloat* part,
        const device bfloat* x_row,
        const device bfloat* scores_row,
        uint window_row,
        int K,
        int KS,
        int N,
        int h,
        uint simd_lid
    ) {
        const bfloat acc = col_reduce_topk8<TOPK, RPS>(part, scores_row, static_cast<int>(simd_lid));
        const bfloat gate_val = x_row[static_cast<size_t>(TOPK * K + KS)];
        const bfloat shared_val = part[TOPK * RPS + static_cast<int>(simd_lid)];
        const bfloat sg = ::qs_moe_dec_detail::MlxMath::sigmoid_bf16(gate_val);
        const bfloat sh = bfloat(float(sg) * float(shared_val));
        device bfloat* y_row = reinterpret_cast<device bfloat*>(b.qs__op_y_out) +
            static_cast<size_t>(window_row) * static_cast<size_t>(N);
        y_row[h] = bfloat(float(acc) + float(sh));
    }
#endif
};

struct MlxMoeCombineExternalSharedStore {
    QS_STATIC_CONSTEXPR bool inline_gate = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        ctx.qs__op_y_out[ctx.col_idx] = v;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <int TOPK, int RPS, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void combine_and_store(
        QS_CONST_REF(Bindings) b,
        const threadgroup bfloat* part,
        const device bfloat*,
        const device bfloat* scores_row,
        uint window_row,
        int,
        int,
        int N,
        int h,
        uint simd_lid
    ) {
        const bfloat acc = MlxMoeCombineInlineGateStore::template col_reduce_topk8<TOPK, RPS>(
            part, scores_row, static_cast<int>(simd_lid)
        );
        const bfloat gate_val = reinterpret_cast<const device bfloat*>(b.qs__op_sg_logit)[window_row];
        const bfloat shared_val = reinterpret_cast<const device bfloat*>(b.qs__op_sh_in)[
            static_cast<size_t>(window_row) * static_cast<size_t>(N) + static_cast<size_t>(h)];
        const bfloat sg = ::qs_moe_dec_detail::MlxMath::sigmoid_bf16(gate_val);
        const bfloat sh = bfloat(float(sg) * float(shared_val));
        device bfloat* y_row = reinterpret_cast<device bfloat*>(b.qs__op_y_out) +
            static_cast<size_t>(window_row) * static_cast<size_t>(N);
        y_row[h] = bfloat(float(acc) + float(sh));
    }
#endif
};

} // namespace qs_hooks

namespace qs_cores {

// Unwrap `QsChain<Id, Routed, Shared>` (`.in`) and `QsChain<Id, Store, Aux>` (`.store`).
template <typename T>
struct qs_moe_dec_in_unwrap;

template <typename Pro, typename RoutedT, typename SharedT>
struct qs_moe_dec_in_unwrap<::QsChain<Pro, RoutedT, SharedT>> {
    typedef RoutedT routed_t;
    typedef SharedT shared_t;
};

template <typename T>
struct qs_moe_dec_store_unwrap;

template <typename Pro, typename StoreT, typename AuxT>
struct qs_moe_dec_store_unwrap<::QsChain<Pro, StoreT, AuxT>> {
    typedef StoreT store_t;
    typedef AuxT aux_t;
};

/// Composable Launch-1 Core: Routed Gate+Up+SwiGLU + optional Folded Shared Gate+Up+SwiGLU
/// + optional Folded Shared-Expert Gate (`M = 1..16`, `NSG = 2, RPS = 2`, 0 B SMEM).
///
/// Split into two separate Metal PSOs via `ENABLE_M4`:
///   - `MlxAffineMoeDecodeGateUpCore` (`ENABLE_M4 = false`): single-row shared control flow
///     matching pre-#212 (`7799b9b1`) with Batch 16's vectorized `MlxAffineLoaderImpl` loads,
///     for `M < MULTI_ROW_SHARED_MIN_M` (and routed-only for all `M`). Zero `run_rows_m4` code
///     or 16-accumulator register bloat; grid `(1, total_blocks * M, 1)`.
///   - `MlxAffineMoeDecodeGateUpM4Core` (`ENABLE_M4 = true`): 4-row weight-amortized shared
///     path for folded `M >= MULTI_ROW_SHARED_MIN_M`; grid
///     `(1, shared_blocks * ceil(M / 4) + routed_blocks * M, 1)`.
template <bool ENABLE_M4>
struct MlxAffineMoeDecodeGateUpCoreImpl {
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
        typedef qs_moe_dec_in_unwrap<typename Binding::in_t> InUnwrap;
        typedef qs_moe_dec_store_unwrap<typename Binding::store_t> StoreUnwrap;
        typedef typename InUnwrap::routed_t RoutedLoader;
        typedef typename InUnwrap::shared_t SharedLoader;
        typedef typename StoreUnwrap::aux_t GateLoader;
        typedef typename StoreUnwrap::store_t Store;

        constexpr int RPS = 2;
        constexpr int NSG = 2;
        constexpr int ROWS = NSG * RPS;

        const uint simd_gid = QS_HW_WARP_ID();
        const uint simd_lid = QS_HW_LANE_ID();

        const uint M = p.qs__op_m_dim;
        const int K = static_cast<int>(p.qs__op_k_dim);
        const int NI = static_cast<int>(p.qs__op_ni_dim);
        const int NS = static_cast<int>(p.qs__op_ns_dim);
        const int TOPK = static_cast<int>(p.qs__op_topk);
        const uint E = p.qs__op_num_experts;

        const uint tgy = QS_BLOCK_IDX_Y();
        const size_t y_stride = static_cast<size_t>(TOPK * NI) +
            (SharedLoader::fold_shared ? static_cast<size_t>(NS) : 0u) +
            (GateLoader::fold_gate ? 1u : 0u);
        const device bfloat* x_base = reinterpret_cast<const device bfloat*>(b.qs__op_x_in);
        device bfloat* y_base = reinterpret_cast<device bfloat*>(b.qs__op_y_out);

        if constexpr (ENABLE_M4 && (GateLoader::fold_gate || SharedLoader::fold_shared)) {
            const uint ns_blocks = SharedLoader::fold_shared ? (uint(NS) >> 2u) : 0u;
            const uint shared_blocks = (GateLoader::fold_gate ? 1u : 0u) + ns_blocks;
            const uint shared_row_tiles = (M + 3u) >> 2u;
            const uint shared_tgs = shared_blocks * shared_row_tiles;

            if (tgy < shared_tgs) {
                const uint r_tile = tgy % shared_row_tiles;
                uint sb_idx = tgy / shared_row_tiles;
                const uint row0 = r_tile << 2u;

                // Multi-row (M >= MULTI_ROW_SHARED_MIN_M): amortize shared weights across up to 4 rows per TG.
                const size_t k_sz = static_cast<size_t>(uint(K));
                const device bfloat* x0 = x_base + static_cast<size_t>(row0) * k_sz;
                const device bfloat* x1 = (row0 + 1u < M) ? (x0 + k_sz) : x0;
                const device bfloat* x2 = (row0 + 2u < M) ? (x1 + k_sz) : x0;
                const device bfloat* x3 = (row0 + 3u < M) ? (x2 + k_sz) : x0;
                if constexpr (GateLoader::fold_gate) {
                    if (sb_idx == 0u) {
                        if (simd_gid == 0u) {
                            const float4 gv = GateLoader::run_gate_m4(b, x0, x1, x2, x3, K, simd_lid);
                            const size_t g_off = static_cast<size_t>(TOPK * NI) +
                                (SharedLoader::fold_shared ? static_cast<size_t>(NS) : 0u);
                            Store::store_scalar(gv.x, y_base + static_cast<size_t>(row0 + 0u) * y_stride + g_off, simd_lid);
                            if (row0 + 1u < M) Store::store_scalar(gv.y, y_base + static_cast<size_t>(row0 + 1u) * y_stride + g_off, simd_lid);
                            if (row0 + 2u < M) Store::store_scalar(gv.z, y_base + static_cast<size_t>(row0 + 2u) * y_stride + g_off, simd_lid);
                            if (row0 + 3u < M) Store::store_scalar(gv.w, y_base + static_cast<size_t>(row0 + 3u) * y_stride + g_off, simd_lid);
                        }
                        return;
                    }
                    sb_idx -= 1u;
                }
                if constexpr (SharedLoader::fold_shared) {
                    const int out_row = int(sb_idx) * ROWS + static_cast<int>(simd_gid) * RPS;
                    float4 o0, o1, o2, o3;
                    SharedLoader::template run_rows_m4<RPS>(b, out_row, x0, x1, x2, x3, K, simd_lid, o0, o1, o2, o3);
                    const size_t sh_off = static_cast<size_t>(TOPK * NI + out_row);
                    Store::template store_swiglu<RPS>(o0, y_base + static_cast<size_t>(row0 + 0u) * y_stride + sh_off, simd_lid);
                    if (row0 + 1u < M) Store::template store_swiglu<RPS>(o1, y_base + static_cast<size_t>(row0 + 1u) * y_stride + sh_off, simd_lid);
                    if (row0 + 2u < M) Store::template store_swiglu<RPS>(o2, y_base + static_cast<size_t>(row0 + 2u) * y_stride + sh_off, simd_lid);
                    if (row0 + 3u < M) Store::template store_swiglu<RPS>(o3, y_base + static_cast<size_t>(row0 + 3u) * y_stride + sh_off, simd_lid);
                }
                return;
            }

            const uint rt = tgy - shared_tgs;
            const uint window_row = rt % M;
            const uint b_idx = rt / M;

            const device bfloat* x_row = x_base + static_cast<size_t>(window_row) * static_cast<size_t>(uint(K));
            const device uint32_t* rhs_row = b.qs__op_rhs + static_cast<size_t>(window_row) * static_cast<size_t>(uint(TOPK));
            device bfloat* y_row = y_base + static_cast<size_t>(window_row) * y_stride;

            const uint ni_blocks = uint(NI) >> 2u;
            const int slot = int(b_idx / ni_blocks);
            if (slot >= TOPK) return;
            const int out_row = int(b_idx % ni_blocks) * ROWS + static_cast<int>(simd_gid) * RPS;
            const uint32_t expert_u = rhs_row[slot];
            if (expert_u >= E) return;
            const size_t expert = static_cast<size_t>(expert_u);

            const device uint8_t* w_bytes = reinterpret_cast<const device uint8_t*>(b.qs__op_w_q);
            const device bfloat* w_s = reinterpret_cast<const device bfloat*>(b.qs__op_w_scales);
            const device bfloat* w_b = reinterpret_cast<const device bfloat*>(b.qs__op_w_biases);
            const float4 res = RoutedLoader::template qmv_rows<true, RPS, RPS, true>(
                w_bytes, w_s, w_b, expert * static_cast<size_t>(2 * NI) + static_cast<size_t>(out_row),
                w_bytes, w_s, w_b, expert * static_cast<size_t>(2 * NI) + static_cast<size_t>(NI + out_row),
                x_row, K, simd_lid
            );
            Store::template store_swiglu<RPS>(
                res,
                y_row + static_cast<size_t>(slot) * static_cast<size_t>(NI) + static_cast<size_t>(out_row),
                simd_lid
            );
        } else {
            // Pre-#212 (`7799b9b1`) single-row shared control flow with Batch 16 vectorized loads
            // (zero m4 code / register pressure).
            const uint window_row = (M == 1u) ? 0u : (tgy % M);
            int b_idx = static_cast<int>((M == 1u) ? tgy : (tgy / M));

            const device bfloat* x_row = x_base + static_cast<size_t>(window_row) * static_cast<size_t>(K);
            const device uint32_t* rhs_row = b.qs__op_rhs + static_cast<size_t>(window_row) * static_cast<size_t>(TOPK);
            device bfloat* y_row = y_base + static_cast<size_t>(window_row) * y_stride;

            if constexpr (GateLoader::fold_gate) {
                if (b_idx == 0) {
                    if (simd_gid == 0u) {
                        const float g_val = GateLoader::run_gate(b, x_row, K, simd_lid);
                        const size_t g_off = static_cast<size_t>(TOPK * NI) +
                            (SharedLoader::fold_shared ? static_cast<size_t>(NS) : 0u);
                        Store::store_scalar(g_val, y_row + g_off, simd_lid);
                    }
                    return;
                }
                b_idx -= 1;
            }

            if constexpr (SharedLoader::fold_shared) {
                const int ns_blocks = NS / ROWS;
                if (b_idx < ns_blocks) {
                    const int out_row = b_idx * ROWS + static_cast<int>(simd_gid) * RPS;
                    const float4 res = SharedLoader::template run_rows<RPS>(b, out_row, x_row, K, simd_lid);
                    Store::template store_swiglu<RPS>(res, y_row + static_cast<size_t>(TOPK * NI + out_row), simd_lid);
                    return;
                }
                b_idx -= ns_blocks;
            }

            const int ni_blocks = NI / ROWS;
            const int slot = b_idx / ni_blocks;
            if (slot >= TOPK) return;
            const int out_row = (b_idx % ni_blocks) * ROWS + static_cast<int>(simd_gid) * RPS;
            const uint32_t expert_u = rhs_row[slot];
            if (expert_u >= E) return;
            const size_t expert = static_cast<size_t>(expert_u);

            const device uint8_t* w_bytes = reinterpret_cast<const device uint8_t*>(b.qs__op_w_q);
            const device bfloat* w_s = reinterpret_cast<const device bfloat*>(b.qs__op_w_scales);
            const device bfloat* w_b = reinterpret_cast<const device bfloat*>(b.qs__op_w_biases);
            const float4 res = RoutedLoader::template qmv_rows<true, RPS, RPS, true>(
                w_bytes, w_s, w_b, expert * static_cast<size_t>(2 * NI) + static_cast<size_t>(out_row),
                w_bytes, w_s, w_b, expert * static_cast<size_t>(2 * NI) + static_cast<size_t>(NI + out_row),
                x_row, K, simd_lid
            );
            Store::template store_swiglu<RPS>(
                res,
                y_row + static_cast<size_t>(slot) * static_cast<size_t>(NI) + static_cast<size_t>(out_row),
                simd_lid
            );
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

using MlxAffineMoeDecodeGateUpCore = MlxAffineMoeDecodeGateUpCoreImpl<false>;
using MlxAffineMoeDecodeGateUpM4Core = MlxAffineMoeDecodeGateUpCoreImpl<true>;

/// Composable Launch-2 Core: Routed Down + optional Folded Shared Down + MLX `col_reduce_small`
/// Weighted Combine + `sigmoid(gate) * shared` (`M = 1..16`, `TG = (32, NPART, 1)`).
struct MlxAffineMoeDecodeDownCombineCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        typedef qs_moe_dec_in_unwrap<typename Binding::in_t> InUnwrap;
        typedef qs_moe_dec_store_unwrap<typename Binding::store_t> StoreUnwrap;
        constexpr qs_u32 npart = InUnwrap::shared_t::fold_shared
            ? static_cast<qs_u32>(StoreUnwrap::aux_t::kTopk + 1)
            : static_cast<qs_u32>(StoreUnwrap::aux_t::kTopk);
        constexpr qs_u32 raw = npart * static_cast<qs_u32>(StoreUnwrap::aux_t::kRps) * 2u;
        return (raw + 15u) & ~15u;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef qs_moe_dec_in_unwrap<typename Binding::in_t> InUnwrap;
        typedef qs_moe_dec_store_unwrap<typename Binding::store_t> StoreUnwrap;
        typedef typename InUnwrap::routed_t RoutedLoader;
        typedef typename InUnwrap::shared_t SharedLoader;
        typedef typename StoreUnwrap::aux_t Policy;
        typedef typename StoreUnwrap::store_t Store;

        constexpr int RPS = Policy::kRps;
        constexpr int TOPK = Policy::kTopk;
        constexpr bool ROUTED_FAST = Policy::kRoutedFast;
        constexpr bool SHARED_FAST = Policy::kSharedFast;
        constexpr bool FOLD_SHARED = SharedLoader::fold_shared;
        constexpr bool INLINE_GATE = Store::inline_gate;
        QS_STATIC_ASSERT(!INLINE_GATE || FOLD_SHARED, "Inline gate combine requires folded shared expert");

        const uint simd_gid = QS_HW_WARP_ID();
        const uint simd_lid = QS_HW_LANE_ID();
        const int slot = static_cast<int>(simd_gid);

        const uint M = p.qs__op_m_dim;
        const int K = static_cast<int>(p.qs__op_k_dim);
        const int KS = static_cast<int>(p.qs__op_ks_dim);
        const int N = static_cast<int>(p.qs__op_n_dim);
        const uint E = p.qs__op_num_experts;

        const uint tgy = QS_BLOCK_IDX_Y();
        const uint window_row = (M == 1u) ? 0u : (tgy % M);
        const int out_row = static_cast<int>((M == 1u) ? tgy : (tgy / M)) * RPS;
        if (out_row >= N) return;

        const size_t x_stride = static_cast<size_t>(TOPK * K) +
            (FOLD_SHARED ? static_cast<size_t>(KS) : 0u) +
            (INLINE_GATE ? 1u : 0u);
        const device bfloat* x_row = reinterpret_cast<const device bfloat*>(b.qs__op_x_in) +
            static_cast<size_t>(window_row) * x_stride;
        const device uint32_t* rhs_row = b.qs__op_rhs +
            static_cast<size_t>(window_row) * static_cast<size_t>(TOPK);
        const device bfloat* scores_row = reinterpret_cast<const device bfloat*>(b.qs__op_scores) +
            static_cast<size_t>(window_row) * static_cast<size_t>(TOPK);

        threadgroup bfloat* part = reinterpret_cast<threadgroup bfloat*>(smem);
        float4 result = float4(0.0f);

        // `INLINE_GATE` makes `x_stride = TOPK * K + KS + 1` odd -> 2-byte aligned on odd rows
        // when `M > 1` (`RPS == 4`); `M == 1` (`RPS == 2`) or `!INLINE_GATE` is 16-byte aligned!
        constexpr bool X_AL16 = (!INLINE_GATE) || (RPS == 2);
        if constexpr (FOLD_SHARED) {
            if (slot == TOPK) {
                result = SharedLoader::template run_down<SHARED_FAST, RPS, X_AL16>(
                    b, out_row, x_row + static_cast<size_t>(TOPK * K), KS, simd_lid
                );
            } else {
                const uint32_t expert_u = rhs_row[slot];
                if (expert_u < E) {
                    const size_t expert = static_cast<size_t>(expert_u);
                    const device uint8_t* w_bytes = reinterpret_cast<const device uint8_t*>(b.qs__op_w_q);
                    const device bfloat* w_s = reinterpret_cast<const device bfloat*>(b.qs__op_w_scales);
                    const device bfloat* w_b = reinterpret_cast<const device bfloat*>(b.qs__op_w_biases);
                    result = RoutedLoader::template qmv_rows<ROUTED_FAST, RPS, 0, X_AL16>(
                        w_bytes, w_s, w_b, expert * static_cast<size_t>(N) + static_cast<size_t>(out_row),
                        w_bytes, w_s, w_b, expert * static_cast<size_t>(N) + static_cast<size_t>(out_row),
                        x_row + static_cast<size_t>(slot * K), K, simd_lid
                    );
                }
            }
        } else {
            const uint32_t expert_u = rhs_row[slot];
            if (expert_u < E) {
                const size_t expert = static_cast<size_t>(expert_u);
                const device uint8_t* w_bytes = reinterpret_cast<const device uint8_t*>(b.qs__op_w_q);
                const device bfloat* w_s = reinterpret_cast<const device bfloat*>(b.qs__op_w_scales);
                const device bfloat* w_b = reinterpret_cast<const device bfloat*>(b.qs__op_w_biases);
                result = RoutedLoader::template qmv_rows<ROUTED_FAST, RPS, 0, X_AL16>(
                    w_bytes, w_s, w_b, expert * static_cast<size_t>(N) + static_cast<size_t>(out_row),
                    w_bytes, w_s, w_b, expert * static_cast<size_t>(N) + static_cast<size_t>(out_row),
                    x_row + static_cast<size_t>(slot * K), K, simd_lid
                );
            }
        }

        if (simd_lid == 0u) {
            part[slot * RPS + 0] = static_cast<bfloat>(result.x);
            if constexpr (RPS >= 2) part[slot * RPS + 1] = static_cast<bfloat>(result.y);
            if constexpr (RPS >= 3) part[slot * RPS + 2] = static_cast<bfloat>(result.z);
            if constexpr (RPS >= 4) part[slot * RPS + 3] = static_cast<bfloat>(result.w);
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

        if (simd_gid == 0u && static_cast<int>(simd_lid) < RPS) {
            const int h = out_row + static_cast<int>(simd_lid);
            Store::template combine_and_store<TOPK, RPS>(
                b, part, x_row, scores_row, window_row, K, KS, N, h, simd_lid
            );
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_NAX_BF16_MOE_DECODE_CORE_QKH_HPP
