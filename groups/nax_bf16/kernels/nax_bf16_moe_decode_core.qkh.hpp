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
    QS_STATIC_CONSTEXPR bool dedup_rows = false;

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
        return ::qs_hooks::MlxAffineQ8G128WeightLoader::template qmv_rows<true, RPS, RPS>(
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
#endif
};

struct NoSharedGateUpLoader {
    QS_STATIC_CONSTEXPR bool fold_shared = false;
    QS_STATIC_CONSTEXPR bool dedup_rows = false;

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
#endif
};

/// Multi-row (`M = 2..16`, <=8-row windows) weight-dedup Launch-1 loader hook with folded
/// shared Q8-G128 expert: reads shared gate+up weights ONCE across up to 8 rows and deduplicates
/// colliding routed Q4-G64 experts via warp-parallel `simd_ballot` (0-ULP identical to `M = 1`).
struct MlxAffineMoeDecodeDedupSharedGateUpLoader {
    QS_STATIC_CONSTEXPR bool fold_shared = true;
    QS_STATIC_CONSTEXPR bool dedup_rows = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <int RPS, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE ::qs_hooks::MlxAffineQ8G128WeightLoader::QmvMulti8Result run_rows_dedup(
        QS_CONST_REF(Bindings) b,
        int out_row,
        const device bfloat* x_win,
        size_t x_stride,
        int K,
        uint row_mask,
        uint simd_lid
    ) {
        return ::qs_hooks::MlxAffineQ8G128WeightLoader::template qmv_rows_masked8<true, RPS, RPS>(
            reinterpret_cast<const device uint8_t*>(b.qs__op_sg_w_q),
            reinterpret_cast<const device bfloat*>(b.qs__op_sg_w_scales),
            reinterpret_cast<const device bfloat*>(b.qs__op_sg_w_biases),
            static_cast<size_t>(out_row),
            reinterpret_cast<const device uint8_t*>(b.qs__op_su_w_q),
            reinterpret_cast<const device bfloat*>(b.qs__op_su_w_scales),
            reinterpret_cast<const device bfloat*>(b.qs__op_su_w_biases),
            static_cast<size_t>(out_row),
            x_win,
            x_stride,
            K,
            row_mask,
            simd_lid
        );
    }
#endif
};

/// Multi-row (`M = 2..16`, <=8-row windows) weight-dedup Launch-1 loader hook for external
/// shared expert mode: deduplicates colliding routed Q4-G64 experts across up to 8 rows.
struct MlxAffineMoeDecodeDedupRoutedGateUpLoader {
    QS_STATIC_CONSTEXPR bool fold_shared = false;
    QS_STATIC_CONSTEXPR bool dedup_rows = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }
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
        return ::qs_hooks::MlxAffineQ8G64WeightLoader::template qmv_rows<true, 1, 0>(
            gw, gs, gb, 0u,
            gw, gs, gb, 0u,
            x_row, K, simd_lid
        ).x;
    }

    template <typename StoreT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void run_gate_dedup(
        QS_CONST_REF(Bindings) b,
        const device bfloat* x_win,
        device bfloat* y_win,
        size_t y_stride,
        size_t g_off,
        int K,
        uint win_m,
        uint simd_gid,
        uint simd_lid
    ) {
        if (simd_gid != 0u) return;
        const device uint8_t* gw = reinterpret_cast<const device uint8_t*>(b.qs__op_g_w_q);
        const device bfloat* gs = reinterpret_cast<const device bfloat*>(b.qs__op_g_w_scales);
        const device bfloat* gb = reinterpret_cast<const device bfloat*>(b.qs__op_g_w_biases);
        const uint row_mask = (1u << win_m) - 1u;
        const ::qs_hooks::MlxAffineQ8G64WeightLoader::QmvMulti8Result res =
            ::qs_hooks::MlxAffineQ8G64WeightLoader::template qmv_rows_masked8<true, 1, 0>(
                gw, gs, gb, 0u,
                gw, gs, gb, 0u,
                x_win, static_cast<size_t>(K), K, row_mask, simd_lid
            );
        StoreT::store_scalar(res.m0.x, y_win + 0u * y_stride + g_off, simd_lid);
        if (win_m > 1u) StoreT::store_scalar(res.m1.x, y_win + 1u * y_stride + g_off, simd_lid);
        if (win_m > 2u) StoreT::store_scalar(res.m2.x, y_win + 2u * y_stride + g_off, simd_lid);
        if (win_m > 3u) StoreT::store_scalar(res.m3.x, y_win + 3u * y_stride + g_off, simd_lid);
        if (win_m > 4u) {
            StoreT::store_scalar(res.m4.x, y_win + 4u * y_stride + g_off, simd_lid);
            if (win_m > 5u) StoreT::store_scalar(res.m5.x, y_win + 5u * y_stride + g_off, simd_lid);
            if (win_m > 6u) StoreT::store_scalar(res.m6.x, y_win + 6u * y_stride + g_off, simd_lid);
            if (win_m > 7u) StoreT::store_scalar(res.m7.x, y_win + 7u * y_stride + g_off, simd_lid);
        }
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
        const float x0 = static_cast<float>(x_row[bn + 0]);
        const float x1 = static_cast<float>(x_row[bn + 1]);
        const float x2 = static_cast<float>(x_row[bn + 2]);
        const float x3 = static_cast<float>(x_row[bn + 3]);
        const bfloat w0 = wl[bn + 0];
        const bfloat w1 = wl[bn + 1];
        const bfloat w2 = wl[bn + 2];
        const bfloat w3 = wl[bn + 3];
        acc += w0 * x0;
        acc += w1 * x1;
        acc += w2 * x2;
        acc += w3 * x3;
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
        const int blocks = K / 1024;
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

    struct Split8Acc {
        float a0, a1, a2, a3, a4, a5, a6, a7;
    };

    static QS_DEVICE QS_FORCEINLINE void accum_chunk4_w(
        const device bfloat* x_row,
        bfloat w0,
        bfloat w1,
        bfloat w2,
        bfloat w3,
        int bn,
        thread float& acc
    ) {
        const float x0 = static_cast<float>(x_row[bn + 0]);
        const float x1 = static_cast<float>(x_row[bn + 1]);
        const float x2 = static_cast<float>(x_row[bn + 2]);
        const float x3 = static_cast<float>(x_row[bn + 3]);
        acc += w0 * x0;
        acc += w1 * x1;
        acc += w2 * x2;
        acc += w3 * x3;
    }

    static QS_DEVICE QS_FORCEINLINE void accum_sub4_lane(
        const device bfloat* wl,
        int bn,
        const device bfloat* x0,
        const device bfloat* x1,
        const device bfloat* x2,
        const device bfloat* x3,
        uint sub_m,
        thread float& a0,
        thread float& a1,
        thread float& a2,
        thread float& a3
    ) {
        const bfloat w0 = wl[bn + 0];
        const bfloat w1 = wl[bn + 1];
        const bfloat w2 = wl[bn + 2];
        const bfloat w3 = wl[bn + 3];
        accum_chunk4_w(x0, w0, w1, w2, w3, bn, a0);
        if (sub_m > 1u) accum_chunk4_w(x1, w0, w1, w2, w3, bn, a1);
        if (sub_m > 2u) accum_chunk4_w(x2, w0, w1, w2, w3, bn, a2);
        if (sub_m > 3u) accum_chunk4_w(x3, w0, w1, w2, w3, bn, a3);
    }

    static QS_DEVICE QS_FORCEINLINE float finish_split8(Split8Acc s) {
        s.a0 = reduce_sg(s.a0);
        s.a1 = reduce_sg(s.a1);
        s.a2 = reduce_sg(s.a2);
        s.a3 = reduce_sg(s.a3);
        s.a4 = reduce_sg(s.a4);
        s.a5 = reduce_sg(s.a5);
        s.a6 = reduce_sg(s.a6);
        s.a7 = reduce_sg(s.a7);
        float total = s.a0;
        total += s.a1;
        total += s.a2;
        total += s.a3;
        total += s.a4;
        total += s.a5;
        total += s.a6;
        total += s.a7;
        return total;
    }

    template <typename StoreT, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void run_gate_dedup(
        QS_CONST_REF(Bindings) b,
        const device bfloat* x_win,
        device bfloat* y_win,
        size_t y_stride,
        size_t g_off,
        int K,
        uint win_m,
        uint simd_gid,
        uint simd_lid
    ) {
        const uint r_start = simd_gid << 2;
        if (r_start >= win_m) return;
        const uint sub_m = (win_m - r_start < 4u) ? (win_m - r_start) : 4u;
        const device bfloat* wl = reinterpret_cast<const device bfloat*>(b.qs__op_g_w);
        const device bfloat* x0 = x_win + static_cast<size_t>(r_start + 0u) * static_cast<size_t>(K);
        const device bfloat* x1 = (sub_m > 1u) ? (x_win + static_cast<size_t>(r_start + 1u) * static_cast<size_t>(K)) : x0;
        const device bfloat* x2 = (sub_m > 2u) ? (x_win + static_cast<size_t>(r_start + 2u) * static_cast<size_t>(K)) : x0;
        const device bfloat* x3 = (sub_m > 3u) ? (x_win + static_cast<size_t>(r_start + 3u) * static_cast<size_t>(K)) : x0;

        Split8Acc s0 = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        Split8Acc s1 = s0;
        Split8Acc s2 = s0;
        Split8Acc s3 = s0;
        const int blocks = K / 1024;
        const int lane4 = static_cast<int>(simd_lid) * 4;
        for (int i = 0; i < blocks; ++i) {
            const int base = i * 1024 + lane4;
            accum_sub4_lane(wl, base + 0 * 128, x0, x1, x2, x3, sub_m, s0.a0, s1.a0, s2.a0, s3.a0);
            accum_sub4_lane(wl, base + 1 * 128, x0, x1, x2, x3, sub_m, s0.a1, s1.a1, s2.a1, s3.a1);
            accum_sub4_lane(wl, base + 2 * 128, x0, x1, x2, x3, sub_m, s0.a2, s1.a2, s2.a2, s3.a2);
            accum_sub4_lane(wl, base + 3 * 128, x0, x1, x2, x3, sub_m, s0.a3, s1.a3, s2.a3, s3.a3);
            accum_sub4_lane(wl, base + 4 * 128, x0, x1, x2, x3, sub_m, s0.a4, s1.a4, s2.a4, s3.a4);
            accum_sub4_lane(wl, base + 5 * 128, x0, x1, x2, x3, sub_m, s0.a5, s1.a5, s2.a5, s3.a5);
            accum_sub4_lane(wl, base + 6 * 128, x0, x1, x2, x3, sub_m, s0.a6, s1.a6, s2.a6, s3.a6);
            accum_sub4_lane(wl, base + 7 * 128, x0, x1, x2, x3, sub_m, s0.a7, s1.a7, s2.a7, s3.a7);
        }
        StoreT::store_scalar(finish_split8(s0), y_win + static_cast<size_t>(r_start + 0u) * y_stride + g_off, simd_lid);
        if (sub_m > 1u) StoreT::store_scalar(finish_split8(s1), y_win + static_cast<size_t>(r_start + 1u) * y_stride + g_off, simd_lid);
        if (sub_m > 2u) StoreT::store_scalar(finish_split8(s2), y_win + static_cast<size_t>(r_start + 2u) * y_stride + g_off, simd_lid);
        if (sub_m > 3u) StoreT::store_scalar(finish_split8(s3), y_win + static_cast<size_t>(r_start + 3u) * y_stride + g_off, simd_lid);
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
    static QS_DEVICE QS_FORCEINLINE void store_bf16_pair(
        bfloat sw0,
        bfloat sw1,
        device bfloat* yp
    ) {
        if ((reinterpret_cast<uint64_t>(yp) & uint64_t(3)) == uint64_t(0)) {
            *reinterpret_cast<device metal::vec<bfloat, 2>*>(yp) = metal::vec<bfloat, 2>(sw0, sw1);
        } else {
            yp[0] = sw0;
            yp[1] = sw1;
        }
    }

    template <int RPS>
    static QS_DEVICE QS_FORCEINLINE void store_swiglu(
        float4 result,
        device bfloat* yp,
        uint simd_lid
    ) {
        QS_STATIC_ASSERT(RPS == 2, "MlxMoeDecodeSwigluStore expects RPS == 2");
        if (simd_lid == 0u) {
            const bfloat sw0 = ::qs_moe_dec_detail::MlxMath::swiglu_bf16(result.x, result.z);
            const bfloat sw1 = ::qs_moe_dec_detail::MlxMath::swiglu_bf16(result.y, result.w);
            store_bf16_pair(sw0, sw1, yp);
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

    template <int RPS, typename MultiResT>
    static QS_DEVICE QS_FORCEINLINE void store_swiglu_multi8(
        const thread MultiResT& res,
        device bfloat* y_win,
        size_t y_stride,
        uint row_mask,
        uint simd_lid
    ) {
        if (simd_lid != 0u) return;
        if (row_mask & 0x01u) store_swiglu<RPS>(res.m0, y_win + 0u * y_stride, 0u);
        if (row_mask & 0x02u) store_swiglu<RPS>(res.m1, y_win + 1u * y_stride, 0u);
        if (row_mask & 0x04u) store_swiglu<RPS>(res.m2, y_win + 2u * y_stride, 0u);
        if (row_mask & 0x08u) store_swiglu<RPS>(res.m3, y_win + 3u * y_stride, 0u);
        if (row_mask & 0xF0u) {
            if (row_mask & 0x10u) store_swiglu<RPS>(res.m4, y_win + 4u * y_stride, 0u);
            if (row_mask & 0x20u) store_swiglu<RPS>(res.m5, y_win + 5u * y_stride, 0u);
            if (row_mask & 0x40u) store_swiglu<RPS>(res.m6, y_win + 6u * y_stride, 0u);
            if (row_mask & 0x80u) store_swiglu<RPS>(res.m7, y_win + 7u * y_stride, 0u);
        }
    }

    template <int RPS>
    static QS_DEVICE QS_FORCEINLINE void store_swiglu_slots(
        float4 result,
        device bfloat* y_row,
        int NI,
        int out_row,
        uint slot_byte,
        uint simd_lid
    ) {
        QS_STATIC_ASSERT(RPS == 2, "MlxMoeDecodeSwigluStore expects RPS == 2");
        if (simd_lid == 0u && slot_byte != 0u) {
            const bfloat sw0 = ::qs_moe_dec_detail::MlxMath::swiglu_bf16(result.x, result.z);
            const bfloat sw1 = ::qs_moe_dec_detail::MlxMath::swiglu_bf16(result.y, result.w);
            uint m = slot_byte;
            while (m != 0u) {
                const uint s = metal::ctz(m);
                m &= (m - 1u);
                const uint off = s * static_cast<uint>(NI) + static_cast<uint>(out_row);
                store_bf16_pair(sw0, sw1, y_row + off);
            }
        }
    }

    template <int RPS, typename MultiResT>
    static QS_DEVICE QS_FORCEINLINE void store_swiglu_routed_multi8(
        const thread MultiResT& res,
        device bfloat* y_win,
        size_t y_stride,
        int NI,
        int out_row,
        uint64_t match_mask,
        uint simd_lid
    ) {
        if (simd_lid != 0u) return;
        const uint lo = static_cast<uint>(match_mask);
        const uint hi = static_cast<uint>(match_mask >> 32u);
        const uint b0 = lo & 0xFFu;
        const uint b1 = (lo >> 8u) & 0xFFu;
        const uint b2 = (lo >> 16u) & 0xFFu;
        const uint b3 = (lo >> 24u) & 0xFFu;
        if (b0) store_swiglu_slots<RPS>(res.m0, y_win + 0u * y_stride, NI, out_row, b0, 0u);
        if (b1) store_swiglu_slots<RPS>(res.m1, y_win + 1u * y_stride, NI, out_row, b1, 0u);
        if (b2) store_swiglu_slots<RPS>(res.m2, y_win + 2u * y_stride, NI, out_row, b2, 0u);
        if (b3) store_swiglu_slots<RPS>(res.m3, y_win + 3u * y_stride, NI, out_row, b3, 0u);
        if (hi != 0u) {
            const uint b4 = hi & 0xFFu;
            const uint b5 = (hi >> 8u) & 0xFFu;
            const uint b6 = (hi >> 16u) & 0xFFu;
            const uint b7 = (hi >> 24u) & 0xFFu;
            if (b4) store_swiglu_slots<RPS>(res.m4, y_win + 4u * y_stride, NI, out_row, b4, 0u);
            if (b5) store_swiglu_slots<RPS>(res.m5, y_win + 5u * y_stride, NI, out_row, b5, 0u);
            if (b6) store_swiglu_slots<RPS>(res.m6, y_win + 6u * y_stride, NI, out_row, b6, 0u);
            if (b7) store_swiglu_slots<RPS>(res.m7, y_win + 7u * y_stride, NI, out_row, b7, 0u);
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
    template <bool FAST, int RPS, typename Bindings>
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
        return ::qs_hooks::MlxAffineQ8G128WeightLoader::template qmv_rows<FAST, RPS, 0>(
            sw, ss, sb, static_cast<size_t>(out_row),
            sw, ss, sb, static_cast<size_t>(out_row),
            x_row, KS, simd_lid
        );
    }

    template <bool FAST, int RPS, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE ::qs_hooks::MlxAffineQ8G128WeightLoader::QmvMulti8Result run_down_dedup(
        QS_CONST_REF(Bindings) b,
        int out_row,
        const device bfloat* x_win,
        size_t x_stride,
        int KS,
        uint row_mask,
        uint simd_lid
    ) {
        const device uint8_t* sw = reinterpret_cast<const device uint8_t*>(b.qs__op_sd_w_q);
        const device bfloat* ss = reinterpret_cast<const device bfloat*>(b.qs__op_sd_w_scales);
        const device bfloat* sb = reinterpret_cast<const device bfloat*>(b.qs__op_sd_w_biases);
        return ::qs_hooks::MlxAffineQ8G128WeightLoader::template qmv_rows_masked8<FAST, RPS, 0>(
            sw, ss, sb, static_cast<size_t>(out_row),
            sw, ss, sb, static_cast<size_t>(out_row),
            x_win, x_stride, KS, row_mask, simd_lid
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
    template <bool FAST, int RPS, typename Bindings>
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

// ── Launch 2: Policy Hooks (RPS x TOPK x FAST x DEDUP) ──

struct MoeDecodeDownFastRps2Topk8Policy {
    QS_STATIC_CONSTEXPR int kRps = 2;
    QS_STATIC_CONSTEXPR int kTopk = 8;
    QS_STATIC_CONSTEXPR bool kRoutedFast = true;
    QS_STATIC_CONSTEXPR bool kSharedFast = true;
    QS_STATIC_CONSTEXPR bool kDedupRows = false;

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
    QS_STATIC_CONSTEXPR bool kDedupRows = false;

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
    QS_STATIC_CONSTEXPR bool kDedupRows = false;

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
    QS_STATIC_CONSTEXPR bool kDedupRows = false;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }
};

struct MoeDecodeDownDedupFastRps2Topk8Policy {
    QS_STATIC_CONSTEXPR int kRps = 2;
    QS_STATIC_CONSTEXPR int kTopk = 8;
    QS_STATIC_CONSTEXPR bool kRoutedFast = true;
    QS_STATIC_CONSTEXPR bool kSharedFast = true;
    QS_STATIC_CONSTEXPR bool kDedupRows = true;

    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(qs_bf16 v, QS_CONST_REF(CtxT) ctx) {
        (void)ctx;
        return v;
    }
};

struct MoeDecodeDownDedupGenRps2Topk8Policy {
    QS_STATIC_CONSTEXPR int kRps = 2;
    QS_STATIC_CONSTEXPR int kTopk = 8;
    QS_STATIC_CONSTEXPR bool kRoutedFast = false;
    QS_STATIC_CONSTEXPR bool kSharedFast = true;
    QS_STATIC_CONSTEXPR bool kDedupRows = true;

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
struct MlxAffineMoeDecodeGateUpCore {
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

        if constexpr (SharedLoader::dedup_rows) {
            if (TOPK != 8) return;
            const uint num_wins = (M + 7u) >> 3;
            uint b_u = QS_BLOCK_IDX_Y();
            const size_t y_stride = static_cast<size_t>(8 * NI) +
                (SharedLoader::fold_shared ? static_cast<size_t>(NS) : 0u) +
                (GateLoader::fold_gate ? 1u : 0u);

            if constexpr (GateLoader::fold_gate) {
                if (b_u < num_wins) {
                    const uint win = b_u;
                    const uint row_base = win << 3;
                    const uint win_m = (M - row_base < 8u) ? (M - row_base) : 8u;
                    const device bfloat* x_win = reinterpret_cast<const device bfloat*>(b.qs__op_x_in) +
                        static_cast<size_t>(row_base) * static_cast<size_t>(K);
                    device bfloat* y_win = reinterpret_cast<device bfloat*>(b.qs__op_y_out) +
                        static_cast<size_t>(row_base) * y_stride;
                    const size_t g_off = static_cast<size_t>(8 * NI) +
                        (SharedLoader::fold_shared ? static_cast<size_t>(NS) : 0u);
                    GateLoader::template run_gate_dedup<Store>(
                        b, x_win, y_win, y_stride, g_off, K, win_m, simd_gid, simd_lid
                    );
                    return;
                }
                b_u -= num_wins;
            }

            if constexpr (SharedLoader::fold_shared) {
                const uint ns_blocks = static_cast<uint>(NS / ROWS);
                const uint sh_tgs = ns_blocks * num_wins;
                if (b_u < sh_tgs) {
                    const uint win_shift = num_wins - 1u;
                    const uint win = b_u & win_shift;
                    const uint sb = b_u >> win_shift;
                    const uint row_base = win << 3;
                    const uint win_m = (M - row_base < 8u) ? (M - row_base) : 8u;
                    const uint row_mask = (1u << win_m) - 1u;
                    const int out_row = static_cast<int>(sb) * ROWS + static_cast<int>(simd_gid) * RPS;
                    const device bfloat* x_win = reinterpret_cast<const device bfloat*>(b.qs__op_x_in) +
                        static_cast<size_t>(row_base) * static_cast<size_t>(K);
                    device bfloat* y_win = reinterpret_cast<device bfloat*>(b.qs__op_y_out) +
                        static_cast<size_t>(row_base) * y_stride +
                        static_cast<size_t>(8 * NI + out_row);
                    const ::qs_hooks::MlxAffineQ8G128WeightLoader::QmvMulti8Result res =
                        SharedLoader::template run_rows_dedup<RPS>(
                            b, out_row, x_win, static_cast<size_t>(K), K, row_mask, simd_lid
                        );
                    Store::template store_swiglu_multi8<RPS>(res, y_win, y_stride, row_mask, simd_lid);
                    return;
                }
                b_u -= sh_tgs;
            }

            const uint ni_blocks = static_cast<uint>(NI / ROWS);
            const uint pairs_all = M * 8u;
            const uint ni_blk = b_u / pairs_all;
            if (ni_blk >= ni_blocks) return;
            const uint pair_global = b_u - ni_blk * pairs_all;
            const uint global_r = pair_global >> 3;
            const uint win = global_r >> 3;
            const uint row_base = win << 3;
            const uint win_m = (M - row_base < 8u) ? (M - row_base) : 8u;
            const uint local_r = global_r - row_base;
            const uint my_slot = pair_global & 7u;
            const uint local_pair = (local_r << 3) | my_slot;
            const uint win_pairs = win_m << 3;

            const device uint32_t* rhs_win = b.qs__op_rhs + static_cast<size_t>(row_base) * 8u;
            const uint32_t expert_u = rhs_win[local_pair];
            if (expert_u >= E) return;

            const uint e_lo = (simd_lid < win_pairs) ? rhs_win[simd_lid] : 0xFFFFFFFFu;
            const uint e_hi = ((simd_lid + 32u) < win_pairs) ? rhs_win[simd_lid + 32u] : 0xFFFFFFFFu;
            const uint64_t valid_mask = (win_pairs == 64u) ? ~uint64_t(0) : ((uint64_t(1) << win_pairs) - uint64_t(1));
            const uint64_t match_mask = valid_mask & (
                static_cast<uint64_t>(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(e_lo == expert_u))) |
                (static_cast<uint64_t>(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(e_hi == expert_u))) << 32)
            );
            if (static_cast<uint>(metal::ctz(match_mask)) != local_pair) return;

            const uint mm_lo = static_cast<uint>(match_mask);
            const uint mm_hi = static_cast<uint>(match_mask >> 32u);
            uint row_mask = 0u;
            if ((mm_lo & 0x000000FFu) != 0u) row_mask |= 0x01u;
            if ((mm_lo & 0x0000FF00u) != 0u) row_mask |= 0x02u;
            if ((mm_lo & 0x00FF0000u) != 0u) row_mask |= 0x04u;
            if ((mm_lo & 0xFF000000u) != 0u) row_mask |= 0x08u;
            if ((mm_hi & 0x000000FFu) != 0u) row_mask |= 0x10u;
            if ((mm_hi & 0x0000FF00u) != 0u) row_mask |= 0x20u;
            if ((mm_hi & 0x00FF0000u) != 0u) row_mask |= 0x40u;
            if ((mm_hi & 0xFF000000u) != 0u) row_mask |= 0x80u;

            const int out_row = static_cast<int>(ni_blk) * ROWS + static_cast<int>(simd_gid) * RPS;
            const size_t expert = static_cast<size_t>(expert_u);
            const device uint8_t* w_bytes = reinterpret_cast<const device uint8_t*>(b.qs__op_w_q);
            const device bfloat* w_s = reinterpret_cast<const device bfloat*>(b.qs__op_w_scales);
            const device bfloat* w_b = reinterpret_cast<const device bfloat*>(b.qs__op_w_biases);
            const device bfloat* x_win = reinterpret_cast<const device bfloat*>(b.qs__op_x_in) +
                static_cast<size_t>(row_base) * static_cast<size_t>(K);
            device bfloat* y_win = reinterpret_cast<device bfloat*>(b.qs__op_y_out) +
                static_cast<size_t>(row_base) * y_stride;

            if (row_mask == (1u << local_r)) {
                const float4 res = RoutedLoader::template qmv_rows<true, RPS, RPS>(
                    w_bytes, w_s, w_b, expert * static_cast<size_t>(2 * NI) + static_cast<size_t>(out_row),
                    w_bytes, w_s, w_b, expert * static_cast<size_t>(2 * NI) + static_cast<size_t>(NI + out_row),
                    x_win + static_cast<size_t>(local_r) * static_cast<size_t>(K),
                    K, simd_lid
                );
                const uint slot_byte = static_cast<uint>((match_mask >> (local_r << 3)) & uint64_t(0xFF));
                Store::template store_swiglu_slots<RPS>(
                    res, y_win + static_cast<size_t>(local_r) * y_stride, NI, out_row, slot_byte, simd_lid
                );
                return;
            }

            const typename RoutedLoader::QmvMulti8Result res =
                RoutedLoader::template qmv_rows_masked8<true, RPS, RPS>(
                    w_bytes, w_s, w_b, expert * static_cast<size_t>(2 * NI) + static_cast<size_t>(out_row),
                    w_bytes, w_s, w_b, expert * static_cast<size_t>(2 * NI) + static_cast<size_t>(NI + out_row),
                    x_win, static_cast<size_t>(K), K, row_mask, simd_lid
                );
            Store::template store_swiglu_routed_multi8<RPS>(
                res, y_win, y_stride, NI, out_row, match_mask, simd_lid
            );
            return;
        } else {
            const uint tgy = QS_BLOCK_IDX_Y();
            const uint window_row = (M == 1u) ? 0u : (tgy % M);
            int b_idx = static_cast<int>((M == 1u) ? tgy : (tgy / M));

            const device bfloat* x_row = reinterpret_cast<const device bfloat*>(b.qs__op_x_in) +
                static_cast<size_t>(window_row) * static_cast<size_t>(K);
            const device uint32_t* rhs_row = b.qs__op_rhs +
                static_cast<size_t>(window_row) * static_cast<size_t>(TOPK);
            const size_t y_stride = static_cast<size_t>(TOPK * NI) +
                (SharedLoader::fold_shared ? static_cast<size_t>(NS) : 0u) +
                (GateLoader::fold_gate ? 1u : 0u);
            device bfloat* y_row = reinterpret_cast<device bfloat*>(b.qs__op_y_out) +
                static_cast<size_t>(window_row) * y_stride;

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
            const float4 res = RoutedLoader::template qmv_rows<true, RPS, RPS>(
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
        constexpr qs_u32 rows_mult = StoreUnwrap::aux_t::kDedupRows ? 8u : 1u;
        constexpr qs_u32 raw = rows_mult * npart * static_cast<qs_u32>(StoreUnwrap::aux_t::kRps) * 2u;
        return (raw + 15u) & ~15u;
    }

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
    template <int RPS>
    static QS_DEVICE QS_FORCEINLINE void store_part_slot(
        threadgroup bfloat* part,
        uint r,
        int npart,
        int s,
        float4 val
    ) {
        const uint base = (r * static_cast<uint>(npart) + static_cast<uint>(s)) * static_cast<uint>(RPS);
        part[base + 0u] = static_cast<bfloat>(val.x);
        if constexpr (RPS >= 2) part[base + 1u] = static_cast<bfloat>(val.y);
        if constexpr (RPS >= 3) part[base + 2u] = static_cast<bfloat>(val.z);
        if constexpr (RPS >= 4) part[base + 3u] = static_cast<bfloat>(val.w);
    }

    template <typename RoutedLoader, bool ROUTED_FAST, int RPS, int TOPK, int NPART, typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void run_routed_dedup(
        QS_CONST_REF(Bindings) b,
        threadgroup bfloat* part,
        const device bfloat* x_win,
        size_t x_stride,
        const device uint32_t* rhs_win,
        uint win_m,
        int K,
        int N,
        uint E,
        int out_row,
        int slot,
        uint simd_lid
    ) {
        const device uint8_t* w_bytes = reinterpret_cast<const device uint8_t*>(b.qs__op_w_q);
        const device bfloat* w_s = reinterpret_cast<const device bfloat*>(b.qs__op_w_scales);
        const device bfloat* w_b = reinterpret_cast<const device bfloat*>(b.qs__op_w_biases);
        const uint win_pairs = win_m * static_cast<uint>(TOPK);
        const uint e_lo = (simd_lid < win_pairs) ? rhs_win[simd_lid] : 0xFFFFFFFFu;
        const uint e_hi = ((simd_lid + 32u) < win_pairs) ? rhs_win[simd_lid + 32u] : 0xFFFFFFFFu;
        uint64_t remaining = (win_pairs == 64u) ? ~uint64_t(0) : ((uint64_t(1) << win_pairs) - uint64_t(1));
        uint unique_idx = 0u;

        while (remaining != uint64_t(0)) {
            const uint p_first = static_cast<uint>(metal::ctz(remaining));
            const uint32_t expert_u = (p_first < 32u)
                ? metal::simd_shuffle(e_lo, static_cast<ushort>(p_first))
                : metal::simd_shuffle(e_hi, static_cast<ushort>(p_first - 32u));
            const uint64_t match_all =
                static_cast<uint64_t>(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(e_lo == expert_u))) |
                (static_cast<uint64_t>(static_cast<metal::simd_vote::vote_t>(metal::simd_ballot(e_hi == expert_u))) << 32);
            uint64_t pair_mask = match_all & remaining;
            remaining &= ~pair_mask;

            if (expert_u >= E) {
                if (slot == 0 && simd_lid == 0u) {
                    while (pair_mask != uint64_t(0)) {
                        const uint p = static_cast<uint>(metal::ctz(pair_mask));
                        pair_mask &= (pair_mask - uint64_t(1));
                        store_part_slot<RPS>(part, p >> 3, NPART, static_cast<int>(p & 7u), float4(0.0f));
                    }
                }
                continue;
            }

            const uint owner_sg = unique_idx & 7u;
            ++unique_idx;
            if (owner_sg != static_cast<uint>(slot)) continue;

            const size_t expert = static_cast<size_t>(expert_u);
            const size_t w_row = expert * static_cast<size_t>(N) + static_cast<size_t>(out_row);

            if (pair_mask == (uint64_t(1) << p_first)) {
                const uint r = p_first >> 3;
                const uint s = p_first & 7u;
                const float4 res = RoutedLoader::template qmv_rows<ROUTED_FAST, RPS, 0>(
                    w_bytes, w_s, w_b, w_row,
                    w_bytes, w_s, w_b, w_row,
                    x_win + static_cast<size_t>(r) * x_stride + static_cast<size_t>(s) * static_cast<size_t>(K),
                    K, simd_lid
                );
                if (simd_lid == 0u) {
                    store_part_slot<RPS>(part, r, NPART, static_cast<int>(s), res);
                }
                continue;
            }

            while (pair_mask != uint64_t(0)) {
                uint p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u, p4 = 0u, p5 = 0u, p6 = 0u, p7 = 0u;
                p0 = static_cast<uint>(metal::ctz(pair_mask)); pair_mask &= (pair_mask - uint64_t(1));
                uint cnt = 1u;
                if (pair_mask != uint64_t(0)) { p1 = static_cast<uint>(metal::ctz(pair_mask)); pair_mask &= (pair_mask - uint64_t(1)); cnt = 2u; }
                if (pair_mask != uint64_t(0)) { p2 = static_cast<uint>(metal::ctz(pair_mask)); pair_mask &= (pair_mask - uint64_t(1)); cnt = 3u; }
                if (pair_mask != uint64_t(0)) { p3 = static_cast<uint>(metal::ctz(pair_mask)); pair_mask &= (pair_mask - uint64_t(1)); cnt = 4u; }
                if (pair_mask != uint64_t(0)) { p4 = static_cast<uint>(metal::ctz(pair_mask)); pair_mask &= (pair_mask - uint64_t(1)); cnt = 5u; }
                if (pair_mask != uint64_t(0)) { p5 = static_cast<uint>(metal::ctz(pair_mask)); pair_mask &= (pair_mask - uint64_t(1)); cnt = 6u; }
                if (pair_mask != uint64_t(0)) { p6 = static_cast<uint>(metal::ctz(pair_mask)); pair_mask &= (pair_mask - uint64_t(1)); cnt = 7u; }
                if (pair_mask != uint64_t(0)) { p7 = static_cast<uint>(metal::ctz(pair_mask)); pair_mask &= (pair_mask - uint64_t(1)); cnt = 8u; }

                const uint32_t o0 = static_cast<uint32_t>((p0 >> 3) * x_stride + (p0 & 7u) * static_cast<size_t>(K));
                const uint32_t o1 = static_cast<uint32_t>((p1 >> 3) * x_stride + (p1 & 7u) * static_cast<size_t>(K));
                const uint32_t o2 = static_cast<uint32_t>((p2 >> 3) * x_stride + (p2 & 7u) * static_cast<size_t>(K));
                const uint32_t o3 = static_cast<uint32_t>((p3 >> 3) * x_stride + (p3 & 7u) * static_cast<size_t>(K));
                const uint32_t o4 = static_cast<uint32_t>((p4 >> 3) * x_stride + (p4 & 7u) * static_cast<size_t>(K));
                const uint32_t o5 = static_cast<uint32_t>((p5 >> 3) * x_stride + (p5 & 7u) * static_cast<size_t>(K));
                const uint32_t o6 = static_cast<uint32_t>((p6 >> 3) * x_stride + (p6 & 7u) * static_cast<size_t>(K));
                const uint32_t o7 = static_cast<uint32_t>((p7 >> 3) * x_stride + (p7 & 7u) * static_cast<size_t>(K));

                const typename RoutedLoader::QmvMulti8Result mres =
                    RoutedLoader::template qmv_rows_indexed8<ROUTED_FAST, RPS>(
                        w_bytes, w_s, w_b, w_row,
                        x_win, K, cnt, o0, o1, o2, o3, o4, o5, o6, o7,
                        simd_lid
                    );
                if (simd_lid == 0u) {
                    store_part_slot<RPS>(part, p0 >> 3, NPART, static_cast<int>(p0 & 7u), mres.m0);
                    if (cnt > 1u) store_part_slot<RPS>(part, p1 >> 3, NPART, static_cast<int>(p1 & 7u), mres.m1);
                    if (cnt > 2u) store_part_slot<RPS>(part, p2 >> 3, NPART, static_cast<int>(p2 & 7u), mres.m2);
                    if (cnt > 3u) store_part_slot<RPS>(part, p3 >> 3, NPART, static_cast<int>(p3 & 7u), mres.m3);
                    if (cnt > 4u) {
                        store_part_slot<RPS>(part, p4 >> 3, NPART, static_cast<int>(p4 & 7u), mres.m4);
                        if (cnt > 5u) store_part_slot<RPS>(part, p5 >> 3, NPART, static_cast<int>(p5 & 7u), mres.m5);
                        if (cnt > 6u) store_part_slot<RPS>(part, p6 >> 3, NPART, static_cast<int>(p6 & 7u), mres.m6);
                        if (cnt > 7u) store_part_slot<RPS>(part, p7 >> 3, NPART, static_cast<int>(p7 & 7u), mres.m7);
                    }
                }
            }
        }
    }
#endif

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

        if constexpr (Policy::kDedupRows) {
            QS_STATIC_ASSERT(TOPK == 8, "Dedup down-combine requires TOPK == 8");
            constexpr int NPART = FOLD_SHARED ? (TOPK + 1) : TOPK;

            const uint tgy = QS_BLOCK_IDX_Y();
            const uint num_wins = (M + 7u) >> 3;
            const uint win_shift = num_wins - 1u;
            const uint win = tgy & win_shift;
            const int out_row = static_cast<int>(tgy >> win_shift) * RPS;
            if (out_row >= N) return;

            const uint row_base = win << 3;
            const uint win_m = (M - row_base < 8u) ? (M - row_base) : 8u;
            const size_t x_stride = static_cast<size_t>(TOPK * K) +
                (FOLD_SHARED ? static_cast<size_t>(KS) : 0u) +
                (INLINE_GATE ? 1u : 0u);
            const device bfloat* x_win = reinterpret_cast<const device bfloat*>(b.qs__op_x_in) +
                static_cast<size_t>(row_base) * x_stride;
            const device uint32_t* rhs_win = b.qs__op_rhs +
                static_cast<size_t>(row_base) * static_cast<size_t>(TOPK);

            threadgroup bfloat* part = reinterpret_cast<threadgroup bfloat*>(smem);

            if constexpr (FOLD_SHARED) {
                if (slot == TOPK) {
                    const uint row_mask = (1u << win_m) - 1u;
                    const ::qs_hooks::MlxAffineQ8G128WeightLoader::QmvMulti8Result sres =
                        SharedLoader::template run_down_dedup<SHARED_FAST, RPS>(
                            b, out_row, x_win + static_cast<size_t>(TOPK * K), x_stride, KS, row_mask, simd_lid
                        );
                    if (simd_lid == 0u) {
                        store_part_slot<RPS>(part, 0u, NPART, TOPK, sres.m0);
                        if (win_m > 1u) store_part_slot<RPS>(part, 1u, NPART, TOPK, sres.m1);
                        if (win_m > 2u) store_part_slot<RPS>(part, 2u, NPART, TOPK, sres.m2);
                        if (win_m > 3u) store_part_slot<RPS>(part, 3u, NPART, TOPK, sres.m3);
                        if (win_m > 4u) {
                            store_part_slot<RPS>(part, 4u, NPART, TOPK, sres.m4);
                            if (win_m > 5u) store_part_slot<RPS>(part, 5u, NPART, TOPK, sres.m5);
                            if (win_m > 6u) store_part_slot<RPS>(part, 6u, NPART, TOPK, sres.m6);
                            if (win_m > 7u) store_part_slot<RPS>(part, 7u, NPART, TOPK, sres.m7);
                        }
                    }
                } else {
                    run_routed_dedup<RoutedLoader, ROUTED_FAST, RPS, TOPK, NPART>(
                        b, part, x_win, x_stride, rhs_win, win_m, K, N, E, out_row, slot, simd_lid
                    );
                }
            } else {
                run_routed_dedup<RoutedLoader, ROUTED_FAST, RPS, TOPK, NPART>(
                    b, part, x_win, x_stride, rhs_win, win_m, K, N, E, out_row, slot, simd_lid
                );
            }

            metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

            if (simd_gid < win_m && static_cast<int>(simd_lid) < RPS) {
                const uint r = simd_gid;
                const uint window_row = row_base + r;
                const device bfloat* x_row = x_win + static_cast<size_t>(r) * x_stride;
                const device bfloat* scores_row = reinterpret_cast<const device bfloat*>(b.qs__op_scores) +
                    static_cast<size_t>(window_row) * static_cast<size_t>(TOPK);
                const int h = out_row + static_cast<int>(simd_lid);
                Store::template combine_and_store<TOPK, RPS>(
                    b, part + r * static_cast<uint>(NPART * RPS),
                    x_row, scores_row, window_row, K, KS, N, h, simd_lid
                );
            }
        } else {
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

            if constexpr (FOLD_SHARED) {
                if (slot == TOPK) {
                    result = SharedLoader::template run_down<SHARED_FAST, RPS>(
                        b, out_row, x_row + static_cast<size_t>(TOPK * K), KS, simd_lid
                    );
                } else {
                    const uint32_t expert_u = rhs_row[slot];
                    if (expert_u < E) {
                        const size_t expert = static_cast<size_t>(expert_u);
                        const device uint8_t* w_bytes = reinterpret_cast<const device uint8_t*>(b.qs__op_w_q);
                        const device bfloat* w_s = reinterpret_cast<const device bfloat*>(b.qs__op_w_scales);
                        const device bfloat* w_b = reinterpret_cast<const device bfloat*>(b.qs__op_w_biases);
                        result = RoutedLoader::template qmv_rows<ROUTED_FAST, RPS, 0>(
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
                    result = RoutedLoader::template qmv_rows<ROUTED_FAST, RPS, 0>(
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
