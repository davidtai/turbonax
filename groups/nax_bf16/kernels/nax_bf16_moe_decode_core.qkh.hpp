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
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_NAX_BF16_MOE_DECODE_CORE_QKH_HPP
