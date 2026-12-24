// SPDX-License-Identifier: Apache-2.0
// Composable Small-M MLX Affine Quantized Matmul Cores (`M = 1..16`, `bf16` I/O)
// parameterized over the single-owner `MlxAffineLoaderImpl<BITS, GROUP_SIZE>`:
//   1. `MlxAffineQmvFastCore`    — `M = 1` fast QMV (`K % qmv_fast_block_size == 0`, exact MLX `affine_qmv_fast`)
//   2. `MlxAffineQmvGeneralCore` — `M = 1` general QMV (any `K % GROUP_SIZE == 0`, exact MLX `affine_qmv`)
//   3. `MlxAffineQmvWideCore`    — `M = 2..16` multi-row QMV (weights unpacked ONCE per block of
//                                   `VECS_PER_TG in {2..8}` rows, exact MLX `affine_qmv_wide`)
//   4. `MlxAffineQmvNaxCore`     — `M = 4..16` / `6..16` NAX small-M (weights unpacked ONCE across
//                                   up to 16 rows into `16x32x16` NAX MMA, exact MLX `affine_qmv_nax`)
//
// All four cores reuse `MlxAffineLoaderImpl<BITS, GROUP_SIZE>` (via `Binding::in_t` / `QsChain`)
// and `qs_nax_bf16_detail::nax_mma_16x32x16_nt` with zero duplicated bit-unpacking logic.

#ifndef QS_NAX_BF16_QMV_CORE_QKH_HPP
#define QS_NAX_BF16_QMV_CORE_QKH_HPP

#include "nax_bf16_mlx_affine_loaders.qkh.hpp"

namespace qs_hooks {

/// Zero-size tag hooks selecting `VECS_PER_TG in {2..8}` for `MlxAffineQmvWideCore` via `store_t`.
/// Defined without inheritance because Metal Shading Language forbids derived structs.
#define QS_DEFINE_QMV_WIDE_STORE(VECS_N)                                        \
    struct MlxAffineQmvWideStoreV##VECS_N {                                     \
        QS_STATIC_CONSTEXPR qs_u32 vecs_per_tg = VECS_N##u;                     \
        template <typename CtxT>                                                \
        static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(                          \
            float v,                                                            \
            QS_CONST_REF(CtxT) ctx                                              \
        ) {                                                                     \
            const qs_bf16 out = qs_f32_to_bf16_rne(v);                          \
            ctx.qs__op_y_out[ctx.col_idx] = out;                                \
            return out;                                                         \
        }                                                                       \
    }

QS_DEFINE_QMV_WIDE_STORE(2);
QS_DEFINE_QMV_WIDE_STORE(3);
QS_DEFINE_QMV_WIDE_STORE(4);
QS_DEFINE_QMV_WIDE_STORE(5);
QS_DEFINE_QMV_WIDE_STORE(6);
QS_DEFINE_QMV_WIDE_STORE(7);
QS_DEFINE_QMV_WIDE_STORE(8);

#undef QS_DEFINE_QMV_WIDE_STORE

/// Store tag for `MlxAffineQmvFastCore` / `MlxAffineQmvGeneralCore` / `MlxAffineQmvNaxCore`.
struct MlxAffineQmvStoreBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_y_out[ctx.col_idx] = out;
        return out;
    }
};

} // namespace qs_hooks

namespace qs_cores {

// Unwrap `in_t` when `QsChain<ActLoader, WeightLoader, ...>` is wired into a `MapCore`.
template <typename InT>
struct qs_qmv_unwrap_weight {
    typedef InT weight_t;
};

template <typename Pro, typename Mid, typename Epi>
struct qs_qmv_unwrap_weight<::QsChain<Pro, Mid, Epi>> {
    typedef Epi weight_t;
};

// ── 1. MlxAffineQmvFastCore (`M = 1`, `K % qmv_fast_block_size == 0`) ───────
// Matches Apple MLX `affine_qmv_fast` (`quantized.h:635-748`) bit-for-bit.
// Handles both aligned (`N % 8 == 0`) and partial (`N % 8 != 0`, e.g. `N = 1, 4`) rows cleanly.
// Grid: `(M, ceil(N / 8), 1)`, Threadgroup: `(32, 2, 1)` (64 threads, 2 simdgroups, 4 rows/sg).
struct MlxAffineQmvFastCore {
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
        typedef typename qs_qmv_unwrap_weight<typename Binding::in_t>::weight_t WL;

        constexpr qs_u32 NUM_SG = 2u;
        constexpr qs_u32 RESULTS_PER_SG = 4u;
        constexpr qs_u32 PACKS_PER_THREAD = WL::qmv_fast_packs_per_thread;
        constexpr qs_u32 PACK_FACTOR = WL::pack_factor_32;
        constexpr qs_u32 BYTES_PER_PACK = WL::bytes_per_pack_32;
        constexpr qs_u32 VPT = WL::qmv_fast_vpt;
        constexpr qs_u32 BLOCK_SIZE = WL::qmv_fast_block_size;
        constexpr qs_u32 GROUP_SIZE = WL::group_size;
        constexpr qs_u32 SCALE_STEP = GROUP_SIZE / VPT;

        QS_STATIC_ASSERT(GROUP_SIZE >= VPT && (GROUP_SIZE % VPT) == 0u, "GROUP_SIZE must be a multiple of VPT");

        const int K = static_cast<int>(p.qs__op_k_dim);
        const int N = static_cast<int>(p.qs__op_n_dim);
        const int M = static_cast<int>(p.qs__op_m_dim);
        const int row_m = static_cast<int>(QS_BLOCK_IDX_X());
        if (row_m >= M) return;

        const qs_u32 simd_gid = QS_HW_WARP_ID();
        const qs_u32 simd_lid = QS_HW_LANE_ID();
        const int out_row = static_cast<int>(QS_BLOCK_IDX_Y() * (NUM_SG * RESULTS_PER_SG) + simd_gid * RESULTS_PER_SG);
        if (out_row >= N) return;

        const int rem_rows = N - 1 - out_row;
        const int last_row = (rem_rows < static_cast<int>(RESULTS_PER_SG - 1u))
            ? rem_rows
            : static_cast<int>(RESULTS_PER_SG - 1u);

        const int in_w = (K / static_cast<int>(PACK_FACTOR)) * static_cast<int>(BYTES_PER_PACK);
        const int in_g = K / static_cast<int>(GROUP_SIZE);

        const device uint8_t* ws = reinterpret_cast<const device uint8_t*>(b.qs__op_w_q) +
            static_cast<size_t>(out_row) * static_cast<size_t>(in_w) +
            static_cast<size_t>(simd_lid * PACKS_PER_THREAD * BYTES_PER_PACK);
        const device bfloat* scales = reinterpret_cast<const device bfloat*>(b.qs__op_w_scales) +
            static_cast<size_t>(out_row) * static_cast<size_t>(in_g) +
            static_cast<size_t>(simd_lid / SCALE_STEP);
        const device bfloat* biases = reinterpret_cast<const device bfloat*>(b.qs__op_w_biases) +
            static_cast<size_t>(out_row) * static_cast<size_t>(in_g) +
            static_cast<size_t>(simd_lid / SCALE_STEP);
        const device bfloat* x = reinterpret_cast<const device bfloat*>(b.qs__op_x_in) +
            static_cast<size_t>(row_m) * static_cast<size_t>(K) +
            static_cast<size_t>(simd_lid * VPT);
        device bfloat* y = reinterpret_cast<device bfloat*>(b.qs__op_y_out) +
            static_cast<size_t>(row_m) * static_cast<size_t>(N) +
            static_cast<size_t>(out_row);

        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        const int src1 = (1 < last_row) ? 1 : last_row;
        const int src2 = (2 < last_row) ? 2 : last_row;
        const int src3 = (3 < last_row) ? 3 : last_row;

        const int aligned_end = (K / static_cast<int>(BLOCK_SIZE)) * static_cast<int>(BLOCK_SIZE);
        for (int k = 0; k < aligned_end; k += static_cast<int>(BLOCK_SIZE)) {
            float sum = 0.0f;
            const auto xr = WL::template load_vector_qmv<VPT>(x, sum);
            r0 += WL::template qdot_qmv<VPT>(ws + 0 * static_cast<size_t>(in_w), xr, static_cast<float>(scales[0]), static_cast<float>(biases[0]), sum);
            r1 += WL::template qdot_qmv<VPT>(ws + static_cast<size_t>(src1) * static_cast<size_t>(in_w), xr, static_cast<float>(scales[static_cast<size_t>(src1) * static_cast<size_t>(in_g)]), static_cast<float>(biases[static_cast<size_t>(src1) * static_cast<size_t>(in_g)]), sum);
            r2 += WL::template qdot_qmv<VPT>(ws + static_cast<size_t>(src2) * static_cast<size_t>(in_w), xr, static_cast<float>(scales[static_cast<size_t>(src2) * static_cast<size_t>(in_g)]), static_cast<float>(biases[static_cast<size_t>(src2) * static_cast<size_t>(in_g)]), sum);
            r3 += WL::template qdot_qmv<VPT>(ws + static_cast<size_t>(src3) * static_cast<size_t>(in_w), xr, static_cast<float>(scales[static_cast<size_t>(src3) * static_cast<size_t>(in_g)]), static_cast<float>(biases[static_cast<size_t>(src3) * static_cast<size_t>(in_g)]), sum);
            ws += static_cast<size_t>(BLOCK_SIZE / PACK_FACTOR) * static_cast<size_t>(BYTES_PER_PACK);
            scales += BLOCK_SIZE / GROUP_SIZE;
            biases += BLOCK_SIZE / GROUP_SIZE;
            x += BLOCK_SIZE;
        }

        if (aligned_end < K) {
            if (aligned_end + static_cast<int>(simd_lid * VPT) < K) {
                float sum = 0.0f;
                const auto xr = WL::template load_vector_qmv<VPT>(x, sum);
                r0 += WL::template qdot_qmv<VPT>(ws + 0 * static_cast<size_t>(in_w), xr, static_cast<float>(scales[0]), static_cast<float>(biases[0]), sum);
                r1 += WL::template qdot_qmv<VPT>(ws + static_cast<size_t>(src1) * static_cast<size_t>(in_w), xr, static_cast<float>(scales[static_cast<size_t>(src1) * static_cast<size_t>(in_g)]), static_cast<float>(biases[static_cast<size_t>(src1) * static_cast<size_t>(in_g)]), sum);
                r2 += WL::template qdot_qmv<VPT>(ws + static_cast<size_t>(src2) * static_cast<size_t>(in_w), xr, static_cast<float>(scales[static_cast<size_t>(src2) * static_cast<size_t>(in_g)]), static_cast<float>(biases[static_cast<size_t>(src2) * static_cast<size_t>(in_g)]), sum);
                r3 += WL::template qdot_qmv<VPT>(ws + static_cast<size_t>(src3) * static_cast<size_t>(in_w), xr, static_cast<float>(scales[static_cast<size_t>(src3) * static_cast<size_t>(in_g)]), static_cast<float>(biases[static_cast<size_t>(src3) * static_cast<size_t>(in_g)]), sum);
            }
        }

        r0 = metal::simd_sum(r0);
        r1 = metal::simd_sum(r1);
        r2 = metal::simd_sum(r2);
        r3 = metal::simd_sum(r3);
        if (simd_lid == 0u) {
            if (0 <= last_row) y[0] = static_cast<bfloat>(r0);
            if (1 <= last_row) y[1] = static_cast<bfloat>(r1);
            if (2 <= last_row) y[2] = static_cast<bfloat>(r2);
            if (3 <= last_row) y[3] = static_cast<bfloat>(r3);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

// ── 2. MlxAffineQmvGeneralCore (`M = 1`, any `K % GROUP_SIZE == 0`) ─────────
// Matches Apple MLX `affine_qmv` (`quantized.h:749-907`) bit-for-bit.
// Grid: `(M, ceil(N / 8), 1)`, Threadgroup: `(32, 2, 1)`.
struct MlxAffineQmvGeneralCore {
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
        typedef typename qs_qmv_unwrap_weight<typename Binding::in_t>::weight_t WL;

        constexpr qs_u32 NUM_SG = 2u;
        constexpr qs_u32 RESULTS_PER_SG = 4u;
        constexpr qs_u32 PACK_FACTOR = WL::pack_factor_32;
        constexpr qs_u32 BYTES_PER_PACK = WL::bytes_per_pack_32;
        constexpr qs_u32 VPT = PACK_FACTOR;
        constexpr qs_u32 BLOCK_SIZE = VPT * 32u;
        constexpr qs_u32 GROUP_SIZE = WL::group_size;
        constexpr qs_u32 SCALE_STEP = GROUP_SIZE / VPT;

        const int K = static_cast<int>(p.qs__op_k_dim);
        const int N = static_cast<int>(p.qs__op_n_dim);
        const int M = static_cast<int>(p.qs__op_m_dim);
        const int row_m = static_cast<int>(QS_BLOCK_IDX_X());
        if (row_m >= M) return;

        const qs_u32 simd_gid = QS_HW_WARP_ID();
        const qs_u32 simd_lid = QS_HW_LANE_ID();
        const int out_row = static_cast<int>(QS_BLOCK_IDX_Y() * (NUM_SG * RESULTS_PER_SG) + simd_gid * RESULTS_PER_SG);
        if (out_row >= N) return;

        const int rem_rows = N - 1 - out_row;
        const int last_row = (rem_rows < static_cast<int>(RESULTS_PER_SG - 1u))
            ? rem_rows
            : static_cast<int>(RESULTS_PER_SG - 1u);

        const int in_w = (K / static_cast<int>(PACK_FACTOR)) * static_cast<int>(BYTES_PER_PACK);
        const int in_g = K / static_cast<int>(GROUP_SIZE);

        const device uint8_t* ws = reinterpret_cast<const device uint8_t*>(b.qs__op_w_q) +
            static_cast<size_t>(out_row) * static_cast<size_t>(in_w) +
            static_cast<size_t>(simd_lid * BYTES_PER_PACK);
        const device bfloat* scales = reinterpret_cast<const device bfloat*>(b.qs__op_w_scales) +
            static_cast<size_t>(out_row) * static_cast<size_t>(in_g) +
            static_cast<size_t>(simd_lid / SCALE_STEP);
        const device bfloat* biases = reinterpret_cast<const device bfloat*>(b.qs__op_w_biases) +
            static_cast<size_t>(out_row) * static_cast<size_t>(in_g) +
            static_cast<size_t>(simd_lid / SCALE_STEP);
        const device bfloat* x = reinterpret_cast<const device bfloat*>(b.qs__op_x_in) +
            static_cast<size_t>(row_m) * static_cast<size_t>(K) +
            static_cast<size_t>(simd_lid * VPT);
        device bfloat* y = reinterpret_cast<device bfloat*>(b.qs__op_y_out) +
            static_cast<size_t>(row_m) * static_cast<size_t>(N) +
            static_cast<size_t>(out_row);

        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        const int src1 = (1 < last_row) ? 1 : last_row;
        const int src2 = (2 < last_row) ? 2 : last_row;
        const int src3 = (3 < last_row) ? 3 : last_row;

        const int n_full = K / static_cast<int>(BLOCK_SIZE);
        for (int bi = 0; bi < n_full; ++bi) {
            float sum = 0.0f;
            const auto xr = WL::template load_vector_qmv<VPT>(x, sum);
            r0 += WL::template qdot_qmv<VPT>(ws + 0 * static_cast<size_t>(in_w), xr, static_cast<float>(scales[0]), static_cast<float>(biases[0]), sum);
            r1 += WL::template qdot_qmv<VPT>(ws + static_cast<size_t>(src1) * static_cast<size_t>(in_w), xr, static_cast<float>(scales[static_cast<size_t>(src1) * static_cast<size_t>(in_g)]), static_cast<float>(biases[static_cast<size_t>(src1) * static_cast<size_t>(in_g)]), sum);
            r2 += WL::template qdot_qmv<VPT>(ws + static_cast<size_t>(src2) * static_cast<size_t>(in_w), xr, static_cast<float>(scales[static_cast<size_t>(src2) * static_cast<size_t>(in_g)]), static_cast<float>(biases[static_cast<size_t>(src2) * static_cast<size_t>(in_g)]), sum);
            r3 += WL::template qdot_qmv<VPT>(ws + static_cast<size_t>(src3) * static_cast<size_t>(in_w), xr, static_cast<float>(scales[static_cast<size_t>(src3) * static_cast<size_t>(in_g)]), static_cast<float>(biases[static_cast<size_t>(src3) * static_cast<size_t>(in_g)]), sum);
            ws += static_cast<size_t>(BLOCK_SIZE / PACK_FACTOR) * static_cast<size_t>(BYTES_PER_PACK);
            scales += BLOCK_SIZE / GROUP_SIZE;
            biases += BLOCK_SIZE / GROUP_SIZE;
            x += BLOCK_SIZE;
        }
        const int rem_k = K - n_full * static_cast<int>(BLOCK_SIZE);
        if (rem_k > 0 && static_cast<int>(simd_lid * VPT) < rem_k) {
            float sum = 0.0f;
            const auto xr = WL::template load_vector_qmv<VPT>(x, sum);
            r0 += WL::template qdot_qmv<VPT>(ws + 0 * static_cast<size_t>(in_w), xr, static_cast<float>(scales[0]), static_cast<float>(biases[0]), sum);
            r1 += WL::template qdot_qmv<VPT>(ws + static_cast<size_t>(src1) * static_cast<size_t>(in_w), xr, static_cast<float>(scales[static_cast<size_t>(src1) * static_cast<size_t>(in_g)]), static_cast<float>(biases[static_cast<size_t>(src1) * static_cast<size_t>(in_g)]), sum);
            r2 += WL::template qdot_qmv<VPT>(ws + static_cast<size_t>(src2) * static_cast<size_t>(in_w), xr, static_cast<float>(scales[static_cast<size_t>(src2) * static_cast<size_t>(in_g)]), static_cast<float>(biases[static_cast<size_t>(src2) * static_cast<size_t>(in_g)]), sum);
            r3 += WL::template qdot_qmv<VPT>(ws + static_cast<size_t>(src3) * static_cast<size_t>(in_w), xr, static_cast<float>(scales[static_cast<size_t>(src3) * static_cast<size_t>(in_g)]), static_cast<float>(biases[static_cast<size_t>(src3) * static_cast<size_t>(in_g)]), sum);
        }

        r0 = metal::simd_sum(r0);
        r1 = metal::simd_sum(r1);
        r2 = metal::simd_sum(r2);
        r3 = metal::simd_sum(r3);
        if (simd_lid == 0u) {
            if (0 <= last_row) y[0] = static_cast<bfloat>(r0);
            if (1 <= last_row) y[1] = static_cast<bfloat>(r1);
            if (2 <= last_row) y[2] = static_cast<bfloat>(r2);
            if (3 <= last_row) y[3] = static_cast<bfloat>(r3);
        }
#else
        (void)b;
        (void)p;
#endif
    }
};

// ── 3. MlxAffineQmvWideCore (`M = 2..16` non-NAX, single weight unpack per block of rows) ──
// Matches Apple MLX `affine_qmv_wide` (`quantized.h:908-1000`) bit-for-bit.
// Unpacks each 8-element weight sub-chunk ONCE and reuses it across all `VECS_PER_TG in {2..8}` rows.
// Grid: `(ceil(M / VECS_PER_TG), ceil(N / 8), 1)`, Threadgroup: `(32, 2, 1)`.
struct MlxAffineQmvWideCore {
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
        typedef typename qs_qmv_unwrap_weight<typename Binding::in_t>::weight_t WL;
        typedef typename Binding::store_t Store;

        constexpr qs_u32 VECS_PER_TG = Store::vecs_per_tg;
        constexpr qs_u32 K_LANES = 8u;
        constexpr qs_u32 NUM_SG = 2u;
        constexpr qs_u32 RESULTS_PER_SG = 32u / K_LANES; // 4
        constexpr qs_u32 GROUP_SIZE = WL::group_size;
        constexpr qs_u32 BITS = WL::bits;
        constexpr qs_u32 SUB = 8u;
        constexpr qs_u32 SUB_CHUNKS = GROUP_SIZE / SUB;

        const int K = static_cast<int>(p.qs__op_k_dim);
        const int N = static_cast<int>(p.qs__op_n_dim);
        const int M = static_cast<int>(p.qs__op_m_dim);

        const qs_u32 simd_gid = QS_HW_WARP_ID();
        const qs_u32 simd_lid = QS_HW_LANE_ID();
        const qs_u32 k_lane = simd_lid & 7u;
        const qs_u32 sg_row = simd_lid >> 3;

        const int out_row = static_cast<int>(
            QS_BLOCK_IDX_Y() * (RESULTS_PER_SG * NUM_SG) + RESULTS_PER_SG * simd_gid + sg_row
        );
        const int vec0 = static_cast<int>(QS_BLOCK_IDX_X() * VECS_PER_TG);
        const int row = (out_row < (N - 1)) ? out_row : (N - 1);

        const int in_w = (K * static_cast<int>(BITS)) / 8;
        const int in_g = K / static_cast<int>(GROUP_SIZE);
        const device uint8_t* wrow = reinterpret_cast<const device uint8_t*>(b.qs__op_w_q) +
            static_cast<size_t>(row) * static_cast<size_t>(in_w);
        const device bfloat* srow = reinterpret_cast<const device bfloat*>(b.qs__op_w_scales) +
            static_cast<size_t>(row) * static_cast<size_t>(in_g);
        const device bfloat* brow = reinterpret_cast<const device bfloat*>(b.qs__op_w_biases) +
            static_cast<size_t>(row) * static_cast<size_t>(in_g);

        const device bfloat* x_base = reinterpret_cast<const device bfloat*>(b.qs__op_x_in);
        const device bfloat* xv0 = x_base + static_cast<size_t>((vec0 + 0 < M - 1) ? (vec0 + 0) : (M - 1)) * static_cast<size_t>(K);
        const device bfloat* xv1 = x_base + static_cast<size_t>((vec0 + 1 < M - 1) ? (vec0 + 1) : (M - 1)) * static_cast<size_t>(K);
        const device bfloat* xv2 = x_base + static_cast<size_t>((vec0 + 2 < M - 1) ? (vec0 + 2) : (M - 1)) * static_cast<size_t>(K);
        const device bfloat* xv3 = x_base + static_cast<size_t>((vec0 + 3 < M - 1) ? (vec0 + 3) : (M - 1)) * static_cast<size_t>(K);
        const device bfloat* xv4 = x_base + static_cast<size_t>((vec0 + 4 < M - 1) ? (vec0 + 4) : (M - 1)) * static_cast<size_t>(K);
        const device bfloat* xv5 = x_base + static_cast<size_t>((vec0 + 5 < M - 1) ? (vec0 + 5) : (M - 1)) * static_cast<size_t>(K);
        const device bfloat* xv6 = x_base + static_cast<size_t>((vec0 + 6 < M - 1) ? (vec0 + 6) : (M - 1)) * static_cast<size_t>(K);
        const device bfloat* xv7 = x_base + static_cast<size_t>((vec0 + 7 < M - 1) ? (vec0 + 7) : (M - 1)) * static_cast<size_t>(K);

        float res0 = 0.0f, res1 = 0.0f, res2 = 0.0f, res3 = 0.0f;
        float res4 = 0.0f, res5 = 0.0f, res6 = 0.0f, res7 = 0.0f;

        const bool x_al16 = ((reinterpret_cast<qs_u64>(x_base) & 15ull) == 0ull) && ((K & 7) == 0);

        #define QS_WIDE_ACCUM_ROW(VIDX, XVP, RES)                                                      \
            if constexpr (VECS_PER_TG > (VIDX)) {                                                      \
                const device bfloat* xc = (XVP) + k0;                                                  \
                float acc = 0.0f;                                                                      \
                if (x_al16) {                                                                          \
                    const uint4 xu = *reinterpret_cast<const device uint4*>(xc);                       \
                    const metal::vec<bfloat, 4> xb0 = as_type<metal::vec<bfloat, 4>>(xu.xy);           \
                    const metal::vec<bfloat, 4> xb1 = as_type<metal::vec<bfloat, 4>>(xu.zw);           \
                    acc += static_cast<float>(xb0[0]) * w_dq.lo.x;                                     \
                    acc += static_cast<float>(xb0[1]) * w_dq.lo.y;                                     \
                    acc += static_cast<float>(xb0[2]) * w_dq.lo.z;                                     \
                    acc += static_cast<float>(xb0[3]) * w_dq.lo.w;                                     \
                    acc += static_cast<float>(xb1[0]) * w_dq.hi.x;                                     \
                    acc += static_cast<float>(xb1[1]) * w_dq.hi.y;                                     \
                    acc += static_cast<float>(xb1[2]) * w_dq.hi.z;                                     \
                    acc += static_cast<float>(xb1[3]) * w_dq.hi.w;                                     \
                } else {                                                                               \
                    acc += static_cast<float>(xc[0]) * w_dq.lo.x;                                      \
                    acc += static_cast<float>(xc[1]) * w_dq.lo.y;                                      \
                    acc += static_cast<float>(xc[2]) * w_dq.lo.z;                                      \
                    acc += static_cast<float>(xc[3]) * w_dq.lo.w;                                      \
                    acc += static_cast<float>(xc[4]) * w_dq.hi.x;                                      \
                    acc += static_cast<float>(xc[5]) * w_dq.hi.y;                                      \
                    acc += static_cast<float>(xc[6]) * w_dq.hi.z;                                      \
                    acc += static_cast<float>(xc[7]) * w_dq.hi.w;                                      \
                }                                                                                      \
                (RES) += acc;                                                                          \
            }

        for (int g = static_cast<int>(k_lane); g < in_g; g += static_cast<int>(K_LANES)) {
            const float scale = static_cast<float>(srow[g]);
            const float bias = static_cast<float>(brow[g]);
            #pragma clang loop unroll(full)
            for (qs_u32 sc = 0u; sc < SUB_CHUNKS; ++sc) {
                const int k0 = g * static_cast<int>(GROUP_SIZE) + static_cast<int>(sc * SUB);
                const device uint8_t* wc = wrow + static_cast<size_t>((k0 * static_cast<int>(BITS)) / 8);
                const auto w_dq = WL::dequant_sub8_f32(wc, scale, bias);
                QS_WIDE_ACCUM_ROW(0u, xv0, res0);
                QS_WIDE_ACCUM_ROW(1u, xv1, res1);
                QS_WIDE_ACCUM_ROW(2u, xv2, res2);
                QS_WIDE_ACCUM_ROW(3u, xv3, res3);
                QS_WIDE_ACCUM_ROW(4u, xv4, res4);
                QS_WIDE_ACCUM_ROW(5u, xv5, res5);
                QS_WIDE_ACCUM_ROW(6u, xv6, res6);
                QS_WIDE_ACCUM_ROW(7u, xv7, res7);
            }
        }
        #undef QS_WIDE_ACCUM_ROW

        #define QS_WIDE_REDUCE_AND_STORE(VIDX, RES)                                                    \
            if constexpr (VECS_PER_TG > (VIDX)) {                                                      \
                (RES) += metal::simd_shuffle_down((RES), 4);                                           \
                (RES) += metal::simd_shuffle_down((RES), 2);                                           \
                (RES) += metal::simd_shuffle_down((RES), 1);                                           \
                if (k_lane == 0u && out_row < N && (vec0 + static_cast<int>(VIDX) < M)) {              \
                    y_base[static_cast<size_t>(vec0 + static_cast<int>(VIDX)) * static_cast<size_t>(N) + static_cast<size_t>(out_row)] = \
                        static_cast<bfloat>(RES);                                                      \
                }                                                                                      \
            }

        device bfloat* y_base = reinterpret_cast<device bfloat*>(b.qs__op_y_out);
        QS_WIDE_REDUCE_AND_STORE(0u, res0);
        QS_WIDE_REDUCE_AND_STORE(1u, res1);
        QS_WIDE_REDUCE_AND_STORE(2u, res2);
        QS_WIDE_REDUCE_AND_STORE(3u, res3);
        QS_WIDE_REDUCE_AND_STORE(4u, res4);
        QS_WIDE_REDUCE_AND_STORE(5u, res5);
        QS_WIDE_REDUCE_AND_STORE(6u, res6);
        QS_WIDE_REDUCE_AND_STORE(7u, res7);
        #undef QS_WIDE_REDUCE_AND_STORE
#else
        (void)b;
        (void)p;
#endif
    }
};

// ── 4. MlxAffineQmvNaxCore (`M <= 16` NAX, WK=8, BN=32, 16x32x16 MMA) ───────
// Matches Apple MLX `affine_qmv_nax` (`quantized_nax.h:1938-2095`) bit-for-bit.
// Unpacks weights ONCE across up to 16 rows simultaneously into Apple Metal 4.0 NAX MMA.
// Requires `N % 32 == 0`, `K % 128 == 0`, 16-byte aligned `x` and `w_q`.
// Grid: `(N / 32, 1, 1)`, Threadgroup: `(32, 8, 1)` (256 threads, `SMEM = 14,336 B`).
struct MlxAffineQmvNaxCore {
    template <typename Binding>
    static constexpr qs_u32 smem_bytes() {
        return 7u * 16u * 32u * 4u; // (WK - 1) * 16 * BN * sizeof(float) = 14,336 B
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
        typedef typename qs_qmv_unwrap_weight<typename Binding::in_t>::weight_t WL;

        constexpr qs_u32 WK = 8u;
        constexpr qs_u32 BN = 32u;
        constexpr qs_u32 BK = 128u;
        constexpr qs_u32 BITS = WL::bits;
        constexpr qs_u32 GROUP_SIZE = WL::group_size;

        const int K = static_cast<int>(p.qs__op_k_dim);
        const int N = static_cast<int>(p.qs__op_n_dim);
        const int M = static_cast<int>(p.qs__op_m_dim);

        const ushort simd_gid = static_cast<ushort>(QS_HW_WARP_ID());
        const ushort simd_lid = static_cast<ushort>(QS_HW_LANE_ID());
        const short2 coord = ::qs_nax_bf16_detail::Nax16x32Ops::frag_coord(simd_lid);
        const short fm = coord.y;
        const int k_lane = 8 * static_cast<int>(coord.x);
        const int row_words = (K / 32) * static_cast<int>(BITS);
        const int row_groups = K / static_cast<int>(GROUP_SIZE);

        const int y_col = static_cast<int>(QS_BLOCK_IDX_X()) * static_cast<int>(BN);
        const device uint32_t* w = b.qs__op_w_q +
            static_cast<size_t>(y_col + fm) * static_cast<size_t>(row_words) +
            static_cast<size_t>((k_lane / 32) * static_cast<int>(BITS));
        const device bfloat* scales = reinterpret_cast<const device bfloat*>(b.qs__op_w_scales) +
            static_cast<size_t>(y_col + fm) * static_cast<size_t>(row_groups);
        const device bfloat* biases = reinterpret_cast<const device bfloat*>(b.qs__op_w_biases) +
            static_cast<size_t>(y_col + fm) * static_cast<size_t>(row_groups);
        const device bfloat* x = reinterpret_cast<const device bfloat*>(b.qs__op_x_in) +
            static_cast<size_t>(fm) * static_cast<size_t>(K) + static_cast<size_t>(k_lane);
        device bfloat* y = reinterpret_cast<device bfloat*>(b.qs__op_y_out) + static_cast<size_t>(y_col);

        const bool xr0 = (fm < M);
        const bool xr1 = (fm + 8 < M);

        metal::vec<float, 8> d0 = metal::vec<float, 8>(0.0f);
        metal::vec<float, 8> d1 = metal::vec<float, 8>(0.0f);

        for (int k = static_cast<int>(simd_gid) * static_cast<int>(BK); k < K; k += static_cast<int>(WK * BK)) {
            const metal::vec<bfloat, 8> xs0_0 = xr0 ? *reinterpret_cast<const device metal::vec<bfloat, 8>*>(x + k + 0)  : metal::vec<bfloat, 8>(bfloat(0.0f));
            const metal::vec<bfloat, 8> xs0_1 = xr0 ? *reinterpret_cast<const device metal::vec<bfloat, 8>*>(x + k + 8)  : metal::vec<bfloat, 8>(bfloat(0.0f));
            const metal::vec<bfloat, 8> xs0_2 = xr0 ? *reinterpret_cast<const device metal::vec<bfloat, 8>*>(x + k + 16) : metal::vec<bfloat, 8>(bfloat(0.0f));
            const metal::vec<bfloat, 8> xs0_3 = xr0 ? *reinterpret_cast<const device metal::vec<bfloat, 8>*>(x + k + 24) : metal::vec<bfloat, 8>(bfloat(0.0f));
            const metal::vec<bfloat, 8> xs1_0 = xr1 ? *reinterpret_cast<const device metal::vec<bfloat, 8>*>(x + 8 * static_cast<size_t>(K) + k + 0)  : metal::vec<bfloat, 8>(bfloat(0.0f));
            const metal::vec<bfloat, 8> xs1_1 = xr1 ? *reinterpret_cast<const device metal::vec<bfloat, 8>*>(x + 8 * static_cast<size_t>(K) + k + 8)  : metal::vec<bfloat, 8>(bfloat(0.0f));
            const metal::vec<bfloat, 8> xs1_2 = xr1 ? *reinterpret_cast<const device metal::vec<bfloat, 8>*>(x + 8 * static_cast<size_t>(K) + k + 16) : metal::vec<bfloat, 8>(bfloat(0.0f));
            const metal::vec<bfloat, 8> xs1_3 = xr1 ? *reinterpret_cast<const device metal::vec<bfloat, 8>*>(x + 8 * static_cast<size_t>(K) + k + 24) : metal::vec<bfloat, 8>(bfloat(0.0f));

            const int g = (k + k_lane) / static_cast<int>(GROUP_SIZE);
            const size_t k_word_off = static_cast<size_t>((k / 32) * static_cast<int>(BITS));

            const device uint32_t* wt00 = w + 0 * static_cast<size_t>(row_words) + k_word_off;
            const device uint32_t* wt01 = w + 8 * static_cast<size_t>(row_words) + k_word_off;
            const device uint32_t* wt10 = w + 16 * static_cast<size_t>(row_words) + k_word_off;
            const device uint32_t* wt11 = w + 24 * static_cast<size_t>(row_words) + k_word_off;

            uint4 w00_lo = uint4(0u), w00_hi = uint4(0u);
            uint4 w01_lo = uint4(0u), w01_hi = uint4(0u);
            uint4 w10_lo = uint4(0u), w10_hi = uint4(0u);
            uint4 w11_lo = uint4(0u), w11_hi = uint4(0u);
            if constexpr (BITS == 4u) {
                w00_lo = *reinterpret_cast<const device uint4*>(wt00);
                w01_lo = *reinterpret_cast<const device uint4*>(wt01);
                w10_lo = *reinterpret_cast<const device uint4*>(wt10);
                w11_lo = *reinterpret_cast<const device uint4*>(wt11);
            } else if constexpr (BITS == 6u) {
                w00_lo = uint4(wt00[0], wt00[1], wt00[2], wt00[3]); w00_hi = uint4(wt00[4], wt00[5], 0u, 0u);
                w01_lo = uint4(wt01[0], wt01[1], wt01[2], wt01[3]); w01_hi = uint4(wt01[4], wt01[5], 0u, 0u);
                w10_lo = uint4(wt10[0], wt10[1], wt10[2], wt10[3]); w10_hi = uint4(wt10[4], wt10[5], 0u, 0u);
                w11_lo = uint4(wt11[0], wt11[1], wt11[2], wt11[3]); w11_hi = uint4(wt11[4], wt11[5], 0u, 0u);
            } else if constexpr (BITS == 8u) {
                w00_lo = *reinterpret_cast<const device uint4*>(wt00); w00_hi = *reinterpret_cast<const device uint4*>(wt00 + 4);
                w01_lo = *reinterpret_cast<const device uint4*>(wt01); w01_hi = *reinterpret_cast<const device uint4*>(wt01 + 4);
                w10_lo = *reinterpret_cast<const device uint4*>(wt10); w10_hi = *reinterpret_cast<const device uint4*>(wt10 + 4);
                w11_lo = *reinterpret_cast<const device uint4*>(wt11); w11_hi = *reinterpret_cast<const device uint4*>(wt11 + 4);
            }

            const float s00 = static_cast<float>(scales[0 * static_cast<size_t>(row_groups) + static_cast<size_t>(g)]);
            const float b00 = static_cast<float>(biases[0 * static_cast<size_t>(row_groups) + static_cast<size_t>(g)]);
            const float s01 = static_cast<float>(scales[8 * static_cast<size_t>(row_groups) + static_cast<size_t>(g)]);
            const float b01 = static_cast<float>(biases[8 * static_cast<size_t>(row_groups) + static_cast<size_t>(g)]);
            const float s10 = static_cast<float>(scales[16 * static_cast<size_t>(row_groups) + static_cast<size_t>(g)]);
            const float b10 = static_cast<float>(biases[16 * static_cast<size_t>(row_groups) + static_cast<size_t>(g)]);
            const float s11 = static_cast<float>(scales[24 * static_cast<size_t>(row_groups) + static_cast<size_t>(g)]);
            const float b11 = static_cast<float>(biases[24 * static_cast<size_t>(row_groups) + static_cast<size_t>(g)]);

            #define QS_QMV_NAX_STEP(F_CONST, X0V, X1V, XO)                                                     \
                do {                                                                                           \
                    const metal::vec<bfloat, 8> a_frag(                                                        \
                        (X0V)[(XO) + 0], (X0V)[(XO) + 1], (X0V)[(XO) + 2], (X0V)[(XO) + 3],                    \
                        (X1V)[(XO) + 0], (X1V)[(XO) + 1], (X1V)[(XO) + 2], (X1V)[(XO) + 3]                     \
                    );                                                                                         \
                    metal::vec<bfloat, 8> b0_frag, b1_frag;                                                    \
                    WL::template dequant_nax_frag4_u4<F_CONST>(w00_lo, w00_hi, s00, b00, b0_frag, 0u);         \
                    WL::template dequant_nax_frag4_u4<F_CONST>(w01_lo, w01_hi, s01, b01, b0_frag, 4u);         \
                    WL::template dequant_nax_frag4_u4<F_CONST>(w10_lo, w10_hi, s10, b10, b1_frag, 0u);         \
                    WL::template dequant_nax_frag4_u4<F_CONST>(w11_lo, w11_hi, s11, b11, b1_frag, 4u);         \
                    ::qs_nax_bf16_detail::Nax16x32Ops::mma_16x32x16_nt(d0, d1, a_frag, b0_frag, b1_frag);      \
                } while (0)

            QS_QMV_NAX_STEP(0u, xs0_0, xs1_0, 0);
            QS_QMV_NAX_STEP(1u, xs0_0, xs1_0, 4);
            QS_QMV_NAX_STEP(2u, xs0_1, xs1_1, 0);
            QS_QMV_NAX_STEP(3u, xs0_1, xs1_1, 4);
            QS_QMV_NAX_STEP(4u, xs0_2, xs1_2, 0);
            QS_QMV_NAX_STEP(5u, xs0_2, xs1_2, 4);
            QS_QMV_NAX_STEP(6u, xs0_3, xs1_3, 0);
            QS_QMV_NAX_STEP(7u, xs0_3, xs1_3, 4);

            #undef QS_QMV_NAX_STEP
        }

        threadgroup float* Ps = reinterpret_cast<threadgroup float*>(smem);
        if (simd_gid > 0u) {
            threadgroup float* dst = Ps + static_cast<size_t>(simd_gid - 1u) * (16u * BN) +
                static_cast<size_t>(coord.y) * BN + static_cast<size_t>(coord.x);
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                dst[j] = d0[j];
                dst[8 * BN + j] = d0[4 + j];
                dst[16 + j] = d1[j];
                dst[8 * BN + 16 + j] = d1[4 + j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_gid == 0u) {
            #pragma clang loop unroll(full)
            for (qs_u32 i = 0u; i < WK - 1u; ++i) {
                const threadgroup float* src = Ps + static_cast<size_t>(i) * (16u * BN) +
                    static_cast<size_t>(coord.y) * BN + static_cast<size_t>(coord.x);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    d0[j] += src[j];
                    d0[4 + j] += src[8 * BN + j];
                    d1[j] += src[16 + j];
                    d1[4 + j] += src[8 * BN + 16 + j];
                }
            }
            ::qs_nax_bf16_detail::Nax16x32Ops::store_frag_safe(d0, y + 0, N, coord, M, 16);
            ::qs_nax_bf16_detail::Nax16x32Ops::store_frag_safe(d1, y + 16, N, coord, M, 16);
        }
#else
        (void)b;
        (void)p;
        (void)smem;
#endif
    }
};

} // namespace qs_cores

#endif // QS_NAX_BF16_QMV_CORE_QKH_HPP
